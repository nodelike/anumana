#!/usr/bin/env python3
"""Zero-dependency, Ghostty-ready Aura Noir live streaming CLI for local LLMs.

Streams OpenAI-compatible /v1/chat/completions SSE responses with:
- Aura Noir 24-bit Truecolor ANSI styling (dimmed thinking, incremental fenced code highlighting)
- Live telemetry status line (tok/s, elapsed seconds, token count, and oMLX Metal+CPU GiB)
- Clean final summary backed by real server usage/timings or server tokenizer counts
- Localhost-only fallback to ~/.omlx/settings.json when OMLX_API_KEY is unset (never logged/printed)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import TextIO

USER_AGENT = "benchnode-stream/1"

RESET = "\x1b[0m"
BOLD = "\x1b[1m"


def fg_hex(hex_color: str) -> str:
    """Return a 24-bit Truecolor ANSI foreground escape for a #RRGGBB hex string."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"\x1b[38;2;{r};{g};{b}m"


def bg_hex(hex_color: str) -> str:
    """Return a 24-bit Truecolor ANSI background escape for a #RRGGBB hex string."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"\x1b[48;2;{r};{g};{b}m"


# Aura Noir palette (Sikemux Aura Noir theme verbatim)
C_THINK = fg_hex("#565461")     # dimmed thinking + code comments
C_COMMENT = C_THINK
C_MUTED = fg_hex("#736f80")     # thinking header label + metadata + fences
C_STATUS_META = fg_hex("#8b8898")   # pinned status bar metadata + separators
C_STATUS_BG = bg_hex("#1a1823")     # subtle sunken Aura Noir status bar surface
C_PURPLE = fg_hex("#a277ff")    # thinking header accent + keywords + alt status dot
C_INK = fg_hex("#e7e5ef")       # primary content ink + normal code ink
C_GOLD = fg_hex("#ffca85")      # types + numbers
C_MINT = fg_hex("#61ffca")      # strings
C_PINK = fg_hex("#ff6ac1")      # functions + macros
C_GREEN = fg_hex("#54ffbe")     # live status dot + summary checkmark

SYNC_START = "\x1b[?2026h"      # DEC synchronized output begin
SYNC_END = "\x1b[?2026l"        # DEC synchronized output end

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

KEYWORDS: dict[str, frozenset[str]] = {
    "rust": frozenset(
        {
            "as", "async", "await", "break", "const", "continue", "crate", "dyn",
            "else", "enum", "extern", "false", "fn", "for", "if", "impl", "in",
            "let", "loop", "match", "mod", "move", "mut", "pub", "ref", "return",
            "self", "Self", "static", "struct", "super", "trait", "true", "type",
            "unsafe", "use", "where", "while",
        }
    ),
    "python": frozenset(
        {
            "and", "as", "assert", "async", "await", "break", "case", "class",
            "continue", "def", "del", "elif", "else", "except", "False", "finally",
            "for", "from", "global", "if", "import", "in", "is", "lambda", "match",
            "None", "nonlocal", "not", "or", "pass", "raise", "return", "True",
            "try", "while", "with", "yield",
        }
    ),
    "c": frozenset(
        {
            "auto", "break", "case", "catch", "class", "const", "constexpr",
            "continue", "default", "delete", "do", "else", "enum", "extern",
            "false", "for", "goto", "if", "inline", "namespace", "new", "NULL",
            "nullptr", "override", "private", "protected", "public", "register",
            "restrict", "return", "sizeof", "static", "struct", "switch",
            "template", "throw", "true", "try", "typedef", "typename", "union",
            "using", "virtual", "volatile", "while",
        }
    ),
    "json": frozenset({"true", "false", "null"}),
}
KEYWORDS["generic"] = KEYWORDS["rust"] | KEYWORDS["python"] | KEYWORDS["c"] | KEYWORDS["json"]

TYPES: dict[str, frozenset[str]] = {
    "rust": frozenset(
        {
            "bool", "char", "str", "u8", "u16", "u32", "u64", "u128", "usize",
            "i8", "i16", "i32", "i64", "i128", "isize", "f32", "f64",
        }
    ),
    "python": frozenset(
        {
            "int", "float", "str", "bool", "bytes", "bytearray", "list", "dict",
            "set", "frozenset", "tuple", "object", "type", "complex",
        }
    ),
    "c": frozenset(
        {
            "void", "char", "short", "int", "long", "float", "double", "signed",
            "unsigned", "bool", "size_t", "ssize_t", "ptrdiff_t", "intptr_t",
            "uintptr_t", "int8_t", "int16_t", "int32_t", "int64_t", "uint8_t",
            "uint16_t", "uint32_t", "uint64_t", "atomic_bool", "atomic_flag",
        }
    ),
    "json": frozenset(),
}
TYPES["generic"] = TYPES["rust"] | TYPES["python"] | TYPES["c"]

LANG_ALIASES: dict[str, str] = {
    "rs": "rust",
    "rust": "rust",
    "py": "python",
    "python": "python",
    "python3": "python",
    "c": "c",
    "h": "c",
    "cpp": "c",
    "c++": "c",
    "cc": "c",
    "cxx": "c",
    "hpp": "c",
    "json": "json",
    "jsonc": "json",
}


def normalize_lang(raw_tag: str) -> str:
    token = raw_tag.strip().split()[0].lower() if raw_tag.strip() else ""
    return LANG_ALIASES.get(token, "generic")


def normalize_root_url(base_url: str) -> str:
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    return root


def is_localhost_url(url: str) -> bool:
    try:
        host = (urllib.parse.urlparse(url).hostname or "").lower()
    except ValueError:
        return False
    return host in {"127.0.0.1", "localhost", "::1"}


def resolve_api_key(
    base_url: str,
    api_key_env: str | None = "OMLX_API_KEY",
    *,
    env: dict[str, str] | None = None,
    settings_path: Path | None = None,
) -> str | None:
    """Resolve API key from env var, with localhost-only ~/.omlx/settings.json fallback.

    Never prints, logs, or echoes the key.
    """
    env_map = env if env is not None else os.environ
    if api_key_env:
        val = env_map.get(api_key_env)
        if isinstance(val, str) and val.strip():
            return val.strip()

    if is_localhost_url(base_url):
        cfg_path = settings_path if settings_path is not None else (Path.home() / ".omlx" / "settings.json")
        try:
            if cfg_path.is_file():
                data = json.loads(cfg_path.read_text(encoding="utf-8"))
                auth = data.get("auth") if isinstance(data, dict) else None
                key = auth.get("api_key") if isinstance(auth, dict) else None
                if isinstance(key, str) and key.strip():
                    return key.strip()
        except Exception:
            return None
    return None


def scrub_secret(text: str, secret: str | None) -> str:
    if secret and secret in text:
        return text.replace(secret, "[REDACTED]")
    return text


def should_use_color(
    *,
    no_color: bool,
    force_color: bool,
    stream: TextIO,
    env: dict[str, str] | None = None,
) -> bool:
    if no_color:
        return False
    if force_color:
        return True
    env_map = env if env is not None else os.environ
    if env_map.get("NO_COLOR", "") != "":
        return False
    return bool(getattr(stream, "isatty", lambda: False)())


def format_ctx_label(ctx_tokens: int) -> str:
    if ctx_tokens >= 1024 and ctx_tokens % 1024 == 0:
        return f"{ctx_tokens // 1024}k"
    return str(ctx_tokens)


def load_recipe_defaults(recipe_path: str | None) -> dict[str, object]:
    if not recipe_path:
        return {}
    path = Path(recipe_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return {}
    ms = data.get("model_settings") if isinstance(data.get("model_settings"), dict) else {}
    out: dict[str, object] = {}
    if isinstance(data.get("device"), str) and data["device"]:
        out["device"] = data["device"]
    model = ms.get("model_alias") or data.get("model_id")
    if isinstance(model, str) and model:
        out["model"] = model
    max_ctx = ms.get("max_context_window")
    if isinstance(max_ctx, int) and max_ctx > 0:
        out["ctx"] = format_ctx_label(max_ctx)
    port = data.get("port")
    if isinstance(port, int) and port > 0:
        out["base_url"] = f"http://127.0.0.1:{port}/v1"
    return out


def _headers(api_key: str | None) -> dict[str, str]:
    headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _extract_omlx_memory_gib(payload: dict) -> float | None:
    if not isinstance(payload, dict):
        return None
    active = payload.get("active_models")
    if isinstance(active, dict):
        pressure = active.get("memory_pressure")
        if isinstance(pressure, dict):
            cur = pressure.get("current_bytes")
            if isinstance(cur, (int, float)) and cur > 0:
                return float(cur) / (1024**3)
        used = active.get("model_memory_used")
        if isinstance(used, (int, float)) and used > 0:
            return float(used) / (1024**3)
        models = active.get("models")
        if isinstance(models, list):
            total = sum(
                float(m["actual_size"])
                for m in models
                if isinstance(m, dict) and isinstance(m.get("actual_size"), (int, float)) and m["actual_size"] > 0
            )
            if total > 0:
                return total / (1024**3)
    return None


class MemoryStatsPoller:
    """Tiny background thread polling <server-root>/admin/api/stats for Metal+CPU GiB."""

    def __init__(
        self,
        root_url: str,
        api_key: str | None,
        interval_s: float = 0.5,
        timeout_s: float = 1.5,
    ) -> None:
        self._url = f"{root_url.rstrip('/')}/admin/api/stats"
        self._api_key = api_key
        self._interval_s = interval_s
        self._timeout_s = timeout_s
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest_gib: float | None = None
        self._peak_gib: float | None = None
        self._samples = 0
        self._unsupported = False

    def poll_once(self) -> bool:
        """Poll /admin/api/stats once. Returns False if polling should stop (unsupported endpoint)."""
        if self._unsupported:
            return False
        req = urllib.request.Request(self._url, headers=_headers(self._api_key), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            data = json.loads(raw)
        except urllib.error.HTTPError as exc:
            code = exc.code
            try:
                exc.close()
            except Exception:
                pass
            if code in (401, 403, 404, 405, 501):
                self._unsupported = True
                return False
            return True
        except Exception:
            self._unsupported = True
            return False

        gib = _extract_omlx_memory_gib(data)
        if gib is not None:
            with self._lock:
                self._samples += 1
                self._latest_gib = gib
                self._peak_gib = max(self._peak_gib or 0.0, gib)
        return True

    def ensure_sample(self) -> None:
        """Take one synchronous sample if the background thread has not completed one yet."""
        with self._lock:
            has_sample = self._samples > 0
        if not has_sample and not self._unsupported:
            self.poll_once()

    def _run(self) -> None:
        failures = 0
        while not self._stop.is_set():
            ok = self.poll_once()
            if not ok:
                failures += 1
                if failures >= 1:
                    break
            else:
                failures = 0
            self._stop.wait(self._interval_s)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="benchnode-stats", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    @property
    def latest_gib(self) -> float | None:
        with self._lock:
            return self._latest_gib

    @property
    def peak_gib(self) -> float | None:
        with self._lock:
            return self._peak_gib


def count_tokens_server(root_url: str, text: str, api_key: str | None, model: str | None = None) -> tuple[int, str]:
    """Best-effort server tokenizer count, falling back to a char/4 estimate."""
    if not text:
        return 0, "exact"

    candidates: list[tuple[str, dict]] = [("/v1/token/encode", {"text": text})]
    if model:
        candidates.append(("/tokenize", {"model": model, "prompt": text}))
        candidates.append(("/v1/tokenize", {"model": model, "prompt": text}))
    candidates.extend(
        [
            ("/tokenize", {"prompt": text}),
            ("/v1/tokenize", {"prompt": text}),
            ("/tokenize", {"content": text}),
        ]
    )
    for path, body in candidates:
        try:
            req = urllib.request.Request(
                root_url + path,
                data=json.dumps(body).encode("utf-8"),
                headers=_headers(api_key),
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                out = json.loads(resp.read().decode("utf-8"))
            n = int(out.get("length") or out.get("count") or len(out.get("tokens") or []))
            if n > 0:
                return n, "tokenizer"
        except urllib.error.HTTPError as exc:
            try:
                exc.close()
            except Exception:
                pass
        except Exception:
            continue

    if model:
        try:
            def _anthropic_count(content: str) -> int:
                req = urllib.request.Request(
                    root_url + "/v1/messages/count_tokens",
                    data=json.dumps({"model": model, "messages": [{"role": "user", "content": content}]}).encode("utf-8"),
                    headers=_headers(api_key),
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=15) as resp:
                    return int(json.loads(resp.read().decode("utf-8"))["input_tokens"])

            delta = _anthropic_count(text) - _anthropic_count("")
            if delta > 0:
                return delta, "tokenizer"
        except Exception:
            pass

    return max(1, len(text) // 4), "estimate"


class IncrementalHighlighter:
    """Streaming, rock-solid incremental ANSI highlighter for Markdown + fenced code blocks.

    When use_color=False, passes text through verbatim without emitting any ANSI sequences.
    """

    def __init__(self, use_color: bool = True) -> None:
        self.use_color = use_color
        self._active_color: str | None = None

        # Top-level state: PROSE, FENCE_OPEN_HEADER, CODE, FENCE_CLOSE_CHECK
        self._state = "PROSE"
        self._at_line_start = True
        self._fence_buf = ""
        self._header_buf = ""
        self._close_buf = ""

        # Code-block state
        self._code_lang = "generic"
        self._code_sub = "NORMAL"  # NORMAL, LINE_COMMENT, BLOCK_COMMENT, STRING, RUST_APOS, RUST_LIFETIME
        self._word_buf = ""
        self._pending_slash = False
        self._pending_star = False
        self._string_quote = ""
        self._string_escape = False
        self._rust_apos_buf = ""

    def _emit(self, out: list[str], text: str, color: str) -> None:
        if not text:
            return
        if self._active_color != color:
            out.append(color)
            self._active_color = color
        out.append(text)

    def _classify_word(self, word: str, next_ch: str) -> str:
        if not word:
            return C_INK
        if word[0].isdigit():
            return C_GOLD
        if word in KEYWORDS.get(self._code_lang, KEYWORDS["generic"]):
            return C_PURPLE
        if word in TYPES.get(self._code_lang, TYPES["generic"]):
            return C_GOLD
        if word[0].isupper() and any(c.islower() for c in word):
            return C_GOLD
        if next_ch == "(":
            return C_PINK
        return C_INK

    def _flush_word(self, out: list[str], next_ch: str) -> None:
        if not self._word_buf:
            return
        color = self._classify_word(self._word_buf, next_ch)
        self._emit(out, self._word_buf, color)
        self._word_buf = ""

    def _process_code_char(self, ch: str, out: list[str]) -> None:
        # Handle active sub-states first
        if self._code_sub == "LINE_COMMENT":
            self._emit(out, ch, C_COMMENT)
            if ch == "\n":
                self._code_sub = "NORMAL"
                self._at_line_start = True
            return

        if self._code_sub == "BLOCK_COMMENT":
            self._emit(out, ch, C_COMMENT)
            if self._pending_star and ch == "/":
                self._pending_star = False
                self._code_sub = "NORMAL"
            else:
                self._pending_star = ch == "*"
            return

        if self._code_sub == "STRING":
            self._emit(out, ch, C_MINT)
            if self._string_escape:
                self._string_escape = False
            elif ch == "\\":
                self._string_escape = True
            elif ch == self._string_quote:
                self._code_sub = "NORMAL"
                self._string_quote = ""
            return

        if self._code_sub == "RUST_APOS":
            buf = self._rust_apos_buf
            if len(buf) == 1:
                if ch == "\n":
                    self._emit(out, buf, C_INK)
                    self._rust_apos_buf = ""
                    self._code_sub = "NORMAL"
                    self._process_code_char(ch, out)
                    return
                self._rust_apos_buf += ch
                return
            if buf.startswith("'\\"):
                self._rust_apos_buf += ch
                if ch == "'" and (len(self._rust_apos_buf) >= 4 or buf == "'\\\\"):
                    self._emit(out, self._rust_apos_buf, C_MINT)
                    self._rust_apos_buf = ""
                    self._code_sub = "NORMAL"
                elif ch == "\n" or len(self._rust_apos_buf) > 12:
                    self._emit(out, self._rust_apos_buf, C_MINT)
                    self._rust_apos_buf = ""
                    self._code_sub = "NORMAL"
                    if ch == "\n":
                        self._at_line_start = True
                return
            # len(buf) == 2 and not escaped
            if ch == "'":
                self._emit(out, buf + "'", C_MINT)
                self._rust_apos_buf = ""
                self._code_sub = "NORMAL"
                return
            if ch.isalnum() or ch == "_":
                self._rust_apos_buf += ch
                self._code_sub = "RUST_LIFETIME"
                return
            # Single-char lifetime like 'a followed by delimiter
            self._emit(out, buf, C_GOLD)
            self._rust_apos_buf = ""
            self._code_sub = "NORMAL"
            self._process_code_char(ch, out)
            return

        if self._code_sub == "RUST_LIFETIME":
            if ch.isalnum() or ch == "_":
                self._rust_apos_buf += ch
                return
            self._emit(out, self._rust_apos_buf, C_GOLD)
            self._rust_apos_buf = ""
            self._code_sub = "NORMAL"
            self._process_code_char(ch, out)
            return

        # NORMAL code sub-state
        if self._pending_slash:
            self._pending_slash = False
            if ch == "/":
                self._code_sub = "LINE_COMMENT"
                self._emit(out, "//", C_COMMENT)
                return
            if ch == "*":
                self._code_sub = "BLOCK_COMMENT"
                self._pending_star = False
                self._emit(out, "/*", C_COMMENT)
                return
            self._emit(out, "/", C_INK)

        if ch.isalnum() or ch == "_":
            self._word_buf += ch
            return
        if ch == "." and self._word_buf and self._word_buf[0].isdigit() and "." not in self._word_buf:
            self._word_buf += ch
            return

        if self._word_buf:
            if (
                self._code_lang == "rust"
                and ch == "!"
                and not self._word_buf[0].isdigit()
                and self._word_buf not in KEYWORDS["rust"]
            ):
                self._emit(out, self._word_buf + "!", C_PINK)
                self._word_buf = ""
                return
            self._flush_word(out, ch)

        if ch == "/" and self._code_lang in ("rust", "c", "generic"):
            self._pending_slash = True
            return
        if ch == "#" and self._code_lang == "python":
            self._code_sub = "LINE_COMMENT"
            self._emit(out, "#", C_COMMENT)
            return
        if ch == '"':
            self._code_sub = "STRING"
            self._string_quote = '"'
            self._string_escape = False
            self._emit(out, '"', C_MINT)
            return
        if ch == "'":
            if self._code_lang == "rust":
                self._code_sub = "RUST_APOS"
                self._rust_apos_buf = "'"
                return
            if self._code_lang in ("python", "c", "generic"):
                self._code_sub = "STRING"
                self._string_quote = "'"
                self._string_escape = False
                self._emit(out, "'", C_MINT)
                return
        if ch == "\n":
            self._emit(out, "\n", C_INK)
            self._at_line_start = True
            return

        self._emit(out, ch, C_INK)

    def feed(self, text: str) -> str:
        if not text:
            return ""
        if not self.use_color:
            return text

        out: list[str] = []
        for ch in text:
            if self._state == "PROSE":
                if self._at_line_start:
                    ticks = self._fence_buf.count("`")
                    if ticks == 0 and ch == " " and len(self._fence_buf) < 3:
                        self._fence_buf += ch
                        continue
                    if ch == "`" and ticks < 3:
                        self._fence_buf += ch
                        if self._fence_buf.count("`") == 3:
                            self._state = "FENCE_OPEN_HEADER"
                            self._header_buf = ""
                        continue
                    if self._fence_buf:
                        self._emit(out, self._fence_buf, C_INK)
                        self._fence_buf = ""
                    self._at_line_start = False

                self._emit(out, ch, C_INK)
                if ch == "\n":
                    self._at_line_start = True
                continue

            if self._state == "FENCE_OPEN_HEADER":
                if ch == "\n":
                    raw_tag = self._header_buf.strip()
                    self._code_lang = normalize_lang(raw_tag)
                    self._emit(out, self._fence_buf, C_MUTED)
                    if self._header_buf:
                        self._emit(out, self._header_buf, C_PURPLE if raw_tag else C_MUTED)
                    self._emit(out, "\n", C_MUTED)
                    self._fence_buf = ""
                    self._header_buf = ""
                    self._state = "CODE"
                    self._code_sub = "NORMAL"
                    self._at_line_start = True
                else:
                    self._header_buf += ch
                continue

            if self._state == "FENCE_CLOSE_CHECK":
                if ch == "\n":
                    self._emit(out, self._fence_buf + self._close_buf + "\n", C_MUTED)
                    self._fence_buf = ""
                    self._close_buf = ""
                    self._state = "PROSE"
                    self._at_line_start = True
                    continue
                if ch in (" ", "\t", "\r"):
                    self._close_buf += ch
                    continue
                # Not a pure closing fence: replay buffered text as code
                replay = self._fence_buf + self._close_buf
                self._fence_buf = ""
                self._close_buf = ""
                self._state = "CODE"
                self._at_line_start = False
                for rch in replay:
                    self._process_code_char(rch, out)
                self._process_code_char(ch, out)
                continue

            # self._state == "CODE"
            if self._at_line_start and self._code_sub == "NORMAL":
                ticks = self._fence_buf.count("`")
                if ticks == 0 and ch == " " and len(self._fence_buf) < 3:
                    self._fence_buf += ch
                    continue
                if ch == "`" and ticks < 3:
                    self._fence_buf += ch
                    if self._fence_buf.count("`") == 3:
                        self._state = "FENCE_CLOSE_CHECK"
                        self._close_buf = ""
                    continue
                self._at_line_start = False
                if self._fence_buf:
                    replay = self._fence_buf
                    self._fence_buf = ""
                    for rch in replay:
                        self._process_code_char(rch, out)
                self._process_code_char(ch, out)
                continue

            self._process_code_char(ch, out)

        return "".join(out)

    def flush(self) -> str:
        if not self.use_color:
            return ""
        out: list[str] = []
        if self._state == "FENCE_CLOSE_CHECK":
            self._emit(out, self._fence_buf + self._close_buf, C_MUTED)
            self._fence_buf = ""
            self._close_buf = ""
            self._state = "PROSE"
        elif self._state == "FENCE_OPEN_HEADER":
            self._emit(out, self._fence_buf, C_MUTED)
            if self._header_buf:
                self._emit(out, self._header_buf, C_PURPLE)
            self._fence_buf = ""
            self._header_buf = ""
        elif self._state == "PROSE":
            if self._fence_buf:
                self._emit(out, self._fence_buf, C_INK)
                self._fence_buf = ""
        elif self._state == "CODE":
            if self._fence_buf:
                for rch in self._fence_buf:
                    self._process_code_char(rch, out)
                self._fence_buf = ""
            if self._pending_slash:
                self._pending_slash = False
                self._emit(out, "/", C_INK)
            if self._rust_apos_buf:
                color = C_GOLD if self._code_sub == "RUST_LIFETIME" else C_INK
                self._emit(out, self._rust_apos_buf, color)
                self._rust_apos_buf = ""
            if self._word_buf:
                self._flush_word(out, "")

        if self._active_color is not None:
            out.append(RESET)
            self._active_color = None
        return "".join(out)


def visible_len(text: str) -> int:
    return len(ANSI_RE.sub("", text))


def format_header_line(
    *,
    model: str,
    device: str | None,
    ctx: str | None,
    use_color: bool,
) -> str:
    parts = [model]
    if device:
        parts.append(device)
    if ctx:
        parts.append(f"ctx {ctx}")
    if not use_color:
        return "benchnode · " + " · ".join(parts)
    styled = [f"{C_PURPLE}{BOLD}{model}{RESET}"]
    if device:
        styled.append(f"{C_MUTED}{device}{RESET}")
    if ctx:
        styled.append(f"{C_MUTED}ctx {ctx}{RESET}")
    sep = f" {C_MUTED}·{RESET} "
    return f"{C_PURPLE}●{RESET} {C_INK}{BOLD}benchnode{RESET}{sep}" + sep.join(styled)


def format_status_line(
    *,
    phase: str,
    elapsed_s: float,
    tokens: int,
    tps: float | None,
    mem_gib: float | None,
    pulse: bool,
    use_color: bool,
    max_width: int = 120,
    reset_end: bool = True,
) -> str:
    """Format the live telemetry status line, truncated safely to max_width visible columns."""
    if max_width <= 0:
        return ""
    segs: list[str] = [phase]
    if tps is not None and tps > 0:
        segs.append(f"{tps:.1f} tok/s")
    segs.append(f"{elapsed_s:.1f}s")
    if tokens > 0:
        segs.append(f"{tokens} tok")
    if mem_gib is not None and mem_gib > 0:
        segs.append(f"{mem_gib:.1f} GiB Metal+CPU")

    plain = "● " + " · ".join(segs)
    tail_reset = RESET if reset_end else ""
    if len(plain) > max_width:
        plain = "…" if max_width <= 1 else (plain[: max_width - 1] + "…")
        if not use_color:
            return plain
        dot_color = C_GREEN if pulse else C_PURPLE
        return f"{dot_color}{plain[0]}{C_STATUS_META}{plain[1:]}{tail_reset}"

    if not use_color:
        return plain

    dot_color = C_GREEN if pulse else C_PURPLE
    styled_segs: list[str] = [f"{C_STATUS_META}{phase}"]
    if tps is not None and tps > 0:
        styled_segs.append(f"{C_INK}{tps:.1f} {C_STATUS_META}tok/s")
    styled_segs.append(f"{C_STATUS_META}{elapsed_s:.1f}s")
    if tokens > 0:
        styled_segs.append(f"{C_INK}{tokens} {C_STATUS_META}tok")
    if mem_gib is not None and mem_gib > 0:
        styled_segs.append(f"{C_GOLD}{mem_gib:.1f} GiB {C_STATUS_META}Metal+CPU")
    sep = f" {C_STATUS_META}· "
    return f"{dot_color}● " + sep.join(styled_segs) + tail_reset


def format_summary_line(
    *,
    tokens: int,
    elapsed_s: float,
    tps: float | None,
    mem_gib: float | None,
    use_color: bool,
) -> str:
    """Format the final summary line (zero em dashes)."""
    eff_tps = tps if (tps is not None and tps > 0) else (tokens / elapsed_s if elapsed_s > 0 else 0.0)
    if not use_color:
        base = f"✓ {tokens} tokens in {elapsed_s:.1f}s · {eff_tps:.1f} tok/s"
        if mem_gib is not None and mem_gib > 0:
            base += f" · {mem_gib:.1f} GiB Metal+CPU"
        return base

    sep = f" {C_MUTED}·{RESET} "
    out = (
        f"{C_GREEN}✓{RESET} "
        f"{C_INK}{tokens}{RESET} {C_MUTED}tokens in{RESET} {C_INK}{elapsed_s:.1f}s{RESET}"
        f"{sep}{C_INK}{eff_tps:.1f}{RESET} {C_MUTED}tok/s{RESET}"
    )
    if mem_gib is not None and mem_gib > 0:
        out += f"{sep}{C_GOLD}{mem_gib:.1f} GiB{RESET} {C_MUTED}Metal+CPU{RESET}"
    return out


class _StreamTerminated(BaseException):
    """Internal signal exception raised on SIGTERM so finally blocks always restore the TTY."""


class LiveStatusRenderer:
    """Pinned bottom-row live telemetry bar using VT100 DECSTBM + DEC Mode 2026 sync.

    Reserves row `rows` outside scroll region `1..(rows-1)` so streamed tokens flow
    and scroll smoothly without ever clearing or disturbing the status bar. Updates
    overwrite row `rows` atomically in place inside DEC synchronized output
    (`\\x1b[?2026h` ... `\\x1b[?2026l`).
    """

    MIN_ROWS = 4
    MIN_INTERVAL_S = 0.08

    def __init__(self, stream: TextIO, *, enabled: bool, use_color: bool) -> None:
        self._stream = stream
        self.enabled = enabled
        self.use_color = use_color
        self._active = False
        self._region_set = False
        self._cols = 80
        self._rows = 24
        self._last_draw = 0.0
        self._resized = False
        self._prev_sigwinch = None
        self._sigwinch_installed = False

    @property
    def active(self) -> bool:
        return self._active

    @property
    def cols(self) -> int:
        return self._cols

    @property
    def rows(self) -> int:
        return self._rows

    def _term_size(self) -> tuple[int, int]:
        if self._stream not in (sys.stdout, sys.__stdout__):
            try:
                fileno = getattr(self._stream, "fileno", None)
                if callable(fileno):
                    sz = os.get_terminal_size(fileno())
                    if sz.columns > 0 and sz.lines > 0:
                        return sz.columns, sz.lines
            except Exception:
                pass
        try:
            sz = shutil.get_terminal_size((80, 24))
            return max(1, sz.columns), max(1, sz.lines)
        except Exception:
            return 80, 24

    def _install_sigwinch(self) -> None:
        if self._sigwinch_installed:
            return
        if not hasattr(signal, "SIGWINCH") or threading.current_thread() is not threading.main_thread():
            return
        prev = signal.getsignal(signal.SIGWINCH)

        def _on_sigwinch(signum, frame):
            self._resized = True
            if callable(prev):
                prev(signum, frame)

        try:
            signal.signal(signal.SIGWINCH, _on_sigwinch)
            self._prev_sigwinch = prev
            self._sigwinch_installed = True
        except Exception:
            pass

    def _restore_sigwinch(self) -> None:
        if not self._sigwinch_installed:
            return
        try:
            signal.signal(signal.SIGWINCH, self._prev_sigwinch)
        except Exception:
            pass
        self._sigwinch_installed = False
        self._prev_sigwinch = None

    def open(self) -> bool:
        """Reserve the bottom row with DECSTBM (1..rows-1) while preserving cursor & scrollback."""
        if not self.enabled:
            return False
        cols, rows = self._term_size()
        self._cols, self._rows = cols, rows
        if rows < self.MIN_ROWS:
            self._active = False
            return False

        # Ensure at least one spare row below cursor before reserving row `rows`:
        # if cursor is on row `rows`, `\n` scrolls up 1 and `\x1b[1A` moves to `rows-1`;
        # if cursor is on row `k < rows`, `\n` moves to `k+1` and `\x1b[1A` returns to `k`.
        # Save cursor before DECSTBM (which homes cursor to (1,1) per VT100) and restore after.
        self._stream.write(
            f"{SYNC_START}\n\x1b[1A\x1b7\x1b[1;{rows - 1}r\x1b8{SYNC_END}"
        )
        self._stream.flush()
        self._active = True
        self._region_set = True
        self._resized = False
        self._install_sigwinch()
        return True

    def _handle_resize_if_needed(self) -> bool:
        """Re-apply DECSTBM scroll region cleanly if terminal dimensions changed mid-stream."""
        cols, rows = self._term_size()
        if not self._resized and (cols, rows) == (self._cols, self._rows):
            return False
        self._resized = False
        old_rows = self._rows
        self._cols, self._rows = cols, rows

        parts: list[str] = [SYNC_START]
        reset_prefix = RESET if self.use_color else ""
        if self._region_set and old_rows != rows and 1 <= old_rows <= rows:
            parts.append(f"\x1b7\x1b[{old_rows};1H{reset_prefix}\x1b[2K\x1b8")
        if self._region_set:
            parts.append("\x1b7\x1b[r\x1b8")
        if rows >= self.MIN_ROWS:
            # Preserve cursor column mid-line via IND (\x1bD) + CUU (\x1b[1A)
            parts.append(f"\x1bD\x1b[1A\x1b7\x1b[1;{rows - 1}r\x1b8")
            self._region_set = True
        else:
            self._region_set = False
        parts.append(SYNC_END)
        self._stream.write("".join(parts))
        self._stream.flush()
        return True

    def update(
        self,
        *,
        phase: str,
        elapsed_s: float,
        tokens: int,
        tps: float | None,
        mem_gib: float | None,
        force: bool = False,
    ) -> None:
        """Overwrite the pinned bottom status row in place inside DEC synchronized output."""
        if not self._active:
            return
        resized = self._handle_resize_if_needed()
        if not self._region_set:
            return
        now = time.monotonic()
        if not force and not resized and (now - self._last_draw) < self.MIN_INTERVAL_S:
            return
        self._last_draw = now
        pulse = (int(elapsed_s * 2.0) % 2) == 0
        # Reserve 1 col for left padding and 1 col right margin so row `rows` never wraps
        max_w = max(1, self._cols - 2)
        line = format_status_line(
            phase=phase,
            elapsed_s=elapsed_s,
            tokens=tokens,
            tps=tps,
            mem_gib=mem_gib,
            pulse=pulse,
            use_color=self.use_color,
            max_width=max_w,
            reset_end=False,
        )
        if self.use_color:
            payload = (
                f"{SYNC_START}\x1b7\x1b[{self._rows};1H"
                f"{RESET}{C_STATUS_BG} {line}\x1b[K{RESET}"
                f"\x1b8{SYNC_END}"
            )
        else:
            payload = (
                f"{SYNC_START}\x1b7\x1b[{self._rows};1H"
                f" {line}\x1b[K"
                f"\x1b8{SYNC_END}"
            )
        self._stream.write(payload)
        self._stream.flush()

    def close(self) -> None:
        """Restore full scroll region, clear temporary bottom status row, and restore cursor."""
        self._restore_sigwinch()
        if not self._active and not self._region_set:
            return
        self._active = False
        if self._region_set:
            _, cur_rows = self._term_size()
            reset_prefix = RESET if self.use_color else ""
            clear_seqs = [f"\x1b[{self._rows};1H{reset_prefix}\x1b[2K"]
            if cur_rows > 0 and cur_rows != self._rows:
                clear_seqs.append(f"\x1b[{cur_rows};1H{reset_prefix}\x1b[2K")
            self._stream.write(
                f"{SYNC_START}\x1b7\x1b[r{''.join(clear_seqs)}\x1b8{SYNC_END}"
            )
            self._stream.flush()
            self._region_set = False


def _extract_delta(evt: dict) -> tuple[str, str]:
    choices = evt.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return "", ""
    delta = choices[0].get("delta")
    if not isinstance(delta, dict):
        return "", ""
    reasoning = delta.get("reasoning_content")
    if reasoning is None:
        reasoning = delta.get("reasoning")
    content = delta.get("content")
    return (str(reasoning) if reasoning else ""), (str(content) if content else "")


def stream_chat(
    *,
    base_url: str,
    model: str,
    prompt: str,
    api_key: str | None = None,
    device: str | None = "apple-m5-32gb",
    ctx: str | None = "128k",
    system_prompt: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    timeout: int = 600,
    use_color: bool = True,
    live_status: bool = False,
    poll_stats: bool = True,
    out_stream: TextIO | None = None,
    err_stream: TextIO | None = None,
) -> dict[str, object]:
    """Stream a chat completion from an OpenAI-compatible server with Aura Noir styling."""
    out = out_stream if out_stream is not None else sys.stdout
    err = err_stream if err_stream is not None else sys.stderr
    root_url = normalize_root_url(base_url)

    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    payload: dict[str, object] = {
        "model": model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if max_tokens is not None and max_tokens > 0:
        payload["max_tokens"] = max_tokens

    poller = MemoryStatsPoller(root_url, api_key) if poll_stats else None
    if poller is not None:
        poller.start()

    io_lock = threading.Lock()
    status = LiveStatusRenderer(out, enabled=live_status, use_color=use_color)
    highlighter = IncrementalHighlighter(use_color=use_color)

    t_start = time.monotonic()
    t_first_tok: float | None = None
    phase = "prefill"
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    chunk_count = 0
    in_reasoning = False
    has_seen_content = False
    usage_seen: dict = {}
    timings_seen: dict = {}
    last_char = "\n"

    stop_ticker = threading.Event()

    def _estimate_live_tokens() -> int:
        if isinstance(usage_seen.get("completion_tokens"), int) and usage_seen["completion_tokens"] > 0:
            return int(usage_seen["completion_tokens"])
        total_chars = sum(len(p) for p in reasoning_parts) + sum(len(p) for p in content_parts)
        return max(chunk_count, total_chars // 4) if total_chars > 0 else 0

    def _live_tps(now: float) -> float | None:
        if t_first_tok is None:
            return None
        dt = now - t_first_tok
        toks = _estimate_live_tokens()
        if dt <= 0.05 or toks <= 0:
            return None
        return toks / dt

    def _ticker_loop() -> None:
        while not stop_ticker.wait(0.10):
            with io_lock:
                if stop_ticker.is_set():
                    break
                now = time.monotonic()
                status.update(
                    phase=phase,
                    elapsed_s=now - t_start,
                    tokens=_estimate_live_tokens(),
                    tps=_live_tps(now),
                    mem_gib=poller.latest_gib if poller is not None else None,
                )

    def _write_raw(styled: str, plain_for_col: str) -> None:
        nonlocal last_char
        if not styled and not plain_for_col:
            return
        out.write(styled)
        out.flush()
        if plain_for_col:
            last_char = plain_for_col[-1]

    def _open_stream(req_payload: dict[str, object]):
        req = urllib.request.Request(
            root_url + "/v1/chat/completions",
            data=json.dumps(req_payload).encode("utf-8"),
            headers=_headers(api_key),
            method="POST",
        )
        return urllib.request.urlopen(req, timeout=timeout)

    ticker_thread: threading.Thread | None = None
    prev_sigterm = None
    installed_sigterm = False
    interrupted = False
    terminated = False
    try:
        # Activate pinned bottom status bar before header so cursor & scrollback stay intact
        with io_lock:
            status.open()
            if (
                status.active
                and hasattr(signal, "SIGTERM")
                and threading.current_thread() is threading.main_thread()
            ):
                def _on_sigterm(_signum, _frame):
                    raise _StreamTerminated()

                prev_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)
                installed_sigterm = True

            header = format_header_line(model=model, device=device, ctx=ctx, use_color=use_color)
            out.write(header + "\n\n")
            out.flush()
            if status.active:
                status.update(
                    phase="prefill",
                    elapsed_s=0.0,
                    tokens=0,
                    tps=None,
                    mem_gib=poller.latest_gib if poller is not None else None,
                    force=True,
                )

        if status.active:
            ticker_thread = threading.Thread(target=_ticker_loop, name="benchnode-ticker", daemon=True)
            ticker_thread.start()

        try:
            resp_ctx = _open_stream(payload)
        except urllib.error.HTTPError as exc:
            # Retry once without stream_options if a strict server rejects it with 400/422
            if exc.code in (400, 422) and "stream_options" in payload:
                try:
                    exc.close()
                except Exception:
                    pass
                fallback_payload = dict(payload)
                fallback_payload.pop("stream_options", None)
                resp_ctx = _open_stream(fallback_payload)
            else:
                raise

        with resp_ctx as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    evt = json.loads(data_str)
                except ValueError:
                    continue
                if not isinstance(evt, dict):
                    continue

                if isinstance(evt.get("usage"), dict) and evt["usage"]:
                    usage_seen = evt["usage"]
                if isinstance(evt.get("timings"), dict) and evt["timings"]:
                    timings_seen = evt["timings"]

                r_chunk, c_chunk = _extract_delta(evt)
                if not r_chunk and not c_chunk:
                    continue

                now = time.monotonic()
                with io_lock:
                    prev_phase = phase
                    is_first_tok = t_first_tok is None
                    if is_first_tok:
                        t_first_tok = now

                    if r_chunk:
                        phase = "thinking"
                        chunk_count += 1
                        if not in_reasoning and not has_seen_content:
                            r_chunk = r_chunk.lstrip("\n")
                            if r_chunk:
                                in_reasoning = True
                                if use_color:
                                    hdr = f"{C_PURPLE}◆{RESET} {C_MUTED}thinking{RESET}\n"
                                else:
                                    hdr = "[thinking]\n"
                                _write_raw(hdr, "◆ thinking\n" if use_color else hdr)
                        if r_chunk:
                            reasoning_parts.append(r_chunk)
                            styled_r = f"{C_THINK}{r_chunk}" if use_color else r_chunk
                            _write_raw(styled_r, r_chunk)

                    if c_chunk:
                        phase = "generating"
                        chunk_count += 1
                        if not has_seen_content:
                            c_chunk = c_chunk.lstrip("\n")
                            if c_chunk:
                                if in_reasoning:
                                    in_reasoning = False
                                    sep = "\n\n" if last_char != "\n" else "\n"
                                    styled_sep = f"{RESET}{sep}" if use_color else sep
                                    _write_raw(styled_sep, sep)
                                has_seen_content = True
                        if c_chunk:
                            content_parts.append(c_chunk)
                            styled_c = highlighter.feed(c_chunk)
                            _write_raw(styled_c, c_chunk)

                    status.update(
                        phase=phase,
                        elapsed_s=now - t_start,
                        tokens=_estimate_live_tokens(),
                        tps=_live_tps(now),
                        mem_gib=poller.latest_gib if poller is not None else None,
                        force=(is_first_tok or phase != prev_phase),
                    )
    except KeyboardInterrupt:
        interrupted = True
    except _StreamTerminated:
        terminated = True
    finally:
        stop_ticker.set()
        if ticker_thread is not None:
            ticker_thread.join(timeout=1.0)
        if poller is not None:
            if not interrupted and not terminated:
                poller.ensure_sample()
            poller.stop()

        with io_lock:
            tail = highlighter.flush()
            if tail:
                out.write(tail)
            elif use_color:
                out.write(RESET)
            if last_char != "\n":
                out.write("\n")
                last_char = "\n"
            out.flush()
            status.close()

        if installed_sigterm:
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
            except Exception:
                pass

    t_end = time.monotonic()
    wall_total_s = max(0.001, t_end - t_start)
    wall_decode_s = max(0.001, t_end - t_first_tok) if t_first_tok is not None else wall_total_s

    # Reconcile final metrics from real server usage / timings / tokenizer
    full_text = "".join(reasoning_parts) + "".join(content_parts)
    tokens: int | None = None
    token_source = "estimate"

    for key in ("completion_tokens", "output_tokens"):
        val = usage_seen.get(key)
        if isinstance(val, int) and val > 0:
            tokens = val
            token_source = "usage"
            break
    if tokens is None and isinstance(timings_seen.get("predicted_n"), int) and timings_seen["predicted_n"] > 0:
        tokens = int(timings_seen["predicted_n"])
        token_source = "timings"
    if tokens is None and full_text:
        tokens, token_source = count_tokens_server(root_url, full_text, api_key, model=model)
    if tokens is None:
        tokens = 0

    tps: float | None = None
    if isinstance(usage_seen.get("generation_tokens_per_second"), (int, float)) and usage_seen["generation_tokens_per_second"] > 0:
        tps = float(usage_seen["generation_tokens_per_second"])
    elif isinstance(timings_seen.get("predicted_per_second"), (int, float)) and timings_seen["predicted_per_second"] > 0:
        tps = float(timings_seen["predicted_per_second"])
    else:
        gen_dur = usage_seen.get("generation_duration")
        if isinstance(gen_dur, (int, float)) and gen_dur > 0 and tokens > 0:
            tps = tokens / float(gen_dur)
        elif tokens > 0:
            tps = tokens / wall_decode_s

    summary_elapsed_s = (
        float(usage_seen["total_time"])
        if isinstance(usage_seen.get("total_time"), (int, float)) and usage_seen["total_time"] > 0
        else wall_total_s
    )

    mem_gib: float | None = None
    if poller is not None and poller.peak_gib is not None:
        mem_gib = poller.peak_gib
    elif isinstance(timings_seen.get("peak_memory"), (int, float)) and timings_seen["peak_memory"] > 0:
        mem_gib = float(timings_seen["peak_memory"])

    summary = format_summary_line(
        tokens=tokens,
        elapsed_s=summary_elapsed_s,
        tps=tps,
        mem_gib=mem_gib,
        use_color=use_color,
    )
    out.write("\n" + summary + "\n")
    out.flush()

    if interrupted:
        err.write("Interrupted.\n")
        err.flush()
    elif terminated:
        err.write("Terminated.\n")
        err.flush()

    return {
        "model": model,
        "tokens": tokens,
        "token_source": token_source,
        "elapsed_s": round(summary_elapsed_s, 3),
        "tps": round(tps, 2) if tps is not None else 0.0,
        "mem_gib": round(mem_gib, 3) if mem_gib is not None else None,
        "reasoning": "".join(reasoning_parts),
        "content": "".join(content_parts),
        "interrupted": interrupted,
        "terminated": terminated,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Zero-dependency Aura Noir live streaming CLI for local OpenAI-compatible LLMs."
    )
    ap.add_argument("--base-url", default=None, help="OpenAI-compatible base URL (default: http://127.0.0.1:8000/v1)")
    ap.add_argument("--model", default=None, help="Served model ID or alias (default: qwen4)")
    ap.add_argument(
        "--api-key-env",
        default="OMLX_API_KEY",
        help="Environment variable holding the API key (default: OMLX_API_KEY; localhost fallback to ~/.omlx/settings.json)",
    )
    ap.add_argument("--recipe", default=None, help="Optional benchnode recipe JSON to auto-read device/model/ctx metadata")
    ap.add_argument("--device", default=None, help="Device slug for header display (default: apple-m5-32gb)")
    ap.add_argument("--ctx", default=None, help="Context label for header display (default: 128k)")
    ap.add_argument("--system", default=None, help="Optional system prompt")
    ap.add_argument("--temperature", type=float, default=None, help="Optional sampling temperature")
    ap.add_argument("--max-tokens", type=int, default=None, help="Optional max completion tokens (0 or omit for uncapped)")
    ap.add_argument("--timeout", type=int, default=600, help="HTTP read timeout in seconds (default: 600)")
    ap.add_argument("--no-color", action="store_true", help="Disable all ANSI color and styling")
    ap.add_argument("--force-color", action="store_true", help="Force 24-bit Aura Noir ANSI output even when not a TTY")
    ap.add_argument("--no-status", action="store_true", help="Disable the pinned live status bar")
    ap.add_argument("--no-stats", action="store_true", help="Disable background /admin/api/stats memory polling")
    ap.add_argument("prompt", nargs="*", help="Prompt text (or pipe via stdin)")
    return ap


def main(
    argv: list[str] | None = None,
    *,
    in_stream: TextIO | None = None,
    out_stream: TextIO | None = None,
    err_stream: TextIO | None = None,
    env: dict[str, str] | None = None,
    settings_path: Path | None = None,
) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    stdin = in_stream if in_stream is not None else sys.stdin
    stdout = out_stream if out_stream is not None else sys.stdout
    stderr = err_stream if err_stream is not None else sys.stderr

    try:
        recipe_defaults = load_recipe_defaults(args.recipe)
    except Exception as exc:
        stderr.write(f"ERROR: failed to read --recipe {args.recipe!r}: {exc}\n")
        return 2

    base_url = args.base_url or str(recipe_defaults.get("base_url") or "http://127.0.0.1:8000/v1")
    model = args.model or str(recipe_defaults.get("model") or "qwen4")
    device = args.device if args.device is not None else str(recipe_defaults.get("device") or "apple-m5-32gb")
    ctx = args.ctx if args.ctx is not None else str(recipe_defaults.get("ctx") or "128k")

    if args.prompt:
        prompt = " ".join(args.prompt)
    else:
        if getattr(stdin, "isatty", lambda: False)():
            stderr.write("ERROR: provide a prompt argument or pipe prompt text on stdin.\n")
            return 2
        prompt = stdin.read().strip()
        if not prompt:
            stderr.write("ERROR: prompt from stdin is empty.\n")
            return 2

    api_key = resolve_api_key(
        base_url,
        args.api_key_env,
        env=env,
        settings_path=settings_path,
    )
    use_color = should_use_color(
        no_color=args.no_color,
        force_color=args.force_color,
        stream=stdout,
        env=env,
    )
    env_map = env if env is not None else os.environ
    live_status = (
        bool(getattr(stdout, "isatty", lambda: False)())
        and not args.no_color
        and not args.no_status
        and env_map.get("NO_COLOR", "") == ""
    )

    try:
        result = stream_chat(
            base_url=base_url,
            model=model,
            prompt=prompt,
            api_key=api_key,
            device=device,
            ctx=ctx,
            system_prompt=args.system,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            use_color=use_color,
            live_status=live_status,
            poll_stats=not args.no_stats,
            out_stream=stdout,
            err_stream=stderr,
        )
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            raw = exc.read(2048)
            if raw:
                detail = raw.decode("utf-8", errors="replace").strip().replace("\n", " ")
        except Exception:
            detail = ""
        finally:
            try:
                exc.close()
            except Exception:
                pass
        msg = scrub_secret(f"HTTP {exc.code}: {detail[:300]}" if detail else f"HTTP {exc.code}", api_key)
        stderr.write(f"ERROR: {msg}\n")
        return 1
    except Exception as exc:
        stderr.write(f"ERROR: {scrub_secret(str(exc), api_key)}\n")
        return 1

    if result.get("terminated"):
        return 143
    return 130 if result.get("interrupted") else 0


if __name__ == "__main__":
    sys.exit(main())
