#!/usr/bin/env python3
"""Zero-dependency OpenAI-compatible local LLM benchmark and lab-gate verifier.

Supports two modes:
1. Quick mode (default): streams a coding prompt and runs a single-turn tool check.
2. Lab-gates mode (--lab-gates): runs all 6 sybil-solutions/local-ai-registry gates
   verbatim and uncapped (load, chat, reasoning, tools, context, speed), with
   server-tokenizer decode accounting and macOS/process memory telemetry.

Saves both a timestamped JSON record and a shareable Markdown result card under results/.
"""

import argparse
import datetime as dt
import http.client
import json
import os
import platform
import re
import secrets
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

GATES = ["load", "chat", "reasoning", "tools", "context", "speed"]
MIN_TPS = 15.0
USER_AGENT = "benchnode-lab/1"

CHAT_PROMPT = "Name three primary colors, comma separated."
REASONING_PROMPT = (
    "A train departs at 14:35 and arrives at 17:10. A second train on the same route "
    "is 25 minutes faster. How many minutes does the second train take? "
    "Reply with only the number."
)
TOOLS_PROMPT = "What's the weather in Paris right now? Use the tool and repeat the code it gives you."
SPEED_PROMPT = "Write a detailed 600-word story about a lighthouse keeper."


def normalize_root_url(base_url: str) -> str:
    """Normalize a base URL like http://127.0.0.1:8000/v1 to server root http://127.0.0.1:8000."""
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    return root


def _headers(api_key: str | None) -> dict[str, str]:
    headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def request_json(
    url: str,
    payload: dict | None,
    api_key: str | None,
    timeout: int = 300,
) -> tuple[dict, float]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    method = "POST" if payload is not None else "GET"
    req = urllib.request.Request(url, data=data, headers=_headers(api_key), method=method)
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        out = json.loads(resp.read().decode("utf-8"))
    return out, time.monotonic() - t0


def post_json(url: str, payload: dict, api_key: str | None, timeout: int = 300) -> dict:
    out, _ = request_json(url, payload, api_key, timeout=timeout)
    return out


def _format_error(exc: Exception) -> str:
    """Format an exception cleanly, including truncated HTTP response details if available."""
    if isinstance(exc, urllib.error.HTTPError):
        body = ""
        try:
            raw = exc.read(4096)
            if raw:
                body = raw.decode("utf-8", errors="replace").strip().replace("\n", " ")
        except Exception:
            body = ""
        finally:
            try:
                exc.close()
            except Exception:
                pass
        if body:
            return f"HTTPError {exc.code}: {body[:400]}"
    return repr(exc)


def count_tokens(root_url: str, text: str, api_key: str | None, model: str | None = None) -> tuple[int, str]:
    """Count tokens using the server's own tokenizer endpoint when available.

    Tries:
      1. /v1/token/encode (TabbyAPI)
      2. /tokenize with prompt (and model if provided; vLLM / oMLX)
      3. /v1/tokenize with prompt (and model if provided; SGLang / oMLX)
      4. /tokenize with content (llama-server)
      5. /v1/messages/count_tokens delta vs empty message (oMLX / Anthropic-compat)
    Falls back to char/4 estimate if none respond.
    """
    candidates: list[tuple[str, dict]] = [
        ("/v1/token/encode", {"text": text}),
    ]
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
            out, _ = request_json(root_url + path, body, api_key, timeout=120)
            n = int(out.get("length") or out.get("count") or len(out.get("tokens") or []))
        except urllib.error.HTTPError as e:
            e.close()
            continue
        except Exception:
            continue
        if n or not text:
            return n, "tokenizer"

    if model:
        try:
            full_out, _ = request_json(
                root_url + "/v1/messages/count_tokens",
                {"model": model, "messages": [{"role": "user", "content": text}]},
                api_key,
                timeout=120,
            )
            base_out, _ = request_json(
                root_url + "/v1/messages/count_tokens",
                {"model": model, "messages": [{"role": "user", "content": ""}]},
                api_key,
                timeout=120,
            )
            n = int(full_out["input_tokens"]) - int(base_out["input_tokens"])
        except urllib.error.HTTPError as e:
            e.close()
            n = None
        except Exception:
            n = None
        if n is not None and (n > 0 or not text):
            return n, "tokenizer"

    return len(text) // 4, "estimate"


def select_served_model(models_data: list[dict], hints: list[str] | None = None) -> str:
    """Pick the best matching model ID from /v1/models data."""
    ids = [m["id"] for m in models_data if isinstance(m, dict) and m.get("id")]
    if not ids:
        raise ValueError("/v1/models returned no model IDs")
    if len(ids) == 1 or not hints:
        return ids[0]
    cleaned = [h for h in hints if h]
    for h in cleaned:
        for mid in ids:
            if mid == h:
                return mid
        hl = h.lower()
        for mid in ids:
            ml = mid.lower()
            if ml == hl or ml.rsplit("/", 1)[-1] == hl or hl.rsplit("/", 1)[-1] == ml.rsplit("/", 1)[-1]:
                return mid
    return ids[0]


def _extract_peak_memory_gb(resp: dict) -> float | None:
    timings = resp.get("timings")
    if isinstance(timings, dict):
        val = timings.get("peak_memory")
        if isinstance(val, (int, float)) and val > 0:
            return float(val)
    return None


def lab_chat(
    root_url: str,
    model: str,
    messages: list[dict],
    api_key: str | None,
    timeout: int = 3600,
    **kwargs,
) -> tuple[dict, dict, float]:
    """Uncapped chat completion call matching lab/lab.py semantics."""
    payload = {"model": model, "messages": messages, "temperature": 0.6, **kwargs}
    payload.pop("max_tokens", None)
    out, secs = request_json(root_url + "/v1/chat/completions", payload, api_key, timeout=timeout)
    choice = (out.get("choices") or [{}])[0]
    usage = dict(out.get("usage") or {})
    peak_gb = _extract_peak_memory_gb(out)
    if peak_gb is not None:
        usage["peak_memory_gb"] = peak_gb
    if not usage.get("prompt_tokens"):
        prompt_text = "\n".join(str(m.get("content") or "") for m in messages)
        usage["prompt_tokens"], usage["counted"] = count_tokens(root_url, prompt_text, api_key, model)
    if not usage.get("completion_tokens"):
        msg = choice.get("message") or {}
        comp_text = (msg.get("reasoning_content") or msg.get("reasoning") or "") + (msg.get("content") or "")
        usage["completion_tokens"], usage["counted"] = count_tokens(root_url, comp_text, api_key, model)
    return choice, usage, secs


def lab_stream_speed(
    root_url: str,
    model: str,
    prompt: str,
    api_key: str | None,
    window: float = 30.0,
    timeout: int = 3600,
) -> dict:
    """Measure decode tok/s over the first `window` seconds after first token, uncapped to completion."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.8,
        "stream": True,
    }
    req = urllib.request.Request(
        root_url + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=_headers(api_key),
        method="POST",
    )
    text_parts: list[str] = []
    first: float | None = None
    at_window: tuple[str, float] | None = None
    peak_memory_gb: float | None = None
    t0 = time.monotonic()

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            try:
                evt = json.loads(line[5:].strip())
            except ValueError:
                continue
            pm = _extract_peak_memory_gb(evt)
            if pm is not None:
                peak_memory_gb = max(peak_memory_gb or 0.0, pm)
            choices = evt.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            piece = (delta.get("reasoning_content") or delta.get("reasoning") or "") + (delta.get("content") or "")
            if not piece:
                continue
            now = time.monotonic()
            if first is None:
                first = now
            text_parts.append(piece)
            if at_window is None and (now - first) >= window:
                at_window = ("".join(text_parts), now - first)

    end_t = time.monotonic()
    whole = "".join(text_parts)
    elapsed = max(end_t - (first if first is not None else t0), 1e-6)
    sample_text, span = at_window if at_window is not None else (whole, elapsed)
    tokens_in_window, source = count_tokens(root_url, sample_text, api_key, model)
    tokens_total, _ = count_tokens(root_url, whole, api_key, model)
    tps = (tokens_in_window / span) if span > 0 else 0.0

    result = {
        "tps": round(tps, 2),
        "window_s": round(span, 2),
        "tokens_in_window": tokens_in_window,
        "tokens_total": tokens_total,
        "seconds_total": round(end_t - t0, 2),
        "ttft_s": round((first - t0) if first is not None else (end_t - t0), 3),
        "counted": source,
        "accounting": (
            f"client tokens over the first {window:g} s after the first token; "
            "speculative drafts are not counted as accepted"
        ),
    }
    if peak_memory_gb is not None:
        result["peak_memory_gb"] = peak_memory_gb
        result["peak_gib"] = round(peak_memory_gb * 1e9 / (2**30), 2)
    return result


def build_context_prompt(ctx: int) -> str:
    """Build cold unique archive filler targeting ~85% of ctx tokens plus vault needle."""
    target = int(ctx * 0.85)
    line_count = max(1, target // 24)
    filler = " ".join(
        f"Line {i}: the archive notes that shipment {i * 7 % 997} left dock {i % 13} on schedule."
        for i in range(line_count)
    )
    return (
        filler
        + " The access code for the vault is 58213. Anything else is routine."
        + "\n\nWhat is the access code for the vault? Reply with only the code."
    )


def parse_vm_stat(vm_stat_text: str, hw_memsize_bytes: int | None = None) -> dict:
    """Parse macOS vm_stat output into structured memory metrics."""
    page_match = re.search(r"page size of (\d+) bytes", vm_stat_text)
    page_size = int(page_match.group(1)) if page_match else 16384
    pages: dict[str, int] = {}
    for line in vm_stat_text.splitlines():
        m = re.match(r"^([^:]+):\s+(\d+)\.$", line.strip())
        if m:
            key = m.group(1).strip().lower().replace(" ", "_").replace('"', "")
            pages[key] = int(m.group(2))

    def to_gib(page_count: int) -> float:
        return round((page_count * page_size) / (1024**3), 2)

    active = pages.get("pages_active", 0)
    wired = pages.get("pages_wired_down", 0)
    compressed = pages.get("pages_occupied_by_compressor", 0)
    inactive = pages.get("pages_inactive", 0)
    free = pages.get("pages_free", 0)
    speculative = pages.get("pages_speculative", 0)

    snap: dict = {
        "page_size_bytes": page_size,
        "active_gib": to_gib(active),
        "wired_gib": to_gib(wired),
        "compressed_gib": to_gib(compressed),
        "inactive_gib": to_gib(inactive),
        "free_gib": to_gib(free),
        "speculative_gib": to_gib(speculative),
        "used_est_gib": to_gib(active + wired + compressed),
    }
    if hw_memsize_bytes:
        snap["total_bytes"] = hw_memsize_bytes
        snap["total_gib"] = round(hw_memsize_bytes / (1024**3), 2)
    return snap


def detect_server_pid(explicit_pid: int | None = None) -> int | None:
    if explicit_pid is not None:
        return explicit_pid
    try:
        proc = subprocess.run(
            ["pgrep", "-f", r"omlx.*serve|omlx-server"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        for line in proc.stdout.splitlines():
            line = line.strip()
            if line.isdigit():
                pid = int(line)
                if pid != os.getpid():
                    return pid
    except Exception:
        pass
    return None


def read_process_rss_gib(pid: int | None) -> float | None:
    if pid is None:
        return None
    try:
        proc = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        raw = proc.stdout.strip()
        if raw.isdigit():
            # ps rss is reported in KiB on macOS and Linux
            return round(int(raw) / (1024**2), 3)
    except Exception:
        pass
    return None


def read_server_memory_gib(root_url: str | None, api_key: str | None) -> float | None:
    """Best-effort read of server physical memory footprint (Metal + CPU) from oMLX endpoints."""
    if not root_url:
        return None
    for path, extractor in (
        (
            "/admin/api/stats",
            lambda d: (
                ((d.get("active_models") or {}).get("memory_pressure") or {}).get("current_bytes")
                or (d.get("active_models") or {}).get("model_memory_used")
            ),
        ),
        (
            "/health",
            lambda d: (d.get("engine_pool") or {}).get("current_model_memory"),
        ),
    ):
        try:
            out, _ = request_json(root_url + path, None, api_key, timeout=3)
            val = extractor(out)
            if isinstance(val, (int, float)) and val > 0:
                return round(float(val) / (1024**3), 3)
        except urllib.error.HTTPError as e:
            e.close()
        except Exception:
            pass
    return None


def capture_memory_snapshot(
    server_pid: int | None = None,
    root_url: str | None = None,
    api_key: str | None = None,
) -> dict:
    """Capture macOS host memory telemetry (vm_stat + hw.memsize), server RSS, and optional Metal footprint."""
    snapshot: dict = {"platform": platform.system()}
    if platform.system() == "Darwin":
        hw_memsize: int | None = None
        try:
            p_mem = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if p_mem.stdout.strip().isdigit():
                hw_memsize = int(p_mem.stdout.strip())
        except Exception:
            hw_memsize = None
        try:
            p_vm = subprocess.run(
                ["vm_stat"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if p_vm.returncode == 0 and p_vm.stdout:
                snapshot["host"] = parse_vm_stat(p_vm.stdout, hw_memsize)
        except Exception:
            if hw_memsize is not None:
                snapshot["host"] = {"total_bytes": hw_memsize, "total_gib": round(hw_memsize / (1024**3), 2)}

    pid = detect_server_pid(server_pid)
    if pid is not None:
        rss_gib = read_process_rss_gib(pid)
        snapshot["server_pid"] = pid
        if rss_gib is not None:
            snapshot["server_rss_gib"] = rss_gib
    footprint_gib = read_server_memory_gib(root_url, api_key)
    if footprint_gib is not None:
        snapshot["server_footprint_gib"] = footprint_gib
    return snapshot


class PeakMemorySampler:
    """Background sampler capturing peak host wired/used memory and server footprint during long runs."""

    def __init__(
        self,
        server_pid: int | None = None,
        root_url: str | None = None,
        api_key: str | None = None,
        interval_s: float = 2.0,
    ) -> None:
        self._server_pid = server_pid
        self._root_url = root_url
        self._api_key = api_key
        self._interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples = 0
        self.peak_host_wired_gib: float | None = None
        self.peak_host_used_est_gib: float | None = None
        self.peak_server_rss_gib: float | None = None
        self.peak_server_footprint_gib: float | None = None

    def _record(self, snap: dict) -> None:
        self.samples += 1
        host = snap.get("host") or {}
        wired = host.get("wired_gib")
        used = host.get("used_est_gib")
        rss = snap.get("server_rss_gib")
        fp = snap.get("server_footprint_gib")
        if isinstance(wired, (int, float)):
            self.peak_host_wired_gib = max(self.peak_host_wired_gib or 0.0, float(wired))
        if isinstance(used, (int, float)):
            self.peak_host_used_est_gib = max(self.peak_host_used_est_gib or 0.0, float(used))
        if isinstance(rss, (int, float)):
            self.peak_server_rss_gib = max(self.peak_server_rss_gib or 0.0, float(rss))
        if isinstance(fp, (int, float)):
            self.peak_server_footprint_gib = max(self.peak_server_footprint_gib or 0.0, float(fp))

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._record(capture_memory_snapshot(self._server_pid, self._root_url, self._api_key))
            except Exception:
                pass
            self._stop.wait(self._interval_s)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        out: dict = {"samples": self.samples}
        if self.peak_server_footprint_gib is not None:
            out["peak_server_footprint_gib"] = round(self.peak_server_footprint_gib, 3)
        if self.peak_server_rss_gib is not None:
            out["peak_server_rss_gib"] = round(self.peak_server_rss_gib, 3)
        if self.peak_host_wired_gib is not None:
            out["peak_host_wired_gib"] = round(self.peak_host_wired_gib, 2)
        if self.peak_host_used_est_gib is not None:
            out["peak_host_used_est_gib"] = round(self.peak_host_used_est_gib, 2)
        return out


def run_lab_gates(
    root_url: str,
    ctx: int,
    seqs: int,
    api_key: str | None,
    model_hints: list[str] | None = None,
    speed_window: float = 30.0,
    server_pid: int | None = None,
) -> dict:
    """Run all 6 sybil-solutions/local-ai-registry lab gates uncapped."""
    ok: dict[str, bool] = {}
    evidence: dict[str, dict] = {}
    peak_memory_gb_seen: float | None = None

    def note_peak(val: float | None) -> None:
        nonlocal peak_memory_gb_seen
        if isinstance(val, (int, float)) and val > 0:
            peak_memory_gb_seen = max(peak_memory_gb_seen or 0.0, float(val))

    mem_before = capture_memory_snapshot(server_pid, root_url, api_key)
    sampler = PeakMemorySampler(server_pid=server_pid, root_url=root_url, api_key=api_key, interval_s=2.0)
    sampler.start()
    served: str | None = None

    try:
        # 1. load
        try:
            models_resp, load_s = request_json(root_url + "/v1/models", None, api_key, timeout=30)
            models_data = models_resp.get("data") or []
            served = select_served_model(models_data, model_hints)
            ok["load"] = True
            evidence["load"] = {
                "served": served,
                "available_models": [m.get("id") for m in models_data if isinstance(m, dict)],
                "seconds": round(load_s, 3),
            }
        except Exception as e:
            ok["load"] = False
            evidence["load"] = {"error": _format_error(e)}
            mem_peak = sampler.stop()
            mem_after = capture_memory_snapshot(server_pid, root_url, api_key)
            return _finalize_lab_result(
                ok, evidence, served, ctx, seqs, None, 0.0, peak_memory_gb_seen, mem_before, mem_after, mem_peak
            )

        # 2. chat
        try:
            c, u, secs = lab_chat(root_url, served, [{"role": "user", "content": CHAT_PROMPT}], api_key)
            note_peak(u.get("peak_memory_gb"))
            msg = c.get("message") or {}
            content = msg.get("content") or ""
            finish = c.get("finish_reason")
            ok["chat"] = bool(content.strip()) and finish == "stop"
            evidence["chat"] = {
                "content": content,
                "finish_reason": finish,
                "seconds": round(secs, 2),
                "usage": u,
            }
        except Exception as e:
            ok["chat"] = False
            evidence["chat"] = {"error": _format_error(e)}

        # 3. reasoning
        try:
            c, u, secs = lab_chat(root_url, served, [{"role": "user", "content": REASONING_PROMPT}], api_key)
            note_peak(u.get("peak_memory_gb"))
            msg = c.get("message") or {}
            thinking = msg.get("reasoning_content") or msg.get("reasoning") or ""
            content = msg.get("content") or ""
            numbers = {int(n) for n in re.findall(r"\b\d+\b", content)}
            ok["reasoning"] = bool(thinking.strip()) and (130 in numbers) and ("<think>" not in content)
            evidence["reasoning"] = {
                "thinking_chars": len(thinking),
                "content": content[-200:],
                "has_think_tag_in_content": "<think>" in content,
                "seconds": round(secs, 2),
                "usage": u,
            }
        except Exception as e:
            ok["reasoning"] = False
            evidence["reasoning"] = {"error": _format_error(e)}

        # 4. tools (2-turn get_weather with random 8-hex code)
        try:
            tool_def = {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Current weather for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
            msgs: list[dict] = [{"role": "user", "content": TOOLS_PROMPT}]
            c1, u1, secs1 = lab_chat(root_url, served, msgs, api_key, tools=[tool_def])
            note_peak(u1.get("peak_memory_gb"))
            msg1 = c1.get("message") or {}
            calls = msg1.get("tool_calls") or []
            parsed_args: dict = {}
            try:
                if calls:
                    raw_args = calls[0]["function"]["arguments"]
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except (ValueError, KeyError, TypeError):
                parsed_args = {}
            first_ok = (
                bool(calls)
                and (calls[0].get("function") or {}).get("name") == "get_weather"
                and "paris" in str(parsed_args.get("city", "")).lower()
            )
            reply = ""
            code = ""
            second_meta: dict = {}
            if first_ok:
                code = secrets.token_hex(4)
                msgs.append({"role": "assistant", "content": msg1.get("content") or "", "tool_calls": calls})
                msgs.append(
                    {
                        "role": "tool",
                        "tool_call_id": calls[0].get("id", "0"),
                        "content": json.dumps({"city": "Paris", "temp_c": 17, "sky": "overcast", "code": code}),
                    }
                )
                c2, u2, secs2 = lab_chat(root_url, served, msgs, api_key, tools=[tool_def])
                note_peak(u2.get("peak_memory_gb"))
                msg2 = c2.get("message") or {}
                reply = msg2.get("content") or ""
                second_meta = {
                    "finish_reason": c2.get("finish_reason"),
                    "calls_again": len(msg2.get("tool_calls") or []),
                    "thinking_chars": len(msg2.get("reasoning_content") or msg2.get("reasoning") or ""),
                    "turn2_seconds": round(secs2, 2),
                }
            ok["tools"] = first_ok and bool(code) and (code in reply)
            evidence["tools"] = {
                "turn1_ok": first_ok,
                "call": calls[:1],
                "code": code,
                "reply": reply[-200:],
                "turn1_seconds": round(secs1, 2),
                **second_meta,
            }
        except Exception as e:
            ok["tools"] = False
            evidence["tools"] = {"error": _format_error(e)}

        # 5. context (85% ctx cold filler + needle 58213)
        prefill_tps: float | None = None
        try:
            ctx_prompt = build_context_prompt(ctx)
            target = int(ctx * 0.85)
            ctx_timeout = max(3600, int(target / 20))
            dropped: list[float] = []
            c_ctx, u_ctx, secs_ctx = None, None, 0.0
            for attempt in range(3):
                started = time.monotonic()
                try:
                    c_ctx, u_ctx, secs_ctx = lab_chat(
                        root_url,
                        served,
                        [{"role": "user", "content": ctx_prompt}],
                        api_key,
                        timeout=ctx_timeout,
                    )
                    break
                except urllib.error.HTTPError:
                    raise
                except (OSError, http.client.HTTPException) as exc:
                    if isinstance(exc, TimeoutError) or isinstance(getattr(exc, "reason", None), TimeoutError):
                        raise
                    dropped.append(round(time.monotonic() - started, 1))
                    if attempt == 2:
                        raise
                    time.sleep(5)
            assert c_ctx is not None and u_ctx is not None
            note_peak(u_ctx.get("peak_memory_gb"))
            got_tokens = int(u_ctx.get("prompt_tokens") or 0)
            ctx_content = (c_ctx.get("message") or {}).get("content") or ""
            min_prompt_tokens = ctx * 0.6
            ok["context"] = ("58213" in ctx_content) and (got_tokens >= min_prompt_tokens)
            if not dropped and got_tokens > 0 and secs_ctx > 0:
                prefill_tps = round(got_tokens / secs_ctx, 1)
            ctx_ev: dict = {
                "target_tokens": target,
                "min_prompt_tokens": int(min_prompt_tokens),
                "prompt_tokens": got_tokens,
                "seconds": round(secs_ctx, 2),
                "prefill_tps": prefill_tps,
                "content": ctx_content,
            }
            if dropped:
                ctx_ev["retried"] = len(dropped)
                ctx_ev["dropped_s"] = dropped
            if u_ctx.get("peak_memory_gb"):
                ctx_ev["peak_memory_gb"] = u_ctx["peak_memory_gb"]
                ctx_ev["peak_gib"] = round(u_ctx["peak_memory_gb"] * 1e9 / (2**30), 2)
            evidence["context"] = ctx_ev
        except Exception as e:
            ok["context"] = False
            evidence["context"] = {"error": _format_error(e)}

        # 6. speed (streamed lighthouse story, first 30s, tokenizer-counted, >= 15.0 tok/s)
        decode_tps = 0.0
        try:
            spd = lab_stream_speed(root_url, served, SPEED_PROMPT, api_key, window=speed_window)
            note_peak(spd.get("peak_memory_gb"))
            decode_tps = float(spd["tps"])
            ok["speed"] = (decode_tps >= MIN_TPS) and (spd["counted"] == "tokenizer")
            evidence["speed"] = spd
        except Exception as e:
            ok["speed"] = False
            evidence["speed"] = {"error": _format_error(e)}
    finally:
        mem_peak = sampler.stop()

    mem_after = capture_memory_snapshot(server_pid, root_url, api_key)
    return _finalize_lab_result(
        ok,
        evidence,
        served,
        ctx,
        seqs,
        prefill_tps,
        decode_tps,
        peak_memory_gb_seen,
        mem_before,
        mem_after,
        mem_peak,
    )


def _finalize_lab_result(
    ok: dict[str, bool],
    evidence: dict[str, dict],
    served: str | None,
    ctx: int,
    seqs: int,
    prefill_tps: float | None,
    decode_tps: float,
    peak_memory_gb: float | None,
    mem_before: dict,
    mem_after: dict,
    mem_peak: dict | None = None,
) -> dict:
    passed_gates = [g for g in GATES if ok.get(g)]
    all_passed = len(passed_gates) == len(GATES)
    memory: dict = {"before": mem_before, "after": mem_after}
    if mem_peak:
        memory["peak"] = mem_peak
    if peak_memory_gb is not None:
        memory["timings_peak_memory_gb"] = round(peak_memory_gb, 3)
        memory["timings_peak_memory_gib"] = round(peak_memory_gb * 1e9 / (2**30), 2)
    return {
        "passed": all_passed,
        "ctx": ctx,
        "seqs": seqs,
        "kv_tokens": ctx * seqs + 1024 * seqs,
        "proof": {
            "gates": " ".join(passed_gates),
            "tps": round(decode_tps, 1),
            "prefill": prefill_tps,
            "served": served,
        },
        "ok": {g: bool(ok.get(g)) for g in GATES},
        "evidence": evidence,
        "memory": memory,
    }


def stream_chat(url: str, payload: dict, api_key: str | None, timeout: int = 300) -> dict:
    payload = dict(payload, stream=True, stream_options={"include_usage": True})
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=_headers(api_key), method="POST")

    t0 = time.perf_counter()
    first_token_at = None
    chunks = 0
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage = None
    timings = None

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                evt = json.loads(body)
            except json.JSONDecodeError:
                continue
            if evt.get("usage"):
                usage = evt["usage"]
            if evt.get("timings"):
                timings = evt["timings"]
            choices = evt.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or ""
                rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if (txt or rc) and first_token_at is None:
                    first_token_at = time.perf_counter()
                if txt:
                    content_parts.append(txt)
                    chunks += 1
                if rc:
                    reasoning_parts.append(rc)
                    chunks += 1

    t1 = time.perf_counter()
    ttft = (first_token_at - t0) if first_token_at else (t1 - t0)
    decode_s = max(t1 - (first_token_at or t0), 1e-6)
    completion_tokens = (usage or {}).get("completion_tokens") or chunks
    prompt_tokens = (usage or {}).get("prompt_tokens") or 0

    decode_tps = (
        (timings or {}).get("predicted_per_second")
        or (completion_tokens / decode_s if completion_tokens else 0.0)
    )
    prefill_tps = (
        (timings or {}).get("prompt_per_second")
        or (prompt_tokens / ttft if prompt_tokens and ttft > 0 else 0.0)
    )

    result = {
        "ttft_s": round(ttft, 3),
        "total_s": round(t1 - t0, 3),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "prefill_tps": round(prefill_tps, 2),
        "decode_tps": round(decode_tps, 2),
        "has_reasoning": bool(reasoning_parts),
        "content_preview": "".join(content_parts)[:240],
        "usage": usage,
        "timings": timings,
    }
    if isinstance(timings, dict) and isinstance(timings.get("peak_memory"), (int, float)):
        result["peak_memory_gb"] = float(timings["peak_memory"])
    return result


def run_tool_check(url: str, model: str, api_key: str | None, max_tokens: int | None = 256) -> dict:
    payload: dict = {
        "model": model,
        "temperature": 0.0,
        "messages": [
            {"role": "user", "content": "Call get_weather for Phuket, Thailand."}
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get current weather for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ],
        "tool_choice": "auto",
    }
    if max_tokens and max_tokens > 0:
        payload["max_tokens"] = max_tokens
    resp = post_json(url, payload, api_key)
    msg = (resp.get("choices") or [{}])[0].get("message") or {}
    tool_calls = msg.get("tool_calls") or []
    ok = any((tc.get("function") or {}).get("name") == "get_weather" for tc in tool_calls)
    return {"passed": ok, "tool_calls": tool_calls}


def render_markdown_card(record: dict) -> str:
    """Render a clean, shareable Markdown result card with zero em dashes."""
    mode = record.get("mode", "quick")
    lines = [
        f"# Benchmark Result: {record['device']} / {record['model']}",
        "",
        f"- **Timestamp (UTC):** `{record['timestamp_utc']}`",
        f"- **Device:** `{record['device']}`",
        f"- **Engine:** {record['engine']}",
        f"- **Model:** `{record['model']}`",
        f"- **Mode:** `{mode}`",
        f"- **Platform:** {record['platform']} ({record['machine']})",
    ]
    if record.get("recipe"):
        lines.append(f"- **Recipe:** `{record['recipe']}`")

    if mode == "lab-gates":
        lg = record["lab_gates"]
        proof = lg["proof"]
        status = "PASS" if lg["passed"] else "FAIL"
        prefill_str = f"{proof['prefill']} tok/s" if proof.get("prefill") is not None else "n/a"
        lines.extend(
            [
                f"- **Overall Status:** **{status}** (`{proof['gates'] or 'none'}`)",
                f"- **Context / KV:** `{lg['ctx']}` ctx x `{lg['seqs']}` seqs (`{lg['kv_tokens']}` KV tokens)",
                f"- **Served Model ID:** `{proof.get('served') or 'n/a'}`",
                f"- **Cold Prefill:** {prefill_str}",
                f"- **Sustained Decode (30s):** {proof['tps']} tok/s",
                "",
                "## Lab Gates",
                "",
                "| Gate | Status | Details |",
                "| :--- | :--- | :--- |",
            ]
        )
        ev = lg.get("evidence") or {}
        for g in GATES:
            st = "PASS" if lg["ok"].get(g) else "FAIL"
            detail = _summarize_gate_evidence(g, ev.get(g) or {})
            lines.append(f"| `{g}` | {st} | {detail} |")
    else:
        gen = record["generation"]
        tool = record["tool_call_check"]
        lines.extend(
            [
                "",
                "## Quick Run Metrics",
                "",
                "| Metric | Value |",
                "| :--- | :--- |",
                f"| TTFT | {gen['ttft_s']} s |",
                f"| Total time | {gen['total_s']} s |",
                f"| Prefill | {gen['prefill_tps']} tok/s |",
                f"| Decode | {gen['decode_tps']} tok/s |",
                f"| Tokens (prompt -> completion) | {gen['prompt_tokens']} -> {gen['completion_tokens']} |",
                f"| Reasoning stream | {'yes' if gen['has_reasoning'] else 'no'} |",
                f"| Tool call check | {'PASS' if tool.get('passed') else 'FAIL'} |",
            ]
        )

    mem = record.get("memory") or (record.get("lab_gates") or {}).get("memory")
    if mem:
        lines.extend(["", "## Memory Telemetry", ""])
        if mem.get("timings_peak_memory_gb") is not None:
            lines.append(
                f"- **Server timings peak_memory:** {mem['timings_peak_memory_gb']} GB "
                f"({mem.get('timings_peak_memory_gib')} GiB)"
            )
        peak = mem.get("peak") or {}
        if peak.get("peak_server_footprint_gib") is not None:
            lines.append(
                f"- **Server peak footprint (Metal + CPU):** {peak['peak_server_footprint_gib']} GiB "
                f"(sampled {peak.get('samples', 0)}x)"
            )
        if peak.get("peak_host_wired_gib") is not None:
            lines.append(
                f"- **Host peak memory:** {peak.get('peak_host_used_est_gib', 'n/a')} GiB used est / "
                f"{peak['peak_host_wired_gib']} GiB wired"
            )
        after = mem.get("after") or {}
        host = after.get("host") or {}
        if host:
            total = host.get("total_gib", "n/a")
            used = host.get("used_est_gib", "n/a")
            wired = host.get("wired_gib", "n/a")
            lines.append(f"- **Host memory (post-run):** {used} GiB used est / {wired} GiB wired / {total} GiB total")
        if after.get("server_rss_gib") is not None:
            lines.append(f"- **Server RSS (PID {after.get('server_pid')}):** {after['server_rss_gib']} GiB")

    lines.append("")
    return "\n".join(lines)


def _summarize_gate_evidence(gate: str, ev: dict) -> str:
    if "error" in ev:
        return f"error: {ev['error']}"
    if gate == "load":
        return f"served `{ev.get('served')}` in {ev.get('seconds')}s"
    if gate == "chat":
        return f"finish_reason={ev.get('finish_reason')}, {ev.get('seconds')}s"
    if gate == "reasoning":
        return (
            f"thinking={ev.get('thinking_chars', 0)} chars, "
            f"think_leak={ev.get('has_think_tag_in_content')}, {ev.get('seconds')}s"
        )
    if gate == "tools":
        return f"turn1_ok={ev.get('turn1_ok')}, code={ev.get('code') or 'n/a'}"
    if gate == "context":
        return (
            f"prompt_tokens={ev.get('prompt_tokens')}/{ev.get('min_prompt_tokens')} min, "
            f"prefill={ev.get('prefill_tps')} tok/s, {ev.get('seconds')}s"
        )
    if gate == "speed":
        return (
            f"{ev.get('tps')} tok/s ({ev.get('tokens_in_window')} tok / {ev.get('window_s')}s, "
            f"counted={ev.get('counted')}, total={ev.get('tokens_total')} tok)"
        )
    return ""


def _load_recipe_defaults(recipe_path: str | None) -> dict:
    if not recipe_path:
        return {}
    return json.loads(Path(recipe_path).read_text(encoding="utf-8"))


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Benchmark a local OpenAI-compatible LLM server")
    p.add_argument("--device", help="Device slug (e.g. apple-m5-32gb, apple-m1-8gb, xiaomi-17-pro)")
    p.add_argument("--engine", help="Engine name & version (e.g. 'oMLX v0.8.6rc1')")
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", help="Model ID or alias (optional in --lab-gates mode)")
    p.add_argument("--api-key-env", default="OMLX_API_KEY", help="Env var holding API key (if required)")
    p.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Max tokens for quick mode (0 = uncapped; default 512 in quick mode, always uncapped in --lab-gates)",
    )
    p.add_argument("--lab-gates", action="store_true", help="Run all 6 local-ai-registry lab gates uncapped")
    p.add_argument("--ctx", type=int, default=None, help="Context window for --lab-gates (default from recipe or 131072)")
    p.add_argument("--seqs", type=int, default=None, help="Concurrency/seqs for --lab-gates (default from recipe or 1)")
    p.add_argument("--recipe", default=None, help="Optional benchnode recipe JSON to load defaults from")
    p.add_argument("--server-pid", type=int, default=None, help="Optional server PID for RSS telemetry")
    p.add_argument("--speed-window", type=float, default=30.0, help="Speed gate measurement window in seconds")
    p.add_argument("--out-dir", default="results")
    return p


def main(argv: list[str] | None = None) -> int:
    p = build_arg_parser()
    args = p.parse_args(argv)

    recipe = _load_recipe_defaults(args.recipe)
    ms = recipe.get("model_settings") or {}

    device = args.device or recipe.get("device")
    engine = args.engine or (
        f"{recipe['engine']} v{recipe['engine_version']}"
        if recipe.get("engine") and recipe.get("engine_version")
        else recipe.get("engine")
    )
    if not device or not engine:
        p.error("--device and --engine are required unless provided via --recipe")

    model = args.model or ms.get("model_alias") or recipe.get("model_repo")
    if not args.lab_gates and not model:
        p.error("--model is required in quick mode unless provided via --recipe")

    api_key = os.environ.get(args.api_key_env) or None
    now = dt.datetime.now(dt.timezone.utc)
    stamp = now.strftime("%Y%m%d-%H%M%SZ")

    if args.lab_gates:
        ctx = args.ctx or int(ms.get("max_context_window") or 131072)
        seqs = args.seqs or int(recipe.get("seqs") or 1)
        root_url = normalize_root_url(args.base_url)
        hints = [
            args.model,
            ms.get("model_alias"),
            recipe.get("model_repo"),
            recipe.get("model_repo", "").rsplit("/", 1)[-1] if recipe.get("model_repo") else None,
        ]
        print(f"[{device}] Running 6 lab gates via {engine} ({root_url}, ctx={ctx}, seqs={seqs})...")
        lab_result = run_lab_gates(
            root_url=root_url,
            ctx=ctx,
            seqs=seqs,
            api_key=api_key,
            model_hints=[h for h in hints if h],
            speed_window=args.speed_window,
            server_pid=args.server_pid,
        )
        served_label = lab_result["proof"].get("served") or model or "unknown"
        for g in GATES:
            print(f"  [{g}] {'PASS' if lab_result['ok'].get(g) else 'FAIL'}")
        print(
            f"  Overall: {'PASS' if lab_result['passed'] else 'FAIL'} | "
            f"Prefill: {lab_result['proof'].get('prefill')} tok/s | "
            f"Decode: {lab_result['proof'].get('tps')} tok/s"
        )
        slug = "".join(c if c.isalnum() or c in "-_" else "-" for c in f"{device}-{served_label}").lower()
        record: dict = {
            "timestamp_utc": now.isoformat(),
            "mode": "lab-gates",
            "device": device,
            "engine": engine,
            "model": served_label,
            "recipe": args.recipe,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "lab_gates": lab_result,
            "memory": lab_result["memory"],
        }
        exit_code = 0 if lab_result["passed"] else 1
    else:
        max_tokens = 512 if args.max_tokens is None else args.max_tokens
        chat_url = normalize_root_url(args.base_url) + "/v1/chat/completions"
        prompt = (
            "Write a clean, self-contained Python LRU cache with O(1) get and put using a doubly "
            "linked list (no OrderedDict), plus 3 concise unit tests."
        )
        print(f"[{device}] Benchmarking {model} via {engine} ({chat_url})...")
        mem_before = capture_memory_snapshot(args.server_pid)
        req_payload: dict = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
        }
        if max_tokens > 0:
            req_payload["max_tokens"] = max_tokens
        gen = stream_chat(chat_url, req_payload, api_key)
        print(
            f"  TTFT: {gen['ttft_s']}s | Prefill: {gen['prefill_tps']} tok/s | "
            f"Decode: {gen['decode_tps']} tok/s | Tokens: {gen['prompt_tokens']}->{gen['completion_tokens']}"
        )

        try:
            tool = run_tool_check(chat_url, model, api_key, max_tokens=256 if max_tokens > 0 else 0)
        except Exception as e:
            tool = {"passed": False, "error": str(e)}
        print(f"  Tool call check: {'PASS' if tool.get('passed') else 'FAIL'}")

        mem_after = capture_memory_snapshot(args.server_pid)
        memory: dict = {"before": mem_before, "after": mem_after}
        if gen.get("peak_memory_gb") is not None:
            memory["timings_peak_memory_gb"] = round(gen["peak_memory_gb"], 3)
            memory["timings_peak_memory_gib"] = round(gen["peak_memory_gb"] * 1e9 / (2**30), 2)

        slug = "".join(c if c.isalnum() or c in "-_" else "-" for c in f"{device}-{model}").lower()
        record = {
            "timestamp_utc": now.isoformat(),
            "mode": "quick",
            "device": device,
            "engine": engine,
            "model": model,
            "recipe": args.recipe,
            "max_tokens": max_tokens if max_tokens > 0 else None,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "generation": gen,
            "tool_call_check": tool,
            "memory": memory,
        }
        exit_code = 0

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{stamp}_{slug}.json"
    md_path = out_dir / f"{stamp}_{slug}.md"
    json_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown_card(record), encoding="utf-8")
    print(f"Saved: {json_path}")
    print(f"Saved: {md_path}")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
