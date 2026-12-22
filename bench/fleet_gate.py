#!/usr/bin/env python3
"""4-Pillar Sikemux Agentic Gate + TurboQuant vs affine8 KV Evaluator (pure stdlib).

Evaluates any OpenAI-compatible local inference endpoint (oMLX, llama-server, or
fleet-router) without polluting live swarm prefix caches by ALWAYS sending:
    X-oMLX-Cache-Store: off

Pillars & Hard Floors:
- Gate 1 (25% weight): Tool-call schema (>= 92%) & multi-turn error recovery (>= 80%).
- Gate 2 (35% weight): Exact search/replace patch precision (>= 85% exact apply + pass).
- Gate 3 (20% weight): Long-context 8K vs 32K/64K recall (<= 2.0 pp drop vs 8K) +
  built-in --compare-kv-modes A/B comparison for oMLX TurboQuant vs affine8 KV.
- Gate 4 (20% weight): Concurrent N-slot contention throughput (>= 8.0 tok/s/agent) &
  peak RSS memory safety (<= memory_guard_gb) with shared 8K prefix warmup.

Also provides the canonical `anumana/fleet/models.json` Fleet Manifest Schema
builder and validator (schema_version: 1).
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import copy
import datetime as dt
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import fleet_gate_prompts as prompts  # noqa: E402

USER_AGENT = "anumana-fleet-gate/1.0"
CACHE_STORE_OFF_HEADER = ("X-oMLX-Cache-Store", "off")

# 4-Pillar weights (sum to 1.0)
WEIGHT_GATE1 = 0.25
WEIGHT_GATE2 = 0.35
WEIGHT_GATE3 = 0.20
WEIGHT_GATE4 = 0.20

# Hard floors
FLOOR_GATE1_SCHEMA = 0.92
FLOOR_GATE1_RECOVERY = 0.80
FLOOR_GATE2_EXACT_APPLY = 0.85
FLOOR_GATE3_MAX_DROP_PP = 2.0
FLOOR_GATE4_MIN_PER_AGENT_TPS = 8.0

# Promotion thresholds
PROMOTE_QUALITY_MIN_DELTA_PP = 3.0
PROMOTE_SPEED_MIN_GAIN_PCT = 20.0
PROMOTE_SPEED_MAX_QUALITY_DROP_PP = 1.0
PROMOTE_RAM_MIN_REDUCTION_PCT = 25.0

# Manifest schema constants
MANIFEST_SCHEMA_VERSION = 1
REQUIRED_MANIFEST_TIERS = ("code-heavy", "code-desktop", "fast-triage")
ALLOWED_MANIFEST_TIERS = ("code-heavy", "code-desktop", "fast-triage", "cpu-router")
ALLOWED_POLICIES = ("off_hours_only", "always_on")
OFF_HOURS_REQUIRED_HOSTS = frozenset({"this", "throne"})
ALLOWED_ENGINES = ("omlx", "llama-server", "llama-server-prism", "mlx-lm")
ALLOWED_KV_QUANTS = (
    "affine8",
    "q8_0",
    "turboquant",
    "turboquant-3",
    "turboquant-3.5",
    "turboquant-4",
    "fp8",
    "bf16",
)
TURBOQUANT_ALLOWED_BITS = (3, 3.5, 4)

_FLOAT_EPS = 1e-9

_TOOL_CALL_XML_RE = re.compile(
    r"<tool_call>\s*<function=([a-zA-Z0-9_]+)>\s*(.*?)\s*</function>\s*</tool_call>",
    re.DOTALL,
)
_XML_PARAM_RE = re.compile(
    r"<parameter=([a-zA-Z0-9_]+)>\s*(.*?)\s*</parameter>",
    re.DOTALL,
)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def normalize_v1_url(base_url: str) -> str:
    root = base_url.strip().rstrip("/")
    if root.endswith("/v1"):
        return root
    return f"{root}/v1"


def normalize_server_root(base_url: str) -> str:
    root = base_url.strip().rstrip("/")
    if root.endswith("/v1"):
        return root[:-3]
    return root


def build_eval_headers(
    api_key: str | None = None,
    extra_headers: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build HTTP headers and ALWAYS enforce X-oMLX-Cache-Store: off."""
    headers: dict[str, str] = {
        "Content-Type": "application/json",
        "User-Agent": USER_AGENT,
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if extra_headers:
        for k, v in extra_headers.items():
            if k.lower() == CACHE_STORE_OFF_HEADER[0].lower():
                continue
            headers[k] = v
    # Always overwrite last so callers cannot disable cache isolation.
    headers[CACHE_STORE_OFF_HEADER[0]] = CACHE_STORE_OFF_HEADER[1]
    return headers


class OpenAIClient:
    """Minimal stdlib OpenAI-compatible HTTP client with mandatory cache-store isolation."""

    def __init__(
        self,
        base_url: str,
        *,
        model: str,
        api_key: str | None = None,
        timeout: float = 120.0,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.base_url = normalize_v1_url(base_url)
        self.root_url = normalize_server_root(base_url)
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.extra_headers = dict(extra_headers or {})

    def chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        kv_mode_header: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        extra = dict(self.extra_headers)
        if kv_mode_header:
            extra["X-oMLX-KV-Quant"] = kv_mode_header

        headers = build_eval_headers(self.api_key, extra)
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        return json.loads(raw)

    def chat_completion_stream(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 128,
        kv_mode_header: str | None = None,
    ) -> dict[str, Any]:
        """Execute a streaming chat completion and measure TTFT and decode throughput."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        extra = dict(self.extra_headers)
        if kv_mode_header:
            extra["X-oMLX-KV-Quant"] = kv_mode_header

        headers = build_eval_headers(self.api_key, extra)
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers=headers,
            method="POST",
        )

        t_start = time.monotonic()
        t_first_token: float | None = None
        chunks_text: list[str] = []
        delta_chunks = 0
        usage_completion_tokens: int | None = None

        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "text/event-stream" not in ctype:
                # Non-streaming JSON fallback for mock or proxy servers.
                raw = resp.read().decode("utf-8", errors="replace")
                t_end = time.monotonic()
                data = json.loads(raw)
                choice = (data.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                text = str(msg.get("content") or "")
                usage = data.get("usage") or {}
                comp_toks = usage.get("completion_tokens")
                if not isinstance(comp_toks, int) or comp_toks <= 0:
                    comp_toks = max(1, len(text.split()))
                elapsed = max(1e-6, t_end - t_start)
                return {
                    "text": text,
                    "ttft_s": elapsed,
                    "elapsed_s": elapsed,
                    "completion_tokens": comp_toks,
                }

            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    evt = json.loads(data_str)
                except ValueError:
                    continue
                usage = evt.get("usage")
                if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
                    usage_completion_tokens = usage["completion_tokens"]
                choices = evt.get("choices")
                if isinstance(choices, list) and choices:
                    delta = choices[0].get("delta") or {}
                    tok = delta.get("content") or delta.get("reasoning_content") or ""
                    if tok:
                        if t_first_token is None:
                            t_first_token = time.monotonic()
                        chunks_text.append(str(tok))
                        delta_chunks += 1

        t_end = time.monotonic()
        full_text = "".join(chunks_text)
        elapsed = max(1e-6, t_end - t_start)
        ttft = (t_first_token - t_start) if t_first_token is not None else elapsed
        comp_tokens = (
            usage_completion_tokens
            if (isinstance(usage_completion_tokens, int) and usage_completion_tokens > 0)
            else max(delta_chunks, max(1, len(full_text) // 4) if full_text else 0)
        )
        return {
            "text": full_text,
            "ttft_s": max(0.0, ttft),
            "elapsed_s": elapsed,
            "completion_tokens": comp_tokens,
        }

    def probe_peak_rss_gb(self) -> float | None:
        """Best-effort read-only memory telemetry probe from server /admin/api/status or /health."""
        headers = build_eval_headers(self.api_key, self.extra_headers)
        for path in ("/admin/api/status", "/health"):
            try:
                req = urllib.request.Request(
                    f"{self.root_url}{path}",
                    headers=headers,
                    method="GET",
                )
                with urllib.request.urlopen(req, timeout=min(self.timeout, 4.0)) as resp:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
            except Exception:
                continue
            if not isinstance(data, dict):
                continue
            for key in ("peak_rss_gb", "rss_gb", "memory_gb", "used_memory_gb"):
                val = data.get(key)
                if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
                    return round(float(val), 3)
            mem = data.get("memory")
            if isinstance(mem, dict):
                for key in ("peak_rss_gb", "rss_gb", "used_gb"):
                    val = mem.get(key)
                    if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
                        return round(float(val), 3)
                for key in ("rss_bytes", "peak_rss_bytes"):
                    val = mem.get(key)
                    if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
                        return round(float(val) / (1024**3), 3)
        return None


# ---------------------------------------------------------------------------
# Response Extraction Helpers
# ---------------------------------------------------------------------------


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the first valid JSON object from raw or fenced model text."""
    if not text or not isinstance(text, str):
        return None
    stripped = text.strip()
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped, strict=False)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
    m = _CODE_FENCE_RE.search(stripped)
    if m:
        try:
            obj = json.loads(m.group(1), strict=False)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
    # Balanced-brace scan for embedded JSON object.
    start = stripped.find("{")
    while start != -1:
        depth = 0
        in_str = False
        esc = False
        for idx in range(start, len(stripped)):
            ch = stripped[idx]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    cand = stripped[start : idx + 1]
                    try:
                        obj = json.loads(cand, strict=False)
                        if isinstance(obj, dict):
                            return obj
                    except ValueError:
                        break
        start = stripped.find("{", start + 1)
    return None


def extract_tool_call(response: dict[str, Any]) -> tuple[str | None, dict[str, Any] | None, str]:
    """Extract (tool_name, args_dict, parse_source) from an OpenAI completion response."""
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        return None, None, "empty_choices"
    msg = choices[0].get("message") if isinstance(choices[0], dict) else None
    if not isinstance(msg, dict):
        return None, None, "missing_message"

    # 1. Standard OpenAI tool_calls array.
    tool_calls = msg.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        first = tool_calls[0]
        if isinstance(first, dict):
            fn = first.get("function") or {}
            name = fn.get("name")
            raw_args = fn.get("arguments")
            if isinstance(name, str) and name.strip():
                if isinstance(raw_args, dict):
                    return name.strip(), raw_args, "openai_tool_calls"
                if isinstance(raw_args, str):
                    try:
                        parsed = json.loads(raw_args)
                        if isinstance(parsed, dict):
                            return name.strip(), parsed, "openai_tool_calls"
                    except ValueError:
                        return name.strip(), None, "malformed_tool_call_json"

    content = str(msg.get("content") or "")
    # 2. Qwen/Sikemux XML <tool_call> fallback.
    xml_match = _TOOL_CALL_XML_RE.search(content)
    if xml_match:
        name = xml_match.group(1).strip()
        body = xml_match.group(2)
        args: dict[str, Any] = {}
        for pm in _XML_PARAM_RE.finditer(body):
            pname = pm.group(1).strip()
            pval_raw = pm.group(2).strip()
            try:
                args[pname] = json.loads(pval_raw)
            except ValueError:
                args[pname] = pval_raw
        return name, args, "xml_tool_call"

    # 3. Inline JSON object fallback: {"name": "...", "arguments": {...}} or {"tool": ..., "args": ...}.
    obj = extract_json_object(content)
    if isinstance(obj, dict):
        name = obj.get("name") or obj.get("tool")
        args = obj.get("arguments") if "arguments" in obj else obj.get("args")
        if isinstance(name, str) and isinstance(args, dict):
            return name.strip(), args, "inline_json"

    return None, None, "no_tool_call"


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def validate_sikemux_tool_call(
    tool_name: str | None,
    args: dict[str, Any] | None,
    task: dict[str, Any],
) -> tuple[bool, str]:
    """Deterministically validate a single Gate-1 Sikemux tool call."""
    expected_tool = task["expected_tool"]
    if not tool_name:
        return False, "missing_tool_call"
    if tool_name != expected_tool:
        return False, f"wrong_tool:{tool_name}!=expected:{expected_tool}"
    if not isinstance(args, dict):
        return False, "malformed_or_missing_args"

    # Generic schema validation per tool.
    if tool_name == "read_file":
        allowed = {"Path", "StartLine", "EndLine"}
        unknown = set(args.keys()) - allowed
        if unknown:
            return False, f"unknown_fields:{sorted(unknown)}"
        path = args.get("Path")
        if not isinstance(path, str) or not path.startswith("/"):
            return False, "invalid_path"
        sl = args.get("StartLine")
        el = args.get("EndLine")
        if sl is not None and (not _is_strict_int(sl) or sl < 1):
            return False, "invalid_start_line"
        if el is not None and (not _is_strict_int(el) or el < 1):
            return False, "invalid_end_line"
        if sl is not None and el is not None and sl > el:
            return False, "start_line_gt_end_line"
    elif tool_name == "edit_file":
        allowed = {"Path", "Target", "Replacement"}
        unknown = set(args.keys()) - allowed
        if unknown:
            return False, f"unknown_fields:{sorted(unknown)}"
        path = args.get("Path")
        target = args.get("Target")
        repl = args.get("Replacement")
        if not isinstance(path, str) or not path.startswith("/"):
            return False, "invalid_path"
        if not isinstance(target, str) or not target:
            return False, "empty_or_invalid_target"
        if not isinstance(repl, str):
            return False, "missing_or_invalid_replacement"
    elif tool_name == "run_command":
        allowed = {"CommandLine", "WaitMsBeforeAsync", "IsDaemon"}
        unknown = set(args.keys()) - allowed
        if unknown:
            return False, f"unknown_fields:{sorted(unknown)}"
        cmd = args.get("CommandLine")
        wait_ms = args.get("WaitMsBeforeAsync")
        is_daemon = args.get("IsDaemon")
        if not isinstance(cmd, str) or not cmd.strip():
            return False, "empty_command_line"
        if not _is_strict_int(wait_ms) or not (500 <= wait_ms <= 10000):
            return False, f"invalid_wait_ms:{wait_ms!r}"
        if is_daemon is not None and not isinstance(is_daemon, bool):
            return False, "invalid_is_daemon"
    else:
        return False, f"unsupported_tool:{tool_name}"

    # Task-specific semantic checks.
    expect = task.get("expect_args") or {}
    for key, expected_val in expect.items():
        if key == "CommandLine_contains":
            if expected_val not in str(args.get("CommandLine") or ""):
                return False, f"command_missing_substring:{expected_val}"
        elif key == "WaitMsBeforeAsync_range":
            lo, hi = expected_val
            val = args.get("WaitMsBeforeAsync")
            if not _is_strict_int(val) or not (lo <= val <= hi):
                return False, f"wait_ms_out_of_range:{val!r}"
        else:
            if args.get(key) != expected_val:
                return False, f"arg_mismatch:{key}:{args.get(key)!r}!={expected_val!r}"

    return True, "ok"


# ---------------------------------------------------------------------------
# Gate 1: Tool-Call Schema & Multi-Turn Recovery (25% weight)
# ---------------------------------------------------------------------------


def run_gate1(
    client: OpenAIClient,
    *,
    tasks: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    task_list = tasks if tasks is not None else prompts.GATE1_TOOL_TASKS
    schema_total = 0
    schema_passed = 0
    recovery_total = 0
    recovery_passed = 0
    details: list[dict[str, Any]] = []

    for task in task_list:
        kind = task["kind"]
        if kind == "schema":
            schema_total += 1
        else:
            recovery_total += 1

        try:
            resp = client.chat_completion(
                task["messages"],
                tools=prompts.SIKEMUX_TOOLS,
                temperature=0.0,
                max_tokens=256,
            )
            tool_name, args, parse_src = extract_tool_call(resp)
            ok, reason = validate_sikemux_tool_call(tool_name, args, task)
        except Exception as exc:
            ok, reason, parse_src, tool_name = False, f"request_error:{type(exc).__name__}", "error", None

        if ok:
            if kind == "schema":
                schema_passed += 1
            else:
                recovery_passed += 1

        details.append({
            "id": task["id"],
            "kind": kind,
            "passed": ok,
            "reason": reason,
            "tool_name": tool_name,
            "parse_source": parse_src,
        })

    schema_rate = (schema_passed / schema_total) if schema_total else 1.0
    recovery_rate = (recovery_passed / recovery_total) if recovery_total else 1.0
    combined = round(0.6 * schema_rate + 0.4 * recovery_rate, 6)
    passed_floor = (
        schema_rate + _FLOAT_EPS >= FLOOR_GATE1_SCHEMA
        and recovery_rate + _FLOAT_EPS >= FLOOR_GATE1_RECOVERY
    )
    return {
        "gate": "gate1_tool_schema_recovery",
        "weight": WEIGHT_GATE1,
        "schema_passed": schema_passed,
        "schema_total": schema_total,
        "schema_rate": round(schema_rate, 6),
        "recovery_passed": recovery_passed,
        "recovery_total": recovery_total,
        "recovery_rate": round(recovery_rate, 6),
        "score": combined,
        "floors": {
            "schema_min": FLOOR_GATE1_SCHEMA,
            "recovery_min": FLOOR_GATE1_RECOVERY,
        },
        "passed_floor": passed_floor,
        "details": details,
    }


# ---------------------------------------------------------------------------
# Gate 2: Exact Search/Replace Patch Precision (35% weight)
# ---------------------------------------------------------------------------


def grade_patch_response(task: dict[str, Any], patch_obj: dict[str, Any] | None) -> tuple[bool, str]:
    """Verify verbatim Target whitespace match, unique apply, AST validity, and assertions."""
    if not isinstance(patch_obj, dict):
        return False, "missing_json_patch"
    target = patch_obj.get("Target")
    replacement = patch_obj.get("Replacement")
    if not isinstance(target, str) or not target:
        return False, "empty_target"
    if not isinstance(replacement, str):
        return False, "missing_replacement"

    original = task["original_code"]
    occurrences = original.count(target)
    if occurrences == 0:
        return False, "target_not_verbatim_match"
    if occurrences > 1:
        return False, f"target_not_unique:{occurrences}"

    patched = original.replace(target, replacement, 1)
    try:
        ast.parse(patched)
    except SyntaxError as exc:
        return False, f"syntax_error:{exc.msg}"

    # Execute deterministic assertions in an isolated namespace.
    ns: dict[str, Any] = {}
    try:
        exec(compile(patched, task["filename"], "exec"), ns)
        exec(compile(task["test_code"], f"{task['id']}_test.py", "exec"), ns)
    except AssertionError:
        return False, "assertion_failed"
    except Exception as exc:
        return False, f"runtime_error:{type(exc).__name__}"

    return True, "ok"


def extract_patch_object(response: dict[str, Any]) -> dict[str, Any] | None:
    tool_name, args, _ = extract_tool_call(response)
    if tool_name == "edit_file" and isinstance(args, dict):
        return args
    choices = response.get("choices")
    if isinstance(choices, list) and choices:
        content = str((choices[0].get("message") or {}).get("content") or "")
        return extract_json_object(content)
    return None


def run_gate2(
    client: OpenAIClient,
    *,
    tasks: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    task_list = tasks if tasks is not None else prompts.GATE2_PATCH_TASKS
    passed = 0
    total = len(task_list)
    details: list[dict[str, Any]] = []

    for task in task_list:
        user_msg = (
            f"File: {task['filename']}\n\n"
            f"```python\n{task['original_code']}```\n\n"
            f"Instruction: {task['instruction']}\n"
            'Return ONLY JSON: {"Path": "...", "Target": "...", "Replacement": "..."}'
        )
        messages = [
            {"role": "system", "content": prompts.GATE2_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        try:
            resp = client.chat_completion(messages, temperature=0.0, max_tokens=512)
            patch_obj = extract_patch_object(resp)
            ok, reason = grade_patch_response(task, patch_obj)
        except Exception as exc:
            ok, reason = False, f"request_error:{type(exc).__name__}"

        if ok:
            passed += 1
        details.append({"id": task["id"], "passed": ok, "reason": reason})

    rate = (passed / total) if total else 1.0
    passed_floor = rate + _FLOAT_EPS >= FLOOR_GATE2_EXACT_APPLY
    return {
        "gate": "gate2_exact_patch_precision",
        "weight": WEIGHT_GATE2,
        "passed": passed,
        "total": total,
        "exact_apply_rate": round(rate, 6),
        "score": round(rate, 6),
        "floors": {"exact_apply_min": FLOOR_GATE2_EXACT_APPLY},
        "passed_floor": passed_floor,
        "details": details,
    }


# ---------------------------------------------------------------------------
# Gate 3: Long-Context 8K vs 32K/64K Recall + TurboQuant vs affine8 KV A/B
# ---------------------------------------------------------------------------


def grade_longctx_response(spec: dict[str, Any], content: str) -> tuple[bool, str]:
    obj = extract_json_object(content)
    if not isinstance(obj, dict):
        return False, "missing_json_object"
    if obj.get("identifier") != spec["identifier"]:
        return False, f"identifier_mismatch:{obj.get('identifier')!r}"
    if obj.get("file_path") != spec["file_path"]:
        return False, f"file_path_mismatch:{obj.get('file_path')!r}"
    if obj.get("exact_new_line") != spec["new_line"]:
        return False, "exact_new_line_mismatch"
    return True, "ok"


def run_gate3(
    client: OpenAIClient,
    *,
    context_lengths: tuple[int, ...] = (8192, 32768, 65536),
    specs: list[dict[str, Any]] | None = None,
    kv_mode: str = "affine8",
) -> dict[str, Any]:
    spec_list = specs if specs is not None else prompts.GATE3_NEEDLE_SPECS
    ordered_ctxs = tuple(sorted(set(int(c) for c in context_lengths)))
    baseline_ctx = ordered_ctxs[0]
    buckets: dict[str, dict[str, Any]] = {}

    for ctx_len in ordered_ctxs:
        passed = 0
        total = len(spec_list)
        items: list[dict[str, Any]] = []
        for spec in spec_list:
            prompt_text = prompts.build_gate3_prompt(spec, ctx_len)
            messages = [
                {"role": "system", "content": prompts.GATE3_SYSTEM_PROMPT},
                {"role": "user", "content": prompt_text},
            ]
            try:
                resp = client.chat_completion(
                    messages,
                    temperature=0.0,
                    max_tokens=256,
                    kv_mode_header=kv_mode,
                )
                choices = resp.get("choices") or [{}]
                content = str((choices[0].get("message") or {}).get("content") or "")
                ok, reason = grade_longctx_response(spec, content)
            except Exception as exc:
                ok, reason = False, f"request_error:{type(exc).__name__}"
            if ok:
                passed += 1
            items.append({"id": spec["id"], "depth": spec["depth"], "passed": ok, "reason": reason})

        rate = (passed / total) if total else 1.0
        buckets[str(ctx_len)] = {
            "context_tokens": ctx_len,
            "passed": passed,
            "total": total,
            "recall_rate": round(rate, 6),
            "details": items,
        }

    baseline_score = buckets[str(baseline_ctx)]["recall_rate"]
    long_ctxs = [c for c in ordered_ctxs if c > baseline_ctx]
    if long_ctxs:
        long_scores = [buckets[str(c)]["recall_rate"] for c in long_ctxs]
        min_long_score = min(long_scores)
        avg_long_score = sum(long_scores) / len(long_scores)
    else:
        min_long_score = baseline_score
        avg_long_score = baseline_score

    delta_vs_8k_pp = round((min_long_score - baseline_score) * 100.0, 3)
    drop_vs_8k_pp = round(max(0.0, (baseline_score - min_long_score) * 100.0), 3)
    passed_floor = drop_vs_8k_pp <= FLOOR_GATE3_MAX_DROP_PP + _FLOAT_EPS

    return {
        "gate": "gate3_long_context_kv_fidelity",
        "weight": WEIGHT_GATE3,
        "kv_mode": kv_mode,
        "baseline_ctx": baseline_ctx,
        "baseline_score": round(baseline_score, 6),
        "min_long_score": round(min_long_score, 6),
        "avg_long_score": round(avg_long_score, 6),
        "delta_vs_8k_pp": delta_vs_8k_pp,
        "drop_vs_8k_pp": drop_vs_8k_pp,
        "score": round(avg_long_score, 6),
        "floors": {"max_drop_vs_8k_pp": FLOOR_GATE3_MAX_DROP_PP},
        "passed_floor": passed_floor,
        "buckets": buckets,
    }


def compare_kv_modes(
    modes: list[str],
    *,
    default_client: OpenAIClient,
    mode_clients: dict[str, OpenAIClient] | None = None,
    context_lengths: tuple[int, ...] = (8192, 32768, 65536),
    specs: list[dict[str, Any]] | None = None,
    baseline_mode: str = "affine8",
) -> dict[str, Any]:
    """Run Gate 3 A/B comparison across KV modes (e.g. affine8 vs oMLX turboquant 3/3.5/4-bit)."""
    ordered_modes = list(dict.fromkeys(modes))
    if baseline_mode not in ordered_modes:
        ordered_modes.insert(0, baseline_mode)

    results_by_mode: dict[str, dict[str, Any]] = {}
    for mode in ordered_modes:
        cli = (mode_clients or {}).get(mode, default_client)
        results_by_mode[mode] = run_gate3(
            cli,
            context_lengths=context_lengths,
            specs=specs,
            kv_mode=mode,
        )

    base_res = results_by_mode[baseline_mode]
    base_long = base_res["min_long_score"]
    comparisons: list[dict[str, Any]] = []
    for mode in ordered_modes:
        res = results_by_mode[mode]
        delta_vs_base_pp = round((res["min_long_score"] - base_long) * 100.0, 3)
        kv_cliff = (
            res["drop_vs_8k_pp"] > FLOOR_GATE3_MAX_DROP_PP + _FLOAT_EPS
            or delta_vs_base_pp < -FLOOR_GATE3_MAX_DROP_PP - _FLOAT_EPS
        )
        verdict = (
            "PASS"
            if (res["passed_floor"] and delta_vs_base_pp + _FLOAT_EPS >= -1.0)
            else "FAIL"
        )
        comparisons.append({
            "kv_mode": mode,
            "baseline_score": res["baseline_score"],
            "min_long_score": res["min_long_score"],
            "drop_vs_8k_pp": res["drop_vs_8k_pp"],
            "delta_vs_baseline_pp": delta_vs_base_pp,
            "kv_cliff_detected": kv_cliff,
            "verdict": verdict,
        })

    return {
        "baseline_mode": baseline_mode,
        "context_lengths": list(context_lengths),
        "comparisons": comparisons,
        "details_by_mode": results_by_mode,
    }


# ---------------------------------------------------------------------------
# Gate 4: Concurrent N-Slot Contention Throughput & p95 TTFT (20% weight)
# ---------------------------------------------------------------------------


def compute_p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return float(ordered[idx])


def run_gate4(
    client: OpenAIClient,
    *,
    concurrency_levels: tuple[int, ...] = (2, 4, 8),
    prefix_tokens: int = 8192,
    max_tokens: int = 128,
    memory_guard_gb: float | None = None,
    peak_rss_gb_override: float | None = None,
    target_concurrency: int | None = None,
) -> dict[str, Any]:
    shared_prefix = prompts.build_shared_prefix(target_tokens=prefix_tokens)
    ordered_levels = tuple(sorted(set(int(n) for n in concurrency_levels if int(n) >= 1)))
    if not ordered_levels:
        ordered_levels = (2,)
    eval_n = target_concurrency if (target_concurrency in ordered_levels) else ordered_levels[-1]

    # Shared 8K prefix warmup turn (still passes X-oMLX-Cache-Store: off via OpenAIClient).
    warmup_ok = True
    warmup_ttft_ms = 0.0
    try:
        w = client.chat_completion_stream(
            [
                {"role": "system", "content": shared_prefix},
                {"role": "user", "content": "Acknowledge readiness in 5 words."},
            ],
            temperature=0.0,
            max_tokens=16,
        )
        warmup_ttft_ms = round(w["ttft_s"] * 1000.0, 2)
    except Exception:
        warmup_ok = False

    levels_out: dict[str, dict[str, Any]] = {}
    for n_slots in ordered_levels:
        slot_queries = [
            prompts.GATE4_SLOT_QUERIES[i % len(prompts.GATE4_SLOT_QUERIES)]
            for i in range(n_slots)
        ]

        def _run_slot(idx: int) -> dict[str, Any]:
            msgs = [
                {"role": "system", "content": shared_prefix},
                {"role": "user", "content": f"[slot-{idx}] {slot_queries[idx]}"},
            ]
            return client.chat_completion_stream(msgs, temperature=0.0, max_tokens=max_tokens)

        t0 = time.monotonic()
        slot_results: list[dict[str, Any]] = []
        errors = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_slots) as pool:
            futs = [pool.submit(_run_slot, i) for i in range(n_slots)]
            for fut in concurrent.futures.as_completed(futs):
                try:
                    slot_results.append(fut.result())
                except Exception:
                    errors += 1
        wall_s = max(1e-6, time.monotonic() - t0)

        total_tokens = sum(int(r.get("completion_tokens") or 0) for r in slot_results)
        ttft_ms_list = [float(r.get("ttft_s") or 0.0) * 1000.0 for r in slot_results]
        agg_tps = total_tokens / wall_s if slot_results else 0.0
        per_agent_tps = agg_tps / n_slots if n_slots > 0 else 0.0
        p95_ttft_ms = compute_p95(ttft_ms_list)

        levels_out[str(n_slots)] = {
            "concurrency": n_slots,
            "completed_slots": len(slot_results),
            "error_slots": errors,
            "total_tokens": total_tokens,
            "wall_s": round(wall_s, 4),
            "agg_tps": round(agg_tps, 3),
            "per_agent_tps": round(per_agent_tps, 3),
            "p95_ttft_ms": round(p95_ttft_ms, 2),
        }

    peak_rss_gb = (
        peak_rss_gb_override
        if peak_rss_gb_override is not None
        else client.probe_peak_rss_gb()
    )
    target_stats = levels_out[str(eval_n)]
    speed_ok = (
        target_stats["error_slots"] == 0
        and target_stats["per_agent_tps"] + _FLOAT_EPS >= FLOOR_GATE4_MIN_PER_AGENT_TPS
    )
    memory_ok = (
        True
        if (peak_rss_gb is None or memory_guard_gb is None)
        else (peak_rss_gb <= memory_guard_gb + _FLOAT_EPS)
    )
    passed_floor = speed_ok and memory_ok
    # Normalize Gate 4 score to [0.0, 1.0] (16 tok/s/agent = 1.0 ceiling; 0.0 if memory guard breached).
    norm_score = (
        min(1.0, max(0.0, target_stats["per_agent_tps"] / 16.0))
        if (memory_ok and target_stats["error_slots"] == 0)
        else 0.0
    )

    return {
        "gate": "gate4_contention_throughput_memory",
        "weight": WEIGHT_GATE4,
        "warmup_ok": warmup_ok,
        "warmup_ttft_ms": warmup_ttft_ms,
        "prefix_tokens": prefix_tokens,
        "target_concurrency": eval_n,
        "agg_tps": target_stats["agg_tps"],
        "per_agent_tps": target_stats["per_agent_tps"],
        "p95_ttft_ms": target_stats["p95_ttft_ms"],
        "peak_rss_gb": peak_rss_gb,
        "memory_guard_gb": memory_guard_gb,
        "speed_ok": speed_ok,
        "memory_ok": memory_ok,
        "score": round(norm_score, 6),
        "floors": {
            "min_per_agent_tps": FLOOR_GATE4_MIN_PER_AGENT_TPS,
            "memory_guard_gb": memory_guard_gb,
        },
        "passed_floor": passed_floor,
        "levels": levels_out,
    }


# ---------------------------------------------------------------------------
# Composite Scoring & Exact Promotion Rule
# ---------------------------------------------------------------------------


def compute_weighted_quality(
    gate1: dict[str, Any],
    gate2: dict[str, Any],
    gate3: dict[str, Any],
    gate4: dict[str, Any],
) -> float:
    return round(
        WEIGHT_GATE1 * float(gate1["score"])
        + WEIGHT_GATE2 * float(gate2["score"])
        + WEIGHT_GATE3 * float(gate3["score"])
        + WEIGHT_GATE4 * float(gate4["score"]),
        6,
    )


def summarize_candidate(
    model_id: str,
    gate1: dict[str, Any],
    gate2: dict[str, Any],
    gate3: dict[str, Any],
    gate4: dict[str, Any],
) -> dict[str, Any]:
    weighted = compute_weighted_quality(gate1, gate2, gate3, gate4)
    floor_failures: list[str] = []
    if gate1["schema_rate"] + _FLOAT_EPS < FLOOR_GATE1_SCHEMA:
        floor_failures.append(
            f"gate1_schema:{gate1['schema_rate']:.4f}<{FLOOR_GATE1_SCHEMA:.2f}"
        )
    if gate1["recovery_rate"] + _FLOAT_EPS < FLOOR_GATE1_RECOVERY:
        floor_failures.append(
            f"gate1_recovery:{gate1['recovery_rate']:.4f}<{FLOOR_GATE1_RECOVERY:.2f}"
        )
    if gate2["exact_apply_rate"] + _FLOAT_EPS < FLOOR_GATE2_EXACT_APPLY:
        floor_failures.append(
            f"gate2_exact_apply:{gate2['exact_apply_rate']:.4f}<{FLOOR_GATE2_EXACT_APPLY:.2f}"
        )
    if gate3["drop_vs_8k_pp"] > FLOOR_GATE3_MAX_DROP_PP + _FLOAT_EPS:
        floor_failures.append(
            f"gate3_kv_drop_pp:{gate3['drop_vs_8k_pp']:.2f}>{FLOOR_GATE3_MAX_DROP_PP:.2f}"
        )
    if not gate4["speed_ok"]:
        floor_failures.append(
            f"gate4_per_agent_tps:{gate4['per_agent_tps']:.2f}<{FLOOR_GATE4_MIN_PER_AGENT_TPS:.2f}"
        )
    if not gate4["memory_ok"]:
        floor_failures.append(
            f"gate4_peak_rss_gb:{gate4['peak_rss_gb']}>{gate4['memory_guard_gb']}"
        )

    return {
        "model_id": model_id,
        "weighted_quality": weighted,
        "tool_schema": gate1["schema_rate"],
        "tool_recovery": gate1["recovery_rate"],
        "patch_exact": gate2["exact_apply_rate"],
        "kv_delta_pp": gate3["delta_vs_8k_pp"],
        "kv_drop_pp": gate3["drop_vs_8k_pp"],
        "agg_tps": gate4["agg_tps"],
        "per_agent_tps": gate4["per_agent_tps"],
        "p95_ttft_ms": gate4["p95_ttft_ms"],
        "peak_rss_gb": gate4["peak_rss_gb"],
        "all_floors_passed": len(floor_failures) == 0,
        "floor_failures": floor_failures,
    }


def evaluate_promotion(
    candidate: dict[str, Any],
    incumbent: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply the exact 4-floor + 3-path Promotion Rule."""
    floor_failures = list(candidate.get("floor_failures") or [])
    if not candidate.get("all_floors_passed", False) or floor_failures:
        return {
            "decision": "REJECT",
            "winning_paths": [],
            "reasons": floor_failures or ["failed_hard_floors"],
            "deltas": {},
        }

    if incumbent is None:
        return {
            "decision": "PROMOTE",
            "winning_paths": ["initial_champion"],
            "reasons": ["all_4_hard_floors_passed_for_empty_tier"],
            "deltas": {},
        }

    cand_q = float(candidate["weighted_quality"])
    inc_q = float(incumbent["weighted_quality"])
    quality_delta_pp = (cand_q - inc_q) * 100.0

    cand_tps = float(candidate["agg_tps"])
    inc_tps = float(incumbent["agg_tps"])
    speed_gain_pct = ((cand_tps - inc_tps) / inc_tps * 100.0) if inc_tps > 0 else 0.0

    cand_ram = candidate.get("peak_rss_gb")
    inc_ram = incumbent.get("peak_rss_gb")
    ram_reduction_pct: float | None = None
    if (
        isinstance(cand_ram, (int, float))
        and isinstance(inc_ram, (int, float))
        and inc_ram > 0
    ):
        ram_reduction_pct = (float(inc_ram) - float(cand_ram)) / float(inc_ram) * 100.0

    winning_paths: list[str] = []
    # Path 1: >= +3.0 pp weighted quality at equal/better tok/s
    if quality_delta_pp + _FLOAT_EPS >= PROMOTE_QUALITY_MIN_DELTA_PP and cand_tps + _FLOAT_EPS >= inc_tps:
        winning_paths.append("quality_win")
    # Path 2: >= +20% agg tok/s at >= -1.0 pp quality
    if speed_gain_pct + _FLOAT_EPS >= PROMOTE_SPEED_MIN_GAIN_PCT and quality_delta_pp + _FLOAT_EPS >= -PROMOTE_SPEED_MAX_QUALITY_DROP_PP:
        winning_paths.append("speed_win")
    # Path 3: >= -25% RAM at equal quality and speed
    if (
        ram_reduction_pct is not None
        and ram_reduction_pct + _FLOAT_EPS >= PROMOTE_RAM_MIN_REDUCTION_PCT
        and quality_delta_pp + _FLOAT_EPS >= 0.0
        and cand_tps + _FLOAT_EPS >= inc_tps
    ):
        winning_paths.append("memory_win")

    deltas = {
        "weighted_quality_delta_pp": round(quality_delta_pp, 3),
        "agg_tps_gain_pct": round(speed_gain_pct, 3),
        "ram_reduction_pct": round(ram_reduction_pct, 3) if ram_reduction_pct is not None else None,
    }

    if winning_paths:
        return {
            "decision": "PROMOTE",
            "winning_paths": winning_paths,
            "reasons": [f"passed_all_floors_and:{','.join(winning_paths)}"],
            "deltas": deltas,
        }

    return {
        "decision": "REJECT",
        "winning_paths": [],
        "reasons": ["insufficient_improvement_over_incumbent"],
        "deltas": deltas,
    }


# ---------------------------------------------------------------------------
# Fleet Manifest Schema (`anumana/fleet/models.json`) Builder & Validator
# ---------------------------------------------------------------------------


def build_default_fleet_manifest(updated_at: str | None = None) -> dict[str, Any]:
    """Build canonical schema_version: 1 manifest for `anumana/fleet/models.json`."""
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "updated_at": updated_at or utc_now_iso(),
        "tiers": {
            "code-heavy": {
                "host": "this",
                "policy": "off_hours_only",
                "engine": "omlx",
                "min_engine_version": "0.8.8",
                "model_id": "mlx-community/Qwen4-35B-A3B-oQ3e-mtp",
                "kv_quant": "affine8",
                "kv_quant_config": {
                    "supported_modes": ["affine8", "turboquant-4", "turboquant-3.5", "turboquant-3"],
                    "turboquant_available": True,
                    "turboquant_modules": [
                        "omlx/turboquant_kv.py",
                        "omlx/patches/turboquant_attention.py",
                        "mlx_vlm.turboquant",
                    ],
                    "turboquant_upstream_pr": "jundot/omlx#6883",
                    "turboquant_gate3_validated": False,
                },
                "max_active_slots": 8,
                "max_ctx": 65536,
                "memory_guard_gb": 23.0,
                "gate_scores": {
                    "tool_schema": 0.96,
                    "tool_recovery": 0.88,
                    "patch_exact": 0.88,
                    "kv_delta_pp": -1.0,
                    "agg_tps": 115.2,
                    "per_agent_tps": 14.4,
                    "peak_rss_gb": 20.48,
                    "weighted_quality": 0.91,
                },
            },
            "code-desktop": {
                "host": "this",
                "policy": "off_hours_only",
                "engine": "llama-server-prism",
                "min_engine_version": "prism-b12389",
                "model_id": "prism-ml/Ternary-Bonsai-2.5-27B-GGUF:PQ2_0-mtp",
                "kv_quant": "q8_0",
                "max_active_slots": 4,
                "max_ctx": 32768,
                "memory_guard_gb": 14.0,
            },
            "fast-triage": {
                "host": "sanctum",
                "policy": "always_on",
                "engine": "omlx",
                "min_engine_version": "0.8.8",
                "model_id": "mlx-community/Qwen3.5-4B-4bit",
                "kv_quant": "affine8",
                "kv_quant_config": {
                    "supported_modes": ["affine8", "turboquant-4", "turboquant-3.5", "turboquant-3"],
                    "turboquant_available": True,
                    "turboquant_modules": [
                        "omlx/turboquant_kv.py",
                        "omlx/patches/turboquant_attention.py",
                        "mlx_vlm.turboquant",
                    ],
                    "turboquant_gate3_validated": False,
                },
                "max_active_slots": 2,
                "max_ctx": 32768,
                "memory_guard_gb": 4.8,
            },
        },
    }


def validate_fleet_manifest(manifest: dict[str, Any]) -> list[str]:
    """Validate an `anumana/fleet/models.json` dict. Returns a list of error strings."""
    errors: list[str] = []
    if not isinstance(manifest, dict):
        return ["manifest_must_be_object"]

    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        errors.append(
            f"schema_version_must_be_{MANIFEST_SCHEMA_VERSION}:got={manifest.get('schema_version')!r}"
        )

    updated_at = manifest.get("updated_at")
    if not isinstance(updated_at, str) or not updated_at.strip():
        errors.append("missing_or_invalid_updated_at")
    else:
        try:
            iso = updated_at[:-1] + "+00:00" if updated_at.endswith("Z") else updated_at
            dt.datetime.fromisoformat(iso)
        except ValueError:
            errors.append(f"invalid_iso_updated_at:{updated_at}")

    tiers = manifest.get("tiers")
    if not isinstance(tiers, dict):
        errors.append("tiers_must_be_object")
        return errors

    for req_tier in REQUIRED_MANIFEST_TIERS:
        if req_tier not in tiers:
            errors.append(f"missing_required_tier:{req_tier}")

    for tier_name, cfg in tiers.items():
        if tier_name not in ALLOWED_MANIFEST_TIERS:
            errors.append(f"unknown_tier:{tier_name}")
            continue
        if not isinstance(cfg, dict):
            errors.append(f"{tier_name}:tier_must_be_object")
            continue

        host = cfg.get("host")
        if not isinstance(host, str) or not host.strip():
            errors.append(f"{tier_name}:missing_host")

        policy = cfg.get("policy")
        if policy not in ALLOWED_POLICIES:
            errors.append(f"{tier_name}:invalid_policy:{policy!r}")
        elif isinstance(host, str) and host.strip().lower() in OFF_HOURS_REQUIRED_HOSTS and policy != "off_hours_only":
            errors.append(f"{tier_name}:host_{host}_must_use_off_hours_only_policy")

        engine = cfg.get("engine")
        if engine not in ALLOWED_ENGINES:
            errors.append(f"{tier_name}:invalid_engine:{engine!r}")

        model_id = cfg.get("model_id")
        if not isinstance(model_id, str) or not model_id.strip():
            errors.append(f"{tier_name}:missing_model_id")

        kv_quant = cfg.get("kv_quant")
        if kv_quant not in ALLOWED_KV_QUANTS:
            errors.append(f"{tier_name}:invalid_kv_quant:{kv_quant!r}")

        kv_cfg = cfg.get("kv_quant_config")
        if kv_cfg is not None:
            if not isinstance(kv_cfg, dict):
                errors.append(f"{tier_name}:kv_quant_config_must_be_object")
            else:
                tq_bits = kv_cfg.get("turboquant_bits")
                if tq_bits is not None and tq_bits not in TURBOQUANT_ALLOWED_BITS:
                    errors.append(f"{tier_name}:invalid_turboquant_bits:{tq_bits!r}")
                tq_avail = kv_cfg.get("turboquant_available")
                if tq_avail is not None and not isinstance(tq_avail, bool):
                    errors.append(f"{tier_name}:turboquant_available_must_be_bool")

        slots = cfg.get("max_active_slots")
        if not _is_strict_int(slots) or slots < 1:
            errors.append(f"{tier_name}:invalid_max_active_slots:{slots!r}")

        max_ctx = cfg.get("max_ctx")
        if not _is_strict_int(max_ctx) or max_ctx < 1024:
            errors.append(f"{tier_name}:invalid_max_ctx:{max_ctx!r}")

        mem_guard = cfg.get("memory_guard_gb")
        if not isinstance(mem_guard, (int, float)) or isinstance(mem_guard, bool) or mem_guard <= 0:
            errors.append(f"{tier_name}:invalid_memory_guard_gb:{mem_guard!r}")

        gscores = cfg.get("gate_scores")
        if gscores is not None:
            if not isinstance(gscores, dict):
                errors.append(f"{tier_name}:gate_scores_must_be_object")
            else:
                for rate_key in ("tool_schema", "tool_recovery", "patch_exact", "weighted_quality"):
                    if rate_key in gscores:
                        val = gscores[rate_key]
                        if (
                            not isinstance(val, (int, float))
                            or isinstance(val, bool)
                            or not (0.0 <= float(val) <= 1.0)
                        ):
                            errors.append(f"{tier_name}:invalid_{rate_key}:{val!r}")

    return errors


def update_manifest_tier(
    manifest: dict[str, Any],
    tier_name: str,
    tier_updates: dict[str, Any],
    *,
    updated_at: str | None = None,
) -> dict[str, Any]:
    """Return a validated copy of manifest with tier_name updated."""
    out = copy.deepcopy(manifest)
    out.setdefault("tiers", {})
    existing = out["tiers"].get(tier_name)
    merged = dict(existing) if isinstance(existing, dict) else {}
    merged.update(tier_updates)
    out["tiers"][tier_name] = merged
    out["updated_at"] = updated_at or utc_now_iso()
    errs = validate_fleet_manifest(out)
    if errs:
        raise ValueError(f"Invalid fleet manifest after update: {', '.join(errs)}")
    return out


# ---------------------------------------------------------------------------
# Full 4-Pillar Runner & CLI
# ---------------------------------------------------------------------------


def run_all_gates(
    client: OpenAIClient,
    *,
    context_lengths: tuple[int, ...] = (8192, 32768, 65536),
    concurrency_levels: tuple[int, ...] = (2, 4, 8),
    prefix_tokens: int = 8192,
    gate4_max_tokens: int = 128,
    memory_guard_gb: float | None = None,
    peak_rss_gb_override: float | None = None,
    target_concurrency: int | None = None,
    kv_mode: str = "affine8",
    incumbent: dict[str, Any] | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    g1 = run_gate1(client)
    g2 = run_gate2(client)
    g3 = run_gate3(client, context_lengths=context_lengths, kv_mode=kv_mode)
    g4 = run_gate4(
        client,
        concurrency_levels=concurrency_levels,
        prefix_tokens=prefix_tokens,
        max_tokens=gate4_max_tokens,
        memory_guard_gb=memory_guard_gb,
        peak_rss_gb_override=peak_rss_gb_override,
        target_concurrency=target_concurrency,
    )
    summary = summarize_candidate(client.model, g1, g2, g3, g4)
    promotion = evaluate_promotion(summary, incumbent)
    return {
        "generated_utc": utc_now_iso(),
        "elapsed_s": round(time.monotonic() - t0, 3),
        "endpoint": client.base_url,
        "model": client.model,
        "cache_store_header": f"{CACHE_STORE_OFF_HEADER[0]}: {CACHE_STORE_OFF_HEADER[1]}",
        "kv_mode": kv_mode,
        "gates": {
            "gate1": g1,
            "gate2": g2,
            "gate3": g3,
            "gate4": g4,
        },
        "summary": summary,
        "promotion": promotion,
    }


def _parse_int_csv(raw: str) -> tuple[int, ...]:
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals:
        raise ValueError(f"Empty integer list: {raw!r}")
    return tuple(vals)


def _parse_kv_endpoints(items: list[str] | None) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for entry in items or []:
        if "=" not in entry:
            raise ValueError(f"Expected MODE=URL for --kv-endpoint, got {entry!r}")
        mode, url = entry.split("=", 1)
        mapping[mode.strip()] = url.strip()
    return mapping


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="4-Pillar Sikemux Agentic Gate + TurboQuant vs affine8 KV Evaluator (stdlib only)"
    )
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="OpenAI-compatible base URL")
    ap.add_argument("--model", default="local-model", help="Target model id")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"), help="Optional bearer API key")
    ap.add_argument("--timeout", type=float, default=120.0, help="Per-request HTTP timeout in seconds")
    ap.add_argument("--kv-mode", default="affine8", help="KV cache mode label for Gate 3 (default: affine8)")
    ap.add_argument(
        "--compare-kv-modes",
        default=None,
        help="Comma-separated KV modes to A/B compare on Gate 3 (e.g. affine8,turboquant-4,turboquant-3.5,turboquant-3)",
    )
    ap.add_argument(
        "--kv-endpoint",
        action="append",
        default=[],
        help="Per-mode endpoint override MODE=URL for --compare-kv-modes (repeatable)",
    )
    ap.add_argument(
        "--context-lengths",
        default="8192,32768,65536",
        help="Comma-separated Gate 3 context token budgets (default: 8192,32768,65536)",
    )
    ap.add_argument(
        "--concurrency",
        default="2,4,8",
        help="Comma-separated Gate 4 concurrency levels (default: 2,4,8)",
    )
    ap.add_argument("--prefix-tokens", type=int, default=8192, help="Gate 4 shared prefix token budget")
    ap.add_argument("--memory-guard-gb", type=float, default=None, help="Peak RSS memory guard in GB")
    ap.add_argument("--incumbent-json", default=None, help="Optional JSON file with incumbent summary metrics")
    ap.add_argument("--dry-run", action="store_true", help="Print gate plan, prompt counts, and default manifest without calling any LLM")
    ap.add_argument("--build-manifest", action="store_true", help="Print canonical schema_version: 1 anumana/fleet/models.json")
    ap.add_argument("--validate-manifest", default=None, help="Validate a fleet manifest JSON file and exit 0/1")
    ap.add_argument("--json", action="store_true", help="Output structured JSON")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.build_manifest:
        manifest = build_default_fleet_manifest()
        errs = validate_fleet_manifest(manifest)
        if errs:
            print(json.dumps({"valid": False, "errors": errs}, indent=2), file=sys.stderr)
            return 1
        print(json.dumps(manifest, indent=2))
        return 0

    if args.validate_manifest:
        mpath = Path(args.validate_manifest)
        try:
            data = json.loads(mpath.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(json.dumps({"valid": False, "errors": [f"read_error:{exc}"]}, indent=2))
            return 1
        errs = validate_fleet_manifest(data)
        print(json.dumps({"valid": len(errs) == 0, "errors": errs}, indent=2))
        return 0 if not errs else 1

    ctx_lengths = _parse_int_csv(args.context_lengths)
    conc_levels = _parse_int_csv(args.concurrency)

    if args.dry_run:
        dry_payload = {
            "mode": "dry_run",
            "endpoint": normalize_v1_url(args.base_url),
            "model": args.model,
            "enforced_header": {CACHE_STORE_OFF_HEADER[0]: CACHE_STORE_OFF_HEADER[1]},
            "weights": {
                "gate1": WEIGHT_GATE1,
                "gate2": WEIGHT_GATE2,
                "gate3": WEIGHT_GATE3,
                "gate4": WEIGHT_GATE4,
            },
            "hard_floors": {
                "gate1_schema": FLOOR_GATE1_SCHEMA,
                "gate1_recovery": FLOOR_GATE1_RECOVERY,
                "gate2_exact_apply": FLOOR_GATE2_EXACT_APPLY,
                "gate3_max_drop_pp": FLOOR_GATE3_MAX_DROP_PP,
                "gate4_min_per_agent_tps": FLOOR_GATE4_MIN_PER_AGENT_TPS,
                "memory_guard_gb": args.memory_guard_gb,
            },
            "prompt_counts": {
                "gate1_schema": sum(1 for t in prompts.GATE1_TOOL_TASKS if t["kind"] == "schema"),
                "gate1_recovery": sum(1 for t in prompts.GATE1_TOOL_TASKS if t["kind"] == "recovery"),
                "gate2_patches": len(prompts.GATE2_PATCH_TASKS),
                "gate3_needles": len(prompts.GATE3_NEEDLE_SPECS),
                "gate3_contexts": list(ctx_lengths),
                "gate4_concurrency": list(conc_levels),
            },
            "compare_kv_modes": (
                [m.strip() for m in args.compare_kv_modes.split(",") if m.strip()]
                if args.compare_kv_modes
                else []
            ),
            "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
        }
        print(json.dumps(dry_payload, indent=2))
        return 0

    client = OpenAIClient(
        args.base_url,
        model=args.model,
        api_key=args.api_key,
        timeout=args.timeout,
    )

    if args.compare_kv_modes:
        modes = [m.strip() for m in args.compare_kv_modes.split(",") if m.strip()]
        ep_map = _parse_kv_endpoints(args.kv_endpoint)
        mode_clients = {
            mode: OpenAIClient(url, model=args.model, api_key=args.api_key, timeout=args.timeout)
            for mode, url in ep_map.items()
        }
        ab = compare_kv_modes(
            modes,
            default_client=client,
            mode_clients=mode_clients,
            context_lengths=ctx_lengths,
        )
        print(json.dumps(ab, indent=2))
        return 0

    incumbent = None
    if args.incumbent_json:
        incumbent = json.loads(Path(args.incumbent_json).read_text(encoding="utf-8"))

    report = run_all_gates(
        client,
        context_lengths=ctx_lengths,
        concurrency_levels=conc_levels,
        prefix_tokens=args.prefix_tokens,
        memory_guard_gb=args.memory_guard_gb,
        kv_mode=args.kv_mode,
        incumbent=incumbent,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["promotion"]["decision"] == "PROMOTE" else 1


if __name__ == "__main__":
    sys.exit(main())
