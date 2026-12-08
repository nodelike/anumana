"""OpenAI-compatible evaluation and calibration runner for QuantCliff-128K / QuantCliff-Lite-300.

Evaluates any OpenAI-compatible inference server (oMLX, vLLM, Colab BF16, llama-server)
across all 4 pillars using local sandboxed code execution and deterministic mock-tool
replay, measuring pure inference timing (excluding sandbox grading), supporting
concurrent ThreadPoolExecutor evaluation, crash-proof resumable JSONL checkpointing,
transient HTTP retry with exponential backoff, and paired JSON + Markdown comparison tables.
"""

from __future__ import annotations

import concurrent.futures
import datetime as dt
import http.client
import json
import os
import re
import statistics
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from .config import (
    EVAL_ONLY_CANARY,
    KV128K_BUCKETS,
    KV128K_NEEDLE_DEPTHS,
    USER_AGENT,
    redact_secret,
)
from .export_parquet import load_eval_rows
from .verifier import (
    DEFAULT_COMPILED_TIMEOUT_S,
    DEFAULT_PYTHON_TIMEOUT_S,
    ToolRecoverySimulator,
    _run_c_task,
    _run_python_repo,
    _run_python_single_file,
    _run_rust_repo,
    _run_rust_task,
    _run_sqlite_task,
)

_CODE_FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]+)?\s*\n(.*?)```", re.DOTALL)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_XML_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_XML_FUNCTION_RE = re.compile(
    r"<function=([A-Za-z0-9_.-]+)\s*>(.*?)</function>",
    re.DOTALL | re.IGNORECASE,
)
_XML_PARAM_RE = re.compile(
    r"<parameter=([A-Za-z0-9_.-]+)\s*>(.*?)</parameter>",
    re.DOTALL | re.IGNORECASE,
)

_RETRYABLE_HTTP_CODES = frozenset({429, 502, 503, 504})
_PILLAR_ORDER = ("precision_code", "kv128k_repo", "tool_recovery", "spec_decode_suite")


def _normalize_root(base_url: str) -> str:
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    return root


def resolve_openai_api_key(
    base_url: str,
    api_key_env: str | None = None,
    *,
    env: dict[str, str] | None = None,
    omlx_settings_path: Path | None = None,
) -> str | None:
    """Resolve OpenAI-compatible API key from env, with localhost-only ~/.omlx/settings.json fallback."""
    env_map = os.environ if env is None else env
    if api_key_env:
        val = (env_map.get(api_key_env) or "").strip()
        if val:
            return val
    parsed = urllib.parse.urlparse(base_url)
    host = (parsed.hostname or "").lower()
    if host in ("127.0.0.1", "localhost", "::1"):
        settings_file = omlx_settings_path or (Path.home() / ".omlx" / "settings.json")
        if settings_file.exists():
            try:
                data = json.loads(settings_file.read_text(encoding="utf-8"))
                key = ((data.get("auth") or {}).get("api_key") or "").strip()
                if key:
                    return key
            except Exception:
                pass
    return None


def _is_retryable_network_error(exc: BaseException) -> bool:
    if isinstance(
        exc,
        (
            ConnectionResetError,
            ConnectionAbortedError,
            BrokenPipeError,
            http.client.RemoteDisconnected,
        ),
    ):
        return True
    if isinstance(exc, urllib.error.URLError):
        reason = exc.reason
        if isinstance(
            reason,
            (
                ConnectionResetError,
                ConnectionAbortedError,
                BrokenPipeError,
                http.client.RemoteDisconnected,
            ),
        ):
            return True
        msg = str(reason).lower()
        if "connection reset" in msg or "remote end closed" in msg or "broken pipe" in msg:
            return True
    return False


def _parse_retry_after(header_val: str | None) -> float | None:
    if not header_val:
        return None
    try:
        secs = float(header_val.strip())
    except ValueError:
        return None
    if secs > 0:
        return min(secs, 60.0)
    return None


def _openai_chat_completion(
    root_url: str,
    payload: dict[str, Any],
    api_key: str | None,
    timeout: int = 600,
    *,
    max_retries: int = 3,
    retry_backoff_s: float = 1.0,
) -> tuple[dict[str, Any], float]:
    """POST /v1/chat/completions with exponential backoff retries on transient HTTP/network faults."""
    headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    body_bytes = json.dumps(payload).encode("utf-8")
    url = root_url + "/v1/chat/completions"

    attempts = max(1, int(max_retries) + 1)
    for attempt in range(attempts):
        req = urllib.request.Request(
            url,
            data=body_bytes,
            headers=headers,
            method="POST",
        )
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                out = json.loads(resp.read().decode("utf-8"))
            return out, time.monotonic() - t0
        except urllib.error.HTTPError as exc:
            body = ""
            retry_after: float | None = None
            try:
                body = exc.read(2048).decode("utf-8", errors="replace").strip()
                if exc.headers is not None:
                    retry_after = _parse_retry_after(exc.headers.get("Retry-After"))
            except Exception:
                body = ""
            finally:
                try:
                    exc.close()
                except Exception:
                    pass
            if exc.code in _RETRYABLE_HTTP_CODES and attempt < attempts - 1:
                delay = max(0.0, float(retry_backoff_s)) * (2**attempt)
                if retry_after is not None and retry_backoff_s > 0:
                    delay = max(delay, retry_after)
                if delay > 0:
                    time.sleep(delay)
                continue
            raise RuntimeError(redact_secret(f"HTTPError {exc.code}: {body[:400]}", api_key)) from None
        except Exception as exc:
            if _is_retryable_network_error(exc) and attempt < attempts - 1:
                delay = max(0.0, float(retry_backoff_s)) * (2**attempt)
                if delay > 0:
                    time.sleep(delay)
                continue
            raise RuntimeError(redact_secret(str(exc), api_key)) from None

    raise RuntimeError("Exhausted chat completion retries")


# Backwards-compatible alias
_openai_chat = _openai_chat_completion


def strip_think_tags(text: str) -> tuple[str, int]:
    """Remove <think>...</think> blocks and return (cleaned_text, stripped_chars)."""
    if not text:
        return "", 0
    stripped_chars = sum(len(m.group(0)) for m in _THINK_BLOCK_RE.finditer(text))
    cleaned = _THINK_BLOCK_RE.sub("", text)
    # Also handle an unclosed leading <think> block cleanly if </think> is present
    if "</think>" in cleaned.lower():
        idx = cleaned.lower().rfind("</think>")
        stripped_chars += idx + len("</think>")
        cleaned = cleaned[idx + len("</think>") :]
    return cleaned.strip(), stripped_chars


def extract_code_candidate(text: str) -> str:
    """Strip <think> blocks and extract the LAST fenced code block (or trimmed raw text)."""
    cleaned, _ = strip_think_tags(text or "")
    matches = _CODE_FENCE_RE.findall(cleaned)
    if matches:
        return matches[-1].strip()
    return cleaned.strip()


def _coerce_xml_param_value(raw_val: str, param_schema: dict[str, Any] | None) -> Any:
    text = raw_val.strip()
    stype = (param_schema or {}).get("type")
    if stype == "string":
        return text
    if isinstance(stype, list) and "string" in stype:
        if "null" in stype and text.lower() == "null":
            return None
        if len(set(stype) - {"string", "null"}) == 0:
            return text
    if text == "":
        return ""
    try:
        return json.loads(text)
    except ValueError:
        return text


def _build_tool_param_schemas(tools: list[dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    schemas: dict[str, dict[str, Any]] = {}
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        fn = t.get("function")
        if not isinstance(fn, dict):
            continue
        name = str(fn.get("name") or "").strip()
        params = fn.get("parameters")
        if name and isinstance(params, dict):
            props = params.get("properties")
            if isinstance(props, dict):
                schemas[name] = props
    return schemas


def _parse_xml_function_block(
    fn_name: str,
    body: str,
    param_schemas: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any] | None, str | None]:
    props = param_schemas.get(fn_name) or {}
    param_matches = _XML_PARAM_RE.findall(body)
    if param_matches:
        args: dict[str, Any] = {}
        for pname, pval in param_matches:
            args[pname] = _coerce_xml_param_value(pval, props.get(pname) if isinstance(props, dict) else None)
        return args, None
    stripped = body.strip()
    if not stripped:
        return {}, None
    try:
        parsed = json.loads(stripped)
    except ValueError as exc:
        return None, f"malformed XML <function={fn_name}> body: {exc}"
    if not isinstance(parsed, dict):
        return None, f"XML <function={fn_name}> body must decode to a JSON object"
    return parsed, None


def parse_xml_tool_calls(
    text: str,
    tools: list[dict[str, Any]] | None = None,
    *,
    turn_index: int = 1,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse closed XML <tool_call> or <function=NAME>...</function> blocks into OpenAI tool_calls.

    Unclosed bare tags such as `<function=foo>` in prose are intentionally ignored so
    Pillar 3 parser-trap leaks still reach final_answer assertions cleanly.
    """
    if not text:
        return [], []

    param_schemas = _build_tool_param_schemas(tools)
    calls: list[dict[str, Any]] = []
    errors: list[str] = []
    call_idx = 0

    def _append_call(name: str, args_obj: Any) -> None:
        nonlocal call_idx
        call_idx += 1
        args_str = args_obj if isinstance(args_obj, str) else json.dumps(args_obj, sort_keys=True)
        calls.append(
            {
                "id": f"xml_call_{turn_index}_{call_idx}",
                "type": "function",
                "function": {"name": name, "arguments": args_str},
            }
        )

    consumed_spans: list[tuple[int, int]] = []
    for match in _XML_TOOL_CALL_RE.finditer(text):
        consumed_spans.append(match.span())
        inner = match.group(1).strip()
        fn_matches = list(_XML_FUNCTION_RE.finditer(inner))
        if fn_matches:
            for fm in fn_matches:
                fn_name = fm.group(1).strip()
                args_dict, err = _parse_xml_function_block(fn_name, fm.group(2), param_schemas)
                if err is not None:
                    errors.append(err)
                elif args_dict is not None:
                    _append_call(fn_name, args_dict)
            continue
        try:
            obj = json.loads(inner)
        except ValueError as exc:
            errors.append(f"malformed <tool_call> block: {exc}")
            continue
        if isinstance(obj, dict) and isinstance(obj.get("name"), str) and obj["name"].strip():
            raw_args = obj.get("arguments", {})
            if isinstance(raw_args, (dict, str)):
                _append_call(obj["name"].strip(), raw_args)
            else:
                errors.append(f"invalid arguments type in <tool_call> for {obj['name']!r}")
        else:
            errors.append("malformed <tool_call> JSON object missing 'name'")

    # Scan remaining text outside <tool_call> blocks for closed <function=NAME>...</function> tags
    if consumed_spans:
        parts: list[str] = []
        cursor = 0
        for start, end in consumed_spans:
            parts.append(text[cursor:start])
            cursor = end
        parts.append(text[cursor:])
        remainder = "".join(parts)
    else:
        remainder = text

    for fm in _XML_FUNCTION_RE.finditer(remainder):
        fn_name = fm.group(1).strip()
        args_dict, err = _parse_xml_function_block(fn_name, fm.group(2), param_schemas)
        if err is not None:
            errors.append(err)
        elif args_dict is not None:
            _append_call(fn_name, args_dict)

    return calls, errors


def _extract_server_tps(resp: dict[str, Any]) -> float | None:
    timings = resp.get("timings")
    if isinstance(timings, dict):
        val = timings.get("predicted_per_second")
        if isinstance(val, (int, float)) and val > 0:
            return round(float(val), 2)
    usage = resp.get("usage")
    if isinstance(usage, dict):
        val = usage.get("generation_tokens_per_second")
        if isinstance(val, (int, float)) and val > 0:
            return round(float(val), 2)
    return None


def _extract_reasoning_tokens(usage: dict[str, Any]) -> int | None:
    details = usage.get("completion_tokens_details")
    if isinstance(details, dict):
        val = details.get("reasoning_tokens")
        if isinstance(val, int) and not isinstance(val, bool):
            return val
    return None


def _build_chat_payload(
    base_payload: dict[str, Any],
    *,
    max_tokens: int | None = None,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = dict(base_payload)
    if max_tokens is not None:
        payload["max_tokens"] = int(max_tokens)
    if extra_body:
        for k, v in extra_body.items():
            payload[k] = v
    return payload


def _grade_code_row(
    row: dict[str, Any],
    candidate_code: str,
    *,
    python_timeout_s: int = DEFAULT_PYTHON_TIMEOUT_S,
    compiled_timeout_s: int = DEFAULT_COMPILED_TIMEOUT_S,
) -> tuple[bool, str]:
    pillar = str(row["pillar"])
    lang = str(row["language"])
    test_suite = str(row["test_suite"])

    if not candidate_code.strip():
        return False, "empty completion"

    if pillar == "kv128k_repo" and lang in ("python", "rust"):
        needle_files = json.loads(row.get("starter_code") or "[]")
        base_files = {nf["path"]: nf["content"] for nf in needle_files if isinstance(nf, dict) and "path" in nf}
        meta = json.loads(row.get("metadata_json") or "{}")
        target_file = meta.get("target_file")
        if not target_file:
            ref_obj = json.loads(row["reference_solution"]) if row["reference_solution"].strip().startswith("{") else {}
            target_file = next(iter(ref_obj.keys()), None)
        if not target_file:
            return False, "missing target_file metadata"
        if lang == "rust":
            return _run_rust_repo(base_files, {target_file: candidate_code}, test_suite, compiled_timeout_s)
        return _run_python_repo(base_files, {target_file: candidate_code}, test_suite, python_timeout_s)

    if lang == "python":
        return _run_python_single_file(candidate_code, test_suite, python_timeout_s)
    if lang == "sqlite":
        return _run_sqlite_task(candidate_code, test_suite, python_timeout_s)
    if lang == "rust":
        return _run_rust_task(candidate_code, test_suite, compiled_timeout_s)
    if lang == "c":
        return _run_c_task(candidate_code, test_suite, compiled_timeout_s)
    return False, f"unsupported language {lang!r}"


def evaluate_single_row(
    row: dict[str, Any],
    *,
    root_url: str,
    model: str,
    api_key: str | None,
    temperature: float = 0.0,
    max_tokens: int | None = None,
    extra_body: dict[str, Any] | None = None,
    max_tool_turns: int = 12,
    timeout: int = 600,
    max_retries: int = 3,
    retry_backoff_s: float = 1.0,
) -> dict[str, Any]:
    """Evaluate one QuantCliff row against an OpenAI-compatible endpoint with pure HTTP inference timing."""
    pillar = str(row["pillar"])
    task_id = str(row["task_id"])

    prompt_tokens = 0
    completion_tokens = 0
    reasoning_tokens_total = 0
    saw_reasoning_tokens = False
    reasoning_chars = 0
    finish_reason: str | None = None
    infer_seconds = 0.0
    server_tps_samples: list[float] = []
    raw_tool_errors: list[str] = []

    try:
        if pillar == "tool_recovery":
            tools = json.loads(row.get("tools_json") or "[]")
            env_spec = json.loads(row.get("env_spec_json") or "{}")
            sim_task = {
                "tools": tools,
                "initial_state": env_spec.get("initial_state") or {},
                "mock_tool_rules": env_spec.get("mock_tool_rules") or [],
                "assertions": env_spec.get("assertions") or [],
            }
            sim = ToolRecoverySimulator(sim_task)
            messages: list[dict[str, Any]] = [{"role": "user", "content": str(row["prompt"])}]
            final_answer = ""
            turns_used = 0
            used_xml_fallback = False

            for turn in range(max_tool_turns):
                turns_used = turn + 1
                payload = _build_chat_payload(
                    {
                        "model": model,
                        "messages": messages,
                        "tools": tools,
                        "temperature": temperature,
                    },
                    max_tokens=max_tokens,
                    extra_body=extra_body,
                )
                resp, call_secs = _openai_chat_completion(
                    root_url,
                    payload,
                    api_key,
                    timeout=timeout,
                    max_retries=max_retries,
                    retry_backoff_s=retry_backoff_s,
                )
                infer_seconds += call_secs
                stps = _extract_server_tps(resp)
                if stps is not None:
                    server_tps_samples.append(stps)

                usage = resp.get("usage") or {}
                prompt_tokens += int(usage.get("prompt_tokens") or 0)
                completion_tokens += int(usage.get("completion_tokens") or 0)
                rtok = _extract_reasoning_tokens(usage)
                if rtok is not None:
                    saw_reasoning_tokens = True
                    reasoning_tokens_total += rtok

                choices = resp.get("choices") or [{}]
                choice = choices[0] if isinstance(choices[0], dict) else {}
                finish_reason = choice.get("finish_reason")
                msg = choice.get("message") if isinstance(choice.get("message"), dict) else {}
                reasoning_chars += len(str(msg.get("reasoning_content") or msg.get("reasoning") or ""))
                raw_content = str(msg.get("content") or "")
                cleaned_content, think_chars = strip_think_tags(raw_content)
                reasoning_chars += think_chars

                raw_tool_calls = msg.get("tool_calls")
                tool_calls: list[dict[str, Any]] = []
                if isinstance(raw_tool_calls, list) and raw_tool_calls:
                    for idx, tc in enumerate(raw_tool_calls):
                        if not isinstance(tc, dict) or not isinstance(tc.get("function"), dict):
                            raw_tool_errors.append(f"turn {turns_used} tool_call[{idx}]: malformed native tool_call")
                            continue
                        tool_calls.append(tc)
                elif raw_tool_calls is not None and not isinstance(raw_tool_calls, list):
                    raw_tool_errors.append(
                        f"turn {turns_used}: unexpected tool_calls type {type(raw_tool_calls).__name__}"
                    )

                if not tool_calls and cleaned_content:
                    xml_calls, xml_errs = parse_xml_tool_calls(cleaned_content, tools=tools, turn_index=turns_used)
                    if xml_errs:
                        raw_tool_errors.extend(f"turn {turns_used}: {e}" for e in xml_errs)
                    if xml_calls:
                        tool_calls = xml_calls
                        used_xml_fallback = True

                if not tool_calls:
                    final_answer = cleaned_content
                    break

                messages.append({"role": "assistant", "content": raw_content, "tool_calls": tool_calls})
                for idx, tc in enumerate(tool_calls):
                    fn = tc.get("function") or {}
                    fn_name = str(fn.get("name") or "")
                    fn_args = fn.get("arguments")
                    tool_out = sim.invoke_tool(fn_name, fn_args)
                    if isinstance(tool_out, dict) and tool_out.get("error") in ("invalid_json", "unknown_tool"):
                        raw_tool_errors.append(f"turn {turns_used} {fn_name}: {tool_out.get('message', tool_out['error'])}")
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(tc.get("id") or f"call_{turns_used}_{idx + 1}"),
                            "content": json.dumps(tool_out, sort_keys=True),
                        }
                    )

            passed, failures = sim.evaluate_assertions(final_answer)
            detail = "ok" if passed else "; ".join(failures)[:400]
            end_to_end_tps = round(completion_tokens / max(infer_seconds, 1e-6), 2) if completion_tokens > 0 else 0.0
            reported_tps = (
                round(sum(server_tps_samples) / len(server_tps_samples), 2)
                if server_tps_samples
                else end_to_end_tps
            )
            return {
                "task_id": task_id,
                "pillar": pillar,
                "language": str(row.get("language") or "json_tools"),
                "context_bucket_tokens": int(row.get("context_bucket_tokens") or 0),
                "needle_depth": float(row.get("needle_depth", -1.0)),
                "passed": passed,
                "detail": detail,
                "turns": turns_used,
                "finish_reason": finish_reason,
                "infer_seconds": round(infer_seconds, 3),
                "seconds": round(infer_seconds, 3),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "reasoning_tokens": reasoning_tokens_total if saw_reasoning_tokens else None,
                "reasoning_chars": reasoning_chars,
                "server_predicted_tps": round(sum(server_tps_samples) / len(server_tps_samples), 2) if server_tps_samples else None,
                "end_to_end_tps": end_to_end_tps,
                "decode_tps": reported_tps,
                "tps_source": "server_timings" if server_tps_samples else "end_to_end",
                "xml_tool_fallback": used_xml_fallback,
                "raw_tool_error": "; ".join(raw_tool_errors)[:400] if raw_tool_errors else None,
            }

        # Code generation pillars: time HTTP inference strictly separately from sandbox grading
        sys_msg = (
            "Solve the following programming benchmark task accurately. "
            "Return only the complete solution code inside a single fenced code block."
        )
        user_msg = str(row["prompt"])
        if pillar == "spec_decode_suite" and row.get("starter_code"):
            user_msg += f"\n\nSTARTER CODE:\n```\n{row['starter_code']}\n```"

        payload = _build_chat_payload(
            {
                "model": model,
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user_msg},
                ],
                "temperature": temperature,
            },
            max_tokens=max_tokens,
            extra_body=extra_body,
        )
        resp, infer_seconds = _openai_chat_completion(
            root_url,
            payload,
            api_key,
            timeout=timeout,
            max_retries=max_retries,
            retry_backoff_s=retry_backoff_s,
        )
        usage = resp.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        rtok = _extract_reasoning_tokens(usage)
        if rtok is not None:
            saw_reasoning_tokens = True
            reasoning_tokens_total = rtok

        choices = resp.get("choices") or [{}]
        choice = choices[0] if isinstance(choices[0], dict) else {}
        finish_reason = choice.get("finish_reason")
        msg = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        reasoning_chars += len(str(msg.get("reasoning_content") or msg.get("reasoning") or ""))
        raw_text = str(msg.get("content") or "")
        _, think_chars = strip_think_tags(raw_text)
        reasoning_chars += think_chars

        candidate_code = extract_code_candidate(raw_text)

        # Sandbox grading is excluded from infer_seconds
        t_grade = time.monotonic()
        passed, detail = _grade_code_row(row, candidate_code)
        grade_seconds = time.monotonic() - t_grade

        server_tps = _extract_server_tps(resp)
        end_to_end_tps = round(completion_tokens / max(infer_seconds, 1e-6), 2) if completion_tokens > 0 else 0.0
        reported_tps = server_tps if server_tps is not None else end_to_end_tps

        return {
            "task_id": task_id,
            "pillar": pillar,
            "language": str(row.get("language") or "python"),
            "context_bucket_tokens": int(row.get("context_bucket_tokens") or 0),
            "needle_depth": float(row.get("needle_depth", -1.0)),
            "passed": passed,
            "detail": detail[:400],
            "finish_reason": finish_reason,
            "infer_seconds": round(infer_seconds, 3),
            "grade_seconds": round(grade_seconds, 3),
            "seconds": round(infer_seconds, 3),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "reasoning_tokens": reasoning_tokens_total if saw_reasoning_tokens else None,
            "reasoning_chars": reasoning_chars,
            "server_predicted_tps": server_tps,
            "end_to_end_tps": end_to_end_tps,
            "decode_tps": reported_tps,
            "tps_source": "server_timings" if server_tps is not None else "end_to_end",
        }

    except Exception as exc:
        return {
            "task_id": task_id,
            "pillar": pillar,
            "language": str(row.get("language") or "unknown"),
            "context_bucket_tokens": int(row.get("context_bucket_tokens") or 0),
            "needle_depth": float(row.get("needle_depth", -1.0)),
            "passed": False,
            "detail": f"eval_error: {exc}"[:400],
            "infra_error": True,
            "finish_reason": finish_reason,
            "infer_seconds": round(infer_seconds, 3),
            "seconds": round(infer_seconds, 3),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "reasoning_tokens": reasoning_tokens_total if saw_reasoning_tokens else None,
            "reasoning_chars": reasoning_chars,
            "server_predicted_tps": None,
            "end_to_end_tps": 0.0,
            "decode_tps": 0.0,
            "tps_source": "none",
        }


def load_checkpoint_results(checkpoint_path: Path | str) -> dict[str, dict[str, Any]]:
    """Load completed task_id -> result entries from a JSONL checkpoint, skipping corrupt/infra-error lines."""
    p = Path(checkpoint_path)
    if not p.exists():
        return {}
    loaded: dict[str, dict[str, Any]] = {}
    with p.open("r", encoding="utf-8") as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                print(
                    f"Warning: ignoring incomplete checkpoint line {lineno} in {p}",
                    file=sys.stderr,
                )
                continue
            if not isinstance(rec, dict) or not rec.get("task_id"):
                continue
            if rec.get("infra_error") is True:
                continue
            loaded[str(rec["task_id"])] = rec
    return loaded


def _compute_group_stats(
    results: list[dict[str, Any]],
    key_fn,
    *,
    sort_key=None,
) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        k = key_fn(r)
        if k is None:
            continue
        buckets.setdefault(str(k), []).append(r)

    keys = sorted(buckets.keys(), key=sort_key) if sort_key is not None else sorted(buckets.keys())
    out: dict[str, dict[str, Any]] = {}
    for k in keys:
        items = buckets[k]
        p = sum(1 for x in items if x.get("passed"))
        tps = [float(x["decode_tps"]) for x in items if float(x.get("decode_tps") or 0) > 0]
        inf = [float(x.get("infer_seconds", x.get("seconds", 0.0)) or 0.0) for x in items]
        out[k] = {
            "passed": p,
            "total": len(items),
            "pass_at_1": round(p / len(items), 4) if items else 0.0,
            "median_decode_tps": round(float(statistics.median(tps)), 2) if tps else 0.0,
            "mean_infer_seconds": round(sum(inf) / len(inf), 3) if inf else 0.0,
        }
    return out


def summarize_eval_results(
    results: list[dict[str, Any]],
    *,
    label: str,
    model: str,
    base_url: str,
    dataset_path: str,
    run_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate pass@1, timing, finish_reason, and KV-128K bucket/depth metrics."""
    total = len(results)
    passed_total = sum(1 for r in results if r.get("passed"))

    tps_vals = [float(r["decode_tps"]) for r in results if float(r.get("decode_tps") or 0) > 0]
    e2e_vals = [float(r["end_to_end_tps"]) for r in results if float(r.get("end_to_end_tps") or 0) > 0]
    infer_vals = [float(r.get("infer_seconds", r.get("seconds", 0.0)) or 0.0) for r in results]

    mean_tps = round(sum(tps_vals) / len(tps_vals), 2) if tps_vals else 0.0
    median_tps = round(float(statistics.median(tps_vals)), 2) if tps_vals else 0.0
    mean_e2e_tps = round(sum(e2e_vals) / len(e2e_vals), 2) if e2e_vals else 0.0
    total_infer_s = round(sum(infer_vals), 3)
    mean_infer_s = round(sum(infer_vals) / len(infer_vals), 3) if infer_vals else 0.0

    finish_counts: dict[str, int] = {}
    for r in results:
        fr = str(r.get("finish_reason") or "none")
        finish_counts[fr] = finish_counts.get(fr, 0) + 1
    finish_counts = dict(sorted(finish_counts.items()))
    length_trunc_count = finish_counts.get("length", 0)
    length_trunc_rate = round(length_trunc_count / total, 4) if total else 0.0

    report: dict[str, Any] = {
        "benchmark": "QuantCliff-128K",
        "eval_only": True,
        "canary": EVAL_ONLY_CANARY,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "label": label,
        "model": model,
        "base_url": base_url,
        "dataset": dataset_path,
        "overall": {
            "passed": passed_total,
            "total": total,
            "pass_at_1": round(passed_total / total, 4) if total else 0.0,
            "mean_decode_tps": mean_tps,
            "median_decode_tps": median_tps,
            "mean_end_to_end_tps": mean_e2e_tps,
            "mean_infer_seconds": mean_infer_s,
            "total_infer_seconds": total_infer_s,
            "length_truncation_count": length_trunc_count,
            "length_truncation_rate": length_trunc_rate,
        },
        "finish_reason_counts": finish_counts,
        "by_pillar": _compute_group_stats(results, lambda r: r.get("pillar")),
        "by_language": _compute_group_stats(results, lambda r: r.get("language")),
        "by_kv128k_bucket": _compute_group_stats(
            results,
            lambda r: (
                int(r["context_bucket_tokens"])
                if int(r.get("context_bucket_tokens") or 0) > 0
                else None
            ),
            sort_key=int,
        ),
        "by_needle_depth": _compute_group_stats(
            results,
            lambda r: (
                f"{float(r['needle_depth']):.2f}"
                if float(r.get("needle_depth", -1.0)) >= 0.0
                else None
            ),
            sort_key=float,
        ),
        "results": results,
    }
    if run_config:
        report["config"] = dict(run_config)
    return report


def _hydrate_report_metrics(rep: dict[str, Any]) -> dict[str, Any]:
    """Ensure older eval JSON reports have median_decode_tps, mean_infer_seconds, and finish_reason_counts."""
    out = dict(rep)
    ov = dict(rep.get("overall") or {})
    results = rep.get("results") if isinstance(rep.get("results"), list) else []

    if "median_decode_tps" not in ov:
        tps_vals = [float(r["decode_tps"]) for r in results if float(r.get("decode_tps") or 0) > 0]
        ov["median_decode_tps"] = (
            round(float(statistics.median(tps_vals)), 2) if tps_vals else float(ov.get("mean_decode_tps") or 0.0)
        )
    if "mean_infer_seconds" not in ov:
        inf_vals = [float(r.get("infer_seconds", r.get("seconds", 0.0)) or 0.0) for r in results]
        ov["mean_infer_seconds"] = round(sum(inf_vals) / len(inf_vals), 3) if inf_vals else 0.0

    finish_counts = rep.get("finish_reason_counts")
    if not isinstance(finish_counts, dict):
        finish_counts = {}
        for r in results:
            fr = str(r.get("finish_reason") or "none")
            finish_counts[fr] = finish_counts.get(fr, 0) + 1
        finish_counts = dict(sorted(finish_counts.items()))
    out["finish_reason_counts"] = finish_counts

    total = int(ov.get("total") or len(results))
    if "length_truncation_count" not in ov:
        ov["length_truncation_count"] = int(finish_counts.get("length", 0))
    if "length_truncation_rate" not in ov:
        ov["length_truncation_rate"] = round(ov["length_truncation_count"] / total, 4) if total else 0.0

    out["overall"] = ov
    return out


def _paired_overlap_stats(base_rep: dict[str, Any], cand_rep: dict[str, Any]) -> dict[str, int] | None:
    base_res = base_rep.get("results")
    cand_res = cand_rep.get("results")
    if not isinstance(base_res, list) or not isinstance(cand_res, list) or not base_res or not cand_res:
        return None
    base_map = {str(r["task_id"]): bool(r.get("passed")) for r in base_res if isinstance(r, dict) and r.get("task_id")}
    cand_map = {str(r["task_id"]): bool(r.get("passed")) for r in cand_res if isinstance(r, dict) and r.get("task_id")}
    shared = sorted(set(base_map) & set(cand_map))
    if not shared:
        return None
    both_pass = sum(1 for tid in shared if base_map[tid] and cand_map[tid])
    both_fail = sum(1 for tid in shared if not base_map[tid] and not cand_map[tid])
    base_only = sum(1 for tid in shared if base_map[tid] and not cand_map[tid])
    cand_only = sum(1 for tid in shared if not base_map[tid] and cand_map[tid])
    return {
        "shared_tasks": len(shared),
        "both_pass": both_pass,
        "both_fail": both_fail,
        "regressions_baseline_only_pass": base_only,
        "improvements_candidate_only_pass": cand_only,
        "net_task_delta": cand_only - base_only,
    }


def build_comparison_summary(
    reports: list[dict[str, Any]],
    *,
    baseline_index: int = 0,
) -> dict[str, Any]:
    """Build a structured JSON paired comparison across one or more evaluation reports."""
    if not reports:
        raise ValueError("Cannot build comparison from empty reports list")
    if baseline_index < 0 or baseline_index >= len(reports):
        raise ValueError(f"baseline_index {baseline_index} out of range for {len(reports)} report(s)")

    hydrated = [_hydrate_report_metrics(r) for r in reports]
    base = hydrated[baseline_index]
    base_label = str(base.get("label") or base.get("model") or "baseline")
    base_ov = base.get("overall") or {}
    base_pass = float(base_ov.get("pass_at_1") or 0.0)
    base_med_tps = float(base_ov.get("median_decode_tps") or 0.0)
    base_pillars = base.get("by_pillar") or {}
    base_buckets = base.get("by_kv128k_bucket") or {}
    base_depths = base.get("by_needle_depth") or {}

    def _pp_delta(cand_group: dict[str, Any], base_group: dict[str, Any]) -> dict[str, float]:
        deltas: dict[str, float] = {}
        for k, stats in cand_group.items():
            bstats = base_group.get(k)
            if stats and bstats and stats.get("total") and bstats.get("total"):
                deltas[k] = round((float(stats["pass_at_1"]) - float(bstats["pass_at_1"])) * 100.0, 2)
        return deltas

    runs_out: list[dict[str, Any]] = []
    for idx, rep in enumerate(hydrated):
        ov = rep.get("overall") or {}
        label = str(rep.get("label") or rep.get("model") or f"run_{idx}")
        rep_pass = float(ov.get("pass_at_1") or 0.0)
        rep_med_tps = float(ov.get("median_decode_tps") or 0.0)
        is_baseline = idx == baseline_index

        delta_block: dict[str, Any] = {
            "overall_pp": 0.0 if is_baseline else round((rep_pass - base_pass) * 100.0, 2),
            "by_pillar_pp": {} if is_baseline else _pp_delta(rep.get("by_pillar") or {}, base_pillars),
            "by_kv128k_bucket_pp": {} if is_baseline else _pp_delta(rep.get("by_kv128k_bucket") or {}, base_buckets),
            "by_needle_depth_pp": {} if is_baseline else _pp_delta(rep.get("by_needle_depth") or {}, base_depths),
            "median_decode_tps_ratio": (
                1.0
                if is_baseline
                else (round(rep_med_tps / base_med_tps, 2) if base_med_tps > 0 and rep_med_tps > 0 else None)
            ),
        }
        paired = None if is_baseline else _paired_overlap_stats(base, rep)
        if paired is not None:
            delta_block["paired_overlap"] = paired

        runs_out.append(
            {
                "label": label,
                "model": str(rep.get("model") or "unknown"),
                "dataset": str(rep.get("dataset") or ""),
                "is_baseline": is_baseline,
                "overall": ov,
                "finish_reason_counts": rep.get("finish_reason_counts") or {},
                "by_pillar": rep.get("by_pillar") or {},
                "by_language": rep.get("by_language") or {},
                "by_kv128k_bucket": rep.get("by_kv128k_bucket") or {},
                "by_needle_depth": rep.get("by_needle_depth") or {},
                "delta_vs_baseline": delta_block,
            }
        )

    return {
        "benchmark": "QuantCliff-128K",
        "eval_only": True,
        "canary": EVAL_ONLY_CANARY,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "baseline_index": baseline_index,
        "baseline_label": base_label,
        "runs": runs_out,
    }


def render_comparison_markdown(
    reports: list[dict[str, Any]],
    *,
    baseline_index: int = 0,
) -> str:
    """Render a publication-ready paired Markdown comparison table (zero em dashes)."""
    if not reports:
        raise ValueError("Cannot render comparison from empty reports list")

    summary = build_comparison_summary(reports, baseline_index=baseline_index)
    runs = summary["runs"]
    base_label = summary["baseline_label"]

    def _fmt_cell(stats: dict[str, Any] | None) -> str:
        if not stats or not stats.get("total"):
            return "n/a"
        return f"{float(stats['pass_at_1']) * 100:.1f}% ({stats['passed']}/{stats['total']})"

    def _fmt_pp(val: float | None, *, is_baseline: bool = False) -> str:
        if is_baseline:
            return "baseline"
        if val is None:
            return "n/a"
        if abs(val) < 1e-9:
            return "0.0 pp"
        sign = "+" if val > 0 else ""
        return f"{sign}{val:.1f} pp"

    lines = [
        "# QuantCliff-128K Evaluation Comparison",
        "",
        f"Eval-only diagnostic benchmark (`canary`: `{EVAL_ONLY_CANARY}`).",
    ]
    if len(runs) > 1:
        lines.append(f"Baseline for deltas: `{base_label}`.")
    lines.extend(
        [
            "",
            "## Overall and Pillar Breakdown",
            "",
            "| Run Label | Model | Overall pass@1 | Delta vs Base | precision_code | kv128k_repo | tool_recovery | spec_decode_suite | Median tok/s | Mean infer (s) | Truncated |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for run in runs:
        ov = run["overall"]
        bp = run["by_pillar"]
        delta = run["delta_vs_baseline"]
        total = int(ov.get("total") or 0)
        trunc_c = int(ov.get("length_truncation_count") or 0)
        trunc_r = float(ov.get("length_truncation_rate") or 0.0)
        trunc_cell = f"{trunc_r * 100:.1f}% ({trunc_c}/{total})" if total else "n/a"

        row_cells = [
            run["label"],
            f"`{run['model']}`",
            _fmt_cell(ov),
            _fmt_pp(delta.get("overall_pp"), is_baseline=run["is_baseline"]),
            *[_fmt_cell(bp.get(p)) for p in _PILLAR_ORDER],
            f"{float(ov.get('median_decode_tps') or 0.0):.1f}",
            f"{float(ov.get('mean_infer_seconds') or 0.0):.1f}s",
            trunc_cell,
        ]
        lines.append("| " + " | ".join(row_cells) + " |")

    present_buckets = {int(b) for run in runs for b in run["by_kv128k_bucket"].keys()}
    if present_buckets:
        all_buckets = sorted(set(KV128K_BUCKETS) | present_buckets)
        lines.extend(
            [
                "",
                "## KV-128K Context Bucket Curve",
                "",
                "| Run Label | " + " | ".join(f"{b // 1024}K" for b in all_buckets) + " | 128K vs 16K |",
                "| :--- | " + " | ".join("---:" for _ in all_buckets) + " | ---: |",
            ]
        )
        for run in runs:
            bk = run["by_kv128k_bucket"]
            cells = [run["label"]]
            for b in all_buckets:
                cells.append(_fmt_cell(bk.get(str(b))))
            s16 = bk.get("16384")
            s128 = bk.get("131072")
            if s16 and s128 and s16.get("total") and s128.get("total"):
                drop_pp = round((float(s128["pass_at_1"]) - float(s16["pass_at_1"])) * 100.0, 2)
                cells.append(_fmt_pp(drop_pp))
            else:
                cells.append("n/a")
            lines.append("| " + " | ".join(cells) + " |")

    present_depths = {f"{float(d):.2f}" for run in runs for d in run["by_needle_depth"].keys()}
    if present_depths:
        std_depths = {f"{d:.2f}" for d in KV128K_NEEDLE_DEPTHS}
        all_depths = sorted(std_depths | present_depths, key=float)
        lines.extend(
            [
                "",
                "## Needle-Depth Recall",
                "",
                "| Run Label | " + " | ".join(all_depths) + " |",
                "| :--- | " + " | ".join("---:" for _ in all_depths) + " |",
            ]
        )
        for run in runs:
            bd = run["by_needle_depth"]
            cells = [run["label"]] + [_fmt_cell(bd.get(d)) for d in all_depths]
            lines.append("| " + " | ".join(cells) + " |")

    all_langs = sorted({lang for run in runs for lang in run["by_language"].keys()})
    if all_langs:
        lines.extend(
            [
                "",
                "## Language Breakdown",
                "",
                "| Run Label | " + " | ".join(all_langs) + " |",
                "| :--- | " + " | ".join("---:" for _ in all_langs) + " |",
            ]
        )
        for run in runs:
            bl = run["by_language"]
            cells = [run["label"]] + [_fmt_cell(bl.get(lang)) for lang in all_langs]
            lines.append("| " + " | ".join(cells) + " |")

    paired_rows = [run for run in runs if not run["is_baseline"] and run["delta_vs_baseline"].get("paired_overlap")]
    if paired_rows:
        lines.extend(
            [
                "",
                f"## Paired Task Delta vs `{base_label}`",
                "",
                "| Run Label | Shared Tasks | Both Pass | Both Fail | Regressions (Base Only) | Improvements (Run Only) | Net Delta |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for run in paired_rows:
            po = run["delta_vs_baseline"]["paired_overlap"]
            net = int(po["net_task_delta"])
            net_str = f"+{net}" if net > 0 else str(net)
            cells = [
                run["label"],
                str(po["shared_tasks"]),
                str(po["both_pass"]),
                str(po["both_fail"]),
                str(po["regressions_baseline_only_pass"]),
                str(po["improvements_candidate_only_pass"]),
                net_str,
            ]
            lines.append("| " + " | ".join(cells) + " |")

    return "\n".join(lines) + "\n"


def run_eval_suite(
    *,
    dataset_path: Path | str,
    base_url: str,
    model: str,
    label: str,
    out_dir: Path | str,
    api_key: str | None = None,
    api_key_env: str | None = None,
    limit: int | None = None,
    pillar_filter: str | None = None,
    temperature: float = 0.0,
    max_tokens: int | None = None,
    extra_body: dict[str, Any] | None = None,
    max_tool_turns: int = 12,
    timeout: int = 600,
    concurrency: int = 1,
    checkpoint_path: Path | str | None = None,
    max_retries: int = 3,
    retry_backoff_s: float = 1.0,
    progress_stream: Any = None,
) -> tuple[dict[str, Any], Path, Path]:
    """Run QuantCliff eval concurrently with optional crash-proof JSONL checkpoint resume."""
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    if max_tokens is not None and max_tokens < 1:
        raise ValueError("max_tokens must be >= 1 when specified")

    rows = load_eval_rows(dataset_path)
    if pillar_filter:
        rows = [r for r in rows if r.get("pillar") == pillar_filter]
    if limit is not None and limit > 0:
        rows = rows[:limit]

    key = api_key if api_key is not None else resolve_openai_api_key(base_url, api_key_env)
    root_url = _normalize_root(base_url)
    stream = sys.stdout if progress_stream is None else progress_stream

    ckpt_file = Path(checkpoint_path) if checkpoint_path is not None else None
    completed_by_id: dict[str, dict[str, Any]] = {}
    if ckpt_file is not None:
        ckpt_file.parent.mkdir(parents=True, exist_ok=True)
        existing = load_checkpoint_results(ckpt_file)
        for row in rows:
            tid = str(row["task_id"])
            if tid in existing:
                completed_by_id[tid] = existing[tid]

    resumed_count = len(completed_by_id)
    pending_rows = [r for r in rows if str(r["task_id"]) not in completed_by_id]
    total_tasks = len(rows)
    done_count = resumed_count

    if resumed_count > 0 and ckpt_file is not None:
        print(
            f"[resume] Loaded {resumed_count}/{total_tasks} completed task(s) from {ckpt_file}",
            file=stream,
            flush=True,
        )

    lock = threading.Lock()
    ckpt_fh = ckpt_file.open("a", encoding="utf-8") if ckpt_file is not None else None

    def _record_result(res: dict[str, Any]) -> None:
        nonlocal done_count
        with lock:
            completed_by_id[str(res["task_id"])] = res
            if ckpt_fh is not None and res.get("infra_error") is not True:
                ckpt_fh.write(json.dumps(res, sort_keys=True) + "\n")
                ckpt_fh.flush()
                try:
                    os.fsync(ckpt_fh.fileno())
                except OSError:
                    pass
            done_count += 1
            infer_s = float(res.get("infer_seconds", res.get("seconds", 0.0)) or 0.0)
            print(
                f"[{done_count}/{total_tasks}] {res['task_id']} {res['pillar']} "
                f"pass={res['passed']} infer={infer_s:.1f}s",
                file=stream,
                flush=True,
            )

    def _eval_one(row: dict[str, Any]) -> dict[str, Any]:
        res = evaluate_single_row(
            row,
            root_url=root_url,
            model=model,
            api_key=key,
            temperature=temperature,
            max_tokens=max_tokens,
            extra_body=extra_body,
            max_tool_turns=max_tool_turns,
            timeout=timeout,
            max_retries=max_retries,
            retry_backoff_s=retry_backoff_s,
        )
        _record_result(res)
        return res

    try:
        if pending_rows:
            if concurrency == 1:
                for row in pending_rows:
                    _eval_one(row)
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                    futures = [pool.submit(_eval_one, row) for row in pending_rows]
                    for fut in concurrent.futures.as_completed(futures):
                        fut.result()
    finally:
        if ckpt_fh is not None:
            ckpt_fh.close()

    # Preserve exact input dataset row ordering
    per_task = [completed_by_id[str(r["task_id"])] for r in rows if str(r["task_id"]) in completed_by_id]
    run_config: dict[str, Any] = {
        "concurrency": concurrency,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "max_tool_turns": max_tool_turns,
        "timeout": timeout,
        "resumed_from_checkpoint": resumed_count,
        "newly_evaluated": len(pending_rows),
    }
    if extra_body:
        run_config["extra_body_keys"] = sorted(extra_body.keys())

    report = summarize_eval_results(
        per_task,
        label=label,
        model=model,
        base_url=base_url,
        dataset_path=str(dataset_path),
        run_config=run_config,
    )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%SZ")
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", label).strip("-").lower() or "eval"
    json_file = out_path / f"{ts}_{slug}.json"
    md_file = out_path / f"{ts}_{slug}.md"

    json_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_file.write_text(render_comparison_markdown([report]), encoding="utf-8")
    return report, json_file, md_file


# Alias matching Gate 6 documentation
evaluate_dataset = run_eval_suite
