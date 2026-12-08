"""OpenAI-compatible evaluation and calibration runner for QuantCliff-128K / QuantCliff-Lite-300.

Evaluates any OpenAI-compatible inference server (oMLX, vLLM, Colab BF16, llama-server)
across all 4 pillars using local sandboxed code execution and deterministic mock-tool
replay, measuring pure inference timing (excluding sandbox grading), capturing server
timings / reasoning telemetry, and emitting paired JSON + Markdown comparison tables.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from .config import EVAL_ONLY_CANARY, USER_AGENT, redact_secret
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


def _openai_chat(
    root_url: str,
    payload: dict[str, Any],
    api_key: str | None,
    timeout: int = 600,
) -> tuple[dict[str, Any], float]:
    headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        root_url + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            out = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read(2048).decode("utf-8", errors="replace").strip()
        except Exception:
            body = ""
        finally:
            try:
                exc.close()
            except Exception:
                pass
        raise RuntimeError(redact_secret(f"HTTPError {exc.code}: {body[:400]}", api_key)) from None
    except Exception as exc:
        raise RuntimeError(redact_secret(str(exc), api_key)) from None
    return out, time.monotonic() - t0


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
    max_tool_turns: int = 12,
    timeout: int = 600,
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

            for turn in range(max_tool_turns):
                turns_used = turn + 1
                resp, call_secs = _openai_chat(
                    root_url,
                    {
                        "model": model,
                        "messages": messages,
                        "tools": tools,
                        "temperature": temperature,
                    },
                    api_key,
                    timeout=timeout,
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

                choice = (resp.get("choices") or [{}])[0]
                finish_reason = choice.get("finish_reason")
                msg = choice.get("message") or {}
                reasoning_chars += len(str(msg.get("reasoning_content") or msg.get("reasoning") or ""))
                tool_calls = msg.get("tool_calls") or []
                raw_content = str(msg.get("content") or "")
                cleaned_content, think_chars = strip_think_tags(raw_content)
                reasoning_chars += think_chars

                if not tool_calls:
                    final_answer = cleaned_content
                    break

                messages.append({"role": "assistant", "content": raw_content, "tool_calls": tool_calls})
                for tc in tool_calls:
                    fn = tc.get("function") or {}
                    tool_out = sim.invoke_tool(str(fn.get("name") or ""), fn.get("arguments"))
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(tc.get("id") or f"call_{turns_used}"),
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
            }

        # Code generation pillars: time HTTP inference strictly separately from sandbox grading
        sys_msg = (
            "Solve the following programming benchmark task accurately. "
            "Return only the complete solution code inside a single fenced code block."
        )
        user_msg = str(row["prompt"])
        if pillar == "spec_decode_suite" and row.get("starter_code"):
            user_msg += f"\n\nSTARTER CODE:\n```\n{row['starter_code']}\n```"

        resp, infer_seconds = _openai_chat(
            root_url,
            {
                "model": model,
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user_msg},
                ],
                "temperature": temperature,
            },
            api_key,
            timeout=timeout,
        )
        usage = resp.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        rtok = _extract_reasoning_tokens(usage)
        if rtok is not None:
            saw_reasoning_tokens = True
            reasoning_tokens_total = rtok

        choice = (resp.get("choices") or [{}])[0]
        finish_reason = choice.get("finish_reason")
        msg = choice.get("message") or {}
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


def summarize_eval_results(
    results: list[dict[str, Any]],
    *,
    label: str,
    model: str,
    base_url: str,
    dataset_path: str,
) -> dict[str, Any]:
    """Aggregate pass@1 overall, by pillar, by language, and by 128K bucket/depth."""
    total = len(results)
    passed_total = sum(1 for r in results if r["passed"])

    def _group_stats(key_fn) -> dict[str, dict[str, Any]]:
        buckets: dict[str, list[dict[str, Any]]] = {}
        for r in results:
            k = key_fn(r)
            if k is None:
                continue
            buckets.setdefault(str(k), []).append(r)
        out: dict[str, dict[str, Any]] = {}
        for k in sorted(buckets):
            items = buckets[k]
            p = sum(1 for x in items if x["passed"])
            out[k] = {
                "passed": p,
                "total": len(items),
                "pass_at_1": round(p / len(items), 4) if items else 0.0,
            }
        return out

    tps_vals = [float(r["decode_tps"]) for r in results if r.get("decode_tps", 0) > 0]
    e2e_vals = [float(r["end_to_end_tps"]) for r in results if r.get("end_to_end_tps", 0) > 0]
    mean_tps = round(sum(tps_vals) / len(tps_vals), 2) if tps_vals else 0.0
    mean_e2e_tps = round(sum(e2e_vals) / len(e2e_vals), 2) if e2e_vals else 0.0

    return {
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
            "mean_end_to_end_tps": mean_e2e_tps,
        },
        "by_pillar": _group_stats(lambda r: r["pillar"]),
        "by_language": _group_stats(lambda r: r["language"]),
        "by_kv128k_bucket": _group_stats(
            lambda r: r["context_bucket_tokens"] if int(r.get("context_bucket_tokens") or 0) > 0 else None
        ),
        "by_needle_depth": _group_stats(
            lambda r: f"{float(r['needle_depth']):.2f}" if float(r.get("needle_depth", -1.0)) >= 0.0 else None
        ),
        "results": results,
    }


def render_comparison_markdown(reports: list[dict[str, Any]]) -> str:
    """Render a paired Markdown comparison table across one or more evaluation runs (zero em dashes)."""
    pillars = ("precision_code", "kv128k_repo", "tool_recovery", "spec_decode_suite")
    lines = [
        "# QuantCliff-128K Evaluation Comparison",
        "",
        f"Eval-only diagnostic benchmark (`canary`: `{EVAL_ONLY_CANARY}`).",
        "",
        "| Run Label | Model | Overall pass@1 | precision_code | kv128k_repo | tool_recovery | spec_decode_suite | Mean tok/s |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def _fmt_cell(stats: dict[str, Any] | None) -> str:
        if not stats or not stats.get("total"):
            return "n/a"
        return f"{stats['pass_at_1'] * 100:.1f}% ({stats['passed']}/{stats['total']})"

    for rep in reports:
        ov = rep.get("overall") or {}
        bp = rep.get("by_pillar") or {}
        row_cells = [
            str(rep.get("label") or rep.get("model") or "run"),
            f"`{rep.get('model', 'unknown')}`",
            _fmt_cell(ov),
            *[_fmt_cell(bp.get(p)) for p in pillars],
            f"{ov.get('mean_decode_tps', 0.0):.1f}",
        ]
        lines.append("| " + " | ".join(row_cells) + " |")

    all_buckets = sorted(
        {int(b) for rep in reports for b in (rep.get("by_kv128k_bucket") or {}).keys()}
    )
    if all_buckets:
        lines.extend(
            [
                "",
                "## KV-128K Context Bucket Breakdown",
                "",
                "| Run Label | " + " | ".join(f"{b // 1024}K" for b in all_buckets) + " |",
                "| :--- | " + " | ".join("---:" for _ in all_buckets) + " |",
            ]
        )
        for rep in reports:
            bk = rep.get("by_kv128k_bucket") or {}
            cells = [str(rep.get("label") or rep.get("model") or "run")]
            for b in all_buckets:
                cells.append(_fmt_cell(bk.get(str(b))))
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
    timeout: int = 600,
) -> tuple[dict[str, Any], Path, Path]:
    """Run QuantCliff eval against an OpenAI-compatible server and write paired JSON + Markdown."""
    rows = load_eval_rows(dataset_path)
    if pillar_filter:
        rows = [r for r in rows if r.get("pillar") == pillar_filter]
    if limit is not None and limit > 0:
        rows = rows[:limit]

    key = api_key if api_key is not None else resolve_openai_api_key(base_url, api_key_env)
    root_url = _normalize_root(base_url)

    per_task = [
        evaluate_single_row(
            row,
            root_url=root_url,
            model=model,
            api_key=key,
            temperature=temperature,
            timeout=timeout,
        )
        for row in rows
    ]
    report = summarize_eval_results(
        per_task,
        label=label,
        model=model,
        base_url=base_url,
        dataset_path=str(dataset_path),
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
