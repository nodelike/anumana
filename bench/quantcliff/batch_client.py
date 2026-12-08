"""Zero-dependency Anthropic Message Batches client, cost estimator, and resumable wave ledger."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

from .config import (
    ANTHROPIC_API_BASE,
    ANTHROPIC_API_VERSION,
    BATCH_PRICING,
    DEFAULT_STATE_DIR,
    TOKENIZER_INFLATION_FACTOR,
    USER_AGENT,
    WORKLOAD_TIERS,
    compute_usage_cost_usd,
    default_budget_for_wave,
    estimate_text_tokens,
    load_anthropic_api_key,
    redact_secret,
)
from .prompts import build_wave_requests


class BudgetExceededError(RuntimeError):
    """Raised when projected or cumulative batch spend exceeds the configured USD ceiling."""


class AnthropicBatchError(RuntimeError):
    """Raised when the Anthropic Message Batches API returns an error."""


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _extract_system_text(params: dict[str, Any]) -> str:
    sys_val = params.get("system")
    if isinstance(sys_val, str):
        return sys_val
    if isinstance(sys_val, list):
        return "\n".join(str(b.get("text") or "") for b in sys_val if isinstance(b, dict))
    return ""


def _extract_user_text(params: dict[str, Any]) -> str:
    msgs = params.get("messages") or []
    parts: list[str] = []
    for msg in msgs:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            parts.extend(str(b.get("text") or "") for b in content if isinstance(b, dict))
    return "\n".join(parts)


def estimate_requests_cost(
    items: list[tuple[dict[str, Any], dict[str, Any]]],
    *,
    cache_hit_rate: float = 0.90,
) -> dict[str, Any]:
    """Estimate exact projected tokens and Batch 50%-off USD per workload and total.

    Applies the 1.3x Claude 5.5 tokenizer inflation factor and models 1-hour prompt
    caching (first call per workload writes cache at 2.0x batch input; cached reads
    bill at 0.05x batch input = 0.025x standard input).
    """
    by_workload: dict[str, dict[str, Any]] = {}

    grouped: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for req, meta in items:
        wl = str(meta.get("workload_id") or "unknown")
        grouped.setdefault(wl, []).append((req, meta))

    total_calls = 0
    total_uncached_in = 0
    total_cache_write = 0
    total_cache_read = 0
    total_out = 0
    total_usd = 0.0

    for wl, pairs in grouped.items():
        tier = WORKLOAD_TIERS.get(wl)
        model = str(pairs[0][0]["params"]["model"])
        effort = str((pairs[0][0]["params"].get("output_config") or {}).get("effort") or (tier.effort if tier else "medium"))
        pillar = str(pairs[0][1].get("pillar") or (tier.pillar if tier else wl))

        n = len(pairs)
        sys_tokens_per_call = estimate_text_tokens(_extract_system_text(pairs[0][0]["params"]), apply_inflation=True)
        user_tokens_sum = sum(
            estimate_text_tokens(_extract_user_text(req["params"]), apply_inflation=True)
            for req, _ in pairs
        )

        # Model 1h prompt caching: first request writes cache, remaining follow cache_hit_rate
        if n <= 1:
            cache_write_tok = sys_tokens_per_call * n
            cache_read_tok = 0
            sys_uncached_tok = 0
        else:
            cache_write_tok = sys_tokens_per_call
            remaining = n - 1
            hit_calls = int(round(remaining * max(0.0, min(1.0, cache_hit_rate))))
            miss_calls = remaining - hit_calls
            cache_read_tok = hit_calls * sys_tokens_per_call
            sys_uncached_tok = miss_calls * sys_tokens_per_call

        uncached_in_tok = user_tokens_sum + sys_uncached_tok
        out_per_call = tier.est_inflated_output_tokens if tier else int(round(2000 * TOKENIZER_INFLATION_FACTOR))
        out_tok = n * out_per_call

        cost_usd = compute_usage_cost_usd(
            model,
            uncached_input_tokens=uncached_in_tok,
            cache_write_1h_tokens=cache_write_tok,
            cache_read_tokens=cache_read_tok,
            output_tokens=out_tok,
        )

        by_workload[wl] = {
            "workload_id": wl,
            "pillar": pillar,
            "model": model,
            "effort": effort,
            "calls": n,
            "uncached_input_tokens": uncached_in_tok,
            "cache_write_1h_tokens": cache_write_tok,
            "cache_read_tokens": cache_read_tok,
            "est_output_tokens": out_tok,
            "projected_usd": round(cost_usd, 4),
        }

        total_calls += n
        total_uncached_in += uncached_in_tok
        total_cache_write += cache_write_tok
        total_cache_read += cache_read_tok
        total_out += out_tok
        total_usd += cost_usd

    return {
        "tokenizer_inflation_factor": TOKENIZER_INFLATION_FACTOR,
        "cache_hit_rate_assumption": cache_hit_rate,
        "total_calls": total_calls,
        "total_uncached_input_tokens": total_uncached_in,
        "total_cache_write_1h_tokens": total_cache_write,
        "total_cache_read_tokens": total_cache_read,
        "total_est_output_tokens": total_out,
        "total_projected_usd": round(total_usd, 4),
        "workloads": by_workload,
    }


def format_cost_estimate(estimate: dict[str, Any], *, max_usd: float | None = None, wave: str | None = None) -> str:
    """Format a clean ASCII/Markdown projection table with zero em dashes."""
    lines: list[str] = []
    title = f"QuantCliff-128K Batch Cost Estimate ({wave})" if wave else "QuantCliff-128K Batch Cost Estimate"
    lines.append(title)
    lines.append(
        f"Tokenizer inflation: {estimate['tokenizer_inflation_factor']}x | "
        f"1h cache hit assumption: {estimate['cache_hit_rate_assumption'] * 100:.0f}% | "
        f"Batch discount: 50% off standard"
    )
    lines.append("")
    lines.append(f"{'Workload':22s} {'Model':18s} {'Effort':7s} {'Calls':>6s} {'Out MTok':>9s} {'Est USD':>9s}")
    lines.append("-" * 77)
    for wl, row in estimate["workloads"].items():
        out_mtok = row["est_output_tokens"] / 1_000_000.0
        lines.append(
            f"{wl:22s} {row['model']:18s} {row['effort']:7s} "
            f"{row['calls']:6d} {out_mtok:9.3f} ${row['projected_usd']:8.4f}"
        )
    lines.append("-" * 77)
    tot_out_mtok = estimate["total_est_output_tokens"] / 1_000_000.0
    lines.append(
        f"{'TOTAL':22s} {'':18s} {'':7s} "
        f"{estimate['total_calls']:6d} {tot_out_mtok:9.3f} ${estimate['total_projected_usd']:8.4f}"
    )
    if max_usd is not None:
        status = "WITHIN BUDGET" if estimate["total_projected_usd"] <= max_usd else "EXCEEDS BUDGET"
        lines.append(f"Budget guard: ${max_usd:.2f} ceiling -> {status}")
    return "\n".join(lines)


def _chunk_hash(requests: list[dict[str, Any]]) -> str:
    raw = json.dumps(requests, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def partition_into_chunks(
    items: list[tuple[dict[str, Any], dict[str, Any]]],
    *,
    chunk_size: int = 500,
) -> list[dict[str, Any]]:
    """Group requests by workload so every chunk maximizes 1h prompt cache hits."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    grouped: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for req, meta in items:
        wl = str(meta.get("workload_id") or "unknown")
        grouped.setdefault(wl, []).append((req, meta))

    chunks: list[dict[str, Any]] = []
    for wl, pairs in grouped.items():
        for offset in range(0, len(pairs), chunk_size):
            sub = pairs[offset : offset + chunk_size]
            reqs = [r for r, _ in sub]
            metas = [m for _, m in sub]
            chunks.append(
                {
                    "workload_id": wl,
                    "chunk_index": offset // chunk_size,
                    "chunk_hash": _chunk_hash(reqs),
                    "requests": reqs,
                    "metas": metas,
                }
            )
    return chunks


class WaveLedger:
    """Resumable JSON ledger tracking submitted chunks, batch IDs, downloads, and spend."""

    def __init__(self, state_dir: Path | str = DEFAULT_STATE_DIR) -> None:
        self.state_dir = Path(state_dir)
        self.ledger_path = self.state_dir / "ledger.json"
        self.data: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        if self.ledger_path.exists():
            return json.loads(self.ledger_path.read_text(encoding="utf-8"))
        return {"version": 1, "created_at": _utc_now_iso(), "waves": {}, "batches": {}}

    def save(self) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.ledger_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, self.ledger_path)

    def find_submitted_chunk(self, wave: str, chunk_hash: str) -> dict[str, Any] | None:
        wave_entry = self.data.get("waves", {}).get(wave) or {}
        for rec in wave_entry.get("chunks", []):
            if rec.get("chunk_hash") == chunk_hash and rec.get("status") not in ("canceled", "cancelled", "errored"):
                return rec
        return None

    def record_submission(
        self,
        *,
        wave: str,
        workload_id: str,
        chunk_index: int,
        chunk_hash: str,
        batch_response: dict[str, Any],
        request_count: int,
        projected_usd: float,
    ) -> None:
        batch_id = str(batch_response["id"])
        wave_entry = self.data.setdefault("waves", {}).setdefault(
            wave, {"wave": wave, "created_at": _utc_now_iso(), "chunks": []}
        )
        chunk_rec = {
            "workload_id": workload_id,
            "chunk_index": chunk_index,
            "chunk_hash": chunk_hash,
            "batch_id": batch_id,
            "request_count": request_count,
            "projected_usd": round(projected_usd, 4),
            "status": batch_response.get("processing_status", "in_progress"),
            "submitted_at": _utc_now_iso(),
            "results_path": None,
        }
        wave_entry["chunks"] = [c for c in wave_entry["chunks"] if c.get("chunk_hash") != chunk_hash]
        wave_entry["chunks"].append(chunk_rec)
        self.data.setdefault("batches", {})[batch_id] = {
            "batch_id": batch_id,
            "wave": wave,
            "workload_id": workload_id,
            "chunk_hash": chunk_hash,
            "request_count": request_count,
            "projected_usd": round(projected_usd, 4),
            "processing_status": batch_response.get("processing_status", "in_progress"),
            "request_counts": batch_response.get("request_counts") or {},
            "results_url": batch_response.get("results_url"),
            "results_path": None,
            "usage_summary": None,
            "updated_at": _utc_now_iso(),
        }
        self.save()

    def update_batch(self, batch_id: str, batch_response: dict[str, Any]) -> None:
        entry = self.data.setdefault("batches", {}).setdefault(batch_id, {"batch_id": batch_id})
        status = batch_response.get("processing_status", entry.get("processing_status", "unknown"))
        entry["processing_status"] = status
        entry["request_counts"] = batch_response.get("request_counts") or entry.get("request_counts") or {}
        if batch_response.get("results_url"):
            entry["results_url"] = batch_response["results_url"]
        entry["updated_at"] = _utc_now_iso()
        for wave_entry in self.data.get("waves", {}).values():
            for chunk in wave_entry.get("chunks", []):
                if chunk.get("batch_id") == batch_id:
                    chunk["status"] = status
        self.save()

    def record_download(self, batch_id: str, results_path: Path, usage_summary: dict[str, Any]) -> None:
        entry = self.data.setdefault("batches", {}).setdefault(batch_id, {"batch_id": batch_id})
        entry["results_path"] = str(results_path)
        entry["usage_summary"] = usage_summary
        entry["updated_at"] = _utc_now_iso()
        for wave_entry in self.data.get("waves", {}).values():
            for chunk in wave_entry.get("chunks", []):
                if chunk.get("batch_id") == batch_id:
                    chunk["results_path"] = str(results_path)
        self.save()

    def list_wave_batches(self, wave: str | None = None) -> list[dict[str, Any]]:
        batches = list(self.data.get("batches", {}).values())
        if wave is not None:
            batches = [b for b in batches if b.get("wave") == wave]
        return batches


class AnthropicBatchClient:
    """Zero-dependency stdlib urllib client for Anthropic Message Batches API."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        api_base: str = ANTHROPIC_API_BASE,
        api_version: str = ANTHROPIC_API_VERSION,
        timeout: int = 120,
        key_file: Path | None = None,
    ) -> None:
        self._api_key = api_key
        self._key_file = key_file
        self.api_base = api_base.rstrip("/")
        self.api_version = api_version
        self.timeout = timeout

    def _require_key(self) -> str:
        if not self._api_key:
            self._api_key = load_anthropic_api_key(key_file=self._key_file)
        return self._api_key

    def _headers(self) -> dict[str, str]:
        return {
            "x-api-key": self._require_key(),
            "anthropic-version": self.api_version,
            "content-type": "application/json",
            "user-agent": USER_AGENT,
        }

    def _request_json(
        self,
        method: str,
        path_or_url: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = path_or_url if path_or_url.startswith(("http://", "https://")) else f"{self.api_base}{path_or_url}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(url, data=data, headers=self._headers(), method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read(4096).decode("utf-8", errors="replace").strip()
            except Exception:
                body = ""
            finally:
                try:
                    exc.close()
                except Exception:
                    pass
            msg = f"Anthropic API HTTP {exc.code} on {method} {path_or_url}: {body[:500]}"
            raise AnthropicBatchError(redact_secret(msg, self._api_key)) from None
        except Exception as exc:
            msg = f"Anthropic API request failed on {method} {path_or_url}: {exc}"
            raise AnthropicBatchError(redact_secret(msg, self._api_key)) from None

    def create_batch(
        self,
        requests: list[dict[str, Any]],
        *,
        dry_run: bool = False,
        max_usd: float | None = None,
        request_metas: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Submit a Message Batch after enforcing budget guard and payload sanity checks."""
        if not requests:
            raise ValueError("Cannot create an empty Message Batch")
        metas = request_metas or [
            {"workload_id": "unknown", "pillar": "unknown", "custom_id": r.get("custom_id", "")}
            for r in requests
        ]
        est = estimate_requests_cost(list(zip(requests, metas)))
        if max_usd is not None and est["total_projected_usd"] > max_usd:
            raise BudgetExceededError(
                f"Projected batch spend ${est['total_projected_usd']:.4f} exceeds ceiling ${max_usd:.2f}. "
                "Refusing to submit."
            )
        if dry_run:
            return {
                "dry_run": True,
                "request_count": len(requests),
                "estimate": est,
            }
        return self._request_json("POST", "/messages/batches", {"requests": requests})

    def get_batch(self, batch_id: str) -> dict[str, Any]:
        safe_id = urllib.parse.quote(batch_id, safe="")
        return self._request_json("GET", f"/messages/batches/{safe_id}")

    def list_batches(self, *, limit: int = 20) -> dict[str, Any]:
        return self._request_json("GET", f"/messages/batches?limit={int(limit)}")

    def cancel_batch(self, batch_id: str) -> dict[str, Any]:
        safe_id = urllib.parse.quote(batch_id, safe="")
        return self._request_json("POST", f"/messages/batches/{safe_id}/cancel", {})

    def wait_batch(
        self,
        batch_id: str,
        *,
        poll_interval_s: float = 30.0,
        timeout_s: float = 86400.0,
        on_poll: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_s
        while True:
            info = self.get_batch(batch_id)
            if on_poll is not None:
                on_poll(info)
            status = info.get("processing_status")
            if status == "ended":
                return info
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for batch {batch_id} (last status: {status})")
            time.sleep(poll_interval_s)

    def download_results(
        self,
        batch_id: str,
        output_path: Path | str,
        *,
        results_url: str | None = None,
    ) -> dict[str, Any]:
        """Download JSONL results for a completed batch atomically and summarize usage/cost."""
        url = results_url
        if not url:
            info = self.get_batch(batch_id)
            url = info.get("results_url")
            if not url:
                raise AnthropicBatchError(
                    f"Batch {batch_id} has no results_url yet (status={info.get('processing_status')})"
                )

        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

        req = urllib.request.Request(url, headers=self._headers(), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw_bytes = resp.read()
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read(4096).decode("utf-8", errors="replace").strip()
            except Exception:
                body = ""
            finally:
                try:
                    exc.close()
                except Exception:
                    pass
            msg = f"Anthropic results download HTTP {exc.code} for {batch_id}: {body[:400]}"
            raise AnthropicBatchError(redact_secret(msg, self._api_key)) from None
        except Exception as exc:
            msg = f"Anthropic results download failed for {batch_id}: {exc}"
            raise AnthropicBatchError(redact_secret(msg, self._api_key)) from None

        tmp_path.write_bytes(raw_bytes)
        os.replace(tmp_path, out_path)
        return summarize_batch_jsonl(out_path)


_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)\n```", re.DOTALL)


def extract_json_from_text(text: str) -> dict[str, Any]:
    """Parse a JSON object from model text, tolerating accidental markdown fences."""
    cleaned = text.strip()
    if cleaned.startswith("{"):
        return json.loads(cleaned)
    m = _FENCE_RE.search(cleaned)
    if m:
        return json.loads(m.group(1).strip())
    first = cleaned.find("{")
    last = cleaned.rfind("}")
    if first != -1 and last > first:
        return json.loads(cleaned[first : last + 1])
    raise ValueError("No JSON object found in model output")


def parse_batch_result_line(line: dict[str, Any]) -> dict[str, Any]:
    """Extract custom_id, status, model, usage, raw text, and parsed JSON from one JSONL row."""
    custom_id = str(line.get("custom_id") or "")
    result = line.get("result") or {}
    rtype = str(result.get("type") or "unknown")
    if rtype != "succeeded":
        return {
            "custom_id": custom_id,
            "ok": False,
            "result_type": rtype,
            "error": result.get("error") or rtype,
            "parsed": None,
            "usage": {},
            "model": "",
        }
    msg = result.get("message") or {}
    model = str(msg.get("model") or "")
    usage = dict(msg.get("usage") or {})
    text_parts: list[str] = []
    for block in msg.get("content") or []:
        if isinstance(block, dict) and block.get("type") == "text":
            text_parts.append(str(block.get("text") or ""))
    full_text = "\n".join(text_parts).strip()
    try:
        parsed = extract_json_from_text(full_text)
        return {
            "custom_id": custom_id,
            "ok": True,
            "result_type": "succeeded",
            "model": model,
            "usage": usage,
            "text": full_text,
            "parsed": parsed,
        }
    except Exception as exc:
        return {
            "custom_id": custom_id,
            "ok": False,
            "result_type": "json_parse_error",
            "model": model,
            "usage": usage,
            "text": full_text,
            "error": str(exc),
            "parsed": None,
        }


def summarize_batch_jsonl(jsonl_path: Path | str) -> dict[str, Any]:
    """Compute exact token usage, cache hit ratio, and realized USD from a downloaded JSONL file."""
    path = Path(jsonl_path)
    succeeded = 0
    failed = 0
    parse_errors = 0
    uncached_in = 0
    cache_write = 0
    cache_read = 0
    out_tok = 0
    actual_usd = 0.0
    models_seen: set[str] = set()

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        row = json.loads(raw_line)
        rec = parse_batch_result_line(row)
        if rec["ok"]:
            succeeded += 1
        elif rec["result_type"] == "json_parse_error":
            parse_errors += 1
        else:
            failed += 1

        usage = rec.get("usage") or {}
        model = rec.get("model") or ""
        if model:
            models_seen.add(model)
        u_in = int(usage.get("input_tokens") or 0)
        u_cw = int(usage.get("cache_creation_input_tokens") or 0)
        u_cr = int(usage.get("cache_read_input_tokens") or 0)
        u_out = int(usage.get("output_tokens") or 0)
        uncached_in += u_in
        cache_write += u_cw
        cache_read += u_cr
        out_tok += u_out
        if model in BATCH_PRICING:
            actual_usd += compute_usage_cost_usd(
                model,
                uncached_input_tokens=u_in,
                cache_write_1h_tokens=u_cw,
                cache_read_tokens=u_cr,
                output_tokens=u_out,
            )

    total_in = uncached_in + cache_write + cache_read
    cache_hit_ratio = (cache_read / total_in) if total_in > 0 else 0.0
    return {
        "succeeded": succeeded,
        "failed": failed,
        "parse_errors": parse_errors,
        "models": sorted(models_seen),
        "uncached_input_tokens": uncached_in,
        "cache_write_1h_tokens": cache_write,
        "cache_read_tokens": cache_read,
        "output_tokens": out_tok,
        "cache_hit_ratio": round(cache_hit_ratio, 4),
        "actual_usd": round(actual_usd, 6),
    }


def submit_wave(
    wave: str,
    *,
    client: AnthropicBatchClient | None = None,
    ledger: WaveLedger | None = None,
    state_dir: Path | str = DEFAULT_STATE_DIR,
    dry_run: bool = False,
    max_usd: float | None = None,
    chunk_size: int = 500,
    limit_per_workload: int | None = None,
    force: bool = False,
    qa_candidates: list[dict[str, Any]] | None = None,
    repair_items: list[tuple[dict[str, Any], list[str], str]] | None = None,
) -> dict[str, Any]:
    """Estimate, guard budget, partition into cached chunks, and submit a wave resumable via ledger."""
    ceiling = default_budget_for_wave(wave) if max_usd is None else float(max_usd)
    items = build_wave_requests(
        wave,
        limit_per_workload=limit_per_workload,
        qa_candidates=qa_candidates,
        repair_items=repair_items,
    )
    estimate = estimate_requests_cost(items)
    if estimate["total_projected_usd"] > ceiling:
        raise BudgetExceededError(
            f"Wave {wave!r} projected cost ${estimate['total_projected_usd']:.4f} exceeds "
            f"--max-usd ${ceiling:.2f}. Refusing to submit."
        )

    chunks = partition_into_chunks(items, chunk_size=chunk_size)
    if dry_run:
        return {
            "wave": wave,
            "dry_run": True,
            "max_usd": ceiling,
            "chunk_count": len(chunks),
            "estimate": estimate,
            "submitted_batches": [],
            "skipped_chunks": 0,
        }

    active_ledger = ledger if ledger is not None else WaveLedger(state_dir)
    active_client = client if client is not None else AnthropicBatchClient()

    submitted: list[dict[str, Any]] = []
    skipped = 0
    for chunk in chunks:
        existing = None if force else active_ledger.find_submitted_chunk(wave, chunk["chunk_hash"])
        if existing is not None:
            skipped += 1
            submitted.append(
                {
                    "workload_id": chunk["workload_id"],
                    "chunk_index": chunk["chunk_index"],
                    "batch_id": existing["batch_id"],
                    "resumed": True,
                    "status": existing.get("status", "in_progress"),
                }
            )
            continue

        chunk_est = estimate_requests_cost(list(zip(chunk["requests"], chunk["metas"])))
        resp = active_client.create_batch(
            chunk["requests"],
            dry_run=False,
            max_usd=ceiling,
            request_metas=chunk["metas"],
        )
        active_ledger.record_submission(
            wave=wave,
            workload_id=chunk["workload_id"],
            chunk_index=chunk["chunk_index"],
            chunk_hash=chunk["chunk_hash"],
            batch_response=resp,
            request_count=len(chunk["requests"]),
            projected_usd=chunk_est["total_projected_usd"],
        )
        submitted.append(
            {
                "workload_id": chunk["workload_id"],
                "chunk_index": chunk["chunk_index"],
                "batch_id": resp["id"],
                "resumed": False,
                "status": resp.get("processing_status", "in_progress"),
            }
        )

    return {
        "wave": wave,
        "dry_run": False,
        "max_usd": ceiling,
        "chunk_count": len(chunks),
        "estimate": estimate,
        "submitted_batches": submitted,
        "skipped_chunks": skipped,
    }
