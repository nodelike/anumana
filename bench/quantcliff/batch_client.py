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
    DEFAULT_FULL_BUDGET_USD,
    DEFAULT_STATE_DIR,
    TOKENIZER_INFLATION_FACTOR,
    USER_AGENT,
    WORKLOAD_TIERS,
    compute_usage_cost_usd,
    default_budget_for_wave,
    estimate_text_tokens,
    load_anthropic_api_key,
    normalize_model_id,
    redact_secret,
)
from .prompts import build_wave_requests


class BudgetExceededError(RuntimeError):
    """Raised when projected or cumulative batch spend exceeds the configured USD ceiling."""


class PendingIntentError(RuntimeError):
    """Raised when an unreconciled 'submitting' intent exists in the ledger."""


class AnthropicBatchError(RuntimeError):
    """Raised when the Anthropic Message Batches API returns an error."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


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
    bill at 0.05x batch input on Opus/Sonnet and 0.10x on Haiku).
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
    total_worst_out = 0
    total_usd = 0.0
    total_worst_usd = 0.0

    for wl, pairs in grouped.items():
        tier = WORKLOAD_TIERS.get(wl)
        model = str(pairs[0][0]["params"]["model"])
        effort = str((pairs[0][0]["params"].get("output_config") or {}).get("effort") or (tier.effort if tier else "medium"))
        pillar = str(pairs[0][1].get("pillar") or (tier.pillar if tier else wl))

        n = len(pairs)
        sys_tokens_per_call = estimate_text_tokens(_extract_system_text(pairs[0][0]["params"]), apply_inflation=True)
        user_tokens_list = [
            estimate_text_tokens(_extract_user_text(req["params"]), apply_inflation=True)
            for req, _ in pairs
        ]
        user_tokens_sum = sum(user_tokens_list)
        max_prompt_per_call = sys_tokens_per_call + (max(user_tokens_list) if user_tokens_list else 0)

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
        max_tok_per_call = max(int(req["params"].get("max_tokens") or out_per_call) for req, _ in pairs)
        out_tok = n * min(out_per_call, max_tok_per_call)
        worst_out_tok = sum(int(req["params"].get("max_tokens") or out_per_call) for req, _ in pairs)

        cost_usd = compute_usage_cost_usd(
            model,
            uncached_input_tokens=uncached_in_tok,
            cache_write_1h_tokens=cache_write_tok,
            cache_read_tokens=cache_read_tok,
            output_tokens=out_tok,
            prompt_tokens_for_tier=max_prompt_per_call,
        )
        worst_cost_usd = compute_usage_cost_usd(
            model,
            uncached_input_tokens=uncached_in_tok,
            cache_write_1h_tokens=cache_write_tok,
            cache_read_tokens=cache_read_tok,
            output_tokens=worst_out_tok,
            prompt_tokens_for_tier=max_prompt_per_call,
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
            "worst_case_output_tokens": worst_out_tok,
            "projected_usd": round(cost_usd, 4),
            "worst_case_max_tokens_usd": round(worst_cost_usd, 4),
        }

        total_calls += n
        total_uncached_in += uncached_in_tok
        total_cache_write += cache_write_tok
        total_cache_read += cache_read_tok
        total_out += out_tok
        total_worst_out += worst_out_tok
        total_usd += cost_usd
        total_worst_usd += worst_cost_usd

    return {
        "tokenizer_inflation_factor": TOKENIZER_INFLATION_FACTOR,
        "cache_hit_rate_assumption": cache_hit_rate,
        "total_calls": total_calls,
        "total_uncached_input_tokens": total_uncached_in,
        "total_cache_write_1h_tokens": total_cache_write,
        "total_cache_read_tokens": total_cache_read,
        "total_est_output_tokens": total_out,
        "total_worst_case_output_tokens": total_worst_out,
        "total_projected_usd": round(total_usd, 4),
        "total_worst_case_max_tokens_usd": round(total_worst_usd, 4),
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
                    "custom_ids": [str(r["custom_id"]) for r in reqs],
                    "requests": reqs,
                    "metas": metas,
                }
            )
    return chunks


_INACTIVE_STATUSES = frozenset({"canceled", "cancelled", "errored", "failed_pre_post"})


class WaveLedger:
    """Resumable JSON ledger tracking pre-POST intents, submitted custom_ids, batches, and cumulative spend."""

    def __init__(self, state_dir: Path | str = DEFAULT_STATE_DIR) -> None:
        self.state_dir = Path(state_dir)
        self.ledger_path = self.state_dir / "ledger.json"
        self.data: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        if self.ledger_path.exists():
            loaded = json.loads(self.ledger_path.read_text(encoding="utf-8"))
            loaded.setdefault("waves", {})
            loaded.setdefault("batches", {})
            loaded.setdefault("intents", {})
            return loaded
        return {"version": 2, "created_at": _utc_now_iso(), "waves": {}, "batches": {}, "intents": {}}

    def save(self) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.ledger_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, self.ledger_path)

    def pending_intents(self) -> list[dict[str, Any]]:
        return [
            rec
            for rec in (self.data.get("intents") or {}).values()
            if rec.get("status") == "submitting"
        ]

    def begin_submission_intent(
        self,
        *,
        wave: str,
        workload_id: str,
        chunk_index: int,
        chunk_hash: str,
        custom_ids: list[str],
        projected_usd: float,
    ) -> None:
        """Persist a 'submitting' intent BEFORE calling POST /v1/messages/batches."""
        self.data.setdefault("intents", {})[chunk_hash] = {
            "wave": wave,
            "workload_id": workload_id,
            "chunk_index": chunk_index,
            "chunk_hash": chunk_hash,
            "custom_ids": list(custom_ids),
            "request_count": len(custom_ids),
            "projected_usd": round(projected_usd, 4),
            "status": "submitting",
            "started_at": _utc_now_iso(),
        }
        self.save()

    def clear_intent(self, chunk_hash: str) -> None:
        intents = self.data.get("intents") or {}
        if chunk_hash in intents:
            del intents[chunk_hash]
            self.save()

    def active_custom_ids(self) -> dict[str, str]:
        """Map every active submitted or submitting custom_id -> batch_id (or 'submitting:<hash>')."""
        mapping: dict[str, str] = {}
        for bid, b in (self.data.get("batches") or {}).items():
            if str(b.get("processing_status") or "") in _INACTIVE_STATUSES:
                continue
            for cid in b.get("custom_ids") or []:
                mapping[str(cid)] = str(bid)
        for chash, intent in (self.data.get("intents") or {}).items():
            if intent.get("status") == "submitting":
                for cid in intent.get("custom_ids") or []:
                    mapping[str(cid)] = f"submitting:{chash}"
        return mapping

    def total_committed_usd(self) -> float:
        """Cumulative spend across all waves: actual USD for downloaded batches + projected for active/submitting."""
        total = 0.0
        for b in (self.data.get("batches") or {}).values():
            status = str(b.get("processing_status") or "")
            if status in _INACTIVE_STATUSES:
                continue
            usage = b.get("usage_summary")
            if isinstance(usage, dict) and isinstance(usage.get("actual_usd"), (int, float)):
                total += float(usage["actual_usd"])
            else:
                total += float(b.get("projected_usd") or 0.0)
        for intent in self.pending_intents():
            total += float(intent.get("projected_usd") or 0.0)
        return round(total, 6)

    def find_submitted_chunk(self, wave: str, chunk_hash: str) -> dict[str, Any] | None:
        # Check across ALL waves for identical chunk_hash to handle wave aliases
        for wave_entry in (self.data.get("waves") or {}).values():
            for rec in wave_entry.get("chunks", []):
                if rec.get("chunk_hash") == chunk_hash and rec.get("status") not in _INACTIVE_STATUSES:
                    return rec
        return None

    def record_submission(
        self,
        *,
        wave: str,
        workload_id: str,
        chunk_index: int,
        chunk_hash: str,
        custom_ids: list[str],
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
            "custom_ids": list(custom_ids),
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
            "custom_ids": list(custom_ids),
            "request_count": request_count,
            "projected_usd": round(projected_usd, 4),
            "processing_status": batch_response.get("processing_status", "in_progress"),
            "request_counts": batch_response.get("request_counts") or {},
            "results_url": batch_response.get("results_url"),
            "results_path": None,
            "usage_summary": None,
            "updated_at": _utc_now_iso(),
        }
        # Clear any pre-POST intent for this chunk now that batch_id is persisted
        (self.data.get("intents") or {}).pop(chunk_hash, None)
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

    def _headers(self, *, include_content_type: bool = False) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._require_key()}",
            "anthropic-version": self.api_version,
            "user-agent": USER_AGENT,
        }
        if include_content_type:
            headers["content-type"] = "application/json"
        return headers

    def _request_json(
        self,
        method: str,
        path_or_url: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = path_or_url if path_or_url.startswith(("http://", "https://")) else f"{self.api_base}{path_or_url}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            url,
            data=data,
            headers=self._headers(include_content_type=(payload is not None)),
            method=method,
        )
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
            raise AnthropicBatchError(redact_secret(msg, self._api_key), status_code=exc.code) from None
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
        strict_worst_case = all(
            ((r.get("params") or {}).get("thinking") or {}).get("type") == "disabled"
            for r in requests
        )
        guarded_usd = _effective_guarded_usd(est, strict_worst_case=strict_worst_case)
        if max_usd is not None and guarded_usd > max_usd:
            raise BudgetExceededError(
                f"Guarded batch spend ${guarded_usd:.4f} (projected=${est['total_projected_usd']:.4f}, "
                f"worst_case=${est['total_worst_case_max_tokens_usd']:.4f}) exceeds ceiling ${max_usd:.2f}. "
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

        req = urllib.request.Request(url, headers=self._headers(include_content_type=False), method="GET")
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
            raise AnthropicBatchError(redact_secret(msg, self._api_key), status_code=exc.code) from None
        except Exception as exc:
            msg = f"Anthropic results download failed for {batch_id}: {exc}"
            raise AnthropicBatchError(redact_secret(msg, self._api_key)) from None

        tmp_path.write_bytes(raw_bytes)
        os.replace(tmp_path, out_path)
        return summarize_batch_jsonl(out_path)


def reconcile_submitting_intents(
    client: AnthropicBatchClient,
    ledger: WaveLedger,
    *,
    limit: int = 100,
) -> dict[str, Any]:
    """Reconcile any 'submitting' ledger intents against GET /v1/messages/batches.

    Matches unknown remote batches created after an intent's timestamp with matching
    request counts, or clears stale intents when no corresponding remote batch exists.
    """
    pending = ledger.pending_intents()
    if not pending:
        return {"reconciled": 0, "matched": [], "cleared": []}

    remote_resp = client.list_batches(limit=limit)
    remote_batches = list(remote_resp.get("data") or [])
    known_ids = set((ledger.data.get("batches") or {}).keys())
    unknown_remote = [b for b in remote_batches if str(b.get("id") or "") not in known_ids]

    matched: list[dict[str, str]] = []
    cleared: list[str] = []

    for intent in pending:
        chash = str(intent["chunk_hash"])
        req_count = int(intent.get("request_count") or 0)
        started_at = str(intent.get("started_at") or "")
        found = None
        for rb in unknown_remote:
            counts = rb.get("request_counts") or {}
            rb_total = sum(int(v) for v in counts.values() if isinstance(v, int))
            rb_created = str(rb.get("created_at") or "")
            if rb_total == req_count and (not rb_created or not started_at or rb_created >= started_at):
                found = rb
                break
        if found is not None:
            unknown_remote.remove(found)
            ledger.record_submission(
                wave=str(intent["wave"]),
                workload_id=str(intent["workload_id"]),
                chunk_index=int(intent["chunk_index"]),
                chunk_hash=chash,
                custom_ids=list(intent.get("custom_ids") or []),
                batch_response=found,
                request_count=req_count,
                projected_usd=float(intent.get("projected_usd") or 0.0),
            )
            matched.append({"chunk_hash": chash, "batch_id": str(found["id"])})
        else:
            ledger.clear_intent(chash)
            cleared.append(chash)

    return {"reconciled": len(pending), "matched": matched, "cleared": cleared}


def _strip_outer_markdown_fence(text: str) -> str:
    """Strip one outer markdown code fence greedily so embedded backticks inside JSON strings stay intact."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?[ \t]*\r?\n", "", cleaned, count=1)
        cleaned = re.sub(r"\r?\n```[ \t]*$", "", cleaned, count=1)
        cleaned = cleaned.strip()
    return cleaned


def _slice_balanced_json_object(text: str) -> str | None:
    """Find the outermost balanced {...} JSON object ignoring braces inside string literals."""
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    escaped = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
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
                return text[start : idx + 1]
    return None


def _loads_json_dict(candidate: str) -> dict[str, Any] | None:
    """Parse candidate as a JSON object dict, retrying with strict=False on JSONDecodeError."""
    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError:
        try:
            obj = json.loads(candidate, strict=False)
        except json.JSONDecodeError:
            return None
    return obj if isinstance(obj, dict) else None


def extract_json_from_text(text: str) -> dict[str, Any]:
    """Parse a JSON object from model text, stripping outer fences greedily and handling embedded backticks."""
    cleaned = _strip_outer_markdown_fence(text)
    if cleaned.startswith("{"):
        obj = _loads_json_dict(cleaned)
        if obj is not None:
            return obj
    sliced = _slice_balanced_json_object(cleaned)
    if sliced is not None:
        obj = _loads_json_dict(sliced)
        if obj is not None:
            return obj
    raise ValueError("No valid JSON object found in model output")


def parse_batch_result_line(line: dict[str, Any]) -> dict[str, Any]:
    """Extract custom_id, status, stop_reason, thinking metrics, model, usage, and parsed JSON."""
    custom_id = str(line.get("custom_id") or "")
    result = line.get("result") or {}
    rtype = str(result.get("type") or "unknown")
    if rtype != "succeeded":
        return {
            "custom_id": custom_id,
            "ok": False,
            "result_type": rtype,
            "stop_reason": None,
            "thinking_blocks": 0,
            "thinking_chars": 0,
            "error": result.get("error") or rtype,
            "parsed": None,
            "usage": {},
            "model": "",
        }
    msg = result.get("message") or {}
    model = str(msg.get("model") or "")
    stop_reason = msg.get("stop_reason")
    usage = dict(msg.get("usage") or {})
    text_parts: list[str] = []
    thinking_blocks = 0
    thinking_chars = 0
    for block in msg.get("content") or []:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "text":
            text_parts.append(str(block.get("text") or ""))
        elif btype in ("thinking", "redacted_thinking"):
            thinking_blocks += 1
            thinking_chars += len(str(block.get("thinking") or block.get("data") or ""))

    full_text = "\n".join(text_parts).strip()
    try:
        parsed = extract_json_from_text(full_text)
        return {
            "custom_id": custom_id,
            "ok": True,
            "result_type": "succeeded",
            "stop_reason": stop_reason,
            "thinking_blocks": thinking_blocks,
            "thinking_chars": thinking_chars,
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
            "stop_reason": stop_reason,
            "thinking_blocks": thinking_blocks,
            "thinking_chars": thinking_chars,
            "model": model,
            "usage": usage,
            "text": full_text,
            "error": str(exc),
            "parsed": None,
        }


def _extract_cache_creation_breakdown(usage: dict[str, Any]) -> tuple[int, int]:
    """Extract (ephemeral_5m_tokens, ephemeral_1h_tokens) from usage dict."""
    cc = usage.get("cache_creation")
    if isinstance(cc, dict):
        cw5 = int(cc.get("ephemeral_5m_input_tokens") or 0)
        cw1 = int(cc.get("ephemeral_1h_input_tokens") or 0)
        if cw5 or cw1:
            return cw5, cw1
    return 0, int(usage.get("cache_creation_input_tokens") or 0)


def summarize_batch_jsonl(jsonl_path: Path | str, *, strict_models: bool = True) -> dict[str, Any]:
    """Compute exact token usage, cache hit ratio, stop reasons, thinking metrics, and realized USD."""
    path = Path(jsonl_path)
    succeeded = 0
    failed = 0
    parse_errors = 0
    truncated_max_tokens = 0
    stop_reasons: dict[str, int] = {}
    total_thinking_blocks = 0
    total_thinking_chars = 0
    uncached_in = 0
    cache_write_5m = 0
    cache_write_1h = 0
    cache_read = 0
    out_tok = 0
    actual_usd = 0.0
    models_seen: set[str] = set()
    unknown_models: set[str] = set()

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

        sr = rec.get("stop_reason")
        if sr:
            sr_s = str(sr)
            stop_reasons[sr_s] = stop_reasons.get(sr_s, 0) + 1
            if sr_s == "max_tokens":
                truncated_max_tokens += 1

        total_thinking_blocks += int(rec.get("thinking_blocks") or 0)
        total_thinking_chars += int(rec.get("thinking_chars") or 0)

        usage = rec.get("usage") or {}
        model = str(rec.get("model") or "")
        if model:
            models_seen.add(model)
        u_in = int(usage.get("input_tokens") or 0)
        u_cw5, u_cw1 = _extract_cache_creation_breakdown(usage)
        u_cr = int(usage.get("cache_read_input_tokens") or 0)
        u_out = int(usage.get("output_tokens") or 0)
        uncached_in += u_in
        cache_write_5m += u_cw5
        cache_write_1h += u_cw1
        cache_read += u_cr
        out_tok += u_out

        if model:
            try:
                norm_model = normalize_model_id(model)
            except ValueError:
                unknown_models.add(model)
                if strict_models:
                    raise ValueError(
                        f"Unknown model {model!r} in {path}; refusing to bill as $0.00. "
                        "Update BATCH_PRICING in config.py."
                    ) from None
                continue
            actual_usd += compute_usage_cost_usd(
                norm_model,
                uncached_input_tokens=u_in,
                cache_write_5m_tokens=u_cw5,
                cache_write_1h_tokens=u_cw1,
                cache_read_tokens=u_cr,
                output_tokens=u_out,
            )

    total_in = uncached_in + cache_write_5m + cache_write_1h + cache_read
    cache_hit_ratio = (cache_read / total_in) if total_in > 0 else 0.0
    return {
        "succeeded": succeeded,
        "failed": failed,
        "parse_errors": parse_errors,
        "truncated_max_tokens": truncated_max_tokens,
        "stop_reasons": stop_reasons,
        "total_thinking_blocks": total_thinking_blocks,
        "total_thinking_chars": total_thinking_chars,
        "models": sorted(models_seen),
        "unknown_models": sorted(unknown_models),
        "uncached_input_tokens": uncached_in,
        "cache_write_5m_tokens": cache_write_5m,
        "cache_write_1h_tokens": cache_write_1h,
        "cache_read_tokens": cache_read,
        "output_tokens": out_tok,
        "cache_hit_ratio": round(cache_hit_ratio, 4),
        "actual_usd": round(actual_usd, 6),
    }


def uses_strict_worst_case_budget(
    wave: str,
    items: list[tuple[dict[str, Any], dict[str, Any]]],
) -> bool:
    """Return True when budget guards must enforce max(projected, worst_case_max_tokens_usd)."""
    if wave == "wave2-v11-qa-sweep":
        return True
    if items and all(
        ((req.get("params") or {}).get("thinking") or {}).get("type") == "disabled"
        for req, _ in items
    ):
        return True
    return False


def _effective_guarded_usd(estimate: dict[str, Any], *, strict_worst_case: bool) -> float:
    proj = float(estimate["total_projected_usd"])
    if not strict_worst_case:
        return proj
    worst = float(estimate.get("total_worst_case_max_tokens_usd", proj))
    return max(proj, worst)


def build_dry_run_manifest(
    wave: str,
    *,
    items: list[tuple[dict[str, Any], dict[str, Any]]],
    chunks: list[dict[str, Any]],
    estimate: dict[str, Any],
    max_usd: float,
    chunk_size: int,
    committed_usd: float = 0.0,
    global_max_usd: float = DEFAULT_FULL_BUDGET_USD,
    guarded_usd: float | None = None,
    strict_worst_case_budget: bool = False,
) -> dict[str, Any]:
    """Build a complete, 100% offline auditable dry-run manifest with sample prompts per pillar."""
    pillar_counts: dict[str, int] = {}
    model_counts: dict[str, int] = {}
    thinking_types: set[str] = set()
    inference_geos: set[str] = set()
    max_tokens_seen: set[int] = set()
    cache_controls: list[dict[str, Any]] = []
    sample_prompts_by_pillar: dict[str, dict[str, Any]] = {}
    request_index: list[dict[str, Any]] = []

    for req, meta in items:
        params = req["params"]
        seed_meta = meta.get("seed_meta") or {}
        audited_pillar = str(
            seed_meta.get("audited_pillar")
            or seed_meta.get("repaired_pillar")
            or meta.get("pillar")
            or "unknown"
        )
        model = str(params.get("model") or "")
        thinking_type = str((params.get("thinking") or {}).get("type") or "default")
        inference_geo = str(params.get("inference_geo") or "")
        max_tok = int(params.get("max_tokens") or 0)
        sys_blocks = params.get("system") or []
        cc = sys_blocks[0].get("cache_control") if sys_blocks and isinstance(sys_blocks[0], dict) else None
        if cc and cc not in cache_controls:
            cache_controls.append(dict(cc))

        pillar_counts[audited_pillar] = pillar_counts.get(audited_pillar, 0) + 1
        model_counts[model] = model_counts.get(model, 0) + 1
        thinking_types.add(thinking_type)
        if inference_geo:
            inference_geos.add(inference_geo)
        max_tokens_seen.add(max_tok)

        user_text = _extract_user_text(params)
        sys_text = _extract_system_text(params)
        est_user_tok = estimate_text_tokens(user_text, apply_inflation=True)
        est_sys_tok = estimate_text_tokens(sys_text, apply_inflation=True)

        request_index.append(
            {
                "custom_id": str(req["custom_id"]),
                "task_id": str(seed_meta.get("task_id") or req["custom_id"]),
                "workload_id": str(meta.get("workload_id") or ""),
                "pillar": audited_pillar,
                "model": model,
                "inference_geo": inference_geo,
                "thinking_type": thinking_type,
                "effort": str((params.get("output_config") or {}).get("effort") or ""),
                "max_tokens": max_tok,
                "est_system_tokens": est_sys_tok,
                "est_user_tokens": est_user_tok,
            }
        )

        if audited_pillar not in sample_prompts_by_pillar:
            sample_prompts_by_pillar[audited_pillar] = {
                "custom_id": str(req["custom_id"]),
                "task_id": str(seed_meta.get("task_id") or req["custom_id"]),
                "pillar": audited_pillar,
                "model": model,
                "inference_geo": inference_geo,
                "max_tokens": max_tok,
                "thinking": params.get("thinking"),
                "output_config": params.get("output_config"),
                "cache_control": cc,
                "system_prompt": sys_text,
                "user_prompt": user_text,
                "est_system_tokens_raw": estimate_text_tokens(sys_text, apply_inflation=False),
                "est_system_tokens_inflated": est_sys_tok,
                "est_user_tokens_inflated": est_user_tok,
            }

    chunk_summaries: list[dict[str, Any]] = []
    for ch in chunks:
        ch_est = estimate_requests_cost(list(zip(ch["requests"], ch["metas"])))
        chunk_summaries.append(
            {
                "workload_id": ch["workload_id"],
                "chunk_index": ch["chunk_index"],
                "chunk_hash": ch["chunk_hash"],
                "request_count": len(ch["requests"]),
                "first_custom_id": ch["custom_ids"][0] if ch["custom_ids"] else "",
                "last_custom_id": ch["custom_ids"][-1] if ch["custom_ids"] else "",
                "projected_usd": ch_est["total_projected_usd"],
                "worst_case_max_tokens_usd": ch_est["total_worst_case_max_tokens_usd"],
            }
        )

    eff_guarded = (
        float(guarded_usd)
        if guarded_usd is not None
        else _effective_guarded_usd(estimate, strict_worst_case=strict_worst_case_budget)
    )
    projected_total_committed = round(float(committed_usd) + eff_guarded, 6)

    return {
        "wave": wave,
        "dry_run": True,
        "live_api_calls_made": 0,
        "generated_at": _utc_now_iso(),
        "max_budget_usd": round(float(max_usd), 4),
        "committed_usd": round(float(committed_usd), 6),
        "global_max_usd": round(float(global_max_usd), 4),
        "guarded_usd": round(eff_guarded, 4),
        "strict_worst_case_budget": bool(strict_worst_case_budget),
        "projected_total_committed_usd": projected_total_committed,
        "within_budget": (eff_guarded <= max_usd) and (projected_total_committed <= global_max_usd),
        "request_count": len(items),
        "chunk_count": len(chunks),
        "chunk_size": chunk_size,
        "pillar_counts": dict(sorted(pillar_counts.items())),
        "model_counts": dict(sorted(model_counts.items())),
        "inference_geos": sorted(inference_geos),
        "thinking_types": sorted(thinking_types),
        "max_tokens_values": sorted(max_tokens_seen),
        "cache_controls": cache_controls,
        "estimate": estimate,
        "chunks": chunk_summaries,
        "sample_rendered_prompts": dict(sorted(sample_prompts_by_pillar.items())),
        "request_index": request_index,
    }


def submit_wave(
    wave: str,
    *,
    client: AnthropicBatchClient | None = None,
    ledger: WaveLedger | None = None,
    state_dir: Path | str = DEFAULT_STATE_DIR,
    dry_run: bool = False,
    max_usd: float | None = None,
    global_max_usd: float = DEFAULT_FULL_BUDGET_USD,
    chunk_size: int = 500,
    limit_per_workload: int | None = None,
    force: bool = False,
    reconcile: bool = False,
    qa_candidates: list[dict[str, Any]] | None = None,
    repair_items: list[tuple[dict[str, Any], list[str], str]] | None = None,
    dry_run_manifest_path: Path | str | None = None,
) -> dict[str, Any]:
    """Estimate, guard single-wave & cumulative budget, enforce custom_id idempotency, and submit."""
    ceiling = default_budget_for_wave(wave) if max_usd is None else float(max_usd)
    if ceiling <= 0:
        raise BudgetExceededError(
            f"Wave {wave!r} budget cap --max-budget-usd must be > 0, got ${ceiling:.4f}. Refusing to submit."
        )
    if global_max_usd <= 0:
        raise BudgetExceededError(
            f"Wave {wave!r} --global-max-usd must be > 0, got ${global_max_usd:.4f}. Refusing to submit."
        )
    items = build_wave_requests(
        wave,
        limit_per_workload=limit_per_workload,
        qa_candidates=qa_candidates,
        repair_items=repair_items,
        allow_synthetic_for_estimate=dry_run,
    )
    estimate = estimate_requests_cost(items)
    strict_worst_case = uses_strict_worst_case_budget(wave, items)
    guarded_usd = _effective_guarded_usd(estimate, strict_worst_case=strict_worst_case)
    if guarded_usd > ceiling:
        raise BudgetExceededError(
            f"Wave {wave!r} guarded cost ${guarded_usd:.4f} "
            f"(projected=${estimate['total_projected_usd']:.4f}, "
            f"worst_case=${estimate['total_worst_case_max_tokens_usd']:.4f}) exceeds "
            f"--max-budget-usd ${ceiling:.2f}. Refusing to submit."
        )

    # Read-only ledger inspection runs during --dry-run too so cumulative overspend is caught offline
    active_ledger = ledger if ledger is not None else WaveLedger(state_dir)
    committed_usd = active_ledger.total_committed_usd()
    chunks = partition_into_chunks(items, chunk_size=chunk_size)

    if dry_run:
        if committed_usd + guarded_usd > global_max_usd:
            raise BudgetExceededError(
                f"Dry-run cumulative spend ${committed_usd:.4f} (committed) + ${guarded_usd:.4f} "
                f"(guarded) = ${committed_usd + guarded_usd:.4f} exceeds global ceiling "
                f"${global_max_usd:.2f}. Refusing dry-run."
            )
        manifest_out: str | None = None
        if dry_run_manifest_path is not None:
            manifest = build_dry_run_manifest(
                wave,
                items=items,
                chunks=chunks,
                estimate=estimate,
                max_usd=ceiling,
                chunk_size=chunk_size,
                committed_usd=committed_usd,
                global_max_usd=global_max_usd,
                guarded_usd=guarded_usd,
                strict_worst_case_budget=strict_worst_case,
            )
            mpath = Path(dry_run_manifest_path)
            mpath.parent.mkdir(parents=True, exist_ok=True)
            mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            manifest_out = str(mpath)
        return {
            "wave": wave,
            "dry_run": True,
            "max_usd": ceiling,
            "committed_usd": committed_usd,
            "global_max_usd": global_max_usd,
            "guarded_usd": guarded_usd,
            "strict_worst_case_budget": strict_worst_case,
            "chunk_count": len(chunks),
            "estimate": estimate,
            "manifest_path": manifest_out,
            "submitted_batches": [],
            "skipped_chunks": 0,
        }

    active_client = client if client is not None else AnthropicBatchClient()

    # Check for unreconciled pre-POST 'submitting' intents
    if active_ledger.pending_intents():
        if reconcile:
            reconcile_submitting_intents(active_client, active_ledger)
        else:
            pending_hashes = [p["chunk_hash"] for p in active_ledger.pending_intents()]
            raise PendingIntentError(
                f"Ledger contains unreconciled 'submitting' intent(s) {pending_hashes}. "
                "Re-run with --reconcile or `status --refresh` before submitting new chunks."
            )

    # Determine which chunks are genuinely new vs already covered by chunk_hash or custom_id overlap
    active_cids = active_ledger.active_custom_ids()
    chunks_to_submit: list[tuple[dict[str, Any], float]] = []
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
                    "reason": "chunk_hash",
                    "status": existing.get("status", "in_progress"),
                }
            )
            continue

        if not force:
            overlapping = {active_cids[cid] for cid in chunk["custom_ids"] if cid in active_cids}
            if overlapping:
                skipped += 1
                submitted.append(
                    {
                        "workload_id": chunk["workload_id"],
                        "chunk_index": chunk["chunk_index"],
                        "batch_id": sorted(overlapping)[0],
                        "resumed": True,
                        "reason": "custom_id_overlap",
                        "overlapping_batches": sorted(overlapping),
                        "status": "already_submitted",
                    }
                )
                continue

        chunk_est = estimate_requests_cost(list(zip(chunk["requests"], chunk["metas"])))
        chunk_guarded = _effective_guarded_usd(chunk_est, strict_worst_case=strict_worst_case)
        chunks_to_submit.append((chunk, chunk_guarded))

    # Cumulative cross-wave budget guard: committed + new_chunks_guarded <= global ceiling
    committed_usd = active_ledger.total_committed_usd()
    new_guarded_usd = round(sum(cost for _, cost in chunks_to_submit), 4)
    # Enforce both global_max_usd ($192 default) and single-wave ceiling
    if committed_usd + new_guarded_usd > global_max_usd:
        raise BudgetExceededError(
            f"Cumulative spend ${committed_usd:.4f} (committed) + ${new_guarded_usd:.4f} (new) = "
            f"${committed_usd + new_guarded_usd:.4f} exceeds global ceiling ${global_max_usd:.2f}. "
            "Refusing to submit."
        )
    if new_guarded_usd > ceiling:
        raise BudgetExceededError(
            f"New chunks guarded spend ${new_guarded_usd:.4f} exceeds wave ceiling ${ceiling:.2f}."
        )

    for chunk, chunk_cost in chunks_to_submit:
        # Write 'submitting' intent BEFORE POST so crash/timeout cannot silently double-bill
        active_ledger.begin_submission_intent(
            wave=wave,
            workload_id=chunk["workload_id"],
            chunk_index=chunk["chunk_index"],
            chunk_hash=chunk["chunk_hash"],
            custom_ids=chunk["custom_ids"],
            projected_usd=chunk_cost,
        )
        try:
            resp = active_client.create_batch(
                chunk["requests"],
                dry_run=False,
                max_usd=ceiling,
                request_metas=chunk["metas"],
            )
        except AnthropicBatchError as exc:
            # Definitive 4xx client rejection means Anthropic did not create the batch -> clear intent
            if exc.status_code is not None and 400 <= exc.status_code < 500 and exc.status_code != 408 and exc.status_code != 429:
                active_ledger.clear_intent(chunk["chunk_hash"])
            raise

        active_ledger.record_submission(
            wave=wave,
            workload_id=chunk["workload_id"],
            chunk_index=chunk["chunk_index"],
            chunk_hash=chunk["chunk_hash"],
            custom_ids=chunk["custom_ids"],
            batch_response=resp,
            request_count=len(chunk["requests"]),
            projected_usd=chunk_cost,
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
        "committed_usd_before": committed_usd,
        "committed_usd_after": active_ledger.total_committed_usd(),
        "chunk_count": len(chunks),
        "estimate": estimate,
        "submitted_batches": submitted,
        "skipped_chunks": skipped,
    }
