"""Command-line interface for QuantCliff-128K (python3 -m bench.quantcliff ...)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .assembler import TokenCounter, assemble_kv128k_task, assign_bucket_and_depth
from .batch_client import (
    AnthropicBatchClient,
    BudgetExceededError,
    WaveLedger,
    estimate_requests_cost,
    format_cost_estimate,
    parse_batch_result_line,
    submit_wave,
)
from .config import (
    DEFAULT_STATE_DIR,
    KV128K_BUCKETS,
    KV128K_NEEDLE_DEPTHS,
    WAVE_PROFILES,
    default_budget_for_wave,
)
from .eval_runner import render_comparison_markdown, run_eval_suite
from .export_parquet import ParquetDependencyError, export_dataset
from .prompts import build_wave_requests
from .verifier import ContaminationScanner, MinHashDeduplicator, verify_task_gates_1_2_5


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")


def _extract_candidate_records(raw_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Accept either Anthropic Batch JSONL dumps or pre-parsed task JSONL files."""
    out: list[dict[str, Any]] = []
    for row in raw_rows:
        if "result" in row and "custom_id" in row:
            parsed = parse_batch_result_line(row)
            if parsed["ok"] and isinstance(parsed["parsed"], dict):
                rec = dict(parsed["parsed"])
                rec.setdefault("source_model", parsed.get("model") or "")
                out.append(rec)
        else:
            out.append(row)
    return out


def cmd_estimate(args: argparse.Namespace) -> int:
    max_usd = default_budget_for_wave(args.wave) if args.max_usd is None else float(args.max_usd)
    items = build_wave_requests(args.wave, limit_per_workload=args.limit_per_workload)
    est = estimate_requests_cost(items, cache_hit_rate=args.cache_hit_rate)
    if args.json:
        print(json.dumps({"wave": args.wave, "max_usd": max_usd, "estimate": est}, indent=2))
    else:
        print(format_cost_estimate(est, max_usd=max_usd, wave=args.wave))
    if est["total_projected_usd"] > max_usd:
        print(
            f"ERROR: Projected spend ${est['total_projected_usd']:.4f} exceeds ceiling ${max_usd:.2f}.",
            file=sys.stderr,
        )
        return 2
    return 0


def cmd_submit(args: argparse.Namespace) -> int:
    qa_candidates = _load_jsonl(Path(args.qa_input)) if args.qa_input else None
    repair_items = None
    if args.repair_input:
        raw_repairs = _load_jsonl(Path(args.repair_input))
        repair_items = [
            (r["task"], r.get("diagnostics") or ["Fix gate failure"], r.get("tier", "opus"))
            for r in raw_repairs
        ]

    try:
        res = submit_wave(
            args.wave,
            state_dir=Path(args.state_dir),
            dry_run=args.dry_run,
            max_usd=args.max_usd,
            chunk_size=args.chunk_size,
            limit_per_workload=args.limit_per_workload,
            force=args.force,
            qa_candidates=qa_candidates,
            repair_items=repair_items,
        )
    except BudgetExceededError as exc:
        print(f"BUDGET GUARD BLOCKED SUBMISSION: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.dry_run:
        print(format_cost_estimate(res["estimate"], max_usd=res["max_usd"], wave=args.wave))
        print(f"\nDry run complete: {res['chunk_count']} chunk(s) planned. No API calls were made.")
        return 0

    print(
        f"Submitted wave {args.wave}: {len(res['submitted_batches'])} chunk(s) "
        f"({res['skipped_chunks']} resumed from ledger)."
    )
    for b in res["submitted_batches"]:
        tag = "RESUMED" if b["resumed"] else "NEW"
        print(f"  [{tag}] {b['workload_id']}#{b['chunk_index']} -> {b['batch_id']} ({b['status']})")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    ledger = WaveLedger(args.state_dir)
    client = AnthropicBatchClient() if args.refresh else None

    if args.batch_id:
        if client is not None:
            info = client.get_batch(args.batch_id)
            ledger.update_batch(args.batch_id, info)
            print(json.dumps(info, indent=2))
            return 0
        entry = ledger.data.get("batches", {}).get(args.batch_id)
        if not entry:
            print(f"ERROR: Batch {args.batch_id} not found in ledger (pass --refresh to query API).", file=sys.stderr)
            return 1
        print(json.dumps(entry, indent=2))
        return 0

    batches = ledger.list_wave_batches(args.wave)
    if not batches:
        print(f"No batches found in {ledger.ledger_path}" + (f" for wave {args.wave}" if args.wave else ""))
        return 0

    for b in batches:
        bid = b["batch_id"]
        if client is not None and b.get("processing_status") != "ended":
            info = client.get_batch(bid)
            ledger.update_batch(bid, info)
            b = ledger.data["batches"][bid]
        counts = b.get("request_counts") or {}
        print(
            f"{bid} | wave={b.get('wave')} | {b.get('workload_id')} | "
            f"status={b.get('processing_status')} | reqs={b.get('request_count')} | counts={counts}"
        )
    return 0


def cmd_fetch(args: argparse.Namespace) -> int:
    ledger = WaveLedger(args.state_dir)
    client = AnthropicBatchClient()

    batch_ids: list[str]
    if args.batch_id:
        batch_ids = [args.batch_id]
    else:
        batch_ids = [b["batch_id"] for b in ledger.list_wave_batches(args.wave)]

    if not batch_ids:
        print("No batches to fetch.", file=sys.stderr)
        return 1

    out_base = Path(args.state_dir) / "downloads"
    for bid in batch_ids:
        info = client.wait_batch(bid, poll_interval_s=args.poll_interval) if args.wait else client.get_batch(bid)
        ledger.update_batch(bid, info)
        if info.get("processing_status") != "ended":
            print(f"Skipping {bid}: processing_status={info.get('processing_status')} (pass --wait to poll)")
            continue
        dest = out_base / f"{bid}.jsonl"
        summary = client.download_results(bid, dest, results_url=info.get("results_url"))
        ledger.record_download(bid, dest, summary)
        print(
            f"Downloaded {bid} -> {dest} | ok={summary['succeeded']} failed={summary['failed']} "
            f"parse_err={summary['parse_errors']} cache_hit={summary['cache_hit_ratio'] * 100:.1f}% "
            f"actual_usd=${summary['actual_usd']:.4f}"
        )
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    raw = _load_jsonl(Path(args.input))
    candidates = _extract_candidate_records(raw)

    scanner = ContaminationScanner()
    for corpus_path in args.ref_corpus or []:
        scanner.load_reference_corpus(corpus_path)

    passed_125: list[dict[str, Any]] = []
    failed_records: list[dict[str, Any]] = []

    for rec in candidates:
        res = verify_task_gates_1_2_5(rec, scanner=scanner)
        if res["passed"]:
            enriched = dict(rec)
            if "mutation_kill_rate" in res:
                enriched["mutation_kill_rate"] = res["mutation_kill_rate"]
            passed_125.append(enriched)
        else:
            failed_records.append({"task": rec, "verification": res})

    dedup = MinHashDeduplicator(threshold=args.dedup_threshold)
    unique_records, dropped_dups = dedup.filter_records(passed_125)
    for dup in dropped_dups:
        failed_records.append({"task_id": dup["item_id"], "verification": dup})

    if args.out:
        _write_jsonl(Path(args.out), unique_records)
    if args.failed_out:
        _write_jsonl(Path(args.failed_out), failed_records)

    print(
        f"Verified {len(candidates)} candidate(s): {len(unique_records)} PASSED (Gates 1,2,4,5), "
        f"{len(dropped_dups)} duplicates dropped, {len(failed_records) - len(dropped_dups)} failed Gates 1/2/5."
    )
    return 0


def cmd_assemble(args: argparse.Namespace) -> int:
    skeletons = _load_jsonl(Path(args.skeletons))
    distractors = _load_jsonl(Path(args.distractors)) if args.distractors else []
    decoys = _load_jsonl(Path(args.decoys)) if args.decoys else []
    counter = TokenCounter(tokenizer_path=args.tokenizer_path)

    assembled: list[dict[str, Any]] = []
    for idx, skel in enumerate(skeletons):
        bucket, depth = assign_bucket_and_depth(idx)
        if args.bucket is not None:
            bucket = int(args.bucket)
        if args.depth is not None:
            depth = float(args.depth)
        item = assemble_kv128k_task(
            skel,
            distractors,
            decoys,
            target_bucket=bucket,
            needle_depth=depth,
            token_counter=counter,
        )
        assembled.append(item)

    _write_jsonl(Path(args.out), assembled)
    print(
        f"Assembled {len(assembled)} kv128k_repo task(s) -> {args.out} "
        f"(tokenizer={counter.tokenizer_name}, exact_qwen4={counter.is_exact_qwen4})."
    )
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    records = _load_jsonl(Path(args.input))
    try:
        manifest = export_dataset(
            records,
            Path(args.out_dir),
            lite_size=args.lite_size,
            require_parquet=not args.allow_jsonl_fallback,
            write_jsonl_mirror=args.write_jsonl_mirror,
        )
    except ParquetDependencyError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(manifest, indent=2))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    if args.compare:
        reports = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.compare]
        md = render_comparison_markdown(reports)
        if args.out_md:
            Path(args.out_md).write_text(md, encoding="utf-8")
        print(md)
        return 0

    if not args.dataset or not args.base_url or not args.model:
        print("ERROR: --dataset, --base-url, and --model are required unless --compare is used.", file=sys.stderr)
        return 2

    report, json_file, md_file = run_eval_suite(
        dataset_path=args.dataset,
        base_url=args.base_url,
        model=args.model,
        label=args.label or args.model,
        out_dir=args.out_dir,
        api_key_env=args.api_key_env,
        limit=args.limit,
        pillar_filter=args.pillar,
        temperature=args.temperature,
        timeout=args.timeout,
    )
    ov = report["overall"]
    print(
        f"Eval complete [{report['label']}]: pass@1 = {ov['pass_at_1'] * 100:.1f}% "
        f"({ov['passed']}/{ov['total']}) | mean_decode_tps = {ov['mean_decode_tps']:.1f}"
    )
    print(f"Saved JSON: {json_file}")
    print(f"Saved Markdown: {md_file}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python3 -m bench.quantcliff",
        description="QuantCliff-128K batch generation, 5-gate verification, Parquet export, and eval harness.",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    # estimate
    p_est = sub.add_parser("estimate", help="Dry-run token and USD cost estimator per wave/pillar")
    p_est.add_argument("--wave", default="wave0-smoke", choices=sorted(WAVE_PROFILES))
    p_est.add_argument("--max-usd", type=float, default=None, help="Budget cap in USD")
    p_est.add_argument("--cache-hit-rate", type=float, default=0.90)
    p_est.add_argument("--limit-per-workload", type=int, default=None)
    p_est.add_argument("--json", action="store_true")
    p_est.set_defaults(func=cmd_estimate)

    # submit
    p_sub = sub.add_parser("submit", help="Submit a wave to Anthropic Message Batches with budget guard")
    p_sub.add_argument("--wave", default="wave0-smoke", choices=sorted(WAVE_PROFILES))
    p_sub.add_argument("--dry-run", action="store_true", help="Estimate and validate without submitting")
    p_sub.add_argument("--max-usd", type=float, default=None, help="Hard spend ceiling in USD")
    p_sub.add_argument("--chunk-size", type=int, default=500, help="Max requests per parallel batch chunk")
    p_sub.add_argument("--state-dir", default=str(DEFAULT_STATE_DIR))
    p_sub.add_argument("--limit-per-workload", type=int, default=None)
    p_sub.add_argument("--force", action="store_true", help="Re-submit chunks already present in ledger")
    p_sub.add_argument("--qa-input", default=None, help="Verified task JSONL for wave2-qa-repair")
    p_sub.add_argument("--repair-input", default=None, help="Failed near-miss JSONL for wave2-qa-repair")
    p_sub.set_defaults(func=cmd_submit)

    # status
    p_st = sub.add_parser("status", help="Inspect ledger and optionally refresh live Anthropic batch status")
    p_st.add_argument("--wave", default=None)
    p_st.add_argument("--batch-id", default=None)
    p_st.add_argument("--state-dir", default=str(DEFAULT_STATE_DIR))
    p_st.add_argument("--refresh", action="store_true", help="Poll Anthropic API for live batch status")
    p_st.set_defaults(func=cmd_status)

    # fetch
    p_ft = sub.add_parser("fetch", help="Download completed batch JSONL results and compute realized spend")
    p_ft.add_argument("--wave", default=None)
    p_ft.add_argument("--batch-id", default=None)
    p_ft.add_argument("--state-dir", default=str(DEFAULT_STATE_DIR))
    p_ft.add_argument("--wait", action="store_true", help="Wait until batch status reaches ended")
    p_ft.add_argument("--poll-interval", type=float, default=30.0)
    p_ft.set_defaults(func=cmd_fetch)

    # verify
    p_vf = sub.add_parser("verify", help="Run Gates 1, 2, 4, and 5 local verification pipeline")
    p_vf.add_argument("--input", required=True, help="Input JSONL (batch download or parsed tasks)")
    p_vf.add_argument("--out", default=None, help="Output JSONL of verified passing tasks")
    p_vf.add_argument("--failed-out", default=None, help="Output JSONL of failed tasks and diagnostics")
    p_vf.add_argument("--ref-corpus", action="append", default=[], help="Reference benchmark file for 13-gram scan")
    p_vf.add_argument("--dedup-threshold", type=float, default=0.75)
    p_vf.set_defaults(func=cmd_verify)

    # assemble
    p_as = sub.add_parser("assemble", help="Run Gate 3 exact 16K/32K/64K/128K repo assembler for Pillar 2")
    p_as.add_argument("--skeletons", required=True, help="Verified kv128k_skeleton JSONL")
    p_as.add_argument("--distractors", default=None, help="Verified distractor modules JSONL")
    p_as.add_argument("--decoys", default=None, help="Verified decoy modules JSONL")
    p_as.add_argument("--out", required=True, help="Output assembled kv128k_repo JSONL")
    p_as.add_argument("--tokenizer-path", default=None, help="Local Qwen4 tokenizer directory or tokenizer.json")
    p_as.add_argument("--bucket", type=int, choices=list(KV128K_BUCKETS), default=None)
    p_as.add_argument("--depth", type=float, choices=list(KV128K_NEEDLE_DEPTHS), default=None)
    p_as.set_defaults(func=cmd_assemble)

    # export
    p_ex = sub.add_parser("export", help="Export verified rows to Apache Parquet (QuantCliff-128K + Lite-300)")
    p_ex.add_argument("--input", required=True, help="Verified tasks JSONL")
    p_ex.add_argument("--out-dir", required=True, help="Output dataset directory")
    p_ex.add_argument("--lite-size", type=int, default=300)
    p_ex.add_argument("--allow-jsonl-fallback", action="store_true")
    p_ex.add_argument("--write-jsonl-mirror", action="store_true")
    p_ex.set_defaults(func=cmd_export)

    # eval
    p_ev = sub.add_parser("eval", help="Run QuantCliff-Lite-300 against an OpenAI-compatible endpoint")
    p_ev.add_argument("--dataset", default=None, help="Path to exported .parquet or .jsonl dataset")
    p_ev.add_argument("--base-url", default=None, help="OpenAI-compatible base URL (e.g. http://127.0.0.1:8000/v1)")
    p_ev.add_argument("--model", default=None, help="Served model ID")
    p_ev.add_argument("--label", default=None, help="Human-readable run label (e.g. oQ3e-mtp-m5)")
    p_ev.add_argument("--api-key-env", default="OMLX_API_KEY")
    p_ev.add_argument("--out-dir", default=str(DEFAULT_STATE_DIR / "eval"))
    p_ev.add_argument("--limit", type=int, default=None)
    p_ev.add_argument("--pillar", default=None)
    p_ev.add_argument("--temperature", type=float, default=0.0)
    p_ev.add_argument("--timeout", type=int, default=600)
    p_ev.add_argument("--compare", nargs="+", default=None, help="Compare multiple eval JSON files into Markdown")
    p_ev.add_argument("--out-md", default=None, help="Optional output path when using --compare")
    p_ev.set_defaults(func=cmd_eval)

    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
