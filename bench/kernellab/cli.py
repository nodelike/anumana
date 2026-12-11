"""Unified standalone CLI for Anumana-KernelLab (`python3 -m bench.kernellab <subcommand>`).

Subcommands:
  verify       Immutable 5-gate verifier: static AST, FP32/FP64 reference parity + fuzz,
               4-tool compute-sanitizer (memcheck, racecheck, initcheck, synccheck),
               L2-flushed timing, and ptxas/SASS register-spill gate.
  bench        Repeated independent L2-flushed trials with median, std, IQR, 95% Student-t
               and bootstrap CIs, geomean + per-shape min/max, explicit L2-resident vs
               HBM-streaming split, and zero-leak VRAM tracking (live_before_mib + peak_mib).
  archive      Inspect, rank, trace attribution ladders (Baseline -> Seed v0 -> Gen 1..N),
               and export Campaign 01 JSONL and Campaign 02 JSON logs.
  evolve       Minimal, model-agnostic closed-loop runner (OpenAI-compatible API, Anthropic
               API, or --cmd "<external agent>") against the immutable verify + bench gates.
  remote-eval  Evaluate a candidate on a remote GCP sm_120 VM and archive results.
  status       Display MAP-Elites / Pareto frontier and compute-sanitizer catch statistics.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .archive import KernelArchive, record_from_gate_report
from .evolve import run_evolution_loop
from .gates import (
    benchmark_l2_flushed,
    compute_bandwidth_metrics,
    load_candidate_entrypoint,
    run_all_gates,
)
from .lineage import export_archive, load_campaign_archive
from .runner import cmd_remote_eval, cmd_status
from .stats import (
    DEFAULT_L2_CACHE_MIB,
    audit_vram_records,
    check_fp64_parity,
    check_register_spill_gate,
    classify_memory_regime,
    measure_vram_isolated,
    summarize_shape_speedups,
    summarize_trials,
)
from .tasks import (
    GDDR7_STREAMING_ROOFLINE_GBS,
    gdn_effective_bytes,
    get_task,
    kv4_effective_bytes,
    list_tasks,
    make_gdn_inputs,
    make_kv4_inputs,
)
from ._tensor import tensor_clone, tensor_to_flat_floats


def _run_fp64_reference_check(task_name: str, candidate_path: str | Path, device: str) -> Dict[str, Any]:
    """Run an additional exact FP64 comparison pass on a compact deterministic probe shape."""
    spec = get_task(task_name)
    fn, _ = load_candidate_entrypoint(candidate_path, task_name)
    use_torch = False if device == "cpu" else None
    if task_name == "gdn_recurrent_sm120":
        inp = make_gdn_inputs(
            batch_size=2,
            seq_len=1,
            num_heads=2,
            head_dim=16,
            device=device if device != "auto" else "cpu",
            dtype="float32",
            seed=101,
            use_torch=use_torch,
        )
        inp_cand = dict(inp)
        inp_cand["initial_state"] = tensor_clone(inp["initial_state"])
        out_cand, h_cand = fn(**inp_cand)
        inp_ref = dict(inp)
        inp_ref["initial_state"] = tensor_clone(inp["initial_state"])
        out_ref, h_ref = spec.reference_fn(**inp_ref)
        p_out = check_fp64_parity(
            tensor_to_flat_floats(out_cand),
            tensor_to_flat_floats(out_ref),
            max_abs_tol=spec.max_abs_err_tol,
            max_rel_tol=spec.max_rel_err_tol,
            min_cos_sim=spec.min_cos_sim,
        )
        p_h = check_fp64_parity(
            tensor_to_flat_floats(h_cand),
            tensor_to_flat_floats(h_ref),
            max_abs_tol=spec.max_abs_err_tol,
            max_rel_tol=spec.max_rel_err_tol,
            min_cos_sim=spec.min_cos_sim,
        )
        return {
            "passed": bool(p_out["passed"] and p_h["passed"]),
            "output": p_out,
            "final_state": p_h,
        }
    inp = make_kv4_inputs(
        seq_lens=[32, 45],
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=32,
        page_size=16,
        quant_mode="e2m1",
        device=device if device != "auto" else "cpu",
        dtype="float32",
        seed=102,
        use_torch=use_torch,
    )
    out_cand = fn(**inp)
    out_ref = spec.reference_fn(**inp)
    return check_fp64_parity(
        tensor_to_flat_floats(out_cand),
        tensor_to_flat_floats(out_ref),
        max_abs_tol=spec.max_abs_err_tol,
        max_rel_tol=spec.max_rel_err_tol,
        min_cos_sim=spec.min_cos_sim,
    )


def cmd_verify(args: argparse.Namespace) -> int:
    report = run_all_gates(
        args.task,
        args.candidate,
        skip_sanitizer=args.skip_sanitizer,
        skip_bench=args.skip_bench,
        skip_heldout=args.skip_heldout,
        skip_ncu=args.skip_ncu,
        device=args.device,
        warmup=args.warmup,
        iters=args.iters,
    )

    extra_failed: List[str] = []

    if args.fp64_ref:
        if (report.get("gate1") or {}).get("passed"):
            fp64_res = _run_fp64_reference_check(args.task, args.candidate, args.device)
            report["fp64_ref_parity"] = fp64_res
            if not fp64_res.get("passed"):
                extra_failed.append("fp64_ref")
        else:
            report["fp64_ref_parity"] = {"passed": False, "skipped": True, "reason": "gate1_failed"}

    if args.ptxas_log or args.sass_log:
        ptx_txt = Path(args.ptxas_log).read_text(encoding="utf-8") if args.ptxas_log else None
        sass_txt = Path(args.sass_log).read_text(encoding="utf-8") if args.sass_log else None
        spill_res = check_register_spill_gate(
            ptxas_text=ptx_txt,
            sass_text=sass_txt,
            max_spill_bytes=args.max_spills,
            max_regs=args.max_regs,
        )
        report["register_spill_gate"] = spill_res
        if not spill_res["passed"]:
            extra_failed.append("register_spill_gate")
    elif args.max_spills is not None:
        g5 = report.get("gate5") or {}
        if g5.get("n_spills") is not None and int(g5["n_spills"]) > args.max_spills:
            report["register_spill_gate"] = {
                "passed": False,
                "max_spill_bytes": args.max_spills,
                "observed_spills": int(g5["n_spills"]),
            }
            extra_failed.append("register_spill_gate")

    if extra_failed:
        report["all_required_passed"] = False
        if not report.get("failed_at"):
            report["failed_at"] = extra_failed[0]

    if args.archive:
        archive = KernelArchive(args.archive)
        rec = record_from_gate_report(
            report,
            candidate_id=args.candidate_id,
            parent_id=args.parent_id,
            island=args.island,
            hypothesis=args.hypothesis,
        )
        archive.append(rec)
        report["candidate_id"] = rec.candidate_id

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        g1 = report.get("gate1") or {}
        g2 = report.get("gate2") or {}
        g3 = report.get("gate3") or {}
        g4 = report.get("gate4") or {}
        g5 = report.get("gate5") or {}
        print(f"Task: {report['task']} | Candidate: {report['candidate_path']}")
        print(
            f"  Gate 1 (AST):        {'PASS' if g1.get('passed') else 'FAIL'} "
            f"(backend={g1.get('detected_backend')}, violations={len(g1.get('violations', []))})"
        )
        if g2:
            print(
                f"  Gate 2 (Fuzz/FP32):  {'PASS' if g2.get('passed') else 'FAIL'} "
                f"(worst_abs={g2.get('worst_max_abs_err')}, min_cos={g2.get('min_cos_sim')}, nans={g2.get('total_nans')})"
            )
        if "fp64_ref_parity" in report:
            fp64 = report["fp64_ref_parity"]
            print(f"  FP64 Ref Parity:     {'PASS' if fp64.get('passed') else 'FAIL'}")
        if g3:
            tag = (
                "SKIP"
                if g3.get("skipped")
                else ("PASS" if g3.get("passed") else f"FAIL ({g3.get('first_failing_tool')})")
            )
            print(f"  Gate 3 (Sanitizer):  {tag}")
        if g4:
            ds = g4.get("dev_summary") or {}
            tag = "SKIP" if g4.get("skipped") else ("PASS" if g4.get("passed") else "FAIL")
            print(
                f"  Gate 4 (L2 Bench):   {tag} "
                f"(dev_speedup={ds.get('speedup_geomean')}, roofline_max={ds.get('roofline_pct_max')}%)"
            )
        if g5:
            print(f"  Gate 5 (NCU/PTXAS):  source={g5.get('source')} bottleneck={g5.get('bottleneck')}")
        if "register_spill_gate" in report:
            sp = report["register_spill_gate"]
            print(
                f"  Register Spill Gate: {'PASS' if sp.get('passed') else 'FAIL'} "
                f"(max_spills={sp.get('max_spill_bytes')})"
            )
        print(
            f"Overall: {'PASS' if report.get('all_required_passed') else 'FAIL'} "
            f"(failed_at={report.get('failed_at')})"
        )

    return 0 if report.get("all_required_passed") else 1


def _analyze_bench_from_json(
    path: str | Path,
    *,
    l2_cache_mib: float,
    l2_fit_ratio: float,
    n_bootstrap: int,
    max_leak_mib: float,
) -> Dict[str, Any]:
    """Compute full repeated-trial 95% CI, L2-vs-HBM split, and VRAM leak audit from raw trial JSON."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    shapes_raw = raw.get("shapes") or raw.get("results") or []
    per_shape: Dict[str, Dict[str, Any]] = {}
    vram_records: List[Dict[str, Any]] = []

    if isinstance(shapes_raw, dict):
        items = list(shapes_raw.items())
    else:
        items = [(str(r.get("name") or f"shape_{i}"), r) for i, r in enumerate(shapes_raw)]

    for name, entry in items:
        samples = entry.get("trial_ms") or entry.get("samples_ms") or entry.get("samples")
        unit = str(entry.get("unit") or "ms")
        trial_stats = (
            summarize_trials(samples, unit=unit, n_bootstrap=n_bootstrap, seed=0)
            if samples
            else None
        )
        med = trial_stats["median"] if trial_stats else entry.get("median_ms")
        baseline = entry.get("baseline_ms")
        speedup = (
            round(float(baseline) / float(med), 4)
            if (baseline is not None and med is not None and float(med) > 0.0)
            else entry.get("speedup_vs_baseline")
        )
        ws_bytes = int(entry.get("bytes_moved") or entry.get("working_set_bytes") or 0)
        regime_info = classify_memory_regime(
            ws_bytes,
            l2_cache_mib=l2_cache_mib,
            l2_fit_ratio=l2_fit_ratio,
        )
        bw = (
            compute_bandwidth_metrics(
                float(med),
                ws_bytes,
                baseline_ms=float(baseline) if baseline is not None else None,
            )
            if (med is not None and ws_bytes > 0 and unit == "ms")
            else {}
        )
        row: Dict[str, Any] = {
            "name": name,
            "bytes_moved": ws_bytes,
            "memory_regime": regime_info["regime"],
            "regime_info": regime_info,
            "baseline_ms": baseline,
            "speedup_vs_baseline": speedup,
            "trial_stats": trial_stats,
            "effective_gbs": bw.get("effective_gbs"),
            "roofline_pct": bw.get("roofline_pct"),
            "live_before_mib": entry.get("live_before_mib"),
            "peak_mib": entry.get("peak_mib"),
            "live_after_mib": entry.get("live_after_mib"),
        }
        per_shape[name] = row
        if entry.get("live_before_mib") is not None or entry.get("peak_mib") is not None:
            vram_records.append(
                {
                    "label": name,
                    "live_before_mib": entry.get("live_before_mib"),
                    "peak_mib": entry.get("peak_mib"),
                    "live_after_mib": entry.get("live_after_mib"),
                }
            )

    summary = summarize_shape_speedups(
        per_shape,
        l2_cache_mib=l2_cache_mib,
        l2_fit_ratio=l2_fit_ratio,
    )
    vram_audit = audit_vram_records(vram_records, max_leak_mib=max_leak_mib)
    return {
        "source": str(path),
        "mode": "offline_audit",
        "l2_cache_mib": l2_cache_mib,
        "l2_fit_ratio": l2_fit_ratio,
        "summary": summary,
        "vram_audit": vram_audit,
        "per_shape": per_shape,
    }


def _run_live_bench(args: argparse.Namespace) -> Dict[str, Any]:
    """Execute repeated independent trials per dev shape with L2 flush and zero-leak VRAM tracking."""
    spec = get_task(args.task)
    fn, _ = load_candidate_entrypoint(args.candidate, args.task)
    dev = args.device
    use_torch = False if dev == "cpu" else None
    is_cuda = dev == "cuda"
    if dev == "auto":
        try:
            import torch  # type: ignore

            is_cuda = bool(torch.cuda.is_available())
            dev = "cuda" if is_cuda else "cpu"
        except Exception:
            is_cuda = False
            dev = "cpu"

    per_shape: Dict[str, Dict[str, Any]] = {}
    vram_records: List[Dict[str, Any]] = []

    for scfg in spec.dev_shapes:
        sname = scfg["name"]
        ws_bytes = (
            gdn_effective_bytes(scfg)
            if args.task == "gdn_recurrent_sm120"
            else kv4_effective_bytes(scfg)
        )
        regime_info = classify_memory_regime(
            ws_bytes,
            l2_cache_mib=args.l2_cache_mib,
            l2_fit_ratio=args.l2_fit_ratio,
        )

        def _exec_shape() -> List[float]:
            if args.task == "gdn_recurrent_sm120":
                inp = make_gdn_inputs(
                    batch_size=int(scfg["batch_size"]),
                    seq_len=1,
                    num_heads=int(scfg.get("num_heads", 16)),
                    head_dim=int(scfg.get("head_dim", 128)),
                    device=dev,
                    dtype="bfloat16" if is_cuda else "float32",
                    seed=42,
                    use_torch=use_torch,
                )
            else:
                inp = make_kv4_inputs(
                    seq_lens=scfg["seq_lens"],
                    num_q_heads=int(scfg.get("num_q_heads", 16)),
                    num_kv_heads=int(scfg.get("num_kv_heads", 2)),
                    head_dim=int(scfg.get("head_dim", 128)),
                    page_size=int(scfg.get("page_size", 16)),
                    quant_mode=str(scfg.get("quant_mode", "e2m1")),
                    device=dev,
                    dtype="bfloat16" if is_cuda else "float32",
                    seed=42,
                    use_torch=use_torch,
                )

            trial_medians: List[float] = []
            if is_cuda:
                import torch  # type: ignore

                flush_bytes = max(1, int(args.l2_flush_mib)) * 1024 * 1024
                flush_buf = torch.empty(flush_bytes // 4, dtype=torch.float32, device="cuda")
                for _ in range(args.trials):
                    for _ in range(args.warmup):
                        fn(**inp)
                    torch.cuda.synchronize()
                    iter_ms: List[float] = []
                    for _ in range(args.iters):
                        flush_buf.zero_()
                        ev_s = torch.cuda.Event(enable_timing=True)
                        ev_e = torch.cuda.Event(enable_timing=True)
                        ev_s.record()
                        fn(**inp)
                        ev_e.record()
                        torch.cuda.synchronize()
                        iter_ms.append(float(ev_s.elapsed_time(ev_e)))
                    iter_ms.sort()
                    trial_medians.append(iter_ms[len(iter_ms) // 2])
                del flush_buf
            else:
                for _ in range(args.trials):
                    t0 = time.perf_counter()
                    fn(**inp)
                    t1 = time.perf_counter()
                    trial_medians.append((t1 - t0) * 1000.0)
            return trial_medians

        trial_ms, vram = measure_vram_isolated(_exec_shape, leak_tol_mib=args.max_leak_mib)
        tstats = summarize_trials(trial_ms, unit="ms", n_bootstrap=args.bootstrap_resamples, seed=0)
        baseline_ms = scfg.get("baseline_ms")
        bw = compute_bandwidth_metrics(
            tstats["median"],
            ws_bytes,
            baseline_ms=float(baseline_ms) if baseline_ms is not None else None,
            roofline_gbs=GDDR7_STREAMING_ROOFLINE_GBS,
        )
        per_shape[sname] = {
            "name": sname,
            "bytes_moved": ws_bytes,
            "memory_regime": regime_info["regime"],
            "regime_info": regime_info,
            "baseline_ms": baseline_ms,
            "trial_ms": [round(x, 6) for x in trial_ms],
            "trial_stats": tstats,
            "effective_gbs": bw.get("effective_gbs"),
            "roofline_pct": bw.get("roofline_pct"),
            "speedup_vs_baseline": bw.get("speedup_vs_baseline"),
            "live_before_mib": vram["live_before_mib"],
            "peak_mib": vram["peak_mib"],
            "live_after_mib": vram["live_after_mib"],
        }
        vram_records.append(
            {
                "label": sname,
                "live_before_mib": vram["live_before_mib"],
                "peak_mib": vram["peak_mib"],
                "live_after_mib": vram["live_after_mib"],
            }
        )

    summary = summarize_shape_speedups(
        per_shape,
        l2_cache_mib=args.l2_cache_mib,
        l2_fit_ratio=args.l2_fit_ratio,
    )
    vram_audit = audit_vram_records(vram_records, max_leak_mib=args.max_leak_mib)
    return {
        "task": args.task,
        "candidate": str(Path(args.candidate).resolve()),
        "device": dev,
        "trials": args.trials,
        "warmup": args.warmup,
        "iters": args.iters,
        "l2_flush_mib": args.l2_flush_mib,
        "l2_cache_mib": args.l2_cache_mib,
        "l2_fit_ratio": args.l2_fit_ratio,
        "summary": summary,
        "vram_audit": vram_audit,
        "per_shape": per_shape,
    }


def cmd_bench(args: argparse.Namespace) -> int:
    if args.from_json:
        result = _analyze_bench_from_json(
            args.from_json,
            l2_cache_mib=args.l2_cache_mib,
            l2_fit_ratio=args.l2_fit_ratio,
            n_bootstrap=args.bootstrap_resamples,
            max_leak_mib=args.max_leak_mib,
        )
    else:
        if not args.task or not args.candidate:
            sys.stderr.write("bench requires either --from-json <path> OR both --task and --candidate.\n")
            return 2
        result = _run_live_bench(args)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        summ = result["summary"]
        va = result["vram_audit"]
        print(
            f"KernelLab Bench Summary (L2 threshold={args.l2_cache_mib * args.l2_fit_ratio:.1f} MiB, "
            f"zero_leak={va['zero_leak_passed']})"
        )
        for bucket in ("all", "l2_resident", "hbm_streaming"):
            b = summ[bucket]
            print(
                f"  [{bucket:13s}] n={b['n_shapes']} geomean={b['geomean_speedup']}x "
                f"min={b['min_speedup']}x ({b['min_shape']}) max={b['max_speedup']}x ({b['max_shape']})"
            )
        print(
            f"  [vram_audit   ] checked={va['checked_entries']} "
            f"max_live_before={va['max_live_before_mib']} MiB max_peak={va['max_peak_mib']} MiB "
            f"leaks={len(va['leaks'])}"
        )
    return 0 if result["vram_audit"]["zero_leak_passed"] else 1


def cmd_archive(args: argparse.Namespace) -> int:
    view = load_campaign_archive(args.archive, task=args.task)
    rendered = export_archive(
        view,
        mode=args.mode,
        fmt=args.format,
        metric=args.metric,
        only_passed=args.only_passed,
        top_k=args.top_k,
        target_id=args.target_id,
    )
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


def cmd_evolve(args: argparse.Namespace) -> int:
    result = run_evolution_loop(
        task=args.task,
        seed_path=args.seed,
        archive_path=args.archive,
        out_dir=args.out_dir,
        max_gens=args.max_gens,
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        cmd=args.cmd,
        device=args.device,
        skip_sanitizer=args.skip_sanitizer,
        skip_bench=args.skip_bench,
        skip_heldout=args.skip_heldout,
        skip_ncu=args.skip_ncu,
        warmup=args.warmup,
        iters=args.iters,
        dry_run=args.dry_run,
        island=args.island,
    )
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(
            f"KernelLab Evolve ({result['task']} | provider={result['provider']} | "
            f"dry_run={result['dry_run']})"
        )
        print(f"  Best: {result['best_candidate_id']} (score={result['best_score']}) -> {result['best_candidate_path']}")
        for g in result["generations"]:
            print(
                f"  Gen {g['gen']}: {g['candidate_id']} kept={g.get('kept')} "
                f"passed={g.get('passed')} score={g.get('score')}"
            )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m bench.kernellab",
        description=(
            "Anumana-KernelLab: Standalone, agent-agnostic GPU kernel verification, "
            "95% CI benchmarking, lineage archive, and closed-loop evolution harness."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. verify
    p_ver = sub.add_parser(
        "verify",
        help="Run immutable correctness, FP64 ref parity, 4-tool compute-sanitizer, and ptxas/SASS spill gate.",
    )
    p_ver.add_argument("--task", required=True, choices=list_tasks())
    p_ver.add_argument("--candidate", required=True)
    p_ver.add_argument("--skip-sanitizer", action="store_true")
    p_ver.add_argument("--skip-bench", action="store_true")
    p_ver.add_argument("--skip-heldout", action="store_true")
    p_ver.add_argument("--skip-ncu", action="store_true")
    p_ver.add_argument("--fp64-ref", action="store_true", help="Run additional exact FP64 parity probe.")
    p_ver.add_argument("--ptxas-log", default=None, help="Optional ptxas -v log to audit for register spills.")
    p_ver.add_argument("--sass-log", default=None, help="Optional cuobjdump SASS dump to audit for STL/LDL spills.")
    p_ver.add_argument("--max-spills", type=int, default=0, help="Maximum allowed ptxas spill bytes (default: 0).")
    p_ver.add_argument("--max-regs", type=int, default=None, help="Optional max register cap per thread.")
    p_ver.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p_ver.add_argument("--warmup", type=int, default=5)
    p_ver.add_argument("--iters", type=int, default=30)
    p_ver.add_argument("--archive", default=None, help="Optional JSONL archive path to append result.")
    p_ver.add_argument("--candidate-id", default=None)
    p_ver.add_argument("--parent-id", default=None)
    p_ver.add_argument("--island", default="default")
    p_ver.add_argument("--hypothesis", default="")
    p_ver.add_argument("--json", action="store_true")
    p_ver.set_defaults(func=cmd_verify)

    # 2. bench
    p_bn = sub.add_parser(
        "bench",
        help="Run repeated L2-flushed trials with 95%% CIs, L2-vs-HBM split, and zero-leak VRAM audit.",
    )
    p_bn.add_argument("--task", default=None, choices=list_tasks())
    p_bn.add_argument("--candidate", default=None)
    p_bn.add_argument("--from-json", default=None, help="Offline audit/summarize raw trial JSON (CPU-safe).")
    p_bn.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p_bn.add_argument("--trials", type=int, default=5)
    p_bn.add_argument("--warmup", type=int, default=5)
    p_bn.add_argument("--iters", type=int, default=25)
    p_bn.add_argument("--l2-flush-mib", type=int, default=256)
    p_bn.add_argument("--l2-cache-mib", type=float, default=DEFAULT_L2_CACHE_MIB)
    p_bn.add_argument("--l2-fit-ratio", type=float, default=0.75)
    p_bn.add_argument("--bootstrap-resamples", type=int, default=2000)
    p_bn.add_argument("--max-leak-mib", type=float, default=1.0)
    p_bn.add_argument("--out", default=None, help="Optional output JSON path.")
    p_bn.add_argument("--json", action="store_true")
    p_bn.set_defaults(func=cmd_bench)

    # 3. archive
    p_ar = sub.add_parser(
        "archive",
        help="Inspect, rank, trace attribution ladder, and export Campaign 01 JSONL or Campaign 02 JSON logs.",
    )
    p_ar.add_argument("--archive", required=True, help="Path to archive.jsonl, evolution_log.json, or directory.")
    p_ar.add_argument("--task", default=None)
    p_ar.add_argument("--mode", default="inspect", choices=["inspect", "rank", "ladder"])
    p_ar.add_argument("--format", default="table", choices=["table", "markdown", "json", "csv"])
    p_ar.add_argument("--metric", default="primary_speedup", choices=["primary_speedup", "secondary_speedup", "peak_gbs", "roofline_pct"])
    p_ar.add_argument("--only-passed", action="store_true")
    p_ar.add_argument("--top-k", type=int, default=None)
    p_ar.add_argument("--target-id", default=None, help="Target candidate/gen ID for --mode ladder.")
    p_ar.add_argument("--out", default=None, help="Optional export file path.")
    p_ar.set_defaults(func=cmd_archive)

    # 4. evolve
    p_ev = sub.add_parser(
        "evolve",
        help="Run a minimal model-agnostic closed-loop evolution baseline (API or --cmd external agent).",
    )
    p_ev.add_argument("--task", required=True, choices=list_tasks())
    p_ev.add_argument("--seed", required=True, help="Initial seed kernel Python file.")
    p_ev.add_argument("--archive", required=True, help="JSONL archive path for logging generations.")
    p_ev.add_argument("--out-dir", required=True, help="Directory for generated prompts and candidates.")
    p_ev.add_argument("--max-gens", type=int, default=3)
    p_ev.add_argument("--provider", default=None, choices=["openai", "anthropic"])
    p_ev.add_argument("--model", default="gpt-4.1")
    p_ev.add_argument("--base-url", default=None)
    p_ev.add_argument(
        "--cmd",
        default=None,
        help="External proposer shell command using {prompt_file}, {candidate_in}, {candidate_out}, {feedback_file}.",
    )
    p_ev.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p_ev.add_argument("--skip-sanitizer", action="store_true")
    p_ev.add_argument("--skip-bench", action="store_true")
    p_ev.add_argument("--skip-heldout", action="store_true")
    p_ev.add_argument("--skip-ncu", action="store_true", default=True)
    p_ev.add_argument("--warmup", type=int, default=5)
    p_ev.add_argument("--iters", type=int, default=30)
    p_ev.add_argument("--island", default="single_loop")
    p_ev.add_argument("--dry-run", action="store_true")
    p_ev.add_argument("--json", action="store_true")
    p_ev.set_defaults(func=cmd_evolve)

    # 5. remote-eval (backward compatible with runner.py)
    p_rem = sub.add_parser("remote-eval", help="Evaluate a candidate on a remote GCP sm_120 VM and archive results.")
    p_rem.add_argument("--vm", required=True)
    p_rem.add_argument("--zone", required=True)
    p_rem.add_argument("--project", required=True)
    p_rem.add_argument("--task", required=True, choices=list_tasks())
    p_rem.add_argument("--candidate", required=True)
    p_rem.add_argument("--archive", required=True)
    p_rem.add_argument("--remote-repo", default="/tmp/benchnode")
    p_rem.add_argument("--remote-python", default="/tmp/klab-venv/bin/python3")
    p_rem.add_argument("--candidate-id", default=None)
    p_rem.add_argument("--parent-id", default=None)
    p_rem.add_argument("--island", default="default")
    p_rem.add_argument("--hypothesis", default="")
    p_rem.add_argument("--skip-sanitizer", action="store_true")
    p_rem.add_argument("--skip-bench", action="store_true")
    p_rem.add_argument("--skip-heldout", action="store_true")
    p_rem.add_argument("--skip-ncu", action="store_true")
    p_rem.add_argument("--sync-verifier", action="store_true")
    p_rem.add_argument("--warmup", type=int, default=5)
    p_rem.add_argument("--iters", type=int, default=30)
    p_rem.add_argument("--timeout", type=int, default=600)
    p_rem.add_argument("--dry-run", action="store_true")
    p_rem.set_defaults(func=cmd_remote_eval)

    # 6. status (backward compatible with runner.py)
    p_st = sub.add_parser("status", help="Show Pareto frontier and compute-sanitizer catch statistics.")
    p_st.add_argument("--archive", required=True)
    p_st.add_argument("--task", default=None, choices=list_tasks())
    p_st.add_argument("--feedback", action="store_true", help="Print redacted mutator prompt feedback.")
    p_st.add_argument("--json", action="store_true")
    p_st.set_defaults(func=cmd_status)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
