"""Local and Remote GCP Spot Runner CLI for Anumana-KernelLab.

Subcommands:
  verify       Run the immutable 5-Gate Verifier locally on a candidate kernel.
  remote-eval  Copy a candidate to a GCP G4 sm_120 VM via gcloud compute scp,
               execute the immutable verifier via gcloud compute ssh, append
               the structured result to a local JSONL archive, and print feedback.
  status       Display current MAP-Elites / Pareto frontier and compute-sanitizer
               catch statistics from an archive JSONL file.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .archive import CandidateRecord, KernelArchive, record_from_gate_report
from .gates import run_all_gates
from .tasks import list_tasks


def build_remote_scp_command(
    *,
    local_path: Path,
    vm: str,
    zone: str,
    project: str,
    remote_path: str,
    recurse: bool = False,
) -> List[str]:
    cmd = ["gcloud", "compute", "scp"]
    if recurse:
        cmd.append("--recurse")
    cmd.extend(
        [
            "--zone",
            zone,
            "--project",
            project,
            str(local_path),
            f"{vm}:{remote_path}",
        ]
    )
    return cmd


def build_remote_ssh_verify_command(
    *,
    vm: str,
    zone: str,
    project: str,
    remote_repo: str,
    remote_python: str,
    task: str,
    remote_candidate: str,
    skip_sanitizer: bool = False,
    skip_ncu: bool = False,
    skip_bench: bool = False,
    skip_heldout: bool = False,
    warmup: int = 5,
    iters: int = 30,
) -> List[str]:
    verify_parts = [
        remote_python,
        "-m",
        "bench.kernellab",
        "verify",
        "--task",
        task,
        "--candidate",
        remote_candidate,
        "--warmup",
        str(warmup),
        "--iters",
        str(iters),
        "--json",
    ]
    if skip_sanitizer:
        verify_parts.append("--skip-sanitizer")
    if skip_ncu:
        verify_parts.append("--skip-ncu")
    if skip_bench:
        verify_parts.append("--skip-bench")
    if skip_heldout:
        verify_parts.append("--skip-heldout")

    remote_cmd = f"cd {shlex.quote(remote_repo)} && " + " ".join(shlex.quote(p) for p in verify_parts)
    return [
        "gcloud",
        "compute",
        "ssh",
        vm,
        "--zone",
        zone,
        "--project",
        project,
        "--command",
        remote_cmd,
    ]


def _extract_json_from_output(stdout: str) -> Dict[str, Any]:
    text = (stdout or "").strip()
    # Try parsing full output first (pretty-printed JSON)
    if text.startswith("{") and text.endswith("}"):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
    # Fallback: locate last JSON object block starting at '{' on a line
    lines = text.splitlines()
    for idx in range(len(lines) - 1, -1, -1):
        if lines[idx].strip().startswith("{"):
            candidate_blob = "\n".join(lines[idx:])
            try:
                return json.loads(candidate_blob)
            except json.JSONDecodeError:
                continue
    raise ValueError(f"Could not parse verifier JSON report from remote stdout: {text[-1000:]}")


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

    rec: Optional[CandidateRecord] = None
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
        print(f"  Gate 1 (AST):       {'PASS' if g1.get('passed') else 'FAIL'} (backend={g1.get('detected_backend')}, violations={len(g1.get('violations', []))})")
        if g2:
            print(f"  Gate 2 (Fuzz/FP32): {'PASS' if g2.get('passed') else 'FAIL'} (worst_abs={g2.get('worst_max_abs_err')}, min_cos={g2.get('min_cos_sim')}, nans={g2.get('total_nans')})")
        if g3:
            tag = "SKIP" if g3.get("skipped") else ("PASS" if g3.get("passed") else f"FAIL ({g3.get('first_failing_tool')})")
            print(f"  Gate 3 (Sanitizer): {tag}")
        if g4:
            ds = g4.get("dev_summary") or {}
            tag = "SKIP" if g4.get("skipped") else ("PASS" if g4.get("passed") else "FAIL")
            print(f"  Gate 4 (L2 Bench):  {tag} (dev_speedup={ds.get('speedup_geomean')}, roofline_max={ds.get('roofline_pct_max')}%)")
        if g5:
            print(f"  Gate 5 (NCU/PTXAS): source={g5.get('source')} bottleneck={g5.get('bottleneck')}")
        print(f"Overall: {'PASS' if report.get('all_required_passed') else 'FAIL'} (failed_at={report.get('failed_at')})")

    return 0 if report.get("all_required_passed") else 1


def cmd_remote_eval(args: argparse.Namespace) -> int:
    cand_local = Path(args.candidate).resolve()
    if not cand_local.is_file():
        sys.stderr.write(f"Candidate file not found: {cand_local}\n")
        return 2

    cand_id = args.candidate_id or f"cand_{uuid.uuid4().hex[:10]}"
    remote_cand = f"/tmp/klab_cand_{cand_id}_{cand_local.name}"

    scp_cand_cmd = build_remote_scp_command(
        local_path=cand_local,
        vm=args.vm,
        zone=args.zone,
        project=args.project,
        remote_path=remote_cand,
    )
    ssh_cmd = build_remote_ssh_verify_command(
        vm=args.vm,
        zone=args.zone,
        project=args.project,
        remote_repo=args.remote_repo,
        remote_python=args.remote_python,
        task=args.task,
        remote_candidate=remote_cand,
        skip_sanitizer=args.skip_sanitizer,
        skip_ncu=args.skip_ncu,
        skip_bench=args.skip_bench,
        skip_heldout=args.skip_heldout,
        warmup=args.warmup,
        iters=args.iters,
    )

    sync_cmds: List[List[str]] = []
    if args.sync_verifier:
        local_pkg_dir = Path(__file__).resolve().parent
        sync_cmds.append(
            [
                "gcloud",
                "compute",
                "ssh",
                args.vm,
                "--zone",
                args.zone,
                "--project",
                args.project,
                "--command",
                f"mkdir -p {shlex.quote(args.remote_repo + '/bench')}",
            ]
        )
        sync_cmds.append(
            build_remote_scp_command(
                local_path=local_pkg_dir,
                vm=args.vm,
                zone=args.zone,
                project=args.project,
                remote_path=f"{args.remote_repo}/bench/",
                recurse=True,
            )
        )

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "candidate_id": cand_id,
                    "sync_commands": sync_cmds,
                    "scp_command": scp_cand_cmd,
                    "ssh_command": ssh_cmd,
                },
                indent=2,
            )
        )
        return 0

    for sc in sync_cmds:
        r = subprocess.run(sc, capture_output=True, text=True, timeout=180)
        if r.returncode != 0:
            sys.stderr.write(f"Failed syncing verifier to {args.vm}: {r.stderr}\n")
            return r.returncode

    r_scp = subprocess.run(scp_cand_cmd, capture_output=True, text=True, timeout=120)
    if r_scp.returncode != 0:
        sys.stderr.write(f"Failed copying candidate via gcloud compute scp: {r_scp.stderr}\n")
        return r_scp.returncode

    r_ssh = subprocess.run(ssh_cmd, capture_output=True, text=True, timeout=args.timeout)
    try:
        report = _extract_json_from_output(r_ssh.stdout)
    except ValueError as exc:
        sys.stderr.write(f"{exc}\nSTDERR:\n{r_ssh.stderr[-1500:]}\n")
        return r_ssh.returncode if r_ssh.returncode != 0 else 2

    report["candidate_path"] = str(cand_local)
    rec = record_from_gate_report(
        report,
        candidate_id=cand_id,
        parent_id=args.parent_id,
        island=args.island,
        hypothesis=args.hypothesis,
    )
    archive = KernelArchive(args.archive)
    archive.append(rec)

    feedback_payload = {
        "candidate_id": rec.candidate_id,
        "task": rec.task,
        "all_required_passed": rec.gate_results.get("all_required_passed", False),
        "failed_at": rec.gate_results.get("failed_at"),
        "dev_metrics": rec.dev_metrics,
        "ncu_metrics": rec.ncu_metrics,
        "sanitizer_failures": rec.sanitizer_failures,
        "archive_path": str(archive.path),
        "audit_stats": archive.audit_stats(task=rec.task),
        "mutator_feedback": archive.render_feedback(rec.task),
    }
    print(json.dumps(feedback_payload, indent=2, sort_keys=True))
    return 0 if rec.gate_results.get("all_required_passed") else 1


def cmd_status(args: argparse.Namespace) -> int:
    archive = KernelArchive(args.archive)
    records = archive.load_all(task=args.task)
    frontier = archive.pareto_frontier(task=args.task)
    stats = archive.audit_stats(task=args.task)
    elites = archive.get_island_elites(task=args.task)

    if args.feedback:
        task_name = args.task or (records[-1].task if records else list_tasks()[0])
        print(archive.render_feedback(task_name))
        return 0

    summary = {
        "archive_path": str(archive.path),
        "audit_stats": stats,
        "pareto_frontier": [
            {
                "candidate_id": r.candidate_id,
                "parent_id": r.parent_id,
                "island": r.island,
                "task": r.task,
                "dev_speedup": r.dev_metrics.get("speedup_vs_baseline"),
                "roofline_pct": r.dev_metrics.get("roofline_pct"),
                "max_abs_err": r.dev_metrics.get("max_abs_err"),
                "heldout_speedup": r.heldout_metrics.get("heldout_speedup"),
                "bottleneck": r.ncu_metrics.get("bottleneck"),
                "hypothesis": r.hypothesis,
            }
            for r in frontier
        ],
        "island_elites": {isl: r.candidate_id for isl, r in sorted(elites.items())},
    }
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    print(f"KernelLab Archive: {archive.path} (task={stats['task']})")
    print(
        f"  Total={stats['total_candidates']} | Gate1={stats['gate1_passed']} | "
        f"Gate2={stats['gate2_passed']} ({stats['gate2_pass_rate']*100:.1f}%) | "
        f"Sanitizer Caught={stats['sanitizer_caught_after_gate2']}/{stats['sanitizer_audited']} "
        f"({stats['sanitizer_catch_rate']*100:.1f}%)"
    )
    print(f"  Sanitizer Breakdown: {stats['sanitizer_tool_breakdown']}")
    print(f"  Pareto Frontier ({len(frontier)}):")
    for r in frontier:
        print(
            f"    - {r.candidate_id} [{r.island}] dev_speedup={r.dev_metrics.get('speedup_vs_baseline')} "
            f"roofline={r.dev_metrics.get('roofline_pct')}% err={r.dev_metrics.get('max_abs_err')} "
            f"ho_speedup={r.heldout_metrics.get('heldout_speedup')}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m bench.kernellab",
        description="Anumana-KernelLab 5-Gate Adversarial Verifier, Archive, and Remote GCP sm_120 Runner.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # verify
    p_ver = sub.add_parser("verify", help="Run the immutable 5-Gate Verifier on a candidate file.")
    p_ver.add_argument("--task", required=True, choices=list_tasks())
    p_ver.add_argument("--candidate", required=True)
    p_ver.add_argument("--skip-sanitizer", action="store_true")
    p_ver.add_argument("--skip-bench", action="store_true")
    p_ver.add_argument("--skip-heldout", action="store_true")
    p_ver.add_argument("--skip-ncu", action="store_true")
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

    # remote-eval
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

    # status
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
