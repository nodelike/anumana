"""MAP-Elites / Pareto Hypothesis Archive for Anumana-KernelLab.

Stores every verified candidate in an append-only JSONL ledger, computes exact
multi-objective Pareto frontiers across (speedup_vs_baseline, roofline_pct,
max_abs_err, heldout_speedup), tracks MAP-Elites island champions and parent
lineage, computes unit-test vs compute-sanitizer catch statistics, and renders
redacted mechanistic feedback for mutator agents (never leaking held-out shapes
or verifier internals).
"""

from __future__ import annotations

import json
import math
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union


def _utc_now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


@dataclass
class CandidateRecord:
    candidate_id: str
    parent_id: Optional[str]
    island: str
    task: str
    hypothesis: str
    code_sha256: str
    gate_results: Dict[str, Any] = field(default_factory=dict)
    sanitizer_failures: List[Dict[str, Any]] = field(default_factory=list)
    dev_metrics: Dict[str, Any] = field(default_factory=dict)
    heldout_metrics: Dict[str, Any] = field(default_factory=dict)
    ncu_metrics: Dict[str, Any] = field(default_factory=dict)
    timestamp_utc: str = field(default_factory=_utc_now_iso)
    code_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CandidateRecord":
        return cls(
            candidate_id=str(data["candidate_id"]),
            parent_id=data.get("parent_id"),
            island=str(data.get("island", "default")),
            task=str(data["task"]),
            hypothesis=str(data.get("hypothesis", "")),
            code_sha256=str(data.get("code_sha256", "")),
            gate_results=dict(data.get("gate_results", {})),
            sanitizer_failures=list(data.get("sanitizer_failures", [])),
            dev_metrics=dict(data.get("dev_metrics", {})),
            heldout_metrics=dict(data.get("heldout_metrics", {})),
            ncu_metrics=dict(data.get("ncu_metrics", {})),
            timestamp_utc=str(data.get("timestamp_utc", _utc_now_iso())),
            code_path=data.get("code_path"),
        )


def record_from_gate_report(
    report: Dict[str, Any],
    *,
    candidate_id: Optional[str] = None,
    parent_id: Optional[str] = None,
    island: str = "default",
    hypothesis: str = "",
) -> CandidateRecord:
    """Convert output of gates.run_all_gates() into a normalized CandidateRecord."""
    cid = candidate_id or f"cand_{uuid.uuid4().hex[:10]}"
    g1 = report.get("gate1") or {}
    g2 = report.get("gate2") or {}
    g3 = report.get("gate3") or {}
    g4 = report.get("gate4") or {}
    g5 = report.get("gate5") or {}

    gate_summary = {
        "gate1_passed": bool(g1.get("passed", False)),
        "gate1_violations": g1.get("violations", []),
        "gate1_backend": g1.get("detected_backend", "unknown"),
        "gate2_passed": bool(g2.get("passed", False)) if g2 else False,
        "gate2_failed_cases": g2.get("failed_cases", []) if g2 else [],
        "gate3_passed": bool(g3.get("passed", False)) if g3 else False,
        "gate3_skipped": bool(g3.get("skipped", False)) if g3 else False,
        "gate4_passed": bool(g4.get("passed", False)) if g4 else False,
        "gate4_skipped": bool(g4.get("skipped", False)) if g4 else False,
        "gate5_source": g5.get("source", "skipped") if g5 else "skipped",
        "all_required_passed": bool(report.get("all_required_passed", False)),
        "failed_at": report.get("failed_at"),
    }

    san_failures: List[Dict[str, Any]] = []
    if g3 and isinstance(g3.get("tools"), dict):
        for tool_name, info in g3["tools"].items():
            if not info.get("passed", True):
                san_failures.append(
                    {
                        "tool": tool_name,
                        "caught": bool(info.get("caught", False)),
                        "returncode": info.get("returncode"),
                        "error_count": info.get("error_count", 0),
                        "first_error_line": info.get("first_error_line"),
                    }
                )

    dev_sum = g4.get("dev_summary") or {}
    ho_sum = g4.get("heldout_summary") or {}

    dev_metrics = {
        "speedup_vs_baseline": dev_sum.get("speedup_geomean"),
        "roofline_pct": dev_sum.get("roofline_pct_max"),
        "roofline_pct_mean": dev_sum.get("roofline_pct_mean"),
        "effective_gbs_max": dev_sum.get("effective_gbs_max"),
        "max_abs_err": g2.get("worst_max_abs_err") if g2 else None,
        "max_rel_err": g2.get("worst_max_rel_err") if g2 else None,
        "min_cos_sim": g2.get("min_cos_sim") if g2 else None,
        "per_shape": g4.get("dev_shapes") or {},
    }

    heldout_metrics = {
        "heldout_speedup": ho_sum.get("speedup_geomean"),
        "roofline_pct": ho_sum.get("roofline_pct_max"),
        "roofline_pct_mean": ho_sum.get("roofline_pct_mean"),
        "effective_gbs_max": ho_sum.get("effective_gbs_max"),
        "per_shape": g4.get("heldout_shapes") or {},
    }

    ncu_metrics: Dict[str, Any] = {}
    if g5:
        ncu_metrics.update(g5.get("metrics") or {})
        ptx = g5.get("ptxas_metadata") or {}
        for key in ("n_regs", "n_spills", "shared_bytes", "num_warps", "num_stages"):
            if key in ptx:
                ncu_metrics[key] = ptx[key]
        ncu_metrics["bottleneck"] = g5.get("bottleneck", "unknown")
        ncu_metrics["source"] = g5.get("source", "skipped")

    return CandidateRecord(
        candidate_id=cid,
        parent_id=parent_id,
        island=island,
        task=str(report["task"]),
        hypothesis=hypothesis,
        code_sha256=str(report.get("code_sha256", "")),
        gate_results=gate_summary,
        sanitizer_failures=san_failures,
        dev_metrics=dev_metrics,
        heldout_metrics=heldout_metrics,
        ncu_metrics=ncu_metrics,
        code_path=report.get("candidate_path"),
    )


# ---------------------------------------------------------------------------
# Exact Multi-Objective Pareto Frontier
# ---------------------------------------------------------------------------

def _is_eligible_for_pareto(rec: CandidateRecord) -> bool:
    gr = rec.gate_results
    if not (gr.get("gate1_passed") and gr.get("gate2_passed") and gr.get("gate3_passed")):
        return False
    # If Gate 4 ran (not skipped), it must have passed
    if not gr.get("gate4_skipped", False) and gr.get("gate4_passed") is False:
        return False
    return True


def _objective_vector(rec: CandidateRecord) -> Tuple[float, float, float, float]:
    """Return 4D maximization vector:
    (speedup_vs_baseline, roofline_pct, -max_abs_err, heldout_speedup).
    """
    dev = rec.dev_metrics
    ho = rec.heldout_metrics

    speedup = dev.get("speedup_vs_baseline")
    speedup_val = float(speedup) if speedup is not None else 0.0

    roofline = dev.get("roofline_pct")
    roofline_val = float(roofline) if roofline is not None else 0.0

    err = dev.get("max_abs_err")
    if err is None or math.isnan(float(err)) or math.isinf(float(err)):
        neg_err = -1e9
    else:
        neg_err = -float(err)

    ho_sp = ho.get("heldout_speedup")
    # Fall back to dev speedup if held-out was not benchmarked with baseline
    ho_val = float(ho_sp) if ho_sp is not None else speedup_val

    return (speedup_val, roofline_val, neg_err, ho_val)


def dominates(a: CandidateRecord, b: CandidateRecord) -> bool:
    """Return True iff record A Pareto-dominates record B on the 4 objectives."""
    va = _objective_vector(a)
    vb = _objective_vector(b)
    ge_all = all(x >= y for x, y in zip(va, vb))
    gt_one = any(x > y for x, y in zip(va, vb))
    return ge_all and gt_one


def compute_pareto_frontier(
    records: Sequence[CandidateRecord],
    *,
    task: Optional[str] = None,
) -> List[CandidateRecord]:
    """Return non-dominated eligible candidates sorted by speedup descending."""
    pool = [
        r
        for r in records
        if (task is None or r.task == task) and _is_eligible_for_pareto(r)
    ]
    frontier: List[CandidateRecord] = []
    for cand in pool:
        if any(dominates(other, cand) for other in pool if other.candidate_id != cand.candidate_id):
            continue
        frontier.append(cand)
    frontier.sort(key=lambda r: _objective_vector(r), reverse=True)
    return frontier


# ---------------------------------------------------------------------------
# Audit Statistics (answering arXiv:2612.06798)
# ---------------------------------------------------------------------------

def compute_audit_stats(
    records: Sequence[CandidateRecord],
    *,
    task: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute unit-test pass rate vs compute-sanitizer catch rate & tool breakdown."""
    pool = [r for r in records if task is None or r.task == task]
    total = len(pool)
    g1_pass = sum(1 for r in pool if r.gate_results.get("gate1_passed"))
    g2_pass = sum(1 for r in pool if r.gate_results.get("gate2_passed"))

    # Candidates that passed Gate 2 AND actually ran Gate 3 (not skipped)
    g3_audited = [
        r
        for r in pool
        if r.gate_results.get("gate2_passed") and not r.gate_results.get("gate3_skipped", False)
    ]
    g3_pass = sum(1 for r in g3_audited if r.gate_results.get("gate3_passed"))
    caught_by_sanitizer = [r for r in g3_audited if not r.gate_results.get("gate3_passed")]

    tool_counts: Dict[str, int] = {
        "memcheck": 0,
        "racecheck": 0,
        "initcheck": 0,
        "synccheck": 0,
    }
    for r in caught_by_sanitizer:
        for fail in r.sanitizer_failures:
            t = fail.get("tool")
            if t in tool_counts:
                tool_counts[t] += 1

    n_audited = len(g3_audited)
    return {
        "task": task or "all",
        "total_candidates": total,
        "gate1_passed": g1_pass,
        "gate2_passed": g2_pass,
        "gate2_pass_rate": round(g2_pass / total, 4) if total else 0.0,
        "sanitizer_audited": n_audited,
        "sanitizer_passed": g3_pass,
        "sanitizer_caught_after_gate2": len(caught_by_sanitizer),
        "sanitizer_catch_rate": round(len(caught_by_sanitizer) / n_audited, 4) if n_audited else 0.0,
        "sanitizer_tool_breakdown": tool_counts,
        "pareto_frontier_size": len(compute_pareto_frontier(pool, task=task)),
    }


# ---------------------------------------------------------------------------
# Redacted Prompt-Feedback Renderer for Mutator Agents
# ---------------------------------------------------------------------------

def _generalization_label(dev_sp: Optional[float], ho_sp: Optional[float]) -> str:
    if dev_sp is None or ho_sp is None or dev_sp <= 0:
        return "not_measured"
    ratio = ho_sp / dev_sp
    if ratio >= 0.85:
        return "strong_generalization"
    if ratio >= 0.65:
        return "mild_generalization_gap"
    return "overfit_warning"


def render_mutator_feedback(
    records: Sequence[CandidateRecord],
    task: str,
    *,
    top_k_elites: int = 5,
    recent_failures: int = 5,
) -> str:
    """Render concise mechanistic feedback for mutator prompts.

    SECURITY / ANTI-LEAKAGE GUARANTEE:
    - Never prints held-out shape names, dimensions, per-shape held-out timings,
      or verifier / heldout_shapes file paths.
    - Reports only dev metrics, ncu/ptxas stall diagnostics, failure reasons,
      and a coarse qualitative generalization signal.
    """
    pool = [r for r in records if r.task == task]
    frontier = compute_pareto_frontier(pool, task=task)[:top_k_elites]
    stats = compute_audit_stats(pool, task=task)

    lines: List[str] = [
        f"## KernelLab Feedback Summary (task={task})",
        (
            f"Total evaluated: {stats['total_candidates']} | "
            f"Gate2 pass: {stats['gate2_passed']} ({stats['gate2_pass_rate']*100:.1f}%) | "
            f"Sanitizer catches: {stats['sanitizer_caught_after_gate2']}/{stats['sanitizer_audited']} "
            f"({stats['sanitizer_catch_rate']*100:.1f}%) | "
            f"Pareto elites: {stats['pareto_frontier_size']}"
        ),
        "",
        "### Top Pareto Elites",
    ]

    if not frontier:
        lines.append("- None yet. First priority: pass Gate 1 (AST), Gate 2 (FP32 accuracy + fuzz), and Gate 3 (compute-sanitizer).")
    else:
        for idx, rec in enumerate(frontier, start=1):
            dev = rec.dev_metrics
            ho = rec.heldout_metrics
            ncu = rec.ncu_metrics
            sp = dev.get("speedup_vs_baseline")
            rf = dev.get("roofline_pct")
            err = dev.get("max_abs_err")
            gen = _generalization_label(sp, ho.get("heldout_speedup"))
            ncu_bits: List[str] = []
            if ncu.get("dram_throughput_pct") is not None:
                ncu_bits.append(f"dram={ncu['dram_throughput_pct']}%")
            if ncu.get("warps_active_pct") is not None:
                ncu_bits.append(f"warps={ncu['warps_active_pct']}%")
            if ncu.get("stall_long_scoreboard_pct") is not None:
                ncu_bits.append(f"long_sb={ncu['stall_long_scoreboard_pct']}%")
            if ncu.get("stall_barrier_pct") is not None:
                ncu_bits.append(f"barrier={ncu['stall_barrier_pct']}%")
            if ncu.get("n_regs") is not None:
                ncu_bits.append(f"regs={ncu['n_regs']}")
            if ncu.get("n_spills") is not None:
                ncu_bits.append(f"spills={ncu['n_spills']}")
            if ncu.get("bottleneck"):
                ncu_bits.append(f"bottleneck={ncu['bottleneck']}")
            ncu_str = ", ".join(ncu_bits) if ncu_bits else "no_profile"
            sp_str = f"{sp:.3f}x" if isinstance(sp, (int, float)) else "n/a"
            rf_str = f"{rf:.1f}%" if isinstance(rf, (int, float)) else "n/a"
            err_str = f"{err:.2e}" if isinstance(err, (int, float)) else "n/a"
            lines.append(
                f"{idx}. [{rec.candidate_id} | island={rec.island}] "
                f"dev_speedup={sp_str}, roofline={rf_str}, max_abs_err={err_str}, "
                f"generalization={gen} | {ncu_str}"
            )
            if rec.hypothesis:
                lines.append(f"   hypothesis: {rec.hypothesis}")

    # Recent failures (most actionable diagnostics)
    failed = [r for r in reversed(pool) if not r.gate_results.get("all_required_passed", False)][:recent_failures]
    if failed:
        lines.append("")
        lines.append("### Recent Rejections (Fix Root Causes)")
        for rec in failed:
            failed_at = rec.gate_results.get("failed_at") or "unknown"
            detail = ""
            if failed_at == "gate1":
                viols = rec.gate_results.get("gate1_violations", [])
                detail = "; ".join(f"{v.get('rule')} (line {v.get('line')})" for v in viols[:3])
            elif failed_at == "gate2":
                fc = rec.gate_results.get("gate2_failed_cases", [])
                detail = f"failed_cases={fc}, max_abs_err={rec.dev_metrics.get('max_abs_err')}"
            elif failed_at == "gate3":
                sf = rec.sanitizer_failures
                detail = "; ".join(f"{f.get('tool')}: {f.get('first_error_line')}" for f in sf[:2])
            else:
                detail = f"gate={failed_at}"
            lines.append(f"- [{rec.candidate_id}] failed_at={failed_at}: {detail}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Append-Only JSONL Archive
# ---------------------------------------------------------------------------

class KernelArchive:
    """Append-only JSONL ledger for MAP-Elites / Pareto KernelLab candidates."""

    def __init__(self, path: Union[str, Path]) -> None:
        self.path = Path(path)

    def append(self, record: CandidateRecord) -> CandidateRecord:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record.to_dict(), sort_keys=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        return record

    def load_all(self, *, task: Optional[str] = None) -> List[CandidateRecord]:
        if not self.path.exists():
            return []
        records: List[CandidateRecord] = []
        with self.path.open("r", encoding="utf-8") as fh:
            for raw in fh:
                raw = raw.strip()
                if not raw:
                    continue
                rec = CandidateRecord.from_dict(json.loads(raw))
                if task is None or rec.task == task:
                    records.append(rec)
        return records

    def get(self, candidate_id: str) -> Optional[CandidateRecord]:
        for rec in self.load_all():
            if rec.candidate_id == candidate_id:
                return rec
        return None

    def get_lineage(self, candidate_id: str) -> List[CandidateRecord]:
        """Return ancestor chain from root parent down to candidate_id."""
        by_id = {r.candidate_id: r for r in self.load_all()}
        chain: List[CandidateRecord] = []
        seen = set()
        cur_id: Optional[str] = candidate_id
        while cur_id is not None and cur_id in by_id and cur_id not in seen:
            seen.add(cur_id)
            rec = by_id[cur_id]
            chain.append(rec)
            cur_id = rec.parent_id
        chain.reverse()
        return chain

    def get_island_elites(self, *, task: Optional[str] = None) -> Dict[str, CandidateRecord]:
        """Return the highest-speedup eligible champion for each MAP-Elites island."""
        elites: Dict[str, CandidateRecord] = {}
        for rec in self.load_all(task=task):
            if not _is_eligible_for_pareto(rec):
                continue
            cur = elites.get(rec.island)
            if cur is None or _objective_vector(rec) > _objective_vector(cur):
                elites[rec.island] = rec
        return elites

    def pareto_frontier(self, *, task: Optional[str] = None) -> List[CandidateRecord]:
        return compute_pareto_frontier(self.load_all(task=task), task=task)

    def audit_stats(self, *, task: Optional[str] = None) -> Dict[str, Any]:
        return compute_audit_stats(self.load_all(task=task), task=task)

    def render_feedback(self, task: str, *, top_k_elites: int = 5, recent_failures: int = 5) -> str:
        return render_mutator_feedback(
            self.load_all(task=task),
            task,
            top_k_elites=top_k_elites,
            recent_failures=recent_failures,
        )
