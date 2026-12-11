"""Unified Campaign Archive & Evolution Lineage Inspector (Campaign 01 JSONL + Campaign 02 JSON).

Supports inspecting, ranking, tracing attribution ladders (Baseline -> Seed v0 -> Gen 1..N),
and exporting clean tables (ASCII table, Markdown, JSON, CSV) across:
  1. Campaign 01 JSONL archives (bench/kernellab/archive.py CandidateRecord lines)
  2. Campaign 02 evolution logs (results/kernellab/c02_exl3_nvfp4/evolution_log.json)
  3. Campaign 01 summary JSONs (results/kernellab/campaign_01_summary.json)
"""

from __future__ import annotations

import csv
import io
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .archive import CandidateRecord, KernelArchive, compute_audit_stats, compute_pareto_frontier
from .stats import geometric_mean


@dataclass
class LineageEntry:
    """Normalized candidate/generation row across Campaign 01 and Campaign 02 formats."""

    entry_id: str
    label: str
    parent_id: Optional[str]
    generation: Optional[int]
    island: str
    status: str
    passed: bool
    primary_speedup: Optional[float]
    secondary_speedup: Optional[float]
    peak_gbs: Optional[float]
    roofline_pct: Optional[float]
    sanitizer: str
    ptxas_spills: Optional[int]
    hypothesis: str
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CampaignArchiveView:
    """Normalized view of a Campaign 01 or Campaign 02 archive."""

    format: str
    source_path: str
    task: str
    gpu: Dict[str, Any]
    entries: List[LineageEntry]
    audit_stats: Dict[str, Any]
    baseline_summaries: Dict[str, Any] = field(default_factory=dict)


def _infer_generation_from_id(cid: str) -> Optional[int]:
    import re

    m = re.search(r"gen(\d+)", cid.lower())
    if m:
        return int(m.group(1))
    return None


def _load_c01_jsonl(path: Path, *, task: Optional[str] = None) -> CampaignArchiveView:
    arch = KernelArchive(path)
    records = arch.load_all(task=task)
    stats = compute_audit_stats(records, task=task)
    frontier_ids = {r.candidate_id for r in compute_pareto_frontier(records)}
    resolved_task = task or (records[-1].task if records else "unknown")

    entries: List[LineageEntry] = []
    for r in records:
        passed = bool(r.gate_results.get("all_required_passed", False))
        failed_at = r.gate_results.get("failed_at")
        if passed:
            status = "pareto_frontier" if r.candidate_id in frontier_ids else "passed"
        else:
            status = f"failed_{failed_at or 'gate'}"

        san_fail = r.sanitizer_failures or []
        if r.gate_results.get("gate3_skipped"):
            san_str = "SKIP"
        elif r.gate_results.get("gate3_passed"):
            san_str = "PASS"
        elif san_fail:
            tools = ",".join(sorted({str(f.get("tool", "?")) for f in san_fail}))
            san_str = f"CAUGHT({tools})"
        elif failed_at in ("gate1", "gate2"):
            san_str = "NOT_RUN"
        else:
            san_str = "FAIL"

        dev_sp = r.dev_metrics.get("speedup_vs_baseline")
        ho_sp = r.heldout_metrics.get("heldout_speedup")
        peak_gbs = r.heldout_metrics.get("effective_gbs_max") or r.dev_metrics.get("effective_gbs_max")
        roof = r.heldout_metrics.get("roofline_pct") or r.dev_metrics.get("roofline_pct")
        spills = r.ncu_metrics.get("n_spills")

        entries.append(
            LineageEntry(
                entry_id=r.candidate_id,
                label=r.candidate_id,
                parent_id=r.parent_id,
                generation=_infer_generation_from_id(r.candidate_id),
                island=r.island,
                status=status,
                passed=passed,
                primary_speedup=float(ho_sp) if ho_sp is not None else (float(dev_sp) if dev_sp is not None else None),
                secondary_speedup=float(dev_sp) if dev_sp is not None else None,
                peak_gbs=float(peak_gbs) if peak_gbs is not None else None,
                roofline_pct=float(roof) if roof is not None else None,
                sanitizer=san_str,
                ptxas_spills=int(spills) if spills is not None else None,
                hypothesis=r.hypothesis,
                extra={
                    "max_abs_err": r.dev_metrics.get("max_abs_err"),
                    "min_cos_sim": r.dev_metrics.get("min_cos_sim"),
                    "bottleneck": r.ncu_metrics.get("bottleneck"),
                    "timestamp_utc": r.timestamp_utc,
                },
            )
        )

    return CampaignArchiveView(
        format="c01_jsonl",
        source_path=str(path),
        task=resolved_task,
        gpu={},
        entries=entries,
        audit_stats=stats,
    )


def _load_c02_evolution_json(path: Path, data: Dict[str, Any]) -> CampaignArchiveView:
    gens = data.get("generations") or []
    gpu = data.get("gpu") or {}
    roofline_gbs = float(gpu.get("measured_hbm_roofline_gbps") or 0.0)
    entries: List[LineageEntry] = []
    baseline_summaries: Dict[str, Any] = {}

    prev_kept_id: Optional[str] = None
    total_san_pass = 0

    for g in gens:
        gen_num = g.get("gen")
        entry_id = f"gen{gen_num}" if gen_num is not None else str(g.get("name", "unknown"))
        name = str(g.get("name") or entry_id)
        status = str(g.get("status") or "unknown")
        san_str = str(g.get("sanitizer_4tool") or "UNKNOWN")
        san_pass = san_str.upper().startswith("PASS")
        if san_pass:
            total_san_pass += 1

        ptxas = g.get("ptxas") or {}
        spills = ptxas.get("total_spill_bytes")
        metrics_10 = g.get("metrics_10shapes") or {}
        cold_speedups = [
            float(m["speedup_vs_v0_cold"])
            for m in metrics_10.values()
            if isinstance(m, dict) and m.get("speedup_vs_v0_cold") is not None
        ]
        gbps_vals = [
            float(m["gbps"])
            for m in metrics_10.values()
            if isinstance(m, dict) and m.get("gbps") is not None
        ]
        gm_vs_v0 = geometric_mean(cold_speedups)
        peak_gbs = max(gbps_vals) if gbps_vals else None
        roof_pct = (peak_gbs / roofline_gbs * 100.0) if (peak_gbs is not None and roofline_gbs > 0.0) else None

        full_30 = g.get("full_30shape_summary")
        pr738_gm: Optional[float] = None
        if isinstance(full_30, dict):
            all_block = full_30.get("all") or {}
            baseline_summaries[entry_id] = {
                b_name: {
                    mode: {
                        "geomean_speedup": m_obj.get("geomean_speedup"),
                        "min_speedup": m_obj.get("min_speedup"),
                        "max_speedup": m_obj.get("max_speedup"),
                        "n_shapes": m_obj.get("n_shapes"),
                    }
                    for mode, m_obj in b_obj.items()
                    if isinstance(m_obj, dict)
                }
                for b_name, b_obj in all_block.items()
                if isinstance(b_obj, dict)
            }
            pr738_cold = (all_block.get("pr738_nvfp4_triton") or {}).get("cold") or {}
            if pr738_cold.get("geomean_speedup") is not None:
                pr738_gm = float(pr738_cold["geomean_speedup"])

        is_rejected = "reject" in status.lower() or "fail" in status.lower()
        passed = san_pass and (spills in (None, 0)) and not is_rejected

        entries.append(
            LineageEntry(
                entry_id=entry_id,
                label=name,
                parent_id=prev_kept_id,
                generation=int(gen_num) if gen_num is not None else None,
                island="c02_sm120_cuda",
                status=status,
                passed=passed,
                primary_speedup=round(gm_vs_v0, 4) if gm_vs_v0 is not None else None,
                secondary_speedup=round(pr738_gm, 4) if pr738_gm is not None else None,
                peak_gbs=round(peak_gbs, 2) if peak_gbs is not None else None,
                roofline_pct=round(roof_pct, 2) if roof_pct is not None else None,
                sanitizer="PASS" if san_pass else san_str,
                ptxas_spills=int(spills) if spills is not None else None,
                hypothesis=str(g.get("diff_summary") or ""),
                extra={
                    "n_probe_shapes": len(metrics_10),
                    "has_full_30shape": bool(full_30),
                },
            )
        )
        if not is_rejected:
            prev_kept_id = entry_id

    audit = {
        "task": "c02_exl3_nvfp4",
        "total_candidates": len(entries),
        "all_required_passed": sum(1 for e in entries if e.passed),
        "sanitizer_passed": total_san_pass,
        "zero_spill_count": sum(1 for e in entries if e.ptxas_spills == 0),
    }
    return CampaignArchiveView(
        format="c02_evolution_json",
        source_path=str(path),
        task="c02_exl3_nvfp4",
        gpu=gpu,
        entries=entries,
        audit_stats=audit,
        baseline_summaries=baseline_summaries,
    )


def _load_c01_summary_json(path: Path, data: Dict[str, Any], *, task: Optional[str] = None) -> CampaignArchiveView:
    targets = data.get("targets") or {}
    entries: List[LineageEntry] = []
    for t_name, t_obj in targets.items():
        if task is not None and t_name != task:
            continue
        first_p = t_obj.get("first_passing_candidate") or {}
        if first_p:
            entries.append(
                LineageEntry(
                    entry_id=str(first_p.get("candidate_id", f"{t_name}_seed")),
                    label=f"{t_name}: first_passing",
                    parent_id=None,
                    generation=0,
                    island="seed",
                    status="first_passing",
                    passed=True,
                    primary_speedup=first_p.get("heldout_speedup_geomean"),
                    secondary_speedup=first_p.get("dev_speedup_geomean"),
                    peak_gbs=first_p.get("heldout_effective_gbs_max"),
                    roofline_pct=None,
                    sanitizer="PASS",
                    ptxas_spills=None,
                    hypothesis="First passing candidate",
                )
            )
        champ = t_obj.get("champion") or {}
        if champ:
            entries.append(
                LineageEntry(
                    entry_id=str(champ.get("candidate_id", f"{t_name}_champ")),
                    label=f"{t_name}: champion",
                    parent_id=first_p.get("candidate_id") if first_p else None,
                    generation=_infer_generation_from_id(str(champ.get("candidate_id", ""))),
                    island=str(champ.get("island", "champion")),
                    status="champion",
                    passed=True,
                    primary_speedup=champ.get("heldout_speedup_geomean"),
                    secondary_speedup=champ.get("dev_speedup_geomean"),
                    peak_gbs=champ.get("heldout_effective_gbs_max"),
                    roofline_pct=champ.get("heldout_roofline_pct_max"),
                    sanitizer="PASS",
                    ptxas_spills=0,
                    hypothesis=str(champ.get("hypothesis", "")),
                )
            )
    return CampaignArchiveView(
        format="c01_summary_json",
        source_path=str(path),
        task=task or "campaign_01",
        gpu=data.get("hardware") or {},
        entries=entries,
        audit_stats=data.get("aggregate_totals") or {},
    )


def load_campaign_archive(path: str | Path, *, task: Optional[str] = None) -> CampaignArchiveView:
    """Auto-detect and load Campaign 01 JSONL, Campaign 02 evolution_log.json, or C01 summary JSON."""
    p = Path(path)
    if p.is_dir():
        for cand_name in ("archive.jsonl", "evolution_log.json", "campaign_01_summary.json"):
            cand = p / cand_name
            if cand.is_file():
                p = cand
                break
    if not p.is_file():
        raise FileNotFoundError(f"Archive file not found: {p}")

    if p.suffix.lower() == ".jsonl":
        return _load_c01_jsonl(p, task=task)

    text = p.read_text(encoding="utf-8").strip()
    if not text:
        return CampaignArchiveView(
            format="empty",
            source_path=str(p),
            task=task or "unknown",
            gpu={},
            entries=[],
            audit_stats={"total_candidates": 0},
        )
    if text.startswith("{"):
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return _load_c01_jsonl(p, task=task)
        if "generations" in data and isinstance(data["generations"], list):
            return _load_c02_evolution_json(p, data)
        if "targets" in data and isinstance(data["targets"], dict):
            return _load_c01_summary_json(p, data, task=task)
    return _load_c01_jsonl(p, task=task)


def rank_candidates(
    view: CampaignArchiveView,
    *,
    metric: str = "primary_speedup",
    only_passed: bool = True,
    top_k: Optional[int] = None,
) -> List[LineageEntry]:
    """Rank archive entries descending by chosen metric."""
    pool = [e for e in view.entries if (e.passed or not only_passed)]

    def _key(e: LineageEntry) -> Tuple[int, float, float]:
        val = getattr(e, metric, None)
        if val is None:
            val = e.primary_speedup
        primary = float(val) if val is not None else -1.0
        sec = float(e.peak_gbs) if e.peak_gbs is not None else -1.0
        return (1 if e.passed else 0, primary, sec)

    ranked = sorted(pool, key=_key, reverse=True)
    if top_k is not None and top_k > 0:
        ranked = ranked[:top_k]
    return ranked


def build_attribution_ladder(
    view: CampaignArchiveView,
    *,
    target_id: Optional[str] = None,
) -> List[LineageEntry]:
    """Trace the Baseline -> Seed v0 -> Gen 1..N evolution attribution ladder."""
    if not view.entries:
        return []

    if view.format == "c02_evolution_json":
        if target_id is None:
            return list(view.entries)
        ladder: List[LineageEntry] = []
        for e in view.entries:
            ladder.append(e)
            if e.entry_id == target_id:
                break
        return ladder

    by_id = {e.entry_id: e for e in view.entries}
    if target_id is None:
        ranked = rank_candidates(view, only_passed=True, top_k=1)
        if not ranked:
            ranked = rank_candidates(view, only_passed=False, top_k=1)
        if not ranked:
            return []
        target_id = ranked[0].entry_id

    chain: List[LineageEntry] = []
    seen = set()
    cur: Optional[str] = target_id
    while cur and cur in by_id and cur not in seen:
        seen.add(cur)
        entry = by_id[cur]
        chain.append(entry)
        cur = entry.parent_id
    chain.reverse()
    return chain


def _fmt_num(val: Optional[float], suffix: str = "", digits: int = 3) -> str:
    if val is None:
        return "-"
    return f"{val:.{digits}f}{suffix}"


def _truncate(text: str, width: int) -> str:
    clean = " ".join(str(text or "").split())
    if len(clean) <= width:
        return clean
    return clean[: max(0, width - 3)] + "..."


def export_archive(
    view: CampaignArchiveView,
    *,
    mode: str = "inspect",
    fmt: str = "table",
    metric: str = "primary_speedup",
    only_passed: bool = False,
    top_k: Optional[int] = None,
    target_id: Optional[str] = None,
) -> str:
    """Render an inspect, rank, or ladder view as ASCII table, Markdown, JSON, or CSV."""
    if mode == "rank":
        rows = rank_candidates(view, metric=metric, only_passed=only_passed, top_k=top_k)
    elif mode == "ladder":
        rows = build_attribution_ladder(view, target_id=target_id)
    else:
        rows = list(view.entries)
        if only_passed:
            rows = [r for r in rows if r.passed]
        if top_k is not None and top_k > 0:
            rows = rows[:top_k]

    if fmt == "json":
        payload = {
            "format": view.format,
            "source_path": view.source_path,
            "task": view.task,
            "mode": mode,
            "gpu": view.gpu,
            "audit_stats": view.audit_stats,
            "baseline_summaries": view.baseline_summaries,
            "entries": [r.to_dict() for r in rows],
        }
        return json.dumps(payload, indent=2, sort_keys=True)

    headers = [
        "id",
        "gen",
        "status",
        "speedup",
        "peak_gbs",
        "roofline",
        "sanitizer",
        "spills",
        "hypothesis",
    ]
    table_rows = [
        [
            r.entry_id,
            str(r.generation) if r.generation is not None else "-",
            r.status,
            _fmt_num(r.primary_speedup, "x", 3),
            _fmt_num(r.peak_gbs, "", 1),
            _fmt_num(r.roofline_pct, "%", 1),
            _truncate(r.sanitizer, 28) if fmt in ("table", "markdown") else r.sanitizer,
            str(r.ptxas_spills) if r.ptxas_spills is not None else "-",
            _truncate(r.hypothesis, 72) if fmt in ("table", "markdown") else r.hypothesis,
        ]
        for r in rows
    ]

    if fmt == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(headers)
        for row in table_rows:
            writer.writerow(row)
        return buf.getvalue().rstrip("\n")

    if fmt == "markdown":
        lines = [
            f"### KernelLab Archive ({view.task} | {view.format} | mode={mode})",
            "",
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for row in table_rows:
            escaped = [cell.replace("|", "/") for cell in row]
            lines.append("| " + " | ".join(escaped) + " |")
        return "\n".join(lines)

    # Default: pure-ASCII aligned table
    widths = [len(h) for h in headers]
    for row in table_rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def _fmt_row(vals: Sequence[str]) -> str:
        return " | ".join(v.ljust(widths[i]) for i, v in enumerate(vals))

    sep = "-+-".join("-" * w for w in widths)
    lines = [
        f"KernelLab Archive: {view.source_path} (format={view.format}, task={view.task}, mode={mode}, rows={len(rows)})",
        _fmt_row(headers),
        sep,
    ]
    for row in table_rows:
        lines.append(_fmt_row(row))
    return "\n".join(lines)
