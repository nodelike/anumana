"""Statistical analysis, L2/HBM regime classification, VRAM leak audit, and ptxas/SASS spill gates.

All core functions are pure Python stdlib so they run identically on CPU (tests,
offline audit, CI) and CUDA hosts without requiring PyTorch at import time.
"""

from __future__ import annotations

import gc
import math
import random
import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple


# Two-tailed 95% Student-t critical values (alpha = 0.05) for df = 1..30, plus checkpoints.
_T95_TABLE: Dict[int, float] = {
    1: 12.706205,
    2: 4.302653,
    3: 3.182446,
    4: 2.776445,
    5: 2.570582,
    6: 2.446912,
    7: 2.364624,
    8: 2.306004,
    9: 2.262157,
    10: 2.228139,
    11: 2.200985,
    12: 2.178813,
    13: 2.160369,
    14: 2.144787,
    15: 2.131450,
    16: 2.119905,
    17: 2.109816,
    18: 2.100922,
    19: 2.093024,
    20: 2.085963,
    21: 2.079614,
    22: 2.073873,
    23: 2.068658,
    24: 2.063899,
    25: 2.059539,
    26: 2.055529,
    27: 2.051831,
    28: 2.048407,
    29: 2.045230,
    30: 2.042272,
    40: 2.021075,
    60: 2.000298,
    120: 1.979930,
}

# Default Blackwell RTX PRO 6000 (sm_120) L2 cache capacity in MiB.
DEFAULT_L2_CACHE_MIB = 96.0


def t_critical_95(df: int) -> float:
    """Return two-tailed 95% Student-t critical value for degrees of freedom df >= 1."""
    if df <= 0:
        return 0.0
    if df in _T95_TABLE:
        return _T95_TABLE[df]
    if df > 120:
        return 1.959964
    keys = sorted(_T95_TABLE.keys())
    for i in range(len(keys) - 1):
        lo_k, hi_k = keys[i], keys[i + 1]
        if lo_k < df < hi_k:
            # Linear interpolation in 1/df is accurate to < 1e-4 for df in (30, 120).
            w = (1.0 / df - 1.0 / lo_k) / (1.0 / hi_k - 1.0 / lo_k)
            return _T95_TABLE[lo_k] + w * (_T95_TABLE[hi_k] - _T95_TABLE[lo_k])
    return 1.959964


def percentile_linear(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (q in [0.0, 1.0]) matching numpy percentile."""
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("Cannot compute percentile of an empty sequence.")
    if n == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, float(q))) * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))


def bootstrap_ci95_median(
    samples: Sequence[float],
    *,
    n_resamples: int = 2000,
    seed: int = 0,
) -> Tuple[float, float]:
    """Deterministic percentile 95% bootstrap confidence interval for the median."""
    vals = [float(x) for x in samples if math.isfinite(float(x))]
    n = len(vals)
    if n == 0:
        raise ValueError("Cannot compute bootstrap CI of empty samples.")
    if n == 1:
        return (vals[0], vals[0])
    rng = random.Random(seed)
    resamples = max(100, int(n_resamples))
    meds: List[float] = []
    for _ in range(resamples):
        draw = [vals[rng.randrange(n)] for _ in range(n)]
        draw.sort()
        meds.append(percentile_linear(draw, 0.5))
    meds.sort()
    return (percentile_linear(meds, 0.025), percentile_linear(meds, 0.975))


def summarize_trials(
    samples: Sequence[float],
    *,
    unit: str = "ms",
    n_bootstrap: int = 2000,
    seed: int = 0,
) -> Dict[str, Any]:
    """Compute robust repeated-trial timing statistics including 95% t and bootstrap CIs."""
    vals = sorted(float(x) for x in samples if math.isfinite(float(x)))
    n = len(vals)
    if n == 0:
        raise ValueError("No finite trial samples provided.")

    mean_v = sum(vals) / n
    median_v = percentile_linear(vals, 0.5)
    p10 = percentile_linear(vals, 0.10)
    p25 = percentile_linear(vals, 0.25)
    p75 = percentile_linear(vals, 0.75)
    p90 = percentile_linear(vals, 0.90)
    iqr_v = p75 - p25

    if n >= 2:
        var_v = sum((x - mean_v) ** 2 for x in vals) / (n - 1)
        std_v = math.sqrt(var_v)
        half_t = t_critical_95(n - 1) * (std_v / math.sqrt(n))
        ci_t = (mean_v - half_t, mean_v + half_t)
    else:
        std_v = 0.0
        ci_t = (mean_v, mean_v)

    ci_boot = bootstrap_ci95_median(vals, n_resamples=n_bootstrap, seed=seed)
    return {
        "n_trials": n,
        "unit": unit,
        "median": round(median_v, 6),
        "mean": round(mean_v, 6),
        "std": round(std_v, 6),
        "iqr": round(iqr_v, 6),
        "min": round(vals[0], 6),
        "max": round(vals[-1], 6),
        "p10": round(p10, 6),
        "p25": round(p25, 6),
        "p75": round(p75, 6),
        "p90": round(p90, 6),
        "ci95_t": [round(ci_t[0], 6), round(ci_t[1], 6)],
        "ci95_bootstrap": [round(ci_boot[0], 6), round(ci_boot[1], 6)],
    }


def classify_memory_regime(
    working_set_bytes: int,
    *,
    l2_cache_mib: float = DEFAULT_L2_CACHE_MIB,
    l2_fit_ratio: float = 0.75,
) -> Dict[str, Any]:
    """Classify a benchmark shape as L2-resident vs HBM-streaming.

    Shapes whose working set fits within l2_fit_ratio * l2_cache_mib can stay
    partially or wholly resident in L2 across tight loops (e.g. CUDA Graph
    replays without an intervening L2 flush) and must be reported separately
    from HBM-streaming shapes.
    """
    ws_bytes = max(0, int(working_set_bytes))
    ws_mib = ws_bytes / (1024.0 * 1024.0)
    threshold_mib = float(l2_cache_mib) * float(l2_fit_ratio)
    regime = "l2_resident" if ws_mib <= threshold_mib else "hbm_streaming"
    return {
        "working_set_bytes": ws_bytes,
        "working_set_mib": round(ws_mib, 3),
        "l2_cache_mib": round(float(l2_cache_mib), 2),
        "l2_threshold_mib": round(threshold_mib, 2),
        "regime": regime,
    }


def geometric_mean(values: Sequence[float]) -> Optional[float]:
    """Compute geometric mean of strictly positive finite floats."""
    pos = [float(v) for v in values if math.isfinite(float(v)) and float(v) > 0.0]
    if not pos:
        return None
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def _aggregate_speedup_subset(items: Sequence[Tuple[str, float]]) -> Dict[str, Any]:
    if not items:
        return {
            "n_shapes": 0,
            "geomean_speedup": None,
            "min_speedup": None,
            "min_shape": None,
            "max_speedup": None,
            "max_shape": None,
            "regressions_lt_1x": [],
        }
    gm = geometric_mean([v for _, v in items])
    min_item = min(items, key=lambda kv: kv[1])
    max_item = max(items, key=lambda kv: kv[1])
    regs = [{"shape": name, "speedup": round(val, 4)} for name, val in items if val < 1.0]
    return {
        "n_shapes": len(items),
        "geomean_speedup": round(gm, 4) if gm is not None else None,
        "min_speedup": round(min_item[1], 4),
        "min_shape": min_item[0],
        "max_speedup": round(max_item[1], 4),
        "max_shape": max_item[0],
        "regressions_lt_1x": regs,
    }


def summarize_shape_speedups(
    per_shape: Dict[str, Dict[str, Any]],
    *,
    l2_cache_mib: float = DEFAULT_L2_CACHE_MIB,
    l2_fit_ratio: float = 0.75,
) -> Dict[str, Any]:
    """Aggregate geomean + min/max speedups overall and split by L2-resident vs HBM-streaming."""
    all_items: List[Tuple[str, float]] = []
    l2_items: List[Tuple[str, float]] = []
    hbm_items: List[Tuple[str, float]] = []
    regime_counts = {"l2_resident": 0, "hbm_streaming": 0, "unknown": 0}

    for name, metrics in per_shape.items():
        regime = metrics.get("memory_regime")
        if regime is None and metrics.get("bytes_moved") is not None:
            regime = classify_memory_regime(
                int(metrics["bytes_moved"]),
                l2_cache_mib=l2_cache_mib,
                l2_fit_ratio=l2_fit_ratio,
            )["regime"]
        if regime in ("l2_resident", "hbm_streaming"):
            regime_counts[regime] += 1
        else:
            regime_counts["unknown"] += 1

        sp = metrics.get("speedup_vs_baseline")
        if sp is None:
            continue
        sp_f = float(sp)
        if not math.isfinite(sp_f) or sp_f <= 0.0:
            continue
        all_items.append((name, sp_f))
        if regime == "l2_resident":
            l2_items.append((name, sp_f))
        elif regime == "hbm_streaming":
            hbm_items.append((name, sp_f))

    return {
        "all": _aggregate_speedup_subset(all_items),
        "l2_resident": _aggregate_speedup_subset(l2_items),
        "hbm_streaming": _aggregate_speedup_subset(hbm_items),
        "regime_counts": regime_counts,
        "l2_cache_mib": round(float(l2_cache_mib), 2),
        "l2_fit_ratio": round(float(l2_fit_ratio), 3),
    }


def audit_vram_records(
    records: Sequence[Dict[str, Any]],
    *,
    max_leak_mib: float = 1.0,
) -> Dict[str, Any]:
    """Audit zero-leak VRAM invariants across mode or shape benchmark records."""
    checked = 0
    leaks: List[Dict[str, Any]] = []
    max_live_before = 0.0
    max_peak = 0.0
    prev_live: Optional[float] = None

    for rec in records:
        label = str(rec.get("label") or rec.get("name") or rec.get("mode") or f"entry_{checked}")
        live_before = rec.get("live_before_mib")
        peak = rec.get("peak_mib")
        live_after = rec.get("live_after_mib")
        if live_before is None and peak is None:
            continue
        checked += 1
        lb = float(live_before) if live_before is not None else 0.0
        pk = float(peak) if peak is not None else 0.0
        max_live_before = max(max_live_before, lb)
        max_peak = max(max_peak, pk)

        if live_after is not None:
            delta = float(live_after) - lb
            if delta > max_leak_mib:
                leaks.append(
                    {
                        "label": label,
                        "kind": "intra_mode_retention",
                        "live_before_mib": round(lb, 3),
                        "live_after_mib": round(float(live_after), 3),
                        "delta_mib": round(delta, 3),
                    }
                )
        if prev_live is not None and (lb - prev_live) > max_leak_mib:
            leaks.append(
                {
                    "label": label,
                    "kind": "cross_mode_carryover",
                    "prev_live_before_mib": round(prev_live, 3),
                    "live_before_mib": round(lb, 3),
                    "delta_mib": round(lb - prev_live, 3),
                }
            )
        prev_live = lb

    return {
        "checked_entries": checked,
        "zero_leak_passed": len(leaks) == 0,
        "max_leak_tol_mib": float(max_leak_mib),
        "max_live_before_mib": round(max_live_before, 3),
        "max_peak_mib": round(max_peak, 3),
        "leaks": leaks,
    }


def measure_vram_isolated(
    fn: Callable[[], Any],
    *,
    device: Any = None,
    leak_tol_mib: float = 1.0,
) -> Tuple[Any, Dict[str, Any]]:
    """Run fn() in an isolated VRAM scope recording live_before_mib, peak_mib, and live_after_mib."""
    try:
        import torch  # type: ignore
    except Exception:
        result = fn()
        return result, {
            "backend": "cpu",
            "live_before_mib": 0.0,
            "peak_mib": 0.0,
            "live_after_mib": 0.0,
            "delta_mib": 0.0,
            "zero_leak_passed": True,
        }

    if not torch.cuda.is_available():
        result = fn()
        return result, {
            "backend": "cpu",
            "live_before_mib": 0.0,
            "peak_mib": 0.0,
            "live_after_mib": 0.0,
            "delta_mib": 0.0,
            "zero_leak_passed": True,
        }

    dev = device if device is not None else torch.cuda.current_device()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    live_before = torch.cuda.memory_allocated(dev) / (1024.0 * 1024.0)

    result = fn()

    torch.cuda.synchronize(dev)
    peak = torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(dev)
    live_after = torch.cuda.memory_allocated(dev) / (1024.0 * 1024.0)
    delta = live_after - live_before
    return result, {
        "backend": "cuda",
        "live_before_mib": round(live_before, 3),
        "peak_mib": round(peak, 3),
        "live_after_mib": round(live_after, 3),
        "delta_mib": round(delta, 3),
        "zero_leak_passed": delta <= leak_tol_mib,
    }


def parse_ptxas_log(log_text: str) -> Dict[str, Any]:
    """Parse single-kernel or multi-kernel ptxas -v output into structured register/spill records."""
    kernels: List[Dict[str, Any]] = []
    cur: Optional[Dict[str, Any]] = None

    re_compiling = re.compile(r"Compiling entry function\s+'([^']+)'\s+for\s+'([^']+)'")
    re_func_props = re.compile(r"Function properties for\s+(\S+)")
    re_spills = re.compile(
        r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads"
    )
    re_regs = re.compile(r"Used\s+(\d+)\s+registers")
    re_barriers = re.compile(r"used\s+(\d+)\s+barriers")
    re_smem = re.compile(r"(\d+)\s+bytes\s+smem")

    for raw_line in (log_text or "").splitlines():
        line = raw_line.strip()
        m_comp = re_compiling.search(line)
        if m_comp:
            cur = {
                "kernel": m_comp.group(1),
                "arch": m_comp.group(2),
                "stack_frame_bytes": 0,
                "spill_store_bytes": 0,
                "spill_load_bytes": 0,
                "regs": None,
                "barriers": None,
                "smem_bytes": 0,
            }
            kernels.append(cur)
            continue

        m_fp = re_func_props.search(line)
        if m_fp:
            name = m_fp.group(1)
            if cur is None or cur.get("kernel") != name:
                cur = {
                    "kernel": name,
                    "arch": None,
                    "stack_frame_bytes": 0,
                    "spill_store_bytes": 0,
                    "spill_load_bytes": 0,
                    "regs": None,
                    "barriers": None,
                    "smem_bytes": 0,
                }
                kernels.append(cur)
            continue

        m_sp = re_spills.search(line)
        if m_sp:
            if cur is None:
                cur = {
                    "kernel": "unknown",
                    "arch": None,
                    "stack_frame_bytes": 0,
                    "spill_store_bytes": 0,
                    "spill_load_bytes": 0,
                    "regs": None,
                    "barriers": None,
                    "smem_bytes": 0,
                }
                kernels.append(cur)
            cur["stack_frame_bytes"] = int(m_sp.group(1))
            cur["spill_store_bytes"] = int(m_sp.group(2))
            cur["spill_load_bytes"] = int(m_sp.group(3))
            continue

        m_r = re_regs.search(line)
        if m_r:
            if cur is None:
                cur = {
                    "kernel": "unknown",
                    "arch": None,
                    "stack_frame_bytes": 0,
                    "spill_store_bytes": 0,
                    "spill_load_bytes": 0,
                    "regs": None,
                    "barriers": None,
                    "smem_bytes": 0,
                }
                kernels.append(cur)
            cur["regs"] = int(m_r.group(1))
            m_b = re_barriers.search(line)
            if m_b:
                cur["barriers"] = int(m_b.group(1))
            m_s = re_smem.search(line)
            if m_s:
                cur["smem_bytes"] = int(m_s.group(1))

    total_spill_store = sum(k["spill_store_bytes"] for k in kernels)
    total_spill_load = sum(k["spill_load_bytes"] for k in kernels)
    total_stack = sum(k["stack_frame_bytes"] for k in kernels)
    regs_vals = [k["regs"] for k in kernels if k["regs"] is not None]
    smem_vals = [k["smem_bytes"] for k in kernels]

    return {
        "n_kernels": len(kernels),
        "total_stack_frame_bytes": total_stack,
        "total_spill_store_bytes": total_spill_store,
        "total_spill_load_bytes": total_spill_load,
        "total_spill_bytes": total_spill_store + total_spill_load,
        "max_regs": max(regs_vals) if regs_vals else None,
        "max_smem_bytes": max(smem_vals) if smem_vals else 0,
        "kernels": kernels,
    }


def parse_sass_spills(sass_text: str) -> Dict[str, Any]:
    """Count SASS local-memory spill opcodes (STL/LDL) in cuobjdump --dump-sass output."""
    stl_count = 0
    ldl_count = 0
    for line in (sass_text or "").splitlines():
        if re.search(r"\bSTL(\.[A-Z0-9]+)*\b", line):
            stl_count += 1
        if re.search(r"\bLDL(\.[A-Z0-9]+)*\b", line):
            ldl_count += 1
    return {
        "stl_instructions": stl_count,
        "ldl_instructions": ldl_count,
        "total_local_mem_ops": stl_count + ldl_count,
    }


def check_register_spill_gate(
    *,
    ptxas_text: Optional[str] = None,
    sass_text: Optional[str] = None,
    max_spill_bytes: int = 0,
    max_regs: Optional[int] = None,
) -> Dict[str, Any]:
    """Enforce zero-spill (or bounded-spill) ptxas and SASS register gate."""
    violations: List[str] = []
    ptxas_summary = parse_ptxas_log(ptxas_text) if ptxas_text is not None else None
    sass_summary = parse_sass_spills(sass_text) if sass_text is not None else None

    if ptxas_summary is not None:
        if ptxas_summary["total_spill_bytes"] > max_spill_bytes:
            violations.append(
                f"ptxas spill bytes {ptxas_summary['total_spill_bytes']} > max {max_spill_bytes}"
            )
        if max_regs is not None and ptxas_summary["max_regs"] is not None:
            if ptxas_summary["max_regs"] > max_regs:
                violations.append(
                    f"ptxas max_regs {ptxas_summary['max_regs']} > max_regs {max_regs}"
                )

    if sass_summary is not None and max_spill_bytes == 0:
        if sass_summary["total_local_mem_ops"] > 0:
            violations.append(
                f"SASS local-memory ops (STL={sass_summary['stl_instructions']}, "
                f"LDL={sass_summary['ldl_instructions']}) detected under zero-spill gate"
            )

    return {
        "passed": len(violations) == 0,
        "max_spill_bytes": int(max_spill_bytes),
        "max_regs": max_regs,
        "ptxas": ptxas_summary,
        "sass": sass_summary,
        "violations": violations,
    }


def check_fp64_parity(
    candidate: Sequence[float],
    reference: Sequence[float],
    *,
    max_abs_tol: float = 5e-3,
    max_rel_tol: float = 5e-2,
    min_cos_sim: float = 0.999,
) -> Dict[str, Any]:
    """Compute exact FP64 reference parity metrics on flattened numeric sequences."""
    a = [float(x) for x in candidate]
    b = [float(x) for x in reference]
    if len(a) != len(b):
        raise ValueError(f"Length mismatch: candidate={len(a)} vs reference={len(b)}")
    if not a:
        return {
            "passed": True,
            "n_elements": 0,
            "max_abs_err": 0.0,
            "max_rel_err": 0.0,
            "rmse": 0.0,
            "cos_sim": 1.0,
            "nans": 0,
            "infs": 0,
        }

    nans = sum(1 for x in a if math.isnan(x))
    infs = sum(1 for x in a if math.isinf(x))
    if nans > 0 or infs > 0:
        return {
            "passed": False,
            "n_elements": len(a),
            "max_abs_err": float("inf"),
            "max_rel_err": float("inf"),
            "rmse": float("inf"),
            "cos_sim": 0.0,
            "nans": nans,
            "infs": infs,
        }

    max_abs = 0.0
    max_rel = 0.0
    sq_err = 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        diff = abs(x - y)
        if diff > max_abs:
            max_abs = diff
        rel = diff / max(abs(y), 1e-6)
        if rel > max_rel:
            max_rel = rel
        sq_err += diff * diff
        dot += x * y
        na += x * x
        nb += y * y

    rmse = math.sqrt(sq_err / len(a))
    cos = 1.0 if (na == 0.0 and nb == 0.0) else (dot / (math.sqrt(na) * math.sqrt(nb)) if (na > 0.0 and nb > 0.0) else 0.0)
    passed = (max_abs <= max_abs_tol) and (max_rel <= max_rel_tol) and (cos >= min_cos_sim)
    return {
        "passed": passed,
        "n_elements": len(a),
        "max_abs_err": max_abs,
        "max_rel_err": max_rel,
        "rmse": rmse,
        "cos_sim": cos,
        "nans": 0,
        "infs": 0,
    }
