#!/usr/bin/env python3
"""
Campaign 02: 4-Baseline Head-to-Head GPU Benchmark Harness (Rule #120 Compliant).

Benchmarks ALL 4 baselines + our fused SM120 CUDA NVFP4 kernels on 1x RTX PRO 6000 (sm_120):
  1. pr738_nvfp4_triton   : PR #738 dequant-to-FP16 + Triton FP16 decode (EXL3_NVFP4_FUSED=0)
  2. exl3_quant_q4        : ExLlamaV3 master CacheLayer_quant Q4 (k_bits=4, v_bits=4) online Triton
  3. exl3_fp16            : ExLlamaV3 master CacheLayer_fp16 Triton paged decode
  4. flashinfer_xqa_nvfp4 : FlashInfer XQA NVFP4 (CACHE_ELEM_ENUM=3, E4M3 scales) external reference
  5. sm120_fused_nvfp4    : Our Fused SM120 CUDA NVFP4 (EXL3_NVFP4_FUSED=1) dense & QSA sparse

Symmetric evaluation (zero wrapper asymmetry):
  - Pure decode (`baselines`): kv_append_len=0, preallocated output buffers, direct kernel calls
    across sm120_fused_nvfp4, pr738_nvfp4_triton, exl3_quant_q4, exl3_fp16, and flashinfer_xqa_nvfp4.
  - Full wrapper (`wrapper_baselines`): identical ExLlamaV3 attn_dispatch / QSA KV-append+attend
    wrapper for ALL ExLlamaV3 baselines (including sm120_fused_nvfp4 via attn_dispatch + update_kv_direct).
  - Measures BOTH L2-flushed cold latency (256 MiB flush) and warm CUDA Graph replay latency.
  - Explicitly flags shapes with KV footprint <= 128 MB (`l2_resident_in_graph: true`) so warm
    L2-resident graph runs are never misreported as HBM streaming bandwidth.
"""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import math
import os
import statistics
import sys
import time
from types import SimpleNamespace
from typing import Any, Callable

import torch

PAGE_SIZE = 256
L2_RESIDENT_THRESHOLD_BYTES = 128 * 1024 * 1024  # 128 MiB (Blackwell L2 is 96-128 MiB)


def measure_hbm_roofline_gbps(device: torch.device, size_mb: int = 512, iters: int = 40) -> float:
    """Measure live achievable HBM streaming bandwidth via large contiguous copy (read + write)."""
    n_elems = (size_mb * 1024 * 1024) // 4
    src = torch.empty((n_elems,), dtype=torch.float32, device=device)
    dst = torch.empty((n_elems,), dtype=torch.float32, device=device)
    src.fill_(1.0)
    for _ in range(5):
        dst.copy_(src)
    torch.cuda.synchronize(device)

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        dst.copy_(src)
        ends[i].record()
    torch.cuda.synchronize(device)
    times_ms = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    med_s = statistics.median(times_ms) * 1e-3
    # Read src + write dst = 2 * nbytes
    gbps = (2.0 * n_elems * 4.0) / (med_s * 1e9)
    del src, dst
    torch.cuda.empty_cache()
    return gbps


def _summarize_trials(trial_medians: list[float]) -> dict[str, Any]:
    """Compute robust trial-level statistics including 95% confidence interval (t-critical)."""
    n = len(trial_medians)
    s = sorted(trial_medians)
    med = float(statistics.median(s))
    mean = float(statistics.mean(s))
    std = float(statistics.stdev(s)) if n >= 2 else 0.0
    if n >= 4:
        qs = statistics.quantiles(s, n=4)
        iqr = float(qs[2] - qs[0])
    else:
        iqr = float(s[-1] - s[0]) if n >= 2 else 0.0
    # Student-t 95% critical values for df = n - 1
    t_crit_map = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}
    t_crit = t_crit_map.get(n - 1, 1.96) if n >= 2 else 0.0
    half_ci = t_crit * (std / math.sqrt(n)) if n >= 2 else 0.0
    return {
        "n_trials": n,
        "median_us": round(med, 3),
        "mean_us": round(mean, 3),
        "std_us": round(std, 3),
        "iqr_us": round(iqr, 3),
        "ci95_low_us": round(max(0.0, mean - half_ci), 3),
        "ci95_high_us": round(mean + half_ci, 3),
        "trial_medians_us": [round(x, 3) for x in trial_medians],
    }


def time_fn_l2_cold(
    fn: Callable[[], Any],
    device: torch.device,
    l2_flush_buf: torch.Tensor,
    warmup: int = 5,
    iters: int = 25,
    trials: int = 5,
) -> tuple[dict[str, Any], float]:
    """Return (stats_dict, peak_alloc_mib) across independent L2-flushed cold trials."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)

    torch.cuda.reset_peak_memory_stats(device)
    trial_medians: list[float] = []
    for _ in range(max(1, trials)):
        times_us: list[float] = []
        for _ in range(iters):
            l2_flush_buf.zero_()
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            fn()
            ev1.record()
            ev1.synchronize()
            times_us.append(ev0.elapsed_time(ev1) * 1000.0)
        trial_medians.append(float(statistics.median(times_us)))

    peak_mib = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    stats = _summarize_trials(trial_medians)
    stats["iters_per_trial"] = iters
    return stats, peak_mib


def time_fn_cuda_graph(
    fn: Callable[[], Any],
    device: torch.device,
    warmup: int = 5,
    iters: int = 50,
    trials: int = 10,
) -> dict[str, Any] | None:
    """Capture fn into a CUDA Graph and measure warm replay across independent trials."""
    try:
        s = torch.cuda.Stream(device=device)
        s.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(s):
            for _ in range(warmup):
                fn()
        torch.cuda.current_stream(device).wait_stream(s)
        torch.cuda.synchronize(device)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        torch.cuda.synchronize(device)

        for _ in range(5):
            g.replay()
        torch.cuda.synchronize(device)

        trial_medians: list[float] = []
        for _ in range(max(1, trials)):
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(iters):
                g.replay()
            ev1.record()
            ev1.synchronize()
            trial_medians.append((ev0.elapsed_time(ev1) * 1000.0) / iters)

        stats = _summarize_trials(trial_medians)
        stats["iters_per_trial"] = iters
        return stats
    except Exception:
        return None


def probe_flashinfer_xqa() -> dict[str, Any]:
    """Probe installed FlashInfer version and XQA NVFP4 decode capability."""
    info: dict[str, Any] = {
        "installed": False,
        "version": None,
        "xqa_callable": None,
        "notes": "",
    }
    try:
        fi = importlib.import_module("flashinfer")
        info["installed"] = True
        info["version"] = getattr(fi, "__version__", "unknown")
        if hasattr(fi, "xqa") and hasattr(fi.xqa, "xqa"):
            info["xqa_callable"] = "flashinfer.xqa.xqa"
        elif hasattr(fi, "xqa"):
            info["xqa_callable"] = "flashinfer.xqa"
        elif hasattr(fi, "decode") and hasattr(fi.decode, "BatchDecodeWithPagedKVCacheWrapper"):
            info["xqa_callable"] = "flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper"
        else:
            info["notes"] = "flashinfer installed but no xqa or decode wrapper found"
    except ImportError:
        info["notes"] = "flashinfer not installed (pass --install-flashinfer in setup_colab_g4.sh)"
    return info


def _reset_cuda_between_modes(device: torch.device) -> float:
    """Drop unreachable Python refs, clear CUDA cache, sync, reset peak stats, and return live MiB."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    return torch.cuda.memory_allocated(device) / (1024.0 * 1024.0)


def bench_flashinfer_xqa_nvfp4_shape(
    fi_info: dict[str, Any],
    bsz: int,
    sl: int,
    n_qh: int,
    n_kvh: int,
    hd: int,
    device: torch.device,
    l2_flush_buf: torch.Tensor,
    iters: int,
    cold_trials: int = 5,
    graph_trials: int = 10,
    graph_iters: int = 50,
    cold_warmup: int = 3,
    graph_warmup: int = 3,
) -> dict[str, Any]:
    """
    Run FlashInfer XQA NVFP4 (CACHE_ELEM_ENUM=3, E4M3 block-16 scales) external roofline reference
    on matching (bsz, sl, n_qh, n_kvh, hd). Returns status dict gracefully if unavailable/unsupported.
    """
    if not fi_info["installed"]:
        return {"status": "unavailable", "reason": fi_info["notes"]}

    live_before_mib = _reset_cuda_between_modes(device)
    try:
        import flashinfer

        xqa_fn = getattr(flashinfer, "xqa", None)
        if xqa_fn is None or not callable(xqa_fn):
            fi_xqa_mod = getattr(flashinfer, "xqa", None)
            xqa_fn = getattr(fi_xqa_mod, "xqa", None) if fi_xqa_mod is not None else None
        if xqa_fn is None or not callable(xqa_fn):
            return {
                "status": "unsupported",
                "reason": f"flashinfer {fi_info['version']} lacks callable flashinfer.xqa",
                "live_before_mib": round(live_before_mib, 2),
            }

        # FlashInfer XQA NVFP4 (CACHE_ELEM_ENUM=3) supports page_size in {16, 32, 64, 128}
        # with packed uint8 E2M1 [num_pages, page_size, n_kvh, hd//2] and E4M3FN uint8
        # scales [num_pages, page_size, n_kvh, hd//16] (kv_layout="NHD").
        fi_page_size = 128
        pages_per_seq = (sl + fi_page_size - 1) // fi_page_size
        num_pages = bsz * pages_per_seq

        q = torch.randn((bsz, 1, n_qh, hd), dtype=torch.float16, device=device)
        out = torch.empty_like(q)
        k_cache = torch.randint(0, 256, (num_pages, fi_page_size, n_kvh, hd // 2), dtype=torch.uint8, device=device)
        v_cache = torch.randint(0, 256, (num_pages, fi_page_size, n_kvh, hd // 2), dtype=torch.uint8, device=device)
        k_sf_cache = torch.full((num_pages, fi_page_size, n_kvh, hd // 16), 0x38, dtype=torch.uint8, device=device)
        v_sf_cache = torch.full((num_pages, fi_page_size, n_kvh, hd // 16), 0x38, dtype=torch.uint8, device=device)
        block_tables = torch.arange(num_pages, dtype=torch.int32, device=device).view(bsz, pages_per_seq).contiguous()
        seq_lens = torch.full((bsz, 1), sl, dtype=torch.uint32, device=device)
        workspace = torch.zeros((128 * 1024 * 1024,), dtype=torch.uint8, device=device)
        semaphores = torch.zeros((16384,), dtype=torch.uint32, device=device)

        def _run():
            xqa_fn(
                q,
                k_cache,
                v_cache,
                block_tables,
                seq_lens,
                out,
                workspace,
                semaphores,
                num_kv_heads=n_kvh,
                page_size=fi_page_size,
                kv_layout="NHD",
                k_sf_cache=k_sf_cache,
                v_sf_cache=v_sf_cache,
            )

        cold_stats, peak_mib = time_fn_l2_cold(
            _run, device, l2_flush_buf, warmup=cold_warmup, iters=iters, trials=cold_trials
        )
        graph_stats = (
            time_fn_cuda_graph(_run, device, warmup=graph_warmup, iters=graph_iters, trials=graph_trials)
            if graph_trials > 0
            else None
        )
        del _run, q, out, k_cache, v_cache, k_sf_cache, v_sf_cache, block_tables, seq_lens, workspace, semaphores
        return {
            "status": "ok",
            "flashinfer_version": fi_info["version"],
            "fi_page_size": fi_page_size,
            "cold_stats": cold_stats,
            "graph_stats": graph_stats,
            "peak_mib": peak_mib,
            "live_before_mib": round(live_before_mib, 2),
        }
    except torch.cuda.OutOfMemoryError:
        return {
            "status": "oom",
            "flashinfer_version": fi_info["version"],
            "live_before_mib": round(live_before_mib, 2),
        }
    except Exception as exc:
        return {
            "status": "unsupported",
            "flashinfer_version": fi_info["version"],
            "reason": f"{type(exc).__name__}: {exc}",
            "live_before_mib": round(live_before_mib, 2),
        }


def nvfp4_kv_bytes(bsz: int, n_tokens: int, n_kvh: int, hd: int) -> float:
    # K + V: (hd/2 packed nibbles + hd/16 E4M3 scales) bytes per KV head per token
    return float(bsz * n_tokens * 2 * n_kvh * (hd // 2 + hd // 16))


def q4_kv_bytes(bsz: int, n_tokens: int, n_kvh: int, hd: int) -> float:
    # ExLlamaV3 CacheLayer_quant Q4: 4-bit packed + 1 fp16 scale per 32 elems
    return float(bsz * n_tokens * 2 * n_kvh * (hd // 2 + (hd // 32) * 2))


def fp16_kv_bytes(bsz: int, n_tokens: int, n_kvh: int, hd: int) -> float:
    return float(bsz * n_tokens * 2 * n_kvh * hd * 2)


def make_dummy_attn(n_qh: int, n_kvh: int, hd: int) -> SimpleNamespace:
    return SimpleNamespace(
        num_q_heads=n_qh,
        num_kv_heads=n_kvh,
        head_dim=hd,
        sm_scale=1.0 / math.sqrt(hd),
    )


def populate_cache_layer(layer: Any, bsz: int, sl: int, bt: torch.Tensor, device: torch.device) -> None:
    """Fill any ExLlamaV3 cache layer with synthetic non-zero tokens in bounded chunks."""
    chunk = 2048
    n_kvh = layer.shape[2]
    hd = layer.shape[3]
    g = torch.Generator(device="cpu").manual_seed(12345)
    k_chunk = (torch.randn((bsz, chunk, n_kvh, hd), generator=g) * 0.5).half().to(device)
    v_chunk = (torch.randn((bsz, chunk, n_kvh, hd), generator=g) * 0.5).half().to(device)
    pos = 0
    while pos < sl:
        c = min(chunk, sl - pos)
        sl_t = torch.full((bsz,), pos, dtype=torch.int32, device=device)
        layer.update_kv_direct(sl_t, bt, k_chunk[:, :c].contiguous(), v_chunk[:, :c].contiguous(), c)
        pos += c
    del k_chunk, v_chunk


def _make_entry(
    cold_stats: dict[str, Any] | None,
    graph_stats: dict[str, Any] | None,
    peak_mib: float | None,
    nbytes: float,
    roofline_gbps: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    l2_res = bool(nbytes <= L2_RESIDENT_THRESHOLD_BYTES)
    entry: dict[str, Any] = {
        "status": "ok",
        "kv_footprint_mib": round(nbytes / (1024.0 * 1024.0), 3),
        "l2_resident_in_graph": l2_res,
    }
    if extra:
        entry.update(extra)
    if cold_stats is not None:
        cold_us = cold_stats["median_us"]
        cold_gbps = nbytes / (cold_us * 1e3) if cold_us > 0 else 0.0
        entry["cold_us"] = round(cold_us, 2)
        entry["cold_gbps"] = round(cold_gbps, 1)
        entry["cold_roofline_pct"] = round(100.0 * cold_gbps / roofline_gbps, 1)
        entry["cold"] = cold_stats
    if graph_stats is not None:
        graph_us = graph_stats["median_us"]
        graph_gbps = nbytes / (graph_us * 1e3) if graph_us > 0 else 0.0
        entry["graph_us"] = round(graph_us, 2)
        entry["graph_gbps"] = round(graph_gbps, 1)
        entry["graph_roofline_pct"] = round(100.0 * graph_gbps / roofline_gbps, 1)
        entry["graph"] = graph_stats
    if peak_mib is not None:
        entry["peak_mib"] = round(peak_mib, 1)
    return entry


def bench_dense_shape(
    bsz: int,
    sl: int,
    n_qh: int,
    n_kvh: int,
    hd: int,
    device: torch.device,
    l2_flush_buf: torch.Tensor,
    roofline_gbps: float,
    fi_info: dict[str, Any],
    iters: int,
    cold_trials: int = 5,
    graph_trials: int = 10,
    graph_iters: int = 50,
    fast_vram: bool = False,
) -> dict[str, Any]:
    from exllamav3.cache import CacheLayer_fp16, CacheLayer_nvfp4, CacheLayer_quant
    from exllamav3.ext import exllamav3_ext as ext
    from exllamav3.modules.attention_fn import attn_dispatch
    from exllamav3.modules.attention_fn.triton_paged import paged_attn_triton_decode

    ours_warmup = 1 if fast_vram else 5
    pr_warmup = 1 if fast_vram else 2
    std_warmup = 1 if fast_vram else 3
    pr_iters = max(1, min(iters, 2)) if fast_vram else max(5, min(iters, 10))
    eff_graph_trials = 0 if fast_vram else graph_trials

    pages_per_seq = (sl + 1 + PAGE_SIZE - 1) // PAGE_SIZE
    max_num_tokens = bsz * pages_per_seq * PAGE_SIZE
    bt = torch.arange(bsz * pages_per_seq, dtype=torch.int32, device=device).view(bsz, pages_per_seq).contiguous()
    seqlens_pre = torch.full((bsz,), sl - 1, dtype=torch.int32, device=device)
    seqlens_full = torch.full((bsz,), sl, dtype=torch.int32, device=device)
    sm_scale = 1.0 / math.sqrt(hd)
    q = torch.randn((bsz, 1, n_qh, hd), dtype=torch.float16, device=device) * 0.5
    k_new = torch.randn((bsz, 1, n_kvh, hd), dtype=torch.float16, device=device) * 0.5
    v_new = torch.randn((bsz, 1, n_kvh, hd), dtype=torch.float16, device=device) * 0.5
    attn_ns = make_dummy_attn(n_qh, n_kvh, hd)

    nv_bytes = nvfp4_kv_bytes(bsz, sl, n_kvh, hd)
    row: dict[str, Any] = {
        "kind": "dense",
        "bsz": bsz,
        "sl": sl,
        "n_q_heads": n_qh,
        "n_kv_heads": n_kvh,
        "head_dim": hd,
        "gqa": n_qh // n_kvh,
        "nvfp4_kv_mib": round(nv_bytes / (1024.0 * 1024.0), 3),
        "l2_resident_in_graph": bool(nv_bytes <= L2_RESIDENT_THRESHOLD_BYTES),
        "baselines": {},          # Symmetric pure decode (kv_append_len=0, preallocated out, direct kernel)
        "wrapper_baselines": {},  # Symmetric full attn_dispatch (kv_append_len=1, update_kv_direct + decode)
    }

    # --- Baselines 1 & 5: NVFP4 (PR #738 EXL3_NVFP4_FUSED=0 vs Ours EXL3_NVFP4_FUSED=1) ---
    def _run_dense_nvfp4() -> None:
        live_before_mib = _reset_cuda_between_modes(device)
        base_extra = {"live_before_mib": round(live_before_mib, 2)}
        layer_nv = None
        try:
            layer_nv = CacheLayer_nvfp4(None, attn_ns, 0, max_num_tokens)
            layer_nv.alloc(device)
            populate_cache_layer(layer_nv, bsz, sl, bt, device)
            torch.cuda.synchronize(device)

            def _run_ours_pure() -> dict[str, Any]:
                os.environ["EXL3_NVFP4_FUSED"] = "1"
                splits = ext.nvfp4_attn_choose_splits(
                    bsz, 1, n_qh, n_kvh, hd, pages_per_seq * PAGE_SIZE, device.index
                )
                _, po_n, ml_n = ext.nvfp4_attn_workspace_sizes(bsz, 1, n_qh, n_kvh, hd, splits)
                po = torch.empty((po_n,), dtype=torch.float32, device=device)
                ml = torch.empty((ml_n,), dtype=torch.float32, device=device)
                out_buf = torch.empty_like(q)

                def _ours_pure():
                    ext.nvfp4_paged_attn_decode(
                        q, layer_nv.qk, layer_nv.sk, layer_nv.qv, layer_nv.sv,
                        bt, seqlens_full, 0, sm_scale, True, -1, -1, 0.0, None, out_buf, po, ml, splits
                    )

                cold_s, peak_m = time_fn_l2_cold(
                    _ours_pure, device, l2_flush_buf, warmup=ours_warmup, iters=iters, trials=cold_trials
                )
                graph_s = (
                    time_fn_cuda_graph(_ours_pure, device, iters=graph_iters, trials=eff_graph_trials)
                    if eff_graph_trials > 0
                    else None
                )
                return _make_entry(
                    cold_s, graph_s, peak_m, nv_bytes, roofline_gbps,
                    {**base_extra, "splits": splits, "mode": "pure_decode"},
                )

            def _run_ours_wrapper() -> dict[str, Any]:
                os.environ["EXL3_NVFP4_FUSED"] = "1"
                dcache_ours: dict[str, Any] = {}
                try:
                    def _ours_dispatch():
                        attn_dispatch(
                            q, k_new, v_new, cache=layer_nv, block_table=bt,
                            cache_seqlens=seqlens_pre, causal=True, sm_scale=sm_scale, dispatch_cache=dcache_ours
                        )

                    w_cold_s, w_peak_m = time_fn_l2_cold(
                        _ours_dispatch, device, l2_flush_buf, warmup=ours_warmup, iters=iters, trials=cold_trials
                    )
                    w_graph_s = (
                        time_fn_cuda_graph(_ours_dispatch, device, iters=graph_iters, trials=eff_graph_trials)
                        if eff_graph_trials > 0
                        else None
                    )
                    return _make_entry(
                        w_cold_s, w_graph_s, w_peak_m, nv_bytes, roofline_gbps,
                        {**base_extra, "mode": "attn_dispatch"},
                    )
                finally:
                    dcache_ours.clear()

            def _run_pr738_pure() -> dict[str, Any]:
                os.environ["EXL3_NVFP4_FUSED"] = "0"
                out_buf = torch.empty_like(q)
                try:
                    def _pr738_pure():
                        kp, vp = layer_nv.get_kv(seqlens_full, bt)
                        paged_attn_triton_decode(
                            q=q, k=None, v=None, k_cache=kp, v_cache=vp,
                            block_table=bt, cache_seqlens=seqlens_full,
                            causal=True, softmax_scale=sm_scale, out=out_buf,
                        )
                        del kp, vp

                    pr_cold_s, pr_peak_m = time_fn_l2_cold(
                        _pr738_pure, device, l2_flush_buf, warmup=pr_warmup, iters=pr_iters, trials=cold_trials
                    )
                    return _make_entry(
                        pr_cold_s, None, pr_peak_m, nv_bytes, roofline_gbps,
                        {**base_extra, "mode": "pure_decode"},
                    )
                except torch.cuda.OutOfMemoryError:
                    return {"status": "oom", "mode": "pure_decode", **base_extra}

            def _run_pr738_wrapper() -> dict[str, Any]:
                os.environ["EXL3_NVFP4_FUSED"] = "0"
                dcache_pr: dict[str, Any] = {}
                try:
                    def _pr738_dispatch():
                        attn_dispatch(
                            q, k_new, v_new, cache=layer_nv, block_table=bt,
                            cache_seqlens=seqlens_pre, causal=True, sm_scale=sm_scale, dispatch_cache=dcache_pr
                        )

                    prw_cold_s, prw_peak_m = time_fn_l2_cold(
                        _pr738_dispatch, device, l2_flush_buf, warmup=pr_warmup, iters=pr_iters, trials=cold_trials
                    )
                    return _make_entry(
                        prw_cold_s, None, prw_peak_m, nv_bytes, roofline_gbps,
                        {**base_extra, "mode": "attn_dispatch"},
                    )
                except torch.cuda.OutOfMemoryError:
                    return {"status": "oom", "mode": "attn_dispatch", **base_extra}
                finally:
                    dcache_pr.clear()

            # 5a. Ours PURE DECODE
            row["baselines"]["sm120_fused_nvfp4"] = _run_ours_pure()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)

            # 5b. Ours FULL WRAPPER
            row["wrapper_baselines"]["sm120_fused_nvfp4"] = _run_ours_wrapper()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)

            # 1a. PR #738 PURE DECODE
            row["baselines"]["pr738_nvfp4_triton"] = _run_pr738_pure()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)

            # 1b. PR #738 FULL WRAPPER
            row["wrapper_baselines"]["pr738_nvfp4_triton"] = _run_pr738_wrapper()
        except torch.cuda.OutOfMemoryError:
            row["baselines"]["sm120_fused_nvfp4"] = {"status": "oom", **base_extra}
            row["baselines"]["pr738_nvfp4_triton"] = {"status": "oom", **base_extra}
            row["wrapper_baselines"]["sm120_fused_nvfp4"] = {"status": "oom", **base_extra}
            row["wrapper_baselines"]["pr738_nvfp4_triton"] = {"status": "oom", **base_extra}
        finally:
            os.environ["EXL3_NVFP4_FUSED"] = "1"
            if layer_nv is not None:
                layer_nv.free()

    _run_dense_nvfp4()

    # --- Baseline 2: ExLlamaV3 master CacheLayer_quant Q4 (k_bits=4, v_bits=4) ---
    def _run_dense_q4() -> None:
        live_before_mib = _reset_cuda_between_modes(device)
        base_extra = {"live_before_mib": round(live_before_mib, 2)}
        layer_q4 = None
        try:
            layer_q4 = CacheLayer_quant(None, attn_ns, 0, max_num_tokens, k_bits=4, v_bits=4)
            layer_q4.alloc(device)
            populate_cache_layer(layer_q4, bsz, sl, bt, device)
            torch.cuda.synchronize(device)
            q4_bytes = q4_kv_bytes(bsz, sl, n_kvh, hd)

            def _run_q4_pure() -> dict[str, Any]:
                qk_q4, sk_q4, qv_q4, sv_q4, kb_q4, vb_q4 = layer_q4.get_qkv()
                out_buf_q4 = torch.empty_like(q)

                def _q4_pure():
                    paged_attn_triton_decode(
                        q=q, k=None, v=None, k_cache=qk_q4, v_cache=qv_q4,
                        block_table=bt, cache_seqlens=seqlens_full,
                        causal=True, softmax_scale=sm_scale, out=out_buf_q4,
                        qc=(sk_q4, sv_q4, kb_q4, vb_q4), n_kv_heads_override=n_kvh,
                    )

                q4_cold_s, q4_peak_m = time_fn_l2_cold(
                    _q4_pure, device, l2_flush_buf, warmup=std_warmup, iters=iters, trials=cold_trials
                )
                q4_graph_s = (
                    time_fn_cuda_graph(_q4_pure, device, warmup=std_warmup, iters=graph_iters, trials=eff_graph_trials)
                    if eff_graph_trials > 0
                    else None
                )
                return _make_entry(
                    q4_cold_s, q4_graph_s, q4_peak_m, q4_bytes, roofline_gbps,
                    {**base_extra, "mode": "pure_decode"},
                )

            def _run_q4_wrapper() -> dict[str, Any]:
                dcache_q4: dict[str, Any] = {}
                try:
                    def _q4_dispatch():
                        attn_dispatch(
                            q, k_new, v_new, cache=layer_q4, block_table=bt,
                            cache_seqlens=seqlens_pre, causal=True, sm_scale=sm_scale, dispatch_cache=dcache_q4
                        )

                    q4w_cold_s, q4w_peak_m = time_fn_l2_cold(
                        _q4_dispatch, device, l2_flush_buf, warmup=std_warmup, iters=iters, trials=cold_trials
                    )
                    q4w_graph_s = (
                        time_fn_cuda_graph(
                            _q4_dispatch, device, warmup=std_warmup, iters=graph_iters, trials=eff_graph_trials
                        )
                        if eff_graph_trials > 0
                        else None
                    )
                    return _make_entry(
                        q4w_cold_s, q4w_graph_s, q4w_peak_m, q4_bytes, roofline_gbps,
                        {**base_extra, "mode": "attn_dispatch"},
                    )
                finally:
                    dcache_q4.clear()

            # 2a. Q4 PURE DECODE (all qk/sk/qv/sv/kb/vb and closure drop on helper return)
            row["baselines"]["exl3_quant_q4"] = _run_q4_pure()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)

            # 2b. Q4 FULL WRAPPER
            row["wrapper_baselines"]["exl3_quant_q4"] = _run_q4_wrapper()
        except torch.cuda.OutOfMemoryError:
            row["baselines"]["exl3_quant_q4"] = {"status": "oom", **base_extra}
            row["wrapper_baselines"]["exl3_quant_q4"] = {"status": "oom", **base_extra}
        finally:
            if layer_q4 is not None:
                layer_q4.free()

    _run_dense_q4()

    # --- Baseline 3: ExLlamaV3 master CacheLayer_fp16 ---
    def _run_dense_fp16() -> None:
        live_before_mib = _reset_cuda_between_modes(device)
        base_extra = {"live_before_mib": round(live_before_mib, 2)}
        layer_fp16 = None
        try:
            layer_fp16 = CacheLayer_fp16(None, attn_ns, 0, max_num_tokens)
            layer_fp16.alloc(device)
            populate_cache_layer(layer_fp16, bsz, sl, bt, device)
            torch.cuda.synchronize(device)
            f16_bytes = fp16_kv_bytes(bsz, sl, n_kvh, hd)

            def _run_fp16_pure() -> dict[str, Any]:
                out_buf_f16 = torch.empty_like(q)

                def _fp16_pure():
                    paged_attn_triton_decode(
                        q=q, k=None, v=None, k_cache=layer_fp16.k, v_cache=layer_fp16.v,
                        block_table=bt, cache_seqlens=seqlens_full,
                        causal=True, softmax_scale=sm_scale, out=out_buf_f16,
                    )

                f16_cold_s, f16_peak_m = time_fn_l2_cold(
                    _fp16_pure, device, l2_flush_buf, warmup=std_warmup, iters=iters, trials=cold_trials
                )
                f16_graph_s = (
                    time_fn_cuda_graph(_fp16_pure, device, warmup=std_warmup, iters=graph_iters, trials=eff_graph_trials)
                    if eff_graph_trials > 0
                    else None
                )
                return _make_entry(
                    f16_cold_s, f16_graph_s, f16_peak_m, f16_bytes, roofline_gbps,
                    {**base_extra, "mode": "pure_decode"},
                )

            def _run_fp16_wrapper() -> dict[str, Any]:
                dcache_fp16: dict[str, Any] = {}
                try:
                    def _fp16_dispatch():
                        attn_dispatch(
                            q, k_new, v_new, cache=layer_fp16, block_table=bt,
                            cache_seqlens=seqlens_pre, causal=True, sm_scale=sm_scale, dispatch_cache=dcache_fp16
                        )

                    f16w_cold_s, f16w_peak_m = time_fn_l2_cold(
                        _fp16_dispatch, device, l2_flush_buf, warmup=std_warmup, iters=iters, trials=cold_trials
                    )
                    f16w_graph_s = (
                        time_fn_cuda_graph(
                            _fp16_dispatch, device, warmup=std_warmup, iters=graph_iters, trials=eff_graph_trials
                        )
                        if eff_graph_trials > 0
                        else None
                    )
                    return _make_entry(
                        f16w_cold_s, f16w_graph_s, f16w_peak_m, f16_bytes, roofline_gbps,
                        {**base_extra, "mode": "attn_dispatch"},
                    )
                finally:
                    dcache_fp16.clear()

            # 3a. FP16 PURE DECODE
            row["baselines"]["exl3_fp16"] = _run_fp16_pure()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)

            # 3b. FP16 FULL WRAPPER
            row["wrapper_baselines"]["exl3_fp16"] = _run_fp16_wrapper()
        except torch.cuda.OutOfMemoryError:
            row["baselines"]["exl3_fp16"] = {"status": "oom", **base_extra}
            row["wrapper_baselines"]["exl3_fp16"] = {"status": "oom", **base_extra}
        finally:
            if layer_fp16 is not None:
                layer_fp16.free()

    _run_dense_fp16()

    # --- Baseline 4: FlashInfer XQA NVFP4 external SM120 pure-decode roofline reference ---
    fi_res = bench_flashinfer_xqa_nvfp4_shape(
        fi_info, bsz, sl, n_qh, n_kvh, hd, device, l2_flush_buf, iters,
        cold_trials=cold_trials, graph_trials=eff_graph_trials, graph_iters=graph_iters,
        cold_warmup=std_warmup, graph_warmup=std_warmup,
    )
    _reset_cuda_between_modes(device)
    if fi_res.get("status") == "ok":
        row["baselines"]["flashinfer_xqa_nvfp4"] = _make_entry(
            fi_res["cold_stats"],
            fi_res["graph_stats"],
            fi_res["peak_mib"],
            nv_bytes,
            roofline_gbps,
            {
                "flashinfer_version": fi_res["flashinfer_version"],
                "fi_page_size": fi_res["fi_page_size"],
                "mode": "pure_decode",
                "live_before_mib": fi_res.get("live_before_mib"),
            },
        )
    else:
        row["baselines"]["flashinfer_xqa_nvfp4"] = fi_res

    return row


def bench_qsa_shape(
    bsz: int,
    sl: int,
    k_pad: int,
    k_valid: int,
    n_qh: int,
    n_kvh: int,
    hd: int,
    device: torch.device,
    l2_flush_buf: torch.Tensor,
    roofline_gbps: float,
    iters: int,
    cold_trials: int = 5,
    graph_trials: int = 10,
    graph_iters: int = 50,
    fast_vram: bool = False,
) -> dict[str, Any]:
    """Benchmark QSA sparse NVFP4 decode symmetrically (pure decode + full KV-append wrapper)."""
    from exllamav3.cache import CacheLayer_fp16, CacheLayer_nvfp4, CacheLayer_quant
    from exllamav3.ext import exllamav3_ext as ext
    from exllamav3.modules.attention_fn.qsa_triton import qsa_sparse_attend_rows
    from exllamav3.util.tensor import g_tensor_cache

    ours_warmup = 1 if fast_vram else 5
    pr_warmup = 1 if fast_vram else 2
    std_warmup = 1 if fast_vram else 3
    pr_iters = max(1, min(iters, 2)) if fast_vram else max(5, min(iters, 10))
    eff_graph_trials = 0 if fast_vram else graph_trials

    pages_per_seq = (sl + 1 + PAGE_SIZE - 1) // PAGE_SIZE
    max_num_tokens = bsz * pages_per_seq * PAGE_SIZE
    bt = torch.arange(bsz * pages_per_seq, dtype=torch.int32, device=device).view(bsz, pages_per_seq).contiguous()
    seqlens_pre = torch.full((bsz,), sl - 1, dtype=torch.int32, device=device)
    seqlens = torch.full((bsz,), sl, dtype=torch.int32, device=device)
    sm_scale = 1.0 / math.sqrt(hd)
    q = torch.randn((bsz, n_qh, hd), dtype=torch.float16, device=device) * 0.5
    k_new = torch.randn((bsz, 1, n_kvh, hd), dtype=torch.float16, device=device) * 0.5
    v_new = torch.randn((bsz, 1, n_kvh, hd), dtype=torch.float16, device=device) * 0.5
    attn_ns = make_dummy_attn(n_qh, n_kvh, hd)

    indices = torch.full((bsz, k_pad), -1, dtype=torch.int32, device=device)
    for b in range(bsz):
        indices[b, :k_valid] = torch.linspace(0, sl - 1, k_valid, device=device).int()

    nv_bytes = nvfp4_kv_bytes(bsz, k_valid, n_kvh, hd)
    row: dict[str, Any] = {
        "kind": "qsa_sparse",
        "bsz": bsz,
        "sl": sl,
        "k_pad": k_pad,
        "k_valid": k_valid,
        "n_q_heads": n_qh,
        "n_kv_heads": n_kvh,
        "head_dim": hd,
        "gqa": n_qh // n_kvh,
        "nvfp4_kv_mib": round(nv_bytes / (1024.0 * 1024.0), 3),
        "l2_resident_in_graph": bool(nv_bytes <= L2_RESIDENT_THRESHOLD_BYTES),
        "baselines": {},          # Symmetric pure sparse attend (no kv_append)
        "wrapper_baselines": {},  # Symmetric KV-append + sparse attend wrapper
    }

    # --- NVFP4: Ours fused QSA gather vs PR #738 full-pool dequant + gather ---
    def _run_qsa_nvfp4() -> None:
        live_before_mib = _reset_cuda_between_modes(device)
        base_extra = {"live_before_mib": round(live_before_mib, 2)}
        layer_nv = None
        try:
            layer_nv = CacheLayer_nvfp4(None, attn_ns, 0, max_num_tokens)
            layer_nv.alloc(device)
            populate_cache_layer(layer_nv, bsz, sl, bt, device)
            torch.cuda.synchronize(device)

            def _run_ours_qsa_pure() -> dict[str, Any]:
                splits = ext.nvfp4_attn_choose_splits(bsz, 1, n_qh, n_kvh, hd, k_pad, device.index)
                _, po_n, ml_n = ext.nvfp4_attn_workspace_sizes(bsz, 1, n_qh, n_kvh, hd, splits)
                po = torch.empty((po_n,), dtype=torch.float32, device=device)
                ml = torch.empty((ml_n,), dtype=torch.float32, device=device)
                out_buf = torch.empty_like(q)

                def _ours_qsa_pure():
                    ext.nvfp4_qsa_sparse_attn(
                        q, layer_nv.qk, layer_nv.sk, layer_nv.qv, layer_nv.sv,
                        bt, indices, bsz, 1, sm_scale, out_buf, po, ml, splits
                    )

                cold_s, peak_m = time_fn_l2_cold(
                    _ours_qsa_pure, device, l2_flush_buf, warmup=ours_warmup, iters=iters, trials=cold_trials
                )
                graph_s = (
                    time_fn_cuda_graph(_ours_qsa_pure, device, iters=graph_iters, trials=eff_graph_trials)
                    if eff_graph_trials > 0
                    else None
                )
                return _make_entry(
                    cold_s, graph_s, peak_m, nv_bytes, roofline_gbps,
                    {**base_extra, "splits": splits, "mode": "pure_decode"},
                )

            def _run_ours_qsa_wrap() -> dict[str, Any]:
                def _ours_qsa_wrap():
                    layer_nv.update_kv_direct(seqlens_pre, bt, k_new, v_new, 1)
                    sp = ext.nvfp4_attn_choose_splits(bsz, 1, n_qh, n_kvh, hd, k_pad, device.index)
                    _, wpo_n, wml_n = ext.nvfp4_attn_workspace_sizes(bsz, 1, n_qh, n_kvh, hd, sp)
                    wpo = g_tensor_cache.get_bucketed(device, wpo_n, torch.float32, "nvfp4_qsa_po")
                    wml = g_tensor_cache.get_bucketed(device, wml_n, torch.float32, "nvfp4_qsa_ml")
                    ext.nvfp4_qsa_sparse_attn(
                        q, layer_nv.qk, layer_nv.sk, layer_nv.qv, layer_nv.sv,
                        bt, indices, bsz, 1, sm_scale, None, wpo, wml, sp
                    )

                w_cold_s, w_peak_m = time_fn_l2_cold(
                    _ours_qsa_wrap, device, l2_flush_buf, warmup=ours_warmup, iters=iters, trials=cold_trials
                )
                w_graph_s = (
                    time_fn_cuda_graph(_ours_qsa_wrap, device, iters=graph_iters, trials=eff_graph_trials)
                    if eff_graph_trials > 0
                    else None
                )
                return _make_entry(
                    w_cold_s, w_graph_s, w_peak_m, nv_bytes, roofline_gbps,
                    {**base_extra, "mode": "qsa_wrapper"},
                )

            def _run_pr738_qsa_pure() -> dict[str, Any]:
                try:
                    def _pr738_qsa_pure():
                        kp, vp = layer_nv.get_kv(seqlens, bt)
                        qsa_sparse_attend_rows(
                            q, kp.view(-1, n_kvh, hd), vp.view(-1, n_kvh, hd),
                            indices, sm_scale, block_table=bt, page_size=PAGE_SIZE,
                        )
                        del kp, vp

                    pr_cold_s, pr_peak_m = time_fn_l2_cold(
                        _pr738_qsa_pure, device, l2_flush_buf, warmup=pr_warmup, iters=pr_iters, trials=cold_trials
                    )
                    return _make_entry(
                        pr_cold_s, None, pr_peak_m, nv_bytes, roofline_gbps,
                        {**base_extra, "mode": "pure_decode"},
                    )
                except torch.cuda.OutOfMemoryError:
                    return {"status": "oom", "mode": "pure_decode", **base_extra}

            def _run_pr738_qsa_wrap() -> dict[str, Any]:
                try:
                    def _pr738_qsa_wrap():
                        layer_nv.update_kv_direct(seqlens_pre, bt, k_new, v_new, 1)
                        kp, vp = layer_nv.get_kv(seqlens, bt)
                        qsa_sparse_attend_rows(
                            q, kp.view(-1, n_kvh, hd), vp.view(-1, n_kvh, hd),
                            indices, sm_scale, block_table=bt, page_size=PAGE_SIZE,
                        )
                        del kp, vp

                    prw_cold_s, prw_peak_m = time_fn_l2_cold(
                        _pr738_qsa_wrap, device, l2_flush_buf, warmup=pr_warmup, iters=pr_iters, trials=cold_trials
                    )
                    return _make_entry(
                        prw_cold_s, None, prw_peak_m, nv_bytes, roofline_gbps,
                        {**base_extra, "mode": "qsa_wrapper"},
                    )
                except torch.cuda.OutOfMemoryError:
                    return {"status": "oom", "mode": "qsa_wrapper", **base_extra}

            row["baselines"]["sm120_fused_nvfp4"] = _run_ours_qsa_pure()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)

            row["wrapper_baselines"]["sm120_fused_nvfp4"] = _run_ours_qsa_wrap()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)

            row["baselines"]["pr738_nvfp4_triton"] = _run_pr738_qsa_pure()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)

            row["wrapper_baselines"]["pr738_nvfp4_triton"] = _run_pr738_qsa_wrap()
        except torch.cuda.OutOfMemoryError:
            row["baselines"]["sm120_fused_nvfp4"] = {"status": "oom", **base_extra}
            row["baselines"]["pr738_nvfp4_triton"] = {"status": "oom", **base_extra}
            row["wrapper_baselines"]["sm120_fused_nvfp4"] = {"status": "oom", **base_extra}
            row["wrapper_baselines"]["pr738_nvfp4_triton"] = {"status": "oom", **base_extra}
        finally:
            if layer_nv is not None:
                layer_nv.free()

    _run_qsa_nvfp4()

    # --- CacheLayer_quant Q4 QSA gather ---
    def _run_qsa_q4() -> None:
        live_before_mib = _reset_cuda_between_modes(device)
        base_extra = {"live_before_mib": round(live_before_mib, 2)}
        layer_q4 = None
        try:
            layer_q4 = CacheLayer_quant(None, attn_ns, 0, max_num_tokens, k_bits=4, v_bits=4)
            layer_q4.alloc(device)
            populate_cache_layer(layer_q4, bsz, sl, bt, device)
            torch.cuda.synchronize(device)
            q4_bytes = q4_kv_bytes(bsz, k_valid, n_kvh, hd)

            def _run_q4_qsa_pure() -> dict[str, Any]:
                qk, sk, qv, sv, kb, vb = layer_q4.get_qkv()

                def _q4_qsa_pure():
                    qsa_sparse_attend_rows(
                        q, qk, qv, indices, sm_scale, block_table=bt, page_size=PAGE_SIZE,
                        qc=(sk, sv, kb, vb), n_kv_heads=n_kvh,
                    )

                q4_cold_s, q4_peak_m = time_fn_l2_cold(
                    _q4_qsa_pure, device, l2_flush_buf, warmup=std_warmup, iters=iters, trials=cold_trials
                )
                q4_graph_s = (
                    time_fn_cuda_graph(
                        _q4_qsa_pure, device, warmup=std_warmup, iters=graph_iters, trials=eff_graph_trials
                    )
                    if eff_graph_trials > 0
                    else None
                )
                return _make_entry(
                    q4_cold_s, q4_graph_s, q4_peak_m, q4_bytes, roofline_gbps,
                    {**base_extra, "mode": "pure_decode"},
                )

            def _run_q4_qsa_wrap() -> dict[str, Any]:
                qk, sk, qv, sv, kb, vb = layer_q4.get_qkv()

                def _q4_qsa_wrap():
                    layer_q4.update_kv_direct(seqlens_pre, bt, k_new, v_new, 1)
                    qsa_sparse_attend_rows(
                        q, qk, qv, indices, sm_scale, block_table=bt, page_size=PAGE_SIZE,
                        qc=(sk, sv, kb, vb), n_kv_heads=n_kvh,
                    )

                q4w_cold_s, q4w_peak_m = time_fn_l2_cold(
                    _q4_qsa_wrap, device, l2_flush_buf, warmup=std_warmup, iters=iters, trials=cold_trials
                )
                q4w_graph_s = (
                    time_fn_cuda_graph(
                        _q4_qsa_wrap, device, warmup=std_warmup, iters=graph_iters, trials=eff_graph_trials
                    )
                    if eff_graph_trials > 0
                    else None
                )
                return _make_entry(
                    q4w_cold_s, q4w_graph_s, q4w_peak_m, q4_bytes, roofline_gbps,
                    {**base_extra, "mode": "qsa_wrapper"},
                )

            row["baselines"]["exl3_quant_q4"] = _run_q4_qsa_pure()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)

            row["wrapper_baselines"]["exl3_quant_q4"] = _run_q4_qsa_wrap()
        except torch.cuda.OutOfMemoryError:
            row["baselines"]["exl3_quant_q4"] = {"status": "oom", **base_extra}
            row["wrapper_baselines"]["exl3_quant_q4"] = {"status": "oom", **base_extra}
        finally:
            if layer_q4 is not None:
                layer_q4.free()

    _run_qsa_q4()

    # --- CacheLayer_fp16 QSA gather ---
    def _run_qsa_fp16() -> None:
        live_before_mib = _reset_cuda_between_modes(device)
        base_extra = {"live_before_mib": round(live_before_mib, 2)}
        layer_fp16 = None
        try:
            layer_fp16 = CacheLayer_fp16(None, attn_ns, 0, max_num_tokens)
            layer_fp16.alloc(device)
            populate_cache_layer(layer_fp16, bsz, sl, bt, device)
            torch.cuda.synchronize(device)
            f16_bytes = fp16_kv_bytes(bsz, k_valid, n_kvh, hd)

            def _run_fp16_qsa_pure() -> dict[str, Any]:
                def _fp16_qsa_pure():
                    qsa_sparse_attend_rows(
                        q, layer_fp16.k.view(-1, n_kvh, hd), layer_fp16.v.view(-1, n_kvh, hd),
                        indices, sm_scale, block_table=bt, page_size=PAGE_SIZE,
                    )

                f16_cold_s, f16_peak_m = time_fn_l2_cold(
                    _fp16_qsa_pure, device, l2_flush_buf, warmup=std_warmup, iters=iters, trials=cold_trials
                )
                f16_graph_s = (
                    time_fn_cuda_graph(
                        _fp16_qsa_pure, device, warmup=std_warmup, iters=graph_iters, trials=eff_graph_trials
                    )
                    if eff_graph_trials > 0
                    else None
                )
                return _make_entry(
                    f16_cold_s, f16_graph_s, f16_peak_m, f16_bytes, roofline_gbps,
                    {**base_extra, "mode": "pure_decode"},
                )

            def _run_fp16_qsa_wrap() -> dict[str, Any]:
                def _fp16_qsa_wrap():
                    layer_fp16.update_kv_direct(seqlens_pre, bt, k_new, v_new, 1)
                    qsa_sparse_attend_rows(
                        q, layer_fp16.k.view(-1, n_kvh, hd), layer_fp16.v.view(-1, n_kvh, hd),
                        indices, sm_scale, block_table=bt, page_size=PAGE_SIZE,
                    )

                f16w_cold_s, f16w_peak_m = time_fn_l2_cold(
                    _fp16_qsa_wrap, device, l2_flush_buf, warmup=std_warmup, iters=iters, trials=cold_trials
                )
                f16w_graph_s = (
                    time_fn_cuda_graph(
                        _fp16_qsa_wrap, device, warmup=std_warmup, iters=graph_iters, trials=eff_graph_trials
                    )
                    if eff_graph_trials > 0
                    else None
                )
                return _make_entry(
                    f16w_cold_s, f16w_graph_s, f16w_peak_m, f16_bytes, roofline_gbps,
                    {**base_extra, "mode": "qsa_wrapper"},
                )

            row["baselines"]["exl3_fp16"] = _run_fp16_qsa_pure()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)

            row["wrapper_baselines"]["exl3_fp16"] = _run_fp16_qsa_wrap()
        except torch.cuda.OutOfMemoryError:
            row["baselines"]["exl3_fp16"] = {"status": "oom", **base_extra}
            row["wrapper_baselines"]["exl3_fp16"] = {"status": "oom", **base_extra}
        finally:
            if layer_fp16 is not None:
                layer_fp16.free()

    _run_qsa_fp16()
    _reset_cuda_between_modes(device)

    return row


def print_row_summary(row: dict[str, Any]) -> None:
    kind = row["kind"]
    if kind == "dense":
        hdr = f"DENSE  D={row['head_dim']:3d} gqa={row['gqa']} bs={row['bsz']:2d} sl={row['sl']:6d}"
    else:
        hdr = f"QSA    D={row['head_dim']:3d} gqa={row['gqa']} bs={row['bsz']:2d} sl={row['sl']:6d} K={row['k_valid']}"
    l2_tag = " [L2-resident-in-graph]" if row.get("l2_resident_in_graph") else " [HBM-streaming]"

    def _fmt(bmap: dict[str, Any], key: str) -> str:
        e = bmap.get(key)
        if not e:
            return "n/a"
        if e.get("status") != "ok":
            return e.get("status", "err").upper()
        c_us = e.get("cold_us", 0.0)
        g_us = e.get("graph_us")
        gbps = e.get("cold_gbps", 0.0)
        pct = e.get("cold_roofline_pct", 0.0)
        mib = e.get("peak_mib", 0.0)
        base_mib = e.get("live_before_mib")
        g_str = f"/{g_us:.1f}g" if g_us is not None else ""
        b_str = f" base={base_mib:5.0f}MiB" if base_mib is not None else ""
        return f"{c_us:7.1f}us{g_str} ({gbps:6.0f}GB/s {pct:4.1f}% peak={mib:6.0f}MiB{b_str})"

    for label, field in (("pure", "baselines"), ("wrap", "wrapper_baselines")):
        b = row.get(field, {})
        if not b:
            continue
        ours = b.get("sm120_fused_nvfp4", {})
        pr738 = b.get("pr738_nvfp4_triton", {})
        sp_str = ""
        if ours.get("status") == "ok" and pr738.get("status") == "ok" and ours.get("cold_us", 0) > 0:
            sp = pr738["cold_us"] / ours["cold_us"]
            sp_str = f" | speedup_vs_pr738={sp:6.2f}x"
        print(f"\n[{hdr} | {label}]{l2_tag}{sp_str}")
        for key in ("sm120_fused_nvfp4", "pr738_nvfp4_triton", "exl3_quant_q4", "exl3_fp16", "flashinfer_xqa_nvfp4"):
            if key in b:
                print(f"  {key:22s}: {_fmt(b, key)}")


def _compute_geomean_for_field(results: list[dict[str, Any]], field: str) -> dict[str, Any]:
    """Compute geomean, min, max speedups and explicitly flag every < 1.0x regression."""
    summary: dict[str, Any] = {}
    baselines = ("pr738_nvfp4_triton", "exl3_quant_q4", "exl3_fp16", "flashinfer_xqa_nvfp4")

    def _shape_label(row: dict[str, Any]) -> str:
        if row["kind"] == "dense":
            return f"dense_D{row['head_dim']}_gqa{row['gqa']}_bs{row['bsz']}_sl{row['sl']}"
        return f"qsa_D{row['head_dim']}_gqa{row['gqa']}_bs{row['bsz']}_sl{row['sl']}_K{row['k_valid']}"

    def _pack(ratios: list[tuple[str, float]]) -> dict[str, Any]:
        vals = [v for _, v in ratios]
        gm = math.exp(sum(math.log(v) for v in vals) / len(vals))
        min_lbl, min_v = min(ratios, key=lambda x: x[1])
        max_lbl, max_v = max(ratios, key=lambda x: x[1])
        return {
            "n_shapes": len(vals),
            "geomean_speedup": round(gm, 4),
            "min_speedup": round(min_v, 4),
            "min_shape": min_lbl,
            "max_speedup": round(max_v, 4),
            "max_shape": max_lbl,
            "regressions_lt_1x": [{"shape": lbl, "speedup": round(v, 4)} for lbl, v in ratios if v < 1.0],
        }

    for subset_name, subset_rows in (
        ("all", results),
        ("dense", [r for r in results if r["kind"] == "dense"]),
        ("qsa", [r for r in results if r["kind"] == "qsa_sparse"]),
    ):
        sub_out: dict[str, Any] = {}
        for base in baselines:
            cold_ratios: list[tuple[str, float]] = []
            graph_ratios: list[tuple[str, float]] = []
            graph_hbm_ratios: list[tuple[str, float]] = []
            for r in subset_rows:
                bmap = r.get(field, {})
                ours = bmap.get("sm120_fused_nvfp4", {})
                ref = bmap.get(base, {})
                if ours.get("status") != "ok" or ref.get("status") != "ok":
                    continue
                lbl = _shape_label(r)
                if ours.get("cold_us", 0.0) > 0 and ref.get("cold_us", 0.0) > 0:
                    cold_ratios.append((lbl, ref["cold_us"] / ours["cold_us"]))
                if (ours.get("graph_us") or 0.0) > 0 and (ref.get("graph_us") or 0.0) > 0:
                    ratio = ref["graph_us"] / ours["graph_us"]
                    graph_ratios.append((lbl, ratio))
                    if not ours.get("l2_resident_in_graph", False):
                        graph_hbm_ratios.append((lbl, ratio))
            if not cold_ratios and not graph_ratios:
                continue
            entry: dict[str, Any] = {}
            if cold_ratios:
                entry["cold"] = _pack(cold_ratios)
            if graph_ratios:
                entry["graph_all"] = _pack(graph_ratios)
            if graph_hbm_ratios:
                entry["graph_hbm_streaming_only"] = _pack(graph_hbm_ratios)
            sub_out[base] = entry
        summary[subset_name] = sub_out
    return summary


def compute_geomean_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "pure_decode": _compute_geomean_for_field(results, "baselines"),
        "full_wrapper": _compute_geomean_for_field(results, "wrapper_baselines"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Campaign 02 4-baseline symmetric GPU benchmark harness")
    parser.add_argument("--exl3-dir", default="/tmp/kernellab-c02-exl3")
    parser.add_argument("--iters", type=int, default=25, help="Cold L2-flushed iterations per trial")
    parser.add_argument("--cold-trials", type=int, default=5, help="Independent cold trials per shape")
    parser.add_argument("--graph-trials", type=int, default=10, help="Independent CUDA Graph trials per shape")
    parser.add_argument("--graph-iters", type=int, default=50, help="CUDA Graph replays per trial")
    parser.add_argument("--quick", action="store_true", help="Run reduced sanity grid")
    parser.add_argument(
        "--fast-vram",
        "--vram-only",
        dest="fast_vram",
        action="store_true",
        help="Fast VRAM-focused sweep: 1 cold trial x 2 iters, warmup=1, skip CUDA Graph capture/replay",
    )
    parser.add_argument(
        "--skip-graph",
        action="store_true",
        help="Skip CUDA Graph capture/replay while keeping cold L2-flushed timing",
    )
    parser.add_argument(
        "--seq-lens",
        default="",
        help="Optional comma-separated sequence lengths to filter the shape grid (e.g. 131072,262144)",
    )
    parser.add_argument(
        "--l2-threshold-mib",
        type=int,
        default=0,
        help="L2-resident classification threshold in MiB (0 = auto from device L2 cache size)",
    )
    parser.add_argument("--out", default="", help="Optional JSON output path")
    args = parser.parse_args()

    if args.fast_vram:
        args.cold_trials = 1
        args.iters = 2
        args.graph_trials = 0
    elif args.skip_graph:
        args.graph_trials = 0

    if os.path.isdir(args.exl3_dir) and args.exl3_dir not in sys.path:
        sys.path.insert(0, args.exl3_dir)

    if not torch.cuda.is_available():
        print("ERROR: CUDA GPU required to run benchmark harness.", file=sys.stderr)
        return 1

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    global L2_RESIDENT_THRESHOLD_BYTES
    if args.l2_threshold_mib > 0:
        L2_RESIDENT_THRESHOLD_BYTES = args.l2_threshold_mib * 1024 * 1024
    else:
        hw_l2 = int(getattr(props, "L2_cache_size", 0) or 0)
        if hw_l2 > 0:
            L2_RESIDENT_THRESHOLD_BYTES = hw_l2
    roofline_gbps = measure_hbm_roofline_gbps(device)
    fi_info = probe_flashinfer_xqa()

    print("=== Campaign 02: 4-Baseline Symmetric SM120 NVFP4 Decode Benchmark ===")
    print(f"GPU:               {props.name} (sm_{props.major}{props.minor}, {props.multi_processor_count} SMs, {props.total_memory / (1024**3):.1f} GiB)")
    print(f"Measured Roofline: {roofline_gbps:.1f} GB/s")
    print(f"Trials:            cold={args.cold_trials}x{args.iters}, graph={args.graph_trials}x{args.graph_iters}")
    if args.fast_vram:
        print("Mode:              fast-vram (warmup=1, cuda_graph=skipped)")
    elif args.skip_graph:
        print("Mode:              skip-graph (cuda_graph=skipped)")
    print(f"L2 Flag Threshold: <= {L2_RESIDENT_THRESHOLD_BYTES // (1024 * 1024)} MiB flagged l2_resident_in_graph=true")
    print(f"FlashInfer Probe:  {fi_info}")

    # 256 MiB L2 flush buffer (larger than Blackwell 96-128 MiB L2)
    l2_flush_buf = torch.empty((64 * 1024 * 1024,), dtype=torch.int32, device=device)

    if args.quick:
        dense_configs = [
            (1, 16384, 32, 8, 128),
            (1, 65536, 16, 2, 256),
            (4, 65536, 16, 2, 256),
        ]
        qsa_configs = [
            (1, 65536, 2080, 2048, 16, 2, 256),
            (1, 262144, 2080, 2048, 16, 2, 256),
        ]
    else:
        dense_configs = []
        # D=128 (Llama-3 / Qwen3 GQA=4: n_q=32, n_kv=8) and D=256 (Qwen4-35B-A3B GQA=8: n_q=16, n_kv=2)
        for D, n_qh, n_kvh in ((128, 32, 8), (256, 16, 2)):
            for bs in (1, 4, 16):
                for sl in (16384, 65536, 131072, 262144):
                    dense_configs.append((bs, sl, n_qh, n_kvh, D))
        qsa_configs = []
        # Qwen4-35B-A3B QSA geometry: D=256, n_q=16, n_kv=2 (gqa=8), block_topk=512, cr=4 -> K_pad=2080, K_valid=2048
        for bs in (1, 4):
            for sl in (65536, 131072, 262144):
                qsa_configs.append((bs, sl, 2080, 2048, 16, 2, 256))

    if args.seq_lens.strip():
        sl_filter = {int(x.strip()) for x in args.seq_lens.split(",") if x.strip()}
        dense_configs = [cfg for cfg in dense_configs if cfg[1] in sl_filter]
        qsa_configs = [cfg for cfg in qsa_configs if cfg[1] in sl_filter]

    results: list[dict[str, Any]] = []
    with torch.inference_mode():
        for bs, sl, n_qh, n_kvh, D in dense_configs:
            row = bench_dense_shape(
                bs, sl, n_qh, n_kvh, D, device, l2_flush_buf, roofline_gbps, fi_info,
                args.iters, cold_trials=args.cold_trials, graph_trials=args.graph_trials,
                graph_iters=args.graph_iters, fast_vram=args.fast_vram,
            )
            print_row_summary(row)
            results.append(row)

        for bs, sl, k_pad, k_valid, n_qh, n_kvh, D in qsa_configs:
            row = bench_qsa_shape(
                bs, sl, k_pad, k_valid, n_qh, n_kvh, D, device, l2_flush_buf, roofline_gbps,
                args.iters, cold_trials=args.cold_trials, graph_trials=args.graph_trials,
                graph_iters=args.graph_iters, fast_vram=args.fast_vram,
            )
            print_row_summary(row)
            results.append(row)

    summary = compute_geomean_summary(results)
    for suite_name in ("pure_decode", "full_wrapper"):
        print(f"\n=== Geomean Speedup Summary ({suite_name}: sm120_fused_nvfp4 vs Baselines) ===")
        for subset_name, sub_map in summary[suite_name].items():
            if not sub_map:
                continue
            print(f"  [{subset_name}]")
            for base, st in sub_map.items():
                c = st.get("cold")
                g = st.get("graph_hbm_streaming_only") or st.get("graph_all")
                g_tag = "graph(HBM)" if st.get("graph_hbm_streaming_only") else "graph(all)"
                c_s = f"cold={c['geomean_speedup']:.2f}x (min={c['min_speedup']:.2f}x @ {c['min_shape']}, max={c['max_speedup']:.2f}x, reg<1x={len(c['regressions_lt_1x'])})" if c else "cold=n/a"
                g_s = f"{g_tag}={g['geomean_speedup']:.2f}x (min={g['min_speedup']:.2f}x, reg<1x={len(g['regressions_lt_1x'])})" if g else f"{g_tag}=n/a"
                print(f"    vs {base:22s}: {c_s} | {g_s}")

    payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": {
            "name": props.name,
            "sm": f"sm_{props.major}{props.minor}",
            "sm_count": props.multi_processor_count,
            "total_memory_gib": round(props.total_memory / (1024**3), 2),
            "measured_hbm_roofline_gbps": round(roofline_gbps, 2),
            "l2_resident_threshold_mib": L2_RESIDENT_THRESHOLD_BYTES // (1024 * 1024),
        },
        "trial_config": {
            "cold_trials": args.cold_trials,
            "cold_iters": args.iters,
            "graph_trials": args.graph_trials,
            "graph_iters": args.graph_iters,
            "fast_vram": bool(args.fast_vram),
        },
        "flashinfer": fi_info,
        "summary": summary,
        "results": results,
    }
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"\nSaved benchmark results to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
