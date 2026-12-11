#!/usr/bin/env python3
"""
Strict numerical parity and CUDA Graph invariance verification suite for Campaign 02
(Fused SM120 CUDA NVFP4 Paged KV Decode + QSA Sparse NVFP4 Decode + BC_Attention QSA Graphs).

Compares against an independent FP32/FP64 reference dequantized directly from the exact
PR #738 E2M1 + E4M3FN binary layout. Supports:
  --mode all        Full sweep across D={64,128,256,512}, GQA, q_dtype, bsz, q_len, odd seq_lens,
                    features (causal/window/softcap/sinks/gate/v_head_dim<head_dim), QSA sentinels,
                    CUDA Graphs, and full BC_Attention QSA NVFP4 graph capture + replay + BT growth.
  --mode sanitizer  Focused coverage of dense (including D=512), QSA (including D=512), gate!=None,
                    v_head_dim<head_dim, raw CUDA Graphs, and BC_Attention QSA NVFP4 graphs
                    (bsz=1 & bsz>1 + dynamic block-table width growth) sized for all 4
                    compute-sanitizer tools (memcheck, racecheck, initcheck, synccheck).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F

PAGE_SIZE = 256

# Exact E2M1 magnitude table (matches exllamav3_ext/fp_formats.cuh and vLLM Qwen4)
_E2M1_MAG = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def _e4m3fn_lut_fp32() -> torch.Tensor:
    """Exact 256-entry FP8 E4M3FN -> FP32 table matching fp_formats.cuh:e4m3_to_float."""
    vals = []
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0xF
        man = b & 0x7
        if exp == 0xF and man == 0x7:
            vals.append(float("nan"))
        elif exp == 0:
            vals.append(sign * (man / 512.0))
        else:
            vals.append(sign * (1.0 + man / 8.0) * (2.0 ** (exp - 7)))
    return torch.tensor(vals, dtype=torch.float32)


_E4M3_LUT_CACHE: dict[torch.device, torch.Tensor] = {}
_E2M1_LUT_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_luts(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if device not in _E4M3_LUT_CACHE:
        _E4M3_LUT_CACHE[device] = _e4m3fn_lut_fp32().to(device)
        mags = _E2M1_MAG.to(device)
        _E2M1_LUT_CACHE[device] = torch.cat([mags, -mags], dim=0)
    return _E2M1_LUT_CACHE[device], _E4M3_LUT_CACHE[device]


def dequant_nvfp4_pool_fp32(
    q_bytes: torch.Tensor,
    s_bytes: torch.Tensor,
    num_kv_heads: int,
    head_dim: int,
) -> torch.Tensor:
    """Independent FP32 reference dequantization of (num_pages, 256, kv_heads*D/2) + scales."""
    e2m1_lut, e4m3_lut = _get_luts(q_bytes.device)
    num_pages, page_size, _ = q_bytes.shape
    token_dim = num_kv_heads * head_dim
    blocks = token_dim // 16

    lo = (q_bytes & 0x0F).long()
    hi = ((q_bytes >> 4) & 0x0F).long()
    # Interleave even (lo) and odd (hi) nibbles along last dim
    nibbles = torch.stack([lo, hi], dim=-1).view(num_pages, page_size, blocks, 16)
    vals = e2m1_lut[nibbles]
    scales = e4m3_lut[s_bytes.long()].unsqueeze(-1)
    deq = (vals * scales).view(num_pages, page_size, num_kv_heads, head_dim)
    return deq


def gather_dense_kv_fp32(
    pool_fp32: torch.Tensor,
    block_table: torch.Tensor,
    b: int,
    total_len: int,
) -> torch.Tensor:
    """Gather logical tokens [0, total_len) for batch b from (num_pages, 256, kvh, D) FP32 pool."""
    if total_len == 0:
        return pool_fp32.new_empty((0, pool_fp32.shape[2], pool_fp32.shape[3]))
    pos = torch.arange(total_len, device=pool_fp32.device, dtype=torch.long)
    pages = block_table[b, pos // PAGE_SIZE].long()
    slots = pos % PAGE_SIZE
    return pool_fp32[pages, slots]  # (total_len, kvh, D)


def ref_dense_paged_attn_fp32(
    q: torch.Tensor,
    k_pool_fp32: torch.Tensor,
    v_pool_fp32: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    kv_append_len: int,
    sm_scale: float,
    causal: bool,
    window_left: int,
    window_right: int,
    softcap: float,
    sinks: torch.Tensor | None,
    gate: torch.Tensor | None = None,
    v_head_dim: int | None = None,
) -> torch.Tensor:
    """Exact FP32 reference for dense paged attention matching ExLlamaV3 semantics."""
    bsz, q_len, n_qh, hd = q.shape
    v_hd = hd if v_head_dim is None else v_head_dim
    n_kvh = k_pool_fp32.shape[2]
    gqa = n_qh // n_kvh
    out = torch.zeros((bsz, q_len, n_qh, hd), dtype=torch.float32, device=q.device)

    for b in range(bsz):
        total_k = int(cache_seqlens[b].item()) + kv_append_len
        if total_k <= 0:
            continue
        kb = gather_dense_kv_fp32(k_pool_fp32, block_table, b, total_k)  # (T, kvh, D)
        vb = gather_dense_kv_fp32(v_pool_fp32, block_table, b, total_k)
        kb = kb.repeat_interleave(gqa, dim=1)  # (T, qh, D)
        vb = vb.repeat_interleave(gqa, dim=1)
        qb = q[b].float()  # (q_len, qh, D)

        scores = torch.einsum("qhd,khd->hqk", qb, kb) * sm_scale
        if softcap > 0.0:
            scores = torch.tanh(scores / softcap) * softcap

        k_idx = torch.arange(total_k, device=q.device).unsqueeze(0)  # (1, T)
        q_abs = (total_k - q_len) + torch.arange(q_len, device=q.device).unsqueeze(1)  # (q_len, 1)
        valid = torch.ones((q_len, total_k), dtype=torch.bool, device=q.device)
        if causal:
            valid &= k_idx <= q_abs
        if window_left >= 0:
            valid &= k_idx >= (q_abs - window_left)
        if window_right >= 0:
            valid &= k_idx <= (q_abs + window_right)

        scores = scores.masked_fill(~valid.unsqueeze(0), float("-inf"))
        if sinks is not None:
            sink_col = sinks.float().view(n_qh, 1, 1).expand(n_qh, q_len, 1)
            scores_ext = torch.cat([scores, sink_col], dim=-1)
            probs_ext = torch.softmax(scores_ext, dim=-1)
            probs = probs_ext[..., :-1]
        else:
            has_any = valid.any(dim=-1, keepdim=True).unsqueeze(0)  # (1, q_len, 1)
            safe_scores = torch.where(has_any, scores, torch.zeros_like(scores))
            probs = torch.softmax(safe_scores, dim=-1)
            probs = torch.where(has_any, probs, torch.zeros_like(probs))

        ob = torch.einsum("hqk,khd->qhd", probs, vb)
        out[b] = ob

    if gate is not None:
        g_view = gate.float().view(bsz, q_len, n_qh, hd)
        out = out * torch.sigmoid(g_view)
    return out[..., :v_hd].contiguous()


def ref_qsa_sparse_attn_fp32(
    q: torch.Tensor,
    k_pool_fp32: torch.Tensor,
    v_pool_fp32: torch.Tensor,
    block_table: torch.Tensor,
    indices: torch.Tensor,
    bsz: int,
    q_len: int,
    sm_scale: float,
    gate: torch.Tensor | None = None,
    v_head_dim: int | None = None,
) -> torch.Tensor:
    """Exact FP32 reference for QSA sparse gathered attention with sentinel handling."""
    R, n_qh, hd = q.shape
    v_hd = hd if v_head_dim is None else v_head_dim
    num_pages = k_pool_fp32.shape[0]
    n_kvh = k_pool_fp32.shape[2]
    gqa = n_qh // n_kvh
    num_pages_per_seq = block_table.shape[1]
    out = torch.zeros((R, n_qh, hd), dtype=torch.float32, device=q.device)

    for r in range(R):
        b = (r // q_len) if bsz > 1 else 0
        idx = indices[r]
        page_idx = torch.div(idx, PAGE_SIZE, rounding_mode="floor")
        in_bt = (idx >= 0) & (page_idx < num_pages_per_seq)
        safe_page_idx = torch.where(in_bt, page_idx, torch.zeros_like(page_idx))
        phys = block_table[b, safe_page_idx.long()]
        valid = in_bt & (phys >= 0) & (phys < num_pages)
        if not valid.any():
            continue
        v_idx = idx[valid]
        v_phys = phys[valid].long()
        v_slot = (v_idx % PAGE_SIZE).long()
        kr = k_pool_fp32[v_phys, v_slot].repeat_interleave(gqa, dim=1)  # (K_v, qh, D)
        vr = v_pool_fp32[v_phys, v_slot].repeat_interleave(gqa, dim=1)
        qr = q[r].float()  # (qh, D)
        scores = torch.einsum("hd,khd->hk", qr, kr) * sm_scale
        probs = torch.softmax(scores, dim=-1)
        out[r] = torch.einsum("hk,khd->hd", probs, vr)

    if gate is not None:
        g_view = gate.float().view(R, n_qh, hd)
        out = out * torch.sigmoid(g_view)
    return out[..., :v_hd].contiguous()


def compute_metrics(got: torch.Tensor, ref: torch.Tensor) -> dict[str, float]:
    got_f = got.double()
    ref_f = ref.double()
    diff = (got_f - ref_f).abs()
    max_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0
    mean_abs = float(diff.mean().item()) if diff.numel() > 0 else 0.0
    rmse = float(torch.sqrt((diff * diff).mean()).item()) if diff.numel() > 0 else 0.0
    g_flat = got_f.reshape(-1)
    r_flat = ref_f.reshape(-1)
    g_norm = float(g_flat.norm().item())
    r_norm = float(r_flat.norm().item())
    if g_norm == 0.0 and r_norm == 0.0:
        cos = 1.0
    elif g_norm == 0.0 or r_norm == 0.0:
        cos = 0.0
    else:
        cos = float(F.cosine_similarity(g_flat.unsqueeze(0), r_flat.unsqueeze(0)).item())
    return {"max_abs": max_abs, "mean_abs": mean_abs, "rmse": rmse, "cos_sim": cos}


def check_parity(
    name: str,
    got: torch.Tensor,
    ref: torch.Tensor,
    dtype: torch.dtype,
    failures: list[str],
    atol_override: float | None = None,
    rtol_override: float | None = None,
) -> None:
    if not torch.isfinite(got).all():
        msg = f"[FAIL] {name}: non-finite values in output"
        print(msg)
        failures.append(msg)
        return
    m = compute_metrics(got, ref)
    atol = atol_override if atol_override is not None else (2e-3 if dtype == torch.float16 else 2e-2)
    rtol = rtol_override if rtol_override is not None else (2e-3 if dtype == torch.float16 else 2e-2)
    min_cos = 0.9999 if dtype == torch.float16 else 0.999
    allclose_ok = torch.allclose(got.float(), ref.float(), rtol=rtol, atol=atol)
    ok = allclose_ok and (m["cos_sim"] >= min_cos)
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name:62s} | max_abs={m['max_abs']:.3e} | cos={m['cos_sim']:.6f}")
    if not ok:
        failures.append(f"{name}: max_abs={m['max_abs']:.3e}, cos={m['cos_sim']:.6f}")


def populate_nvfp4_cache(
    ext: Any,
    bsz: int,
    seqlens: list[int],
    n_kvh: int,
    hd: int,
    device: torch.device,
    seed: int,
    high_outlier: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate shuffled paged NVFP4 cache and populate each batch row via PR #738's quantizer."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    max_sl = max(seqlens) if seqlens else 0
    pages_per_seq = max(1, (max_sl + PAGE_SIZE - 1) // PAGE_SIZE)
    num_pages = bsz * pages_per_seq + 2
    token_dim = n_kvh * hd

    qk = torch.zeros((num_pages, PAGE_SIZE, token_dim // 2), dtype=torch.uint8, device=device)
    sk = torch.zeros((num_pages, PAGE_SIZE, token_dim // 16), dtype=torch.uint8, device=device)
    qv = torch.zeros_like(qk)
    sv = torch.zeros_like(sk)

    perm = torch.randperm(num_pages, generator=g, dtype=torch.int32)
    bt = perm[: bsz * pages_per_seq].view(bsz, pages_per_seq).contiguous().to(device)
    sl_t = torch.tensor(seqlens, dtype=torch.int32, device=device)

    for b, sl in enumerate(seqlens):
        if sl <= 0:
            continue
        k_b = torch.randn((1, sl, n_kvh, hd), generator=g) * 0.8
        v_b = torch.randn((1, sl, n_kvh, hd), generator=g) * 0.8
        if high_outlier:
            # High-magnitude channels that would overflow FP16 dot accumulation at D=512
            k_b[:, :, :, :16] *= 40.0
            k_b[:, :, :, hd // 2 : hd // 2 + 16] *= -35.0
        k_h = k_b.half().to(device)
        v_h = v_b.half().to(device)
        z = torch.zeros((1,), dtype=torch.int32, device=device)
        ext.nvfp4_quant_cache_paged(k_h, qk, sk, v_h, qv, sv, z, bt[b : b + 1].contiguous(), PAGE_SIZE, sl, True)

    return qk, sk, qv, sv, bt, sl_t


def run_dense_cases(ext: Any, device: torch.device, mode: str, failures: list[str]) -> None:
    print("\n=== 1. Dense NVFP4 Paged Decode Parity (incl. D=512, gate, v_head_dim < head_dim) ===")
    # Tuple format:
    # (D, v_hd, n_kvh, gqa, dtype, seqlens, q_len, causal, (wl, wr), softcap, use_sinks, use_gate, high_outlier)
    if mode == "sanitizer":
        cases = [
            (64, 64, 2, 4, torch.float16, [0], 1, True, (-1, -1), 0.0, False, False, False),
            (64, 64, 2, 3, torch.bfloat16, [17, 257], 1, True, (-1, -1), 0.0, False, False, False),
            (128, 128, 2, 4, torch.float16, [1, 255, 513], 4, True, (128, 0), 30.0, True, True, False),
            (256, 256, 2, 8, torch.float16, [256, 1025], 1, True, (-1, -1), 0.0, False, True, False),
            (256, 128, 2, 8, torch.float16, [257], 2, True, (-1, -1), 0.0, False, False, False),
            (256, 256, 2, 8, torch.bfloat16, [0, 300], 2, False, (-1, -1), 0.0, False, False, False),
            (512, 512, 1, 4, torch.float16, [17, 300], 1, True, (-1, -1), 0.0, False, True, True),
            (512, 256, 1, 2, torch.bfloat16, [257], 2, True, (128, 0), 30.0, True, False, False),
        ]
    else:
        cases = []
        # Full matrix across D={64, 128, 256}, gqa={1, 2, 4, 8}, dtype={fp16, bf16}
        for D in (64, 128, 256):
            for gqa in (1, 2, 4, 8):
                for dtype in (torch.float16, torch.bfloat16):
                    cases.append((D, D, 2, gqa, dtype, [257], 1, True, (-1, -1), 0.0, False, False, False))
        # Odd seq_len tails + seq_len == 0 + multi-batch bsz={1, 3, 8}
        for sl in (0, 1, 17, 255, 256, 257, 1025, 4097):
            cases.append((128, 128, 2, 4, torch.float16, [sl], 1, True, (-1, -1), 0.0, False, False, False))
        cases.append((256, 256, 2, 8, torch.float16, [0, 17, 257], 1, True, (-1, -1), 0.0, False, False, False))
        cases.append((128, 128, 2, 4, torch.float16, [0, 1, 17, 255, 256, 257, 513, 1025], 1, True, (-1, -1), 0.0, False, False, False))
        # Arbitrary GQA ratios (3, 5), q_len=4 MTP verify, features, gate != None, v_head_dim < head_dim
        cases.append((128, 128, 2, 3, torch.float16, [300, 777], 4, True, (-1, -1), 0.0, False, True, False))
        cases.append((256, 256, 2, 5, torch.bfloat16, [520], 4, True, (256, 0), 30.0, True, True, False))
        cases.append((128, 128, 2, 4, torch.float16, [512], 4, False, (-1, -1), 0.0, False, False, False))
        cases.append((256, 128, 2, 8, torch.float16, [513], 2, True, (-1, -1), 0.0, False, False, False))
        cases.append((256, 192, 2, 4, torch.float16, [300], 1, True, (-1, -1), 0.0, True, True, False))
        # D == 512: normal, high-outlier FP32-dot stability, BF16, gate != None, v_head_dim < head_dim
        cases.append((512, 512, 1, 4, torch.float16, [300], 1, True, (-1, -1), 0.0, False, False, False))
        cases.append((512, 512, 1, 4, torch.float16, [257], 1, True, (-1, -1), 0.0, False, True, True))
        cases.append((512, 256, 1, 2, torch.bfloat16, [300], 2, True, (128, 0), 30.0, True, False, False))

    for i, (D, v_hd, n_kvh, gqa, dtype, seqlens, q_len, causal, (wl, wr), softcap, use_sinks, use_gate, high_outlier) in enumerate(cases):
        bsz = len(seqlens)
        n_qh = n_kvh * gqa
        qk, sk, qv, sv, bt, sl_t = populate_nvfp4_cache(
            ext, bsz, seqlens, n_kvh, D, device, seed=100 + i, high_outlier=high_outlier
        )
        g = torch.Generator(device="cpu").manual_seed(500 + i)
        q_f = torch.randn((bsz, q_len, n_qh, D), generator=g) * 0.5
        if high_outlier:
            q_f[:, :, :, :16] *= 40.0
        q = q_f.to(dtype).to(device)
        sinks = (torch.randn((n_qh,), generator=g) * 0.5).float().to(device) if use_sinks else None
        gate = (torch.randn((bsz * q_len, n_qh * D), generator=g) * 0.8).half().to(device) if use_gate else None
        out_buf = torch.empty((bsz, q_len, n_qh, v_hd), dtype=dtype, device=device) if v_hd < D else None
        sm_scale = 1.0 / math.sqrt(D)

        got = ext.nvfp4_paged_attn_decode(
            q, qk, sk, qv, sv, bt, sl_t,
            kv_append_len=0,
            sm_scale=sm_scale,
            causal=causal,
            window_left=wl,
            window_right=wr,
            softcap=softcap,
            sinks=sinks,
            out=out_buf,
            gate=gate,
        )
        k_pool = dequant_nvfp4_pool_fp32(qk, sk, n_kvh, D)
        v_pool = dequant_nvfp4_pool_fp32(qv, sv, n_kvh, D)
        ref = ref_dense_paged_attn_fp32(
            q, k_pool, v_pool, bt, sl_t, 0, sm_scale, causal, wl, wr, softcap, sinks, gate=gate, v_head_dim=v_hd
        )
        tag = f"dense D={D} vd={v_hd} gqa={gqa} {str(dtype).split('.')[-1]} bs={bsz} q={q_len} sl={seqlens[0]}"
        if wl >= 0 or softcap > 0 or use_sinks or use_gate or not causal or high_outlier:
            tag += f" c={int(causal)} w={wl} sc={int(softcap)} s={int(use_sinks)} g={int(use_gate)} ho={int(high_outlier)}"
        check_parity(tag, got, ref, dtype, failures)


def run_qsa_cases(ext: Any, device: torch.device, mode: str, failures: list[str]) -> None:
    print("\n=== 2. QSA Sparse NVFP4 Decode Parity (Sentinels, Duplicates, OOB, D=512, gate, v_hd) ===")
    # Tuple format: (D, v_hd, n_kvh, gqa, dtype, bsz, q_len, sl, k_pad, use_gate, high_outlier)
    if mode == "sanitizer":
        cases = [
            (256, 256, 2, 8, torch.float16, 1, 1, 2048, 256, True, False),
            (256, 128, 2, 8, torch.float16, 1, 1, 1024, 128, False, False),
            (256, 256, 2, 8, torch.bfloat16, 2, 2, 1024, 128, False, False),
            (128, 128, 2, 4, torch.float16, 2, 1, 600, 64, True, False),
            (512, 512, 1, 4, torch.float16, 1, 1, 512, 64, True, True),
            (512, 256, 1, 2, torch.bfloat16, 2, 1, 512, 64, False, False),
        ]
    else:
        cases = [
            (64, 64, 2, 4, torch.float16, 1, 1, 1024, 128, False, False),
            (128, 128, 2, 4, torch.float16, 1, 1, 4096, 512, True, False),
            (128, 128, 2, 8, torch.bfloat16, 3, 2, 2048, 256, False, False),
            (256, 256, 2, 8, torch.float16, 1, 1, 8192, 2080, True, False),
            (256, 128, 2, 8, torch.float16, 1, 1, 2048, 512, False, False),
            (256, 256, 2, 8, torch.float16, 4, 1, 4096, 2080, False, False),
            (256, 256, 2, 8, torch.bfloat16, 2, 4, 2048, 512, True, False),
            (256, 256, 2, 3, torch.float16, 2, 1, 1024, 256, False, False),
            (512, 512, 1, 4, torch.float16, 1, 1, 1024, 128, True, True),
            (512, 256, 1, 2, torch.bfloat16, 2, 1, 1024, 128, False, False),
        ]

    for i, (D, v_hd, n_kvh, gqa, dtype, bsz, q_len, sl, k_pad, use_gate, high_outlier) in enumerate(cases):
        n_qh = n_kvh * gqa
        R = bsz * q_len
        qk, sk, qv, sv, bt, _ = populate_nvfp4_cache(
            ext, bsz, [sl] * bsz, n_kvh, D, device, seed=900 + i, high_outlier=high_outlier
        )
        g = torch.Generator(device="cpu").manual_seed(1200 + i)
        q_f = torch.randn((R, n_qh, D), generator=g) * 0.5
        if high_outlier:
            q_f[:, :, :16] *= 40.0
        q = q_f.to(dtype).to(device)
        gate = (torch.randn((R, n_qh * D), generator=g) * 0.8).half().to(device) if use_gate else None
        out_buf = torch.empty((R, n_qh, v_hd), dtype=dtype, device=device) if v_hd < D else None
        sm_scale = 1.0 / math.sqrt(D)

        # Build adversarial indices: valid tokens, boundary tokens (0, 255, 256, sl-1),
        # duplicates, -1 padding, negative sentinels (-7), and out-of-bounds sentinels (sl + 50000).
        indices = torch.full((R, k_pad), -1, dtype=torch.int32)
        for r in range(R):
            if R > 1 and r == R - 1 and i == 0:
                # Explicitly test an all-(-1) row to verify NaN-free zero output
                continue
            n_valid = max(8, k_pad // 2)
            rand_idx = torch.randint(0, sl, (n_valid,), generator=g, dtype=torch.int32)
            rand_idx[0] = 0
            rand_idx[1] = min(255, sl - 1)
            rand_idx[2] = min(256, sl - 1)
            rand_idx[3] = sl - 1
            rand_idx[4] = rand_idx[0]  # duplicate
            indices[r, :n_valid] = rand_idx
            if n_valid + 3 < k_pad:
                indices[r, n_valid] = -1
                indices[r, n_valid + 1] = -7
                indices[r, n_valid + 2] = sl + 50000
                indices[r, n_valid + 3] = 1_000_000
        indices = indices.to(device)

        got = ext.nvfp4_qsa_sparse_attn(
            q, qk, sk, qv, sv, bt, indices, bsz, q_len, sm_scale,
            out=out_buf, gate=gate,
        )
        k_pool = dequant_nvfp4_pool_fp32(qk, sk, n_kvh, D)
        v_pool = dequant_nvfp4_pool_fp32(qv, sv, n_kvh, D)
        ref = ref_qsa_sparse_attn_fp32(
            q, k_pool, v_pool, bt, indices, bsz, q_len, sm_scale, gate=gate, v_head_dim=v_hd
        )
        tag = f"qsa   D={D} vd={v_hd} gqa={gqa} {str(dtype).split('.')[-1]} bs={bsz} q={q_len} K={k_pad}"
        if use_gate or high_outlier:
            tag += f" g={int(use_gate)} ho={int(high_outlier)}"
        check_parity(tag, got, ref, dtype, failures)


def run_cuda_graph_invariance(ext: Any, device: torch.device, failures: list[str]) -> None:
    print("\n=== 3. Raw CUDA Graph Capture + Replay Invariance (Zero Allocations) ===")
    D, n_kvh, gqa = 256, 2, 8
    n_qh = n_kvh * gqa
    bsz, q_len, sl = 2, 1, 1025
    sm_scale = 1.0 / math.sqrt(D)
    qk, sk, qv, sv, bt, sl_t = populate_nvfp4_cache(ext, bsz, [sl, sl - 100], n_kvh, D, device, seed=2025)

    # --- Dense CUDA Graph ---
    splits = ext.nvfp4_attn_choose_splits(bsz, q_len, n_qh, n_kvh, D, bt.shape[1] * PAGE_SIZE, device.index)
    _, po_n, ml_n = ext.nvfp4_attn_workspace_sizes(bsz, q_len, n_qh, n_kvh, D, splits)
    po = torch.empty((po_n,), dtype=torch.float32, device=device)
    ml = torch.empty((ml_n,), dtype=torch.float32, device=device)
    q_buf = torch.randn((bsz, q_len, n_qh, D), dtype=torch.float16, device=device) * 0.5
    out_buf = torch.empty_like(q_buf)

    s = torch.cuda.Stream(device=device)
    s.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(s):
        ext.nvfp4_paged_attn_decode(
            q_buf, qk, sk, qv, sv, bt, sl_t, 0, sm_scale, True, -1, -1, 0.0, None, out_buf, po, ml, splits
        )
    torch.cuda.current_stream(device).wait_stream(s)

    g_dense = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_dense):
        ext.nvfp4_paged_attn_decode(
            q_buf, qk, sk, qv, sv, bt, sl_t, 0, sm_scale, True, -1, -1, 0.0, None, out_buf, po, ml, splits
        )

    for step, new_sls in enumerate(([512, 257], [0, 1025])):
        q_buf.copy_(torch.randn_like(q_buf) * 0.5)
        sl_t.copy_(torch.tensor(new_sls, dtype=torch.int32, device=device))
        g_dense.replay()
        got_graph = out_buf.clone()
        got_eager = ext.nvfp4_paged_attn_decode(
            q_buf, qk, sk, qv, sv, bt, sl_t, 0, sm_scale, True, -1, -1, 0.0, None, None, po, ml, splits
        )
        ok = torch.equal(got_graph, got_eager) and torch.isfinite(got_graph).all()
        status = "PASS" if ok else "FAIL"
        diff = float((got_graph.float() - got_eager.float()).abs().max().item())
        print(f"[{status}] cuda_graph dense replay step={step} sl={new_sls} | max_diff={diff:.3e}")
        if not ok:
            failures.append(f"cuda_graph dense replay step={step}: max_diff={diff:.3e}")

    # --- QSA Sparse CUDA Graph ---
    k_pad = 256
    qsa_splits = ext.nvfp4_attn_choose_splits(bsz, q_len, n_qh, n_kvh, D, k_pad, device.index)
    _, qpo_n, qml_n = ext.nvfp4_attn_workspace_sizes(bsz, q_len, n_qh, n_kvh, D, qsa_splits)
    qpo = torch.empty((qpo_n,), dtype=torch.float32, device=device)
    qml = torch.empty((qml_n,), dtype=torch.float32, device=device)
    q3_buf = torch.randn((bsz * q_len, n_qh, D), dtype=torch.float16, device=device) * 0.5
    o3_buf = torch.empty_like(q3_buf)
    idx_buf = torch.randint(0, sl - 100, (bsz * q_len, k_pad), dtype=torch.int32, device=device)
    idx_buf[:, k_pad // 2 :] = -1

    with torch.cuda.stream(s):
        ext.nvfp4_qsa_sparse_attn(
            q3_buf, qk, sk, qv, sv, bt, idx_buf, bsz, q_len, sm_scale, o3_buf, qpo, qml, qsa_splits
        )
    torch.cuda.current_stream(device).wait_stream(s)

    g_qsa = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_qsa):
        ext.nvfp4_qsa_sparse_attn(
            q3_buf, qk, sk, qv, sv, bt, idx_buf, bsz, q_len, sm_scale, o3_buf, qpo, qml, qsa_splits
        )

    for step in range(2):
        q3_buf.copy_(torch.randn_like(q3_buf) * 0.5)
        if step == 1:
            idx_buf.fill_(-1)
            idx_buf[0, :32] = torch.arange(32, dtype=torch.int32, device=device)
        g_qsa.replay()
        got_graph = o3_buf.clone()
        got_eager = ext.nvfp4_qsa_sparse_attn(
            q3_buf, qk, sk, qv, sv, bt, idx_buf, bsz, q_len, sm_scale, None, qpo, qml, qsa_splits
        )
        ok = torch.equal(got_graph, got_eager) and torch.isfinite(got_graph).all()
        status = "PASS" if ok else "FAIL"
        diff = float((got_graph.float() - got_eager.float()).abs().max().item())
        print(f"[{status}] cuda_graph qsa   replay step={step} | max_diff={diff:.3e}")
        if not ok:
            failures.append(f"cuda_graph qsa replay step={step}: max_diff={diff:.3e}")


def _make_synthetic_exl3_linear(in_f: int, out_f: int, device: torch.device, seed: int) -> Any:
    """Create a real ExLlamaV3 Linear + LinearEXL3 (with live C++ BC_LinearEXL3) without weights on disk."""
    from exllamav3.modules import Linear
    from exllamav3.modules.quant.exl3 import LinearEXL3

    g = torch.Generator(device="cpu").manual_seed(seed)
    K = 4
    trellis = torch.randint(-32768, 32767, (in_f // 16, out_f // 16, 16 * K), generator=g, dtype=torch.int16).to(device)
    suh = torch.ones((in_f,), dtype=torch.half, device=device)
    svh = torch.full((out_f,), 0.03, dtype=torch.half, device=device)
    lin = Linear(None, f"syn_{seed}", in_f, out_f, qmap=None, out_dtype=torch.half)
    lin.inner = LinearEXL3(None, in_f, out_f, suh=suh, svh=svh, trellis=trellis, out_dtype=torch.half, key=f"syn_{seed}")
    lin.quant_type = "exl3"
    lin.device = device
    return lin


def _build_synthetic_qsa_attention(device: torch.device) -> Any:
    """Build a self-contained ExLlamaV3 Attention + QSAIndexer module backed by real EXL3 projections."""
    from exllamav3.modules import Attention
    from exllamav3.modules.qsa_indexer import QSAIndexer
    from exllamav3.util.rope import RoPE, RopeSettings, RopeStyle

    hidden_size = 512
    head_dim = 128
    num_q_heads = 4
    num_kv_heads = 2
    idx_heads = 3
    idx_head_dim = 64
    compress_ratio = 4
    token_budget = 64  # block_topk=16 -> sparse_threshold = 4*16 + 3 = 67

    rope_settings = RopeSettings(
        head_dim=head_dim,
        rotary_dim=idx_head_dim,
        rope_style=RopeStyle.NEOX,
        rotate_dims=1,
    )
    idx = QSAIndexer(
        config=None,
        key="syn.qsa_indexer",
        hidden_size=hidden_size,
        n_heads=idx_heads,
        kv_heads=1,
        head_dim=idx_head_dim,
        token_budget=token_budget,
        compress_ratio=compress_ratio,
        rms_norm_eps=1e-6,
    )
    idx.index_qk_proj = _make_synthetic_exl3_linear(hidden_size, (idx_heads + 1) * idx_head_dim, device, seed=3101)
    idx.q_layernorm.weight = torch.nn.Parameter(torch.zeros((idx_head_dim,), dtype=torch.half, device=device))
    idx.k_layernorm.weight = torch.nn.Parameter(torch.zeros((idx_head_dim,), dtype=torch.half, device=device))
    idx.q_layernorm.device = device
    idx.k_layernorm.device = device
    idx.device = device

    attn = Attention(
        config=None,
        key="syn.attn",
        layer_idx=0,
        hidden_size=hidden_size,
        head_dim=head_dim,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        rope_settings=rope_settings,
        q_proj=_make_synthetic_exl3_linear(hidden_size, num_q_heads * head_dim, device, seed=3102),
        k_proj=_make_synthetic_exl3_linear(hidden_size, num_kv_heads * head_dim, device, seed=3103),
        v_proj=_make_synthetic_exl3_linear(hidden_size, num_kv_heads * head_dim, device, seed=3104),
        o_proj=_make_synthetic_exl3_linear(num_q_heads * head_dim, hidden_size, device, seed=3105),
        qsa_indexer=idx,
    )
    attn.device = device
    attn.rope = RoPE(device, rope_settings)
    attn.multi_kv = None
    attn.multi_qg = None
    attn.multi_qkv = None
    attn.multi_qkv_bc = None
    attn.q_norm_tensor = None
    attn.k_norm_tensor = None
    attn.norm_eps = 1e-6
    attn.norm_constant_bias = 0.0
    attn.headwise_gate = False
    return attn


def run_bc_qsa_nvfp4_graph_tests(device: torch.device, failures: list[str]) -> None:
    """
    Test full C++ BC_Attention QSA NVFP4 graph capture + replay across:
      - bsz=1 (q_len=1 and q_len=4) crossing sparse_threshold + dynamic block-table width growth
      - bsz=2 (q_len=1 and q_len=2) with heterogeneous seqlens (below & above sparse_threshold)
        + dynamic block-table width growth
    Verifies both numerical parity vs eager path AND live graph capture in bca.slot_widths.
    Runs in BOTH --mode all and --mode sanitizer (all 4 compute-sanitizer tools!).
    """
    import exllamav3.modules.attn as attn_mod
    from exllamav3.cache.qsa import CacheLayer_qsa_nvfp4

    print("\n=== 4. BC_Attention QSA NVFP4 Graph Capture + Replay + Dynamic BT Growth ===")
    os.environ["EXL3_NVFP4_FUSED"] = "1"
    attn = _build_synthetic_qsa_attention(device)

    scenarios = [
        ("bc_qsa_nvfp4 bsz=1 q=1", 1, 1, [96]),
        ("bc_qsa_nvfp4 bsz=1 q=4", 1, 4, [96]),
        ("bc_qsa_nvfp4 bsz=2 q=1", 2, 1, [12, 96]),
        ("bc_qsa_nvfp4 bsz=2 q=2", 2, 2, [12, 96]),
    ]

    for sc_idx, (label, bsz, q_len, init_lens) in enumerate(scenarios):
        g = torch.Generator(device="cpu").manual_seed(4200 + sc_idx)
        base_pages = max(2, (max(init_lens) + 32 + PAGE_SIZE - 1) // PAGE_SIZE)
        # Allocate extra spare pages so dynamic block-table width growth stays in-bounds
        total_pages = bsz * (base_pages + 2)
        total_tokens = total_pages * PAGE_SIZE
        layer = CacheLayer_qsa_nvfp4(None, attn, cache_id=0, max_num_tokens=total_tokens)
        layer.alloc(device)
        attn.bc_attn.pop(id(layer), None)

        bt_base = torch.arange(bsz * base_pages, dtype=torch.int32, device=device).view(bsz, base_pages).contiguous()
        bt_extra = torch.arange(bsz * base_pages, total_pages, dtype=torch.int32, device=device).view(bsz, 2).contiguous()

        # Eager prefill per batch row to populate NVFP4 cache + QSA raw/pooled planes
        for b, L in enumerate(init_lens):
            if L <= 0:
                continue
            xb = (torch.randn((1, L, attn.hidden_size), generator=g) * 0.5).half().to(device)
            bt_b = bt_base[b : b + 1].contiguous()
            attn.forward(xb, {
                "attn_mode": "flash_attn",
                "cache": layer,
                "block_table": bt_b,
                "cache_seqlens": torch.tensor([0], dtype=torch.int32),
                "positions": torch.tensor([0], dtype=torch.int32),
                "causal": True,
                "batch_shape": (1, total_tokens),
            })

        cur = list(init_lens)
        max_rel = 0.0
        max_abs = 0.0
        # 4 steps: step 0 = eager C++ warmup, step 1 = CUDA Graph capture,
        #          step 2 = CUDA Graph replay, step 3 = replay with dynamic block-table width growth!
        for step in range(4):
            xt = (torch.randn((bsz, q_len, attn.hidden_size), generator=g) * 0.5).half().to(device)
            sl_cpu = torch.tensor(cur, dtype=torch.int32)
            bt_step = torch.cat([bt_base, bt_extra], dim=1).contiguous() if step == 3 else bt_base

            def _mk_params() -> dict[str, Any]:
                return {
                    "attn_mode": "flash_attn",
                    "cache": layer,
                    "block_table": bt_step,
                    "cache_seqlens": sl_cpu,
                    "positions": sl_cpu,
                    "causal": True,
                    "batch_shape": (bsz, total_tokens),
                }

            prev_bc = attn_mod._bc_attn_enable
            try:
                attn_mod._bc_attn_enable = False
                o_eager = attn.forward(xt, _mk_params()).clone()
            finally:
                attn_mod._bc_attn_enable = prev_bc

            o_bc = attn.forward(xt, _mk_params()).clone()
            diff = (o_bc.float() - o_eager.float()).abs()
            step_abs = float(diff.max().item())
            denom = max(float(o_eager.float().norm().item()), 1e-6)
            step_rel = float(diff.norm().item() / denom)
            max_abs = max(max_abs, step_abs)
            max_rel = max(max_rel, step_rel)
            if not torch.isfinite(o_bc).all():
                failures.append(f"{label} step={step}: non-finite BC_Attention output")
            cur = [l + q_len for l in cur]

        bca = attn.bc_attn.get(id(layer))
        captured = (bca is not None) and ((bsz, q_len, 1) in bca.slot_widths)
        ok = captured and (max_rel < 0.05)
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {label:44s} | captured={captured} | max_abs={max_abs:.3e} | max_rfn={max_rel:.3e}")
        if not ok:
            failures.append(f"{label}: captured={captured}, max_abs={max_abs:.3e}, max_rfn={max_rel:.3e}")

        attn.bc_attn.pop(id(layer), None)
        layer.free()
        del layer


def run_fp64_vs_pr738_parity(ext: Any, device: torch.device, failures: list[str]) -> list[dict[str, Any]]:
    """
    Compare BOTH our fused SM120 NVFP4 kernel AND PR #738's unfused FP16 Triton path
    against an independent FP64 exact dequant reference across normal + high-outlier inputs.
    """
    from exllamav3.cache import CacheLayer_nvfp4
    from exllamav3.modules.attention_fn import attn_dispatch

    print("\n=== 5. FP64 Exact Reference: Ours Fused SM120 vs PR #738 Unfused FP16 ===")
    records: list[dict[str, Any]] = []
    cases = [
        ("dense_D128_gqa4_normal", 2, 1025, 32, 8, 128, False),
        ("dense_D256_gqa8_normal", 2, 2049, 16, 2, 256, False),
        ("dense_D128_gqa4_high_outlier", 2, 1025, 32, 8, 128, True),
        ("dense_D256_gqa8_high_outlier", 2, 2049, 16, 2, 256, True),
        ("dense_D512_gqa4_high_outlier", 2, 513, 4, 1, 512, True),
    ]
    for idx, (label, bsz, sl, n_qh, n_kvh, hd, high_outlier) in enumerate(cases):
        g = torch.Generator(device="cpu").manual_seed(9000 + idx)
        pages_per_seq = (sl + 1 + PAGE_SIZE - 1) // PAGE_SIZE
        max_num_tokens = bsz * pages_per_seq * PAGE_SIZE
        bt = torch.arange(bsz * pages_per_seq, dtype=torch.int32, device=device).view(bsz, pages_per_seq).contiguous()
        attn_ns = SimpleNamespace(num_q_heads=n_qh, num_kv_heads=n_kvh, head_dim=hd, sm_scale=1.0 / math.sqrt(hd))
        layer = CacheLayer_nvfp4(None, attn_ns, 0, max_num_tokens)
        layer.alloc(device)

        k_all = torch.randn((bsz, sl, n_kvh, hd), generator=g, dtype=torch.float32) * 0.5
        v_all = torch.randn((bsz, sl, n_kvh, hd), generator=g, dtype=torch.float32) * 0.5
        q = torch.randn((bsz, 1, n_qh, hd), generator=g, dtype=torch.float32) * 0.5
        if high_outlier:
            k_all[:, :, :, 0] *= 20.0
            k_all[:, :, :, hd // 2] *= -15.0
            v_all[:, :, :, 1] *= 25.0
            q[:, :, :, 0] *= 12.0
            k_all[:, sl // 3, :, :] *= 4.0

        k_h = k_all.to(device=device, dtype=torch.float16).contiguous()
        v_h = v_all.to(device=device, dtype=torch.float16).contiguous()
        q_h = q.to(device=device, dtype=torch.float16).contiguous()
        sl_zero = torch.zeros((bsz,), dtype=torch.int32, device=device)
        layer.update_kv_direct(sl_zero, bt, k_h, v_h, sl)
        seqlens_full = torch.full((bsz,), sl, dtype=torch.int32, device=device)
        sm_scale = 1.0 / math.sqrt(hd)

        # Independent FP64 exact dequant + FP64 exact attention reference
        k_pool64 = dequant_nvfp4_pool_fp32(layer.qk, layer.sk, n_kvh, hd).double()
        v_pool64 = dequant_nvfp4_pool_fp32(layer.qv, layer.sv, n_kvh, hd).double()
        gqa = n_qh // n_kvh
        ref64 = torch.zeros((bsz, 1, n_qh, hd), dtype=torch.float64, device=device)
        for b in range(bsz):
            kb = gather_dense_kv_fp32(k_pool64, bt, b, sl).repeat_interleave(gqa, dim=1)
            vb = gather_dense_kv_fp32(v_pool64, bt, b, sl).repeat_interleave(gqa, dim=1)
            qb = q_h[b].double()
            scores = torch.einsum("qhd,khd->hqk", qb, kb) * sm_scale
            probs = torch.softmax(scores, dim=-1)
            ref64[b] = torch.einsum("hqk,khd->qhd", probs, vb)

        out_ours = ext.nvfp4_paged_attn_decode(
            q_h, layer.qk, layer.sk, layer.qv, layer.sv, bt, seqlens_full, 0,
            sm_scale, True, -1, -1, 0.0, None, None, None, None, 0,
        )
        os.environ["EXL3_NVFP4_FUSED"] = "0"
        dcache: dict[str, Any] = {}
        seqlens_pre = torch.full((bsz,), sl - 1, dtype=torch.int32, device=device)
        out_pr738 = attn_dispatch(
            q_h, k_h[:, -1:].contiguous(), v_h[:, -1:].contiguous(),
            cache=layer, block_table=bt, cache_seqlens=seqlens_pre,
            causal=True, sm_scale=sm_scale, dispatch_cache=dcache,
        )
        os.environ["EXL3_NVFP4_FUSED"] = "1"

        m_ours = compute_metrics(out_ours, ref64)
        m_pr738 = compute_metrics(out_pr738, ref64)
        m_cross = compute_metrics(out_ours, out_pr738)
        rec = {
            "case": label,
            "bsz": bsz,
            "sl": sl,
            "head_dim": hd,
            "gqa": gqa,
            "high_outlier": high_outlier,
            "ours_vs_fp64": m_ours,
            "pr738_vs_fp64": m_pr738,
            "ours_vs_pr738": m_cross,
        }
        records.append(rec)
        ok = torch.isfinite(out_ours).all() and m_ours["cos_sim"] >= 0.9999
        status = "PASS" if ok else "FAIL"
        print(
            f"[{status}] {label:32s} | ours_vs_fp64(max={m_ours['max_abs']:.3e}, rmse={m_ours['rmse']:.3e}, cos={m_ours['cos_sim']:.6f}) "
            f"| pr738_vs_fp64(max={m_pr738['max_abs']:.3e}, rmse={m_pr738['rmse']:.3e}, cos={m_pr738['cos_sim']:.6f})"
        )
        if not ok:
            failures.append(f"fp64_parity {label}: ours_vs_fp64={m_ours}")
        layer.free()
        del layer, k_pool64, v_pool64
        torch.cuda.empty_cache()

    return records


def main() -> int:
    parser = argparse.ArgumentParser(description="Campaign 02 NVFP4 parity and sanitizer verification")
    parser.add_argument("--mode", choices=("all", "sanitizer"), default="all")
    parser.add_argument("--exl3-dir", default="/tmp/kernellab-c02-exl3")
    parser.add_argument("--out", default="", help="Optional JSON output path for parity report")
    args = parser.parse_args()

    if os.path.isdir(args.exl3_dir) and args.exl3_dir not in sys.path:
        sys.path.insert(0, args.exl3_dir)

    if not torch.cuda.is_available():
        print("ERROR: CUDA GPU required to run parity/sanitizer verification.", file=sys.stderr)
        return 1

    from exllamav3.ext import exllamav3_ext as ext

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    print(f"Device: {props.name} (sm_{props.major}{props.minor}, {props.multi_processor_count} SMs)")
    print(f"Mode:   {args.mode}")

    t0 = time.time()
    failures: list[str] = []
    fp64_records: list[dict[str, Any]] = []

    with torch.inference_mode():
        run_dense_cases(ext, device, args.mode, failures)
        run_qsa_cases(ext, device, args.mode, failures)
        run_cuda_graph_invariance(ext, device, failures)
        run_bc_qsa_nvfp4_graph_tests(device, failures)
        if args.mode == "all":
            fp64_records = run_fp64_vs_pr738_parity(ext, device, failures)
        torch.cuda.synchronize(device)

    elapsed = time.time() - t0
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "device": props.name,
                    "mode": args.mode,
                    "elapsed_s": round(elapsed, 2),
                    "failures": failures,
                    "fp64_vs_pr738": fp64_records,
                },
                f,
                indent=2,
            )
        print(f"Saved parity report to {args.out}")
    print(f"\nCompleted in {elapsed:.2f}s | failures={len(failures)}")
    if failures:
        print("FAILURES:")
        for f in failures:
            print("  -", f)
        return 1
    print("PASS: All numerical parity and CUDA Graph invariance checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
