"""Iteration-0 Pure-Triton Seed Kernel: Fused 4-bit Block-Scaled Paged KV Decode (sm_120).

Implements fused on-the-fly dequantization of 4-bit E2M1 and affine4 (group-16)
paged KV caches with GQA head mapping, shuffled block tables, exact tail-slot
masking for uneven sequence lengths, and numerically stable online FP32 softmax.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _dequant_nibble_e2m1(code):
    sign = tl.where((code & 8) != 0, -1.0, 1.0)
    mag = code & 7
    val = tl.where(
        mag == 0,
        0.0,
        tl.where(
            mag == 1,
            0.5,
            tl.where(
                mag == 2,
                1.0,
                tl.where(
                    mag == 3,
                    1.5,
                    tl.where(
                        mag == 4,
                        2.0,
                        tl.where(mag == 5, 3.0, tl.where(mag == 6, 4.0, 6.0)),
                    ),
                ),
            ),
        ),
    )
    return sign * val


@triton.jit
def _kv4_paged_decode_kernel(
    q_ptr,
    k_pack_ptr,
    v_pack_ptr,
    k_sf_ptr,
    v_sf_ptr,
    k_z_ptr,
    v_z_ptr,
    bt_ptr,
    seq_lens_ptr,
    o_ptr,
    stride_qb,
    stride_qh,
    stride_qd,
    stride_kp,
    stride_kt,
    stride_kh,
    stride_kd,
    stride_vp,
    stride_vt,
    stride_vh,
    stride_vd,
    stride_ksp,
    stride_kst,
    stride_ksh,
    stride_ksg,
    stride_vsp,
    stride_vst,
    stride_vsh,
    stride_vsg,
    stride_btb,
    stride_btp,
    stride_ob,
    stride_oh,
    stride_od,
    H_q,
    GQA_RATIO,
    PAGE_SIZE,
    HALF_D,
    sm_scale,
    IS_E2M1: tl.constexpr,
    HAS_ZEROS: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    pid = tl.program_id(0)
    b_idx = pid // H_q
    hq_idx = pid % H_q
    hkv_idx = hq_idx // GQA_RATIO

    seq_len = tl.load(seq_lens_ptr + b_idx)
    offs_half = tl.arange(0, BLOCK_HALF)
    mask_half = offs_half < HALF_D
    offs_even = offs_half * 2
    offs_odd = offs_even + 1
    offs_grp = offs_half >> 3  # group_size=16 -> 8 packed bytes per group

    q_even = tl.load(
        q_ptr + b_idx * stride_qb + hq_idx * stride_qh + offs_even * stride_qd,
        mask=mask_half,
        other=0.0,
    ).to(tl.float32)
    q_odd = tl.load(
        q_ptr + b_idx * stride_qb + hq_idx * stride_qh + offs_odd * stride_qd,
        mask=mask_half,
        other=0.0,
    ).to(tl.float32)

    m_i = -float("inf")
    l_i = 0.0
    acc_even = tl.zeros((BLOCK_HALF,), dtype=tl.float32)
    acc_odd = tl.zeros((BLOCK_HALF,), dtype=tl.float32)

    for t in range(0, seq_len):
        logical_page = t // PAGE_SIZE
        page_off = t - logical_page * PAGE_SIZE
        phys_page = tl.load(bt_ptr + b_idx * stride_btb + logical_page * stride_btp)

        k_byte = tl.load(
            k_pack_ptr + phys_page * stride_kp + page_off * stride_kt + hkv_idx * stride_kh + offs_half * stride_kd,
            mask=mask_half,
            other=0,
        ).to(tl.int32)
        k_sf = tl.load(
            k_sf_ptr + phys_page * stride_ksp + page_off * stride_kst + hkv_idx * stride_ksh + offs_grp * stride_ksg,
            mask=mask_half,
            other=0.0,
        ).to(tl.float32)

        k_lo = k_byte & 15
        k_hi = (k_byte >> 4) & 15
        if IS_E2M1:
            k_even = _dequant_nibble_e2m1(k_lo) * k_sf
            k_odd = _dequant_nibble_e2m1(k_hi) * k_sf
        else:
            if HAS_ZEROS:
                k_z = tl.load(
                    k_z_ptr + phys_page * stride_ksp + page_off * stride_kst + hkv_idx * stride_ksh + offs_grp * stride_ksg,
                    mask=mask_half,
                    other=0.0,
                ).to(tl.float32)
            else:
                k_z = 0.0
            k_even = (k_lo.to(tl.float32) - 8.0) * k_sf + k_z
            k_odd = (k_hi.to(tl.float32) - 8.0) * k_sf + k_z

        qk = tl.sum(q_even * k_even + q_odd * k_odd, axis=0) * sm_scale
        m_new = tl.maximum(m_i, qk)
        safe_diff = tl.where(m_i == -float("inf"), -1e9, m_i - m_new)
        alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(safe_diff))
        p_t = tl.exp(qk - m_new)
        l_i = l_i * alpha + p_t

        v_byte = tl.load(
            v_pack_ptr + phys_page * stride_vp + page_off * stride_vt + hkv_idx * stride_vh + offs_half * stride_vd,
            mask=mask_half,
            other=0,
        ).to(tl.int32)
        v_sf = tl.load(
            v_sf_ptr + phys_page * stride_vsp + page_off * stride_vst + hkv_idx * stride_vsh + offs_grp * stride_vsg,
            mask=mask_half,
            other=0.0,
        ).to(tl.float32)

        v_lo = v_byte & 15
        v_hi = (v_byte >> 4) & 15
        if IS_E2M1:
            v_even = _dequant_nibble_e2m1(v_lo) * v_sf
            v_odd = _dequant_nibble_e2m1(v_hi) * v_sf
        else:
            if HAS_ZEROS:
                v_z = tl.load(
                    v_z_ptr + phys_page * stride_vsp + page_off * stride_vst + hkv_idx * stride_vsh + offs_grp * stride_vsg,
                    mask=mask_half,
                    other=0.0,
                ).to(tl.float32)
            else:
                v_z = 0.0
            v_even = (v_lo.to(tl.float32) - 8.0) * v_sf + v_z
            v_odd = (v_hi.to(tl.float32) - 8.0) * v_sf + v_z

        acc_even = acc_even * alpha + p_t * v_even
        acc_odd = acc_odd * alpha + p_t * v_odd
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out_even = (acc_even * inv_l).to(o_ptr.dtype.element_ty)
    out_odd = (acc_odd * inv_l).to(o_ptr.dtype.element_ty)

    tl.store(o_ptr + b_idx * stride_ob + hq_idx * stride_oh + offs_even * stride_od, out_even, mask=mask_half)
    tl.store(o_ptr + b_idx * stride_ob + hq_idx * stride_oh + offs_odd * stride_od, out_odd, mask=mask_half)


def kv4_paged_decode(
    q: torch.Tensor,
    k_cache_packed: torch.Tensor,
    v_cache_packed: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    k_zeros: Optional[torch.Tensor] = None,
    v_zeros: Optional[torch.Tensor] = None,
    sm_scale: Optional[float] = None,
    quant_mode: str = "e2m1",
) -> torch.Tensor:
    """Pure-Triton 4-bit block-scaled paged KV-cache GQA decode entrypoint."""
    B, H_q, D = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    page_size = int(k_cache_packed.shape[1])
    H_kv = int(k_cache_packed.shape[2])
    half_d = D // 2
    gqa_ratio = H_q // H_kv
    scale = (D ** -0.5) if sm_scale is None else float(sm_scale)

    out = torch.empty((B, H_q, D), dtype=q.dtype, device=q.device)
    is_e2m1 = quant_mode == "e2m1"
    has_zeros = (not is_e2m1) and (k_zeros is not None) and (v_zeros is not None)
    kz_arg = k_zeros if has_zeros else k_scales
    vz_arg = v_zeros if has_zeros else v_scales

    BLOCK_HALF = triton.next_power_of_2(half_d)
    grid = (B * H_q,)

    _kv4_paged_decode_kernel[grid](
        q,
        k_cache_packed,
        v_cache_packed,
        k_scales,
        v_scales,
        kz_arg,
        vz_arg,
        block_tables,
        seq_lens,
        out,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache_packed.stride(0),
        k_cache_packed.stride(1),
        k_cache_packed.stride(2),
        k_cache_packed.stride(3),
        v_cache_packed.stride(0),
        v_cache_packed.stride(1),
        v_cache_packed.stride(2),
        v_cache_packed.stride(3),
        k_scales.stride(0),
        k_scales.stride(1),
        k_scales.stride(2),
        k_scales.stride(3),
        v_scales.stride(0),
        v_scales.stride(1),
        v_scales.stride(2),
        v_scales.stride(3),
        block_tables.stride(0),
        block_tables.stride(1),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        H_q,
        gqa_ratio,
        page_size,
        half_d,
        scale,
        IS_E2M1=is_e2m1,
        HAS_ZEROS=has_zeros,
        BLOCK_HALF=BLOCK_HALF,
        num_warps=4,
    )
    return out
