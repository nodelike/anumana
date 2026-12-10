"""GDN Recurrent Decode Gen2 Island 2: BLOCK_V=32 + Algebraic Overlap + Streaming evict_first + num_warps=8."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _gdn_recurrent_g2_i2_bv32_alg_kernel(
    q_ptr, k_ptr, v_ptr, g_ptr, beta_ptr, h_in_ptr, h_out_ptr, o_ptr, cu_seqlens_ptr,
    stride_qb, stride_qt, stride_qh, stride_qd,
    stride_kb, stride_kt, stride_kh, stride_kd,
    stride_vb, stride_vt, stride_vh, stride_vd,
    stride_gb, stride_gt, stride_gh,
    stride_bb, stride_bt, stride_bh,
    stride_hb, stride_hh, stride_hk, stride_hv,
    stride_ob, stride_ot, stride_oh, stride_od,
    T, H, D, scale,
    HAS_INITIAL_STATE: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    IS_SINGLE_STEP: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_v = tl.program_id(1)
    seq_idx = pid_bh // H
    head_idx = pid_bh % H

    offs_k = tl.arange(0, BLOCK_K)
    offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
    mask_k = offs_k < D
    mask_v = offs_v < D
    mask_kv = mask_k[:, None] & mask_v[None, :]

    h_in_ptrs = h_in_ptr + seq_idx * stride_hb + head_idx * stride_hh + offs_k[:, None] * stride_hk + offs_v[None, :] * stride_hv
    if HAS_INITIAL_STATE:
        h_tile = tl.load(h_in_ptrs, mask=mask_kv, other=0.0, eviction_policy="evict_first").to(tl.float32)
    else:
        h_tile = tl.zeros((BLOCK_K, BLOCK_V), dtype=tl.float32)

    if IS_SINGLE_STEP:
        b_idx = seq_idx
        q_vec = tl.load(q_ptr + b_idx * stride_qb + head_idx * stride_qh + offs_k * stride_qd, mask=mask_k, other=0.0, eviction_policy="evict_last").to(tl.float32)
        k_vec = tl.load(k_ptr + b_idx * stride_kb + head_idx * stride_kh + offs_k * stride_kd, mask=mask_k, other=0.0, eviction_policy="evict_last").to(tl.float32)
        v_vec = tl.load(v_ptr + b_idx * stride_vb + head_idx * stride_vh + offs_v * stride_vd, mask=mask_v, other=0.0, eviction_policy="evict_first").to(tl.float32)

        if USE_QK_L2NORM:
            q_vec = q_vec * tl.rsqrt(tl.sum(q_vec * q_vec, axis=0) + 1e-6)
            k_vec = k_vec * tl.rsqrt(tl.sum(k_vec * k_vec, axis=0) + 1e-6)
        q_vec = q_vec * scale

        g_val = tl.load(g_ptr + b_idx * stride_gb + head_idx * stride_gh, eviction_policy="evict_last").to(tl.float32)
        b_val = tl.load(beta_ptr + b_idx * stride_bb + head_idx * stride_bh, eviction_policy="evict_last").to(tl.float32)
        decay = tl.where(g_val <= -88.0, 0.0, tl.exp(g_val))

        h_tile = h_tile * decay
        v_pred = tl.sum(h_tile * k_vec[:, None], axis=0)
        o_base = tl.sum(h_tile * q_vec[:, None], axis=0)
        qk_dot = tl.sum(q_vec * k_vec, axis=0)

        delta = b_val * (v_vec - v_pred)
        o_vec = o_base + qk_dot * delta
        tl.store(o_ptr + b_idx * stride_ob + head_idx * stride_oh + offs_v * stride_od, o_vec.to(o_ptr.dtype.element_ty), mask=mask_v)
        h_tile = h_tile + k_vec[:, None] * delta[None, :]
    else:
        if IS_VARLEN:
            bos = tl.load(cu_seqlens_ptr + seq_idx)
            eos = tl.load(cu_seqlens_ptr + seq_idx + 1)
            b_idx = 0
        else:
            bos = 0
            eos = T
            b_idx = seq_idx
        for t in range(bos, eos):
            q_vec = tl.load(q_ptr + b_idx * stride_qb + t * stride_qt + head_idx * stride_qh + offs_k * stride_qd, mask=mask_k, other=0.0).to(tl.float32)
            k_vec = tl.load(k_ptr + b_idx * stride_kb + t * stride_kt + head_idx * stride_kh + offs_k * stride_kd, mask=mask_k, other=0.0).to(tl.float32)
            v_vec = tl.load(v_ptr + b_idx * stride_vb + t * stride_vt + head_idx * stride_vh + offs_v * stride_vd, mask=mask_v, other=0.0).to(tl.float32)
            if USE_QK_L2NORM:
                q_vec = q_vec * tl.rsqrt(tl.sum(q_vec * q_vec, axis=0) + 1e-6)
                k_vec = k_vec * tl.rsqrt(tl.sum(k_vec * k_vec, axis=0) + 1e-6)
            q_vec = q_vec * scale
            g_val = tl.load(g_ptr + b_idx * stride_gb + t * stride_gt + head_idx * stride_gh).to(tl.float32)
            b_val = tl.load(beta_ptr + b_idx * stride_bb + t * stride_bt + head_idx * stride_bh).to(tl.float32)
            decay = tl.where(g_val <= -88.0, 0.0, tl.exp(g_val))
            h_tile = h_tile * decay
            v_pred = tl.sum(h_tile * k_vec[:, None], axis=0)
            delta = b_val * (v_vec - v_pred)
            h_tile = h_tile + k_vec[:, None] * delta[None, :]
            o_vec = tl.sum(h_tile * q_vec[:, None], axis=0)
            tl.store(o_ptr + b_idx * stride_ob + t * stride_ot + head_idx * stride_oh + offs_v * stride_od, o_vec.to(o_ptr.dtype.element_ty), mask=mask_v)

    h_out_ptrs = h_out_ptr + seq_idx * stride_hb + head_idx * stride_hh + offs_k[:, None] * stride_hk + offs_v[None, :] * stride_hv
    tl.store(h_out_ptrs, h_tile, mask=mask_kv, eviction_policy="evict_first")


def gdn_recurrent_decode(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *,
    g: torch.Tensor, beta: torch.Tensor,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = True,
    use_qk_l2norm_in_kernel: bool = True,
    scale: Optional[float] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    is_varlen = cu_seqlens is not None
    if is_varlen:
        B_seq, T, H, D = int(cu_seqlens.numel()) - 1, int(q.shape[1]), int(q.shape[2]), int(q.shape[3])
    else:
        B_seq, T, H, D = int(q.shape[0]), int(q.shape[1]), int(q.shape[2]), int(q.shape[3])

    d_scale = (D ** -0.5) if scale is None else float(scale)
    out = torch.empty(v.shape, dtype=v.dtype, device=v.device)
    final_state = torch.empty((B_seq, H, D, D), dtype=torch.float32, device=q.device)

    has_init = initial_state is not None
    h_in = (initial_state if (initial_state.dtype == torch.float32 and initial_state.is_contiguous()) else initial_state.to(torch.float32).contiguous()) if has_init else final_state
    cu_arg = cu_seqlens.to(torch.int64).contiguous() if is_varlen else final_state
    is_single = (not is_varlen) and (T == 1)

    BLOCK_K = triton.next_power_of_2(D)
    BLOCK_V = 32 if D >= 64 else triton.next_power_of_2(D)
    grid = (B_seq * H, triton.cdiv(D, BLOCK_V))

    _gdn_recurrent_g2_i2_bv32_alg_kernel[grid](
        q, k, v, g, beta, h_in, final_state, out, cu_arg,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        g.stride(0), g.stride(1), g.stride(2),
        beta.stride(0), beta.stride(1), beta.stride(2),
        final_state.stride(0), final_state.stride(1), final_state.stride(2), final_state.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        T, H, D, d_scale,
        HAS_INITIAL_STATE=has_init, USE_QK_L2NORM=use_qk_l2norm_in_kernel,
        IS_VARLEN=is_varlen, IS_SINGLE_STEP=is_single,
        BLOCK_K=BLOCK_K, BLOCK_V=BLOCK_V,
        num_warps=8, num_stages=2,
    )
    return out, (final_state if output_final_state else None)
