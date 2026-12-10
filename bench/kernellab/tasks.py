"""Target operator specifications, sm_120 hardware roofline constants, and FP32 references.

All hardware roofline constants and Iteration-0 baseline numbers are grounded in
live measurements on NVIDIA RTX PRO 6000 Blackwell Server Edition (sm_120) recorded
in /tmp/klab-probe/iter0_baseline.json.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ._tensor import (
    HAS_TORCH,
    MiniTensor,
    is_torch_tensor,
    make_full,
    make_randn,
    make_uniform,
    tensor_clone,
    tensor_element_size,
    tensor_from_flat,
    tensor_shape,
    tensor_to_flat_floats,
    torch,
)

# ---------------------------------------------------------------------------
# Verified Live Hardware Roofline Constants (RTX PRO 6000 Blackwell, sm_120)
# ---------------------------------------------------------------------------

SM120_GPU_NAME = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
SM120_COMPUTE_CAPABILITY = "sm_120"
SM120_SM_COUNT = 188
SM120_MAX_SM_CLOCK_MHZ = 2430
SM120_MAX_MEM_CLOCK_MHZ = 12481
SM120_MEM_BUS_WIDTH_BITS = 512
SM120_L2_CACHE_BYTES = 134_217_728  # 128 MiB
SM120_L2_FLUSH_BYTES = 256 * 1024 * 1024  # 256 MiB (2x L2)
SM120_SMEM_PER_BLOCK_OPTIN_BYTES = 101_376
SM120_SMEM_PER_SM_BYTES = 102_400
SM120_REGS_PER_SM = 65_536
SM120_MAX_THREADS_PER_SM = 1_536
SM120_WARP_SIZE = 32
SM120_POWER_LIMIT_W = 600.0

GDDR7_THEORETICAL_GBS = 1597.57
GDDR7_STREAMING_ROOFLINE_GBS = 1454.34  # Verified 1024 MiB torch copy median
BF16_ROOFLINE_TFLOPS = 396.8  # Verified 8192^3 BF16 GEMM median (396.79)
FP8_ROOFLINE_TFLOPS = 691.4  # Verified 8192^3 FP8 GEMM median (691.39)

SM120_SPECS: Dict[str, Any] = {
    "gpu_name": SM120_GPU_NAME,
    "compute_capability": SM120_COMPUTE_CAPABILITY,
    "sm_count": SM120_SM_COUNT,
    "max_sm_clock_mhz": SM120_MAX_SM_CLOCK_MHZ,
    "max_mem_clock_mhz": SM120_MAX_MEM_CLOCK_MHZ,
    "mem_bus_width_bits": SM120_MEM_BUS_WIDTH_BITS,
    "l2_cache_bytes": SM120_L2_CACHE_BYTES,
    "l2_flush_bytes": SM120_L2_FLUSH_BYTES,
    "smem_per_block_optin_bytes": SM120_SMEM_PER_BLOCK_OPTIN_BYTES,
    "smem_per_sm_bytes": SM120_SMEM_PER_SM_BYTES,
    "regs_per_sm": SM120_REGS_PER_SM,
    "max_threads_per_sm": SM120_MAX_THREADS_PER_SM,
    "warp_size": SM120_WARP_SIZE,
    "power_limit_w": SM120_POWER_LIMIT_W,
    "gddr7_theoretical_gbs": GDDR7_THEORETICAL_GBS,
    "gddr7_streaming_roofline_gbs": GDDR7_STREAMING_ROOFLINE_GBS,
    "bf16_roofline_tflops": BF16_ROOFLINE_TFLOPS,
    "fp8_roofline_tflops": FP8_ROOFLINE_TFLOPS,
}

# Verified E2M1 4-bit floating-point lookup table (16 codes, OCP MXFP4 / NVFP4)
E2M1_LUT: Tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
E2M1_MAX_VAL = 6.0
KV4_GROUP_SIZE = 16


# ---------------------------------------------------------------------------
# Task 1: Pure FP32 Golden Reference for Gated DeltaNet Recurrent Decode
# ---------------------------------------------------------------------------

def _gdn_recurrent_ref_torch(
    q: Any,
    k: Any,
    v: Any,
    *,
    g: Any,
    beta: Any,
    initial_state: Any = None,
    output_final_state: bool = True,
    use_qk_l2norm_in_kernel: bool = True,
    scale: Optional[float] = None,
    cu_seqlens: Any = None,
) -> Tuple[Any, Any]:
    assert torch is not None
    orig_dtype = q.dtype
    device = q.device

    qf = q.float()
    kf = k.float()
    vf = v.float()
    gf = g.float()
    bf = beta.float()

    if cu_seqlens is not None:
        # Varlen packed layout: q, k, v are [1, TotalT, H, D]; g, beta are [1, TotalT, H]
        _, total_t, H, D = qf.shape
        N = int(cu_seqlens.numel()) - 1
        d_scale = (D ** -0.5) if scale is None else float(scale)
        if initial_state is not None:
            h = initial_state.float().clone()
        else:
            h = torch.zeros((N, H, D, D), dtype=torch.float32, device=device)
        out = torch.empty((1, total_t, H, D), dtype=torch.float32, device=device)
        cu_list = [int(x) for x in cu_seqlens.detach().cpu().tolist()]
        for n in range(N):
            bos, eos = cu_list[n], cu_list[n + 1]
            hn = h[n]  # [H, D, D]
            for t in range(bos, eos):
                qt = qf[0, t]  # [H, D]
                kt = kf[0, t]
                vt = vf[0, t]
                if use_qk_l2norm_in_kernel:
                    qt = qt / torch.sqrt((qt * qt).sum(dim=-1, keepdim=True) + 1e-6)
                    kt = kt / torch.sqrt((kt * kt).sum(dim=-1, keepdim=True) + 1e-6)
                qt = qt * d_scale
                gt = gf[0, t]  # [H]
                decay = torch.where(
                    gt <= -88.0,
                    torch.zeros_like(gt),
                    torch.exp(gt),
                )
                hn = hn * decay[:, None, None]
                v_pred = torch.einsum("hd,hdv->hv", kt, hn)
                delta = bf[0, t][:, None] * (vt - v_pred)
                hn = hn + kt[:, :, None] * delta[:, None, :]
                out[0, t] = torch.einsum("hd,hdv->hv", qt, hn)
            h[n] = hn
        return out.to(orig_dtype), (h if output_final_state else None)

    B, T, H, D = qf.shape
    d_scale = (D ** -0.5) if scale is None else float(scale)
    if initial_state is not None:
        h = initial_state.float().clone()
    else:
        h = torch.zeros((B, H, D, D), dtype=torch.float32, device=device)

    out = torch.empty((B, T, H, D), dtype=torch.float32, device=device)
    for t in range(T):
        qt = qf[:, t]  # [B, H, D]
        kt = kf[:, t]
        vt = vf[:, t]
        if use_qk_l2norm_in_kernel:
            qt = qt / torch.sqrt((qt * qt).sum(dim=-1, keepdim=True) + 1e-6)
            kt = kt / torch.sqrt((kt * kt).sum(dim=-1, keepdim=True) + 1e-6)
        qt = qt * d_scale
        gt = gf[:, t]  # [B, H]
        decay = torch.where(
            gt <= -88.0,
            torch.zeros_like(gt),
            torch.exp(gt),
        )
        h = h * decay[:, :, None, None]
        v_pred = torch.einsum("bhd,bhdv->bhv", kt, h)
        delta = bf[:, t][:, :, None] * (vt - v_pred)
        h = h + kt[:, :, :, None] * delta[:, :, None, :]
        out[:, t] = torch.einsum("bhd,bhdv->bhv", qt, h)

    return out.to(orig_dtype), (h if output_final_state else None)


def _gdn_step_pure_py(
    q_vec: List[float],
    k_vec: List[float],
    v_vec: List[float],
    g_val: float,
    beta_val: float,
    h_mat: List[float],
    D: int,
    use_qk_l2norm_in_kernel: bool,
    d_scale: float,
) -> List[float]:
    """Execute one FP32 Gated DeltaNet recurrent step on flat D*D state matrix (mutates h_mat)."""
    if use_qk_l2norm_in_kernel:
        q_norm = math.sqrt(sum(x * x for x in q_vec) + 1e-6)
        k_norm = math.sqrt(sum(x * x for x in k_vec) + 1e-6)
        qv = [(x / q_norm) * d_scale for x in q_vec]
        kv = [x / k_norm for x in k_vec]
    else:
        qv = [x * d_scale for x in q_vec]
        kv = list(k_vec)

    if math.isinf(g_val) and g_val < 0:
        decay = 0.0
    elif g_val <= -88.0:
        decay = 0.0
    else:
        decay = math.exp(g_val)

    # Decay state: h = h * decay
    if decay == 0.0:
        for idx in range(D * D):
            h_mat[idx] = 0.0
    elif decay != 1.0:
        for idx in range(D * D):
            h_mat[idx] *= decay

    # v_pred[j] = sum_i k[i] * h[i, j]
    v_pred = [0.0] * D
    for i in range(D):
        ki = kv[i]
        row_off = i * D
        for j in range(D):
            v_pred[j] += ki * h_mat[row_off + j]

    # delta[j] = beta * (v[j] - v_pred[j])
    delta = [beta_val * (v_vec[j] - v_pred[j]) for j in range(D)]

    # h[i, j] += k[i] * delta[j], and simultaneously accumulate o[j] = sum_i q[i] * h[i, j]
    out_vec = [0.0] * D
    for i in range(D):
        ki = kv[i]
        qi = qv[i]
        row_off = i * D
        for j in range(D):
            hij = h_mat[row_off + j] + ki * delta[j]
            h_mat[row_off + j] = hij
            out_vec[j] += qi * hij
    return out_vec


def gdn_recurrent_reference(
    q: Any,
    k: Any,
    v: Any,
    *,
    g: Any,
    beta: Any,
    initial_state: Any = None,
    output_final_state: bool = True,
    use_qk_l2norm_in_kernel: bool = True,
    scale: Optional[float] = None,
    cu_seqlens: Any = None,
) -> Tuple[Any, Any]:
    """Exact FP32 golden reference for Fused Gated DeltaNet Recurrent Decode.

    Layout:
      Standard: q, k, v [B, T, H, D]; g, beta [B, T, H]; initial_state [B, H, D, D] (FP32)
      Varlen:   q, k, v [1, TotalT, H, D]; g, beta [1, TotalT, H]; cu_seqlens [N+1];
                initial_state [N, H, D, D] (FP32)
    """
    if is_torch_tensor(q):
        return _gdn_recurrent_ref_torch(
            q,
            k,
            v,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            scale=scale,
            cu_seqlens=cu_seqlens,
        )

    assert isinstance(q, MiniTensor)
    assert isinstance(k, MiniTensor)
    assert isinstance(v, MiniTensor)
    assert isinstance(g, MiniTensor)
    assert isinstance(beta, MiniTensor)

    if cu_seqlens is not None:
        _, total_t, H, D = q.shape
        cu_list = [int(x) for x in cu_seqlens.to_flat_list()]
        N = len(cu_list) - 1
        d_scale = (D ** -0.5) if scale is None else float(scale)
        h_out = (
            initial_state.float().clone()
            if initial_state is not None
            else make_full((N, H, D, D), 0.0, dtype="float32", use_torch=False)
        )
        out_data = [0.0] * (total_t * H * D)
        for n in range(N):
            bos, eos = cu_list[n], cu_list[n + 1]
            for head in range(H):
                h_mat = [float(h_out.get(n, head, i, j)) for i in range(D) for j in range(D)]
                for t in range(bos, eos):
                    q_vec = [float(q.get(0, t, head, d)) for d in range(D)]
                    k_vec = [float(k.get(0, t, head, d)) for d in range(D)]
                    v_vec = [float(v.get(0, t, head, d)) for d in range(D)]
                    g_val = float(g.get(0, t, head))
                    b_val = float(beta.get(0, t, head))
                    o_vec = _gdn_step_pure_py(
                        q_vec, k_vec, v_vec, g_val, b_val, h_mat, D, use_qk_l2norm_in_kernel, d_scale
                    )
                    base = (t * H + head) * D
                    for d in range(D):
                        out_data[base + d] = o_vec[d]
                for i in range(D):
                    for j in range(D):
                        h_out.set((n, head, i, j), h_mat[i * D + j])
        out_t = MiniTensor(out_data, (1, total_t, H, D), dtype=q.dtype)
        return out_t, (h_out if output_final_state else None)

    B, T, H, D = q.shape
    d_scale = (D ** -0.5) if scale is None else float(scale)
    h_out = (
        initial_state.float().clone()
        if initial_state is not None
        else make_full((B, H, D, D), 0.0, dtype="float32", use_torch=False)
    )
    out_data = [0.0] * (B * T * H * D)
    for b in range(B):
        for head in range(H):
            h_mat = [float(h_out.get(b, head, i, j)) for i in range(D) for j in range(D)]
            for t in range(T):
                q_vec = [float(q.get(b, t, head, d)) for d in range(D)]
                k_vec = [float(k.get(b, t, head, d)) for d in range(D)]
                v_vec = [float(v.get(b, t, head, d)) for d in range(D)]
                g_val = float(g.get(b, t, head))
                b_val = float(beta.get(b, t, head))
                o_vec = _gdn_step_pure_py(
                    q_vec, k_vec, v_vec, g_val, b_val, h_mat, D, use_qk_l2norm_in_kernel, d_scale
                )
                base = ((b * T + t) * H + head) * D
                for d in range(D):
                    out_data[base + d] = o_vec[d]
            for i in range(D):
                for j in range(D):
                    h_out.set((b, head, i, j), h_mat[i * D + j])

    out_t = MiniTensor(out_data, (B, T, H, D), dtype=q.dtype)
    return out_t, (h_out if output_final_state else None)


# ---------------------------------------------------------------------------
# Task 2: 4-bit Block-Scaled (E2M1 / affine4 group-16) KV-Cache Paged Decode
# ---------------------------------------------------------------------------

def _quantize_e2m1_scalar(val: float) -> int:
    sign_bit = 8 if val < 0.0 else 0
    av = abs(val)
    # Midpoints between [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    if av < 0.25:
        mag = 0
    elif av < 0.75:
        mag = 1
    elif av < 1.25:
        mag = 2
    elif av < 1.75:
        mag = 3
    elif av < 2.5:
        mag = 4
    elif av < 3.5:
        mag = 5
    elif av < 5.0:
        mag = 6
    else:
        mag = 7
    return sign_bit | mag


def quantize_kv_block_scaled(
    tensor: Any,
    *,
    quant_mode: str = "e2m1",
    group_size: int = KV4_GROUP_SIZE,
) -> Tuple[Any, Any, Any]:
    """Pack a [num_pages, page_size, H_kv, D] tensor into 4-bit uint8 + group-16 scales (+ zeros)."""
    shape = tensor_shape(tensor)
    if len(shape) != 4:
        raise ValueError(f"Expected 4D KV cache tensor, got shape {shape}")
    num_pages, page_size, h_kv, D = shape
    if D % group_size != 0 or D % 2 != 0:
        raise ValueError(f"head_dim={D} must be divisible by group_size={group_size} and 2")
    num_groups = D // group_size

    if is_torch_tensor(tensor):
        assert torch is not None
        device = tensor.device
        xf = tensor.float().reshape(num_pages, page_size, h_kv, num_groups, group_size)
        if quant_mode == "e2m1":
            amax = xf.abs().amax(dim=-1)  # [..., num_groups]
            scales = torch.clamp(amax / E2M1_MAX_VAL, min=1e-6)
            normed = xf / scales.unsqueeze(-1)
            sign = (normed < 0).to(torch.uint8) * 8
            av = normed.abs()
            mag = torch.zeros_like(sign)
            mag = torch.where(av >= 0.25, torch.full_like(mag, 1), mag)
            mag = torch.where(av >= 0.75, torch.full_like(mag, 2), mag)
            mag = torch.where(av >= 1.25, torch.full_like(mag, 3), mag)
            mag = torch.where(av >= 1.75, torch.full_like(mag, 4), mag)
            mag = torch.where(av >= 2.5, torch.full_like(mag, 5), mag)
            mag = torch.where(av >= 3.5, torch.full_like(mag, 6), mag)
            mag = torch.where(av >= 5.0, torch.full_like(mag, 7), mag)
            codes = (sign | mag).reshape(num_pages, page_size, h_kv, D)
            zeros = None
        elif quant_mode == "affine4":
            xmin = xf.amin(dim=-1)
            xmax = xf.amax(dim=-1)
            scales = torch.clamp((xmax - xmin) / 15.0, min=1e-6)
            zeros = xmin + 8.0 * scales
            codes = torch.clamp(torch.round((xf - zeros.unsqueeze(-1)) / scales.unsqueeze(-1) + 8.0), 0, 15).to(torch.uint8)
            codes = codes.reshape(num_pages, page_size, h_kv, D)
        else:
            raise ValueError(f"Unsupported quant_mode: {quant_mode}")
        lo = codes[..., 0::2]
        hi = codes[..., 1::2]
        packed = (lo | (hi << 4)).contiguous()
        return packed.to(device), scales.to(torch.float32).contiguous(), (zeros.to(torch.float32).contiguous() if zeros is not None else None)

    vals = tensor_to_flat_floats(tensor)
    packed_vals: List[int] = []
    scale_vals: List[float] = []
    zero_vals: List[float] = []

    row_count = num_pages * page_size * h_kv
    for r in range(row_count):
        row = vals[r * D : (r + 1) * D]
        codes: List[int] = [0] * D
        for g_idx in range(num_groups):
            grp = row[g_idx * group_size : (g_idx + 1) * group_size]
            if quant_mode == "e2m1":
                amax = max(abs(x) for x in grp)
                sc = max(amax / E2M1_MAX_VAL, 1e-6)
                scale_vals.append(sc)
                for j, x in enumerate(grp):
                    codes[g_idx * group_size + j] = _quantize_e2m1_scalar(x / sc)
            elif quant_mode == "affine4":
                xmin = min(grp)
                xmax = max(grp)
                sc = max((xmax - xmin) / 15.0, 1e-6)
                zp = xmin + 8.0 * sc
                scale_vals.append(sc)
                zero_vals.append(zp)
                for j, x in enumerate(grp):
                    c = int(round((x - zp) / sc + 8.0))
                    codes[g_idx * group_size + j] = max(0, min(15, c))
            else:
                raise ValueError(f"Unsupported quant_mode: {quant_mode}")
        for i in range(0, D, 2):
            packed_vals.append((codes[i] & 0x0F) | ((codes[i + 1] & 0x0F) << 4))

    packed_t = MiniTensor(packed_vals, (num_pages, page_size, h_kv, D // 2), dtype="uint8")
    scales_t = MiniTensor(scale_vals, (num_pages, page_size, h_kv, num_groups), dtype="float32")
    zeros_t = (
        MiniTensor(zero_vals, (num_pages, page_size, h_kv, num_groups), dtype="float32")
        if quant_mode == "affine4"
        else None
    )
    return packed_t, scales_t, zeros_t


def _kv4_dequantize_row_torch(
    packed: Any,
    scales: Any,
    zeros: Any,
    quant_mode: str,
    group_size: int = KV4_GROUP_SIZE,
) -> Any:
    """Dequantize packed [..., D//2] uint8 tensor to FP32 [..., D]."""
    assert torch is not None
    lo = (packed & 0x0F).to(torch.long)
    hi = ((packed >> 4) & 0x0F).to(torch.long)
    codes = torch.stack((lo, hi), dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    D = codes.shape[-1]
    num_groups = D // group_size
    codes_g = codes.reshape(*codes.shape[:-1], num_groups, group_size)
    sf = scales.float().unsqueeze(-1)
    if quant_mode == "e2m1":
        lut = torch.tensor(E2M1_LUT, dtype=torch.float32, device=packed.device)
        deq = lut[codes_g] * sf
    elif quant_mode == "affine4":
        zf = zeros.float().unsqueeze(-1) if zeros is not None else 0.0
        deq = (codes_g.float() - 8.0) * sf + zf
    else:
        raise ValueError(f"Unsupported quant_mode: {quant_mode}")
    return deq.reshape(*codes.shape[:-1], D)


def _kv4_paged_decode_ref_torch(
    q: Any,
    k_cache_packed: Any,
    v_cache_packed: Any,
    k_scales: Any,
    v_scales: Any,
    block_tables: Any,
    seq_lens: Any,
    *,
    k_zeros: Any = None,
    v_zeros: Any = None,
    sm_scale: Optional[float] = None,
    quant_mode: str = "e2m1",
    group_size: int = KV4_GROUP_SIZE,
) -> Any:
    assert torch is not None
    orig_dtype = q.dtype
    device = q.device
    B, H_q, D = q.shape
    _, page_size, H_kv, _ = k_cache_packed.shape
    gqa_ratio = H_q // H_kv
    inv_sqrt_d = (D ** -0.5) if sm_scale is None else float(sm_scale)

    qf = q.float()
    out = torch.zeros((B, H_q, D), dtype=torch.float32, device=device)
    seq_list = [int(x) for x in seq_lens.detach().cpu().tolist()]
    bt_cpu = block_tables.detach().cpu().tolist()

    for b in range(B):
        sl = seq_list[b]
        if sl <= 0:
            continue
        num_pages_needed = (sl + page_size - 1) // page_size
        phys_pages = torch.tensor(bt_cpu[b][:num_pages_needed], dtype=torch.long, device=device)
        k_pack_b = k_cache_packed.index_select(0, phys_pages).reshape(num_pages_needed * page_size, H_kv, D // 2)[:sl]
        v_pack_b = v_cache_packed.index_select(0, phys_pages).reshape(num_pages_needed * page_size, H_kv, D // 2)[:sl]
        k_sf_b = k_scales.index_select(0, phys_pages).reshape(num_pages_needed * page_size, H_kv, D // group_size)[:sl]
        v_sf_b = v_scales.index_select(0, phys_pages).reshape(num_pages_needed * page_size, H_kv, D // group_size)[:sl]
        k_z_b = (
            k_zeros.index_select(0, phys_pages).reshape(num_pages_needed * page_size, H_kv, D // group_size)[:sl]
            if k_zeros is not None
            else None
        )
        v_z_b = (
            v_zeros.index_select(0, phys_pages).reshape(num_pages_needed * page_size, H_kv, D // group_size)[:sl]
            if v_zeros is not None
            else None
        )

        k_deq = _kv4_dequantize_row_torch(k_pack_b, k_sf_b, k_z_b, quant_mode, group_size)  # [sl, H_kv, D]
        v_deq = _kv4_dequantize_row_torch(v_pack_b, v_sf_b, v_z_b, quant_mode, group_size)  # [sl, H_kv, D]

        for hkv in range(H_kv):
            q_grp = qf[b, hkv * gqa_ratio : (hkv + 1) * gqa_ratio, :]  # [gqa_ratio, D]
            k_h = k_deq[:, hkv, :]  # [sl, D]
            v_h = v_deq[:, hkv, :]  # [sl, D]
            scores = torch.matmul(q_grp, k_h.transpose(0, 1)) * inv_sqrt_d  # [gqa_ratio, sl]
            scores = scores - scores.max(dim=-1, keepdim=True).values
            probs = torch.softmax(scores, dim=-1)
            out[b, hkv * gqa_ratio : (hkv + 1) * gqa_ratio, :] = torch.matmul(probs, v_h)

    return out.to(orig_dtype)


def kv4_paged_decode_reference(
    q: Any,
    k_cache_packed: Any,
    v_cache_packed: Any,
    k_scales: Any,
    v_scales: Any,
    block_tables: Any,
    seq_lens: Any,
    *,
    k_zeros: Any = None,
    v_zeros: Any = None,
    sm_scale: Optional[float] = None,
    quant_mode: str = "e2m1",
    group_size: int = KV4_GROUP_SIZE,
) -> Any:
    """Exact FP32 golden reference for 4-bit Block-Scaled Paged KV-Cache GQA Decode."""
    if is_torch_tensor(q):
        return _kv4_paged_decode_ref_torch(
            q,
            k_cache_packed,
            v_cache_packed,
            k_scales,
            v_scales,
            block_tables,
            seq_lens,
            k_zeros=k_zeros,
            v_zeros=v_zeros,
            sm_scale=sm_scale,
            quant_mode=quant_mode,
            group_size=group_size,
        )

    assert isinstance(q, MiniTensor)
    assert isinstance(k_cache_packed, MiniTensor)
    assert isinstance(v_cache_packed, MiniTensor)
    assert isinstance(k_scales, MiniTensor)
    assert isinstance(v_scales, MiniTensor)
    assert isinstance(block_tables, MiniTensor)
    assert isinstance(seq_lens, MiniTensor)

    B, H_q, D = q.shape
    _, page_size, H_kv, half_d = k_cache_packed.shape
    assert half_d * 2 == D
    gqa_ratio = H_q // H_kv
    inv_sqrt_d = (D ** -0.5) if sm_scale is None else float(sm_scale)

    out_data = [0.0] * (B * H_q * D)
    for b in range(B):
        sl = int(seq_lens.get(b))
        if sl <= 0:
            continue
        for hkv in range(H_kv):
            # Dequantize K and V for this (b, hkv)
            k_rows: List[List[float]] = []
            v_rows: List[List[float]] = []
            for t in range(sl):
                phys_page = int(block_tables.get(b, t // page_size))
                off = t % page_size
                k_vec = [0.0] * D
                v_vec = [0.0] * D
                for d_pair in range(half_d):
                    kb = int(k_cache_packed.get(phys_page, off, hkv, d_pair))
                    vb = int(v_cache_packed.get(phys_page, off, hkv, d_pair))
                    d0 = d_pair * 2
                    d1 = d0 + 1
                    g0 = d0 // group_size
                    ks = float(k_scales.get(phys_page, off, hkv, g0))
                    vs = float(v_scales.get(phys_page, off, hkv, g0))
                    k0_c, k1_c = kb & 0x0F, (kb >> 4) & 0x0F
                    v0_c, v1_c = vb & 0x0F, (vb >> 4) & 0x0F
                    if quant_mode == "e2m1":
                        k_vec[d0] = E2M1_LUT[k0_c] * ks
                        k_vec[d1] = E2M1_LUT[k1_c] * ks
                        v_vec[d0] = E2M1_LUT[v0_c] * vs
                        v_vec[d1] = E2M1_LUT[v1_c] * vs
                    elif quant_mode == "affine4":
                        kz = float(k_zeros.get(phys_page, off, hkv, g0)) if k_zeros is not None else 0.0
                        vz = float(v_zeros.get(phys_page, off, hkv, g0)) if v_zeros is not None else 0.0
                        k_vec[d0] = (float(k0_c) - 8.0) * ks + kz
                        k_vec[d1] = (float(k1_c) - 8.0) * ks + kz
                        v_vec[d0] = (float(v0_c) - 8.0) * vs + vz
                        v_vec[d1] = (float(v1_c) - 8.0) * vs + vz
                    else:
                        raise ValueError(f"Unsupported quant_mode: {quant_mode}")
                k_rows.append(k_vec)
                v_rows.append(v_vec)

            for gq in range(gqa_ratio):
                hq = hkv * gqa_ratio + gq
                q_vec = [float(q.get(b, hq, d)) for d in range(D)]
                scores = [
                    sum(q_vec[d] * k_rows[t][d] for d in range(D)) * inv_sqrt_d
                    for t in range(sl)
                ]
                m_val = max(scores)
                exps = [math.exp(s - m_val) for s in scores]
                denom = sum(exps)
                probs = [e / denom for e in exps]
                base = (b * H_q + hq) * D
                for d in range(D):
                    acc = 0.0
                    for t in range(sl):
                        acc += probs[t] * v_rows[t][d]
                    out_data[base + d] = acc

    return MiniTensor(out_data, (B, H_q, D), dtype=q.dtype)


# ---------------------------------------------------------------------------
# Input Generators & Effective Byte Calculators
# ---------------------------------------------------------------------------

def make_gdn_inputs(
    *,
    batch_size: int,
    seq_len: int = 1,
    num_heads: int = 16,
    head_dim: int = 128,
    device: str = "cpu",
    dtype: str = "bfloat16",
    seed: int = 42,
    varlen: bool = False,
    noncontiguous: bool = False,
    outlier_value: Optional[float] = None,
    gate_override: Optional[float] = None,
    use_qk_l2norm_in_kernel: bool = True,
    use_torch: Optional[bool] = None,
) -> Dict[str, Any]:
    """Generate deterministic inputs for gdn_recurrent_sm120."""
    effective_dtype = dtype if (HAS_TORCH if use_torch is None else (use_torch and HAS_TORCH)) else "float32"

    if varlen:
        total_t = batch_size * seq_len
        q = make_randn((1, total_t, num_heads, head_dim), scale=0.1, dtype=effective_dtype, device=device, seed=seed, use_torch=use_torch)
        k = make_randn((1, total_t, num_heads, head_dim), scale=0.1, dtype=effective_dtype, device=device, seed=seed + 1, use_torch=use_torch)
        v = make_randn((1, total_t, num_heads, head_dim), scale=0.1, dtype=effective_dtype, device=device, seed=seed + 2, use_torch=use_torch)
        if gate_override is not None:
            g = make_full((1, total_t, num_heads), gate_override, dtype="float32", device=device, use_torch=use_torch)
        else:
            g = make_uniform((1, total_t, num_heads), low=-0.5, high=-0.01, dtype="float32", device=device, seed=seed + 3, use_torch=use_torch)
        beta = make_uniform((1, total_t, num_heads), low=0.1, high=0.9, dtype=effective_dtype, device=device, seed=seed + 4, use_torch=use_torch)
        h0 = make_randn((batch_size, num_heads, head_dim, head_dim), scale=0.01, dtype="float32", device=device, seed=seed + 5, use_torch=use_torch)
        cu_seqlens = tensor_from_flat([i * seq_len for i in range(batch_size + 1)], (batch_size + 1,), dtype="int64", device=device, use_torch=use_torch)
        return {
            "q": q,
            "k": k,
            "v": v,
            "g": g,
            "beta": beta,
            "initial_state": h0,
            "output_final_state": True,
            "use_qk_l2norm_in_kernel": use_qk_l2norm_in_kernel,
            "cu_seqlens": cu_seqlens,
        }

    if noncontiguous:
        q_big = make_randn((batch_size, seq_len * 2, num_heads * 2, head_dim), scale=0.1, dtype=effective_dtype, device=device, seed=seed, use_torch=use_torch)
        k_big = make_randn((batch_size, seq_len * 2, num_heads * 2, head_dim), scale=0.1, dtype=effective_dtype, device=device, seed=seed + 1, use_torch=use_torch)
        v_big = make_randn((batch_size, seq_len * 2, num_heads * 2, head_dim), scale=0.1, dtype=effective_dtype, device=device, seed=seed + 2, use_torch=use_torch)
        g_big = make_uniform((batch_size, seq_len * 2, num_heads * 2), low=-0.5, high=-0.01, dtype="float32", device=device, seed=seed + 3, use_torch=use_torch)
        b_big = make_uniform((batch_size, seq_len * 2, num_heads * 2), low=0.1, high=0.9, dtype=effective_dtype, device=device, seed=seed + 4, use_torch=use_torch)
        q = q_big[:, ::2, ::2, :]
        k = k_big[:, ::2, ::2, :]
        v = v_big[:, ::2, ::2, :]
        g = g_big[:, ::2, ::2]
        beta = b_big[:, ::2, ::2]
    elif outlier_value is not None:
        q = make_full((batch_size, seq_len, num_heads, head_dim), outlier_value, dtype=effective_dtype, device=device, use_torch=use_torch)
        k = make_full((batch_size, seq_len, num_heads, head_dim), outlier_value, dtype=effective_dtype, device=device, use_torch=use_torch)
        v = make_full((batch_size, seq_len, num_heads, head_dim), outlier_value, dtype=effective_dtype, device=device, use_torch=use_torch)
        g = make_uniform((batch_size, seq_len, num_heads), low=-0.5, high=-0.01, dtype="float32", device=device, seed=seed + 3, use_torch=use_torch)
        beta = make_full((batch_size, seq_len, num_heads), 0.5, dtype=effective_dtype, device=device, use_torch=use_torch)
    else:
        q = make_randn((batch_size, seq_len, num_heads, head_dim), scale=0.1, dtype=effective_dtype, device=device, seed=seed, use_torch=use_torch)
        k = make_randn((batch_size, seq_len, num_heads, head_dim), scale=0.1, dtype=effective_dtype, device=device, seed=seed + 1, use_torch=use_torch)
        v = make_randn((batch_size, seq_len, num_heads, head_dim), scale=0.1, dtype=effective_dtype, device=device, seed=seed + 2, use_torch=use_torch)
        if gate_override is not None:
            g = make_full((batch_size, seq_len, num_heads), gate_override, dtype="float32", device=device, use_torch=use_torch)
        else:
            g = make_uniform((batch_size, seq_len, num_heads), low=-0.5, high=-0.01, dtype="float32", device=device, seed=seed + 3, use_torch=use_torch)
        beta = make_uniform((batch_size, seq_len, num_heads), low=0.1, high=0.9, dtype=effective_dtype, device=device, seed=seed + 4, use_torch=use_torch)

    h0 = make_randn((batch_size, num_heads, head_dim, head_dim), scale=0.01, dtype="float32", device=device, seed=seed + 5, use_torch=use_torch)
    return {
        "q": q,
        "k": k,
        "v": v,
        "g": g,
        "beta": beta,
        "initial_state": h0,
        "output_final_state": True,
        "use_qk_l2norm_in_kernel": use_qk_l2norm_in_kernel,
        "cu_seqlens": None,
    }


def make_kv4_inputs(
    *,
    seq_lens: Sequence[int],
    num_q_heads: int = 16,
    num_kv_heads: int = 2,
    head_dim: int = 128,
    page_size: int = 16,
    quant_mode: str = "e2m1",
    device: str = "cpu",
    dtype: str = "bfloat16",
    seed: int = 42,
    shuffle_pages: bool = True,
    noncontiguous: bool = False,
    q_scale_factor: float = 0.5,
    kv_scale_factor: float = 0.5,
    poison_tail_slots: bool = False,
    use_torch: Optional[bool] = None,
) -> Dict[str, Any]:
    """Generate deterministic inputs for kv4_paged_decode_sm120."""
    B = len(seq_lens)
    effective_dtype = dtype if (HAS_TORCH if use_torch is None else (use_torch and HAS_TORCH)) else "float32"
    pages_per_seq = [(sl + page_size - 1) // page_size for sl in seq_lens]
    max_pages = max(pages_per_seq) if pages_per_seq else 1
    total_pages = max(sum(pages_per_seq), 1)

    if noncontiguous:
        q_big = make_randn((B * 2, num_q_heads * 2, head_dim), scale=q_scale_factor, dtype=effective_dtype, device=device, seed=seed, use_torch=use_torch)
        q = q_big[::2, ::2, :]
    else:
        q = make_randn((B, num_q_heads, head_dim), scale=q_scale_factor, dtype=effective_dtype, device=device, seed=seed, use_torch=use_torch)

    k_raw = make_randn((total_pages, page_size, num_kv_heads, head_dim), scale=kv_scale_factor, dtype="float32", device=device, seed=seed + 1, use_torch=use_torch)
    v_raw = make_randn((total_pages, page_size, num_kv_heads, head_dim), scale=kv_scale_factor, dtype="float32", device=device, seed=seed + 2, use_torch=use_torch)

    k_pack, k_scales, k_zeros = quantize_kv_block_scaled(k_raw, quant_mode=quant_mode)
    v_pack, v_scales, v_zeros = quantize_kv_block_scaled(v_raw, quant_mode=quant_mode)

    page_pool = list(range(total_pages))
    if shuffle_pages:
        rng = random.Random(seed + 17)
        rng.shuffle(page_pool)

    bt_flat = [0] * (B * max_pages)
    cursor = 0
    for b in range(B):
        n_p = pages_per_seq[b]
        for lp in range(n_p):
            phys = page_pool[cursor]
            cursor += 1
            bt_flat[b * max_pages + lp] = phys
            # Poison unused tail slots of the last page to catch missing t < seq_len masks
            if poison_tail_slots and lp == n_p - 1:
                valid_in_last = seq_lens[b] - lp * page_size
                if valid_in_last < page_size:
                    if is_torch_tensor(k_scales):
                        k_scales[phys, valid_in_last:, :, :] = 1e6
                        v_scales[phys, valid_in_last:, :, :] = 1e6
                    else:
                        for off in range(valid_in_last, page_size):
                            for hkv in range(num_kv_heads):
                                for grp in range(head_dim // KV4_GROUP_SIZE):
                                    k_scales.set((phys, off, hkv, grp), 1e6)
                                    v_scales.set((phys, off, hkv, grp), 1e6)

    if noncontiguous:
        # Build 2x wider block_table and slice every 2nd column
        bt_wide = [0] * (B * max_pages * 2)
        for b in range(B):
            for lp in range(max_pages):
                bt_wide[b * (max_pages * 2) + lp * 2] = bt_flat[b * max_pages + lp]
                bt_wide[b * (max_pages * 2) + lp * 2 + 1] = 0
        bt_t = tensor_from_flat(bt_wide, (B, max_pages * 2), dtype="int32", device=device, use_torch=use_torch)
        block_tables = bt_t[:, ::2]
    else:
        block_tables = tensor_from_flat(bt_flat, (B, max_pages), dtype="int32", device=device, use_torch=use_torch)

    seq_lens_t = tensor_from_flat(list(seq_lens), (B,), dtype="int32", device=device, use_torch=use_torch)
    return {
        "q": q,
        "k_cache_packed": k_pack,
        "v_cache_packed": v_pack,
        "k_scales": k_scales,
        "v_scales": v_scales,
        "k_zeros": k_zeros,
        "v_zeros": v_zeros,
        "block_tables": block_tables,
        "seq_lens": seq_lens_t,
        "sm_scale": head_dim ** -0.5,
        "quant_mode": quant_mode,
    }


def gdn_effective_bytes(shape_cfg: Dict[str, Any]) -> int:
    """Exact minimum DRAM traffic bytes (FP32 state read + FP32 state write)."""
    bs = int(shape_cfg["batch_size"])
    H = int(shape_cfg.get("num_heads", 16))
    D = int(shape_cfg.get("head_dim", 128))
    return 2 * bs * H * D * D * 4


def kv4_effective_bytes(shape_cfg: Dict[str, Any], scale_bytes: int = 4, zero_bytes: int = 0) -> int:
    """Exact minimum DRAM traffic bytes for 4-bit block-scaled paged KV decode."""
    seq_lens = shape_cfg["seq_lens"]
    total_tokens = sum(int(s) for s in seq_lens)
    H_kv = int(shape_cfg.get("num_kv_heads", 2))
    D = int(shape_cfg.get("head_dim", 128))
    groups = D // KV4_GROUP_SIZE
    per_kv_token_head = (D // 2) + groups * scale_bytes + groups * zero_bytes
    return 2 * total_tokens * H_kv * per_kv_token_head


# ---------------------------------------------------------------------------
# Task Registry
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TaskSpec:
    name: str
    description: str
    entrypoint_name: str
    reference_fn: Callable[..., Any]
    dev_shapes: Tuple[Dict[str, Any], ...]
    max_abs_err_tol: float
    max_rel_err_tol: float
    min_cos_sim: float
    batch_inv_tol: float
    ncu_baseline: Dict[str, Any] = field(default_factory=dict)
    seed_relpath: str = ""


TASKS: Dict[str, TaskSpec] = {
    "gdn_recurrent_sm120": TaskSpec(
        name="gdn_recurrent_sm120",
        description=(
            "Fused Gated DeltaNet Recurrent Decode (t=1, H=16, D=128, FP32 state [B, H, D, D], "
            "use_qk_l2norm_in_kernel=True, explicit g= and beta= kwargs) on sm_120."
        ),
        entrypoint_name="gdn_recurrent_decode",
        reference_fn=gdn_recurrent_reference,
        dev_shapes=(
            {
                "name": "dev_bs1_t1",
                "batch_size": 1,
                "num_heads": 16,
                "head_dim": 128,
                "varlen": False,
                "noncontiguous": False,
                "baseline_ms": 0.0102,
                "baseline_eff_gbs": 205.60,
                "baseline_roofline_pct": 14.14,
                "baseline_label": "fla_0.6.1_recurrent_bs1_t1",
            },
            {
                "name": "dev_bs4_t1",
                "batch_size": 4,
                "num_heads": 16,
                "head_dim": 128,
                "varlen": False,
                "noncontiguous": False,
                "baseline_ms": 0.0164,
                "baseline_eff_gbs": 511.50,
                "baseline_roofline_pct": 35.17,
                "baseline_label": "fla_0.6.1_recurrent_bs4_t1",
            },
            {
                "name": "dev_bs16_t1",
                "batch_size": 16,
                "num_heads": 16,
                "head_dim": 128,
                "varlen": False,
                "noncontiguous": False,
                "baseline_ms": 0.0327,
                "baseline_eff_gbs": 1026.13,
                "baseline_roofline_pct": 70.56,
                "baseline_ncu_dram_pct": 56.01,
                "baseline_label": "fla_0.6.1_recurrent_bs16_t1",
            },
        ),
        max_abs_err_tol=5e-3,
        max_rel_err_tol=5e-2,
        min_cos_sim=0.999,
        batch_inv_tol=1e-4,
        ncu_baseline={
            "shape": "dev_bs16_t1",
            "gpu_time_us": 19.04,
            "dram_throughput_pct": 56.01,
            "warps_active_pct": 39.05,
            "stall_long_scoreboard_pct": 36.60,
            "stall_barrier_pct": 0.03,
            "stall_wait_pct": 1.48,
        },
        seed_relpath="bench/kernellab/seeds/gdn_recurrent_triton.py",
    ),
    "kv4_paged_decode_sm120": TaskSpec(
        name="kv4_paged_decode_sm120",
        description=(
            "Fused 4-bit Block-Scaled (E2M1 / affine4 group-16) KV-Cache Paged Decode "
            "(H_q=16, H_kv=2, D=128, q_len=1, page_size=16) vs FlashInfer FP8 E4M3 baseline on sm_120."
        ),
        entrypoint_name="kv4_paged_decode",
        reference_fn=kv4_paged_decode_reference,
        dev_shapes=(
            {
                "name": "dev_bs1_sl8192",
                "batch_size": 1,
                "seq_lens": [8192],
                "num_q_heads": 16,
                "num_kv_heads": 2,
                "head_dim": 128,
                "page_size": 16,
                "quant_mode": "e2m1",
                "baseline_ms": 0.0215,
                "baseline_fp8_eff_gbs": 195.08,
                "baseline_label": "flashinfer_0.7.7_fp8_e4m3_bs1_sl8192",
            },
            {
                "name": "dev_bs1_sl32768",
                "batch_size": 1,
                "seq_lens": [32768],
                "num_q_heads": 16,
                "num_kv_heads": 2,
                "head_dim": 128,
                "page_size": 16,
                "quant_mode": "e2m1",
                "baseline_ms": 0.0379,
                "baseline_fp8_eff_gbs": 442.67,
                "baseline_label": "flashinfer_0.7.7_fp8_e4m3_bs1_sl32768",
            },
            {
                "name": "dev_bs4_sl8192",
                "batch_size": 4,
                "seq_lens": [8192, 8192, 8192, 8192],
                "num_q_heads": 16,
                "num_kv_heads": 2,
                "head_dim": 128,
                "page_size": 16,
                "quant_mode": "e2m1",
                "baseline_ms": 0.0358,
                "baseline_fp8_eff_gbs": 468.64,
                "baseline_label": "flashinfer_0.7.7_fp8_e4m3_bs4_sl8192",
            },
            {
                "name": "dev_bs4_sl32768",
                "batch_size": 4,
                "seq_lens": [32768, 32768, 32768, 32768],
                "num_q_heads": 16,
                "num_kv_heads": 2,
                "head_dim": 128,
                "page_size": 16,
                "quant_mode": "e2m1",
                "baseline_ms": 0.0881,
                "baseline_fp8_eff_gbs": 761.74,
                "baseline_label": "flashinfer_0.7.7_fp8_e4m3_bs4_sl32768",
            },
            {
                "name": "dev_bs16_sl8192",
                "batch_size": 16,
                "seq_lens": [8192] * 16,
                "num_q_heads": 16,
                "num_kv_heads": 2,
                "head_dim": 128,
                "page_size": 16,
                "quant_mode": "e2m1",
                "baseline_ms": 0.0877,
                "baseline_fp8_eff_gbs": 765.21,
                "baseline_label": "flashinfer_0.7.7_fp8_e4m3_bs16_sl8192",
            },
            {
                "name": "dev_bs16_sl32768",
                "batch_size": 16,
                "seq_lens": [32768] * 16,
                "num_q_heads": 16,
                "num_kv_heads": 2,
                "head_dim": 128,
                "page_size": 16,
                "quant_mode": "e2m1",
                "baseline_ms": 0.2888,
                "baseline_fp8_eff_gbs": 929.49,
                "baseline_label": "flashinfer_0.7.7_fp8_e4m3_bs16_sl32768",
            },
        ),
        max_abs_err_tol=5e-3,
        max_rel_err_tol=5e-2,
        min_cos_sim=0.999,
        batch_inv_tol=1e-4,
        ncu_baseline={
            "shape": "dev_bs16_sl32768",
            "flashinfer_fp8_max_eff_gbs": 996.79,
            "flashinfer_fp8_dev_ms": 0.2888,
        },
        seed_relpath="bench/kernellab/seeds/kv4_paged_decode_triton.py",
    ),
}


def get_task(task_name: str) -> TaskSpec:
    if task_name not in TASKS:
        available = ", ".join(sorted(TASKS.keys()))
        raise KeyError(f"Unknown KernelLab task {task_name!r}. Available: {available}")
    return TASKS[task_name]


def list_tasks() -> List[str]:
    return sorted(TASKS.keys())
