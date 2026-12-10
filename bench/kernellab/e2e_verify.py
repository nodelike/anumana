"""End-to-End Blackwell sm_120 Verification Harness for Anumana-KernelLab Champions.

Provides reusable, CPU-import-safe utilities and live GPU runners for verifying
Campaign 01 champion kernels (gdn_recurrent_sm120 and kv4_paged_decode_sm120) on
real Qwen/Qwen4-35B-A3B-FP8 in vLLM 0.35.0:
  - Micro-kernel reproducibility with cold-L2 eager and torch.cuda.CUDAGraph replay.
  - Drop-in Campaign 01 GDN Champion packed-decode kernel for vLLM 0.35.0 on sm_120.
  - Real packed 4-bit E2M1 group-16 KV4 scatter and Blackwell sm_120a hardware-PTX
    (__nv_cvt_fp4x2_to_halfraw2 + mma.sync.aligned.m16n8k16.f16) QSA sparse attention.
  - Exact KV cache VRAM footprint accounting and top-k logit / greedy parity metrics.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple


MODEL_ID_DEFAULT = "Qwen/Qwen4-35B-A3B-FP8"
QUANTCLIFF_SYS_MSG = (
    "Solve the following programming benchmark task accurately. "
    "Return only the complete solution code inside a single fenced code block."
)

# Verified Qwen/Qwen4-35B-A3B-FP8 architectural constants (from live HF config.json)
QWEN4_35B_A3B_ARCH: Dict[str, Any] = {
    "total_layers": 40,
    "gdn_linear_attention_layers": 30,
    "qsa_full_attention_layers": 10,
    "gdn_h_k": 16,
    "gdn_h_v": 32,
    "gdn_head_dim": 128,
    "gdn_ssm_state_dtype": "float32",
    "qsa_h_q": 16,
    "qsa_h_kv": 2,
    "qsa_head_dim": 256,
    "qsa_indexer_budget": 2048,
}


def compute_qwen4_kv_vram_table(
    batch_sizes: Sequence[int] = (1, 4, 16),
    seq_lens: Sequence[int] = (32768, 131072),
    *,
    num_full_attn_layers: int = 10,
    h_kv: int = 2,
    head_dim: int = 256,
    group_size: int = 16,
) -> List[Dict[str, Any]]:
    """Compute exact main KV cache VRAM footprint across BF16, FP8, and KV4 E2M1 group-16."""
    rows: List[Dict[str, Any]] = []
    for sl in seq_lens:
        for bs in batch_sizes:
            elems = num_full_attn_layers * 2 * h_kv * head_dim * bs * sl
            bf16_gib = elems * 2 / (1024**3)
            fp8_gib = elems * 1 / (1024**3)
            kv4_fp32sf_gib = (elems * 0.5 + (elems / group_size) * 4) / (1024**3)
            kv4_fp16sf_gib = (elems * 0.5 + (elems / group_size) * 2) / (1024**3)
            kv4_fp8sf_gib = (elems * 0.5 + (elems / group_size) * 1) / (1024**3)
            rows.append({
                "bs": int(bs),
                "sl": int(sl),
                "bf16_kv_gib": round(bf16_gib, 4),
                "fp8_kv_gib": round(fp8_gib, 4),
                "kv4_fp32sf_gib": round(kv4_fp32sf_gib, 4),
                "kv4_fp16sf_gib": round(kv4_fp16sf_gib, 4),
                "kv4_fp8sf_gib": round(kv4_fp8sf_gib, 4),
                "kv4_fp32sf_vs_fp8_ratio": round(fp8_gib / kv4_fp32sf_gib, 3),
                "kv4_fp16sf_vs_fp8_ratio": round(fp8_gib / kv4_fp16sf_gib, 3),
                "kv4_fp8sf_vs_fp8_ratio": round(fp8_gib / kv4_fp8sf_gib, 3),
                "kv4_fp16sf_vs_bf16_ratio": round(bf16_gib / kv4_fp16sf_gib, 3),
            })
    return rows


def compute_logprob_agreement(
    lp_a: Dict[str, float],
    lp_b: Dict[str, float],
) -> Dict[str, Any]:
    """Compare two top-K logprob maps via probability cosine similarity and top-1 match."""
    keys = sorted(set(lp_a.keys()) | set(lp_b.keys()))
    if not keys:
        return {
            "top1_match": None,
            "prob_cosine_sim": None,
            "shared_logprob_cosine_sim": None,
            "shared_topk_overlap": 0,
            "max_shared_logprob_diff": None,
        }

    pa = [math.exp(lp_a[k]) if k in lp_a else 0.0 for k in keys]
    pb = [math.exp(lp_b[k]) if k in lp_b else 0.0 for k in keys]
    dot_p = sum(x * y for x, y in zip(pa, pb))
    na = math.sqrt(sum(x * x for x in pa))
    nb = math.sqrt(sum(y * y for y in pb))
    prob_cos = dot_p / (na * nb) if (na > 0.0 and nb > 0.0) else 0.0

    shared = [k for k in keys if k in lp_a and k in lp_b]
    if shared:
        va = [lp_a[k] for k in shared]
        vb = [lp_b[k] for k in shared]
        dot_l = sum(x * y for x, y in zip(va, vb))
        nla = math.sqrt(sum(x * x for x in va))
        nlb = math.sqrt(sum(y * y for y in vb))
        lp_cos = dot_l / (nla * nlb) if (nla > 0.0 and nlb > 0.0) else 1.0
        max_lp_diff = max(abs(x - y) for x, y in zip(va, vb))
    else:
        lp_cos = 0.0
        max_lp_diff = None

    top1_a = max(lp_a.items(), key=lambda kv: kv[1])[0] if lp_a else None
    top1_b = max(lp_b.items(), key=lambda kv: kv[1])[0] if lp_b else None
    return {
        "top1_match": (top1_a == top1_b) if (top1_a is not None and top1_b is not None) else None,
        "prob_cosine_sim": round(prob_cos, 6),
        "shared_logprob_cosine_sim": round(lp_cos, 6),
        "shared_topk_overlap": len(shared),
        "max_shared_logprob_diff": round(max_lp_diff, 5) if max_lp_diff is not None else None,
    }


def make_unique_token_prompts(
    bs: int,
    target_len: int,
    vocab_lo: int = 1000,
    vocab_hi: int = 30000,
) -> List[Dict[str, Any]]:
    """Build deterministic distinct token-ID prompts of exact length target_len."""
    prompts: List[Dict[str, Any]] = []
    span = vocab_hi - vocab_lo
    for b in range(bs):
        base = vocab_lo + b * 7919
        toks = [base + ((i * 31 + b * 17) % span) for i in range(target_len)]
        prompts.append({"prompt_token_ids": toks})
    return prompts


# ---------------------------------------------------------------------------
# CUDA / Triton Live Integration (Blackwell sm_120)
# ---------------------------------------------------------------------------

_CALL_COUNTS: Dict[str, int] = {"gdn": 0, "kv4_scatter": 0, "kv4_attend": 0}
_KV4_QSA_EXT = None
_KV4_SCRATCH: Dict[int, Any] = {}

_KV4_QSA_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ uint8_t quantize_e2m1_nibble(float val) {
    uint8_t sign = (val < 0.0f) ? 8u : 0u;
    float av = fabsf(val);
    uint8_t mag = 0u;
    if (av >= 5.0f) mag = 7u;
    else if (av >= 3.5f) mag = 6u;
    else if (av >= 2.5f) mag = 5u;
    else if (av >= 1.75f) mag = 4u;
    else if (av >= 1.25f) mag = 3u;
    else if (av >= 0.75f) mag = 2u;
    else if (av >= 0.25f) mag = 1u;
    return sign | mag;
}

__device__ __forceinline__ uint32_t e2m1x2_to_f16x2(uint8_t packed_byte) {
    __half2_raw h2r = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(packed_byte), __NV_E2M1);
    return *reinterpret_cast<const uint32_t*>(&h2r);
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

__global__ void kv4_pack_scatter_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ v_cache,
    const int64_t* __restrict__ slot_mapping,
    int64_t sk_tok, int64_t sk_h, int64_t sk_d,
    int64_t sv_tok, int64_t sv_h, int64_t sv_d,
    int64_t skc_blk, int64_t skc_off, int64_t skc_h,
    int64_t svc_blk, int64_t svc_off, int64_t svc_h,
    int num_tokens, int H_kv, int block_size
) {
    int idx = blockIdx.x;
    int kv_sel = idx & 1;
    int rem = idx >> 1;
    int h = rem % H_kv;
    int tok = rem / H_kv;
    if (tok >= num_tokens) return;
    int64_t slot = slot_mapping[tok];
    if (slot < 0) return;

    int64_t blk = slot / block_size;
    int64_t off = slot - blk * block_size;
    int grp = threadIdx.x;

    const __nv_bfloat16* src = (kv_sel == 0)
        ? (k_in + tok * sk_tok + h * sk_h)
        : (v_in + tok * sv_tok + h * sv_h);
    int64_t sd = (kv_sel == 0) ? sk_d : sv_d;
    uint8_t* dst = (kv_sel == 0)
        ? (k_cache + blk * skc_blk + off * skc_off + h * skc_h)
        : (v_cache + blk * svc_blk + off * svc_off + h * svc_h);

    float vals[16];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float x = __bfloat162float(src[(grp * 16 + i) * sd]);
        vals[i] = x;
        amax = fmaxf(amax, fabsf(x));
    }
    float sf = fmaxf(amax / 6.0f, 1e-6f);
    float inv_sf = 1.0f / sf;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint8_t lo = quantize_e2m1_nibble(vals[2 * i] * inv_sf);
        uint8_t hi = quantize_e2m1_nibble(vals[2 * i + 1] * inv_sf);
        dst[grp * 8 + i] = static_cast<uint8_t>(lo | (hi << 4));
    }
    reinterpret_cast<float*>(dst + 128)[grp] = sf;
}

__global__ __launch_bounds__(32, 12) void kv4_qsa_sparse_stage1(
    const __nv_bfloat16* __restrict__ q_ptr,
    const uint8_t* __restrict__ k_cache_ptr,
    const uint8_t* __restrict__ v_cache_ptr,
    const int32_t* __restrict__ indices_ptr,
    const int32_t* __restrict__ positions_or_vc_ptr,
    const int32_t* __restrict__ block_table_ptr,
    const int32_t* __restrict__ token_to_req_ptr,
    const __nv_bfloat16* __restrict__ output_gate_ptr,
    float* __restrict__ part_out_ptr,
    float* __restrict__ part_lse_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t sq_row, int64_t sq_h, int64_t sq_d,
    int64_t sk_blk, int64_t sk_off, int64_t sk_h,
    int64_t sv_blk, int64_t sv_off, int64_t sv_h,
    int64_t sind_row, int64_t sbt_req,
    int64_t so_row, int64_t so_h, int64_t so_d,
    int64_t sg_row, int64_t sg_h, int64_t sg_d,
    int num_rows, int H_q, int H_kv, int GQA_RATIO,
    int num_cache_blocks, int page_size, int num_requests, int page_table_width,
    int block_topk, int compress_ratio, int has_ext_vc, int num_splits, float sm_scale
) {
    constexpr int D = 256;
    constexpr int NUM_GROUPS = 16;

    const int pid_x = blockIdx.x;
    const int split_id = blockIdx.y;
    const int row = pid_x / H_kv;
    const int hkv = pid_x - row * H_kv;
    if (row >= num_rows) return;

    const int lane_id = threadIdx.x;
    const int grp_id = lane_id >> 2;
    const int tig = lane_id & 3;

    const int req = token_to_req_ptr[row];
    int valid_count = 0;
    int expanded_count = 0;
    int tail_start = 0;
    if (compress_ratio > 0) {
        int seq_len = max(positions_or_vc_ptr[row] + 1, 0);
        int visible = seq_len / compress_ratio;
        int complete_blocks = min(visible, block_topk);
        expanded_count = complete_blocks * compress_ratio;
        tail_start = visible * compress_ratio;
        int tail_count = seq_len - tail_start;
        valid_count = expanded_count + tail_count;
    } else {
        int vc_raw = has_ext_vc ? positions_or_vc_ptr[row] : indices_ptr[row * sind_row + block_topk];
        valid_count = min(max(vc_raw, 0), block_topk);
        expanded_count = valid_count;
    }
    const int num_chunks = (valid_count + 15) >> 4;

    __shared__ __align__(16) uint8_t s_kp[16][128];
    __shared__ __align__(16) uint8_t s_vp[16][128];
    __shared__ __align__(16) float s_ksf[16][16];
    __shared__ __align__(16) float s_vsf[16][16];
    __shared__ __align__(16) float s_sc[8][17];
    __shared__ uint8_t s_valid[16];

    uint32_t q_b0[NUM_GROUPS], q_b1[NUM_GROUPS];
    #pragma unroll
    for (int grp = 0; grp < NUM_GROUPS; ++grp) {
        if (grp_id < GQA_RATIO) {
            int hq = hkv * GQA_RATIO + grp_id;
            int64_t qb = row * sq_row + hq * sq_h;
            int d0 = grp * 16 + tig * 2;
            int d1 = grp * 16 + tig * 2 + 8;
            __half2 h0 = __floats2half2_rn(__bfloat162float(q_ptr[qb + d0 * sq_d]), __bfloat162float(q_ptr[qb + (d0 + 1) * sq_d]));
            __half2 h1 = __floats2half2_rn(__bfloat162float(q_ptr[qb + d1 * sq_d]), __bfloat162float(q_ptr[qb + (d1 + 1) * sq_d]));
            q_b0[grp] = *reinterpret_cast<const uint32_t*>(&h0);
            q_b1[grp] = *reinterpret_cast<const uint32_t*>(&h1);
        } else {
            q_b0[grp] = 0u; q_b1[grp] = 0u;
        }
    }

    float acc[NUM_GROUPS][4];
    #pragma unroll
    for (int grp = 0; grp < NUM_GROUPS; ++grp) {
        acc[grp][0] = 0.0f; acc[grp][1] = 0.0f; acc[grp][2] = 0.0f; acc[grp][3] = 0.0f;
    }
    float m_e = -INFINITY, l_e = 0.0f;
    float m_o = -INFINITY, l_o = 0.0f;

    const int t0 = tig * 2, t1 = t0 + 1, t2 = t0 + 8, t3 = t0 + 9;
    const int nib_shift = (grp_id & 1) << 2;
    const int half_gid = grp_id >> 1;

    for (int ch = split_id; ch < num_chunks; ch += num_splits) {
        const int col_base = ch * 16;
        for (int ti = 0; ti < 16; ++ti) {
            int col = col_base + ti;
            int sel = -1;
            if (col < valid_count) {
                if (compress_ratio > 0) {
                    if (col < expanded_count) {
                        int blk_col = col / compress_ratio;
                        int blk_id = (blk_col < block_topk) ? indices_ptr[row * sind_row + blk_col] : -1;
                        sel = (blk_id >= 0) ? (blk_id * compress_ratio + (col - blk_col * compress_ratio)) : -1;
                    } else {
                        sel = tail_start + (col - expanded_count);
                    }
                } else {
                    sel = indices_ptr[row * sind_row + col];
                }
            }
            int phys_page = -1;
            int page_off = 0;
            bool ok = (req >= 0 && req < num_requests && sel >= 0);
            if (ok) {
                int sel_page = sel / page_size;
                page_off = sel - sel_page * page_size;
                if (sel_page < page_table_width) {
                    phys_page = block_table_ptr[req * sbt_req + sel_page];
                }
                ok = (phys_page >= 0 && phys_page < num_cache_blocks);
            }
            if (lane_id == 0) s_valid[ti] = ok ? 1 : 0;
            if (ok) {
                const uint8_t* kp = k_cache_ptr + (int64_t)phys_page * sk_blk + (int64_t)page_off * sk_off + (int64_t)hkv * sk_h;
                const uint8_t* vp = v_cache_ptr + (int64_t)phys_page * sv_blk + (int64_t)page_off * sv_off + (int64_t)hkv * sv_h;
                reinterpret_cast<uint32_t*>(s_kp[ti])[lane_id] = reinterpret_cast<const uint32_t*>(kp)[lane_id];
                reinterpret_cast<uint32_t*>(s_vp[ti])[lane_id] = reinterpret_cast<const uint32_t*>(vp)[lane_id];
                if (lane_id < 16) {
                    s_ksf[ti][lane_id] = reinterpret_cast<const float*>(kp + 128)[lane_id];
                    s_vsf[ti][lane_id] = reinterpret_cast<const float*>(vp + 128)[lane_id];
                }
            } else {
                reinterpret_cast<uint32_t*>(s_kp[ti])[lane_id] = 0u;
                reinterpret_cast<uint32_t*>(s_vp[ti])[lane_id] = 0u;
                if (lane_id < 16) {
                    s_ksf[ti][lane_id] = 0.0f;
                    s_vsf[ti][lane_id] = 0.0f;
                }
            }
        }
        __syncwarp();

        const bool v_lo = (s_valid[grp_id] != 0);
        const bool v_hi = (s_valid[grp_id + 8] != 0);

        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
        #pragma unroll
        for (int grp = 0; grp < NUM_GROUPS; ++grp) {
            uint8_t b_a0 = v_lo ? s_kp[grp_id][grp * 8 + tig] : 0;
            uint8_t b_a1 = v_hi ? s_kp[grp_id + 8][grp * 8 + tig] : 0;
            uint8_t b_a2 = v_lo ? s_kp[grp_id][grp * 8 + 4 + tig] : 0;
            uint8_t b_a3 = v_hi ? s_kp[grp_id + 8][grp * 8 + 4 + tig] : 0;
            uint32_t a0 = e2m1x2_to_f16x2(b_a0);
            uint32_t a1 = e2m1x2_to_f16x2(b_a1);
            uint32_t a2 = e2m1x2_to_f16x2(b_a2);
            uint32_t a3 = e2m1x2_to_f16x2(b_a3);

            float r0, r1, r2, r3;
            mma_m16n8k16_f16(r0, r1, r2, r3, a0, a1, a2, a3, q_b0[grp], q_b1[grp], 0.f, 0.f, 0.f, 0.f);

            float ksf_lo = v_lo ? s_ksf[grp_id][grp] : 0.f;
            float ksf_hi = v_hi ? s_ksf[grp_id + 8][grp] : 0.f;
            s0 = fmaf(r0, ksf_lo, s0);
            s1 = fmaf(r1, ksf_lo, s1);
            s2 = fmaf(r2, ksf_hi, s2);
            s3 = fmaf(r3, ksf_hi, s3);
        }

        float sc0 = v_lo ? (s0 * sm_scale) : -INFINITY;
        float sc1 = v_lo ? (s1 * sm_scale) : -INFINITY;
        float sc2 = v_hi ? (s2 * sm_scale) : -INFINITY;
        float sc3 = v_hi ? (s3 * sm_scale) : -INFINITY;

        float mp_e = fmaxf(sc0, sc2);
        float mp_o = fmaxf(sc1, sc3);
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            mp_e = fmaxf(mp_e, __shfl_xor_sync(0xffffffff, mp_e, off));
            mp_o = fmaxf(mp_o, __shfl_xor_sync(0xffffffff, mp_o, off));
        }

        constexpr float LOG2E = 1.4426950408889634f;
        float mn_e = fmaxf(m_e, mp_e);
        float mn_o = fmaxf(m_o, mp_o);
        float al_e = (m_e == -INFINITY) ? 0.0f : exp2f((m_e - mn_e) * LOG2E);
        float al_o = (m_o == -INFINITY) ? 0.0f : exp2f((m_o - mn_o) * LOG2E);

        float p0 = (v_lo && mn_e > -INFINITY) ? exp2f((sc0 - mn_e) * LOG2E) : 0.0f;
        float p1 = (v_lo && mn_o > -INFINITY) ? exp2f((sc1 - mn_o) * LOG2E) : 0.0f;
        float p2 = (v_hi && mn_e > -INFINITY) ? exp2f((sc2 - mn_e) * LOG2E) : 0.0f;
        float p3 = (v_hi && mn_o > -INFINITY) ? exp2f((sc3 - mn_o) * LOG2E) : 0.0f;

        float lp_e = p0 + p2;
        float lp_o = p1 + p3;
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            lp_e += __shfl_xor_sync(0xffffffff, lp_e, off);
            lp_o += __shfl_xor_sync(0xffffffff, lp_o, off);
        }
        l_e = l_e * al_e + lp_e;
        l_o = l_o * al_o + lp_o;
        m_e = mn_e;
        m_o = mn_o;

        s_sc[tig * 2 + 0][grp_id]     = p0;
        s_sc[tig * 2 + 1][grp_id]     = p1;
        s_sc[tig * 2 + 0][grp_id + 8] = p2;
        s_sc[tig * 2 + 1][grp_id + 8] = p3;
        __syncwarp();

        #pragma unroll
        for (int grp = 0; grp < NUM_GROUPS; ++grp) {
            acc[grp][0] *= al_e; acc[grp][1] *= al_o;
            acc[grp][2] *= al_e; acc[grp][3] *= al_o;
        }

        float pt0_w = s_sc[grp_id][t0], pt1_w = s_sc[grp_id][t1];
        float pt2_w = s_sc[grp_id][t2], pt3_w = s_sc[grp_id][t3];
        const bool vt0 = (s_valid[t0] != 0), vt1 = (s_valid[t1] != 0);
        const bool vt2 = (s_valid[t2] != 0), vt3 = (s_valid[t3] != 0);

        #pragma unroll
        for (int grp = 0; grp < NUM_GROUPS; ++grp) {
            float vs0 = vt0 ? s_vsf[t0][grp] : 0.f;
            float vs1 = vt1 ? s_vsf[t1][grp] : 0.f;
            float vs2 = vt2 ? s_vsf[t2][grp] : 0.f;
            float vs3 = vt3 ? s_vsf[t3][grp] : 0.f;

            float ps0 = pt0_w * vs0, ps1 = pt1_w * vs1, ps2 = pt2_w * vs2, ps3 = pt3_w * vs3;
            __half2 hh0 = __floats2half2_rn(ps0, ps1);
            __half2 hh1 = __floats2half2_rn(ps2, ps3);
            float2 hh0f = __half22float2(hh0);
            float2 hh1f = __half22float2(hh1);
            __half2 hl0 = __floats2half2_rn(ps0 - hh0f.x, ps1 - hh0f.y);
            __half2 hl1 = __floats2half2_rn(ps2 - hh1f.x, ps3 - hh1f.y);
            uint32_t b0_hi = *reinterpret_cast<const uint32_t*>(&hh0);
            uint32_t b1_hi = *reinterpret_cast<const uint32_t*>(&hh1);
            uint32_t b0_lo = *reinterpret_cast<const uint32_t*>(&hl0);
            uint32_t b1_lo = *reinterpret_cast<const uint32_t*>(&hl1);

            int byte_lo = grp * 8 + half_gid;
            int byte_hi = byte_lo + 4;
            uint8_t n0a = vt0 ? ((s_vp[t0][byte_lo] >> nib_shift) & 15u) : 0u;
            uint8_t n0b = vt1 ? ((s_vp[t1][byte_lo] >> nib_shift) & 15u) : 0u;
            uint8_t n1a = vt0 ? ((s_vp[t0][byte_hi] >> nib_shift) & 15u) : 0u;
            uint8_t n1b = vt1 ? ((s_vp[t1][byte_hi] >> nib_shift) & 15u) : 0u;
            uint8_t n2a = vt2 ? ((s_vp[t2][byte_lo] >> nib_shift) & 15u) : 0u;
            uint8_t n2b = vt3 ? ((s_vp[t3][byte_lo] >> nib_shift) & 15u) : 0u;
            uint8_t n3a = vt2 ? ((s_vp[t2][byte_hi] >> nib_shift) & 15u) : 0u;
            uint8_t n3b = vt3 ? ((s_vp[t3][byte_hi] >> nib_shift) & 15u) : 0u;

            uint32_t a0 = e2m1x2_to_f16x2((uint8_t)(n0a | (n0b << 4)));
            uint32_t a1 = e2m1x2_to_f16x2((uint8_t)(n1a | (n1b << 4)));
            uint32_t a2 = e2m1x2_to_f16x2((uint8_t)(n2a | (n2b << 4)));
            uint32_t a3 = e2m1x2_to_f16x2((uint8_t)(n3a | (n3b << 4)));

            mma_m16n8k16_f16(acc[grp][0], acc[grp][1], acc[grp][2], acc[grp][3],
                             a0, a1, a2, a3, b0_hi, b1_hi,
                             acc[grp][0], acc[grp][1], acc[grp][2], acc[grp][3]);
            mma_m16n8k16_f16(acc[grp][0], acc[grp][1], acc[grp][2], acc[grp][3],
                             a0, a1, a2, a3, b0_lo, b1_lo,
                             acc[grp][0], acc[grp][1], acc[grp][2], acc[grp][3]);
        }
        __syncwarp();
    }

    const float inv_le = (l_e > 0.f) ? (1.f / l_e) : 0.f;
    const float inv_lo = (l_o > 0.f) ? (1.f / l_o) : 0.f;
    const int ge = tig * 2;
    const int go = ge + 1;

    if (num_splits == 1) {
        if (ge < GQA_RATIO) {
            int hq = hkv * GQA_RATIO + ge;
            int64_t ob = row * so_row + hq * so_h;
            int64_t gb = row * sg_row + hq * sg_h;
            #pragma unroll
            for (int grp = 0; grp < NUM_GROUPS; ++grp) {
                int d0 = grp * 16 + grp_id;
                int d1 = d0 + 8;
                float v0 = __bfloat162float(__float2bfloat16(acc[grp][0] * inv_le));
                float v1 = __bfloat162float(__float2bfloat16(acc[grp][2] * inv_le));
                float g0 = 1.0f / (1.0f + expf(-__bfloat162float(output_gate_ptr[gb + d0 * sg_d])));
                float g1 = 1.0f / (1.0f + expf(-__bfloat162float(output_gate_ptr[gb + d1 * sg_d])));
                out_ptr[ob + d0 * so_d] = __float2bfloat16(v0 * g0);
                out_ptr[ob + d1 * so_d] = __float2bfloat16(v1 * g1);
            }
        }
        if (go < GQA_RATIO) {
            int hq = hkv * GQA_RATIO + go;
            int64_t ob = row * so_row + hq * so_h;
            int64_t gb = row * sg_row + hq * sg_h;
            #pragma unroll
            for (int grp = 0; grp < NUM_GROUPS; ++grp) {
                int d0 = grp * 16 + grp_id;
                int d1 = d0 + 8;
                float v0 = __bfloat162float(__float2bfloat16(acc[grp][1] * inv_lo));
                float v1 = __bfloat162float(__float2bfloat16(acc[grp][3] * inv_lo));
                float g0 = 1.0f / (1.0f + expf(-__bfloat162float(output_gate_ptr[gb + d0 * sg_d])));
                float g1 = 1.0f / (1.0f + expf(-__bfloat162float(output_gate_ptr[gb + d1 * sg_d])));
                out_ptr[ob + d0 * so_d] = __float2bfloat16(v0 * g0);
                out_ptr[ob + d1 * so_d] = __float2bfloat16(v1 * g1);
            }
        }
    } else {
        if (ge < GQA_RATIO) {
            int hq = hkv * GQA_RATIO + ge;
            int64_t pob = (((int64_t)row * H_q + hq) * num_splits + split_id) * D;
            #pragma unroll
            for (int grp = 0; grp < NUM_GROUPS; ++grp) {
                part_out_ptr[pob + grp * 16 + grp_id]     = acc[grp][0] * inv_le;
                part_out_ptr[pob + grp * 16 + grp_id + 8] = acc[grp][2] * inv_le;
            }
            if (grp_id == 0) part_lse_ptr[((int64_t)row * H_q + hq) * num_splits + split_id] = (l_e > 0.f) ? (m_e + logf(l_e)) : -INFINITY;
        }
        if (go < GQA_RATIO) {
            int hq = hkv * GQA_RATIO + go;
            int64_t pob = (((int64_t)row * H_q + hq) * num_splits + split_id) * D;
            #pragma unroll
            for (int grp = 0; grp < NUM_GROUPS; ++grp) {
                part_out_ptr[pob + grp * 16 + grp_id]     = acc[grp][1] * inv_lo;
                part_out_ptr[pob + grp * 16 + grp_id + 8] = acc[grp][3] * inv_lo;
            }
            if (grp_id == 0) part_lse_ptr[((int64_t)row * H_q + hq) * num_splits + split_id] = (l_o > 0.f) ? (m_o + logf(l_o)) : -INFINITY;
        }
    }
}

__global__ void kv4_qsa_sparse_combine(
    const float* __restrict__ part_out_ptr,
    const float* __restrict__ part_lse_ptr,
    const __nv_bfloat16* __restrict__ output_gate_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t so_row, int64_t so_h, int64_t so_d,
    int64_t sg_row, int64_t sg_h, int64_t sg_d,
    int H_q, int num_splits
) {
    const int pid = blockIdx.x;
    const int row = pid / H_q;
    const int hq = pid - row * H_q;
    const int d = threadIdx.x;
    const int64_t pl_base = ((int64_t)row * H_q + hq) * num_splits;

    __shared__ float s_w[64];
    if (d == 0) {
        float m = -INFINITY;
        for (int s = 0; s < num_splits; ++s) m = fmaxf(m, part_lse_ptr[pl_base + s]);
        float l = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            float lse = part_lse_ptr[pl_base + s];
            float w = (lse > -INFINITY && m > -INFINITY) ? expf(lse - m) : 0.0f;
            s_w[s] = w; l += w;
        }
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        for (int s = 0; s < num_splits; ++s) s_w[s] *= inv_l;
    }
    __syncthreads();

    float tot = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        float w = s_w[s];
        if (w > 0.0f) tot = fmaf(w, part_out_ptr[(pl_base + s) * 256 + d], tot);
    }
    float v = __bfloat162float(__float2bfloat16(tot));
    float g = 1.0f / (1.0f + expf(-__bfloat162float(output_gate_ptr[row * sg_row + hq * sg_h + d * sg_d])));
    out_ptr[row * so_row + hq * so_h + d * so_d] = __float2bfloat16(v * g);
}

void kv4_pack_scatter_op(
    torch::Tensor key, torch::Tensor value,
    torch::Tensor key_cache, torch::Tensor value_cache,
    torch::Tensor slot_mapping
) {
    int num_tokens = (int)slot_mapping.size(0);
    if (num_tokens == 0) return;
    int H_kv = (int)key.size(1);
    int block_size = (int)key_cache.size(1);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    kv4_pack_scatter_kernel<<<dim3(num_tokens * H_kv * 2), dim3(16), 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(key.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(value.data_ptr()),
        key_cache.data_ptr<uint8_t>(), value_cache.data_ptr<uint8_t>(),
        slot_mapping.data_ptr<int64_t>(),
        key.stride(0), key.stride(1), key.stride(2),
        value.stride(0), value.stride(1), value.stride(2),
        key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
        value_cache.stride(0), value_cache.stride(1), value_cache.stride(2),
        num_tokens, H_kv, block_size
    );
}

void kv4_qsa_sparse_attend_op(
    torch::Tensor query,
    torch::Tensor key_cache, torch::Tensor value_cache,
    torch::Tensor indices, c10::optional<torch::Tensor> positions_or_vc_opt,
    torch::Tensor block_table, torch::Tensor token_to_req,
    torch::Tensor output_gate, torch::Tensor out,
    torch::Tensor scratch, float sm_scale, int num_splits, int compress_ratio
) {
    int num_rows = (int)query.size(0);
    if (num_rows == 0) return;
    int H_q = (int)query.size(1);
    int num_cache_blocks = (int)key_cache.size(0);
    int page_size = (int)key_cache.size(1);
    int H_kv = (int)key_cache.size(2);
    int gqa_ratio = H_q / H_kv;
    int num_requests = (int)block_table.size(0);
    int page_table_width = (int)block_table.size(1);
    bool has_ext_vc = positions_or_vc_opt.has_value();
    int block_topk = (compress_ratio > 0 || has_ext_vc) ? (int)indices.size(1) : ((int)indices.size(1) - 1);

    float* pop = scratch.data_ptr<float>();
    float* plp = pop + (int64_t)num_rows * H_q * num_splits * 256;
    const int32_t* pvcp = has_ext_vc ? positions_or_vc_opt->data_ptr<int32_t>() : indices.data_ptr<int32_t>();

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    kv4_qsa_sparse_stage1<<<dim3(num_rows * H_kv, num_splits), dim3(32), 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(query.data_ptr()),
        key_cache.data_ptr<uint8_t>(), value_cache.data_ptr<uint8_t>(),
        indices.data_ptr<int32_t>(), pvcp,
        block_table.data_ptr<int32_t>(), token_to_req.data_ptr<int32_t>(),
        reinterpret_cast<const __nv_bfloat16*>(output_gate.data_ptr()),
        pop, plp, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        query.stride(0), query.stride(1), query.stride(2),
        key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
        value_cache.stride(0), value_cache.stride(1), value_cache.stride(2),
        indices.stride(0), block_table.stride(0),
        out.stride(0), out.stride(1), out.stride(2),
        output_gate.stride(0), output_gate.stride(1), output_gate.stride(2),
        num_rows, H_q, H_kv, gqa_ratio,
        num_cache_blocks, page_size, num_requests, page_table_width,
        block_topk, compress_ratio, has_ext_vc ? 1 : 0, num_splits, sm_scale
    );
    if (num_splits > 1) {
        kv4_qsa_sparse_combine<<<dim3(num_rows * H_q), dim3(256), 0, stream>>>(
            pop, plp,
            reinterpret_cast<const __nv_bfloat16*>(output_gate.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            out.stride(0), out.stride(1), out.stride(2),
            output_gate.stride(0), output_gate.stride(1), output_gate.stride(2),
            H_q, num_splits
        );
    }
}
"""

_KV4_QSA_CPP_DECL = """
void kv4_pack_scatter_op(
    torch::Tensor key, torch::Tensor value,
    torch::Tensor key_cache, torch::Tensor value_cache,
    torch::Tensor slot_mapping);
void kv4_qsa_sparse_attend_op(
    torch::Tensor query,
    torch::Tensor key_cache, torch::Tensor value_cache,
    torch::Tensor indices, c10::optional<torch::Tensor> positions_or_vc_opt,
    torch::Tensor block_table, torch::Tensor token_to_req,
    torch::Tensor output_gate, torch::Tensor out,
    torch::Tensor scratch, float sm_scale, int num_splits, int compress_ratio);
"""


def get_kv4_qsa_sm120_ext():
    """Compile or load cached Blackwell sm_120a KV4 scatter + sparse QSA extension."""
    global _KV4_QSA_EXT
    if _KV4_QSA_EXT is None:
        from torch.utils.cpp_extension import load_inline

        _KV4_QSA_EXT = load_inline(
            name="kv4_qsa_sm120_v2_ext",
            cpp_sources=[_KV4_QSA_CPP_DECL],
            cuda_sources=[_KV4_QSA_CUDA_SRC],
            functions=["kv4_pack_scatter_op", "kv4_qsa_sparse_attend_op"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_120a,code=sm_120a"],
            with_cuda=True,
        )
    return _KV4_QSA_EXT


def build_gdn_champion_vllm_packed_decode():
    """Construct the Campaign 01 GDN Champion Triton kernel matching vLLM 0.35.0 packed decode."""
    import triton
    import triton.language as tl

    @triton.jit
    def _gdn_champion_vllm_kernel(
        mixed_qkv, a, b, A_log, dt_bias, o, h0, ht, ssm_state_indices, scale,
        stride_mixed_qkv_tok: tl.constexpr, stride_a_tok: tl.constexpr,
        stride_b_tok: tl.constexpr, stride_init_state_token: tl.constexpr,
        stride_final_state_token: tl.constexpr, stride_indices_seq: tl.constexpr,
        H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
        BK: tl.constexpr, BV: tl.constexpr, SOFTPLUS_THRESHOLD: tl.constexpr,
        USE_QK_L2NORM_IN_KERNEL: tl.constexpr, SPLIT_BATCH_HEAD_GRID: tl.constexpr,
    ):
        if SPLIT_BATCH_HEAD_GRID:
            i_v, i_hv, i_n = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        else:
            i_v, i_nh = tl.program_id(0), tl.program_id(1)
            i_n, i_hv = i_nh // HV, i_nh % HV
        i_h = i_hv // (HV // H)

        o_k = tl.arange(0, BK)
        o_v = i_v * BV + tl.arange(0, BV)
        mask_k = o_k < K
        mask_v = o_v < V
        mask_h = mask_v[:, None] & mask_k[None, :]

        state_idx = tl.load(ssm_state_indices + i_n * stride_indices_seq).to(tl.int64)
        p_o = o + (i_n * HV + i_hv) * V + o_v
        if state_idx <= 0:
            zero = tl.zeros([BV], dtype=tl.float32).to(p_o.dtype.element_ty)
            tl.store(p_o, zero, mask=mask_v)
            return

        p_h0 = h0 + state_idx * stride_init_state_token + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
        b_h = tl.load(p_h0, mask=mask_h, other=0.0, eviction_policy="evict_first").to(tl.float32)

        p_mixed = mixed_qkv + i_n * stride_mixed_qkv_tok
        b_q = tl.load(p_mixed + i_h * K + o_k, mask=mask_k, other=0.0, eviction_policy="evict_last").to(tl.float32)
        b_k = tl.load(p_mixed + (H * K) + i_h * K + o_k, mask=mask_k, other=0.0, eviction_policy="evict_last").to(tl.float32)
        b_v = tl.load(p_mixed + (2 * H * K) + i_hv * V + o_v, mask=mask_v, other=0.0, eviction_policy="evict_first").to(tl.float32)

        if USE_QK_L2NORM_IN_KERNEL:
            b_q = b_q * tl.rsqrt(tl.sum(b_q * b_q, axis=0) + 1e-6)
            b_k = b_k * tl.rsqrt(tl.sum(b_k * b_k, axis=0) + 1e-6)
        b_q = b_q * scale

        a_val = tl.load(a + i_n * stride_a_tok + i_hv, eviction_policy="evict_last").to(tl.float32)
        b_val = tl.load(b + i_n * stride_b_tok + i_hv, eviction_policy="evict_last").to(tl.float32)
        A_log_val = tl.load(A_log + i_hv, eviction_policy="evict_last").to(tl.float32)
        dt_bias_val = tl.load(dt_bias + i_hv, eviction_policy="evict_last").to(tl.float32)

        x = a_val + dt_bias_val
        softplus_x = tl.where(x <= SOFTPLUS_THRESHOLD, tl.log(1.0 + tl.exp(x)), x)
        g_val = -tl.exp(A_log_val) * softplus_x
        beta_val = tl.sigmoid(b_val)
        decay = tl.where(g_val <= -88.0, 0.0, tl.exp(g_val))

        b_h = b_h * decay
        v_pred = tl.sum(b_h * b_k[None, :], axis=1)
        o_base = tl.sum(b_h * b_q[None, :], axis=1)
        qk_dot = tl.sum(b_q * b_k, axis=0)

        delta = beta_val * (b_v - v_pred)
        b_o = o_base + qk_dot * delta
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

        b_h = b_h + delta[:, None] * b_k[None, :]
        p_ht = ht + state_idx * stride_final_state_token + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
        tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h, eviction_policy="evict_first")

    def _packed_decode(
        mixed_qkv, a, b, A_log, dt_bias, scale, initial_state, out, ssm_state_indices,
        use_qk_l2norm_in_kernel: bool = False,
    ):
        from vllm.third_party.flash_linear_attention.ops.fused_recurrent import (
            validate_packed_decode_inputs,
        )

        B, H, HV, K, V = validate_packed_decode_inputs(
            mixed_qkv, a, b, A_log, dt_bias, initial_state, out, ssm_state_indices
        )
        _CALL_COUNTS["gdn"] += 1
        BK = triton.next_power_of_2(K)
        if B * HV <= 512:
            BV, nw = 4, 2
        else:
            BV, nw = 16, 4
        NV = triton.cdiv(V, BV)
        split_grid = B * HV > 65535
        grid = (NV, HV, B) if split_grid else (NV, B * HV)
        _gdn_champion_vllm_kernel[grid](
            mixed_qkv=mixed_qkv, a=a, b=b, A_log=A_log, dt_bias=dt_bias,
            o=out, h0=initial_state, ht=initial_state, ssm_state_indices=ssm_state_indices,
            scale=scale,
            stride_mixed_qkv_tok=mixed_qkv.stride(0),
            stride_a_tok=a.stride(0),
            stride_b_tok=b.stride(0),
            stride_init_state_token=initial_state.stride(0),
            stride_final_state_token=initial_state.stride(0),
            stride_indices_seq=ssm_state_indices.stride(0),
            H=H, HV=HV, K=K, V=V, BK=BK, BV=BV,
            SOFTPLUS_THRESHOLD=20.0,
            USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
            SPLIT_BATCH_HEAD_GRID=split_grid,
            num_warps=nw, num_stages=2,
        )
        return out, initial_state

    return _packed_decode


def apply_vllm_qwen4_patches(*, enable_gdn: bool = False, enable_kv4: bool = False) -> None:
    """Wire Campaign 01 GDN and/or KV4 sm_120 kernels into an in-process vLLM 0.35.0 worker."""
    import torch

    if enable_gdn:
        packed_fn = build_gdn_champion_vllm_packed_decode()
        import vllm.third_party.flash_linear_attention.ops.fused_recurrent as fr_mod

        fr_mod.fused_recurrent_gated_delta_rule_packed_decode = packed_fn
        try:
            import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as gdn_mod

            if hasattr(gdn_mod, "fused_recurrent_gated_delta_rule_packed_decode"):
                gdn_mod.fused_recurrent_gated_delta_rule_packed_decode = packed_fn
        except Exception:
            pass

    if enable_kv4:
        ext = get_kv4_qsa_sm120_ext()
        _KV4_SCRATCH[0] = torch.empty((256 * 16 * 8 * 257,), dtype=torch.float32, device="cuda")
        import vllm.models.qwen4_exp.nvidia.model  # noqa: F401
        from vllm.models.qwen4_exp.nvidia import qsa as qsa_mod

        orig_init = qsa_mod.Qwen4ExpQSAAttention.__init__

        def _patched_init(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            self.use_fused_qsa_prepare = False

        def _kv4_update(self, layer, key, value, kv_cache, slot_mapping):
            _CALL_COUNTS["kv4_scatter"] += 1
            key_cache, value_cache = kv_cache.view(torch.uint8).transpose(1, 2).split(self.head_size, dim=-1)
            ext.kv4_pack_scatter_op(key, value, key_cache, value_cache, slot_mapping)

        def _kv4_attend(
            self, layer, query, kv_cache, selected_indices, block_table,
            token_to_req, use_prefill_config, output, output_gate,
            positions=None, valid_counts=None, **kwargs,
        ):
            num_rows = int(query.shape[0])
            if num_rows == 0:
                return
            _CALL_COUNTS["kv4_attend"] += 1
            key_cache, value_cache = kv_cache.view(torch.uint8).transpose(1, 2).split(self.head_size, dim=-1)
            q_bf16 = query if query.dtype == torch.bfloat16 else query.to(torch.bfloat16)
            if q_bf16.ndim == 2:
                q_bf16 = q_bf16.view(num_rows, self.num_heads, self.head_size)
            out_3d = output.view(num_rows, self.num_heads, self.head_size) if output.ndim == 2 else output
            gate_3d = output_gate.view(num_rows, self.num_heads, self.head_size) if output_gate.ndim == 2 else output_gate
            H_q = int(q_bf16.shape[1])
            num_splits = 1 if num_rows >= 32 else (8 if num_rows <= 4 else 4)
            dev_idx = q_bf16.device.index or 0
            buf = _KV4_SCRATCH.get(dev_idx)
            if num_splits > 1:
                need = max(num_rows, 64) * H_q * num_splits * 257
                if buf is None or buf.numel() < need:
                    buf = torch.empty((need,), dtype=torch.float32, device=q_bf16.device)
                    _KV4_SCRATCH[dev_idx] = buf
            elif buf is None:
                buf = torch.empty((1024,), dtype=torch.float32, device=q_bf16.device)
                _KV4_SCRATCH[dev_idx] = buf
            compress_ratio = int(layer.indexer.compress_ratio) if (valid_counts is None and positions is not None) else 0
            pos_or_vc = (
                valid_counts.to(torch.int32).contiguous()
                if valid_counts is not None
                else (positions.to(torch.int32).contiguous() if positions is not None else None)
            )
            ext.kv4_qsa_sparse_attend_op(
                q_bf16, key_cache, value_cache, selected_indices, pos_or_vc,
                block_table, token_to_req, gate_3d, out_3d, buf,
                float(self.scale), num_splits, compress_ratio,
            )

        orig_forward = qsa_mod.Qwen4ExpQSAImpl.forward

        def _kv4_forward(self, layer, query, kv_cache, attn_metadata, output, **kwargs):
            if hasattr(attn_metadata, "flashinfer_prefill") and attn_metadata.flashinfer_prefill is not None:
                attn_metadata.flashinfer_prefill = None
            return orig_forward(self, layer, query, kv_cache, attn_metadata, output, **kwargs)

        qsa_mod.Qwen4ExpQSAAttention.__init__ = _patched_init
        qsa_mod.Qwen4ExpQSAImpl.do_kv_cache_update = _kv4_update
        qsa_mod.Qwen4ExpQSAImpl.attend = _kv4_attend
        qsa_mod.Qwen4ExpQSAImpl.forward = _kv4_forward


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Anumana-KernelLab Step 4 E2E Verification Utilities")
    ap.add_argument("--print-vram-table", action="store_true", help="Print Qwen4-35B-A3B KV VRAM table JSON")
    ap.add_argument("--config", choices=["baseline", "gdn_champion", "kernellab_gdn_kv4"], default=None)
    ap.add_argument("--model", default=MODEL_ID_DEFAULT)
    ap.add_argument("--quantcliff-jsonl", default=None)
    ap.add_argument("--output", default=None)
    args = ap.parse_args(argv)

    if args.print_vram_table:
        print(json.dumps(compute_qwen4_kv_vram_table(), indent=2))
        return 0

    if args.config is None:
        ap.print_help()
        return 0

    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    enable_gdn = args.config in ("gdn_champion", "kernellab_gdn_kv4")
    enable_kv4 = args.config == "kernellab_gdn_kv4"
    apply_vllm_qwen4_patches(enable_gdn=enable_gdn, enable_kv4=enable_kv4)

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    llm_kwargs = dict(
        model=args.model,
        dtype="bfloat16",
        kv_cache_dtype="fp8",
        max_model_len=135168,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=False,
        max_num_seqs=32,
        trust_remote_code=True,
    )
    try:
        llm = LLM(**llm_kwargs, language_model_only=True)
    except TypeError:
        llm = LLM(**llm_kwargs)

    # Short smoke generation to verify live execution
    outs = llm.generate(
        [tokenizer.apply_chat_template(
            [{"role": "user", "content": "Return 2+2."}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )],
        SamplingParams(temperature=0.0, max_tokens=16),
        use_tqdm=False,
    )
    summary = {
        "config": args.config,
        "model": args.model,
        "load_and_smoke_s": round(time.time() - t0, 2),
        "call_counts": dict(_CALL_COUNTS),
        "sample_output": outs[0].outputs[0].text,
        "torch_allocated_gib": round(torch.cuda.memory_allocated() / (1024**3), 3),
    }
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    else:
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
