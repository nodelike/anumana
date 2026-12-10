"""KV4 Paged Decode Gen12 Island 3: Blackwell sm_120a Half-SMEM (4.6KB -> 16 CTAs/SM, STACK:0!) Split K/V cp.async Overlap + Plain-FMA K-Dot + Cached Scratch + Multi-CTA Combine."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <math.h>
#include <stdint.h>

template <typename T>
__device__ __forceinline__ float to_float(T x);
template <> __device__ __forceinline__ float to_float<float>(float x) { return x; }
template <> __device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 x) { return __bfloat162float(x); }
template <> __device__ __forceinline__ float to_float<__half>(__half x) { return __half2float(x); }

template <typename T>
__device__ __forceinline__ T from_float(float x);
template <> __device__ __forceinline__ float from_float<float>(float x) { return x; }
template <> __device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float x) { return __float2bfloat16(x); }
template <> __device__ __forceinline__ __half from_float<__half>(float x) { return __float2half(x); }

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ uint32_t e2m1x2_to_f16x2(uint8_t packed_byte) {
    __half2_raw h2r = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(packed_byte), __NV_E2M1);
    return *reinterpret_cast<const uint32_t*>(&h2r);
}

__device__ __forceinline__ uint32_t affine4x2_to_f16x2(uint8_t packed_byte) {
    __half2 h2 = __floats2half2_rn((float)(packed_byte & 15u) - 8.0f, (float)((packed_byte >> 4) & 15u) - 8.0f);
    return *reinterpret_cast<const uint32_t*>(&h2);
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
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

// HALF-SMEM (4.6 KB -> 16 CTAs/SM = 16 warps/SM, +23% occupancy vs 2-stage, STACK:0!)
// Full K/V cp.async overlap: V(lp) overlaps Q@K^T(lp), and K(lp+1) overlaps P@V(lp)!
template <typename scalar_t, bool IS_E2M1, bool HAS_ZEROS>
__global__ __launch_bounds__(32, 16) void kv4_g12_1stage_lb16_stage1(
    const scalar_t* __restrict__ q_ptr,
    const uint8_t* __restrict__ k_pack_ptr,
    const uint8_t* __restrict__ v_pack_ptr,
    const float* __restrict__ k_sf_ptr,
    const float* __restrict__ v_sf_ptr,
    const float* __restrict__ k_z_ptr,
    const float* __restrict__ v_z_ptr,
    const int32_t* __restrict__ bt_ptr,
    const int32_t* __restrict__ seq_lens_ptr,
    float* __restrict__ part_out_ptr,
    float* __restrict__ part_lse_ptr,
    scalar_t* __restrict__ direct_out_ptr,
    int64_t sqb, int64_t sqh, int64_t sqd,
    int64_t skp, int64_t skt, int64_t skh, int64_t skd,
    int64_t svp, int64_t svt, int64_t svh, int64_t svd,
    int64_t sksp, int64_t skst, int64_t sksh, int64_t sksg,
    int64_t svsp, int64_t svst, int64_t svsh, int64_t svsg,
    int64_t sbtb, int64_t sbtp,
    int64_t sob, int64_t soh, int64_t sod,
    int H_q, int H_kv, int GQA_RATIO, int GQA_TILES, int D, int PAGE_SIZE,
    int PAGES_PER_SPLIT, int NUM_SPLITS, float sm_scale
) {
    const int pid_x = blockIdx.x;
    const int pid_s = blockIdx.y;
    const int gqa_tile = pid_x % GQA_TILES;
    const int pid_bhkv = pid_x / GQA_TILES;
    const int b_idx = pid_bhkv / H_kv;
    const int hkv_idx = pid_bhkv - b_idx * H_kv;
    const int g_base = gqa_tile * 8;

    const int lane_id = threadIdx.x;
    const int grp_id = lane_id >> 2;
    const int tig = lane_id & 3;

    const int seq_len = seq_lens_ptr[b_idx];
    const int start_page = pid_s * PAGES_PER_SPLIT;
    const int start_tok = start_page * PAGE_SIZE;

    if (start_tok >= seq_len) {
        if (NUM_SPLITS > 1) {
            if (lane_id < 8 && (g_base + lane_id) < GQA_RATIO) {
                int hq = hkv_idx * GQA_RATIO + g_base + lane_id;
                part_lse_ptr[((int64_t)b_idx * H_q + hq) * NUM_SPLITS + pid_s] = -INFINITY;
            }
        } else {
            for (int idx = lane_id; idx < 8 * D; idx += 32) {
                int g_loc = idx / D;
                int d = idx - g_loc * D;
                if (g_base + g_loc < GQA_RATIO) {
                    int hq = hkv_idx * GQA_RATIO + g_base + g_loc;
                    direct_out_ptr[b_idx * sob + hq * soh + d * sod] = from_float<scalar_t>(0.0f);
                }
            }
        }
        return;
    }

    const int num_pages_total = (seq_len + PAGE_SIZE - 1) / PAGE_SIZE;
    const int end_page = min(start_page + PAGES_PER_SPLIT, num_pages_total);
    const int half_d = D >> 1;
    const int num_groups = D >> 4;

    __shared__ __align__(16) uint8_t s_kp[16][64];
    __shared__ __align__(16) uint8_t s_vp[16][64];
    __shared__ __align__(16) float s_ksf[16][8];
    __shared__ __align__(16) float s_vsf[16][8];
    __shared__ __align__(16) float s_sc[8][17];

    uint32_t q_b0[8], q_b1[8];
    #pragma unroll
    for (int grp = 0; grp < 8; ++grp) {
        int g_abs = g_base + grp_id;
        if (g_abs < GQA_RATIO && grp < num_groups) {
            int hq = hkv_idx * GQA_RATIO + g_abs;
            int64_t qb = b_idx * sqb + hq * sqh;
            int d0 = grp * 16 + tig * 2;
            int d1 = grp * 16 + tig * 2 + 8;
            __half2 h0 = __floats2half2_rn(to_float(q_ptr[qb + d0 * sqd]), to_float(q_ptr[qb + (d0 + 1) * sqd]));
            __half2 h1 = __floats2half2_rn(to_float(q_ptr[qb + d1 * sqd]), to_float(q_ptr[qb + (d1 + 1) * sqd]));
            q_b0[grp] = *reinterpret_cast<const uint32_t*>(&h0);
            q_b1[grp] = *reinterpret_cast<const uint32_t*>(&h1);
        } else {
            q_b0[grp] = 0u;
            q_b1[grp] = 0u;
        }
    }

    float acc[8][4];
    #pragma unroll
    for (int grp = 0; grp < 8; ++grp) {
        acc[grp][0] = 0.0f; acc[grp][1] = 0.0f; acc[grp][2] = 0.0f; acc[grp][3] = 0.0f;
    }
    float m_e = -INFINITY, l_e = 0.0f;
    float m_o = -INFINITY, l_o = 0.0f;

    const bool fast_16_128 = (PAGE_SIZE == 16 && D == 128 && skd == 1 && svd == 1 && sksg == 1 && svsg == 1 && (IS_E2M1 || !HAS_ZEROS));
    const int pt0 = lane_id >> 2;
    const int c0 = lane_id & 3;
    const int pt1 = pt0 + 8;
    const int pts = lane_id >> 1;
    const int cs = lane_id & 1;

    const int t0 = tig * 2, t1 = t0 + 1, t2 = t0 + 8, t3 = t0 + 9;
    const int nib_shift = (grp_id & 1) << 2;
    const int half_gid = grp_id >> 1;

    auto compute_qk_softmax = [&](int chunk_toks, int phys_page, int p_off) {
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
        const bool v_lo = (grp_id < chunk_toks);
        const bool v_hi = (grp_id + 8 < chunk_toks);

        #pragma unroll
        for (int grp = 0; grp < 8; ++grp) {
            if (grp < num_groups) {
                uint8_t b_a0 = v_lo ? s_kp[grp_id][grp * 8 + tig] : 0;
                uint8_t b_a1 = v_hi ? s_kp[grp_id + 8][grp * 8 + tig] : 0;
                uint8_t b_a2 = v_lo ? s_kp[grp_id][grp * 8 + 4 + tig] : 0;
                uint8_t b_a3 = v_hi ? s_kp[grp_id + 8][grp * 8 + 4 + tig] : 0;
                uint32_t a0 = IS_E2M1 ? e2m1x2_to_f16x2(b_a0) : affine4x2_to_f16x2(b_a0);
                uint32_t a1 = IS_E2M1 ? e2m1x2_to_f16x2(b_a1) : affine4x2_to_f16x2(b_a1);
                uint32_t a2 = IS_E2M1 ? e2m1x2_to_f16x2(b_a2) : affine4x2_to_f16x2(b_a2);
                uint32_t a3 = IS_E2M1 ? e2m1x2_to_f16x2(b_a3) : affine4x2_to_f16x2(b_a3);

                float r0, r1, r2, r3;
                mma_m16n8k16_f16(r0, r1, r2, r3, a0, a1, a2, a3, q_b0[grp], q_b1[grp], 0.f, 0.f, 0.f, 0.f);

                float ksf_lo = v_lo ? s_ksf[grp_id][grp] : 0.f;
                float ksf_hi = v_hi ? s_ksf[grp_id + 8][grp] : 0.f;
                s0 = fmaf(r0, ksf_lo, s0);
                s1 = fmaf(r1, ksf_lo, s1);
                s2 = fmaf(r2, ksf_hi, s2);
                s3 = fmaf(r3, ksf_hi, s3);

                if constexpr (!IS_E2M1 && HAS_ZEROS) {
                    float kz_lo = v_lo ? k_z_ptr[phys_page * sksp + (p_off + grp_id) * skst + hkv_idx * sksh + grp * sksg] : 0.f;
                    float kz_hi = v_hi ? k_z_ptr[phys_page * sksp + (p_off + grp_id + 8) * skst + hkv_idx * sksh + grp * sksg] : 0.f;
                    int h_e = g_base + tig * 2;
                    int h_o = h_e + 1;
                    float qs_e = 0.f, qs_o = 0.f;
                    if (h_e < GQA_RATIO) {
                        int64_t qbe = b_idx * sqb + (hkv_idx * GQA_RATIO + h_e) * sqh + grp * 16 * sqd;
                        for (int i = 0; i < 16; ++i) qs_e += to_float(q_ptr[qbe + i * sqd]);
                    }
                    if (h_o < GQA_RATIO) {
                        int64_t qbo = b_idx * sqb + (hkv_idx * GQA_RATIO + h_o) * sqh + grp * 16 * sqd;
                        for (int i = 0; i < 16; ++i) qs_o += to_float(q_ptr[qbo + i * sqd]);
                    }
                    s0 = fmaf(qs_e, kz_lo, s0);
                    s1 = fmaf(qs_o, kz_lo, s1);
                    s2 = fmaf(qs_e, kz_hi, s2);
                    s3 = fmaf(qs_o, kz_hi, s3);
                }
            }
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

        float p0 = v_lo ? exp2f((sc0 - mn_e) * LOG2E) : 0.0f;
        float p1 = v_lo ? exp2f((sc1 - mn_o) * LOG2E) : 0.0f;
        float p2 = v_hi ? exp2f((sc2 - mn_e) * LOG2E) : 0.0f;
        float p3 = v_hi ? exp2f((sc3 - mn_o) * LOG2E) : 0.0f;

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
        for (int grp = 0; grp < 8; ++grp) {
            acc[grp][0] *= al_e; acc[grp][1] *= al_o;
            acc[grp][2] *= al_e; acc[grp][3] *= al_o;
        }
    };

    auto compute_pv = [&](int chunk_toks, int phys_page, int p_off) {
        float pt0_w = s_sc[grp_id][t0], pt1_w = s_sc[grp_id][t1];
        float pt2_w = s_sc[grp_id][t2], pt3_w = s_sc[grp_id][t3];
        const bool vt0 = (t0 < chunk_toks), vt1 = (t1 < chunk_toks);
        const bool vt2 = (t2 < chunk_toks), vt3 = (t3 < chunk_toks);

        #pragma unroll
        for (int grp = 0; grp < 8; ++grp) {
            if (grp < num_groups) {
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

                uint32_t a0 = IS_E2M1 ? e2m1x2_to_f16x2((uint8_t)(n0a | (n0b << 4))) : affine4x2_to_f16x2((uint8_t)(n0a | (n0b << 4)));
                uint32_t a1 = IS_E2M1 ? e2m1x2_to_f16x2((uint8_t)(n1a | (n1b << 4))) : affine4x2_to_f16x2((uint8_t)(n1a | (n1b << 4)));
                uint32_t a2 = IS_E2M1 ? e2m1x2_to_f16x2((uint8_t)(n2a | (n2b << 4))) : affine4x2_to_f16x2((uint8_t)(n2a | (n2b << 4)));
                uint32_t a3 = IS_E2M1 ? e2m1x2_to_f16x2((uint8_t)(n3a | (n3b << 4))) : affine4x2_to_f16x2((uint8_t)(n3a | (n3b << 4)));

                mma_m16n8k16_f16(acc[grp][0], acc[grp][1], acc[grp][2], acc[grp][3],
                                 a0, a1, a2, a3, b0_hi, b1_hi,
                                 acc[grp][0], acc[grp][1], acc[grp][2], acc[grp][3]);
                mma_m16n8k16_f16(acc[grp][0], acc[grp][1], acc[grp][2], acc[grp][3],
                                 a0, a1, a2, a3, b0_lo, b1_lo,
                                 acc[grp][0], acc[grp][1], acc[grp][2], acc[grp][3]);

                if constexpr (!IS_E2M1 && HAS_ZEROS) {
                    float ze = 0.f, zo = 0.f;
                    for (int t = 0; t < chunk_toks; ++t) {
                        float vz = v_z_ptr[phys_page * svsp + (p_off + t) * svst + hkv_idx * svsh + grp * svsg];
                        ze = fmaf(s_sc[tig * 2 + 0][t], vz, ze);
                        zo = fmaf(s_sc[tig * 2 + 1][t], vz, zo);
                    }
                    acc[grp][0] += ze; acc[grp][2] += ze;
                    acc[grp][1] += zo; acc[grp][3] += zo;
                }
            }
        }
        __syncwarp();
    };

    if (fast_16_128) {
        auto issue_k = [&](int lp) {
            const int phys_page = bt_ptr[b_idx * sbtb + lp * sbtp];
            const int valid_toks = min(16, seq_len - lp * 16);
            const int64_t kp_base = (int64_t)phys_page * skp + (int64_t)hkv_idx * skh + (c0 << 4);
            if (pt0 < valid_toks) cp_async_cg_16(&s_kp[pt0][c0 << 4], k_pack_ptr + kp_base + (int64_t)pt0 * skt);
            if (pt1 < valid_toks) cp_async_cg_16(&s_kp[pt1][c0 << 4], k_pack_ptr + kp_base + (int64_t)pt1 * skt);
            if (pts < valid_toks) cp_async_cg_16(&s_ksf[pts][cs << 2], k_sf_ptr + (int64_t)phys_page * sksp + (int64_t)pts * skst + (int64_t)hkv_idx * sksh + (cs << 2));
            cp_async_commit();
        };
        auto issue_v = [&](int lp) {
            const int phys_page = bt_ptr[b_idx * sbtb + lp * sbtp];
            const int valid_toks = min(16, seq_len - lp * 16);
            const int64_t vp_base = (int64_t)phys_page * svp + (int64_t)hkv_idx * svh + (c0 << 4);
            if (pt0 < valid_toks) cp_async_cg_16(&s_vp[pt0][c0 << 4], v_pack_ptr + vp_base + (int64_t)pt0 * svt);
            if (pt1 < valid_toks) cp_async_cg_16(&s_vp[pt1][c0 << 4], v_pack_ptr + vp_base + (int64_t)pt1 * svt);
            if (pts < valid_toks) cp_async_cg_16(&s_vsf[pts][cs << 2], v_sf_ptr + (int64_t)phys_page * svsp + (int64_t)pts * svst + (int64_t)hkv_idx * svsh + (cs << 2));
            cp_async_commit();
        };

        issue_k(start_page);
        for (int lp = start_page; lp < end_page; ++lp) {
            issue_v(lp);
            cp_async_wait<1>();
            __syncwarp();
            const int chunk_toks = min(16, seq_len - lp * 16);
            compute_qk_softmax(chunk_toks, 0, 0);
            const bool has_next = (lp + 1 < end_page);
            if (has_next) {
                issue_k(lp + 1);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncwarp();
            compute_pv(chunk_toks, 0, 0);
        }
    } else {
        for (int lp = start_page; lp < end_page; ++lp) {
            const int phys_page = bt_ptr[b_idx * sbtb + lp * sbtp];
            const int valid_page_toks = min(PAGE_SIZE, seq_len - lp * PAGE_SIZE);
            for (int p_off = 0; p_off < valid_page_toks; p_off += 16) {
                const int chunk_toks = min(16, valid_page_toks - p_off);
                const int total_b = chunk_toks * half_d;
                for (int idx = lane_id; idx < total_b; idx += 32) {
                    int pt = idx / half_d; int hc = idx - pt * half_d;
                    int gpt = p_off + pt;
                    s_kp[pt][hc] = k_pack_ptr[phys_page * skp + gpt * skt + hkv_idx * skh + hc * skd];
                    s_vp[pt][hc] = v_pack_ptr[phys_page * svp + gpt * svt + hkv_idx * svh + hc * svd];
                }
                const int total_sf = chunk_toks * num_groups;
                for (int idx = lane_id; idx < total_sf; idx += 32) {
                    int pt = idx / num_groups; int gc = idx - pt * num_groups;
                    int gpt = p_off + pt;
                    s_ksf[pt][gc] = k_sf_ptr[phys_page * sksp + gpt * skst + hkv_idx * sksh + gc * sksg];
                    s_vsf[pt][gc] = v_sf_ptr[phys_page * svsp + gpt * svst + hkv_idx * svsh + gc * svsg];
                }
                __syncwarp();
                compute_qk_softmax(chunk_toks, phys_page, p_off);
                compute_pv(chunk_toks, phys_page, p_off);
            }
        }
    }

    const float inv_le = (l_e > 0.f) ? (1.f / l_e) : 0.f;
    const float inv_lo = (l_o > 0.f) ? (1.f / l_o) : 0.f;
    const int ge = g_base + tig * 2;
    const int go = ge + 1;

    if (NUM_SPLITS == 1) {
        if (ge < GQA_RATIO) {
            int64_t ob = b_idx * sob + (hkv_idx * GQA_RATIO + ge) * soh;
            #pragma unroll
            for (int grp = 0; grp < 8; ++grp) {
                if (grp < num_groups) {
                    direct_out_ptr[ob + (grp * 16 + grp_id) * sod]     = from_float<scalar_t>(acc[grp][0] * inv_le);
                    direct_out_ptr[ob + (grp * 16 + grp_id + 8) * sod] = from_float<scalar_t>(acc[grp][2] * inv_le);
                }
            }
        }
        if (go < GQA_RATIO) {
            int64_t ob = b_idx * sob + (hkv_idx * GQA_RATIO + go) * soh;
            #pragma unroll
            for (int grp = 0; grp < 8; ++grp) {
                if (grp < num_groups) {
                    direct_out_ptr[ob + (grp * 16 + grp_id) * sod]     = from_float<scalar_t>(acc[grp][1] * inv_lo);
                    direct_out_ptr[ob + (grp * 16 + grp_id + 8) * sod] = from_float<scalar_t>(acc[grp][3] * inv_lo);
                }
            }
        }
    } else {
        if (ge < GQA_RATIO) {
            int hq = hkv_idx * GQA_RATIO + ge;
            int64_t pob = (((int64_t)b_idx * H_q + hq) * NUM_SPLITS + pid_s) * D;
            #pragma unroll
            for (int grp = 0; grp < 8; ++grp) {
                if (grp < num_groups) {
                    part_out_ptr[pob + grp * 16 + grp_id]     = acc[grp][0] * inv_le;
                    part_out_ptr[pob + grp * 16 + grp_id + 8] = acc[grp][2] * inv_le;
                }
            }
            if (grp_id == 0) {
                part_lse_ptr[((int64_t)b_idx * H_q + hq) * NUM_SPLITS + pid_s] = (l_e > 0.f) ? (m_e + logf(l_e)) : -INFINITY;
            }
        }
        if (go < GQA_RATIO) {
            int hq = hkv_idx * GQA_RATIO + go;
            int64_t pob = (((int64_t)b_idx * H_q + hq) * NUM_SPLITS + pid_s) * D;
            #pragma unroll
            for (int grp = 0; grp < 8; ++grp) {
                if (grp < num_groups) {
                    part_out_ptr[pob + grp * 16 + grp_id]     = acc[grp][1] * inv_lo;
                    part_out_ptr[pob + grp * 16 + grp_id + 8] = acc[grp][3] * inv_lo;
                }
            }
            if (grp_id == 0) {
                part_lse_ptr[((int64_t)b_idx * H_q + hq) * NUM_SPLITS + pid_s] = (l_o > 0.f) ? (m_o + logf(l_o)) : -INFINITY;
            }
        }
    }
}

template <typename scalar_t, int D_CHUNK>
__global__ __launch_bounds__(256, 4) void kv4_g12_1stage_lb16_combine(
    const float* __restrict__ part_out_ptr, const float* __restrict__ part_lse_ptr,
    const int32_t* __restrict__ seq_lens_ptr, scalar_t* __restrict__ out_ptr,
    int64_t sob, int64_t soh, int64_t sod,
    int H_q, int D, int PAGE_SIZE, int PAGES_PER_SPLIT, int NUM_SPLITS
) {
    const int pid = blockIdx.x, b_idx = pid / H_q, hq_idx = pid - b_idx * H_q;
    const int d_base = blockIdx.y * D_CHUNK;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int seq_len = seq_lens_ptr[b_idx];
    const int num_pages = (seq_len + PAGE_SIZE - 1) / PAGE_SIZE;
    const int active_splits = min((num_pages + PAGES_PER_SPLIT - 1) / PAGES_PER_SPLIT, NUM_SPLITS);
    const int64_t pl_base = ((int64_t)b_idx * H_q + hq_idx) * NUM_SPLITS;

    __shared__ float s_w[512], s_m_warp[8], s_l_warp[8], s_acc[8][D_CHUNK];

    float m_loc = -INFINITY;
    for (int s = tid; s < active_splits; s += 256) m_loc = fmaxf(m_loc, part_lse_ptr[pl_base + s]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) m_loc = fmaxf(m_loc, __shfl_xor_sync(0xffffffff, m_loc, off));
    if (lane == 0) s_m_warp[warp] = m_loc;
    __syncthreads();

    float m_global = -INFINITY;
    #pragma unroll
    for (int w = 0; w < 8; ++w) m_global = fmaxf(m_global, s_m_warp[w]);

    constexpr float LOG2E = 1.4426950408889634f;
    float l_loc = 0.0f;
    for (int s = tid; s < active_splits; s += 256) {
        float lse_s = part_lse_ptr[pl_base + s];
        float w = (lse_s > -INFINITY && m_global > -INFINITY) ? exp2f((lse_s - m_global) * LOG2E) : 0.0f;
        s_w[s] = w; l_loc += w;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) l_loc += __shfl_xor_sync(0xffffffff, l_loc, off);
    if (lane == 0) s_l_warp[warp] = l_loc;
    __syncthreads();

    float l_global = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) l_global += s_l_warp[w];
    float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

    constexpr int LANES_PER_CHUNK = D_CHUNK / 4;
    constexpr int SUBS_PER_WARP = 32 / LANES_PER_CHUNK;
    constexpr int SPLITS_PER_STEP = 8 * SUBS_PER_WARP;

    const int d_lane = lane & (LANES_PER_CHUNK - 1);
    const int sub = lane / LANES_PER_CHUNK;
    const int d_loc = d_lane * 4;
    const int d_abs = d_base + d_loc;

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    if (d_abs < D) {
        for (int s = warp * SUBS_PER_WARP + sub; s < active_splits; s += SPLITS_PER_STEP) {
            float w = s_w[s] * inv_l;
            if (w > 0.0f) {
                const float* p = part_out_ptr + (pl_base + s) * D + d_abs;
                if (d_abs + 4 <= D) {
                    float4 v = *reinterpret_cast<const float4*>(p);
                    a0 = fmaf(w, v.x, a0); a1 = fmaf(w, v.y, a1);
                    a2 = fmaf(w, v.z, a2); a3 = fmaf(w, v.w, a3);
                } else {
                    a0 = fmaf(w, p[0], a0);
                    if (d_abs + 1 < D) a1 = fmaf(w, p[1], a1);
                    if (d_abs + 2 < D) a2 = fmaf(w, p[2], a2);
                    if (d_abs + 3 < D) a3 = fmaf(w, p[3], a3);
                }
            }
        }
    }

    #pragma unroll
    for (int off = 16; off >= LANES_PER_CHUNK; off >>= 1) {
        a0 += __shfl_xor_sync(0xffffffff, a0, off);
        a1 += __shfl_xor_sync(0xffffffff, a1, off);
        a2 += __shfl_xor_sync(0xffffffff, a2, off);
        a3 += __shfl_xor_sync(0xffffffff, a3, off);
    }

    if (sub == 0 && d_loc < D_CHUNK) {
        s_acc[warp][d_loc + 0] = a0;
        s_acc[warp][d_loc + 1] = a1;
        s_acc[warp][d_loc + 2] = a2;
        s_acc[warp][d_loc + 3] = a3;
    }
    __syncthreads();

    if (tid < D_CHUNK && (d_base + tid) < D) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_acc[w][tid];
        out_ptr[b_idx * sob + hq_idx * soh + (d_base + tid) * sod] = from_float<scalar_t>(tot);
    }
}

template <typename scalar_t>
void dispatch_kv4_g12_1stage(
    torch::Tensor q, torch::Tensor k_pack, torch::Tensor v_pack,
    torch::Tensor k_sf, torch::Tensor v_sf, torch::Tensor k_z, torch::Tensor v_z,
    torch::Tensor bt, torch::Tensor seq_lens,
    float* pop, float* plp, torch::Tensor out,
    int B, int H_q, int H_kv, int GQA_RATIO, int D, int PAGE_SIZE,
    int PAGES_PER_SPLIT, int NUM_SPLITS, float sm_scale,
    bool is_e2m1, bool has_zeros, cudaStream_t stream
) {
    int gqa_tiles = (GQA_RATIO + 7) / 8;
    dim3 grid(B * H_kv * gqa_tiles, NUM_SPLITS);
    dim3 block(32);

    const scalar_t* qp = reinterpret_cast<const scalar_t*>(q.data_ptr());
    scalar_t* op = reinterpret_cast<scalar_t*>(out.data_ptr());
    const uint8_t* kp = k_pack.data_ptr<uint8_t>();
    const uint8_t* vp = v_pack.data_ptr<uint8_t>();
    const float* ksf = k_sf.data_ptr<float>();
    const float* vsf = v_sf.data_ptr<float>();
    const float* kz = has_zeros ? k_z.data_ptr<float>() : ksf;
    const float* vz = has_zeros ? v_z.data_ptr<float>() : vsf;
    const int32_t* btp = bt.data_ptr<int32_t>();
    const int32_t* slp = seq_lens.data_ptr<int32_t>();

    if (is_e2m1) {
        kv4_g12_1stage_lb16_stage1<scalar_t, true, false><<<grid, block, 0, stream>>>(
            qp, kp, vp, ksf, vsf, kz, vz, btp, slp, pop, plp, op,
            q.stride(0), q.stride(1), q.stride(2),
            k_pack.stride(0), k_pack.stride(1), k_pack.stride(2), k_pack.stride(3),
            v_pack.stride(0), v_pack.stride(1), v_pack.stride(2), v_pack.stride(3),
            k_sf.stride(0), k_sf.stride(1), k_sf.stride(2), k_sf.stride(3),
            v_sf.stride(0), v_sf.stride(1), v_sf.stride(2), v_sf.stride(3),
            bt.stride(0), bt.stride(1), out.stride(0), out.stride(1), out.stride(2),
            H_q, H_kv, GQA_RATIO, gqa_tiles, D, PAGE_SIZE, PAGES_PER_SPLIT, NUM_SPLITS, sm_scale);
    } else if (has_zeros) {
        kv4_g12_1stage_lb16_stage1<scalar_t, false, true><<<grid, block, 0, stream>>>(
            qp, kp, vp, ksf, vsf, kz, vz, btp, slp, pop, plp, op,
            q.stride(0), q.stride(1), q.stride(2),
            k_pack.stride(0), k_pack.stride(1), k_pack.stride(2), k_pack.stride(3),
            v_pack.stride(0), v_pack.stride(1), v_pack.stride(2), v_pack.stride(3),
            k_sf.stride(0), k_sf.stride(1), k_sf.stride(2), k_sf.stride(3),
            v_sf.stride(0), v_sf.stride(1), v_sf.stride(2), v_sf.stride(3),
            bt.stride(0), bt.stride(1), out.stride(0), out.stride(1), out.stride(2),
            H_q, H_kv, GQA_RATIO, gqa_tiles, D, PAGE_SIZE, PAGES_PER_SPLIT, NUM_SPLITS, sm_scale);
    } else {
        kv4_g12_1stage_lb16_stage1<scalar_t, false, false><<<grid, block, 0, stream>>>(
            qp, kp, vp, ksf, vsf, kz, vz, btp, slp, pop, plp, op,
            q.stride(0), q.stride(1), q.stride(2),
            k_pack.stride(0), k_pack.stride(1), k_pack.stride(2), k_pack.stride(3),
            v_pack.stride(0), v_pack.stride(1), v_pack.stride(2), v_pack.stride(3),
            k_sf.stride(0), k_sf.stride(1), k_sf.stride(2), k_sf.stride(3),
            v_sf.stride(0), v_sf.stride(1), v_sf.stride(2), v_sf.stride(3),
            bt.stride(0), bt.stride(1), out.stride(0), out.stride(1), out.stride(2),
            H_q, H_kv, GQA_RATIO, gqa_tiles, D, PAGE_SIZE, PAGES_PER_SPLIT, NUM_SPLITS, sm_scale);
    }

    if (NUM_SPLITS > 1) {
        int bhq = B * H_q;
        if (bhq <= 96) {
            int d_tiles = (D + 31) / 32;
            kv4_g12_1stage_lb16_combine<scalar_t, 32><<<dim3(bhq, d_tiles), dim3(256), 0, stream>>>(
                pop, plp, slp, op, out.stride(0), out.stride(1), out.stride(2),
                H_q, D, PAGE_SIZE, PAGES_PER_SPLIT, NUM_SPLITS);
        } else {
            int d_tiles = (D + 63) / 64;
            kv4_g12_1stage_lb16_combine<scalar_t, 64><<<dim3(bhq, d_tiles), dim3(256), 0, stream>>>(
                pop, plp, slp, op, out.stride(0), out.stride(1), out.stride(2),
                H_q, D, PAGE_SIZE, PAGES_PER_SPLIT, NUM_SPLITS);
        }
    }
}

torch::Tensor kv4_g12_1stage_lb16_op(
    torch::Tensor q, torch::Tensor k_pack, torch::Tensor v_pack,
    torch::Tensor k_sf, torch::Tensor v_sf,
    c10::optional<torch::Tensor> k_z_opt, c10::optional<torch::Tensor> v_z_opt,
    torch::Tensor bt, torch::Tensor seq_lens, torch::Tensor scratch,
    int pages_per_split, int num_splits, float sm_scale, bool is_e2m1
) {
    int B = (int)q.size(0), H_q = (int)q.size(1), D = (int)q.size(2);
    int page_size = (int)k_pack.size(1), H_kv = (int)k_pack.size(2);
    int gqa_ratio = H_q / H_kv;
    bool has_zeros = (!is_e2m1) && k_z_opt.has_value() && v_z_opt.has_value();

    auto out = at::empty({B, H_q, D}, q.options());
    float* pop = scratch.data_ptr<float>();
    float* plp = pop + (int64_t)B * H_q * num_splits * D;
    torch::Tensor kz = has_zeros ? *k_z_opt : k_sf;
    torch::Tensor vz = has_zeros ? *v_z_opt : v_sf;

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    if (q.scalar_type() == at::kBFloat16) {
        dispatch_kv4_g12_1stage<__nv_bfloat16>(q, k_pack, v_pack, k_sf, v_sf, kz, vz, bt, seq_lens, pop, plp, out,
            B, H_q, H_kv, gqa_ratio, D, page_size, pages_per_split, num_splits, sm_scale, is_e2m1, has_zeros, stream);
    } else if (q.scalar_type() == at::kHalf) {
        dispatch_kv4_g12_1stage<__half>(q, k_pack, v_pack, k_sf, v_sf, kz, vz, bt, seq_lens, pop, plp, out,
            B, H_q, H_kv, gqa_ratio, D, page_size, pages_per_split, num_splits, sm_scale, is_e2m1, has_zeros, stream);
    } else {
        dispatch_kv4_g12_1stage<float>(q, k_pack, v_pack, k_sf, v_sf, kz, vz, bt, seq_lens, pop, plp, out,
            B, H_q, H_kv, gqa_ratio, D, page_size, pages_per_split, num_splits, sm_scale, is_e2m1, has_zeros, stream);
    }
    return out;
}
"""

_CPP_DECL = """
torch::Tensor kv4_g12_1stage_lb16_op(
    torch::Tensor q, torch::Tensor k_pack, torch::Tensor v_pack,
    torch::Tensor k_sf, torch::Tensor v_sf,
    c10::optional<torch::Tensor> k_z_opt, c10::optional<torch::Tensor> v_z_opt,
    torch::Tensor bt, torch::Tensor seq_lens, torch::Tensor scratch,
    int pages_per_split, int num_splits, float sm_scale, bool is_e2m1);
"""

_EXT = None
_SCRATCH: Dict[int, torch.Tensor] = {}


def _get_ext():
    global _EXT
    if _EXT is None:
        _EXT = load_inline(
            name="kv4_g12_1stage_lb16_ext",
            cpp_sources=[_CPP_DECL],
            cuda_sources=[_CUDA_SRC],
            functions=["kv4_g12_1stage_lb16_op"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_120a,code=sm_120a"],
            with_cuda=True,
        )
    return _EXT


_get_ext()


def _plan_splits(B: int, H_kv: int, max_pages: int) -> Tuple[int, int]:
    if max_pages <= 16:
        return max_pages, 1
    bhkv = B * H_kv
    # Target 3008 CTAs = 16 CTAs/SM across 188 SMs!
    target_splits = (3008 + bhkv - 1) // bhkv
    if target_splits < 16:
        target_splits = 16
    if target_splits > 512:
        target_splits = 512
    pages_per_split = (max_pages + target_splits - 1) // target_splits
    if pages_per_split < 2:
        pages_per_split = 2
    num_splits = max(1, (max_pages + pages_per_split - 1) // pages_per_split)
    if num_splits > 512:
        pages_per_split = (max_pages + 511) // 512
        num_splits = (max_pages + pages_per_split - 1) // pages_per_split
    return pages_per_split, num_splits


def kv4_paged_decode(
    q: torch.Tensor, k_cache_packed: torch.Tensor, v_cache_packed: torch.Tensor,
    k_scales: torch.Tensor, v_scales: torch.Tensor,
    block_tables: torch.Tensor, seq_lens: torch.Tensor, *,
    k_zeros: Optional[torch.Tensor] = None, v_zeros: Optional[torch.Tensor] = None,
    sm_scale: Optional[float] = None, quant_mode: str = "e2m1",
) -> torch.Tensor:
    B, H_q, D = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    H_kv = int(k_cache_packed.shape[2])
    max_pages = int(block_tables.shape[1])
    scale = (D ** -0.5) if sm_scale is None else float(sm_scale)
    pages_per_split, num_splits = _plan_splits(B, H_kv, max_pages)

    if num_splits > 1:
        need = B * H_q * num_splits * (D + 1)
        dev_idx = q.device.index or 0
        buf = _SCRATCH.get(dev_idx)
        if buf is None or buf.numel() < need:
            buf = torch.empty((need,), dtype=torch.float32, device=q.device)
            _SCRATCH[dev_idx] = buf
        scratch = buf
    else:
        scratch = k_scales

    return _EXT.kv4_g12_1stage_lb16_op(
        q, k_cache_packed, v_cache_packed, k_scales, v_scales,
        k_zeros, v_zeros, block_tables, seq_lens, scratch,
        pages_per_split, num_splits, scale, quant_mode == "e2m1",
    )
