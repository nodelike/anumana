#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <mutex>
#include <unordered_map>

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>

#include "nvfp4_attn_sm120.cuh"
#include "../util.h"
#include "../util.cuh"
#include "../fp_formats.cuh"

#define NVFP4_ATTN_PAGE_SIZE 256
#define NVFP4_ATTN_THREADS   128

static constexpr float NVFP4_LOG2E = 1.4426950408889634074f;

// -----------------------------------------------------------------------------
// Architecture-specialized NVFP4 (E2M1) and FP8 (E4M3FN) dequantization helpers
// -----------------------------------------------------------------------------

template<typename T>
__device__ __forceinline__ float q_to_float(T v);

template<>
__device__ __forceinline__ float q_to_float<half>(half v)
{
    return __half2float(v);
}

template<>
__device__ __forceinline__ float q_to_float<__nv_bfloat16>(__nv_bfloat16 v)
{
    return __bfloat162float(v);
}

template<typename T>
__device__ __forceinline__ half2 q_pair_to_half2(const T* ptr);

template<>
__device__ __forceinline__ half2 q_pair_to_half2<half>(const half* ptr)
{
    return *reinterpret_cast<const half2*>(ptr);
}

template<>
__device__ __forceinline__ half2 q_pair_to_half2<__nv_bfloat16>(const __nv_bfloat16* ptr)
{
    return __floats2half2_rn(__bfloat162float(ptr[0]), __bfloat162float(ptr[1]));
}

template<typename T>
__device__ __forceinline__ T float_to_q(float v);

template<>
__device__ __forceinline__ half float_to_q<half>(float v)
{
    return __float2half_rn(v);
}

template<>
__device__ __forceinline__ __nv_bfloat16 float_to_q<__nv_bfloat16>(float v)
{
    return __float2bfloat16_rn(v);
}

// Convert 8 packed E2M1 nibbles (little-endian: nibble i at bits [4*i+3 : 4*i]) directly into 4 half2.
// On Blackwell arch-specific targets (sm_120a / sm_100a), uses native PTX cvt.rn.f16x2.e2m1x2.
// On all other targets (sm_80, sm_89, sm_90, generic sm_120), uses exact register LUT.
__device__ __forceinline__ void dequant_e2m1x8_h2(uint32_t w, half2 out[4])
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && \
    (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_SPECIFIC__))
    uint16_t lo16 = static_cast<uint16_t>(w & 0xffffu);
    uint16_t hi16 = static_cast<uint16_t>(w >> 16);
    uint32_t r0, r1, r2, r3;
    asm volatile(
        "{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b16 {b0, b1}, %4;\n\t"
        "mov.b16 {b2, b3}, %5;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n\t"
        "}\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "h"(lo16), "h"(hi16)
    );
    out[0] = *reinterpret_cast<const half2*>(&r0);
    out[1] = *reinterpret_cast<const half2*>(&r1);
    out[2] = *reinterpret_cast<const half2*>(&r2);
    out[3] = *reinterpret_cast<const half2*>(&r3);
#else
    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        float f0 = e2m1_to_float((w >> (i * 8)) & 0xfu);
        float f1 = e2m1_to_float((w >> (i * 8 + 4)) & 0xfu);
        out[i] = __floats2half2_rn(f0, f1);
    }
#endif
}

// Convert one E4M3FN scale byte into float.
// On Ada/Hopper/Blackwell (sm_89+), uses native PTX cvt.rn.f16x2.e4m3x2 (exact since every
// E4M3FN finite value and NaN maps exactly into IEEE FP16).
__device__ __forceinline__ float dequant_e4m3_scale(uint8_t s)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t pair = static_cast<uint16_t>(s);
    uint32_t r;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(pair));
    return __low2float(*reinterpret_cast<const half2*>(&r));
#else
    return e4m3_to_float(s);
#endif
}

template<int ELEMS_PER_LANE>
__device__ __forceinline__ void load_kv_packed(
    const uint32_t* __restrict__ qk_u32,
    const uint8_t*  __restrict__ sk,
    const uint32_t* __restrict__ qv_u32,
    const uint8_t*  __restrict__ sv,
    int64_t blk,
    int half_in_blk,
    uint32_t& k_w0,
    uint32_t& k_w1,
    uint8_t& ks_u8,
    uint32_t& v_w0,
    uint32_t& v_w1,
    uint8_t& vs_u8
);

template<>
__device__ __forceinline__ void load_kv_packed<8>(
    const uint32_t* __restrict__ qk_u32,
    const uint8_t*  __restrict__ sk,
    const uint32_t* __restrict__ qv_u32,
    const uint8_t*  __restrict__ sv,
    int64_t blk,
    int half_in_blk,
    uint32_t& k_w0,
    uint32_t& k_w1,
    uint8_t& ks_u8,
    uint32_t& v_w0,
    uint32_t& v_w1,
    uint8_t& vs_u8
)
{
    const int64_t u32_off = blk * 2 + half_in_blk;
    k_w0  = __ldg(qk_u32 + u32_off);
    ks_u8 = __ldg(sk + blk);
    v_w0  = __ldg(qv_u32 + u32_off);
    vs_u8 = __ldg(sv + blk);
    k_w1  = 0u;
    v_w1  = 0u;
}

template<>
__device__ __forceinline__ void load_kv_packed<16>(
    const uint32_t* __restrict__ qk_u32,
    const uint8_t*  __restrict__ sk,
    const uint32_t* __restrict__ qv_u32,
    const uint8_t*  __restrict__ sv,
    int64_t blk,
    int half_in_blk,
    uint32_t& k_w0,
    uint32_t& k_w1,
    uint8_t& ks_u8,
    uint32_t& v_w0,
    uint32_t& v_w1,
    uint8_t& vs_u8
)
{
    (void) half_in_blk;
    const uint2 kp = __ldg(reinterpret_cast<const uint2*>(qk_u32 + blk * 2));
    ks_u8 = __ldg(sk + blk);
    const uint2 vp = __ldg(reinterpret_cast<const uint2*>(qv_u32 + blk * 2));
    vs_u8 = __ldg(sv + blk);
    k_w0 = kp.x;
    k_w1 = kp.y;
    v_w0 = vp.x;
    v_w1 = vp.y;
}

// -----------------------------------------------------------------------------
// Dense NVFP4 Paged Decode Split Kernel (Gen 1)
//
// For D in {64, 128, 256}, ELEMS_PER_LANE = 8 (LANES_PER_TOK = D / 8):
//   - D=256 uses 32 lanes (1 full warp) per token: 128-byte coalesced LDG!
//   - D=128 uses 16 lanes (half-warp) per token: 64-byte coalesced LDG!
//   - Q stays in half2 registers (ZERO SMEM reads inside the KV loop!)
//   - K dequants directly into half2 via sm_120a cvt.rn.f16x2.e2m1x2 and
//     computes QK dot with native HFMA2 (4 instructions per head).
//   - QK and QV/SV global loads are issued together before QK compute to hide
//     GDDR7 latency.
//   - Online softmax runs in log2-space (exp2f) with fast-path guard skipping
//     acc rescaling whenever sc <= m_prev (~99% of tokens).
//   - PAGE_SIZE=256 page loop is hoisted outside the inner token loop.
// -----------------------------------------------------------------------------

template<typename QType, int D, int G_TILE>
__global__ void __launch_bounds__(NVFP4_ATTN_THREADS, 2)
nvfp4_paged_attn_dense_split_kernel
(
    const QType*   __restrict__ q,               // (bsz, q_len, num_q_heads, D)
    const uint8_t* __restrict__ qk,              // (num_pages, 256, num_kv_heads * D / 2)
    const uint8_t* __restrict__ sk,              // (num_pages, 256, num_kv_heads * D / 16)
    const uint8_t* __restrict__ qv,              // (num_pages, 256, num_kv_heads * D / 2)
    const uint8_t* __restrict__ sv,              // (num_pages, 256, num_kv_heads * D / 16)
    const int32_t* __restrict__ block_table,     // (bsz, num_pages_per_seq)  [arg 5: GP_attn_block_table]
    const int32_t* __restrict__ cache_seqlens,   // (bsz,)                    [arg 6: GP_attn_seqlens]
    float*         __restrict__ partial_o,       // (programs, splits_stride, G_TILE, D)
    float*         __restrict__ partial_ml,      // (programs, splits_stride, G_TILE, 2)
    int split_len,                               // [arg 9: GP_attn_split_len]
    int num_pages_per_seq,                       // [arg 10: GP_attn_num_pages]
    int num_splits,                              // [arg 11: GP_attn_num_splits]
    int splits_stride,
    int num_cache_pages,
    int q_len,
    int kv_append_len,
    int num_q_heads,
    int num_kv_heads,
    int h_blocks,
    float sm_scale,
    int causal,
    int window_left,
    int window_right,
    float softcap
)
{
    const int split_id = (int) blockIdx.y;
    if (split_id >= num_splits) return;

    constexpr int ELEMS_PER_LANE  = (D <= 256) ? 8 : 16;
    constexpr int H2_PER_LANE     = ELEMS_PER_LANE / 2;
    constexpr int BLOCKS_PER_HEAD = D / 16;
    constexpr int LANES_PER_TOK   = D / ELEMS_PER_LANE;
    constexpr int TOKS_PER_CTA    = NVFP4_ATTN_THREADS / LANES_PER_TOK;

    const int pid     = (int) blockIdx.x;
    const int tid     = (int) threadIdx.x;
    const int h_block = pid % h_blocks;
    const int tmp     = pid / h_blocks;
    const int kv_head = tmp % num_kv_heads;
    const int row     = tmp / num_kv_heads;
    const int batch   = row / q_len;
    const int q_pos   = row % q_len;

    const int group_size = num_q_heads / num_kv_heads;
    const int g_base     = h_block * G_TILE;
    const int valid_g    = min(G_TILE, group_size - g_base);

    const int lane_in_warp = tid & 31;
    const int sub_in_warp  = lane_in_warp / LANES_PER_TOK;
    const int lane_in_sub  = lane_in_warp & (LANES_PER_TOK - 1);
    const int sub_id       = tid / LANES_PER_TOK;
    const int d_base       = lane_in_sub * ELEMS_PER_LANE;
    const int blk_in_head  = (ELEMS_PER_LANE == 8) ? (lane_in_sub >> 1) : lane_in_sub;
    const int half_in_blk  = (ELEMS_PER_LANE == 8) ? (lane_in_sub & 1) : 0;

    const uint32_t sub_mask = (LANES_PER_TOK == 32)
        ? 0xffffffffu
        : (((1u << LANES_PER_TOK) - 1u) << (sub_in_warp * LANES_PER_TOK));

    // Load Q heads directly into half2 registers (zero SMEM traffic inside KV loop)
    half2 q_reg[G_TILE][H2_PER_LANE];
    const int q_head0 = kv_head * group_size + g_base;
    const QType* q_row_ptr = q + (((int64_t) row * num_q_heads + q_head0) * D);
    #pragma unroll
    for (int g = 0; g < G_TILE; ++g)
    {
        if (g < valid_g)
        {
            const QType* q_g = q_row_ptr + (int64_t) g * D + d_base;
            #pragma unroll
            for (int h = 0; h < H2_PER_LANE; ++h)
                q_reg[g][h] = q_pair_to_half2<QType>(q_g + h * 2);
        }
        else
        {
            #pragma unroll
            for (int h = 0; h < H2_PER_LANE; ++h)
                q_reg[g][h] = __floats2half2_rn(0.0f, 0.0f);
        }
    }

    // Effective valid key range [k_begin, k_end) for (batch, q_pos)
    const int total_k_len = cache_seqlens[batch] + kv_append_len;
    const int q_abs       = total_k_len - q_len + q_pos;
    int k_begin = 0;
    int k_end   = total_k_len;
    if (causal)
        k_end = min(k_end, q_abs + 1);
    if (window_left >= 0)
        k_begin = max(k_begin, q_abs - window_left);
    if (window_right >= 0)
        k_end = min(k_end, q_abs + window_right + 1);
    if (k_begin < 0) k_begin = 0;
    if (k_end < k_begin) k_end = k_begin;

    const int eff_len   = k_end - k_begin;
    const int per_split = (eff_len > 0) ? ((eff_len + num_splits - 1) / num_splits) : 0;
    const int s_start   = k_begin + split_id * per_split;
    const int s_end     = min(s_start + per_split, k_end);
    (void) split_len;

    float m_reg[G_TILE];
    float l_reg[G_TILE];
    float acc_reg[G_TILE][ELEMS_PER_LANE];
    #pragma unroll
    for (int g = 0; g < G_TILE; ++g)
    {
        m_reg[g] = -INFINITY;
        l_reg[g] = 0.0f;
        #pragma unroll
        for (int j = 0; j < ELEMS_PER_LANE; ++j)
            acc_reg[g][j] = 0.0f;
    }

    const uint32_t* qk_u32 = reinterpret_cast<const uint32_t*>(qk);
    const uint32_t* qv_u32 = reinterpret_cast<const uint32_t*>(qv);
    const int32_t* bt_row  = block_table + (int64_t) batch * num_pages_per_seq;
    const int64_t blocks_per_token = (int64_t) num_kv_heads * BLOCKS_PER_HEAD;
    const int64_t head_blk_offset  = (int64_t) kv_head * BLOCKS_PER_HEAD + blk_in_head;
    const int64_t blk_step         = (int64_t) TOKS_PER_CTA * blocks_per_token;
    const float   sm_scale_log2    = sm_scale * NVFP4_LOG2E;
    const bool    use_softcap      = (softcap > 0.0f);

    // Hoisted PAGE_SIZE=256 loop: 1 block_table load per 256 tokens
    if (s_start < s_end)
    {
        const int first_page = s_start >> 8;
        const int last_page  = min((s_end - 1) >> 8, num_pages_per_seq - 1);

        for (int page_idx = first_page; page_idx <= last_page; ++page_idx)
        {
            const int phys_page = __ldg(bt_row + page_idx);
            if (phys_page < 0 || phys_page >= num_cache_pages) continue;

            const int page_base_t = page_idx << 8;
            const int off_begin   = max(s_start - page_base_t, 0);
            const int off_end     = min(s_end - page_base_t, NVFP4_ATTN_PAGE_SIZE);
            const int off_start   = off_begin + sub_id;

            int64_t blk = ((int64_t) phys_page * NVFP4_ATTN_PAGE_SIZE + off_start) * blocks_per_token + head_blk_offset;

            for (int off = off_start; off < off_end; off += TOKS_PER_CTA, blk += blk_step)
            {
                // Issue K and V global loads together to overlap V GDDR7 latency with QK compute
                uint32_t k_w0, k_w1, v_w0, v_w1;
                uint8_t  ks_u8, vs_u8;
                load_kv_packed<ELEMS_PER_LANE>(
                    qk_u32, sk, qv_u32, sv, blk, half_in_blk,
                    k_w0, k_w1, ks_u8, v_w0, v_w1, vs_u8
                );

                half2 k_h2[H2_PER_LANE];
                dequant_e2m1x8_h2(k_w0, k_h2);
                if constexpr (ELEMS_PER_LANE == 16)
                    dequant_e2m1x8_h2(k_w1, k_h2 + 4);
                const float k_scale = dequant_e4m3_scale(ks_u8);

                // Compute QK dot products in native half2 (HFMA2), scale in FP32, warp-reduce
                float scores[G_TILE];
                #pragma unroll
                for (int g = 0; g < G_TILE; ++g)
                {
                    if (g < valid_g)
                    {
                        half2 d0 = __hmul2(q_reg[g][0], k_h2[0]);
                        half2 d1 = __hmul2(q_reg[g][1], k_h2[1]);
                        d0 = __hfma2(q_reg[g][2], k_h2[2], d0);
                        d1 = __hfma2(q_reg[g][3], k_h2[3], d1);
                        if constexpr (ELEMS_PER_LANE == 16)
                        {
                            d0 = __hfma2(q_reg[g][4], k_h2[4], d0);
                            d1 = __hfma2(q_reg[g][5], k_h2[5], d1);
                            d0 = __hfma2(q_reg[g][6], k_h2[6], d0);
                            d1 = __hfma2(q_reg[g][7], k_h2[7], d1);
                        }
                        half2 ds = __hadd2(d0, d1);
                        float dot = (__low2float(ds) + __high2float(ds)) * k_scale;
                        #pragma unroll
                        for (int offset = LANES_PER_TOK >> 1; offset > 0; offset >>= 1)
                            dot += __shfl_xor_sync(sub_mask, dot, offset, LANES_PER_TOK);
                        if (use_softcap)
                            scores[g] = (softcap * tanhf((dot * sm_scale) / softcap)) * NVFP4_LOG2E;
                        else
                            scores[g] = dot * sm_scale_log2;
                    }
                    else
                    {
                        scores[g] = -INFINITY;
                    }
                }

                // Dequantize V (already loaded into registers)
                half2 v_h2[H2_PER_LANE];
                dequant_e2m1x8_h2(v_w0, v_h2);
                if constexpr (ELEMS_PER_LANE == 16)
                    dequant_e2m1x8_h2(v_w1, v_h2 + 4);
                const float v_scale = dequant_e4m3_scale(vs_u8);

                float v_vals[ELEMS_PER_LANE];
                #pragma unroll
                for (int h = 0; h < H2_PER_LANE; ++h)
                {
                    float2 vf = __half22float2(v_h2[h]);
                    v_vals[h * 2 + 0] = vf.x;
                    v_vals[h * 2 + 1] = vf.y;
                }

                // Fast-path online softmax in log2-space: skip acc*alpha on ~99% of tokens
                #pragma unroll
                for (int g = 0; g < G_TILE; ++g)
                {
                    if (g < valid_g)
                    {
                        const float sc = scores[g];
                        const float m_prev = m_reg[g];
                        float p;
                        if (sc > m_prev)
                        {
                            const float alpha = (m_prev == -INFINITY) ? 0.0f : exp2f(m_prev - sc);
                            l_reg[g] = l_reg[g] * alpha + 1.0f;
                            m_reg[g] = sc;
                            #pragma unroll
                            for (int j = 0; j < ELEMS_PER_LANE; ++j)
                                acc_reg[g][j] *= alpha;
                            p = 1.0f;
                        }
                        else
                        {
                            p = (m_prev == -INFINITY) ? 0.0f : exp2f(sc - m_prev);
                            l_reg[g] += p;
                        }
                        const float pv = p * v_scale;
                        #pragma unroll
                        for (int j = 0; j < ELEMS_PER_LANE; ++j)
                            acc_reg[g][j] = fmaf(pv, v_vals[j], acc_reg[g][j]);
                    }
                }
            }
        }
    }

    // Reduce across TOKS_PER_CTA sub-warps in this CTA, one head g at a time
    __shared__ float red_m[TOKS_PER_CTA];
    __shared__ float red_l[TOKS_PER_CTA];
    __shared__ __align__(16) float red_acc[TOKS_PER_CTA * D];

    const int64_t slot_idx = (int64_t) pid * splits_stride + split_id;
    float* po_slot = partial_o + slot_idx * G_TILE * D;
    float* ml_slot = partial_ml + slot_idx * G_TILE * 2;

    for (int g = 0; g < valid_g; ++g)
    {
        if (lane_in_sub == 0)
        {
            red_m[sub_id] = m_reg[g];
            red_l[sub_id] = l_reg[g];
        }
        float* dst_smem = red_acc + sub_id * D + d_base;
        #pragma unroll
        for (int j = 0; j < ELEMS_PER_LANE; ++j)
            dst_smem[j] = acc_reg[g][j];
        __syncthreads();

        if (sub_id == 0)
        {
            float m_glob = -INFINITY;
            #pragma unroll
            for (int s = 0; s < TOKS_PER_CTA; ++s)
                m_glob = fmaxf(m_glob, red_m[s]);

            float l_glob = 0.0f;
            float o_glob[ELEMS_PER_LANE];
            #pragma unroll
            for (int j = 0; j < ELEMS_PER_LANE; ++j)
                o_glob[j] = 0.0f;

            if (m_glob > -INFINITY)
            {
                #pragma unroll
                for (int s = 0; s < TOKS_PER_CTA; ++s)
                {
                    const float ms = red_m[s];
                    if (ms > -INFINITY)
                    {
                        const float w = exp2f(ms - m_glob);
                        l_glob += red_l[s] * w;
                        const float* src_smem = red_acc + s * D + d_base;
                        #pragma unroll
                        for (int j = 0; j < ELEMS_PER_LANE; ++j)
                            o_glob[j] = fmaf(src_smem[j], w, o_glob[j]);
                    }
                }
            }

            float* po_g = po_slot + (int64_t) g * D + d_base;
            #pragma unroll
            for (int j = 0; j < ELEMS_PER_LANE; ++j)
                po_g[j] = o_glob[j];

            if (lane_in_sub == 0)
            {
                ml_slot[g * 2 + 0] = m_glob;
                ml_slot[g * 2 + 1] = l_glob;
            }
        }
        __syncthreads();
    }
}

// -----------------------------------------------------------------------------
// QSA Sparse NVFP4 Decode Split Kernel (Gen 1)
//
// Same 8-element-per-lane register architecture (half2 Q in regs, HFMA2 QK,
// overlapped K+V loads, log2 fast-path online softmax) for QSA sparse gather.
// Cleanly skips negative (-1) and out-of-bounds sentinel indices without OOB.
// -----------------------------------------------------------------------------

template<typename QType, int D, int G_TILE>
__global__ void __launch_bounds__(NVFP4_ATTN_THREADS, 2)
nvfp4_qsa_sparse_split_kernel
(
    const QType*   __restrict__ q,               // (R, num_q_heads, D)
    const uint8_t* __restrict__ qk,              // (num_pages, 256, num_kv_heads * D / 2)
    const uint8_t* __restrict__ sk,              // (num_pages, 256, num_kv_heads * D / 16)
    const uint8_t* __restrict__ qv,              // (num_pages, 256, num_kv_heads * D / 2)
    const uint8_t* __restrict__ sv,              // (num_pages, 256, num_kv_heads * D / 16)
    const int32_t* __restrict__ block_table,     // (bsz, num_pages_per_seq)  [arg 5: GP_attn_block_table]
    const int32_t* __restrict__ indices,         // (R, k_pad) int32, -1 padded
    float*         __restrict__ partial_o,       // (programs, splits_stride, G_TILE, D)
    float*         __restrict__ partial_ml,      // (programs, splits_stride, G_TILE, 2)
    int k_pad,
    int num_pages_per_seq,                       // [arg 10: GP_attn_num_pages]
    int num_splits,
    int splits_stride,
    int num_cache_pages,
    int q_len,
    int num_q_heads,
    int num_kv_heads,
    int h_blocks,
    float sm_scale,
    int multirow
)
{
    const int split_id = (int) blockIdx.y;
    if (split_id >= num_splits) return;

    constexpr int ELEMS_PER_LANE  = (D <= 256) ? 8 : 16;
    constexpr int H2_PER_LANE     = ELEMS_PER_LANE / 2;
    constexpr int BLOCKS_PER_HEAD = D / 16;
    constexpr int LANES_PER_TOK   = D / ELEMS_PER_LANE;
    constexpr int TOKS_PER_CTA    = NVFP4_ATTN_THREADS / LANES_PER_TOK;

    const int pid     = (int) blockIdx.x;
    const int tid     = (int) threadIdx.x;
    const int h_block = pid % h_blocks;
    const int tmp     = pid / h_blocks;
    const int kv_head = tmp % num_kv_heads;
    const int row     = tmp / num_kv_heads;
    const int batch   = multirow ? (row / q_len) : 0;

    const int group_size = num_q_heads / num_kv_heads;
    const int g_base     = h_block * G_TILE;
    const int valid_g    = min(G_TILE, group_size - g_base);

    const int lane_in_warp = tid & 31;
    const int sub_in_warp  = lane_in_warp / LANES_PER_TOK;
    const int lane_in_sub  = lane_in_warp & (LANES_PER_TOK - 1);
    const int sub_id       = tid / LANES_PER_TOK;
    const int d_base       = lane_in_sub * ELEMS_PER_LANE;
    const int blk_in_head  = (ELEMS_PER_LANE == 8) ? (lane_in_sub >> 1) : lane_in_sub;
    const int half_in_blk  = (ELEMS_PER_LANE == 8) ? (lane_in_sub & 1) : 0;

    const uint32_t sub_mask = (LANES_PER_TOK == 32)
        ? 0xffffffffu
        : (((1u << LANES_PER_TOK) - 1u) << (sub_in_warp * LANES_PER_TOK));

    half2 q_reg[G_TILE][H2_PER_LANE];
    const int q_head0 = kv_head * group_size + g_base;
    const QType* q_row_ptr = q + (((int64_t) row * num_q_heads + q_head0) * D);
    #pragma unroll
    for (int g = 0; g < G_TILE; ++g)
    {
        if (g < valid_g)
        {
            const QType* q_g = q_row_ptr + (int64_t) g * D + d_base;
            #pragma unroll
            for (int h = 0; h < H2_PER_LANE; ++h)
                q_reg[g][h] = q_pair_to_half2<QType>(q_g + h * 2);
        }
        else
        {
            #pragma unroll
            for (int h = 0; h < H2_PER_LANE; ++h)
                q_reg[g][h] = __floats2half2_rn(0.0f, 0.0f);
        }
    }

    const int per_split = (k_pad > 0) ? ((k_pad + num_splits - 1) / num_splits) : 0;
    const int s_start   = split_id * per_split;
    const int s_end     = min(s_start + per_split, k_pad);

    float m_reg[G_TILE];
    float l_reg[G_TILE];
    float acc_reg[G_TILE][ELEMS_PER_LANE];
    #pragma unroll
    for (int g = 0; g < G_TILE; ++g)
    {
        m_reg[g] = -INFINITY;
        l_reg[g] = 0.0f;
        #pragma unroll
        for (int j = 0; j < ELEMS_PER_LANE; ++j)
            acc_reg[g][j] = 0.0f;
    }

    const uint32_t* qk_u32 = reinterpret_cast<const uint32_t*>(qk);
    const uint32_t* qv_u32 = reinterpret_cast<const uint32_t*>(qv);
    const int32_t* bt_row  = block_table + (int64_t) batch * num_pages_per_seq;
    const int32_t* idx_row = indices + (int64_t) row * k_pad;
    const int64_t blocks_per_token = (int64_t) num_kv_heads * BLOCKS_PER_HEAD;
    const int64_t head_blk_offset  = (int64_t) kv_head * BLOCKS_PER_HEAD + blk_in_head;
    const float   sm_scale_log2    = sm_scale * NVFP4_LOG2E;

    for (int k_i = s_start + sub_id; k_i < s_end; k_i += TOKS_PER_CTA)
    {
        // Uniform across all lanes in sub_mask
        const int tok_idx = __ldg(idx_row + k_i);
        if (tok_idx < 0) continue;
        const int page_idx = tok_idx >> 8;
        if (page_idx >= num_pages_per_seq) continue;
        const int phys_page = __ldg(bt_row + page_idx);
        if (phys_page < 0 || phys_page >= num_cache_pages) continue;

        const int64_t pos = (int64_t) phys_page * NVFP4_ATTN_PAGE_SIZE + (tok_idx & 255);
        const int64_t blk = pos * blocks_per_token + head_blk_offset;

        uint32_t k_w0, k_w1, v_w0, v_w1;
        uint8_t  ks_u8, vs_u8;
        load_kv_packed<ELEMS_PER_LANE>(
            qk_u32, sk, qv_u32, sv, blk, half_in_blk,
            k_w0, k_w1, ks_u8, v_w0, v_w1, vs_u8
        );

        half2 k_h2[H2_PER_LANE];
        dequant_e2m1x8_h2(k_w0, k_h2);
        if constexpr (ELEMS_PER_LANE == 16)
            dequant_e2m1x8_h2(k_w1, k_h2 + 4);
        const float k_scale = dequant_e4m3_scale(ks_u8);

        float scores[G_TILE];
        #pragma unroll
        for (int g = 0; g < G_TILE; ++g)
        {
            if (g < valid_g)
            {
                half2 d0 = __hmul2(q_reg[g][0], k_h2[0]);
                half2 d1 = __hmul2(q_reg[g][1], k_h2[1]);
                d0 = __hfma2(q_reg[g][2], k_h2[2], d0);
                d1 = __hfma2(q_reg[g][3], k_h2[3], d1);
                if constexpr (ELEMS_PER_LANE == 16)
                {
                    d0 = __hfma2(q_reg[g][4], k_h2[4], d0);
                    d1 = __hfma2(q_reg[g][5], k_h2[5], d1);
                    d0 = __hfma2(q_reg[g][6], k_h2[6], d0);
                    d1 = __hfma2(q_reg[g][7], k_h2[7], d1);
                }
                half2 ds = __hadd2(d0, d1);
                float dot = (__low2float(ds) + __high2float(ds)) * k_scale;
                #pragma unroll
                for (int offset = LANES_PER_TOK >> 1; offset > 0; offset >>= 1)
                    dot += __shfl_xor_sync(sub_mask, dot, offset, LANES_PER_TOK);
                scores[g] = dot * sm_scale_log2;
            }
            else
            {
                scores[g] = -INFINITY;
            }
        }

        half2 v_h2[H2_PER_LANE];
        dequant_e2m1x8_h2(v_w0, v_h2);
        if constexpr (ELEMS_PER_LANE == 16)
            dequant_e2m1x8_h2(v_w1, v_h2 + 4);
        const float v_scale = dequant_e4m3_scale(vs_u8);

        float v_vals[ELEMS_PER_LANE];
        #pragma unroll
        for (int h = 0; h < H2_PER_LANE; ++h)
        {
            float2 vf = __half22float2(v_h2[h]);
            v_vals[h * 2 + 0] = vf.x;
            v_vals[h * 2 + 1] = vf.y;
        }

        #pragma unroll
        for (int g = 0; g < G_TILE; ++g)
        {
            if (g < valid_g)
            {
                const float sc     = scores[g];
                const float m_prev = m_reg[g];
                float p;
                if (sc > m_prev)
                {
                    const float alpha = (m_prev == -INFINITY) ? 0.0f : exp2f(m_prev - sc);
                    l_reg[g] = l_reg[g] * alpha + 1.0f;
                    m_reg[g] = sc;
                    #pragma unroll
                    for (int j = 0; j < ELEMS_PER_LANE; ++j)
                        acc_reg[g][j] *= alpha;
                    p = 1.0f;
                }
                else
                {
                    p = (m_prev == -INFINITY) ? 0.0f : exp2f(sc - m_prev);
                    l_reg[g] += p;
                }
                const float pv = p * v_scale;
                #pragma unroll
                for (int j = 0; j < ELEMS_PER_LANE; ++j)
                    acc_reg[g][j] = fmaf(pv, v_vals[j], acc_reg[g][j]);
            }
        }
    }

    __shared__ float red_m[TOKS_PER_CTA];
    __shared__ float red_l[TOKS_PER_CTA];
    __shared__ __align__(16) float red_acc[TOKS_PER_CTA * D];

    const int64_t slot_idx = (int64_t) pid * splits_stride + split_id;
    float* po_slot = partial_o + slot_idx * G_TILE * D;
    float* ml_slot = partial_ml + slot_idx * G_TILE * 2;

    for (int g = 0; g < valid_g; ++g)
    {
        if (lane_in_sub == 0)
        {
            red_m[sub_id] = m_reg[g];
            red_l[sub_id] = l_reg[g];
        }
        float* dst_smem = red_acc + sub_id * D + d_base;
        #pragma unroll
        for (int j = 0; j < ELEMS_PER_LANE; ++j)
            dst_smem[j] = acc_reg[g][j];
        __syncthreads();

        if (sub_id == 0)
        {
            float m_glob = -INFINITY;
            #pragma unroll
            for (int s = 0; s < TOKS_PER_CTA; ++s)
                m_glob = fmaxf(m_glob, red_m[s]);

            float l_glob = 0.0f;
            float o_glob[ELEMS_PER_LANE];
            #pragma unroll
            for (int j = 0; j < ELEMS_PER_LANE; ++j)
                o_glob[j] = 0.0f;

            if (m_glob > -INFINITY)
            {
                #pragma unroll
                for (int s = 0; s < TOKS_PER_CTA; ++s)
                {
                    const float ms = red_m[s];
                    if (ms > -INFINITY)
                    {
                        const float w = exp2f(ms - m_glob);
                        l_glob += red_l[s] * w;
                        const float* src_smem = red_acc + s * D + d_base;
                        #pragma unroll
                        for (int j = 0; j < ELEMS_PER_LANE; ++j)
                            o_glob[j] = fmaf(src_smem[j], w, o_glob[j]);
                    }
                }
            }

            float* po_g = po_slot + (int64_t) g * D + d_base;
            #pragma unroll
            for (int j = 0; j < ELEMS_PER_LANE; ++j)
                po_g[j] = o_glob[j];

            if (lane_in_sub == 0)
            {
                ml_slot[g * 2 + 0] = m_glob;
                ml_slot[g * 2 + 1] = l_glob;
            }
        }
        __syncthreads();
    }
}

// -----------------------------------------------------------------------------
// Parallel Split-K Combine Kernel (Gen 1)
// Grid: (programs, G_TILE, 1) -> 4x-8x more CTAs than Seed v0!
// Computes split max and exp2f weights ONCE per split in SMEM (tiled by 256 so
// arbitrary num_splits works with zero hardcoded cap!), eliminating redundant
// exp2f across D threads.
// -----------------------------------------------------------------------------

template<typename QType, int D, int G_TILE>
__global__ void nvfp4_attn_combine_kernel
(
    const float* __restrict__ partial_o,         // (programs, splits_stride, G_TILE, D)
    const float* __restrict__ partial_ml,        // (programs, splits_stride, G_TILE, 2)
    QType*       __restrict__ out,               // (R, num_q_heads, v_head_dim)
    const float* __restrict__ sinks,             // optional (num_q_heads,)
    const half*  __restrict__ gate,              // optional (R, num_q_heads * D)
    int num_splits,                              // [arg 5: GP_attn_num_splits]
    int splits_stride,
    int num_q_heads,
    int num_kv_heads,
    int h_blocks,
    int v_head_dim
)
{
    const int pid     = (int) blockIdx.x;
    const int g       = (int) blockIdx.y;
    const int tid     = (int) threadIdx.x;
    const int h_block = pid % h_blocks;
    const int tmp     = pid / h_blocks;
    const int kv_head = tmp % num_kv_heads;
    const int row     = tmp / num_kv_heads;

    const int group_size = num_q_heads / num_kv_heads;
    const int g_base     = h_block * G_TILE;
    const int valid_g    = min(G_TILE, group_size - g_base);
    if (g >= valid_g) return;

    const int q_head = kv_head * group_size + g_base + g;
    const int64_t base_slot = (int64_t) pid * splits_stride;

    constexpr int TILE_S = 256;
    __shared__ float sm_w[TILE_S];
    __shared__ float sm_m_max;
    __shared__ float sm_inv_l;

    // Pass 1: warp-0 finds global m_max and l_sum across all splits (no split cap)
    if (tid < 32)
    {
        float local_m = -INFINITY;
        for (int s = tid; s < num_splits; s += 32)
            local_m = fmaxf(local_m, partial_ml[(base_slot + s) * G_TILE * 2 + g * 2 + 0]);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            local_m = fmaxf(local_m, __shfl_xor_sync(0xffffffffu, local_m, off));

        float sink_val = -INFINITY;
        if (sinks != nullptr)
        {
            sink_val = sinks[q_head] * NVFP4_LOG2E;
            local_m = fmaxf(local_m, sink_val);
        }

        float local_l = 0.0f;
        if (local_m > -INFINITY)
        {
            for (int s = tid; s < num_splits; s += 32)
            {
                const int64_t slot = base_slot + s;
                const float pm = partial_ml[slot * G_TILE * 2 + g * 2 + 0];
                if (pm > -INFINITY)
                    local_l += partial_ml[slot * G_TILE * 2 + g * 2 + 1] * exp2f(pm - local_m);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                local_l += __shfl_xor_sync(0xffffffffu, local_l, off);
            if (sinks != nullptr)
                local_l += exp2f(sink_val - local_m);
        }

        if (tid == 0)
        {
            sm_m_max = local_m;
            sm_inv_l = (local_l > 0.0f) ? (1.0f / local_l) : 0.0f;
        }
    }
    __syncthreads();

    const float m_max = sm_m_max;
    const float inv_l = sm_inv_l;

    if (m_max <= -INFINITY)
    {
        for (int d = tid; d < v_head_dim; d += (int) blockDim.x)
            out[((int64_t) row * num_q_heads + q_head) * v_head_dim + d] = float_to_q<QType>(0.0f);
        return;
    }

    // Pass 2: tiled split accumulation, computing exp2f weights once per tile in SMEM
    constexpr int MAX_D_PER_T = (D <= 256) ? 1 : 2;
    float acc[MAX_D_PER_T];
    #pragma unroll
    for (int k = 0; k < MAX_D_PER_T; ++k) acc[k] = 0.0f;

    for (int s0 = 0; s0 < num_splits; s0 += TILE_S)
    {
        const int tile_n = min(TILE_S, num_splits - s0);
        for (int i = tid; i < tile_n; i += (int) blockDim.x)
        {
            const float pm = partial_ml[(base_slot + s0 + i) * G_TILE * 2 + g * 2 + 0];
            sm_w[i] = (pm > -INFINITY) ? exp2f(pm - m_max) : 0.0f;
        }
        __syncthreads();

        for (int i = 0; i < tile_n; ++i)
        {
            const float w = sm_w[i];
            if (w != 0.0f)
            {
                const float* po_ptr = partial_o + ((base_slot + s0 + i) * G_TILE + g) * D;
                #pragma unroll
                for (int k = 0; k < MAX_D_PER_T; ++k)
                {
                    const int d = tid + k * (int) blockDim.x;
                    if (d < v_head_dim)
                        acc[k] = fmaf(po_ptr[d], w, acc[k]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int k = 0; k < MAX_D_PER_T; ++k)
    {
        const int d = tid + k * (int) blockDim.x;
        if (d < v_head_dim)
        {
            float val = acc[k] * inv_l;
            if (gate != nullptr)
            {
                const float gv = __half2float(gate[((int64_t) row * num_q_heads + q_head) * D + d]);
                val *= 1.0f / (1.0f + expf(-gv));
            }
            out[((int64_t) row * num_q_heads + q_head) * v_head_dim + d] = float_to_q<QType>(val);
        }
    }
}

// -----------------------------------------------------------------------------
// Host-side dispatch, geometry, and dynamic SM-count split sizing
// -----------------------------------------------------------------------------

static inline int nvfp4_pick_g_tile(int group_size, int head_dim)
{
    if (group_size <= 1) return 1;
    if (group_size == 2) return 2;
    if (group_size >= 8 && head_dim <= 256) return 8;
    return 4;
}

static int get_device_sm_count(int device_index)
{
    static std::mutex mu;
    static std::unordered_map<int, int> cache;
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(device_index);
    if (it != cache.end()) return it->second;
    int sms = 0;
    cuda_check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device_index));
    if (sms <= 0) sms = 1;
    cache[device_index] = sms;
    return sms;
}

std::tuple<int64_t, int64_t, int64_t> nvfp4_attn_workspace_sizes
(
    int bsz,
    int q_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int splits_cap
)
{
    TORCH_CHECK(num_kv_heads > 0 && num_q_heads > 0 && num_q_heads % num_kv_heads == 0,
                "nvfp4_attn: num_q_heads must be divisible by num_kv_heads");
    TORCH_CHECK(splits_cap >= 1, "nvfp4_attn: splits_cap must be >= 1");
    int group_size = num_q_heads / num_kv_heads;
    int g_tile     = nvfp4_pick_g_tile(group_size, head_dim);
    int h_blocks   = CEIL_DIVIDE(group_size, g_tile);
    int64_t programs = (int64_t) bsz * q_len * num_kv_heads * h_blocks;
    int64_t po_elems = programs * splits_cap * g_tile * head_dim;
    int64_t ml_elems = programs * splits_cap * g_tile * 2;
    return std::make_tuple(programs, po_elems, ml_elems);
}

int nvfp4_attn_choose_splits
(
    int bsz,
    int q_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int max_kv_len,
    int device_index,
    int max_splits
)
{
    int group_size = num_q_heads / num_kv_heads;
    int g_tile     = nvfp4_pick_g_tile(group_size, head_dim);
    int h_blocks   = CEIL_DIVIDE(group_size, g_tile);
    int programs   = std::max(1, bsz * q_len * num_kv_heads * h_blocks);
    int sm_count   = get_device_sm_count(device_index);

    // Target 4 CTA waves per SM to saturate GDDR7/HBM, while enforcing a minimum
    // token work per split so combine latency stays negligible (<3 us).
    int target_ctas = sm_count * 4;
    int by_sm = std::max(1, target_ctas / programs);
    int min_toks_per_split = (max_kv_len >= 16384) ? 256 : 128;
    int by_kv = (max_kv_len > 0) ? std::max(1, CEIL_DIVIDE(max_kv_len, min_toks_per_split)) : 1;
    int splits = std::min(by_sm, by_kv);
    // Keep combine overhead bounded when programs is tiny (e.g. bs=1 n_kv=2)
    int soft_cap = std::max(sm_count, 128);
    splits = std::min(splits, soft_cap);
    if (max_splits > 0)
        splits = std::min(splits, max_splits);
    return std::max(1, splits);
}

template<typename QType, int D, int G_TILE>
static void* get_dense_split_kernel_ptr()
{
    return (void*) nvfp4_paged_attn_dense_split_kernel<QType, D, G_TILE>;
}

template<typename QType, int D, int G_TILE>
static void* get_qsa_split_kernel_ptr()
{
    return (void*) nvfp4_qsa_sparse_split_kernel<QType, D, G_TILE>;
}

template<typename QType, int D, int G_TILE>
static void* get_combine_kernel_ptr()
{
    return (void*) nvfp4_attn_combine_kernel<QType, D, G_TILE>;
}

template<typename QType>
static void select_kernels(int head_dim, int g_tile, void*& dense_fn, void*& qsa_fn, void*& combine_fn)
{
    #define DISPATCH_DG(D_VAL, G_VAL) \
        dense_fn   = get_dense_split_kernel_ptr<QType, D_VAL, G_VAL>(); \
        qsa_fn     = get_qsa_split_kernel_ptr<QType, D_VAL, G_VAL>(); \
        combine_fn = get_combine_kernel_ptr<QType, D_VAL, G_VAL>(); \
        return;

    if (head_dim == 64)
    {
        if (g_tile == 1) { DISPATCH_DG(64, 1); }
        if (g_tile == 2) { DISPATCH_DG(64, 2); }
        if (g_tile == 4) { DISPATCH_DG(64, 4); }
        if (g_tile == 8) { DISPATCH_DG(64, 8); }
    }
    else if (head_dim == 128)
    {
        if (g_tile == 1) { DISPATCH_DG(128, 1); }
        if (g_tile == 2) { DISPATCH_DG(128, 2); }
        if (g_tile == 4) { DISPATCH_DG(128, 4); }
        if (g_tile == 8) { DISPATCH_DG(128, 8); }
    }
    else if (head_dim == 256)
    {
        if (g_tile == 1) { DISPATCH_DG(256, 1); }
        if (g_tile == 2) { DISPATCH_DG(256, 2); }
        if (g_tile == 4) { DISPATCH_DG(256, 4); }
        if (g_tile == 8) { DISPATCH_DG(256, 8); }
    }
    else if (head_dim == 512)
    {
        if (g_tile == 1) { DISPATCH_DG(512, 1); }
        if (g_tile == 2) { DISPATCH_DG(512, 2); }
        if (g_tile == 4) { DISPATCH_DG(512, 4); }
    }
    #undef DISPATCH_DG
    TORCH_CHECK(false, "nvfp4_attn_sm120: unsupported head_dim=", head_dim, " g_tile=", g_tile,
                " (supported head_dim: 64, 128, 256, 512)");
}

static void check_nvfp4_cache_tensors
(
    const at::Tensor& qk,
    const at::Tensor& sk,
    const at::Tensor& qv,
    const at::Tensor& sv,
    int head_dim,
    int& num_cache_pages,
    int& num_kv_heads
)
{
    TORCH_CHECK_DTYPE(qk, kByte);
    TORCH_CHECK_DTYPE(sk, kByte);
    TORCH_CHECK_DTYPE(qv, kByte);
    TORCH_CHECK_DTYPE(sv, kByte);
    TORCH_CHECK(qk.is_contiguous() && sk.is_contiguous() && qv.is_contiguous() && sv.is_contiguous(),
                "nvfp4_attn: qk/sk/qv/sv must be contiguous");
    TORCH_CHECK(qk.dim() == 3 && sk.dim() == 3 && qv.dim() == 3 && sv.dim() == 3,
                "nvfp4_attn: qk/sk/qv/sv must be 3D (num_pages, 256, width)");
    TORCH_CHECK_SHAPES_FULL(qk, qv);
    TORCH_CHECK_SHAPES_FULL(sk, sv);
    TORCH_CHECK(qk.size(1) == NVFP4_ATTN_PAGE_SIZE && sk.size(1) == NVFP4_ATTN_PAGE_SIZE,
                "nvfp4_attn: page_size must be 256");
    TORCH_CHECK(qk.size(0) == sk.size(0), "nvfp4_attn: qk and sk page count mismatch");

    num_cache_pages = (int) qk.size(0);
    int token_dim   = (int) qk.size(2) * 2;
    TORCH_CHECK(sk.size(2) * 16 == token_dim, "nvfp4_attn: scale width mismatch");
    TORCH_CHECK(head_dim > 0 && token_dim % head_dim == 0, "nvfp4_attn: token_dim not divisible by head_dim");
    num_kv_heads = token_dim / head_dim;
}

// -----------------------------------------------------------------------------
// Dense NVFP4 Paged Decode Entry Points
// -----------------------------------------------------------------------------

void nvfp4_paged_attn_decode_gr
(
    const at::Tensor& q,
    const at::Tensor& qk,
    const at::Tensor& sk,
    const at::Tensor& qv,
    const at::Tensor& sv,
    const at::Tensor& block_table,
    const at::Tensor& cache_seqlens,
    at::Tensor& out,
    at::Tensor& partial_o,
    at::Tensor& partial_ml,
    int kv_append_len,
    float sm_scale,
    bool causal,
    int window_left,
    int window_right,
    float softcap,
    const c10::optional<at::Tensor>& sinks,
    const c10::optional<at::Tensor>& gate,
    int num_splits,
    int split_len,
    int splits_cap,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(q.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(q.dim() == 4 && q.is_contiguous(), "nvfp4_paged_attn_decode: q must be contiguous 4D (bsz, q_len, n_q_heads, head_dim)");
    TORCH_CHECK(q.scalar_type() == at::kHalf || q.scalar_type() == at::kBFloat16,
                "nvfp4_paged_attn_decode: q must be float16 or bfloat16");
    TORCH_CHECK(out.dim() == 4 && out.is_contiguous() && out.scalar_type() == q.scalar_type(),
                "nvfp4_paged_attn_decode: out must be contiguous 4D matching q dtype");
    TORCH_CHECK_DTYPE(block_table, kInt);
    TORCH_CHECK_DTYPE(cache_seqlens, kInt);
    TORCH_CHECK(block_table.is_contiguous() && block_table.dim() == 2,
                "nvfp4_paged_attn_decode: block_table must be contiguous 2D int32");
    TORCH_CHECK(cache_seqlens.is_contiguous() && cache_seqlens.dim() == 1,
                "nvfp4_paged_attn_decode: cache_seqlens must be contiguous 1D int32");
    TORCH_CHECK_DTYPE(partial_o, kFloat);
    TORCH_CHECK_DTYPE(partial_ml, kFloat);
    TORCH_CHECK(partial_o.is_contiguous() && partial_ml.is_contiguous(),
                "nvfp4_paged_attn_decode: partial_o/partial_ml must be contiguous float32");

    int bsz         = (int) q.size(0);
    int q_len       = (int) q.size(1);
    int num_q_heads = (int) q.size(2);
    int head_dim    = (int) q.size(3);
    int v_head_dim  = (int) out.size(3);

    int num_cache_pages = 0;
    int num_kv_heads    = 0;
    check_nvfp4_cache_tensors(qk, sk, qv, sv, head_dim, num_cache_pages, num_kv_heads);

    TORCH_CHECK(out.size(0) == bsz && out.size(1) == q_len && out.size(2) == num_q_heads && v_head_dim <= head_dim,
                "nvfp4_paged_attn_decode: out shape mismatch");
    TORCH_CHECK(num_q_heads % num_kv_heads == 0, "nvfp4_paged_attn_decode: GQA ratio must be integer");
    TORCH_CHECK(block_table.size(0) == bsz && cache_seqlens.size(0) == bsz,
                "nvfp4_paged_attn_decode: batch size mismatch");
    if (bsz == 0 || q_len == 0) return;

    int group_size        = num_q_heads / num_kv_heads;
    int g_tile            = nvfp4_pick_g_tile(group_size, head_dim);
    int h_blocks          = CEIL_DIVIDE(group_size, g_tile);
    int programs          = bsz * q_len * num_kv_heads * h_blocks;
    int num_pages_per_seq = (int) block_table.size(1);

    TORCH_CHECK(splits_cap >= 1 && num_splits >= 1 && num_splits <= splits_cap,
                "nvfp4_paged_attn_decode: invalid num_splits / splits_cap");
    TORCH_CHECK(partial_o.numel() >= (int64_t) programs * splits_cap * g_tile * head_dim,
                "nvfp4_paged_attn_decode: partial_o scratch too small");
    TORCH_CHECK(partial_ml.numel() >= (int64_t) programs * splits_cap * g_tile * 2,
                "nvfp4_paged_attn_decode: partial_ml scratch too small");

    const float* sinks_ptr = nullptr;
    if (sinks.has_value())
    {
        TORCH_CHECK_DTYPE(sinks.value(), kFloat);
        TORCH_CHECK(sinks.value().is_contiguous() && sinks.value().numel() == num_q_heads,
                    "nvfp4_paged_attn_decode: sinks must be contiguous float32 (num_q_heads,)");
        sinks_ptr = (const float*) sinks.value().data_ptr();
    }
    const half* gate_ptr = nullptr;
    if (gate.has_value())
    {
        TORCH_CHECK_DTYPE(gate.value(), kHalf);
        TORCH_CHECK(gate.value().is_contiguous() && gate.value().numel() >= (int64_t) bsz * q_len * num_q_heads * head_dim,
                    "nvfp4_paged_attn_decode: gate shape/dtype mismatch");
        gate_ptr = (const half*) gate.value().data_ptr();
    }

    void* dense_fn   = nullptr;
    void* qsa_fn     = nullptr;
    void* combine_fn = nullptr;
    if (q.scalar_type() == at::kHalf)
        select_kernels<half>(head_dim, g_tile, dense_fn, qsa_fn, combine_fn);
    else
        select_kernels<__nv_bfloat16>(head_dim, g_tile, dense_fn, qsa_fn, combine_fn);

    const void*    q_ptr          = q.data_ptr();
    const uint8_t* qk_ptr         = (const uint8_t*) qk.data_ptr();
    const uint8_t* sk_ptr         = (const uint8_t*) sk.data_ptr();
    const uint8_t* qv_ptr         = (const uint8_t*) qv.data_ptr();
    const uint8_t* sv_ptr         = (const uint8_t*) sv.data_ptr();
    const int32_t* bt_ptr         = (const int32_t*) block_table.data_ptr();
    const int32_t* sl_ptr         = (const int32_t*) cache_seqlens.data_ptr();
    float*         po_ptr         = (float*) partial_o.data_ptr();
    float*         ml_ptr         = (float*) partial_ml.data_ptr();
    void*          out_ptr        = out.data_ptr();
    int            splits_stride  = splits_cap;
    int            causal_i       = causal ? 1 : 0;
    int            splits_grid    = graph ? splits_cap : num_splits;

    void* split_args[] =
    {
        &q_ptr,
        &qk_ptr,
        &sk_ptr,
        &qv_ptr,
        &sv_ptr,
        &bt_ptr,
        &sl_ptr,
        &po_ptr,
        &ml_ptr,
        &split_len,
        &num_pages_per_seq,
        &num_splits,
        &splits_stride,
        &num_cache_pages,
        &q_len,
        &kv_append_len,
        &num_q_heads,
        &num_kv_heads,
        &h_blocks,
        &sm_scale,
        &causal_i,
        &window_left,
        &window_right,
        &softcap
    };
    cuda_check(cudaLaunchKernel(dense_fn, dim3(programs, splits_grid, 1), dim3(NVFP4_ATTN_THREADS), split_args, 0, stream));
    if (graph)
    {
        graph->record_param(dense_fn, GP_attn_block_table, 5);
        graph->record_param(dense_fn, GP_attn_seqlens, 6);
        graph->record_param(dense_fn, GP_attn_split_len, 9, 4);
        graph->record_param(dense_fn, GP_attn_num_pages, 10, 4);
        graph->record_param(dense_fn, GP_attn_num_splits, 11, 4);
        graph->record_param(dense_fn, GP_end, 0);
    }

    int combine_threads = std::min(head_dim, 256);
    void* combine_args[] =
    {
        &po_ptr,
        &ml_ptr,
        &out_ptr,
        &sinks_ptr,
        &gate_ptr,
        &num_splits,
        &splits_stride,
        &num_q_heads,
        &num_kv_heads,
        &h_blocks,
        &v_head_dim
    };
    cuda_check(cudaLaunchKernel(combine_fn, dim3(programs, g_tile, 1), dim3(combine_threads), combine_args, 0, stream));
    if (graph)
    {
        graph->record_param(combine_fn, GP_attn_num_splits, 5, 4);
        graph->record_param(combine_fn, GP_end, 0);
    }
    cuda_check(cudaPeekAtLastError());
}

at::Tensor nvfp4_paged_attn_decode
(
    const at::Tensor& q,
    const at::Tensor& qk,
    const at::Tensor& sk,
    const at::Tensor& qv,
    const at::Tensor& sv,
    const at::Tensor& block_table,
    const at::Tensor& cache_seqlens,
    int kv_append_len,
    float sm_scale,
    bool causal,
    int window_left,
    int window_right,
    float softcap,
    const c10::optional<at::Tensor>& sinks,
    const c10::optional<at::Tensor>& out_opt,
    const c10::optional<at::Tensor>& partial_o_opt,
    const c10::optional<at::Tensor>& partial_ml_opt,
    int num_splits
)
{
    const at::cuda::OptionalCUDAGuard device_guard(q.device());
    at::Tensor out = out_opt.has_value() ? out_opt.value() : at::empty_like(q);

    const int bsz         = (int) q.size(0);
    const int q_len       = (int) q.size(1);
    const int num_q_heads = (int) q.size(2);
    const int head_dim    = (int) q.size(3);
    if (bsz == 0 || q_len == 0) return out;

    int num_cache_pages = 0;
    int num_kv_heads    = 0;
    check_nvfp4_cache_tensors(qk, sk, qv, sv, head_dim, num_cache_pages, num_kv_heads);

    const int max_kv_len = (int) block_table.size(1) * NVFP4_ATTN_PAGE_SIZE;
    if (num_splits <= 0)
        num_splits = nvfp4_attn_choose_splits(bsz, q_len, num_q_heads, num_kv_heads, head_dim, max_kv_len, q.device().index());

    auto ws = nvfp4_attn_workspace_sizes(bsz, q_len, num_q_heads, num_kv_heads, head_dim, num_splits);
    const int64_t po_elems = std::get<1>(ws);
    const int64_t ml_elems = std::get<2>(ws);

    auto f32_opts = q.options().dtype(at::kFloat);
    at::Tensor partial_o  = partial_o_opt.has_value()  ? partial_o_opt.value()  : at::empty({po_elems}, f32_opts);
    at::Tensor partial_ml = partial_ml_opt.has_value() ? partial_ml_opt.value() : at::empty({ml_elems}, f32_opts);

    c10::optional<at::Tensor> no_gate = c10::nullopt;
    nvfp4_paged_attn_decode_gr(
        q, qk, sk, qv, sv, block_table, cache_seqlens,
        out, partial_o, partial_ml,
        kv_append_len, sm_scale, causal, window_left, window_right, softcap,
        sinks, no_gate,
        num_splits, 0, num_splits, nullptr
    );
    return out;
}

// -----------------------------------------------------------------------------
// QSA Sparse NVFP4 Decode Entry Points
// -----------------------------------------------------------------------------

void nvfp4_qsa_sparse_attn_gr
(
    const at::Tensor& q,
    const at::Tensor& qk,
    const at::Tensor& sk,
    const at::Tensor& qv,
    const at::Tensor& sv,
    const at::Tensor& block_table,
    const at::Tensor& indices,
    at::Tensor& out,
    at::Tensor& partial_o,
    at::Tensor& partial_ml,
    int bsz,
    int q_len,
    float sm_scale,
    const c10::optional<at::Tensor>& gate,
    int num_splits,
    int splits_cap,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(q.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(q.dim() == 3 && q.is_contiguous(), "nvfp4_qsa_sparse_attn: q must be contiguous 3D (R, n_q_heads, head_dim)");
    TORCH_CHECK(q.scalar_type() == at::kHalf || q.scalar_type() == at::kBFloat16,
                "nvfp4_qsa_sparse_attn: q must be float16 or bfloat16");
    TORCH_CHECK(out.dim() == 3 && out.is_contiguous() && out.scalar_type() == q.scalar_type(),
                "nvfp4_qsa_sparse_attn: out must be contiguous 3D matching q dtype");
    TORCH_CHECK_DTYPE(block_table, kInt);
    TORCH_CHECK_DTYPE(indices, kInt);
    TORCH_CHECK(block_table.is_contiguous() && block_table.dim() == 2,
                "nvfp4_qsa_sparse_attn: block_table must be contiguous 2D int32");
    TORCH_CHECK(indices.is_contiguous() && indices.dim() == 2,
                "nvfp4_qsa_sparse_attn: indices must be contiguous 2D int32");
    TORCH_CHECK_DTYPE(partial_o, kFloat);
    TORCH_CHECK_DTYPE(partial_ml, kFloat);
    TORCH_CHECK(partial_o.is_contiguous() && partial_ml.is_contiguous(),
                "nvfp4_qsa_sparse_attn: partial_o/partial_ml must be contiguous float32");

    int R           = (int) q.size(0);
    int num_q_heads = (int) q.size(1);
    int head_dim    = (int) q.size(2);
    int v_head_dim  = (int) out.size(2);
    int k_pad       = (int) indices.size(1);

    TORCH_CHECK(bsz >= 1 && q_len >= 1 && bsz * q_len == R,
                "nvfp4_qsa_sparse_attn: bsz * q_len must equal q.size(0)");
    TORCH_CHECK(indices.size(0) == R, "nvfp4_qsa_sparse_attn: indices.size(0) must equal R");
    TORCH_CHECK(block_table.size(0) == bsz, "nvfp4_qsa_sparse_attn: block_table.size(0) must equal bsz");
    TORCH_CHECK(out.size(0) == R && out.size(1) == num_q_heads && v_head_dim <= head_dim,
                "nvfp4_qsa_sparse_attn: out shape mismatch");

    int num_cache_pages = 0;
    int num_kv_heads    = 0;
    check_nvfp4_cache_tensors(qk, sk, qv, sv, head_dim, num_cache_pages, num_kv_heads);
    TORCH_CHECK(num_q_heads % num_kv_heads == 0, "nvfp4_qsa_sparse_attn: GQA ratio must be integer");

    int group_size        = num_q_heads / num_kv_heads;
    int g_tile            = nvfp4_pick_g_tile(group_size, head_dim);
    int h_blocks          = CEIL_DIVIDE(group_size, g_tile);
    int programs          = R * num_kv_heads * h_blocks;
    int num_pages_per_seq = (int) block_table.size(1);

    TORCH_CHECK(splits_cap >= 1 && num_splits >= 1 && num_splits <= splits_cap,
                "nvfp4_qsa_sparse_attn: invalid num_splits / splits_cap");
    TORCH_CHECK(partial_o.numel() >= (int64_t) programs * splits_cap * g_tile * head_dim,
                "nvfp4_qsa_sparse_attn: partial_o scratch too small");
    TORCH_CHECK(partial_ml.numel() >= (int64_t) programs * splits_cap * g_tile * 2,
                "nvfp4_qsa_sparse_attn: partial_ml scratch too small");

    const half* gate_ptr = nullptr;
    if (gate.has_value())
    {
        TORCH_CHECK_DTYPE(gate.value(), kHalf);
        TORCH_CHECK(gate.value().is_contiguous() && gate.value().numel() >= (int64_t) R * num_q_heads * head_dim,
                    "nvfp4_qsa_sparse_attn: gate shape/dtype mismatch");
        gate_ptr = (const half*) gate.value().data_ptr();
    }

    void* dense_fn   = nullptr;
    void* qsa_fn     = nullptr;
    void* combine_fn = nullptr;
    if (q.scalar_type() == at::kHalf)
        select_kernels<half>(head_dim, g_tile, dense_fn, qsa_fn, combine_fn);
    else
        select_kernels<__nv_bfloat16>(head_dim, g_tile, dense_fn, qsa_fn, combine_fn);

    const void*    q_ptr          = q.data_ptr();
    const uint8_t* qk_ptr         = (const uint8_t*) qk.data_ptr();
    const uint8_t* sk_ptr         = (const uint8_t*) sk.data_ptr();
    const uint8_t* qv_ptr         = (const uint8_t*) qv.data_ptr();
    const uint8_t* sv_ptr         = (const uint8_t*) sv.data_ptr();
    const int32_t* bt_ptr         = (const int32_t*) block_table.data_ptr();
    const int32_t* idx_ptr        = (const int32_t*) indices.data_ptr();
    float*         po_ptr         = (float*) partial_o.data_ptr();
    float*         ml_ptr         = (float*) partial_ml.data_ptr();
    void*          out_ptr        = out.data_ptr();
    const float*   no_sinks       = nullptr;
    int            splits_stride  = splits_cap;
    int            multirow       = (bsz > 1) ? 1 : 0;
    int            splits_grid    = graph ? splits_cap : num_splits;

    void* split_args[] =
    {
        &q_ptr,
        &qk_ptr,
        &sk_ptr,
        &qv_ptr,
        &sv_ptr,
        &bt_ptr,
        &idx_ptr,
        &po_ptr,
        &ml_ptr,
        &k_pad,
        &num_pages_per_seq,
        &num_splits,
        &splits_stride,
        &num_cache_pages,
        &q_len,
        &num_q_heads,
        &num_kv_heads,
        &h_blocks,
        &sm_scale,
        &multirow
    };
    cuda_check(cudaLaunchKernel(qsa_fn, dim3(programs, splits_grid, 1), dim3(NVFP4_ATTN_THREADS), split_args, 0, stream));
    if (graph)
    {
        graph->record_param(qsa_fn, GP_attn_block_table, 5);
        graph->record_param(qsa_fn, GP_attn_num_pages, 10, 4);
        graph->record_param(qsa_fn, GP_end, 0);
    }

    int combine_threads = std::min(head_dim, 256);
    void* combine_args[] =
    {
        &po_ptr,
        &ml_ptr,
        &out_ptr,
        &no_sinks,
        &gate_ptr,
        &num_splits,
        &splits_stride,
        &num_q_heads,
        &num_kv_heads,
        &h_blocks,
        &v_head_dim
    };
    cuda_check(cudaLaunchKernel(combine_fn, dim3(programs, g_tile, 1), dim3(combine_threads), combine_args, 0, stream));
    cuda_check(cudaPeekAtLastError());
}

at::Tensor nvfp4_qsa_sparse_attn
(
    const at::Tensor& q,
    const at::Tensor& qk,
    const at::Tensor& sk,
    const at::Tensor& qv,
    const at::Tensor& sv,
    const at::Tensor& block_table,
    const at::Tensor& indices,
    int bsz,
    int q_len,
    float sm_scale,
    const c10::optional<at::Tensor>& out_opt,
    const c10::optional<at::Tensor>& partial_o_opt,
    const c10::optional<at::Tensor>& partial_ml_opt,
    int num_splits
)
{
    const at::cuda::OptionalCUDAGuard device_guard(q.device());
    at::Tensor out = out_opt.has_value() ? out_opt.value() : at::empty_like(q);

    const int R           = (int) q.size(0);
    const int num_q_heads = (int) q.size(1);
    const int head_dim    = (int) q.size(2);
    const int k_pad       = (int) indices.size(1);
    if (R == 0) return out;

    int num_cache_pages = 0;
    int num_kv_heads    = 0;
    check_nvfp4_cache_tensors(qk, sk, qv, sv, head_dim, num_cache_pages, num_kv_heads);

    if (num_splits <= 0)
        num_splits = nvfp4_attn_choose_splits(bsz, q_len, num_q_heads, num_kv_heads, head_dim, k_pad, q.device().index());

    auto ws = nvfp4_attn_workspace_sizes(bsz, q_len, num_q_heads, num_kv_heads, head_dim, num_splits);
    const int64_t po_elems = std::get<1>(ws);
    const int64_t ml_elems = std::get<2>(ws);

    auto f32_opts = q.options().dtype(at::kFloat);
    at::Tensor partial_o  = partial_o_opt.has_value()  ? partial_o_opt.value()  : at::empty({po_elems}, f32_opts);
    at::Tensor partial_ml = partial_ml_opt.has_value() ? partial_ml_opt.value() : at::empty({ml_elems}, f32_opts);

    c10::optional<at::Tensor> no_gate = c10::nullopt;
    nvfp4_qsa_sparse_attn_gr(
        q, qk, sk, qv, sv, block_table, indices,
        out, partial_o, partial_ml,
        bsz, q_len, sm_scale, no_gate,
        num_splits, num_splits, nullptr
    );
    return out;
}
