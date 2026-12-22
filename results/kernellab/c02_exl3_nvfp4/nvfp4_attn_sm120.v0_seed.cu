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

// Convert 8 packed E2M1 nibbles (little-endian: nibble i at bits [4*i+3 : 4*i]) into 8 floats.
// On Blackwell arch-specific targets (sm_120a / sm_100a), uses native PTX cvt.rn.f16x2.e2m1x2.
// On all other targets (sm_80, sm_89, sm_90, generic sm_120), uses exact register LUT.
__device__ __forceinline__ void dequant_e2m1x8(uint32_t w, float out[8])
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
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&r0));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&r1));
    const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&r2));
    const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&r3));
    out[0] = f0.x; out[1] = f0.y;
    out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y;
    out[6] = f3.x; out[7] = f3.y;
#else
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        out[i] = e2m1_to_float((w >> (i * 4)) & 0xfu);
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

__device__ __forceinline__ void dequant_nvfp4_block16(
    const uint8_t* __restrict__ q_ptr,
    const uint8_t* __restrict__ s_ptr,
    int64_t blk,
    float vals[16],
    float& scale
)
{
    const uint2 packed = *reinterpret_cast<const uint2*>(q_ptr + blk * 8);
    scale = dequant_e4m3_scale(s_ptr[blk]);
    dequant_e2m1x8(packed.x, vals);
    dequant_e2m1x8(packed.y, vals + 8);
}

// -----------------------------------------------------------------------------
// Dense NVFP4 Paged Decode Split Kernel
//
// Each CTA has 128 threads = TOKS_PER_CTA sub-warps of LANES_PER_TOK = D / 16
// lanes each. Each lane owns 16 contiguous head elements (one NVFP4 block =
// 8 bytes of E2M1 nibbles + 1 byte of E4M3FN scale). All G_TILE query heads in
// the group reuse the same dequantized K and V tokens from HBM.
//
// Zero __syncthreads() inside the KV token loop; sub-warp reductions use exact
// active lane masks (sub_mask) so compute-sanitizer synccheck is always clean.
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

    constexpr int BLOCKS_PER_HEAD = D / 16;
    constexpr int LANES_PER_TOK   = BLOCKS_PER_HEAD;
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
    const int d_base       = lane_in_sub * 16;

    const uint32_t sub_mask = (LANES_PER_TOK == 32)
        ? 0xffffffffu
        : (((1u << LANES_PER_TOK) - 1u) << (sub_in_warp * LANES_PER_TOK));

    __shared__ __align__(16) float q_smem[G_TILE * D];
    __shared__ float red_m[TOKS_PER_CTA];
    __shared__ float red_l[TOKS_PER_CTA];
    __shared__ __align__(16) float red_acc[TOKS_PER_CTA * D];

    // Load Q heads for this tile into shared memory as float32
    const int q_head0 = kv_head * group_size + g_base;
    const QType* q_row_ptr = q + (((int64_t) row * num_q_heads + q_head0) * D);
    const int q_elems = valid_g * D;
    for (int i = tid; i < q_elems; i += NVFP4_ATTN_THREADS)
        q_smem[i] = q_to_float(q_row_ptr[i]);
    __syncthreads();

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

    // Evenly divide [k_begin, k_end) across active num_splits (load-balanced for
    // heterogeneous batch lengths and sliding windows alike)
    const int eff_len   = k_end - k_begin;
    const int per_split = (eff_len > 0) ? ((eff_len + num_splits - 1) / num_splits) : 0;
    const int s_start   = k_begin + split_id * per_split;
    const int s_end     = min(s_start + per_split, k_end);
    (void) split_len;

    float m_reg[G_TILE];
    float l_reg[G_TILE];
    float acc_reg[G_TILE][16];
    #pragma unroll
    for (int g = 0; g < G_TILE; ++g)
    {
        m_reg[g] = -INFINITY;
        l_reg[g] = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j)
            acc_reg[g][j] = 0.0f;
    }

    const int32_t* bt_row = block_table + (int64_t) batch * num_pages_per_seq;
    const int64_t blocks_per_token = (int64_t) num_kv_heads * BLOCKS_PER_HEAD;
    const int64_t head_blk_offset  = (int64_t) kv_head * BLOCKS_PER_HEAD + lane_in_sub;

    for (int t = s_start + sub_id; t < s_end; t += TOKS_PER_CTA)
    {
        const int page_idx = t >> 8;
        if (page_idx >= num_pages_per_seq) break;
        const int phys_page = bt_row[page_idx];
        if (phys_page < 0 || phys_page >= num_cache_pages) continue;

        const int64_t pos = (int64_t) phys_page * NVFP4_ATTN_PAGE_SIZE + (t & 255);
        const int64_t blk = pos * blocks_per_token + head_blk_offset;

        float k_vals[16];
        float k_scale;
        dequant_nvfp4_block16(qk, sk, blk, k_vals, k_scale);

        // Compute QK dot products for all valid_g heads in registers, factoring out k_scale
        float scores[G_TILE];
        #pragma unroll
        for (int g = 0; g < G_TILE; ++g)
        {
            if (g < valid_g)
            {
                const float4* q4 = reinterpret_cast<const float4*>(q_smem + g * D + d_base);
                const float4 qa = q4[0];
                const float4 qb = q4[1];
                const float4 qc = q4[2];
                const float4 qd = q4[3];
                float bdot = qa.x * k_vals[0]  + qa.y * k_vals[1]  + qa.z * k_vals[2]  + qa.w * k_vals[3]
                           + qb.x * k_vals[4]  + qb.y * k_vals[5]  + qb.z * k_vals[6]  + qb.w * k_vals[7]
                           + qc.x * k_vals[8]  + qc.y * k_vals[9]  + qc.z * k_vals[10] + qc.w * k_vals[11]
                           + qd.x * k_vals[12] + qd.y * k_vals[13] + qd.z * k_vals[14] + qd.w * k_vals[15];
                float dot = bdot * k_scale;
                #pragma unroll
                for (int offset = LANES_PER_TOK >> 1; offset > 0; offset >>= 1)
                    dot += __shfl_xor_sync(sub_mask, dot, offset, LANES_PER_TOK);
                float sc = dot * sm_scale;
                if (softcap > 0.0f)
                    sc = softcap * tanhf(sc / softcap);
                scores[g] = sc;
            }
            else
            {
                scores[g] = -INFINITY;
            }
        }

        float v_vals[16];
        float v_scale;
        dequant_nvfp4_block16(qv, sv, blk, v_vals, v_scale);

        #pragma unroll
        for (int g = 0; g < G_TILE; ++g)
        {
            if (g < valid_g)
            {
                const float sc = scores[g];
                const float m_prev = m_reg[g];
                const float m_new  = fmaxf(m_prev, sc);
                const float alpha  = (m_prev == -INFINITY) ? 0.0f : expf(m_prev - m_new);
                const float p      = expf(sc - m_new);
                l_reg[g] = l_reg[g] * alpha + p;
                m_reg[g] = m_new;
                const float pv = p * v_scale;
                #pragma unroll
                for (int j = 0; j < 16; ++j)
                    acc_reg[g][j] = fmaf(pv, v_vals[j], acc_reg[g][j] * alpha);
            }
        }
    }

    // Reduce across the TOKS_PER_CTA sub-warps in this CTA, one head g at a time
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
        for (int j = 0; j < 16; ++j)
            dst_smem[j] = acc_reg[g][j];
        __syncthreads();

        if (sub_id == 0)
        {
            float m_glob = -INFINITY;
            #pragma unroll
            for (int s = 0; s < TOKS_PER_CTA; ++s)
                m_glob = fmaxf(m_glob, red_m[s]);

            float l_glob = 0.0f;
            float o_glob[16];
            #pragma unroll
            for (int j = 0; j < 16; ++j)
                o_glob[j] = 0.0f;

            if (m_glob > -INFINITY)
            {
                #pragma unroll
                for (int s = 0; s < TOKS_PER_CTA; ++s)
                {
                    const float ms = red_m[s];
                    if (ms > -INFINITY)
                    {
                        const float w = expf(ms - m_glob);
                        l_glob += red_l[s] * w;
                        const float* src_smem = red_acc + s * D + d_base;
                        #pragma unroll
                        for (int j = 0; j < 16; ++j)
                            o_glob[j] = fmaf(src_smem[j], w, o_glob[j]);
                    }
                }
            }

            float* po_g = po_slot + (int64_t) g * D + d_base;
            #pragma unroll
            for (int j = 0; j < 16; ++j)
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
// QSA Sparse NVFP4 Decode Split Kernel
//
// Gathers ONLY the selected token indices from indices[row, 0..K_pad-1] directly
// from paged NVFP4 qk/sk/qv/sv via block_table[batch, idx / 256] + (idx % 256).
// Cleanly skips negative (-1) and out-of-bounds sentinel indices without any OOB
// memory read or warp-divergence hazard (exact sub_mask shuffles).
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

    constexpr int BLOCKS_PER_HEAD = D / 16;
    constexpr int LANES_PER_TOK   = BLOCKS_PER_HEAD;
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
    const int d_base       = lane_in_sub * 16;

    const uint32_t sub_mask = (LANES_PER_TOK == 32)
        ? 0xffffffffu
        : (((1u << LANES_PER_TOK) - 1u) << (sub_in_warp * LANES_PER_TOK));

    __shared__ __align__(16) float q_smem[G_TILE * D];
    __shared__ float red_m[TOKS_PER_CTA];
    __shared__ float red_l[TOKS_PER_CTA];
    __shared__ __align__(16) float red_acc[TOKS_PER_CTA * D];

    const int q_head0 = kv_head * group_size + g_base;
    const QType* q_row_ptr = q + (((int64_t) row * num_q_heads + q_head0) * D);
    const int q_elems = valid_g * D;
    for (int i = tid; i < q_elems; i += NVFP4_ATTN_THREADS)
        q_smem[i] = q_to_float(q_row_ptr[i]);
    __syncthreads();

    const int per_split = (k_pad > 0) ? ((k_pad + num_splits - 1) / num_splits) : 0;
    const int s_start   = split_id * per_split;
    const int s_end     = min(s_start + per_split, k_pad);

    float m_reg[G_TILE];
    float l_reg[G_TILE];
    float acc_reg[G_TILE][16];
    #pragma unroll
    for (int g = 0; g < G_TILE; ++g)
    {
        m_reg[g] = -INFINITY;
        l_reg[g] = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j)
            acc_reg[g][j] = 0.0f;
    }

    const int32_t* bt_row  = block_table + (int64_t) batch * num_pages_per_seq;
    const int32_t* idx_row = indices + (int64_t) row * k_pad;
    const int64_t blocks_per_token = (int64_t) num_kv_heads * BLOCKS_PER_HEAD;
    const int64_t head_blk_offset  = (int64_t) kv_head * BLOCKS_PER_HEAD + lane_in_sub;

    for (int k_i = s_start + sub_id; k_i < s_end; k_i += TOKS_PER_CTA)
    {
        // All lanes in this sub-warp read the exact same idx, so branch decisions are uniform
        // within sub_mask.
        const int tok_idx = idx_row[k_i];
        if (tok_idx < 0) continue;
        const int page_idx = tok_idx >> 8;
        if (page_idx >= num_pages_per_seq) continue;
        const int phys_page = bt_row[page_idx];
        if (phys_page < 0 || phys_page >= num_cache_pages) continue;

        const int64_t pos = (int64_t) phys_page * NVFP4_ATTN_PAGE_SIZE + (tok_idx & 255);
        const int64_t blk = pos * blocks_per_token + head_blk_offset;

        float k_vals[16];
        float k_scale;
        dequant_nvfp4_block16(qk, sk, blk, k_vals, k_scale);

        float scores[G_TILE];
        #pragma unroll
        for (int g = 0; g < G_TILE; ++g)
        {
            if (g < valid_g)
            {
                const float4* q4 = reinterpret_cast<const float4*>(q_smem + g * D + d_base);
                const float4 qa = q4[0];
                const float4 qb = q4[1];
                const float4 qc = q4[2];
                const float4 qd = q4[3];
                float bdot = qa.x * k_vals[0]  + qa.y * k_vals[1]  + qa.z * k_vals[2]  + qa.w * k_vals[3]
                           + qb.x * k_vals[4]  + qb.y * k_vals[5]  + qb.z * k_vals[6]  + qb.w * k_vals[7]
                           + qc.x * k_vals[8]  + qc.y * k_vals[9]  + qc.z * k_vals[10] + qc.w * k_vals[11]
                           + qd.x * k_vals[12] + qd.y * k_vals[13] + qd.z * k_vals[14] + qd.w * k_vals[15];
                float dot = bdot * k_scale;
                #pragma unroll
                for (int offset = LANES_PER_TOK >> 1; offset > 0; offset >>= 1)
                    dot += __shfl_xor_sync(sub_mask, dot, offset, LANES_PER_TOK);
                scores[g] = dot * sm_scale;
            }
            else
            {
                scores[g] = -INFINITY;
            }
        }

        float v_vals[16];
        float v_scale;
        dequant_nvfp4_block16(qv, sv, blk, v_vals, v_scale);

        #pragma unroll
        for (int g = 0; g < G_TILE; ++g)
        {
            if (g < valid_g)
            {
                const float sc     = scores[g];
                const float m_prev = m_reg[g];
                const float m_new  = fmaxf(m_prev, sc);
                const float alpha  = (m_prev == -INFINITY) ? 0.0f : expf(m_prev - m_new);
                const float p      = expf(sc - m_new);
                l_reg[g] = l_reg[g] * alpha + p;
                m_reg[g] = m_new;
                const float pv = p * v_scale;
                #pragma unroll
                for (int j = 0; j < 16; ++j)
                    acc_reg[g][j] = fmaf(pv, v_vals[j], acc_reg[g][j] * alpha);
            }
        }
    }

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
        for (int j = 0; j < 16; ++j)
            dst_smem[j] = acc_reg[g][j];
        __syncthreads();

        if (sub_id == 0)
        {
            float m_glob = -INFINITY;
            #pragma unroll
            for (int s = 0; s < TOKS_PER_CTA; ++s)
                m_glob = fmaxf(m_glob, red_m[s]);

            float l_glob = 0.0f;
            float o_glob[16];
            #pragma unroll
            for (int j = 0; j < 16; ++j)
                o_glob[j] = 0.0f;

            if (m_glob > -INFINITY)
            {
                #pragma unroll
                for (int s = 0; s < TOKS_PER_CTA; ++s)
                {
                    const float ms = red_m[s];
                    if (ms > -INFINITY)
                    {
                        const float w = expf(ms - m_glob);
                        l_glob += red_l[s] * w;
                        const float* src_smem = red_acc + s * D + d_base;
                        #pragma unroll
                        for (int j = 0; j < 16; ++j)
                            o_glob[j] = fmaf(src_smem[j], w, o_glob[j]);
                    }
                }
            }

            float* po_g = po_slot + (int64_t) g * D + d_base;
            #pragma unroll
            for (int j = 0; j < 16; ++j)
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
// Shared Split-K Combine Kernel (Dense and QSA Sparse)
// Supports optional learned sinks (float32, per q_head) and optional fused
// sigmoid output gate (half, BC_Attention gate_mode 2/3), plus asymmetric v_head_dim.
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
    const int tid     = (int) threadIdx.x;
    const int h_block = pid % h_blocks;
    const int tmp     = pid / h_blocks;
    const int kv_head = tmp % num_kv_heads;
    const int row     = tmp / num_kv_heads;

    const int group_size = num_q_heads / num_kv_heads;
    const int g_base     = h_block * G_TILE;
    const int valid_g    = min(G_TILE, group_size - g_base);

    const int64_t base_slot = (int64_t) pid * splits_stride;

    for (int g = 0; g < valid_g; ++g)
    {
        const int q_head = kv_head * group_size + g_base + g;

        float m_max = -INFINITY;
        for (int s = 0; s < num_splits; ++s)
        {
            const float pm = partial_ml[(base_slot + s) * G_TILE * 2 + g * 2 + 0];
            m_max = fmaxf(m_max, pm);
        }
        float sink_val = -INFINITY;
        if (sinks != nullptr)
        {
            sink_val = sinks[q_head];
            m_max = fmaxf(m_max, sink_val);
        }

        for (int d = tid; d < v_head_dim; d += (int) blockDim.x)
        {
            float val = 0.0f;
            if (m_max > -INFINITY)
            {
                float l_sum = (sinks != nullptr) ? expf(sink_val - m_max) : 0.0f;
                float acc = 0.0f;
                for (int s = 0; s < num_splits; ++s)
                {
                    const int64_t slot = base_slot + s;
                    const float pm = partial_ml[slot * G_TILE * 2 + g * 2 + 0];
                    if (pm > -INFINITY)
                    {
                        const float pl = partial_ml[slot * G_TILE * 2 + g * 2 + 1];
                        const float w  = expf(pm - m_max);
                        l_sum += pl * w;
                        acc = fmaf(partial_o[(slot * G_TILE + g) * D + d], w, acc);
                    }
                }
                const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
                val = acc * inv_l;
            }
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

    // Target 4 CTA waves per SM to hide GDDR7 / HBM latency across any GPU SKU.
    int target_ctas = sm_count * 4;
    int by_sm = std::max(1, target_ctas / programs);
    int by_kv = (max_kv_len > 0) ? std::max(1, CEIL_DIVIDE(max_kv_len, 64)) : 1;
    int splits = std::min(by_sm, by_kv);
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
    cuda_check(cudaLaunchKernel(combine_fn, dim3(programs, 1, 1), dim3(combine_threads), combine_args, 0, stream));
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
    cuda_check(cudaLaunchKernel(combine_fn, dim3(programs, 1, 1), dim3(combine_threads), combine_args, 0, stream));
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
