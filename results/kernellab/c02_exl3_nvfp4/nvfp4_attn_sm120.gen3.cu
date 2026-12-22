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
#define NVFP4_ATTN_WARPS     (NVFP4_ATTN_THREADS / 32)

static constexpr float NVFP4_LOG2E = 1.4426950408889634074f;

// -----------------------------------------------------------------------------
// Architecture-specialized NVFP4 (E2M1), FP8 (E4M3FN), cp.async, and MMA helpers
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

// Asynchronous global -> shared copies (sm_80+ / sm_120a)
__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

template<int BYTES>
__device__ __forceinline__ void cp_async_ca(void* smem_ptr, const void* gmem_ptr)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2;\n" :: "r"(smem_addr), "l"(gmem_ptr), "n"(BYTES) : "memory");
#else
    if constexpr (BYTES == 4)
        *reinterpret_cast<uint32_t*>(smem_ptr) = *reinterpret_cast<const uint32_t*>(gmem_ptr);
    else if constexpr (BYTES == 8)
        *reinterpret_cast<uint2*>(smem_ptr) = *reinterpret_cast<const uint2*>(gmem_ptr);
    else
        *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template<int N>
__device__ __forceinline__ void cp_async_wait_group()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

// Convert 2 bytes (4 E2M1 nibbles) into 2 half2 registers via native sm_120a PTX.
__device__ __forceinline__ void dequant_e2m1x2_pair(uint8_t b0, uint8_t b1, half2& h0, half2& h1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && \
    (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_SPECIFIC__))
    uint16_t pair = static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b1) << 8);
    uint32_t r0, r1;
    asm volatile(
        "{\n\t"
        ".reg .b8 x0, x1;\n\t"
        "mov.b16 {x0, x1}, %2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, x0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, x1;\n\t"
        "}\n"
        : "=r"(r0), "=r"(r1)
        : "h"(pair)
    );
    h0 = *reinterpret_cast<const half2*>(&r0);
    h1 = *reinterpret_cast<const half2*>(&r1);
#else
    h0 = __floats2half2_rn(e2m1_to_float(b0 & 0xfu), e2m1_to_float((b0 >> 4) & 0xfu));
    h1 = __floats2half2_rn(e2m1_to_float(b1 & 0xfu), e2m1_to_float((b1 >> 4) & 0xfu));
#endif
}

// Convert 8 packed E2M1 nibbles into 4 half2 registers.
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

// Convert two E4M3FN scale bytes into one half2 register in a single PTX instruction.
__device__ __forceinline__ half2 dequant_e4m3x2_h2(uint8_t s0, uint8_t s1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t pair = static_cast<uint16_t>(s0) | (static_cast<uint16_t>(s1) << 8);
    uint32_t r;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(pair));
    return *reinterpret_cast<const half2*>(&r);
#else
    return __floats2half2_rn(e4m3_to_float(s0), e4m3_to_float(s1));
#endif
}

__device__ __forceinline__ float dequant_e4m3_scale(uint8_t s)
{
    return __low2float(dequant_e4m3x2_h2(s, 0));
}

__device__ __forceinline__ half2 dequant_e4m3_bcast_h2(uint8_t s)
{
    return dequant_e4m3x2_h2(s, s);
}

__device__ __forceinline__ uint32_t h2_to_u32(half2 h)
{
    return *reinterpret_cast<const uint32_t*>(&h);
}

// Warp-level FP16xFP16 -> FP32 Tensor Core MMA (m16n8k16, row-major A, col-major B)
__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float d[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void) d; (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}

template<int D>
__device__ __forceinline__ void zero_scale_row(uint8_t* dst);

template<>
__device__ __forceinline__ void zero_scale_row<64>(uint8_t* dst)
{
    *reinterpret_cast<uint32_t*>(dst) = 0u;
}

template<>
__device__ __forceinline__ void zero_scale_row<128>(uint8_t* dst)
{
    *reinterpret_cast<uint2*>(dst) = make_uint2(0u, 0u);
}

template<>
__device__ __forceinline__ void zero_scale_row<256>(uint8_t* dst)
{
    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
}

// -----------------------------------------------------------------------------
// Shared Tensor-Core 16-Token Tile Compute Engine (Gen 3: cp.async K/V overlap)
//
// Assumes Group 0 (K + K_scales) and Group 1 (V + V_scales) were committed via
// cp.async. Waits ONLY for Group 0 before running Q @ K^T + Softmax so V loads
// overlap completely with QK compute, then waits for Group 1 before P @ V.
// -----------------------------------------------------------------------------

template<int D>
__device__ __forceinline__ void process_nvfp4_tile16_mma_async(
    const uint32_t q_frag[D / 16][2],
    const uint8_t* w_k_smem,          // [16][D / 2]
    const uint8_t* w_ks_smem,         // [16][D / 16]
    const uint8_t* w_v_smem,          // [16][D / 2]
    const uint8_t* w_vs_smem,         // [16][D / 16]
    half*          w_p_smem,          // [8][16]
    half*          w_v_tile,          // [16][24]
    uint32_t       valid_mask,
    int            lane,
    float          sm_scale,
    float          sm_scale_log2,
    bool           use_softcap,
    float          softcap,
    float          m_reg[2],
    float          l_reg[2],
    float          o_acc[D / 16][4]
)
{
    constexpr int BLOCKS_PER_HEAD = D / 16;
    constexpr int K_ROW_BYTES     = D / 2;
    constexpr int S_ROW_BYTES     = D / 16;

    const int groupID = lane >> 2;
    const int tid4    = lane & 3;
    const int tok0    = groupID;
    const int tok1    = groupID + 8;

    // Wait ONLY for K group (1 group = V remains in flight!)
    cp_async_wait_group<1>();
    __syncwarp();

    // 1. Q @ K^T using Blackwell Tensor Core mma.sync.m16n8k16 (FP32 accumulation)
    float s_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int b = 0; b < BLOCKS_PER_HEAD; ++b)
    {
        const uint8_t* k0_ptr = w_k_smem + tok0 * K_ROW_BYTES + b * 8;
        const uint8_t* k1_ptr = w_k_smem + tok1 * K_ROW_BYTES + b * 8;
        const uint8_t  ks0    = w_ks_smem[tok0 * S_ROW_BYTES + b];
        const uint8_t  ks1    = w_ks_smem[tok1 * S_ROW_BYTES + b];

        half2 a0, a1, a2, a3;
        dequant_e2m1x2_pair(k0_ptr[tid4], k0_ptr[tid4 + 4], a0, a2);
        dequant_e2m1x2_pair(k1_ptr[tid4], k1_ptr[tid4 + 4], a1, a3);

        const half2 sc01 = dequant_e4m3x2_h2(ks0, ks1);
        const half2 sc0  = __low2half2(sc01);
        const half2 sc1  = __high2half2(sc01);

        a0 = __hmul2(a0, sc0);
        a2 = __hmul2(a2, sc0);
        a1 = __hmul2(a1, sc1);
        a3 = __hmul2(a3, sc1);

        mma_m16n8k16_f32_f16(
            s_acc,
            h2_to_u32(a0), h2_to_u32(a1), h2_to_u32(a2), h2_to_u32(a3),
            q_frag[b][0], q_frag[b][1]
        );
    }

    if (use_softcap)
    {
        const float inv_cap = 1.0f / softcap;
        const float cap_l2  = softcap * NVFP4_LOG2E;
        s_acc[0] = cap_l2 * tanhf(s_acc[0] * sm_scale * inv_cap);
        s_acc[1] = cap_l2 * tanhf(s_acc[1] * sm_scale * inv_cap);
        s_acc[2] = cap_l2 * tanhf(s_acc[2] * sm_scale * inv_cap);
        s_acc[3] = cap_l2 * tanhf(s_acc[3] * sm_scale * inv_cap);
    }
    else
    {
        s_acc[0] *= sm_scale_log2;
        s_acc[1] *= sm_scale_log2;
        s_acc[2] *= sm_scale_log2;
        s_acc[3] *= sm_scale_log2;
    }

    if (!(valid_mask & (1u << tok0)))
    {
        s_acc[0] = -INFINITY;
        s_acc[1] = -INFINITY;
    }
    if (!(valid_mask & (1u << tok1)))
    {
        s_acc[2] = -INFINITY;
        s_acc[3] = -INFINITY;
    }

    // 2. Online softmax over 16 tokens for lane's 2 Q-heads
    float m0 = fmaxf(s_acc[0], s_acc[2]);
    float m1 = fmaxf(s_acc[1], s_acc[3]);
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 4));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 8));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 16));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 4));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 8));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 16));

    const float m_new0 = fmaxf(m_reg[0], m0);
    const float m_new1 = fmaxf(m_reg[1], m1);

    if (m_new0 > m_reg[0])
    {
        const float alpha0 = (m_reg[0] == -INFINITY) ? 0.0f : exp2f(m_reg[0] - m_new0);
        l_reg[0] *= alpha0;
        #pragma unroll
        for (int b = 0; b < BLOCKS_PER_HEAD; ++b)
        {
            o_acc[b][0] *= alpha0;
            o_acc[b][2] *= alpha0;
        }
        m_reg[0] = m_new0;
    }
    if (m_new1 > m_reg[1])
    {
        const float alpha1 = (m_reg[1] == -INFINITY) ? 0.0f : exp2f(m_reg[1] - m_new1);
        l_reg[1] *= alpha1;
        #pragma unroll
        for (int b = 0; b < BLOCKS_PER_HEAD; ++b)
        {
            o_acc[b][1] *= alpha1;
            o_acc[b][3] *= alpha1;
        }
        m_reg[1] = m_new1;
    }

    const float p0_lo = (m_new0 > -INFINITY && s_acc[0] > -INFINITY) ? exp2f(s_acc[0] - m_new0) : 0.0f;
    const float p0_hi = (m_new0 > -INFINITY && s_acc[2] > -INFINITY) ? exp2f(s_acc[2] - m_new0) : 0.0f;
    const float p1_lo = (m_new1 > -INFINITY && s_acc[1] > -INFINITY) ? exp2f(s_acc[1] - m_new1) : 0.0f;
    const float p1_hi = (m_new1 > -INFINITY && s_acc[3] > -INFINITY) ? exp2f(s_acc[3] - m_new1) : 0.0f;

    float ls0 = p0_lo + p0_hi;
    float ls1 = p1_lo + p1_hi;
    ls0 += __shfl_xor_sync(0xffffffffu, ls0, 4);
    ls0 += __shfl_xor_sync(0xffffffffu, ls0, 8);
    ls0 += __shfl_xor_sync(0xffffffffu, ls0, 16);
    ls1 += __shfl_xor_sync(0xffffffffu, ls1, 4);
    ls1 += __shfl_xor_sync(0xffffffffu, ls1, 8);
    ls1 += __shfl_xor_sync(0xffffffffu, ls1, 16);
    l_reg[0] += ls0;
    l_reg[1] += ls1;

    w_p_smem[(tid4 * 2 + 0) * 16 + tok0] = __float2half_rn(p0_lo);
    w_p_smem[(tid4 * 2 + 0) * 16 + tok1] = __float2half_rn(p0_hi);
    w_p_smem[(tid4 * 2 + 1) * 16 + tok0] = __float2half_rn(p1_lo);
    w_p_smem[(tid4 * 2 + 1) * 16 + tok1] = __float2half_rn(p1_hi);

    // Wait for V group (already overlapped with Q@K^T + Softmax) and sync warp for w_p_smem + w_v_smem
    cp_async_wait_group<0>();
    __syncwarp();

    const uint32_t pb0 = *reinterpret_cast<const uint32_t*>(w_p_smem + groupID * 16 + tid4 * 2);
    const uint32_t pb1 = *reinterpret_cast<const uint32_t*>(w_p_smem + groupID * 16 + tid4 * 2 + 8);

    // 3. P @ V via Tensor Core mma.sync.m16n8k16 (FP32 accumulation into o_acc)
    const int v_tok  = lane >> 1;
    const int v_half = lane & 1;

    #pragma unroll
    for (int b = 0; b < BLOCKS_PER_HEAD; ++b)
    {
        const uint32_t vw = *reinterpret_cast<const uint32_t*>(w_v_smem + v_tok * K_ROW_BYTES + b * 8 + v_half * 4);
        const uint8_t  vs = w_vs_smem[v_tok * S_ROW_BYTES + b];
        const half2    vsc = dequant_e4m3_bcast_h2(vs);

        half2 vh2[4];
        dequant_e2m1x8_h2(vw, vh2);
        vh2[0] = __hmul2(vh2[0], vsc);
        vh2[1] = __hmul2(vh2[1], vsc);
        vh2[2] = __hmul2(vh2[2], vsc);
        vh2[3] = __hmul2(vh2[3], vsc);

        *reinterpret_cast<uint4*>(w_v_tile + v_tok * 24 + v_half * 8) = *reinterpret_cast<const uint4*>(vh2);
        __syncwarp();

        const half2 va0 = __halves2half2(w_v_tile[(tid4 * 2 + 0) * 24 + groupID],     w_v_tile[(tid4 * 2 + 1) * 24 + groupID]);
        const half2 va1 = __halves2half2(w_v_tile[(tid4 * 2 + 0) * 24 + groupID + 8], w_v_tile[(tid4 * 2 + 1) * 24 + groupID + 8]);
        const half2 va2 = __halves2half2(w_v_tile[(tid4 * 2 + 8) * 24 + groupID],     w_v_tile[(tid4 * 2 + 9) * 24 + groupID]);
        const half2 va3 = __halves2half2(w_v_tile[(tid4 * 2 + 8) * 24 + groupID + 8], w_v_tile[(tid4 * 2 + 9) * 24 + groupID + 8]);

        mma_m16n8k16_f32_f16(
            o_acc[b],
            h2_to_u32(va0), h2_to_u32(va1), h2_to_u32(va2), h2_to_u32(va3),
            pb0, pb1
        );
        __syncwarp();
    }
}

// Shared SMEM union for MMA tile staging and multi-head fast epilogue reduction
template<int D>
struct Nvfp4MmaSmem
{
    static constexpr int K_ROW_BYTES = D / 2;
    static constexpr int S_ROW_BYTES = D / 16;
    static constexpr int RED_CHUNK   = 4;
    union
    {
        struct
        {
            uint8_t k[NVFP4_ATTN_WARPS][16 * K_ROW_BYTES];
            uint8_t ks[NVFP4_ATTN_WARPS][16 * S_ROW_BYTES];
            uint8_t v[NVFP4_ATTN_WARPS][16 * K_ROW_BYTES];
            uint8_t vs[NVFP4_ATTN_WARPS][16 * S_ROW_BYTES];
            half    p[NVFP4_ATTN_WARPS][8 * 16];
            half    vt[NVFP4_ATTN_WARPS][16 * 24];
            int64_t pos[NVFP4_ATTN_WARPS][16];
        } tile;
        struct
        {
            float m[RED_CHUNK][NVFP4_ATTN_WARPS];
            float l[RED_CHUNK][NVFP4_ATTN_WARPS];
            float o[RED_CHUNK][NVFP4_ATTN_WARPS][D];
        } red;
    };
};

// Multi-head fast CTA epilogue: reduces 4 Q-heads per barrier (1-2 barriers total vs 8-16)
template<int D>
__device__ __forceinline__ void reduce_warps_and_store_partial(
    Nvfp4MmaSmem<D>& sm,
    const float m_reg[2],
    const float l_reg[2],
    const float o_acc[D / 16][4],
    int valid_g,
    int tid,
    int warp_id,
    int groupID,
    int tid4,
    float* po_slot,
    float* ml_slot
)
{
    constexpr int BLOCKS_PER_HEAD = D / 16;
    constexpr int RED_CHUNK       = Nvfp4MmaSmem<D>::RED_CHUNK;

    // Ensure all warps have finished using sm.tile before reusing sm.red
    __syncthreads();

    for (int g0 = 0; g0 < valid_g; g0 += RED_CHUNK)
    {
        const int g_n = min(RED_CHUNK, valid_g - g0);
        // Each lane writes its 2 heads if they fall inside [g0, g0 + g_n)
        const int h0 = tid4 * 2 + 0;
        const int h1 = tid4 * 2 + 1;
        if (h0 >= g0 && h0 < g0 + g_n)
        {
            const int c = h0 - g0;
            if (groupID == 0)
            {
                sm.red.m[c][warp_id] = m_reg[0];
                sm.red.l[c][warp_id] = l_reg[0];
            }
            #pragma unroll
            for (int b = 0; b < BLOCKS_PER_HEAD; ++b)
            {
                sm.red.o[c][warp_id][b * 16 + groupID]     = o_acc[b][0];
                sm.red.o[c][warp_id][b * 16 + groupID + 8] = o_acc[b][2];
            }
        }
        if (h1 >= g0 && h1 < g0 + g_n)
        {
            const int c = h1 - g0;
            if (groupID == 0)
            {
                sm.red.m[c][warp_id] = m_reg[1];
                sm.red.l[c][warp_id] = l_reg[1];
            }
            #pragma unroll
            for (int b = 0; b < BLOCKS_PER_HEAD; ++b)
            {
                sm.red.o[c][warp_id][b * 16 + groupID]     = o_acc[b][1];
                sm.red.o[c][warp_id][b * 16 + groupID + 8] = o_acc[b][3];
            }
        }
        __syncthreads();

        // Reduce all g_n heads in parallel without per-head barriers
        for (int c = 0; c < g_n; ++c)
        {
            const int g = g0 + c;
            const float m0 = sm.red.m[c][0];
            const float m1 = sm.red.m[c][1];
            const float m2 = sm.red.m[c][2];
            const float m3 = sm.red.m[c][3];
            const float m_glob = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
            const float w0 = (m_glob > -INFINITY && m0 > -INFINITY) ? exp2f(m0 - m_glob) : 0.0f;
            const float w1 = (m_glob > -INFINITY && m1 > -INFINITY) ? exp2f(m1 - m_glob) : 0.0f;
            const float w2 = (m_glob > -INFINITY && m2 > -INFINITY) ? exp2f(m2 - m_glob) : 0.0f;
            const float w3 = (m_glob > -INFINITY && m3 > -INFINITY) ? exp2f(m3 - m_glob) : 0.0f;

            float* po_g = po_slot + (int64_t) g * D;
            #pragma unroll
            for (int d = tid; d < D; d += NVFP4_ATTN_THREADS)
            {
                po_g[d] = sm.red.o[c][0][d] * w0 + sm.red.o[c][1][d] * w1
                        + sm.red.o[c][2][d] * w2 + sm.red.o[c][3][d] * w3;
            }
            if (tid == 0)
            {
                ml_slot[g * 2 + 0] = m_glob;
                ml_slot[g * 2 + 1] = sm.red.l[c][0] * w0 + sm.red.l[c][1] * w1
                                   + sm.red.l[c][2] * w2 + sm.red.l[c][3] * w3;
            }
        }
        if (g0 + RED_CHUNK < valid_g)
            __syncthreads();
    }
}

// -----------------------------------------------------------------------------
// Dense NVFP4 Paged Decode Split Kernel (Gen 3: High-Occupancy MMA + cp.async)
// -----------------------------------------------------------------------------

template<typename QType, int D, int G_TILE>
__global__ void __launch_bounds__(NVFP4_ATTN_THREADS, (D <= 128 ? 4 : 3))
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

    const int64_t slot_idx = (int64_t) pid * splits_stride + split_id;
    float* po_slot = partial_o + slot_idx * G_TILE * D;
    float* ml_slot = partial_ml + slot_idx * G_TILE * 2;
    const int q_head0 = kv_head * group_size + g_base;
    const QType* q_row_ptr = q + (((int64_t) row * num_q_heads + q_head0) * D);
    const int32_t* bt_row = block_table + (int64_t) batch * num_pages_per_seq;
    const float sm_scale_log2 = sm_scale * NVFP4_LOG2E;
    const bool  use_softcap   = (softcap > 0.0f);

    if constexpr (D <= 256)
    {
        constexpr int BLOCKS_PER_HEAD = D / 16;
        constexpr int K_ROW_BYTES     = D / 2;
        constexpr int S_ROW_BYTES     = D / 16;
        constexpr int U4_PER_TOK      = K_ROW_BYTES / 16;
        constexpr int TOKS_PER_PASS   = 32 / U4_PER_TOK;

        const int warp_id = tid >> 5;
        const int lane    = tid & 31;
        const int groupID = lane >> 2;
        const int tid4    = lane & 3;

        uint32_t q_frag[BLOCKS_PER_HEAD][2];
        if (groupID < valid_g)
        {
            const QType* q_g = q_row_ptr + (int64_t) groupID * D;
            #pragma unroll
            for (int b = 0; b < BLOCKS_PER_HEAD; ++b)
            {
                q_frag[b][0] = h2_to_u32(q_pair_to_half2<QType>(q_g + b * 16 + tid4 * 2));
                q_frag[b][1] = h2_to_u32(q_pair_to_half2<QType>(q_g + b * 16 + tid4 * 2 + 8));
            }
        }
        else
        {
            #pragma unroll
            for (int b = 0; b < BLOCKS_PER_HEAD; ++b)
            {
                q_frag[b][0] = 0u;
                q_frag[b][1] = 0u;
            }
        }

        float m_reg[2] = {-INFINITY, -INFINITY};
        float l_reg[2] = {0.0f, 0.0f};
        float o_acc[BLOCKS_PER_HEAD][4];
        #pragma unroll
        for (int b = 0; b < BLOCKS_PER_HEAD; ++b)
        {
            o_acc[b][0] = 0.0f; o_acc[b][1] = 0.0f;
            o_acc[b][2] = 0.0f; o_acc[b][3] = 0.0f;
        }

        __shared__ __align__(16) Nvfp4MmaSmem<D> sm;

        uint8_t* w_k_smem  = sm.tile.k[warp_id];
        uint8_t* w_ks_smem = sm.tile.ks[warp_id];
        uint8_t* w_v_smem  = sm.tile.v[warp_id];
        uint8_t* w_vs_smem = sm.tile.vs[warp_id];
        half*    w_p_smem  = sm.tile.p[warp_id];
        half*    w_v_tile  = sm.tile.vt[warp_id];

        const int64_t tok_k_stride = (int64_t) num_kv_heads * K_ROW_BYTES;
        const int64_t tok_s_stride = (int64_t) num_kv_heads * S_ROW_BYTES;
        const int64_t head_k_off   = (int64_t) kv_head * K_ROW_BYTES;
        const int64_t head_s_off   = (int64_t) kv_head * S_ROW_BYTES;

        const int u4_in_tok   = lane & (U4_PER_TOK - 1);
        const int tok_in_pass = lane / U4_PER_TOK;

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

                const int64_t page_pos0 = (int64_t) phys_page * NVFP4_ATTN_PAGE_SIZE;
                const uint8_t* page_qk  = qk + page_pos0 * tok_k_stride + head_k_off;
                const uint8_t* page_sk  = sk + page_pos0 * tok_s_stride + head_s_off;
                const uint8_t* page_qv  = qv + page_pos0 * tok_k_stride + head_k_off;
                const uint8_t* page_sv  = sv + page_pos0 * tok_s_stride + head_s_off;

                for (int off = off_begin + warp_id * 16; off < off_end; off += NVFP4_ATTN_WARPS * 16)
                {
                    const int tile_n = min(16, off_end - off);
                    const uint32_t valid_mask = (tile_n >= 16) ? 0xffffu : ((1u << tile_n) - 1u);

                    // Group 0: async K + K_scales into per-warp SMEM
                    #pragma unroll
                    for (int t0 = 0; t0 < 16; t0 += TOKS_PER_PASS)
                    {
                        const int tok = t0 + tok_in_pass;
                        uint8_t* dst = w_k_smem + tok * K_ROW_BYTES + u4_in_tok * 16;
                        if (tok < tile_n)
                            cp_async_cg_16(dst, page_qk + (int64_t) (off + tok) * tok_k_stride + u4_in_tok * 16);
                        else
                            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                    }
                    if (lane < 16)
                    {
                        uint8_t* dst_s = w_ks_smem + lane * S_ROW_BYTES;
                        if (lane < tile_n)
                            cp_async_ca<S_ROW_BYTES>(dst_s, page_sk + (int64_t) (off + lane) * tok_s_stride);
                        else
                            zero_scale_row<D>(dst_s);
                    }
                    cp_async_commit();

                    // Group 1: async V + V_scales into per-warp SMEM (overlaps with Q@K^T!)
                    #pragma unroll
                    for (int t0 = 0; t0 < 16; t0 += TOKS_PER_PASS)
                    {
                        const int tok = t0 + tok_in_pass;
                        uint8_t* dst = w_v_smem + tok * K_ROW_BYTES + u4_in_tok * 16;
                        if (tok < tile_n)
                            cp_async_cg_16(dst, page_qv + (int64_t) (off + tok) * tok_k_stride + u4_in_tok * 16);
                        else
                            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                    }
                    if (lane < 16)
                    {
                        uint8_t* dst_s = w_vs_smem + lane * S_ROW_BYTES;
                        if (lane < tile_n)
                            cp_async_ca<S_ROW_BYTES>(dst_s, page_sv + (int64_t) (off + lane) * tok_s_stride);
                        else
                            zero_scale_row<D>(dst_s);
                    }
                    cp_async_commit();

                    process_nvfp4_tile16_mma_async<D>(
                        q_frag, w_k_smem, w_ks_smem, w_v_smem, w_vs_smem,
                        w_p_smem, w_v_tile, valid_mask, lane,
                        sm_scale, sm_scale_log2, use_softcap, softcap,
                        m_reg, l_reg, o_acc
                    );
                }
            }
        }

        reduce_warps_and_store_partial<D>(
            sm, m_reg, l_reg, o_acc, valid_g, tid, warp_id, groupID, tid4, po_slot, ml_slot
        );
        return;
    }
    else
    {
        // D == 512 fallback path
        constexpr int BLOCKS_PER_HEAD = D / 16;
        constexpr int TOKS_PER_CTA    = NVFP4_ATTN_THREADS / 32;
        const int lane_in_sub = tid & 31;
        const int sub_id      = tid >> 5;
        const int d_base      = lane_in_sub * 16;

        half2 q_reg[G_TILE][8];
        #pragma unroll
        for (int g = 0; g < G_TILE; ++g)
        {
            if (g < valid_g)
            {
                const QType* q_g = q_row_ptr + (int64_t) g * D + d_base;
                #pragma unroll
                for (int h = 0; h < 8; ++h)
                    q_reg[g][h] = q_pair_to_half2<QType>(q_g + h * 2);
            }
            else
            {
                #pragma unroll
                for (int h = 0; h < 8; ++h)
                    q_reg[g][h] = __floats2half2_rn(0.0f, 0.0f);
            }
        }

        float m_reg[G_TILE], l_reg[G_TILE], acc_reg[G_TILE][16];
        #pragma unroll
        for (int g = 0; g < G_TILE; ++g)
        {
            m_reg[g] = -INFINITY; l_reg[g] = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) acc_reg[g][j] = 0.0f;
        }

        const uint2* qk_u2 = reinterpret_cast<const uint2*>(qk);
        const uint2* qv_u2 = reinterpret_cast<const uint2*>(qv);
        const int64_t blocks_per_token = (int64_t) num_kv_heads * BLOCKS_PER_HEAD;
        const int64_t head_blk_offset  = (int64_t) kv_head * BLOCKS_PER_HEAD + lane_in_sub;
        const int64_t blk_step         = (int64_t) TOKS_PER_CTA * blocks_per_token;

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
                    const uint2 kp   = __ldg(qk_u2 + blk);
                    const uint8_t ks = __ldg(sk + blk);
                    const uint2 vp   = __ldg(qv_u2 + blk);
                    const uint8_t vs = __ldg(sv + blk);

                    half2 k_h2[8];
                    dequant_e2m1x8_h2(kp.x, k_h2);
                    dequant_e2m1x8_h2(kp.y, k_h2 + 4);
                    const float k_scale = dequant_e4m3_scale(ks);

                    float scores[G_TILE];
                    #pragma unroll
                    for (int g = 0; g < G_TILE; ++g)
                    {
                        half2 d0 = __hmul2(q_reg[g][0], k_h2[0]);
                        half2 d1 = __hmul2(q_reg[g][1], k_h2[1]);
                        d0 = __hfma2(q_reg[g][2], k_h2[2], d0);
                        d1 = __hfma2(q_reg[g][3], k_h2[3], d1);
                        d0 = __hfma2(q_reg[g][4], k_h2[4], d0);
                        d1 = __hfma2(q_reg[g][5], k_h2[5], d1);
                        d0 = __hfma2(q_reg[g][6], k_h2[6], d0);
                        d1 = __hfma2(q_reg[g][7], k_h2[7], d1);
                        half2 ds = __hadd2(d0, d1);
                        float dot = (__low2float(ds) + __high2float(ds)) * k_scale;
                        #pragma unroll
                        for (int offset = 16; offset > 0; offset >>= 1)
                            dot += __shfl_xor_sync(0xffffffffu, dot, offset);
                        scores[g] = use_softcap
                            ? (softcap * tanhf((dot * sm_scale) / softcap)) * NVFP4_LOG2E
                            : dot * sm_scale_log2;
                    }

                    half2 v_h2[8];
                    dequant_e2m1x8_h2(vp.x, v_h2);
                    dequant_e2m1x8_h2(vp.y, v_h2 + 4);
                    const float v_scale = dequant_e4m3_scale(vs);
                    float v_vals[16];
                    #pragma unroll
                    for (int h = 0; h < 8; ++h)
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
                            const float sc = scores[g];
                            const float m_prev = m_reg[g];
                            float p;
                            if (sc > m_prev)
                            {
                                const float alpha = (m_prev == -INFINITY) ? 0.0f : exp2f(m_prev - sc);
                                l_reg[g] = l_reg[g] * alpha + 1.0f;
                                m_reg[g] = sc;
                                #pragma unroll
                                for (int j = 0; j < 16; ++j) acc_reg[g][j] *= alpha;
                                p = 1.0f;
                            }
                            else
                            {
                                p = (m_prev == -INFINITY) ? 0.0f : exp2f(sc - m_prev);
                                l_reg[g] += p;
                            }
                            const float pv = p * v_scale;
                            #pragma unroll
                            for (int j = 0; j < 16; ++j) acc_reg[g][j] = fmaf(pv, v_vals[j], acc_reg[g][j]);
                        }
                    }
                }
            }
        }

        __shared__ float red_m[TOKS_PER_CTA];
        __shared__ float red_l[TOKS_PER_CTA];
        __shared__ __align__(16) float red_acc[TOKS_PER_CTA * D];
        for (int g = 0; g < valid_g; ++g)
        {
            if (lane_in_sub == 0) { red_m[sub_id] = m_reg[g]; red_l[sub_id] = l_reg[g]; }
            float* dst = red_acc + sub_id * D + d_base;
            #pragma unroll
            for (int j = 0; j < 16; ++j) dst[j] = acc_reg[g][j];
            __syncthreads();
            if (sub_id == 0)
            {
                float m_glob = fmaxf(fmaxf(red_m[0], red_m[1]), fmaxf(red_m[2], red_m[3]));
                float l_glob = 0.0f;
                float o_glob[16];
                #pragma unroll
                for (int j = 0; j < 16; ++j) o_glob[j] = 0.0f;
                if (m_glob > -INFINITY)
                {
                    #pragma unroll
                    for (int s = 0; s < TOKS_PER_CTA; ++s)
                    {
                        if (red_m[s] > -INFINITY)
                        {
                            float w = exp2f(red_m[s] - m_glob);
                            l_glob += red_l[s] * w;
                            const float* src = red_acc + s * D + d_base;
                            #pragma unroll
                            for (int j = 0; j < 16; ++j) o_glob[j] = fmaf(src[j], w, o_glob[j]);
                        }
                    }
                }
                float* po_g = po_slot + (int64_t) g * D + d_base;
                #pragma unroll
                for (int j = 0; j < 16; ++j) po_g[j] = o_glob[j];
                if (lane_in_sub == 0) { ml_slot[g * 2 + 0] = m_glob; ml_slot[g * 2 + 1] = l_glob; }
            }
            __syncthreads();
        }
    }
}

// -----------------------------------------------------------------------------
// QSA Sparse NVFP4 Decode Split Kernel (Gen 3: High-Occupancy MMA + cp.async)
// -----------------------------------------------------------------------------

template<typename QType, int D, int G_TILE>
__global__ void __launch_bounds__(NVFP4_ATTN_THREADS, (D <= 128 ? 4 : 3))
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

    const int per_split = (k_pad > 0) ? ((k_pad + num_splits - 1) / num_splits) : 0;
    const int s_start   = split_id * per_split;
    const int s_end     = min(s_start + per_split, k_pad);

    const int64_t slot_idx = (int64_t) pid * splits_stride + split_id;
    float* po_slot = partial_o + slot_idx * G_TILE * D;
    float* ml_slot = partial_ml + slot_idx * G_TILE * 2;
    const int q_head0 = kv_head * group_size + g_base;
    const QType* q_row_ptr = q + (((int64_t) row * num_q_heads + q_head0) * D);
    const int32_t* bt_row  = block_table + (int64_t) batch * num_pages_per_seq;
    const int32_t* idx_row = indices + (int64_t) row * k_pad;
    const float sm_scale_log2 = sm_scale * NVFP4_LOG2E;

    if constexpr (D <= 256)
    {
        constexpr int BLOCKS_PER_HEAD = D / 16;
        constexpr int K_ROW_BYTES     = D / 2;
        constexpr int S_ROW_BYTES     = D / 16;
        constexpr int U4_PER_TOK      = K_ROW_BYTES / 16;
        constexpr int TOKS_PER_PASS   = 32 / U4_PER_TOK;

        const int warp_id = tid >> 5;
        const int lane    = tid & 31;
        const int groupID = lane >> 2;
        const int tid4    = lane & 3;

        uint32_t q_frag[BLOCKS_PER_HEAD][2];
        if (groupID < valid_g)
        {
            const QType* q_g = q_row_ptr + (int64_t) groupID * D;
            #pragma unroll
            for (int b = 0; b < BLOCKS_PER_HEAD; ++b)
            {
                q_frag[b][0] = h2_to_u32(q_pair_to_half2<QType>(q_g + b * 16 + tid4 * 2));
                q_frag[b][1] = h2_to_u32(q_pair_to_half2<QType>(q_g + b * 16 + tid4 * 2 + 8));
            }
        }
        else
        {
            #pragma unroll
            for (int b = 0; b < BLOCKS_PER_HEAD; ++b)
            {
                q_frag[b][0] = 0u;
                q_frag[b][1] = 0u;
            }
        }

        float m_reg[2] = {-INFINITY, -INFINITY};
        float l_reg[2] = {0.0f, 0.0f};
        float o_acc[BLOCKS_PER_HEAD][4];
        #pragma unroll
        for (int b = 0; b < BLOCKS_PER_HEAD; ++b)
        {
            o_acc[b][0] = 0.0f; o_acc[b][1] = 0.0f;
            o_acc[b][2] = 0.0f; o_acc[b][3] = 0.0f;
        }

        __shared__ __align__(16) Nvfp4MmaSmem<D> sm;

        uint8_t* w_k_smem  = sm.tile.k[warp_id];
        uint8_t* w_ks_smem = sm.tile.ks[warp_id];
        uint8_t* w_v_smem  = sm.tile.v[warp_id];
        uint8_t* w_vs_smem = sm.tile.vs[warp_id];
        half*    w_p_smem  = sm.tile.p[warp_id];
        half*    w_v_tile  = sm.tile.vt[warp_id];
        int64_t* w_pos     = sm.tile.pos[warp_id];

        const int64_t tok_k_stride = (int64_t) num_kv_heads * K_ROW_BYTES;
        const int64_t tok_s_stride = (int64_t) num_kv_heads * S_ROW_BYTES;
        const int64_t head_k_off   = (int64_t) kv_head * K_ROW_BYTES;
        const int64_t head_s_off   = (int64_t) kv_head * S_ROW_BYTES;
        const int u4_in_tok        = lane & (U4_PER_TOK - 1);
        const int tok_in_pass      = lane / U4_PER_TOK;

        for (int k_base = s_start + warp_id * 16; k_base < s_end; k_base += NVFP4_ATTN_WARPS * 16)
        {
            bool tok_ok = false;
            int64_t resolved_pos = -1;
            if (lane < 16 && (k_base + lane) < s_end)
            {
                const int tok_idx = __ldg(idx_row + k_base + lane);
                if (tok_idx >= 0)
                {
                    const int page_idx = tok_idx >> 8;
                    if (page_idx < num_pages_per_seq)
                    {
                        const int phys_page = __ldg(bt_row + page_idx);
                        if (phys_page >= 0 && phys_page < num_cache_pages)
                        {
                            tok_ok = true;
                            resolved_pos = (int64_t) phys_page * NVFP4_ATTN_PAGE_SIZE + (tok_idx & 255);
                        }
                    }
                }
            }
            if (lane < 16) w_pos[lane] = resolved_pos;
            const uint32_t valid_mask = __ballot_sync(0xffffffffu, tok_ok) & 0xffffu;
            __syncwarp();
            if (valid_mask == 0u) continue;

            // Group 0: async K + K_scales
            #pragma unroll
            for (int t0 = 0; t0 < 16; t0 += TOKS_PER_PASS)
            {
                const int tok = t0 + tok_in_pass;
                const int64_t pos = w_pos[tok];
                uint8_t* dst = w_k_smem + tok * K_ROW_BYTES + u4_in_tok * 16;
                if (pos >= 0)
                    cp_async_cg_16(dst, qk + pos * tok_k_stride + head_k_off + u4_in_tok * 16);
                else
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
            if (lane < 16)
            {
                uint8_t* dst_s = w_ks_smem + lane * S_ROW_BYTES;
                if (resolved_pos >= 0)
                    cp_async_ca<S_ROW_BYTES>(dst_s, sk + resolved_pos * tok_s_stride + head_s_off);
                else
                    zero_scale_row<D>(dst_s);
            }
            cp_async_commit();

            // Group 1: async V + V_scales (overlapped with Q@K^T + Softmax)
            #pragma unroll
            for (int t0 = 0; t0 < 16; t0 += TOKS_PER_PASS)
            {
                const int tok = t0 + tok_in_pass;
                const int64_t pos = w_pos[tok];
                uint8_t* dst = w_v_smem + tok * K_ROW_BYTES + u4_in_tok * 16;
                if (pos >= 0)
                    cp_async_cg_16(dst, qv + pos * tok_k_stride + head_k_off + u4_in_tok * 16);
                else
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
            if (lane < 16)
            {
                uint8_t* dst_s = w_vs_smem + lane * S_ROW_BYTES;
                if (resolved_pos >= 0)
                    cp_async_ca<S_ROW_BYTES>(dst_s, sv + resolved_pos * tok_s_stride + head_s_off);
                else
                    zero_scale_row<D>(dst_s);
            }
            cp_async_commit();

            process_nvfp4_tile16_mma_async<D>(
                q_frag, w_k_smem, w_ks_smem, w_v_smem, w_vs_smem,
                w_p_smem, w_v_tile, valid_mask, lane,
                sm_scale, sm_scale_log2, false, 0.0f,
                m_reg, l_reg, o_acc
            );
        }

        reduce_warps_and_store_partial<D>(
            sm, m_reg, l_reg, o_acc, valid_g, tid, warp_id, groupID, tid4, po_slot, ml_slot
        );
        return;
    }
    else
    {
        // D == 512 fallback path
        constexpr int BLOCKS_PER_HEAD = D / 16;
        constexpr int TOKS_PER_CTA    = NVFP4_ATTN_THREADS / 32;
        const int lane_in_sub = tid & 31;
        const int sub_id      = tid >> 5;
        const int d_base      = lane_in_sub * 16;

        half2 q_reg[G_TILE][8];
        #pragma unroll
        for (int g = 0; g < G_TILE; ++g)
        {
            if (g < valid_g)
            {
                const QType* q_g = q_row_ptr + (int64_t) g * D + d_base;
                #pragma unroll
                for (int h = 0; h < 8; ++h)
                    q_reg[g][h] = q_pair_to_half2<QType>(q_g + h * 2);
            }
            else
            {
                #pragma unroll
                for (int h = 0; h < 8; ++h)
                    q_reg[g][h] = __floats2half2_rn(0.0f, 0.0f);
            }
        }

        float m_reg[G_TILE], l_reg[G_TILE], acc_reg[G_TILE][16];
        #pragma unroll
        for (int g = 0; g < G_TILE; ++g)
        {
            m_reg[g] = -INFINITY; l_reg[g] = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) acc_reg[g][j] = 0.0f;
        }

        const uint2* qk_u2 = reinterpret_cast<const uint2*>(qk);
        const uint2* qv_u2 = reinterpret_cast<const uint2*>(qv);
        const int64_t blocks_per_token = (int64_t) num_kv_heads * BLOCKS_PER_HEAD;
        const int64_t head_blk_offset  = (int64_t) kv_head * BLOCKS_PER_HEAD + lane_in_sub;

        for (int k_i = s_start + sub_id; k_i < s_end; k_i += TOKS_PER_CTA)
        {
            const int tok_idx = __ldg(idx_row + k_i);
            if (tok_idx < 0) continue;
            const int page_idx = tok_idx >> 8;
            if (page_idx >= num_pages_per_seq) continue;
            const int phys_page = __ldg(bt_row + page_idx);
            if (phys_page < 0 || phys_page >= num_cache_pages) continue;
            const int64_t pos = (int64_t) phys_page * NVFP4_ATTN_PAGE_SIZE + (tok_idx & 255);
            const int64_t blk = pos * blocks_per_token + head_blk_offset;

            const uint2 kp = __ldg(qk_u2 + blk);
            const uint8_t ks = __ldg(sk + blk);
            const uint2 vp = __ldg(qv_u2 + blk);
            const uint8_t vs = __ldg(sv + blk);

            half2 k_h2[8];
            dequant_e2m1x8_h2(kp.x, k_h2);
            dequant_e2m1x8_h2(kp.y, k_h2 + 4);
            const float k_scale = dequant_e4m3_scale(ks);

            float scores[G_TILE];
            #pragma unroll
            for (int g = 0; g < G_TILE; ++g)
            {
                half2 d0 = __hmul2(q_reg[g][0], k_h2[0]);
                half2 d1 = __hmul2(q_reg[g][1], k_h2[1]);
                d0 = __hfma2(q_reg[g][2], k_h2[2], d0);
                d1 = __hfma2(q_reg[g][3], k_h2[3], d1);
                d0 = __hfma2(q_reg[g][4], k_h2[4], d0);
                d1 = __hfma2(q_reg[g][5], k_h2[5], d1);
                d0 = __hfma2(q_reg[g][6], k_h2[6], d0);
                d1 = __hfma2(q_reg[g][7], k_h2[7], d1);
                half2 ds = __hadd2(d0, d1);
                float dot = (__low2float(ds) + __high2float(ds)) * k_scale;
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1)
                    dot += __shfl_xor_sync(0xffffffffu, dot, offset);
                scores[g] = dot * sm_scale_log2;
            }

            half2 v_h2[8];
            dequant_e2m1x8_h2(vp.x, v_h2);
            dequant_e2m1x8_h2(vp.y, v_h2 + 4);
            const float v_scale = dequant_e4m3_scale(vs);
            float v_vals[16];
            #pragma unroll
            for (int h = 0; h < 8; ++h)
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
                    const float sc = scores[g];
                    const float m_prev = m_reg[g];
                    float p;
                    if (sc > m_prev)
                    {
                        const float alpha = (m_prev == -INFINITY) ? 0.0f : exp2f(m_prev - sc);
                        l_reg[g] = l_reg[g] * alpha + 1.0f;
                        m_reg[g] = sc;
                        #pragma unroll
                        for (int j = 0; j < 16; ++j) acc_reg[g][j] *= alpha;
                        p = 1.0f;
                    }
                    else
                    {
                        p = (m_prev == -INFINITY) ? 0.0f : exp2f(sc - m_prev);
                        l_reg[g] += p;
                    }
                    const float pv = p * v_scale;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) acc_reg[g][j] = fmaf(pv, v_vals[j], acc_reg[g][j]);
                }
            }
        }

        __shared__ float red_m[TOKS_PER_CTA];
        __shared__ float red_l[TOKS_PER_CTA];
        __shared__ __align__(16) float red_acc[TOKS_PER_CTA * D];
        for (int g = 0; g < valid_g; ++g)
        {
            if (lane_in_sub == 0) { red_m[sub_id] = m_reg[g]; red_l[sub_id] = l_reg[g]; }
            float* dst = red_acc + sub_id * D + d_base;
            #pragma unroll
            for (int j = 0; j < 16; ++j) dst[j] = acc_reg[g][j];
            __syncthreads();
            if (sub_id == 0)
            {
                float m_glob = fmaxf(fmaxf(red_m[0], red_m[1]), fmaxf(red_m[2], red_m[3]));
                float l_glob = 0.0f;
                float o_glob[16];
                #pragma unroll
                for (int j = 0; j < 16; ++j) o_glob[j] = 0.0f;
                if (m_glob > -INFINITY)
                {
                    #pragma unroll
                    for (int s = 0; s < TOKS_PER_CTA; ++s)
                    {
                        if (red_m[s] > -INFINITY)
                        {
                            float w = exp2f(red_m[s] - m_glob);
                            l_glob += red_l[s] * w;
                            const float* src = red_acc + s * D + d_base;
                            #pragma unroll
                            for (int j = 0; j < 16; ++j) o_glob[j] = fmaf(src[j], w, o_glob[j]);
                        }
                    }
                }
                float* po_g = po_slot + (int64_t) g * D + d_base;
                #pragma unroll
                for (int j = 0; j < 16; ++j) po_g[j] = o_glob[j];
                if (lane_in_sub == 0) { ml_slot[g * 2 + 0] = m_glob; ml_slot[g * 2 + 1] = l_glob; }
            }
            __syncthreads();
        }
    }
}

// -----------------------------------------------------------------------------
// Parallel Split-K Combine Kernel (Grid: programs x G_TILE)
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
// Host-side dispatch, geometry, and wave-quantized dynamic SM-count split sizing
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

    // Target 4 waves for D<=128 (4 CTAs/SM) and 3-4 waves for D=256 (3 CTAs/SM),
    // rounding to avoid partial tail waves when programs is large.
    int ctas_per_sm = (head_dim <= 128) ? 4 : 3;
    int target_ctas = sm_count * ctas_per_sm;
    int by_sm = std::max(1, (target_ctas + programs / 2) / programs);
    int min_toks_per_split = (max_kv_len <= 4096) ? 64 : ((max_kv_len <= 32768) ? 256 : 512);
    int by_kv = (max_kv_len > 0) ? std::max(1, CEIL_DIVIDE(max_kv_len, min_toks_per_split)) : 1;
    int splits = std::min(by_sm, by_kv);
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
