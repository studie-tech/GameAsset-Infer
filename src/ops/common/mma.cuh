#pragma once

#include "ops/common/memory.cuh"

namespace infernix::ops {

template <int Value>
struct StaticCount {
    __host__ __device__ constexpr operator int() const { return Value; }
};

template <int Max, class Body>
__device__ __forceinline__ void with_static_count(int count, Body&& body) {
    if constexpr (Max == 1) {
        body(StaticCount<1>{});
    } else {
        if (count >= Max) {
            body(StaticCount<Max>{});
        } else {
            with_static_count<Max - 1>(count, body);
        }
    }
}

__device__ __forceinline__ void ldmatrix_x2(unsigned& r0, unsigned& r1, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                            unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2_t(unsigned& r0, unsigned& r1, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_t(unsigned& r0, unsigned& r1, unsigned& r2,
                                              unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_bf16(float& c0, float& c1, float& c2, float& c3, unsigned a0,
                                         unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_f16(float& c0, float& c1, float& c2, float& c3, unsigned a0,
                                        unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                        unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// FP16 accumulation: the full FP16 Tensor Core rate on RTX 5090, where FP32 accumulation runs
// at half of it. c0 holds row g's columns {2t, 2t+1} and c1 row g+8's, each as a half2.
__device__ __forceinline__ void mma_f16_f16acc(unsigned& c0, unsigned& c1, unsigned a0, unsigned a1,
                                               unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c0), "+r"(c1)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// D = A B in FP16 from a zero accumulator (mma_f16_f16acc accumulates into D): the first k16 step of
// an FP16 partial sum.
__device__ __forceinline__ void mma_f16_f16acc_zero(unsigned& d0, unsigned& d1, unsigned a0, unsigned a1,
                                                    unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%8};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
}

__device__ __forceinline__ void mma_s8(int& c0, int& c1, int& c2, int& c3, unsigned a0, unsigned a1,
                                       unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// m16n8k32 integer products, exact in int32 (wrapping): D = A B (no accumulator input, so no register
// needs zeroing), s8 x s8; and C += A B with unsigned A bytes. A row-major: a0/a1 rows group/group + 8
// at K 0-15, a2/a3 at K 16-31, four K bytes each; B: b0 K 0-15, b1 K 16-31 of column group, signed.
__device__ __forceinline__ void mma_s8s8_k32_zero(int& d0, int& d1, int& d2, int& d3, unsigned a0, unsigned a1,
                                                  unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
}

__device__ __forceinline__ void mma_u8s8_k32(int& c0, int& c1, int& c2, int& c3, unsigned a0, unsigned a1,
                                             unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Consumer/workstation Blackwell (sm_120a / sm_121a) supports warp-level block-scaled
// mma.sync.aligned.kind::{mxf4nvf4,mxf8f6f4}.block_scale. Datacenter Blackwell (sm_100a / sm_103a)
// does not implement those warp-level instructions; it uses plain FP8 m16n8k32 / BF16 m16n8k16
// (and TMEM tcgen05.mma) instead.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#define INFERNIX_HAS_WARP_BLOCK_SCALED_MMA 1
#else
#define INFERNIX_HAS_WARP_BLOCK_SCALED_MMA 0
#endif

__device__ __forceinline__ float ue8m0_byte_to_float(unsigned e) {
    const unsigned u = e & 0xFFu;
    if (u == 0xFFu) { return __uint_as_float(0x7FC00000u); }
    return (u == 0u) ? __uint_as_float(0x00400000u) : __uint_as_float(u << 23);
}

// Block-scaled E4M3 with FP32 accumulation, the full FP8 rate on RTX 5090: each k32 product is
// scaled by A's and B's UE8M0 scales (0x7f is exactly 1). ByteA / ByteB select the byte of sfa / sfb
// that holds the scale. Thread selector 0: the A scale of row ((lane & 1) << 3) | (lane >> 2) comes
// from that lane's word (lanes with lane & 3 < 2), B's of column lane >> 2 from lanes with lane & 3 == 0.
template <unsigned short ByteA, unsigned short ByteB>
__device__ __forceinline__ void mma_fp8_e4m3_block_scaled(float& c0, float& c1, float& c2,
                                                          float& c3, unsigned a0, unsigned a1,
                                                          unsigned a2, unsigned a3, unsigned b0,
                                                          unsigned b1, unsigned sfa, unsigned sfb) {
    static_assert(ByteA < 4 && ByteB < 4);
#if INFERNIX_HAS_WARP_BLOCK_SCALED_MMA
    constexpr unsigned short kScaleByteA    = ByteA;
    constexpr unsigned short kScaleByteB    = ByteB;
    constexpr unsigned short kScaleThreadId = 0;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
                 "m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
                 "{%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa),
                   "h"(kScaleByteA), "h"(kScaleThreadId), "r"(sfb), "h"(kScaleByteB),
                   "h"(kScaleThreadId));
#else
    // Exact datacenter Blackwell (sm_100a / sm_103a) path: scale_vec::1X covers the entire K=32
    // dot product with one UE8M0 scale per (row, col), so plain m16n8k32 FP8 MMA followed by the
    // exact power-of-two scale product matches the hardware block-scaled instruction bit-for-bit.
    float t0 = 0.0F, t1 = 0.0F, t2 = 0.0F, t3 = 0.0F;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    const unsigned lane   = threadIdx.x & 31u;
    const unsigned a_base = lane & ~3u;
    const unsigned b_base = (lane & 3u) << 3;
    const unsigned sfa_lo = __shfl_sync(0xFFFFFFFFu, sfa, static_cast<int>(a_base));
    const unsigned sfa_hi = __shfl_sync(0xFFFFFFFFu, sfa, static_cast<int>(a_base + 1u));
    const unsigned sfb_0  = __shfl_sync(0xFFFFFFFFu, sfb, static_cast<int>(b_base));
    const unsigned sfb_1  = __shfl_sync(0xFFFFFFFFu, sfb, static_cast<int>(b_base + 4u));
    const float sa0       = ue8m0_byte_to_float(sfa_lo >> (ByteA * 8u));
    const float sa1       = ue8m0_byte_to_float(sfa_hi >> (ByteA * 8u));
    const float sb0       = ue8m0_byte_to_float(sfb_0 >> (ByteB * 8u));
    const float sb1       = ue8m0_byte_to_float(sfb_1 >> (ByteB * 8u));
    c0                    = fmaf(t0, sa0 * sb0, c0);
    c1                    = fmaf(t1, sa0 * sb1, c1);
    c2                    = fmaf(t2, sa1 * sb0, c2);
    c3                    = fmaf(t3, sa1 * sb1, c3);
#endif
}

// Block-scaled E4M3 with sfa and sfb in byte 0, applied to every row of A and column of B.
__device__ __forceinline__ void mma_fp8_e4m3_scaled(float& c0, float& c1, float& c2, float& c3,
                                                    unsigned a0, unsigned a1, unsigned a2,
                                                    unsigned a3, unsigned b0, unsigned b1,
                                                    unsigned sfa, unsigned sfb) {
    mma_fp8_e4m3_block_scaled<0, 0>(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, sfa, sfb);
}

// On GB10 (sm_121a) and datacenter Blackwell (sm_100a / sm_103a), plain m16n8k32 FP8 MMA runs at
// full rate with FP32 accumulation without block-scale UE8M0 operands. On RTX 5090 (sm_120a),
// block-scaled FP8 with UE8M0 0x7f (1.0) avoids the plain form's half-rate FP32 accumulation.
__device__ __forceinline__ void mma_fp8_e4m3(float& c0, float& c1, float& c2, float& c3,
                                             unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                             unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1210 || __CUDA_ARCH__ == 1000 || __CUDA_ARCH__ == 1030)
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    mma_fp8_e4m3_scaled(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, 0x7Fu, 0x7Fu);
#endif
}

__device__ __forceinline__ void mma_tf32_bits(float& c0, float& c1, float& c2, float& c3,
                                              unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                              unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_tf32(float& c0, float& c1, float& c2, float& c3, float a0,
                                         float a1, float a2, float a3, float b0, float b1) {
    mma_tf32_bits(c0, c1, c2, c3, __float_as_uint(a0), __float_as_uint(a1), __float_as_uint(a2),
                  __float_as_uint(a3), __float_as_uint(b0), __float_as_uint(b1));
}

__device__ __forceinline__ void mma_nvfp4_e4m3(float& c0, float& c1, float& c2, float& c3,
                                               unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                               unsigned b0, unsigned b1, unsigned sfa,
                                               unsigned sfb) {
#if INFERNIX_HAS_WARP_BLOCK_SCALED_MMA
    constexpr unsigned short kScaleBlockId  = 0;
    constexpr unsigned short kScaleThreadId = 0;
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
                 "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, "
                 "{%4,%5,%6,%7}, "
                 "{%8,%9}, "
                 "{%0,%1,%2,%3}, "
                 "{%10}, "
                 "{%11,%12}, "
                 "{%13}, "
                 "{%14,%15};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa),
                   "h"(kScaleBlockId), "h"(kScaleThreadId), "r"(sfb), "h"(kScaleBlockId),
                   "h"(kScaleThreadId));
#else
    (void)c0; (void)c1; (void)c2; (void)c3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
    __trap();
#endif
}

} // namespace infernix::ops
