// Generic row-scaled FP8 linear fallback:
// - Aligned prefill (N % 128 == 0, K % 128 == 0, T >= 17, BF16 output, BF16 scales):
//   Blackwell TMA+MMA Tensor Core kernels (A8 E4M3xE4M3 when AllowA8, A16 BF16 otherwise).
// - Skinny decode / verify (T <= 8): streaming ld.global.cg GEMV with 4 accumulator chains.
// - Unaligned / small / FP32-output prefill: tiled A16 fallback.

#include "ops/linear/fp8/fp8_generic.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/math.cuh"
#include "ops/common/warp.cuh"
#include "ops/linear/fp8/fp8_a8_plan.h"
#include "ops/linear/fp8/fp8_a16_codec.cuh"
#include "ops/linear/fp8/fp8_launch.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdint>
#ifdef INFERNIX_HAS_CUBLASLT
#include <cublasLt.h>
#include <mutex>
#include <unordered_map>
#endif
#include <stdexcept>
#include <type_traits>

namespace infernix::ops::detail {
namespace {

using GenTma32x64  = Fp8A8TmaMmaSchedule<32, 64, 128, 1, 2, 3, 2>;
using GenTma64x128 = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 3, 1>;
using GenMidBulk =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 3, 1>, kGb10SplitWaveCtas, 4, 8>;
using GenBulkG8 =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 3, 1, Fp8MmaRaster::Grouped, 8>,
                           kGb10SplitWaveCtas, 4, 8>;
using GenA16Tma16x32  = Fp8A16TmaMmaSchedule<16, 32, 1, 2, 4, 2, 128>;
using GenA16Tma16x64  = Fp8A16TmaMmaSchedule<16, 64, 1, 4, 4, 2, 128>;
using GenA16Tma16x128 = Fp8A16TmaMmaSchedule<16, 128, 1, 4, 3, 1, 128>;
using GenB300MidBulk =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 3, 1>, 148, 4, 8>;
using GenB300BulkG8 =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 3, 1, Fp8MmaRaster::Grouped, 8>,
                           148, 4, 8>;

bool eligible_for_tma(QType qtype, std::int32_t n, std::int32_t k, std::int32_t t,
                      DType out_dtype) noexcept {
    return qtype == QType::FP8_E4M3FN_ROW_BF16 && out_dtype == DType::BF16 && t >= 17 &&
           n >= 128 && (n % 128 == 0) && k >= 128 && (k % 128 == 0);
}

std::size_t generic_partial_bytes(std::int32_t max_tokens) noexcept {
    if (max_tokens <= 192) return 0;
    if (current_device_sm_count() > 64) {
        return std::max(GenB300MidBulk::kPartialBytes, GenB300BulkG8::kPartialBytes);
    }
    return std::max(GenMidBulk::kPartialBytes, GenBulkG8::kPartialBytes);
}

// Dynamic-K per-token E4M3 activation quantization (any K % 128 == 0).

// Exact single-pass 704-thread (22 warps) uint4 FP8 dynamic quantization for K=5632 (704 * 8 = 5632).
__global__ __launch_bounds__(704, 2) void fp8_a8_quantize_d5632_kernel(
    const __nv_bfloat16* __restrict__ input, std::uint8_t* __restrict__ codes,
    float* __restrict__ scales) {
    constexpr int kK     = 5632;
    constexpr int kWarps = 22;
    __shared__ float warp_maxima[kWarps];
    __shared__ float token_scale;

    pdl::enter();
    const int token = static_cast<int>(blockIdx.x);
    const int tid   = static_cast<int>(threadIdx.x);
    const int lane  = tid & 31;
    const int warp  = tid >> 5;

    const auto* in_v  = reinterpret_cast<const uint4*>(input + static_cast<std::int64_t>(token) * kK);
    auto* out_v       = reinterpret_cast<uint2*>(codes + static_cast<std::int64_t>(token) * kK);
    const uint4 words = __ldg(in_v + tid);
    const std::uint32_t pairs[4]{words.x, words.y, words.z, words.w};
    float2 fv[4];
    float maximum = 0.0F;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        fv[i]   = bf16x2_bits_to_float2(pairs[i]);
        maximum = fmaxf(maximum, fmaxf(fabsf(fv[i].x), fabsf(fv[i].y)));
    }
    maximum = warp_max(maximum);
    if (lane == 0) warp_maxima[warp] = maximum;
    __syncthreads();
    if (warp == 0) {
        maximum = lane < kWarps ? warp_maxima[lane] : 0.0F;
        maximum = warp_max(maximum);
        if (lane == 0) token_scale = maximum > 0.0F ? maximum / 448.0F : 0.0F;
    }
    __syncthreads();

    const float scale   = token_scale;
    const float inverse = scale > 0.0F ? 1.0F / scale : 0.0F;
    std::uint16_t out[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[i] = __nv_cvt_float2_to_fp8x2(make_float2(fv[i].x * inverse, fv[i].y * inverse),
                                          __NV_SATFINITE, __NV_E4M3);
    }
    out_v[tid] = make_uint2(
        static_cast<std::uint32_t>(out[0]) | (static_cast<std::uint32_t>(out[1]) << 16),
        static_cast<std::uint32_t>(out[2]) | (static_cast<std::uint32_t>(out[3]) << 16));
    if (tid == 0) scales[token] = scale;
}

// Single-pass 512-thread uint4 dynamic FP8 row quantizer for K % 8 == 0 && K <= 8192.
// Holds up to 2 uint4 vectors/thread (16 BF16 elements) in registers -> zero second read of x.
__global__ void __launch_bounds__(512)
fp8_a8_quantize_vec_kernel(const __nv_bfloat16* __restrict__ x, std::uint8_t* __restrict__ codes,
                           float* __restrict__ scales, std::int32_t K) {
    pdl::enter();
    const std::int32_t t      = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t tid    = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t n_u4   = K >> 3;
    const uint4* src          = reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(t) * K);
    uint2* dst                = reinterpret_cast<uint2*>(codes + static_cast<std::int64_t>(t) * K);

    float vals[16];
    float local_max = 0.0F;
    const bool has0 = (tid < n_u4);
    const bool has1 = (tid + 512 < n_u4);
    if (has0) {
        const uint4 raw = src[tid];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(p[j]);
            vals[j * 2 + 0] = f.x; vals[j * 2 + 1] = f.y;
            local_max = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    if (has1) {
        const uint4 raw = src[tid + 512];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(p[j]);
            vals[8 + j * 2 + 0] = f.x; vals[8 + j * 2 + 1] = f.y;
            local_max = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFU, local_max, o));
    }
    __shared__ float s_wmax[16];
    if ((tid & 31) == 0) s_wmax[tid >> 5] = local_max;
    __syncthreads();
    if (tid < 16) {
        float m = s_wmax[tid];
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0x0000FFFFU, m, o));
        }
        s_wmax[tid] = m;
    }
    __syncthreads();
    const float amax      = s_wmax[0];
    const float row_scale = amax > 0.0F ? (amax / 448.0F) : 1.0F;
    const float inv_scale = amax > 0.0F ? (448.0F / amax) : 0.0F;
    if (tid == 0) scales[t] = row_scale;

    auto pack8 = [&](int base_idx) -> uint2 {
        std::uint8_t b[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            __nv_fp8_e4m3 q(vals[base_idx + j] * inv_scale);
            b[j] = *reinterpret_cast<const std::uint8_t*>(&q);
        }
        std::uint32_t w0 = static_cast<std::uint32_t>(b[0]) | (static_cast<std::uint32_t>(b[1]) << 8) |
                           (static_cast<std::uint32_t>(b[2]) << 16) | (static_cast<std::uint32_t>(b[3]) << 24);
        std::uint32_t w1 = static_cast<std::uint32_t>(b[4]) | (static_cast<std::uint32_t>(b[5]) << 8) |
                           (static_cast<std::uint32_t>(b[6]) << 16) | (static_cast<std::uint32_t>(b[7]) << 24);
        return make_uint2(w0, w1);
    };
    if (has0) dst[tid] = pack8(0);
    if (has1) dst[tid + 512] = pack8(8);
}

__global__ __launch_bounds__(256, 2) void fp8_a8_quantize_dynamic_kernel(
    const __nv_bfloat16* __restrict__ input, std::uint8_t* __restrict__ codes,
    float* __restrict__ scales, int k) {
    constexpr int kThreads = 256;
    constexpr int kWarps   = kThreads / 32;
    __shared__ float warp_maxima[kWarps];
    __shared__ float token_scale;

    pdl::enter();
    const int token   = static_cast<int>(blockIdx.x);
    const int tid     = static_cast<int>(threadIdx.x);
    const int lane    = tid & 31;
    const int warp    = tid >> 5;
    const int octets  = k >> 3; // 8 BF16 values = 16 bytes per iteration
    const auto* in_v  = reinterpret_cast<const uint4*>(input + static_cast<std::int64_t>(token) * k);
    auto* out_v       = reinterpret_cast<uint2*>(codes + static_cast<std::int64_t>(token) * k);

    float maximum = 0.0F;
    for (int idx = tid; idx < octets; idx += kThreads) {
        const uint4 words = __ldg(in_v + idx);
        const std::uint32_t pairs[4]{words.x, words.y, words.z, words.w};
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 v = bf16x2_bits_to_float2(pairs[p]);
            maximum        = fmaxf(maximum, fabsf(v.x));
            maximum        = fmaxf(maximum, fabsf(v.y));
        }
    }
    maximum = warp_max(maximum);
    if (lane == 0) { warp_maxima[warp] = maximum; }
    __syncthreads();
    if (warp == 0) {
        maximum = lane < kWarps ? warp_maxima[lane] : 0.0F;
        maximum = warp_max(maximum);
        if (lane == 0) { token_scale = maximum > 0.0F ? maximum / 448.0F : 0.0F; }
    }
    __syncthreads();

    const float scale   = token_scale;
    const float inverse = scale > 0.0F ? 1.0F / scale : 0.0F;
    for (int idx = tid; idx < octets; idx += kThreads) {
        const uint4 words = __ldg(in_v + idx);
        const std::uint32_t pairs[4]{words.x, words.y, words.z, words.w};
        std::uint16_t out[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 v = bf16x2_bits_to_float2(pairs[p]);
            out[p]         = __nv_cvt_float2_to_fp8x2(
                make_float2(v.x * inverse, v.y * inverse), __NV_SATFINITE, __NV_E4M3);
        }
        out_v[idx] =
            make_uint2(static_cast<std::uint32_t>(out[0]) | (static_cast<std::uint32_t>(out[1]) << 16),
                       static_cast<std::uint32_t>(out[2]) | (static_cast<std::uint32_t>(out[3]) << 16));
    }
    if (tid == 0) { scales[token] = scale; }
}

template <class Schedule>
void launch_generic_a8_tma(const Tensor& x, const Weight& w, Tensor& out, Fp8A8Workspace scratch,
                           cudaStream_t stream) {
    launch_fp8_a8_tma_mma<Schedule>(
        fp8_a8_operands(w, scratch, x.ne[1]),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n}, LinearIdentityEpilogue{},
        stream, scratch.partials);
}

template <class Schedule>
void launch_generic_a16_tma(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    launch_fp8_a16_tma_mma<Schedule>(
        fp8_a16_operands(x, w), LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
        LinearIdentityEpilogue{}, stream);
}

template <class ScaleT>
__device__ __forceinline__ float read_scale(const ScaleT* scales, std::int32_t row) {
    if constexpr (std::is_same_v<ScaleT, __nv_bfloat16>) {
        return __bfloat162float(__ldg(scales + row));
    } else {
        return __ldg(scales + row);
    }
}

__device__ __forceinline__ void decode_fp8x4(std::uint32_t word, float2& lo, float2& hi) {
    // Every finite FP8 E4M3 value (3 mantissa bits) is bit-exact in BF16 (7 mantissa bits);
    // CUDA 13.2+ executes cvt.rn.bf16x2.e4m3x2 in 1 instruction on sm_103a/sm_120a.
    const unsigned b0 = fp8_e4m3x2_to_bf16x2_bits(word & 0xFFFFU);
    const unsigned b1 = fp8_e4m3x2_to_bf16x2_bits(word >> 16);
    lo                = bf16x2_bits_to_float2(b0);
    hi                = bf16x2_bits_to_float2(b1);
}

__device__ __forceinline__ uint4 load_cg_u4(const uint4* ptr) {
    uint4 r;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr));
    return r;
}


template <int Warps, int kR, class ScaleT, class OutT>
__global__ void __launch_bounds__(Warps * 32)
    fp8_generic_gemv_t1_nr_kernel(const __nv_bfloat16* __restrict__ x,
                                  const std::uint8_t* __restrict__ codes,
                                  const ScaleT* __restrict__ scales, OutT* __restrict__ out,
                                  std::int32_t N, std::int32_t K) {
    const std::int32_t lane   = static_cast<std::int32_t>(threadIdx.x & 31);
    const std::int32_t warp   = static_cast<std::int32_t>(threadIdx.x >> 5);
    const std::int32_t row0   = (static_cast<std::int32_t>(blockIdx.x) * Warps + warp) * kR;
    if (row0 >= N) return;
    const std::int32_t chunks = K >> 4;
    const uint4* x_u4         = reinterpret_cast<const uint4*>(x);
    float acc[kR]             = {};
    const std::uint8_t* rptrs[kR];
#pragma unroll
    for (int r = 0; r < kR; ++r) {
        rptrs[r] = codes + static_cast<std::int64_t>(min(row0 + r, N - 1)) * K;
    }

    pdl::enter_streaming();
    for (std::int32_t chunk = lane; chunk < chunks; chunk += 32) {
        const uint4 x_lo            = __ldg(x_u4 + chunk * 2 + 0);
        const uint4 x_hi            = __ldg(x_u4 + chunk * 2 + 1);
        const __nv_bfloat162* xv_lo = reinterpret_cast<const __nv_bfloat162*>(&x_lo);
        const __nv_bfloat162* xv_hi = reinterpret_cast<const __nv_bfloat162*>(&x_hi);
        const float2 b0 = __bfloat1622float2(xv_lo[0]), b1 = __bfloat1622float2(xv_lo[1]);
        const float2 b2 = __bfloat1622float2(xv_lo[2]), b3 = __bfloat1622float2(xv_lo[3]);
        const float2 b4 = __bfloat1622float2(xv_hi[0]), b5 = __bfloat1622float2(xv_hi[1]);
        const float2 b6 = __bfloat1622float2(xv_hi[2]), b7 = __bfloat1622float2(xv_hi[3]);
        uint4 w[kR];
#pragma unroll
        for (int r = 0; r < kR; ++r) {
            w[r] = load_cg_u4(reinterpret_cast<const uint4*>(rptrs[r]) + chunk);
        }
#pragma unroll
        for (int r = 0; r < kR; ++r) {
            const std::uint32_t* wv = reinterpret_cast<const std::uint32_t*>(&w[r]);
            float2 a0, a1, a2, a3, a4, a5, a6, a7;
            decode_fp8x4(wv[0], a0, a1);
            decode_fp8x4(wv[1], a2, a3);
            decode_fp8x4(wv[2], a4, a5);
            decode_fp8x4(wv[3], a6, a7);
            float v = acc[r];
            v = fmaf(a0.x, b0.x, fmaf(a0.y, b0.y, v));
            v = fmaf(a1.x, b1.x, fmaf(a1.y, b1.y, v));
            v = fmaf(a2.x, b2.x, fmaf(a2.y, b2.y, v));
            v = fmaf(a3.x, b3.x, fmaf(a3.y, b3.y, v));
            v = fmaf(a4.x, b4.x, fmaf(a4.y, b4.y, v));
            v = fmaf(a5.x, b5.x, fmaf(a5.y, b5.y, v));
            v = fmaf(a6.x, b6.x, fmaf(a6.y, b6.y, v));
            v = fmaf(a7.x, b7.x, fmaf(a7.y, b7.y, v));
            acc[r] = v;
        }
    }
    pdl::trigger_dependents();

#pragma unroll
    for (int r = 0; r < kR; ++r) {
        const std::int32_t row = row0 + r;
        const float v          = warp_reduce_sum(acc[r]);
        if (lane == 0 && row < N) {
            const float val = v * read_scale(scales, row);
            if constexpr (std::is_same_v<OutT, float>) {
                out[row] = val;
            } else {
                out[row] = __float2bfloat16_rn(val);
            }
        }
    }
}

// High-bandwidth skinny GEMV (T <= 8): streams 16 E4M3 codes/lane per step via ld.global.cg,
// decodes each FP8 weight ONCE via 1-cycle Blackwell cvt.rn.bf16x2.e4m3x2, and reuses the decoded
// weights across all `Tokens` columns with zero register spills.
template <int Tokens, int Warps, int RowsPerWarp, class ScaleT, class OutT>
__global__ void __launch_bounds__(Warps * 32)
    fp8_generic_gemv_kernel(const __nv_bfloat16* __restrict__ x,
                            const std::uint8_t* __restrict__ codes,
                            const ScaleT* __restrict__ scales, OutT* __restrict__ out,
                            std::int32_t N, std::int32_t K) {
    const std::int32_t lane   = static_cast<std::int32_t>(threadIdx.x & 31);
    const std::int32_t warp   = static_cast<std::int32_t>(threadIdx.x >> 5);
    const std::int32_t chunks = K >> 4;
    const std::int32_t first  = (static_cast<std::int32_t>(blockIdx.x) * Warps + warp) * RowsPerWarp;
    constexpr bool kDualAcc   = (Tokens <= 4);
    float s0[RowsPerWarp][Tokens] = {};
    float s1[RowsPerWarp][kDualAcc ? Tokens : 1] = {};
    const uint4* rows[RowsPerWarp];
#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        const std::int32_t row = min(first + r, N - 1);
        rows[r] = reinterpret_cast<const uint4*>(codes + static_cast<std::int64_t>(row) * K);
    }

    pdl::enter_streaming();
    for (std::int32_t chunk = lane; chunk < chunks; chunk += 32) {
        uint4 w[RowsPerWarp];
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) { w[r] = load_cg_u4(rows[r] + chunk); }

        if constexpr (RowsPerWarp == 1) {
            // Hoist weight decode ONCE outside the token loop (4x-8x less decode work).
            const std::uint32_t* wv = reinterpret_cast<const std::uint32_t*>(&w[0]);
            float2 a0, a1, a2, a3, a4, a5, a6, a7;
            decode_fp8x4(wv[0], a0, a1);
            decode_fp8x4(wv[1], a2, a3);
            decode_fp8x4(wv[2], a4, a5);
            decode_fp8x4(wv[3], a6, a7);
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const uint4* x_row = reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(t) * K);
                const uint4 x_lo   = __ldg(x_row + chunk * 2 + 0);
                const uint4 x_hi   = __ldg(x_row + chunk * 2 + 1);
                const __nv_bfloat162* xv_lo = reinterpret_cast<const __nv_bfloat162*>(&x_lo);
                const __nv_bfloat162* xv_hi = reinterpret_cast<const __nv_bfloat162*>(&x_hi);
                const float2 b0 = __bfloat1622float2(xv_lo[0]);
                const float2 b1 = __bfloat1622float2(xv_lo[1]);
                const float2 b2 = __bfloat1622float2(xv_lo[2]);
                const float2 b3 = __bfloat1622float2(xv_lo[3]);
                const float2 b4 = __bfloat1622float2(xv_hi[0]);
                const float2 b5 = __bfloat1622float2(xv_hi[1]);
                const float2 b6 = __bfloat1622float2(xv_hi[2]);
                const float2 b7 = __bfloat1622float2(xv_hi[3]);
                if constexpr (kDualAcc) {
                    float v0 = s0[0][t];
                    float v1 = s1[0][t];
                    v0 = fmaf(a0.x, b0.x, fmaf(a2.x, b2.x, fmaf(a4.x, b4.x, fmaf(a6.x, b6.x, v0))));
                    v1 = fmaf(a0.y, b0.y, fmaf(a2.y, b2.y, fmaf(a4.y, b4.y, fmaf(a6.y, b6.y, v1))));
                    v0 = fmaf(a1.x, b1.x, fmaf(a3.x, b3.x, fmaf(a5.x, b5.x, fmaf(a7.x, b7.x, v0))));
                    v1 = fmaf(a1.y, b1.y, fmaf(a3.y, b3.y, fmaf(a5.y, b5.y, fmaf(a7.y, b7.y, v1))));
                    s0[0][t] = v0;
                    s1[0][t] = v1;
                } else {
                    float v0 = s0[0][t];
                    v0 = fmaf(a0.x, b0.x, fmaf(a0.y, b0.y, v0));
                    v0 = fmaf(a1.x, b1.x, fmaf(a1.y, b1.y, v0));
                    v0 = fmaf(a2.x, b2.x, fmaf(a2.y, b2.y, v0));
                    v0 = fmaf(a3.x, b3.x, fmaf(a3.y, b3.y, v0));
                    v0 = fmaf(a4.x, b4.x, fmaf(a4.y, b4.y, v0));
                    v0 = fmaf(a5.x, b5.x, fmaf(a5.y, b5.y, v0));
                    v0 = fmaf(a6.x, b6.x, fmaf(a6.y, b6.y, v0));
                    v0 = fmaf(a7.x, b7.x, fmaf(a7.y, b7.y, v0));
                    s0[0][t] = v0;
                }
            }
        } else {
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
                const std::uint32_t* wv = reinterpret_cast<const std::uint32_t*>(&w[r]);
                float2 a0, a1, a2, a3, a4, a5, a6, a7;
                decode_fp8x4(wv[0], a0, a1);
                decode_fp8x4(wv[1], a2, a3);
                decode_fp8x4(wv[2], a4, a5);
                decode_fp8x4(wv[3], a6, a7);
#pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    const uint4* x_row = reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(t) * K);
                    const uint4 x_lo   = __ldg(x_row + chunk * 2 + 0);
                    const uint4 x_hi   = __ldg(x_row + chunk * 2 + 1);
                    const __nv_bfloat162* xv_lo = reinterpret_cast<const __nv_bfloat162*>(&x_lo);
                    const __nv_bfloat162* xv_hi = reinterpret_cast<const __nv_bfloat162*>(&x_hi);
                    const float2 b0 = __bfloat1622float2(xv_lo[0]);
                    const float2 b1 = __bfloat1622float2(xv_lo[1]);
                    const float2 b2 = __bfloat1622float2(xv_lo[2]);
                    const float2 b3 = __bfloat1622float2(xv_lo[3]);
                    const float2 b4 = __bfloat1622float2(xv_hi[0]);
                    const float2 b5 = __bfloat1622float2(xv_hi[1]);
                    const float2 b6 = __bfloat1622float2(xv_hi[2]);
                    const float2 b7 = __bfloat1622float2(xv_hi[3]);
                    if constexpr (kDualAcc) {
                        float v0 = s0[r][t];
                        float v1 = s1[r][t];
                        v0 = fmaf(a0.x, b0.x, fmaf(a2.x, b2.x, fmaf(a4.x, b4.x, fmaf(a6.x, b6.x, v0))));
                        v1 = fmaf(a0.y, b0.y, fmaf(a2.y, b2.y, fmaf(a4.y, b4.y, fmaf(a6.y, b6.y, v1))));
                        v0 = fmaf(a1.x, b1.x, fmaf(a3.x, b3.x, fmaf(a5.x, b5.x, fmaf(a7.x, b7.x, v0))));
                        v1 = fmaf(a1.y, b1.y, fmaf(a3.y, b3.y, fmaf(a5.y, b5.y, fmaf(a7.y, b7.y, v1))));
                        s0[r][t] = v0;
                        s1[r][t] = v1;
                    } else {
                        float v0 = s0[r][t];
                        v0 = fmaf(a0.x, b0.x, fmaf(a0.y, b0.y, v0));
                        v0 = fmaf(a1.x, b1.x, fmaf(a1.y, b1.y, v0));
                        v0 = fmaf(a2.x, b2.x, fmaf(a2.y, b2.y, v0));
                        v0 = fmaf(a3.x, b3.x, fmaf(a3.y, b3.y, v0));
                        v0 = fmaf(a4.x, b4.x, fmaf(a4.y, b4.y, v0));
                        v0 = fmaf(a5.x, b5.x, fmaf(a5.y, b5.y, v0));
                        v0 = fmaf(a6.x, b6.x, fmaf(a6.y, b6.y, v0));
                        v0 = fmaf(a7.x, b7.x, fmaf(a7.y, b7.y, v0));
                        s0[r][t] = v0;
                    }
                }
            }
        }
    }
    pdl::trigger_dependents();

#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        const std::int32_t row = first + r;
        const float s          = row < N ? read_scale(scales, row) : 0.0F;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            float v = kDualAcc ? (s0[r][t] + s1[r][t]) : s0[r][t];
            v       = warp_reduce_sum(v);
            if (lane == 0 && row < N) {
                const float val = v * s;
                if constexpr (std::is_same_v<OutT, float>) {
                    out[static_cast<std::int64_t>(t) * N + row] = val;
                } else {
                    out[static_cast<std::int64_t>(t) * N + row] = __float2bfloat16_rn(val);
                }
            }
        }
    }
}

// Tiled A16 fallback for unaligned, small, T=9..16, or FP32-output prefill shapes.
template <int Warps, int RowsPerWarp, class ScaleT, class OutT>
__global__ void __launch_bounds__(Warps * 32)
    fp8_generic_tiled_kernel(const __nv_bfloat16* x, const std::uint8_t* __restrict__ codes,
                             const ScaleT* __restrict__ scales, OutT* __restrict__ out,
                             std::int32_t N, std::int32_t K, std::int32_t T) {
    constexpr int kTileT      = 8;
    const std::int32_t lane   = static_cast<std::int32_t>(threadIdx.x & 31);
    const std::int32_t warp   = static_cast<std::int32_t>(threadIdx.x >> 5);
    const std::int32_t chunks = K >> 4;
    const std::int32_t first  = (static_cast<std::int32_t>(blockIdx.x) * Warps + warp) * RowsPerWarp;
    const std::int32_t t0     = static_cast<std::int32_t>(blockIdx.y) * kTileT;
    float sums[RowsPerWarp][kTileT] = {};
    const uint4* rows[RowsPerWarp];
#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        const std::int32_t row = min(first + r, N - 1);
        rows[r] = reinterpret_cast<const uint4*>(codes + static_cast<std::int64_t>(row) * K);
    }

    for (std::int32_t chunk = lane; chunk < chunks; chunk += 32) {
        uint4 w[RowsPerWarp];
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) { w[r] = load_cg_u4(rows[r] + chunk); }
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const std::uint32_t* wv = reinterpret_cast<const std::uint32_t*>(&w[r]);
            float2 a0, a1, a2, a3, a4, a5, a6, a7;
            decode_fp8x4(wv[0], a0, a1);
            decode_fp8x4(wv[1], a2, a3);
            decode_fp8x4(wv[2], a4, a5);
            decode_fp8x4(wv[3], a6, a7);
#pragma unroll
            for (int dt = 0; dt < kTileT; ++dt) {
                const std::int32_t t = t0 + dt;
                if (t >= T) break;
                const uint4* x_row = reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(t) * K);
                const uint4 x_lo   = __ldg(x_row + chunk * 2 + 0);
                const uint4 x_hi   = __ldg(x_row + chunk * 2 + 1);
                const __nv_bfloat162* xv_lo = reinterpret_cast<const __nv_bfloat162*>(&x_lo);
                const __nv_bfloat162* xv_hi = reinterpret_cast<const __nv_bfloat162*>(&x_hi);
                const float2 b0 = __bfloat1622float2(xv_lo[0]), b1 = __bfloat1622float2(xv_lo[1]);
                const float2 b2 = __bfloat1622float2(xv_lo[2]), b3 = __bfloat1622float2(xv_lo[3]);
                const float2 b4 = __bfloat1622float2(xv_hi[0]), b5 = __bfloat1622float2(xv_hi[1]);
                const float2 b6 = __bfloat1622float2(xv_hi[2]), b7 = __bfloat1622float2(xv_hi[3]);
                float acc       = sums[r][dt];
                acc             = fmaf(a0.x, b0.x, fmaf(a0.y, b0.y, acc));
                acc             = fmaf(a1.x, b1.x, fmaf(a1.y, b1.y, acc));
                acc             = fmaf(a2.x, b2.x, fmaf(a2.y, b2.y, acc));
                acc             = fmaf(a3.x, b3.x, fmaf(a3.y, b3.y, acc));
                acc             = fmaf(a4.x, b4.x, fmaf(a4.y, b4.y, acc));
                acc             = fmaf(a5.x, b5.x, fmaf(a5.y, b5.y, acc));
                acc             = fmaf(a6.x, b6.x, fmaf(a6.y, b6.y, acc));
                acc             = fmaf(a7.x, b7.x, fmaf(a7.y, b7.y, acc));
                sums[r][dt]     = acc;
            }
        }
    }

#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        const std::int32_t row = first + r;
        const float s          = row < N ? read_scale(scales, row) : 0.0F;
#pragma unroll
        for (int dt = 0; dt < kTileT; ++dt) {
            const std::int32_t t = t0 + dt;
            if (t >= T) break;
            float v = warp_reduce_sum(sums[r][dt]);
            if (lane == 0 && row < N) {
                const float val = v * s;
                if constexpr (std::is_same_v<OutT, float>) {
                    out[static_cast<std::int64_t>(t) * N + row] = val;
                } else {
                    out[static_cast<std::int64_t>(t) * N + row] = __float2bfloat16_rn(val);
                }
            }
        }
    }
}

template <class ScaleT, class OutT>
void dispatch_typed(const __nv_bfloat16* x, const std::uint8_t* codes, const ScaleT* scales,
                    OutT* out, std::int32_t N, std::int32_t K, std::int32_t T,
                    cudaStream_t stream) {
    const bool large_gpu = current_device_sm_count() > 64;
    if (T == 1) {
        if (large_gpu) {
            constexpr int kW1 = 4;
            constexpr int kR1 = 4;
            const unsigned grid_x = static_cast<unsigned>((N + kW1 * kR1 - 1) / (kW1 * kR1));
            const pdl::LaunchConfig cfg{dim3(grid_x), dim3(kW1 * 32), 0, stream};
            CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                        fp8_generic_gemv_t1_nr_kernel<kW1, kR1, ScaleT, OutT>,
                                        x, codes, scales, out, N, K));
            return;
        }
        constexpr int kWarps       = 8;
        constexpr int kRowsPerWarp = 4;
        const unsigned grid_x =
            static_cast<unsigned>((N + kWarps * kRowsPerWarp - 1) / (kWarps * kRowsPerWarp));
        const pdl::LaunchConfig cfg{dim3(grid_x), dim3(kWarps * 32), 0, stream};
        CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                    fp8_generic_gemv_kernel<1, kWarps, kRowsPerWarp, ScaleT, OutT>,
                                    x, codes, scales, out, N, K));
        return;
    }
    if (T <= 8) {
        if (large_gpu) {
            constexpr int kW = 4;
            constexpr int kR = 1;
            const unsigned grid_x = static_cast<unsigned>((N + kW * kR - 1) / (kW * kR));
            const pdl::LaunchConfig cfg{dim3(grid_x), dim3(kW * 32), 0, stream};
            switch (T) {
            case 2:
                CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                            fp8_generic_gemv_kernel<2, kW, kR, ScaleT, OutT>,
                                            x, codes, scales, out, N, K));
                return;
            case 3:
                CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                            fp8_generic_gemv_kernel<3, kW, kR, ScaleT, OutT>,
                                            x, codes, scales, out, N, K));
                return;
            case 4:
                CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                            fp8_generic_gemv_kernel<4, kW, kR, ScaleT, OutT>,
                                            x, codes, scales, out, N, K));
                return;
            case 5:
                CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                            fp8_generic_gemv_kernel<5, kW, kR, ScaleT, OutT>,
                                            x, codes, scales, out, N, K));
                return;
            case 6:
                CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                            fp8_generic_gemv_kernel<6, kW, kR, ScaleT, OutT>,
                                            x, codes, scales, out, N, K));
                return;
            case 7:
                CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                            fp8_generic_gemv_kernel<7, kW, kR, ScaleT, OutT>,
                                            x, codes, scales, out, N, K));
                return;
            default:
                CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                            fp8_generic_gemv_kernel<8, kW, kR, ScaleT, OutT>,
                                            x, codes, scales, out, N, K));
                return;
            }
        }
        constexpr int kWarps       = 8;
        constexpr int kRowsPerWarp = 2;
        const unsigned grid_x =
            static_cast<unsigned>((N + kWarps * kRowsPerWarp - 1) / (kWarps * kRowsPerWarp));
        const pdl::LaunchConfig cfg{dim3(grid_x), dim3(kWarps * 32), 0, stream};
        switch (T) {
        case 2:
            CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                        fp8_generic_gemv_kernel<2, kWarps, kRowsPerWarp, ScaleT, OutT>,
                                        x, codes, scales, out, N, K));
            return;
        case 3:
            CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                        fp8_generic_gemv_kernel<3, kWarps, kRowsPerWarp, ScaleT, OutT>,
                                        x, codes, scales, out, N, K));
            return;
        case 4:
            CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                        fp8_generic_gemv_kernel<4, kWarps, kRowsPerWarp, ScaleT, OutT>,
                                        x, codes, scales, out, N, K));
            return;
        case 5:
            CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                        fp8_generic_gemv_kernel<5, kWarps, kRowsPerWarp, ScaleT, OutT>,
                                        x, codes, scales, out, N, K));
            return;
        case 6:
            CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                        fp8_generic_gemv_kernel<6, kWarps, kRowsPerWarp, ScaleT, OutT>,
                                        x, codes, scales, out, N, K));
            return;
        case 7:
            CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                        fp8_generic_gemv_kernel<7, kWarps, kRowsPerWarp, ScaleT, OutT>,
                                        x, codes, scales, out, N, K));
            return;
        default:
            CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                        fp8_generic_gemv_kernel<8, kWarps, kRowsPerWarp, ScaleT, OutT>,
                                        x, codes, scales, out, N, K));
            return;
        }
    }
    const unsigned grid_y = static_cast<unsigned>((T + 7) / 8);
    if (large_gpu && N <= 512) {
        constexpr int kWt = 2;
        constexpr int kRt = 1;
        const unsigned grid_x = static_cast<unsigned>((N + kWt * kRt - 1) / (kWt * kRt));
        const pdl::LaunchConfig cfg{dim3(grid_x, grid_y), dim3(kWt * 32), 0, stream};
        CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                    fp8_generic_tiled_kernel<kWt, kRt, ScaleT, OutT>,
                                    x, codes, scales, out, N, K, T));
        return;
    }
    constexpr int kWarps       = 8;
    constexpr int kRowsPerWarp = 2;
    const unsigned grid_x =
        static_cast<unsigned>((N + kWarps * kRowsPerWarp - 1) / (kWarps * kRowsPerWarp));
    const pdl::LaunchConfig cfg{dim3(grid_x, grid_y), dim3(kWarps * 32), 0, stream};
    CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, cfg,
                                fp8_generic_tiled_kernel<kWarps, kRowsPerWarp, ScaleT, OutT>,
                                x, codes, scales, out, N, K, T));
}


#ifdef INFERNIX_HAS_CUBLASLT
template <typename ScaleT>
__global__ void fp8_rowwise_scale_bf16_kernel(const __nv_bfloat16* __restrict__ src,
                                              __nv_bfloat16* __restrict__ dst,
                                              const ScaleT* __restrict__ w_scales,
                                              const float* __restrict__ x_scales,
                                              std::int32_t N, std::int32_t T) {
    const std::int32_t t  = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t n0 = (static_cast<std::int32_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
    if (t >= T || n0 >= N) return;
    const float sx = x_scales[t];
    const __nv_bfloat16* sptr = src + static_cast<std::int64_t>(t) * N + n0;
    __nv_bfloat16* ptr        = dst + static_cast<std::int64_t>(t) * N + n0;
    if (n0 + 8 <= N) {
        uint4 raw = *reinterpret_cast<const uint4*>(sptr);
        __nv_bfloat162* v2 = reinterpret_cast<__nv_bfloat162*>(&raw);
        if constexpr (std::is_same_v<ScaleT, __nv_bfloat16>) {
            uint4 sw_raw = *reinterpret_cast<const uint4*>(w_scales + n0);
            const __nv_bfloat162* sw2 = reinterpret_cast<const __nv_bfloat162*>(&sw_raw);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 a = __bfloat1622float2(v2[i]);
                const float2 w = __bfloat1622float2(sw2[i]);
                v2[i] = __floats2bfloat162_rn(a.x * (w.x * sx), a.y * (w.y * sx));
            }
        } else {
            const float4 sw0 = *reinterpret_cast<const float4*>(w_scales + n0);
            const float4 sw1 = *reinterpret_cast<const float4*>(w_scales + n0 + 4);
            const float sw[8] = {sw0.x, sw0.y, sw0.z, sw0.w, sw1.x, sw1.y, sw1.z, sw1.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 a = __bfloat1622float2(v2[i]);
                v2[i] = __floats2bfloat162_rn(a.x * (sw[2 * i] * sx), a.y * (sw[2 * i + 1] * sx));
            }
        }
        *reinterpret_cast<uint4*>(ptr) = raw;
    } else {
        for (std::int32_t n = n0; n < N; ++n) {
            const float sw = std::is_same_v<ScaleT, __nv_bfloat16>
                                 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(w_scales)[n])
                                 : reinterpret_cast<const float*>(w_scales)[n];
            ptr[n - n0] = __float2bfloat16_rn(__bfloat162float(sptr[n - n0]) * (sw * sx));
        }
    }
}

struct CublasLtFp8State {
    cublasLtHandle_t handle = nullptr;
    void* ws                = nullptr;
    std::size_t ws_bytes    = 32ULL * 1024ULL * 1024ULL;
    std::mutex mu;
    struct Key {
        std::int32_t n, k, m;
        bool operator==(const Key& o) const noexcept { return n == o.n && k == o.k && m == o.m; }
    };
    struct KeyHash {
        std::size_t operator()(const Key& x) const noexcept {
            return (static_cast<std::size_t>(x.n) * 1315423911ULL) ^
                   (static_cast<std::size_t>(x.k) * 2654435761ULL) ^
                   static_cast<std::size_t>(x.m);
        }
    };
    struct CachedAlgo {
        bool valid = false;
        cublasLtMatmulAlgo_t algo{};
    };
    std::unordered_map<Key, CachedAlgo, KeyHash> algos;
    static CublasLtFp8State& get() { static CublasLtFp8State inst; return inst; }
    bool ensure_init() {
        if (handle != nullptr) return true;
        if (cublasLtCreate(&handle) != CUBLAS_STATUS_SUCCESS) { handle = nullptr; return false; }
        if (cudaMalloc(&ws, ws_bytes) != cudaSuccess) { ws = nullptr; ws_bytes = 0; }
        return true;
    }
};

bool try_cublaslt_fp8_a8_bf16(const std::uint8_t* x_q, const float* x_scales,
                              const Weight& weight, __nv_bfloat16* out_gemm,
                              __nv_bfloat16* out_dst, std::int32_t N, std::int32_t K,
                              std::int32_t T_pad, std::int32_t T_valid, cudaStream_t stream) {
    if (T_pad < 16 || (T_pad % 16 != 0) || (N % 16 != 0) || (K % 16 != 0)) return false;
    auto& st = CublasLtFp8State::get();
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                            cap_st != cudaStreamCaptureStatusNone);
    if (st.handle == nullptr && capturing) return false;

    cublasLtMatmulAlgo_t algo{};
    bool ok = false;
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t lA = nullptr, lB = nullptr, lD = nullptr;
    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS)
        return false;
    cublasOperation_t opA = CUBLAS_OP_T, opB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
    cublasLtMatrixLayoutCreate(&lA, CUDA_R_8F_E4M3, K, N, K);
    cublasLtMatrixLayoutCreate(&lB, CUDA_R_8F_E4M3, K, T_pad, K);
    cublasLtMatrixLayoutCreate(&lD, CUDA_R_16BF, N, T_pad, N);
    {
        std::lock_guard<std::mutex> lock(st.mu);
        if (!st.ensure_init()) {
            cublasLtMatrixLayoutDestroy(lA); cublasLtMatrixLayoutDestroy(lB);
            cublasLtMatrixLayoutDestroy(lD); cublasLtMatmulDescDestroy(desc);
            return false;
        }
        auto tune_for = [&](std::int32_t m_pad, cublasLtMatrixLayout_t lb_t, cublasLtMatrixLayout_t ld_t,
                            const void* bx_ptr, void* out_ptr, bool can_time) -> CublasLtFp8State::CachedAlgo {
            cublasLtMatmulPreference_t pref = nullptr;
            cublasLtMatmulPreferenceCreate(&pref);
            const std::size_t tune_ws = can_time && (bx_ptr == nullptr) ? (st.ws_bytes / 2) : st.ws_bytes;
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                 &tune_ws, sizeof(tune_ws));
            cublasLtMatmulHeuristicResult_t res[12];
            int returned = 0;
            const auto hst = cublasLtMatmulAlgoGetHeuristic(st.handle, desc, lA, lb_t, ld_t, ld_t,
                                                            pref, can_time ? 12 : 1, res, &returned);
            cublasLtMatmulPreferenceDestroy(pref);
            CublasLtFp8State::CachedAlgo entry;
            if (hst != CUBLAS_STATUS_SUCCESS || returned <= 0) return entry;
            entry.valid = true;
            entry.algo  = res[0].algo;
            if (!can_time || returned <= 1 || st.ws == nullptr) return entry;
            const void* b_use = bx_ptr;
            void* d_use       = out_ptr;
            void* ws_use      = st.ws;
            std::size_t ws_u  = st.ws_bytes;
            if (b_use == nullptr || d_use == nullptr) {
                const std::size_t need_b = static_cast<std::size_t>(K) * m_pad;
                const std::size_t need_d = static_cast<std::size_t>(N) * m_pad * 2ULL;
                const std::size_t half   = st.ws_bytes / 2;
                if (need_b + need_d + 512 > half) return entry;
                ws_u   = half;
                auto* base = static_cast<std::uint8_t*>(st.ws) + half;
                b_use  = base;
                d_use  = base + ((need_b + 255ULL) & ~255ULL);
            }
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            if (cudaEventCreate(&e0) != cudaSuccess || cudaEventCreate(&e1) != cudaSuccess) {
                if (e0) cudaEventDestroy(e0);
                return entry;
            }
            const float alpha = 1.0F, beta = 0.0F;
            float best_ms = 1e9F;
            for (int i = 0; i < returned; ++i) {
                if (cublasLtMatmul(st.handle, desc, &alpha, weight.qdata, lA, b_use, lb_t, &beta,
                                   nullptr, ld_t, d_use, ld_t, &res[i].algo, ws_use, ws_u,
                                   stream) != CUBLAS_STATUS_SUCCESS) {
                    continue;
                }
                cudaEventRecord(e0, stream);
                for (int r = 0; r < 3; ++r) {
                    (void)cublasLtMatmul(st.handle, desc, &alpha, weight.qdata, lA, b_use, lb_t,
                                         &beta, nullptr, ld_t, d_use, ld_t, &res[i].algo, ws_use,
                                         ws_u, stream);
                }
                cudaEventRecord(e1, stream);
                if (cudaEventSynchronize(e1) == cudaSuccess) {
                    float ms = 1e9F;
                    if (cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess && ms < best_ms) {
                        best_ms    = ms;
                        entry.algo = res[i].algo;
                    }
                }
            }
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
            return entry;
        };

        const CublasLtFp8State::Key key{N, K, T_pad};
        auto it = st.algos.find(key);
        if (it != st.algos.end()) {
            ok = it->second.valid; algo = it->second.algo;
        } else {
            auto entry = tune_for(T_pad, lB, lD, x_q, out_gemm, !capturing && T_pad <= 64);
            ok   = entry.valid;
            algo = entry.algo;
            if (!capturing || entry.valid) {
                st.algos.emplace(key, entry);
            }
            // During non-captured decode warmup (T_pad == 16), pre-tune T_pad == 32 for B=10 K=1 graph!
            if (!capturing && T_pad == 16 && st.algos.find(CublasLtFp8State::Key{N, K, 32}) == st.algos.end()) {
                cublasLtMatrixLayout_t lB32 = nullptr, lD32 = nullptr;
                cublasLtMatrixLayoutCreate(&lB32, CUDA_R_8F_E4M3, K, 32, K);
                cublasLtMatrixLayoutCreate(&lD32, CUDA_R_16BF, N, 32, N);
                auto e32 = tune_for(32, lB32, lD32, nullptr, nullptr, true);
                if (e32.valid) st.algos.emplace(CublasLtFp8State::Key{N, K, 32}, e32);
                cublasLtMatrixLayoutDestroy(lB32);
                cublasLtMatrixLayoutDestroy(lD32);
            }
        }
    }
    if (ok) {
        const float alpha = 1.0F, beta = 0.0F;
        ok = (cublasLtMatmul(st.handle, desc, &alpha, weight.qdata, lA, x_q, lB, &beta,
                             nullptr, lD, out_gemm, lD, &algo, st.ws, st.ws_bytes, stream) == CUBLAS_STATUS_SUCCESS);
    }
    cublasLtMatrixLayoutDestroy(lA); cublasLtMatrixLayoutDestroy(lB);
    cublasLtMatrixLayoutDestroy(lD); cublasLtMatmulDescDestroy(desc);
    if (!ok) return false;
    const unsigned gx = static_cast<unsigned>(((N + 7) / 8 + 255) / 256);
    const dim3 grid(gx, static_cast<unsigned>(T_valid));
    if (weight.qtype == QType::FP8_E4M3FN_ROW_F32) {
        fp8_rowwise_scale_bf16_kernel<float><<<grid, 256, 0, stream>>>(
            out_gemm, out_dst, static_cast<const float*>(weight.scales), x_scales, N, T_valid);
    } else {
        fp8_rowwise_scale_bf16_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(
            out_gemm, out_dst, static_cast<const __nv_bfloat16*>(weight.scales), x_scales, N, T_valid);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
#endif

} // namespace

std::size_t fp8_generic_workspace_capacity_bytes(QType qtype, std::int32_t n, std::int32_t k,
                                                 LinearPolicy policy, std::int32_t min_tokens,
                                                 std::int32_t max_tokens) {
    (void)min_tokens;
    if (!allows_a8(policy)) return 0;
    const bool large_gpu = current_device_sm_count() > 64;
    if (!large_gpu && max_tokens < 17) return 0;
    const bool tma_ok = (qtype == QType::FP8_E4M3FN_ROW_BF16) && n >= 128 && (n % 128 == 0) && k >= 128 && (k % 128 == 0);
    const bool lt_ok  = large_gpu && n >= 32 && (n % 16 == 0) && k >= 128 && (k % 16 == 0);
    if (!tma_ok && !lt_ok) return 0;
    const std::int32_t t_pad = large_gpu ? ((max_tokens + 15) & ~15) : max_tokens;
    const std::size_t pad_out = (large_gpu && (max_tokens % 16) != 0)
                                    ? (static_cast<std::size_t>(t_pad) * static_cast<std::size_t>(n) * 2ULL + 512ULL)
                                    : 0ULL;
    return fp8_a8_workspace_capacity_bytes(t_pad, k, generic_partial_bytes(max_tokens)) + pad_out;
}

void fp8_generic_launch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                        WorkspaceArena* workspace, cudaStream_t stream) {
    if (weight.k % 16 != 0) {
        throw std::invalid_argument("fp8 generic linear: K must be a multiple of 16");
    }
    const std::int32_t N = weight.n;
    const std::int32_t K = weight.k;
    const std::int32_t T = x.ne[1];

#ifdef INFERNIX_HAS_CUBLASLT
    // On datacenter Blackwell (sm_103a, 148+ SMs), cuBLASLt FP8 (tcgen05) runs at 4.1-6.5 TB/s
    // flat across T=1..64 (padded to multiple of 16) and 4,400+ TFLOPS on prefill.
    if (current_device_sm_count() > 64 && allows_a8(policy) && workspace != nullptr &&
        out.dtype == DType::BF16 && N >= 32 && (N % 16 == 0) && K >= 128 && (K % 16 == 0) &&
        (T >= 2 || (T == 1 && N >= 5632 && K >= 2560))) {
        const std::int32_t t_pad = (T + 15) & ~15;
        if (T == t_pad || T <= 64) {
            auto scope = workspace->scope();
            const auto scratch = allocate_fp8_a8_workspace(*workspace, t_pad, K, 0);
            __nv_bfloat16* out_dst  = static_cast<__nv_bfloat16*>(out.data);
            __nv_bfloat16* out_gemm = out_dst;
            Tensor pad_buf;
            if (T < t_pad) {
                pad_buf  = workspace->alloc(DType::BF16, {N, t_pad});
                out_gemm = static_cast<__nv_bfloat16*>(pad_buf.data);
            }
            if (K == 5632) {
                CUDA_CHECK(pdl::launch_consumer(
                    {dim3(static_cast<unsigned>(T)), dim3(704), 0, stream},
                    fp8_a8_quantize_d5632_kernel, static_cast<const __nv_bfloat16*>(x.data),
                    scratch.codes, scratch.scales));
            } else if ((K & 7) == 0 && K <= 8192) {
                CUDA_CHECK(pdl::launch_consumer(
                    {dim3(static_cast<unsigned>(T)), dim3(512), 0, stream},
                    fp8_a8_quantize_vec_kernel, static_cast<const __nv_bfloat16*>(x.data),
                    scratch.codes, scratch.scales, K));
            } else {
                CUDA_CHECK(pdl::launch_consumer(
                    {dim3(static_cast<unsigned>(T)), dim3(256), 0, stream},
                    fp8_a8_quantize_dynamic_kernel, static_cast<const __nv_bfloat16*>(x.data),
                    scratch.codes, scratch.scales, K));
            }
            if (try_cublaslt_fp8_a8_bf16(scratch.codes, scratch.scales, weight, out_gemm, out_dst,
                                         N, K, t_pad, T, stream)) {
                return;
            }
        } else {
            const std::int32_t t_main = T & ~15;
            const std::int32_t t_rem  = T - t_main;
            auto scope = workspace->scope();
            const auto scratch = allocate_fp8_a8_workspace(*workspace, t_main, K, 0);
            if (K == 5632) {
                CUDA_CHECK(pdl::launch_consumer(
                    {dim3(static_cast<unsigned>(t_main)), dim3(704), 0, stream},
                    fp8_a8_quantize_d5632_kernel, static_cast<const __nv_bfloat16*>(x.data),
                    scratch.codes, scratch.scales));
            } else if ((K & 7) == 0 && K <= 8192) {
                CUDA_CHECK(pdl::launch_consumer(
                    {dim3(static_cast<unsigned>(t_main)), dim3(512), 0, stream},
                    fp8_a8_quantize_vec_kernel, static_cast<const __nv_bfloat16*>(x.data),
                    scratch.codes, scratch.scales, K));
            } else {
                CUDA_CHECK(pdl::launch_consumer(
                    {dim3(static_cast<unsigned>(t_main)), dim3(256), 0, stream},
                    fp8_a8_quantize_dynamic_kernel, static_cast<const __nv_bfloat16*>(x.data),
                    scratch.codes, scratch.scales, K));
            }
            if (try_cublaslt_fp8_a8_bf16(scratch.codes, scratch.scales, weight,
                                         static_cast<__nv_bfloat16*>(out.data),
                                         static_cast<__nv_bfloat16*>(out.data),
                                         N, K, t_main, t_main, stream)) {
                if (t_rem > 0) {
                    Tensor x_rem   = x.slice(1, t_main, t_rem);
                    Tensor out_rem = out.slice(1, t_main, t_rem);
                    fp8_generic_launch(x_rem, weight, out_rem, policy, workspace, stream);
                }
                return;
            }
        }
    }
#endif

    if (current_device_sm_count() > 64 && weight.qtype == QType::FP8_E4M3FN_ROW_BF16 &&
        out.dtype == DType::BF16 && T >= 2 && T <= 16 && K >= 128 && (K % 128 == 0) &&
        N >= 32 && (N % 32 == 0) && (T >= 5 || N > 3072)) {
        if (N <= 3072 || (N % 64 != 0)) {
            launch_generic_a16_tma<GenA16Tma16x32>(x, weight, out, stream);
        } else if (N <= 10240 || (N % 128 != 0)) {
            launch_generic_a16_tma<GenA16Tma16x64>(x, weight, out, stream);
        } else {
            launch_generic_a16_tma<GenA16Tma16x128>(x, weight, out, stream);
        }
        return;
    }

    if (eligible_for_tma(weight.qtype, N, K, T, out.dtype)) {
        if (allows_a8(policy) && workspace != nullptr) {
            auto scope         = workspace->scope();
            const auto scratch = allocate_fp8_a8_workspace(*workspace, T, K, generic_partial_bytes(T));
            if (K == 5632) {
                CUDA_CHECK(pdl::launch_consumer(
                    {dim3(static_cast<unsigned>(T)), dim3(704), 0, stream},
                    fp8_a8_quantize_d5632_kernel, static_cast<const __nv_bfloat16*>(x.data),
                    scratch.codes, scratch.scales));
            } else {
                CUDA_CHECK(pdl::launch_consumer(
                    {dim3(static_cast<unsigned>(T)), dim3(256), 0, stream},
                    fp8_a8_quantize_dynamic_kernel, static_cast<const __nv_bfloat16*>(x.data),
                    scratch.codes, scratch.scales, K));
            }
            const bool large_gpu = current_device_sm_count() > 64;
            if (T <= 64) {
                launch_generic_a8_tma<GenTma32x64>(x, weight, out, scratch, stream);
            } else if (T <= 192) {
                launch_generic_a8_tma<GenTma64x128>(x, weight, out, scratch, stream);
            } else if (T <= 1024) {
                if (large_gpu) {
                    launch_generic_a8_tma<GenB300MidBulk>(x, weight, out, scratch, stream);
                } else {
                    launch_generic_a8_tma<GenMidBulk>(x, weight, out, scratch, stream);
                }
            } else {
                if (large_gpu) {
                    launch_generic_a8_tma<GenB300BulkG8>(x, weight, out, scratch, stream);
                } else {
                    launch_generic_a8_tma<GenBulkG8>(x, weight, out, scratch, stream);
                }
            }
            return;
        }
        if (T <= 128) {
            launch_generic_a16_tma<Fp8A16TmaT64R128>(x, weight, out, stream);
        } else {
            launch_generic_a16_tma<Fp8A16TmaT128R128G8>(x, weight, out, stream);
        }
        return;
    }

    const auto* xp    = static_cast<const __nv_bfloat16*>(x.data);
    const auto* codes = static_cast<const std::uint8_t*>(weight.qdata);
    if (weight.qtype == QType::FP8_E4M3FN_ROW_F32) {
        const auto* scales = static_cast<const float*>(weight.scales);
        if (out.dtype == DType::FP32) {
            dispatch_typed(xp, codes, scales, static_cast<float*>(out.data), N, K, T, stream);
        } else {
            dispatch_typed(xp, codes, scales, static_cast<__nv_bfloat16*>(out.data), N, K, T, stream);
        }
    } else {
        const auto* scales = static_cast<const __nv_bfloat16*>(weight.scales);
        if (out.dtype == DType::FP32) {
            dispatch_typed(xp, codes, scales, static_cast<float*>(out.data), N, K, T, stream);
        } else {
            dispatch_typed(xp, codes, scales, static_cast<__nv_bfloat16*>(out.data), N, K, T, stream);
        }
    }
}

} // namespace infernix::ops::detail
