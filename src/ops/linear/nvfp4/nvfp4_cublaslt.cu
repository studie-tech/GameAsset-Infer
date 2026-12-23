#include "ops/linear/nvfp4/nvfp4_cublaslt.h"

#include "core/device.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace infernix::ops::detail {
namespace {

static __device__ __forceinline__ std::int64_t nvfp4_sf_off(int row, int group, int k_tiles) {
    const int m_tile = row >> 7;
    const int ri     = row & 127;
    return static_cast<std::int64_t>(m_tile * k_tiles + (group >> 2)) * 512 +
           (ri & 31) * 16 + (ri >> 5) * 4 + (group & 3);
}

static __device__ __forceinline__ std::uint8_t float_to_e2m1(float v) {
    const std::uint8_t sign = (v < 0.0f) ? 8U : 0U;
    const float a = fabsf(v);
    std::uint8_t mag;
    if      (a < 0.25f) mag = 0U;
    else if (a < 0.75f) mag = 1U;
    else if (a < 1.25f) mag = 2U;
    else if (a < 1.75f) mag = 3U;
    else if (a < 2.50f) mag = 4U;
    else if (a < 3.50f) mag = 5U;
    else if (a < 5.00f) mag = 6U;
    else                mag = 7U;
    return sign | mag;
}

static __device__ __forceinline__ float e2m1_to_float(std::uint8_t c) {
    const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = mag[c & 7U];
    return (c & 8U) ? -v : v;
}

static __device__ __forceinline__ std::uint8_t float_to_ue4m3(float v) {
    if (v <= 0.0f) return 0U;
    if (v > 448.0f) v = 448.0f;
    __nv_fp8_e4m3 f(v);
    return f.__x;
}

static __device__ __forceinline__ float ue4m3_to_float(std::uint8_t b) {
    __nv_fp8_e4m3 f;
    f.__x = b;
    return float(f);
}

static __device__ __forceinline__ float fp8_e4m3_to_float(std::uint8_t b) {
    __nv_fp8_e4m3 f;
    f.__x = b;
    return float(f);
}

// Canonical Infernix signed block-16 Walsh-Hadamard transform: Q = diag(s) * H_16 / 4, mask 0xB4D2U.
static __device__ __forceinline__ void rht16_inplace_f32(float (&v)[16]) {
    constexpr std::uint32_t kMask = 0xB4D2U;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if ((kMask >> i) & 1U) v[i] = -v[i];
    }
    #pragma unroll
    for (int stride = 1; stride < 16; stride <<= 1) {
        #pragma unroll
        for (int base = 0; base < 16; base += 2 * stride) {
            #pragma unroll
            for (int off = 0; off < stride; ++off) {
                const float a = v[base + off];
                const float b = v[base + off + stride];
                v[base + off]          = a + b;
                v[base + off + stride] = a - b;
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) v[i] *= 0.25f;
}

__global__ void fp8_row_bf16_amax_kernel(const std::uint8_t* __restrict__ qdata,
                                         const __nv_bfloat16* __restrict__ row_scales,
                                         int N, int K, unsigned int* __restrict__ d_amax_bits) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const std::int64_t total_vec = (static_cast<std::int64_t>(N) * K) >> 2;
    float local_max = 0.0f;
    for (std::int64_t idx = tid; idx < total_vec; idx += stride) {
        const std::int64_t elem = idx << 2;
        const int row = static_cast<int>(elem / K);
        const float rs = fabsf(__bfloat162float(row_scales[row]));
        const std::uint32_t packed = reinterpret_cast<const std::uint32_t*>(qdata)[idx];
        float m = fmaxf(fabsf(fp8_e4m3_to_float(packed & 0xFFU)),
                        fabsf(fp8_e4m3_to_float((packed >> 8) & 0xFFU)));
        m = fmaxf(m, fmaxf(fabsf(fp8_e4m3_to_float((packed >> 16) & 0xFFU)),
                           fabsf(fp8_e4m3_to_float((packed >> 24) & 0xFFU))));
        local_max = fmaxf(local_max, m * rs);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xFFFFFFFFU, local_max, offset));
    }
    if ((threadIdx.x & 31) == 0 && local_max > 0.0f) {
        atomicMax(d_amax_bits, __float_as_uint(local_max));
    }
}

__global__ void convert_fp8_row_to_nvfp4_kernel(const std::uint8_t* __restrict__ src_q,
                                                const __nv_bfloat16* __restrict__ src_s,
                                                std::uint8_t* __restrict__ dst_q,
                                                std::uint8_t* __restrict__ dst_s,
                                                int N, int K, float global_scale) {
    const int row    = blockIdx.x;
    const int g      = blockIdx.y * blockDim.x + threadIdx.x;
    const int groups = K >> 4;
    if (row >= N || g >= groups) return;
    const float rs = __bfloat162float(src_s[row]);
    const std::uint8_t* sp = src_q + static_cast<std::int64_t>(row) * K + (g << 4);
    float vals[16];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        vals[i] = fp8_e4m3_to_float(sp[i]) * rs;
        amax = fmaxf(amax, fabsf(vals[i]));
    }
    const float raw_s = (global_scale > 0.0f) ? (amax / (6.0f * global_scale)) : 0.0f;
    const std::uint8_t sb = float_to_ue4m3(raw_s);
    const float eff_s = ue4m3_to_float(sb) * global_scale;
    const float inv_s = (eff_s > 0.0f) ? (1.0f / eff_s) : 0.0f;

    std::uint8_t* qp = dst_q + static_cast<std::int64_t>(row) * (K >> 1) + (g << 3);
    std::uint32_t w0 = 0U, w1 = 0U;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::uint8_t lo = float_to_e2m1(vals[2 * i] * inv_s);
        const std::uint8_t hi = float_to_e2m1(vals[2 * i + 1] * inv_s);
        w0 |= static_cast<std::uint32_t>(lo | (hi << 4)) << (8 * i);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::uint8_t lo = float_to_e2m1(vals[8 + 2 * i] * inv_s);
        const std::uint8_t hi = float_to_e2m1(vals[8 + 2 * i + 1] * inv_s);
        w1 |= static_cast<std::uint32_t>(lo | (hi << 4)) << (8 * i);
    }
    reinterpret_cast<uint2*>(qp)[0] = make_uint2(w0, w1);
    dst_s[nvfp4_sf_off(row, g, groups >> 2)] = sb;
}

template <bool Rht16>
__global__ void quantize_bf16_to_nvfp4_1term_kernel(
    const __nv_bfloat16* __restrict__ src,
    std::uint8_t* __restrict__ q_out,
    std::uint8_t* __restrict__ s_out,
    int T_valid, int T_pad, int T_sf_pad, int K, float global_scale) {
    const int row    = blockIdx.x;
    const int g      = blockIdx.y * blockDim.x + threadIdx.x;
    const int groups = K >> 4;
    if (row >= T_sf_pad || g >= groups) return;
    const int k_tiles = groups >> 2;
    if (row >= T_valid) {
        if (row < T_pad) {
            std::uint8_t* qp = q_out + static_cast<std::int64_t>(row) * (K >> 1) + (g << 3);
            reinterpret_cast<uint2*>(qp)[0] = make_uint2(0U, 0U);
        }
        s_out[nvfp4_sf_off(row, g, k_tiles)] = 0U;
        return;
    }
    const __nv_bfloat16* rp = src + static_cast<std::int64_t>(row) * K + (g << 4);
    const uint4 v0 = reinterpret_cast<const uint4*>(rp)[0];
    const uint4 v1 = reinterpret_cast<const uint4*>(rp)[1];
    __nv_bfloat162 pairs[8];
    pairs[0] = *reinterpret_cast<const __nv_bfloat162*>(&v0.x);
    pairs[1] = *reinterpret_cast<const __nv_bfloat162*>(&v0.y);
    pairs[2] = *reinterpret_cast<const __nv_bfloat162*>(&v0.z);
    pairs[3] = *reinterpret_cast<const __nv_bfloat162*>(&v0.w);
    pairs[4] = *reinterpret_cast<const __nv_bfloat162*>(&v1.x);
    pairs[5] = *reinterpret_cast<const __nv_bfloat162*>(&v1.y);
    pairs[6] = *reinterpret_cast<const __nv_bfloat162*>(&v1.z);
    pairs[7] = *reinterpret_cast<const __nv_bfloat162*>(&v1.w);

    float vals[16];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float2 f = __bfloat1622float2(pairs[i]);
        vals[2 * i]     = f.x;
        vals[2 * i + 1] = f.y;
    }
    if constexpr (Rht16) { rht16_inplace_f32(vals); }

    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(vals[i]));
    const float raw_s = (global_scale > 0.0f) ? (amax / (6.0f * global_scale)) : 0.0f;
    const std::uint8_t sb = float_to_ue4m3(raw_s);
    const float eff_s = ue4m3_to_float(sb) * global_scale;
    const float inv_s = (eff_s > 0.0f) ? (1.0f / eff_s) : 0.0f;

    std::uint8_t* qp = q_out + static_cast<std::int64_t>(row) * (K >> 1) + (g << 3);
    std::uint32_t w0 = 0U, w1 = 0U;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::uint8_t lo = float_to_e2m1(vals[2 * i] * inv_s);
        const std::uint8_t hi = float_to_e2m1(vals[2 * i + 1] * inv_s);
        w0 |= static_cast<std::uint32_t>(lo | (hi << 4)) << (8 * i);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::uint8_t lo = float_to_e2m1(vals[8 + 2 * i] * inv_s);
        const std::uint8_t hi = float_to_e2m1(vals[8 + 2 * i + 1] * inv_s);
        w1 |= static_cast<std::uint32_t>(lo | (hi << 4)) << (8 * i);
    }
    reinterpret_cast<uint2*>(qp)[0] = make_uint2(w0, w1);
    s_out[nvfp4_sf_off(row, g, k_tiles)] = sb;
}

template <bool Rht16>
__global__ void quantize_bf16_to_nvfp4_2term_kernel(
    const __nv_bfloat16* __restrict__ src,
    std::uint8_t* __restrict__ q_out,
    std::uint8_t* __restrict__ s_out,
    int T_valid, int T2_pad, int T2_sf_pad, int K, float global_scale) {
    const int col    = blockIdx.x;
    const int g      = blockIdx.y * blockDim.x + threadIdx.x;
    const int groups = K >> 4;
    if (col >= T2_sf_pad || g >= groups) return;
    const int k_tiles = groups >> 2;
    if (col >= 2 * T_valid) {
        if (col < T2_pad) {
            std::uint8_t* qp = q_out + static_cast<std::int64_t>(col) * (K >> 1) + (g << 3);
            reinterpret_cast<uint2*>(qp)[0] = make_uint2(0U, 0U);
        }
        s_out[nvfp4_sf_off(col, g, k_tiles)] = 0U;
        return;
    }
    if (col >= T_valid) return; // col in [0, T_valid) writes both term 1 (col) and term 2 (col + T_valid)

    const __nv_bfloat16* rp = src + static_cast<std::int64_t>(col) * K + (g << 4);
    const uint4 v0 = reinterpret_cast<const uint4*>(rp)[0];
    const uint4 v1 = reinterpret_cast<const uint4*>(rp)[1];
    __nv_bfloat162 pairs[8];
    pairs[0] = *reinterpret_cast<const __nv_bfloat162*>(&v0.x);
    pairs[1] = *reinterpret_cast<const __nv_bfloat162*>(&v0.y);
    pairs[2] = *reinterpret_cast<const __nv_bfloat162*>(&v0.z);
    pairs[3] = *reinterpret_cast<const __nv_bfloat162*>(&v0.w);
    pairs[4] = *reinterpret_cast<const __nv_bfloat162*>(&v1.x);
    pairs[5] = *reinterpret_cast<const __nv_bfloat162*>(&v1.y);
    pairs[6] = *reinterpret_cast<const __nv_bfloat162*>(&v1.z);
    pairs[7] = *reinterpret_cast<const __nv_bfloat162*>(&v1.w);

    float vals[16];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float2 f = __bfloat1622float2(pairs[i]);
        vals[2 * i]     = f.x;
        vals[2 * i + 1] = f.y;
    }
    if constexpr (Rht16) { rht16_inplace_f32(vals); }

    float amax1 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) amax1 = fmaxf(amax1, fabsf(vals[i]));
    const float raw_s1 = (global_scale > 0.0f) ? (amax1 / (6.0f * global_scale)) : 0.0f;
    const std::uint8_t sb1 = float_to_ue4m3(raw_s1);
    const float eff1 = ue4m3_to_float(sb1) * global_scale;
    const float inv1 = (eff1 > 0.0f) ? (1.0f / eff1) : 0.0f;

    float rem[16];
    float amax2 = 0.0f;
    std::uint32_t w0 = 0U, w1 = 0U;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::uint8_t lo = float_to_e2m1(vals[2 * i] * inv1);
        const std::uint8_t hi = float_to_e2m1(vals[2 * i + 1] * inv1);
        w0 |= static_cast<std::uint32_t>(lo | (hi << 4)) << (8 * i);
        rem[2 * i]     = vals[2 * i]     - e2m1_to_float(lo) * eff1;
        rem[2 * i + 1] = vals[2 * i + 1] - e2m1_to_float(hi) * eff1;
        amax2 = fmaxf(amax2, fmaxf(fabsf(rem[2 * i]), fabsf(rem[2 * i + 1])));
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::uint8_t lo = float_to_e2m1(vals[8 + 2 * i] * inv1);
        const std::uint8_t hi = float_to_e2m1(vals[8 + 2 * i + 1] * inv1);
        w1 |= static_cast<std::uint32_t>(lo | (hi << 4)) << (8 * i);
        rem[8 + 2 * i]     = vals[8 + 2 * i]     - e2m1_to_float(lo) * eff1;
        rem[8 + 2 * i + 1] = vals[8 + 2 * i + 1] - e2m1_to_float(hi) * eff1;
        amax2 = fmaxf(amax2, fmaxf(fabsf(rem[8 + 2 * i]), fabsf(rem[8 + 2 * i + 1])));
    }
    std::uint8_t* qp1 = q_out + static_cast<std::int64_t>(col) * (K >> 1) + (g << 3);
    reinterpret_cast<uint2*>(qp1)[0] = make_uint2(w0, w1);
    s_out[nvfp4_sf_off(col, g, k_tiles)] = sb1;

    const float raw_s2 = (global_scale > 0.0f) ? (amax2 / (6.0f * global_scale)) : 0.0f;
    const std::uint8_t sb2 = float_to_ue4m3(raw_s2);
    const float eff2 = ue4m3_to_float(sb2) * global_scale;
    const float inv2 = (eff2 > 0.0f) ? (1.0f / eff2) : 0.0f;
    std::uint32_t r0 = 0U, r1 = 0U;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::uint8_t lo = float_to_e2m1(rem[2 * i] * inv2);
        const std::uint8_t hi = float_to_e2m1(rem[2 * i + 1] * inv2);
        r0 |= static_cast<std::uint32_t>(lo | (hi << 4)) << (8 * i);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::uint8_t lo = float_to_e2m1(rem[8 + 2 * i] * inv2);
        const std::uint8_t hi = float_to_e2m1(rem[8 + 2 * i + 1] * inv2);
        r1 |= static_cast<std::uint32_t>(lo | (hi << 4)) << (8 * i);
    }
    std::uint8_t* qp2 = q_out + static_cast<std::int64_t>(col + T_valid) * (K >> 1) + (g << 3);
    reinterpret_cast<uint2*>(qp2)[0] = make_uint2(r0, r1);
    s_out[nvfp4_sf_off(col + T_valid, g, k_tiles)] = sb2;
}

__global__ void add_2term_bf16_kernel(const __nv_bfloat16* __restrict__ src_2t,
                                      __nv_bfloat16* __restrict__ dst,
                                      int N, int T) {
    const int vec_n = N >> 3; // N % 128 == 0 -> N % 8 == 0
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i >= vec_n || t >= T) return;
    const uint4 a = reinterpret_cast<const uint4*>(src_2t + static_cast<std::int64_t>(t) * N)[i];
    const uint4 b = reinterpret_cast<const uint4*>(src_2t + static_cast<std::int64_t>(t + T) * N)[i];
    uint4 o;
    const __nv_bfloat162 ax = *reinterpret_cast<const __nv_bfloat162*>(&a.x);
    const __nv_bfloat162 bx = *reinterpret_cast<const __nv_bfloat162*>(&b.x);
    const __nv_bfloat162 ay = *reinterpret_cast<const __nv_bfloat162*>(&a.y);
    const __nv_bfloat162 by = *reinterpret_cast<const __nv_bfloat162*>(&b.y);
    const __nv_bfloat162 az = *reinterpret_cast<const __nv_bfloat162*>(&a.z);
    const __nv_bfloat162 bz = *reinterpret_cast<const __nv_bfloat162*>(&b.z);
    const __nv_bfloat162 aw = *reinterpret_cast<const __nv_bfloat162*>(&a.w);
    const __nv_bfloat162 bw = *reinterpret_cast<const __nv_bfloat162*>(&b.w);
    const __nv_bfloat162 ox = __hadd2(ax, bx);
    const __nv_bfloat162 oy = __hadd2(ay, by);
    const __nv_bfloat162 oz = __hadd2(az, bz);
    const __nv_bfloat162 ow = __hadd2(aw, bw);
    o.x = *reinterpret_cast<const unsigned int*>(&ox);
    o.y = *reinterpret_cast<const unsigned int*>(&oy);
    o.z = *reinterpret_cast<const unsigned int*>(&oz);
    o.w = *reinterpret_cast<const unsigned int*>(&ow);
    reinterpret_cast<uint4*>(dst + static_cast<std::int64_t>(t) * N)[i] = o;
}

__global__ void add_2term_split2_bf16_kernel(
    const __nv_bfloat16* __restrict__ in_2t,
    __nv_bfloat16* __restrict__ out0,
    __nv_bfloat16* __restrict__ out1,
    int N, int N0, int N1, int T) {
    const int vec_n = N >> 3;
    const int vn = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int col = static_cast<int>(blockIdx.y);
    if (vn >= vec_n || col >= T) return;
    const int row0 = vn << 3;
    const std::size_t off0 = (static_cast<std::size_t>(col) * static_cast<std::size_t>(N) + row0) >> 3;
    const std::size_t off1 = (static_cast<std::size_t>(col + T) * static_cast<std::size_t>(N) + row0) >> 3;
    const uint4 a = reinterpret_cast<const uint4*>(in_2t)[off0];
    const uint4 b = reinterpret_cast<const uint4*>(in_2t)[off1];
    uint4 r;
    const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&a);
    const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&b);
    __nv_bfloat162* pr = reinterpret_cast<__nv_bfloat162*>(&r);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 fa = __bfloat1622float2(pa[i]);
        const float2 fb = __bfloat1622float2(pb[i]);
        pr[i] = __float22bfloat162_rn(make_float2(fa.x + fb.x, fa.y + fb.y));
    }
    if (row0 < N0) {
        const std::size_t dst_off = (static_cast<std::size_t>(col) * static_cast<std::size_t>(N0) + row0) >> 3;
        reinterpret_cast<uint4*>(out0)[dst_off] = r;
    } else {
        const std::size_t dst_off = (static_cast<std::size_t>(col) * static_cast<std::size_t>(N1) + (row0 - N0)) >> 3;
        reinterpret_cast<uint4*>(out1)[dst_off] = r;
    }
}

__global__ void split2_bf16_kernel(
    const __nv_bfloat16* __restrict__ in_t,
    __nv_bfloat16* __restrict__ out0,
    __nv_bfloat16* __restrict__ out1,
    int N, int N0, int N1, int T) {
    const int vec_n = N >> 3;
    const int vn = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int col = static_cast<int>(blockIdx.y);
    if (vn >= vec_n || col >= T) return;
    const int row0 = vn << 3;
    const uint4 v = reinterpret_cast<const uint4*>(in_t)[(static_cast<std::size_t>(col) * static_cast<std::size_t>(N) + row0) >> 3];
    if (row0 < N0) {
        reinterpret_cast<uint4*>(out0)[(static_cast<std::size_t>(col) * static_cast<std::size_t>(N0) + row0) >> 3] = v;
    } else {
        reinterpret_cast<uint4*>(out1)[(static_cast<std::size_t>(col) * static_cast<std::size_t>(N1) + (row0 - N0)) >> 3] = v;
    }
}

#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
struct CublasLtNvfp4State {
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
    static CublasLtNvfp4State& get() { static CublasLtNvfp4State inst; return inst; }
    bool ensure_init() {
        if (handle != nullptr) return true;
        if (cublasLtCreate(&handle) != CUBLAS_STATUS_SUCCESS) { handle = nullptr; return false; }
        if (cudaMalloc(&ws, ws_bytes) != cudaSuccess) { ws = nullptr; ws_bytes = 0; }
        return true;
    }
};
#endif

float default_nvfp4_act_divisor() noexcept {
    static const float val = [] {
        const char* s = std::getenv("INFERNIX_NVFP4_ACT_DIV");
        if (s != nullptr && s[0] != 0) {
            float v = std::strtof(s, nullptr);
            if (std::isfinite(v) && v > 0.0f) return v;
        }
        return 8.0f;
    }();
    return val;
}

bool nvfp4_cublaslt_enabled() noexcept {
    static const bool en = [] {
        const char* s = std::getenv("INFERNIX_NVFP4_CUBLASLT");
        return !(s != nullptr && std::strcmp(s, "0") == 0);
    }();
    return en;
}

bool use_2term_for_policy(LinearPolicy policy, std::int32_t T = 0) noexcept {
    // AllowA4 (e.g. opt-in NemoChonk NVFP4) uses 1-term; AllowA4Residual / A16Only (e.g. Qwen4) uses exact 2-term!
    if (policy == LinearPolicy::AllowA4) return false;
    static const std::int32_t one_term_min_t = [] {
        const char* env = std::getenv("INFERNIX_NVFP4_CUBLASLT_1TERM_MIN_T");
        if (env != nullptr && env[0] != 0) return std::atoi(env);
        return 999999;
    }();
    if (T > 0 && T >= one_term_min_t) return false;
    return true;
}

} // namespace

bool nvfp4_cublaslt_eligible(std::int32_t n, std::int32_t k) noexcept {
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
    return nvfp4_cublaslt_enabled() &&
           current_device_sm_count() > 64 && !device_has_warp_block_scaled_mma() &&
           n >= 128 && (n % 128 == 0) && k >= 64 && (k % 64 == 0);
#else
    (void)n; (void)k;
    return false;
#endif
}

void nvfp4_cublaslt_ensure_ready() noexcept {
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
    auto& st = CublasLtNvfp4State::get();
    if (st.handle != nullptr) return;
    std::lock_guard<std::mutex> lock(st.mu);
    (void)st.ensure_init();
#endif
}

std::size_t nvfp4_cublaslt_workspace_bytes(std::int32_t n, std::int32_t k,
                                           LinearPolicy policy,
                                           std::int32_t max_tokens) noexcept {
    nvfp4_cublaslt_ensure_ready();
    const bool two_term = use_2term_for_policy(policy);
    if (two_term) {
        const std::int32_t eff_t    = std::min<std::int32_t>(max_tokens, 2048);
        const std::int32_t t2_pad   = (2 * eff_t + 15) & ~15;
        const std::int32_t t2_sf    = (t2_pad + 127) & ~127;
        const std::size_t q_bytes   = static_cast<std::size_t>(t2_pad) * static_cast<std::size_t>(k / 2);
        const std::size_t s_bytes   = static_cast<std::size_t>(t2_sf) * static_cast<std::size_t>(k / 16);
        const std::size_t out_bytes = static_cast<std::size_t>(t2_pad) * static_cast<std::size_t>(n) * 2ULL;
        return q_bytes + s_bytes + out_bytes + 4096ULL;
    }
    const std::int32_t t_pad    = (max_tokens + 15) & ~15;
    const std::int32_t t_sf_pad = (t_pad + 127) & ~127;
    const std::size_t q_bytes   = static_cast<std::size_t>(t_pad) * static_cast<std::size_t>(k / 2);
    const std::size_t s_bytes   = static_cast<std::size_t>(t_sf_pad) * static_cast<std::size_t>(k / 16);
    const std::int32_t pad_rows = (max_tokens > 64) ? 16 : t_pad;
    const std::size_t pad_out   = (max_tokens % 16 != 0)
                                      ? static_cast<std::size_t>(pad_rows) * static_cast<std::size_t>(n) * 2ULL
                                      : 0ULL;
    return q_bytes + s_bytes + pad_out + 2048ULL;
}

namespace {
void nvfp4_cublaslt_linear_impl(const Tensor& x, const Weight& weight,
                                __nv_bfloat16* out0_ptr, __nv_bfloat16* out1_ptr,
                                std::int32_t n0, std::int32_t n1,
                                LinearPolicy policy, WorkspaceArena& workspace, cudaStream_t stream) {
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
    const std::int32_t N = weight.n;
    const std::int32_t K = weight.k;
    const std::int32_t T = x.ne[1];
    const bool two_term  = use_2term_for_policy(policy, T);
    const bool rht16     = (weight.layout == QuantLayout::BlockScaleK16M128x4Rht16);

    // Chunk large 2-term prefills to <= 2048 tokens (4096 columns) to cap workspace memory
    if (two_term && T > 2048) {
        for (std::int32_t pos = 0; pos < T; pos += 2048) {
            const std::int32_t chunk = std::min<std::int32_t>(2048, T - pos);
            Tensor x_c = x.slice(1, pos, chunk);
            __nv_bfloat16* o0_c = out0_ptr + static_cast<std::size_t>(pos) * static_cast<std::size_t>(n0);
            __nv_bfloat16* o1_c = out1_ptr ? (out1_ptr + static_cast<std::size_t>(pos) * static_cast<std::size_t>(n1)) : nullptr;
            nvfp4_cublaslt_linear_impl(x_c, weight, o0_c, o1_c, n0, n1, policy, workspace, stream);
        }
        return;
    }
    if (!two_term && T > 64 && (T % 16) != 0) {
        const std::int32_t T_main = T & ~15;
        const std::int32_t T_rem  = T - T_main;
        Tensor x_main = x.slice(1, 0, T_main);
        nvfp4_cublaslt_linear_impl(x_main, weight, out0_ptr, out1_ptr, n0, n1, policy, workspace, stream);
        Tensor x_rem = x.slice(1, T_main, T_rem);
        __nv_bfloat16* o0_r = out0_ptr + static_cast<std::size_t>(T_main) * static_cast<std::size_t>(n0);
        __nv_bfloat16* o1_r = out1_ptr ? (out1_ptr + static_cast<std::size_t>(T_main) * static_cast<std::size_t>(n1)) : nullptr;
        nvfp4_cublaslt_linear_impl(x_rem, weight, o0_r, o1_r, n0, n1, policy, workspace, stream);
        return;
    }

    const std::int32_t M_eff    = two_term ? (2 * T) : T;
    const std::int32_t T_pad    = (M_eff + 15) & ~15;
    const std::int32_t T_sf_pad = (T_pad + 127) & ~127;
    const float gs_w            = 1.0f / weight.weight_scale_divisor;
    // For 2-term residual, use gs_x = 1/16 (covers block amax 0.0058..168 normal, 0.00073 subnormal)
    const float gs_x            = two_term ? (1.0f / 16.0f) : (1.0f / std::max(weight.input_scale_divisor, 8.0f));

    auto scope = workspace.scope();
    Tensor x_q = workspace.alloc(DType::U8, {K / 2, T_pad});
    Tensor x_s = workspace.alloc(DType::U8, {K / 16, T_sf_pad});
    Tensor out_tmp;
    __nv_bfloat16* d_dst = out0_ptr;
    if (two_term || out1_ptr != nullptr || T != T_pad) {
        out_tmp = workspace.alloc(DType::BF16, {N, T_pad});
        d_dst   = static_cast<__nv_bfloat16*>(out_tmp.data);
    }

    const int groups = K >> 4;
    const dim3 qgrid(static_cast<unsigned>(T_sf_pad), static_cast<unsigned>((groups + 127) / 128));
    if (two_term) {
        if (rht16) {
            quantize_bf16_to_nvfp4_2term_kernel<true><<<qgrid, 128, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x.data), static_cast<std::uint8_t*>(x_q.data),
                static_cast<std::uint8_t*>(x_s.data), T, T_pad, T_sf_pad, K, gs_x);
        } else {
            quantize_bf16_to_nvfp4_2term_kernel<false><<<qgrid, 128, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x.data), static_cast<std::uint8_t*>(x_q.data),
                static_cast<std::uint8_t*>(x_s.data), T, T_pad, T_sf_pad, K, gs_x);
        }
    } else {
        if (rht16) {
            quantize_bf16_to_nvfp4_1term_kernel<true><<<qgrid, 128, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x.data), static_cast<std::uint8_t*>(x_q.data),
                static_cast<std::uint8_t*>(x_s.data), T, T_pad, T_sf_pad, K, gs_x);
        } else {
            quantize_bf16_to_nvfp4_1term_kernel<false><<<qgrid, 128, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x.data), static_cast<std::uint8_t*>(x_q.data),
                static_cast<std::uint8_t*>(x_s.data), T, T_pad, T_sf_pad, K, gs_x);
        }
    }
    CUDA_CHECK(cudaGetLastError());

    auto& st = CublasLtNvfp4State::get();
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                            cap_st != cudaStreamCaptureStatusNone);

    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t lA = nullptr, lB = nullptr, lD = nullptr;
    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("nvfp4_cublaslt: MatmulDescCreate failed");
    }
    cublasOperation_t opA = CUBLAS_OP_T, opB = CUBLAS_OP_N;
    cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    const void* a_scale_ptr = weight.scales;
    const void* b_scale_ptr = x_s.data;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_scale_ptr, sizeof(a_scale_ptr));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_scale_ptr, sizeof(b_scale_ptr));
    cublasLtMatrixLayoutCreate(&lA, CUDA_R_4F_E2M1, K, N, K);
    cublasLtMatrixLayoutCreate(&lB, CUDA_R_4F_E2M1, K, T_pad, K);
    cublasLtMatrixLayoutCreate(&lD, CUDA_R_16BF, N, T_pad, N);

    cublasLtMatmulAlgo_t algo{};
    bool ok = false;
    {
        std::lock_guard<std::mutex> lock(st.mu);
        if (!capturing) (void)st.ensure_init();
        if (st.handle != nullptr) {
            auto tune_for = [&](std::int32_t m_pad, cublasLtMatrixLayout_t lb_t,
                                cublasLtMatrixLayout_t ld_t, const void* bx_ptr,
                                const void* bs_ptr, void* out_ptr,
                                bool can_time) -> CublasLtNvfp4State::CachedAlgo {
                cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &bs_ptr, sizeof(bs_ptr));
                cublasLtMatmulPreference_t pref = nullptr;
                cublasLtMatmulPreferenceCreate(&pref);
                const std::size_t tune_ws = (can_time && bx_ptr == nullptr) ? (st.ws_bytes / 2) : st.ws_bytes;
                cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                     &tune_ws, sizeof(tune_ws));
                cublasLtMatmulHeuristicResult_t res[12];
                int returned = 0;
                const auto hst = cublasLtMatmulAlgoGetHeuristic(st.handle, desc, lA, lb_t, ld_t, ld_t,
                                                                pref, can_time ? 12 : 1, res, &returned);
                cublasLtMatmulPreferenceDestroy(pref);
                CublasLtNvfp4State::CachedAlgo entry;
                if (hst != CUBLAS_STATUS_SUCCESS || returned <= 0) return entry;
                entry.valid = true;
                entry.algo  = res[0].algo;
                if (!can_time || returned <= 1 || st.ws == nullptr) return entry;

                const void* b_use  = bx_ptr;
                const void* bs_use = bs_ptr;
                void* d_use        = out_ptr;
                void* ws_use       = st.ws;
                std::size_t ws_u   = st.ws_bytes;
                if (b_use == nullptr || d_use == nullptr) {
                    const std::size_t m_sf  = static_cast<std::size_t>((m_pad + 127) & ~127);
                    const std::size_t need_b  = static_cast<std::size_t>(K / 2) * m_pad;
                    const std::size_t need_bs = static_cast<std::size_t>(K / 16) * m_sf;
                    const std::size_t need_d  = static_cast<std::size_t>(N) * m_pad * 2ULL;
                    const std::size_t half    = st.ws_bytes / 2;
                    if (need_b + need_bs + need_d + 1024 > half) return entry;
                    ws_u = half;
                    auto* base = static_cast<std::uint8_t*>(st.ws) + half;
                    b_use  = base;
                    bs_use = base + ((need_b + 255ULL) & ~255ULL);
                    d_use  = base + ((need_b + 255ULL) & ~255ULL) + ((need_bs + 255ULL) & ~255ULL);
                    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &bs_use, sizeof(bs_use));
                }
                cudaEvent_t e0 = nullptr, e1 = nullptr;
                if (cudaEventCreate(&e0) != cudaSuccess || cudaEventCreate(&e1) != cudaSuccess) {
                    if (e0) cudaEventDestroy(e0);
                    return entry;
                }
                const float alpha = gs_w * gs_x, beta = 0.0f;
                float best_ms = 1e9f;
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
                        float ms = 1e9f;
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

            const CublasLtNvfp4State::Key key{N, K, T_pad};
            auto it = st.algos.find(key);
            if (it != st.algos.end()) {
                ok = it->second.valid;
                algo = it->second.algo;
            } else {
                auto entry = tune_for(T_pad, lB, lD, x_q.data, x_s.data, d_dst, !capturing && T_pad <= 64);
                ok = entry.valid;
                algo = entry.algo;
                if (!capturing || entry.valid) st.algos.emplace(key, entry);
                if (!capturing && T_pad == 16 &&
                    st.algos.find(CublasLtNvfp4State::Key{N, K, 32}) == st.algos.end()) {
                    cublasLtMatrixLayout_t lB32 = nullptr, lD32 = nullptr;
                    cublasLtMatrixLayoutCreate(&lB32, CUDA_R_4F_E2M1, K, 32, K);
                    cublasLtMatrixLayoutCreate(&lD32, CUDA_R_16BF, N, 32, N);
                    auto e32 = tune_for(32, lB32, lD32, nullptr, nullptr, nullptr, true);
                    if (e32.valid) st.algos.emplace(CublasLtNvfp4State::Key{N, K, 32}, e32);
                    cublasLtMatrixLayoutDestroy(lB32);
                    cublasLtMatrixLayoutDestroy(lD32);
                    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                                   &b_scale_ptr, sizeof(b_scale_ptr));
                }
            }
        }
    }
    if (ok) {
        const float alpha = gs_w * gs_x;
        const float beta  = 0.0f;
        ok = (cublasLtMatmul(st.handle, desc, &alpha, weight.qdata, lA, x_q.data, lB, &beta,
                             nullptr, lD, d_dst, lD, &algo, st.ws, st.ws_bytes, stream) == CUBLAS_STATUS_SUCCESS);
    }
    cublasLtMatrixLayoutDestroy(lA);
    cublasLtMatrixLayoutDestroy(lB);
    cublasLtMatrixLayoutDestroy(lD);
    cublasLtMatmulDescDestroy(desc);
    if (!ok) {
        throw std::runtime_error("nvfp4_cublaslt: cublasLtMatmul failed (N=" + std::to_string(N) + " K=" + std::to_string(K) + " T=" + std::to_string(T) + " T_pad=" + std::to_string(T_pad) + " handle=" + std::to_string(st.handle != nullptr) + " cap=" + std::to_string(capturing) + ")");
    }
    if (two_term) {
        const int vec_n = N >> 3;
        if (out1_ptr != nullptr) {
            add_2term_split2_bf16_kernel<<<dim3((vec_n + 255) / 256, static_cast<unsigned>(T)), 256, 0, stream>>>(
                d_dst, out0_ptr, out1_ptr, N, n0, n1, T);
        } else {
            add_2term_bf16_kernel<<<dim3((vec_n + 255) / 256, static_cast<unsigned>(T)), 256, 0, stream>>>(
                d_dst, out0_ptr, N, T);
        }
        CUDA_CHECK(cudaGetLastError());
    } else if (out1_ptr != nullptr) {
        const int vec_n = N >> 3;
        split2_bf16_kernel<<<dim3((vec_n + 255) / 256, static_cast<unsigned>(T)), 256, 0, stream>>>(
            d_dst, out0_ptr, out1_ptr, N, n0, n1, T);
        CUDA_CHECK(cudaGetLastError());
    } else if (T != T_pad) {
        CUDA_CHECK(cudaMemcpyAsync(out0_ptr, d_dst,
                                   static_cast<std::size_t>(N) * static_cast<std::size_t>(T) * 2ULL,
                                   cudaMemcpyDeviceToDevice, stream));
    }
#else
    (void)x; (void)weight; (void)out0_ptr; (void)out1_ptr; (void)n0; (void)n1; (void)policy; (void)workspace; (void)stream;
    throw std::runtime_error("nvfp4_cublaslt: requires CUDA 12.8+");
#endif
}
} // namespace

void nvfp4_cublaslt_linear(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                           WorkspaceArena& workspace, cudaStream_t stream) {
    nvfp4_cublaslt_linear_impl(x, weight, static_cast<__nv_bfloat16*>(out.data), nullptr,
                               weight.n, 0, policy, workspace, stream);
}

void nvfp4_cublaslt_linear_split2(const Tensor& x, const Weight& weight,
                                  Tensor& out0, Tensor& out1, LinearPolicy policy,
                                  WorkspaceArena& workspace, cudaStream_t stream) {
    nvfp4_cublaslt_linear_impl(x, weight, static_cast<__nv_bfloat16*>(out0.data),
                               static_cast<__nv_bfloat16*>(out1.data),
                               static_cast<std::int32_t>(out0.ne[0]),
                               static_cast<std::int32_t>(out1.ne[0]),
                               policy, workspace, stream);
}

Weight convert_fp8_row_bf16_to_nvfp4(const Weight& fp8_w, std::vector<void*>& owned_buffers,
                                     cudaStream_t stream) {
    if (fp8_w.qtype != QType::FP8_E4M3FN_ROW_BF16 || fp8_w.qdata == nullptr || fp8_w.scales == nullptr ||
        fp8_w.n <= 0 || fp8_w.k <= 0 || (fp8_w.n % 128) != 0 || (fp8_w.k % 64) != 0) {
        throw std::invalid_argument("convert_fp8_row_bf16_to_nvfp4: unsupported weight geometry");
    }
    const std::int32_t N = fp8_w.n;
    const std::int32_t K = fp8_w.k;
    const std::size_t elems        = static_cast<std::size_t>(N) * static_cast<std::size_t>(K);
    const std::size_t q_bytes      = elems / 2ULL;
    const std::size_t scale_offset = (q_bytes + 255ULL) & ~255ULL;
    const std::size_t s_bytes      = elems / 16ULL;
    const std::size_t total_bytes  = scale_offset + s_bytes + sizeof(float);

    void* payload = nullptr;
    unsigned int* d_amax = nullptr;
    if (cudaMalloc(&payload, total_bytes) != cudaSuccess) {
        throw std::runtime_error("convert_fp8_row_bf16_to_nvfp4: cudaMalloc payload failed");
    }
    if (cudaMalloc(&d_amax, sizeof(unsigned int)) != cudaSuccess) {
        cudaFree(payload);
        throw std::runtime_error("convert_fp8_row_bf16_to_nvfp4: cudaMalloc amax failed");
    }
    CUDA_CHECK(cudaMemsetAsync(d_amax, 0, sizeof(unsigned int), stream));
    const int amax_blocks = std::max<int>(1, std::min<int>(512, static_cast<int>(((elems / 4) + 255) / 256)));
    fp8_row_bf16_amax_kernel<<<amax_blocks, 256, 0, stream>>>(
        static_cast<const std::uint8_t*>(fp8_w.qdata),
        static_cast<const __nv_bfloat16*>(fp8_w.scales), N, K, d_amax);
    unsigned int h_amax_bits = 0U;
    CUDA_CHECK(cudaMemcpyAsync(&h_amax_bits, d_amax, sizeof(unsigned int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaFree(d_amax);

    float w_amax = 0.0f;
    std::memcpy(&w_amax, &h_amax_bits, sizeof(float));
    if (!(w_amax > 0.0f) || !std::isfinite(w_amax)) w_amax = 1.0f;
    const float global_scale = w_amax / (6.0f * 448.0f);

    auto* dst_q = static_cast<std::uint8_t*>(payload);
    auto* dst_s = dst_q + scale_offset;
    const int groups = K >> 4;
    convert_fp8_row_to_nvfp4_kernel<<<dim3(static_cast<unsigned>(N), static_cast<unsigned>((groups + 127) / 128)), 128, 0, stream>>>(
        static_cast<const std::uint8_t*>(fp8_w.qdata),
        static_cast<const __nv_bfloat16*>(fp8_w.scales),
        dst_q, dst_s, N, K, global_scale);
    CUDA_CHECK(cudaGetLastError());

    owned_buffers.push_back(payload);

    Weight out{};
    out.qtype                = QType::NVFP4;
    out.layout               = QuantLayout::BlockScaleK16M128x4;
    out.scale_dtype          = DType::FP8_E4M3FN;
    out.group_size           = 16;
    out.group                = 16;
    out.n                    = N;
    out.k                    = K;
    out.ndim                 = 2;
    out.shape[0]             = N;
    out.shape[1]             = K;
    out.padded_shape[0]      = N;
    out.padded_shape[1]      = K;
    out.payload              = payload;
    out.payload_bytes        = total_bytes;
    out.qdata                = dst_q;
    out.scales               = dst_s;
    out.qhigh                = nullptr;
    out.high_plane_bytes     = 0;
    out.weight_scale_divisor = 1.0f / global_scale;
    out.input_scale_divisor  = default_nvfp4_act_divisor();
    return out;
}

} // namespace infernix::ops::detail
