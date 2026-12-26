#include "models/lfm/execution/lfm_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace infernix::models::lfm::execution {

namespace {

inline void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("lfm_kernels: ") + what + " failed: " + cudaGetErrorString(err));
    }
}

// Hardware Blackwell sm_100+/sm_121a single-instruction E4M3x2 & E2M1x2 -> half2 decoders!
__device__ __forceinline__ float2 fp8x2_to_f32x2(uint16_t raw2) {
    const __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw2), __NV_E4M3);
    return __half22float2(__half2(h2));
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t raw) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(raw, __NV_E4M3)));
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float v) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    if (e == 0) { return 5.877471754111438e-39f; }
    if (e == 255) { return 0.0f; }
    return __int_as_float(static_cast<int>(e) << 23);
}

__device__ __forceinline__ float2 e2m1x2_to_f32x2(uint8_t byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    union {
        unsigned bits;
        __half2 h2;
    } out;
    asm("{\n"
        ".reg .b8 packed;\n"
        "mov.b32 {packed, _, _, _}, %1;\n"
        "cvt.rn.f16x2.e2m1x2 %0, packed;\n"
        "}\n"
        : "=r"(out.bits)
        : "r"(static_cast<unsigned>(byte)));
    return __half22float2(out.h2);
#else
    auto dec = [](uint8_t n) -> float {
        const float s = (n & 8u) ? -1.0f : 1.0f;
        const uint8_t m = n & 7u;
        const float v = (m < 4u) ? (0.5f * float(m)) : ((m == 4u) ? 2.0f : (m == 5u ? 3.0f : (m == 6u ? 4.0f : 6.0f)));
        return s * v;
    };
    return {dec(byte & 0xFu), dec(byte >> 4)};
#endif
}

__device__ __forceinline__ float nvfp4_group_scale(const uint8_t* scales, int r, int g, int k_tiles,
                                                   float inv_div) {
    const int m_tile = r >> 7;
    const int m_sub  = (r >> 5) & 3;
    const int m_lane = r & 31;
    const int k_tile = g >> 2;
    const int k_sub  = g & 3;
    const int idx    = ((((m_tile * k_tiles + k_tile) * 32 + m_lane) * 4 + m_sub) * 4 + k_sub);
    return fp8_e4m3_to_f32(scales[idx]) * inv_div;
}

__device__ __forceinline__ float mxfp4_group_scale(const uint8_t* scales, int r, int g, int groups_per_row) {
    const int idx = ((r >> 4) * groups_per_row + g) * 16 + (r & 15);
    return ue8m0_to_f32(scales[idx]);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) { v += __shfl_down_sync(0xffffffffu, v, off); }
    return v;
}

__device__ __forceinline__ float warp_allreduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) { v += __shfl_xor_sync(0xffffffffu, v, off); }
    return v;
}

__device__ __forceinline__ float warp_allreduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) { v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off)); }
    return v;
}

__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }

// Cooperative load of x[K, M] into shared memory float s_x[M * K], optionally applying RHT-16 inline!
template <bool RHT16>
__device__ __forceinline__ void load_x_smem(const __nv_bfloat16* __restrict__ x, float* __restrict__ s_x,
                                            int32_t K, int32_t M) {
    if constexpr (!RHT16) {
        const int total2 = (M * K) >> 1;
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x);
        float2* s2               = reinterpret_cast<float2*>(s_x);
        for (int i = threadIdx.x; i < total2; i += blockDim.x) {
            s2[i] = __bfloat1622float2(x2[i]);
        }
    } else {
        constexpr float kSigns[16] = {
            1.0f, -1.0f,  1.0f,  1.0f, -1.0f,  1.0f, -1.0f, -1.0f,
            1.0f,  1.0f, -1.0f,  1.0f, -1.0f, -1.0f,  1.0f, -1.0f,
        };
        const int total_grps = M * (K >> 4);
        for (int g = threadIdx.x; g < total_grps; g += blockDim.x) {
            const int base = g << 4;
            float v[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) { v[i] = __bfloat162float(x[base + i]) * kSigns[i]; }
            #pragma unroll
            for (int stride = 1; stride < 16; stride <<= 1) {
                #pragma unroll
                for (int i = 0; i < 16; i += stride * 2) {
                    #pragma unroll
                    for (int j = 0; j < stride; ++j) {
                        const float a = v[i + j];
                        const float b = v[i + j + stride];
                        v[i + j]          = a + b;
                        v[i + j + stride] = a - b;
                    }
                }
            }
            #pragma unroll
            for (int i = 0; i < 16; ++i) { s_x[base + i] = v[i] * 0.25f; }
        }
    }
    __syncthreads();
}

// ============================================================================
// 1. Embedding, RMSNorm, Residual Add, Standalone RHT-16 (for prefill M > 16)
// ============================================================================

__global__ void embedding_kernel(const int32_t* __restrict__ ids, const __nv_bfloat16* __restrict__ table,
                                 __nv_bfloat16* __restrict__ out, int32_t H, int32_t M) {
    const int m = blockIdx.y;
    if (m >= M) { return; }
    const int tok = ids[m];
    const int h4  = blockIdx.x * blockDim.x + threadIdx.x;
    if (h4 * 8 >= H) { return; }
    const uint4* src = reinterpret_cast<const uint4*>(table + static_cast<int64_t>(tok) * H);
    uint4* dst       = reinterpret_cast<uint4*>(out + static_cast<int64_t>(m) * H);
    dst[h4]          = src[h4];
}

__global__ void rmsnorm_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                               __nv_bfloat16* __restrict__ out, int32_t D, int32_t M, float eps) {
    const int m = blockIdx.x;
    if (m >= M) { return; }
    const __nv_bfloat16* xm = x + static_cast<int64_t>(m) * D;
    __nv_bfloat16* om       = out + static_cast<int64_t>(m) * D;

    float sum_sq = 0.0f;
    for (int d = threadIdx.x * 2; d < D; d += blockDim.x * 2) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xm + d));
        sum_sq += f.x * f.x + f.y * f.y;
    }
    sum_sq = warp_allreduce_sum(sum_sq);
    __shared__ float s_warps[8];
    const int wid = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) { s_warps[wid] = sum_sq; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        const int nwarps = blockDim.x >> 5;
        for (int i = 0; i < nwarps; ++i) { tot += s_warps[i]; }
        s_warps[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = s_warps[0];
    for (int d = threadIdx.x * 2; d < D; d += blockDim.x * 2) {
        const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xm + d));
        const float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(w + d));
        *reinterpret_cast<__nv_bfloat162*>(om + d) = __float22bfloat162_rn({xf.x * inv_rms * wf.x, xf.y * inv_rms * wf.y});
    }
}

__global__ void post_norm_res_add_kernel(__nv_bfloat16* __restrict__ h, const __nv_bfloat16* __restrict__ x,
                                         const __nv_bfloat16* __restrict__ w, int32_t D, int32_t M, float eps) {
    const int m = blockIdx.x;
    if (m >= M) { return; }
    __nv_bfloat16* hm       = h + static_cast<int64_t>(m) * D;
    const __nv_bfloat16* xm = x + static_cast<int64_t>(m) * D;

    float sum_sq = 0.0f;
    for (int d = threadIdx.x * 2; d < D; d += blockDim.x * 2) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xm + d));
        sum_sq += f.x * f.x + f.y * f.y;
    }
    sum_sq = warp_allreduce_sum(sum_sq);
    __shared__ float s_warps[8];
    const int wid = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) { s_warps[wid] = sum_sq; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        const int nwarps = blockDim.x >> 5;
        for (int i = 0; i < nwarps; ++i) { tot += s_warps[i]; }
        s_warps[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = s_warps[0];
    for (int d = threadIdx.x * 2; d < D; d += blockDim.x * 2) {
        const float2 hf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(hm + d));
        const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xm + d));
        const float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(w + d));
        *reinterpret_cast<__nv_bfloat162*>(hm + d) =
            __float22bfloat162_rn({hf.x + xf.x * inv_rms * wf.x, hf.y + xf.y * inv_rms * wf.y});
    }
}

__global__ void residual_add_kernel(__nv_bfloat16* __restrict__ h, const __nv_bfloat16* __restrict__ x,
                                    int64_t count_pairs) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count_pairs) { return; }
    const float2 a = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(h)[idx]);
    const float2 b = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(x)[idx]);
    reinterpret_cast<__nv_bfloat162*>(h)[idx] = __float22bfloat162_rn({a.x + b.x, a.y + b.y});
}

__global__ void rht16_input_kernel(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
                                   int32_t K, int32_t M) {
    constexpr float kSigns[16] = {
        1.0f, -1.0f,  1.0f,  1.0f, -1.0f,  1.0f, -1.0f, -1.0f,
        1.0f,  1.0f, -1.0f,  1.0f, -1.0f, -1.0f,  1.0f, -1.0f,
    };
    const int64_t grp        = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total_grps = static_cast<int64_t>(M) * (K / 16);
    if (grp >= total_grps) { return; }
    const int64_t base = grp * 16;
    float v[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) { v[i] = __bfloat162float(x[base + i]) * kSigns[i]; }
    #pragma unroll
    for (int stride = 1; stride < 16; stride <<= 1) {
        #pragma unroll
        for (int i = 0; i < 16; i += stride * 2) {
            #pragma unroll
            for (int j = 0; j < stride; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + stride];
                v[i + j]          = a + b;
                v[i + j + stride] = a - b;
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) { out[base + i] = __float2bfloat16_rn(v[i] * 0.25f); }
}

// ============================================================================
// 2. Super-Tuned Blackwell SMEM-Cached Warp-Cooperative GEMV (8 warps / CTA)
// ============================================================================

template <int MAX_M, bool ACCUM, bool USE_SMEM>
__global__ void gemv_bf16_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                                 __nv_bfloat16* __restrict__ out, int32_t N, int32_t K, int32_t M) {
    extern __shared__ float s_x[];
    if constexpr (USE_SMEM) { load_x_smem<false>(x, s_x, K, M); }

    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= N) { return; }
    const int lane = threadIdx.x & 31;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) { acc[m] = 0.0f; }

    const uint4* w_row = reinterpret_cast<const uint4*>(w + static_cast<int64_t>(row) * K);
    const int k_vec    = K >> 3;
    for (int kv = lane; kv < k_vec; kv += 32) {
        const uint4 wv = w_row[kv];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const float2 w0 = __bfloat1622float2(wb[0]);
        const float2 w1 = __bfloat1622float2(wb[1]);
        const float2 w2 = __bfloat1622float2(wb[2]);
        const float2 w3 = __bfloat1622float2(wb[3]);
        const int k0    = kv << 3;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                if constexpr (USE_SMEM) {
                    const float4 x0 = *reinterpret_cast<const float4*>(s_x + m * K + k0);
                    const float4 x1 = *reinterpret_cast<const float4*>(s_x + m * K + k0 + 4);
                    acc[m] += w0.x * x0.x + w0.y * x0.y + w1.x * x0.z + w1.y * x0.w +
                              w2.x * x1.x + w2.y * x1.y + w3.x * x1.z + w3.y * x1.w;
                } else {
                    const uint4 xv = *reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * K + k0);
                    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    const float2 x0 = __bfloat1622float2(xb[0]);
                    const float2 x1 = __bfloat1622float2(xb[1]);
                    const float2 x2 = __bfloat1622float2(xb[2]);
                    const float2 x3 = __bfloat1622float2(xb[3]);
                    acc[m] += w0.x * x0.x + w0.y * x0.y + w1.x * x1.x + w1.y * x1.y +
                              w2.x * x2.x + w2.y * x2.y + w3.x * x3.x + w3.y * x3.y;
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            const float sum = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                __nv_bfloat16& dst = out[static_cast<int64_t>(m) * N + row];
                dst = ACCUM ? __float2bfloat16_rn(__bfloat162float(dst) + sum) : __float2bfloat16_rn(sum);
            }
        }
    }
}

template <int MAX_M, bool ACCUM, bool USE_SMEM>
__global__ void gemv_fp8_kernel(const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ qdata,
                                const __nv_bfloat16* __restrict__ scales, __nv_bfloat16* __restrict__ out,
                                int32_t N, int32_t K, int32_t M) {
    extern __shared__ float s_x[];
    if constexpr (USE_SMEM) { load_x_smem<false>(x, s_x, K, M); }

    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= N) { return; }
    const int lane        = threadIdx.x & 31;
    const float row_scale = __bfloat162float(scales[row]);

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) { acc[m] = 0.0f; }

    const uint4* w_row = reinterpret_cast<const uint4*>(qdata + static_cast<int64_t>(row) * K);
    const int k_vec    = K >> 4; // 16 fp8 per uint4
    for (int kv = lane; kv < k_vec; kv += 32) {
        const uint4 wv = w_row[kv];
        const uint16_t* pairs = reinterpret_cast<const uint16_t*>(&wv);
        float2 wf[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) { wf[i] = fp8x2_to_f32x2(pairs[i]); }
        const int k0 = kv << 4;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float d = 0.0f;
                if constexpr (USE_SMEM) {
                    const float4* sx4 = reinterpret_cast<const float4*>(s_x + m * K + k0);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float4 xv = sx4[i];
                        d += wf[2 * i].x * xv.x + wf[2 * i].y * xv.y +
                             wf[2 * i + 1].x * xv.z + wf[2 * i + 1].y * xv.w;
                    }
                } else {
                    const uint4 xv0 = *reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * K + k0);
                    const uint4 xv1 = *reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * K + k0 + 8);
                    const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                    const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 xf0 = __bfloat1622float2(xb0[i]);
                        const float2 xf1 = __bfloat1622float2(xb1[i]);
                        d += wf[i].x * xf0.x + wf[i].y * xf0.y + wf[4 + i].x * xf1.x + wf[4 + i].y * xf1.y;
                    }
                }
                acc[m] += d;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            const float sum = warp_reduce_sum(acc[m]) * row_scale;
            if (lane == 0) {
                __nv_bfloat16& dst = out[static_cast<int64_t>(m) * N + row];
                dst = ACCUM ? __float2bfloat16_rn(__bfloat162float(dst) + sum) : __float2bfloat16_rn(sum);
            }
        }
    }
}

template <int MAX_M, bool ACCUM, bool USE_SMEM>
__global__ void gemv_q8_kernel(const __nv_bfloat16* __restrict__ x, const int8_t* __restrict__ qdata,
                               const __half* __restrict__ scales, __nv_bfloat16* __restrict__ out,
                               int32_t N, int32_t K, int32_t M) {
    extern __shared__ float s_x[];
    if constexpr (USE_SMEM) { load_x_smem<false>(x, s_x, K, M); }

    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= N) { return; }
    const int lane   = threadIdx.x & 31;
    const int groups = K >> 5;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) { acc[m] = 0.0f; }

    const uint4* w_row  = reinterpret_cast<const uint4*>(qdata + static_cast<int64_t>(row) * K);
    const __half* s_row = scales + static_cast<int64_t>(row) * groups;
    const int k_vec     = K >> 4;
    for (int kv = lane; kv < k_vec; kv += 32) {
        const float sc = __half2float(s_row[kv >> 1]);
        const uint4 wv = w_row[kv];
        const int8_t* b = reinterpret_cast<const int8_t*>(&wv);
        const int k0 = kv << 4;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float d = 0.0f;
                if constexpr (USE_SMEM) {
                    const float4* sx4 = reinterpret_cast<const float4*>(s_x + m * K + k0);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float4 xv = sx4[i];
                        d += float(b[4 * i]) * xv.x + float(b[4 * i + 1]) * xv.y +
                             float(b[4 * i + 2]) * xv.z + float(b[4 * i + 3]) * xv.w;
                    }
                } else {
                    const uint4 xv0 = *reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * K + k0);
                    const uint4 xv1 = *reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * K + k0 + 8);
                    const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                    const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 xf0 = __bfloat1622float2(xb0[i]);
                        const float2 xf1 = __bfloat1622float2(xb1[i]);
                        d += float(b[2 * i]) * xf0.x + float(b[2 * i + 1]) * xf0.y +
                             float(b[8 + 2 * i]) * xf1.x + float(b[8 + 2 * i + 1]) * xf1.y;
                    }
                }
                acc[m] += d * sc;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            const float sum = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                __nv_bfloat16& dst = out[static_cast<int64_t>(m) * N + row];
                dst = ACCUM ? __float2bfloat16_rn(__bfloat162float(dst) + sum) : __float2bfloat16_rn(sum);
            }
        }
    }
}

// Blackwell NVFP4 GEMV: 1 uint4 = 32 FP4 weights (2 groups of 16) per thread per step!
// For K=1024, that is LITERALLY ONE uint4 LOAD PER THREAD!
template <int MAX_M, bool ACCUM, bool USE_SMEM, bool RHT16>
__global__ void gemv_nvfp4_kernel(const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ qdata,
                                  const uint8_t* __restrict__ scales, float inv_div,
                                  __nv_bfloat16* __restrict__ out, int32_t N, int32_t K, int32_t M) {
    extern __shared__ float s_x[];
    if constexpr (USE_SMEM) { load_x_smem<RHT16>(x, s_x, K, M); }

    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= N) { return; }
    const int lane    = threadIdx.x & 31;
    const int k_tiles = K >> 6;
    const int chunks32 = K >> 5; // each uint4 covers 32 FP4 elements = 2 groups of 16!

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) { acc[m] = 0.0f; }

    const uint4* w_row = reinterpret_cast<const uint4*>(qdata + static_cast<int64_t>(row) * (K >> 1));
    for (int c32 = lane; c32 < chunks32; c32 += 32) {
        const uint4 packed = w_row[c32];
        const uint8_t* b   = reinterpret_cast<const uint8_t*>(&packed);
        const int g0       = c32 << 1;
        const int k0       = c32 << 5;
        // Process group 0 (16 weights) then group 1 (16 weights) sequentially to halve register pressure!
        #pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
            const float sc = nvfp4_group_scale(scales, row, g0 + grp, k_tiles, inv_div);
            float2 wf[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) { wf[i] = e2m1x2_to_f32x2(b[grp * 8 + i]); }
            const int koff = k0 + grp * 16;
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    float d = 0.0f;
                    if constexpr (USE_SMEM) {
                        const float4* sx4 = reinterpret_cast<const float4*>(s_x + m * K + koff);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float4 xv = sx4[i];
                            d += wf[2 * i].x * xv.x + wf[2 * i].y * xv.y +
                                 wf[2 * i + 1].x * xv.z + wf[2 * i + 1].y * xv.w;
                        }
                    } else {
                        const __nv_bfloat16* xm = x + static_cast<int64_t>(m) * K + koff;
                        const uint4 xv0 = *reinterpret_cast<const uint4*>(xm);
                        const uint4 xv1 = *reinterpret_cast<const uint4*>(xm + 8);
                        const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                        const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float2 f0 = __bfloat1622float2(xb0[i]);
                            const float2 f1 = __bfloat1622float2(xb1[i]);
                            d += wf[i].x * f0.x + wf[i].y * f0.y + wf[4 + i].x * f1.x + wf[4 + i].y * f1.y;
                        }
                    }
                    acc[m] += d * sc;
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            const float sum = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                __nv_bfloat16& dst = out[static_cast<int64_t>(m) * N + row];
                dst = ACCUM ? __float2bfloat16_rn(__bfloat162float(dst) + sum) : __float2bfloat16_rn(sum);
            }
        }
    }
}

template <int MAX_M, bool ACCUM, bool USE_SMEM>
__global__ void gemv_mxfp4_kernel(const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ qdata,
                                  const uint8_t* __restrict__ scales, __nv_bfloat16* __restrict__ out,
                                  int32_t N, int32_t K, int32_t M) {
    extern __shared__ float s_x[];
    if constexpr (USE_SMEM) { load_x_smem<false>(x, s_x, K, M); }

    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= N) { return; }
    const int lane     = threadIdx.x & 31;
    const int chunks32 = K >> 5;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) { acc[m] = 0.0f; }

    const uint4* w_row = reinterpret_cast<const uint4*>(qdata + static_cast<int64_t>(row) * (K >> 1));
    for (int c32 = lane; c32 < chunks32; c32 += 32) {
        const uint4 packed = w_row[c32];
        const uint8_t* b   = reinterpret_cast<const uint8_t*>(&packed);
        const float sc     = mxfp4_group_scale(scales, row, c32, chunks32);
        float2 wf[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) { wf[i] = e2m1x2_to_f32x2(b[i]); }
        const int k0 = c32 << 5;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float d = 0.0f;
                if constexpr (USE_SMEM) {
                    const float4* sx4 = reinterpret_cast<const float4*>(s_x + m * K + k0);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float4 xv = sx4[i];
                        d += wf[2 * i].x * xv.x + wf[2 * i].y * xv.y +
                             wf[2 * i + 1].x * xv.z + wf[2 * i + 1].y * xv.w;
                    }
                } else {
                    const __nv_bfloat16* xm = x + static_cast<int64_t>(m) * K + k0;
                    for (int blk = 0; blk < 4; ++blk) {
                        const uint4 xv = *reinterpret_cast<const uint4*>(xm + blk * 8);
                        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float2 xf = __bfloat1622float2(xb[i]);
                            d += wf[blk * 4 + i].x * xf.x + wf[blk * 4 + i].y * xf.y;
                        }
                    }
                }
                acc[m] += d * sc;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            const float sum = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                __nv_bfloat16& dst = out[static_cast<int64_t>(m) * N + row];
                dst = ACCUM ? __float2bfloat16_rn(__bfloat162float(dst) + sum) : __float2bfloat16_rn(sum);
            }
        }
    }
}

// ============================================================================
// 2b. Fused SwiGLU (w1 + w3 in ONE pass with SMEM x + inline RHT-16 + PTX decode)
// ============================================================================

template <int MAX_M, bool USE_SMEM, bool RHT16>
__global__ void swiglu_nvfp4_kernel(const __nv_bfloat16* __restrict__ x,
                                    const uint8_t* __restrict__ q1, const uint8_t* __restrict__ s1, float inv_div1,
                                    const uint8_t* __restrict__ q3, const uint8_t* __restrict__ s3, float inv_div3,
                                    __nv_bfloat16* __restrict__ out, int32_t I, int32_t K, int32_t M) {
    extern __shared__ float s_x[];
    if constexpr (USE_SMEM) { load_x_smem<RHT16>(x, s_x, K, M); }

    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= I) { return; }
    const int lane     = threadIdx.x & 31;
    const int k_tiles  = K >> 6;
    const int chunks32 = K >> 5;

    float a1[MAX_M], a3[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) { a1[m] = 0.0f; a3[m] = 0.0f; }

    const uint4* w1_row = reinterpret_cast<const uint4*>(q1 + static_cast<int64_t>(row) * (K >> 1));
    const uint4* w3_row = reinterpret_cast<const uint4*>(q3 + static_cast<int64_t>(row) * (K >> 1));
    for (int c32 = lane; c32 < chunks32; c32 += 32) {
        const uint4 p1    = w1_row[c32];
        const uint4 p3    = w3_row[c32];
        const uint8_t* b1 = reinterpret_cast<const uint8_t*>(&p1);
        const uint8_t* b3 = reinterpret_cast<const uint8_t*>(&p3);
        const int g0 = c32 << 1;
        const int k0 = c32 << 5;
        // Sequential group-0 / group-1 decode cuts registers from 124 -> ~56 for 2x SM occupancy at M=2..16!
        #pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
            const float sc1 = nvfp4_group_scale(s1, row, g0 + grp, k_tiles, inv_div1);
            const float sc3 = nvfp4_group_scale(s3, row, g0 + grp, k_tiles, inv_div3);
            float2 f1[8], f3[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                f1[i] = e2m1x2_to_f32x2(b1[grp * 8 + i]);
                f3[i] = e2m1x2_to_f32x2(b3[grp * 8 + i]);
            }
            const int koff = k0 + grp * 16;
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    float d1 = 0.0f, d3 = 0.0f;
                    if constexpr (USE_SMEM) {
                        const float4* sx4 = reinterpret_cast<const float4*>(s_x + m * K + koff);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float4 xv = sx4[i];
                            d1 += f1[2 * i].x * xv.x + f1[2 * i].y * xv.y + f1[2 * i + 1].x * xv.z + f1[2 * i + 1].y * xv.w;
                            d3 += f3[2 * i].x * xv.x + f3[2 * i].y * xv.y + f3[2 * i + 1].x * xv.z + f3[2 * i + 1].y * xv.w;
                        }
                    } else {
                        const __nv_bfloat16* xm = x + static_cast<int64_t>(m) * K + koff;
                        const uint4 xv0 = *reinterpret_cast<const uint4*>(xm);
                        const uint4 xv1 = *reinterpret_cast<const uint4*>(xm + 8);
                        const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                        const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float2 xf0 = __bfloat1622float2(xb0[i]);
                            const float2 xf1 = __bfloat1622float2(xb1[i]);
                            d1 += f1[i].x * xf0.x + f1[i].y * xf0.y + f1[4 + i].x * xf1.x + f1[4 + i].y * xf1.y;
                            d3 += f3[i].x * xf0.x + f3[i].y * xf0.y + f3[4 + i].x * xf1.x + f3[4 + i].y * xf1.y;
                        }
                    }
                    a1[m] += d1 * sc1;
                    a3[m] += d3 * sc3;
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            const float gv = warp_reduce_sum(a1[m]);
            const float uv = warp_reduce_sum(a3[m]);
            if (lane == 0) {
                out[static_cast<int64_t>(m) * I + row] = __float2bfloat16_rn(silu_f(gv) * uv);
            }
        }
    }
}

template <int MAX_M, bool USE_SMEM>
__global__ void swiglu_fp8_kernel(const __nv_bfloat16* __restrict__ x,
                                  const uint8_t* __restrict__ q1, const __nv_bfloat16* __restrict__ s1,
                                  const uint8_t* __restrict__ q3, const __nv_bfloat16* __restrict__ s3,
                                  __nv_bfloat16* __restrict__ out, int32_t I, int32_t K, int32_t M) {
    extern __shared__ float s_x[];
    if constexpr (USE_SMEM) { load_x_smem<false>(x, s_x, K, M); }

    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= I) { return; }
    const int lane  = threadIdx.x & 31;
    const float sc1 = __bfloat162float(s1[row]);
    const float sc3 = __bfloat162float(s3[row]);

    float a1[MAX_M], a3[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) { a1[m] = 0.0f; a3[m] = 0.0f; }

    const uint4* w1_row = reinterpret_cast<const uint4*>(q1 + static_cast<int64_t>(row) * K);
    const uint4* w3_row = reinterpret_cast<const uint4*>(q3 + static_cast<int64_t>(row) * K);
    const int k_vec     = K >> 4;
    for (int kv = lane; kv < k_vec; kv += 32) {
        const uint4 v1 = w1_row[kv];
        const uint4 v3 = w3_row[kv];
        const uint16_t* p1 = reinterpret_cast<const uint16_t*>(&v1);
        const uint16_t* p3 = reinterpret_cast<const uint16_t*>(&v3);
        float2 f1[8], f3[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            f1[i] = fp8x2_to_f32x2(p1[i]);
            f3[i] = fp8x2_to_f32x2(p3[i]);
        }
        const int k0 = kv << 4;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float d1 = 0.0f, d3 = 0.0f;
                if constexpr (USE_SMEM) {
                    const float4* sx4 = reinterpret_cast<const float4*>(s_x + m * K + k0);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float4 xv = sx4[i];
                        d1 += f1[2 * i].x * xv.x + f1[2 * i].y * xv.y + f1[2 * i + 1].x * xv.z + f1[2 * i + 1].y * xv.w;
                        d3 += f3[2 * i].x * xv.x + f3[2 * i].y * xv.y + f3[2 * i + 1].x * xv.z + f3[2 * i + 1].y * xv.w;
                    }
                } else {
                    const uint4 xv0 = *reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * K + k0);
                    const uint4 xv1 = *reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * K + k0 + 8);
                    const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                    const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 xf0 = __bfloat1622float2(xb0[i]);
                        const float2 xf1 = __bfloat1622float2(xb1[i]);
                        d1 += f1[i].x * xf0.x + f1[i].y * xf0.y + f1[4 + i].x * xf1.x + f1[4 + i].y * xf1.y;
                        d3 += f3[i].x * xf0.x + f3[i].y * xf0.y + f3[4 + i].x * xf1.x + f3[4 + i].y * xf1.y;
                    }
                }
                a1[m] += d1;
                a3[m] += d3;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            const float gv = warp_reduce_sum(a1[m]) * sc1;
            const float uv = warp_reduce_sum(a3[m]) * sc3;
            if (lane == 0) {
                out[static_cast<int64_t>(m) * I + row] = __float2bfloat16_rn(silu_f(gv) * uv);
            }
        }
    }
}

// Fused QKV NVFP4 projection: reads x into SMEM ONCE and computes Q, K, V in a single kernel launch!
template <int MAX_M, bool USE_SMEM, bool RHT16>
__global__ void qkv_nvfp4_kernel(const __nv_bfloat16* __restrict__ x,
                                 const uint8_t* __restrict__ qq, const uint8_t* __restrict__ sq, float dq, int32_t Nq,
                                 const uint8_t* __restrict__ qk, const uint8_t* __restrict__ sk, float dk, int32_t Nk,
                                 const uint8_t* __restrict__ qv, const uint8_t* __restrict__ sv, float dv, int32_t Nv,
                                 __nv_bfloat16* __restrict__ oq, __nv_bfloat16* __restrict__ ok,
                                 __nv_bfloat16* __restrict__ ov, int32_t K, int32_t M) {
    extern __shared__ float s_x[];
    if constexpr (USE_SMEM) { load_x_smem<RHT16>(x, s_x, K, M); }

    const int global_row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int tot_n      = Nq + Nk + Nv;
    if (global_row >= tot_n) { return; }

    const uint8_t* qdata;
    const uint8_t* scales;
    float inv_div;
    __nv_bfloat16* out;
    int32_t row, N;
    if (global_row < Nq) {
        qdata = qq; scales = sq; inv_div = dq; out = oq; row = global_row; N = Nq;
    } else if (global_row < Nq + Nk) {
        qdata = qk; scales = sk; inv_div = dk; out = ok; row = global_row - Nq; N = Nk;
    } else {
        qdata = qv; scales = sv; inv_div = dv; out = ov; row = global_row - Nq - Nk; N = Nv;
    }

    const int lane     = threadIdx.x & 31;
    const int k_tiles  = K >> 6;
    const int chunks32 = K >> 5;
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) { acc[m] = 0.0f; }

    const uint4* w_row = reinterpret_cast<const uint4*>(qdata + static_cast<int64_t>(row) * (K >> 1));
    for (int c32 = lane; c32 < chunks32; c32 += 32) {
        const uint4 packed = w_row[c32];
        const uint8_t* b   = reinterpret_cast<const uint8_t*>(&packed);
        const int g0       = c32 << 1;
        const float sc0    = nvfp4_group_scale(scales, row, g0, k_tiles, inv_div);
        const float sc1    = nvfp4_group_scale(scales, row, g0 + 1, k_tiles, inv_div);
        float2 w0[8], w1[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            w0[i] = e2m1x2_to_f32x2(b[i]);
            w1[i] = e2m1x2_to_f32x2(b[8 + i]);
        }
        const int k0 = c32 << 5;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float d0 = 0.0f, d1 = 0.0f;
                if constexpr (USE_SMEM) {
                    const float4* sx4 = reinterpret_cast<const float4*>(s_x + m * K + k0);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float4 xv0 = sx4[i];
                        const float4 xv1 = sx4[4 + i];
                        d0 += w0[2 * i].x * xv0.x + w0[2 * i].y * xv0.y + w0[2 * i + 1].x * xv0.z + w0[2 * i + 1].y * xv0.w;
                        d1 += w1[2 * i].x * xv1.x + w1[2 * i].y * xv1.y + w1[2 * i + 1].x * xv1.z + w1[2 * i + 1].y * xv1.w;
                    }
                } else {
                    const __nv_bfloat16* xm = x + static_cast<int64_t>(m) * K + k0;
                    const uint4 xv0 = *reinterpret_cast<const uint4*>(xm);
                    const uint4 xv1 = *reinterpret_cast<const uint4*>(xm + 8);
                    const uint4 xv2 = *reinterpret_cast<const uint4*>(xm + 16);
                    const uint4 xv3 = *reinterpret_cast<const uint4*>(xm + 24);
                    const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                    const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                    const __nv_bfloat162* xb2 = reinterpret_cast<const __nv_bfloat162*>(&xv2);
                    const __nv_bfloat162* xb3 = reinterpret_cast<const __nv_bfloat162*>(&xv3);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 f0 = __bfloat1622float2(xb0[i]);
                        const float2 f1 = __bfloat1622float2(xb1[i]);
                        const float2 f2 = __bfloat1622float2(xb2[i]);
                        const float2 f3 = __bfloat1622float2(xb3[i]);
                        d0 += w0[i].x * f0.x + w0[i].y * f0.y + w0[4 + i].x * f1.x + w0[4 + i].y * f1.y;
                        d1 += w1[i].x * f2.x + w1[i].y * f2.y + w1[4 + i].x * f3.x + w1[4 + i].y * f3.y;
                    }
                }
                acc[m] += d0 * sc0 + d1 * sc1;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            const float sum = warp_reduce_sum(acc[m]);
            if (lane == 0) { out[static_cast<int64_t>(m) * N + row] = __float2bfloat16_rn(sum); }
        }
    }
}

__global__ void silu_mul_elem_kernel(const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up,
                                     __nv_bfloat16* __restrict__ out, int64_t count) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    out[i] = __float2bfloat16_rn(silu_f(__bfloat162float(gate[i])) * __bfloat162float(up[i]));
}

// Fast weight dequantization to BF16 for prefill cuBLAS Tensor Core GEMM (M > 16).
__global__ void dequant_fp8_to_bf16_kernel(const uint8_t* __restrict__ qdata,
                                           const __nv_bfloat16* __restrict__ scales,
                                           __nv_bfloat16* __restrict__ dst, int32_t N, int32_t K) {
    const int64_t pair = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total_pairs = static_cast<int64_t>(N) * (K >> 1);
    if (pair >= total_pairs) { return; }
    const int r = static_cast<int>(pair / (K >> 1));
    const float sc = __bfloat162float(scales[r]);
    const uint16_t raw2 = reinterpret_cast<const uint16_t*>(qdata)[pair];
    const float2 f = fp8x2_to_f32x2(raw2);
    reinterpret_cast<__nv_bfloat162*>(dst)[pair] = __float22bfloat162_rn({f.x * sc, f.y * sc});
}

__global__ void dequant_q8_to_bf16_kernel(const int8_t* __restrict__ qdata, const __half* __restrict__ scales,
                                          __nv_bfloat16* __restrict__ dst, int32_t N, int32_t K) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(N) * K;
    if (idx >= total) { return; }
    const int r = static_cast<int>(idx / K);
    const int c = static_cast<int>(idx - static_cast<int64_t>(r) * K);
    dst[idx] = __float2bfloat16_rn(static_cast<float>(qdata[idx]) *
                                   __half2float(scales[static_cast<int64_t>(r) * (K >> 5) + (c >> 5)]));
}

__global__ void dequant_nvfp4_to_bf16_kernel(const uint8_t* __restrict__ qdata, const uint8_t* __restrict__ scales,
                                             float inv_div, __nv_bfloat16* __restrict__ dst, int32_t N, int32_t K) {
    const int64_t pair = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total_pairs = static_cast<int64_t>(N) * (K >> 1);
    if (pair >= total_pairs) { return; }
    const int r    = static_cast<int>(pair / (K >> 1));
    const int c2   = static_cast<int>(pair - static_cast<int64_t>(r) * (K >> 1));
    const float sc = nvfp4_group_scale(scales, r, c2 >> 3, K >> 6, inv_div);
    const float2 f = e2m1x2_to_f32x2(qdata[pair]);
    reinterpret_cast<__nv_bfloat162*>(dst)[pair] = __float22bfloat162_rn({f.x * sc, f.y * sc});
}

__global__ void dequant_mxfp4_to_bf16_kernel(const uint8_t* __restrict__ qdata, const uint8_t* __restrict__ scales,
                                             __nv_bfloat16* __restrict__ dst, int32_t N, int32_t K) {
    const int64_t pair = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total_pairs = static_cast<int64_t>(N) * (K >> 1);
    if (pair >= total_pairs) { return; }
    const int r    = static_cast<int>(pair / (K >> 1));
    const int c2   = static_cast<int>(pair - static_cast<int64_t>(r) * (K >> 1));
    const float sc = mxfp4_group_scale(scales, r, c2 >> 4, K >> 5);
    const float2 f = e2m1x2_to_f32x2(qdata[pair]);
    reinterpret_cast<__nv_bfloat162*>(dst)[pair] = __float22bfloat162_rn({f.x * sc, f.y * sc});
}

template <bool ACCUM>
void dispatch_gemv_small(const __nv_bfloat16* x_ptr, const Weight& w, __nv_bfloat16* out_ptr,
                         int32_t M, bool need_rht16, WorkspaceArena& work, cudaStream_t stream) {
    const int32_t N = w.n;
    const int32_t K = w.k;
    const int warps_per_blk = (N <= 2048) ? 4 : 8; // 4 warps = 2x CTAs on small N for GB10 latency hiding!
    const dim3 block(warps_per_blk * 32);
    const dim3 grid((N + warps_per_blk - 1) / warps_per_blk);
    const std::size_t smem_bytes = static_cast<std::size_t>(M) * K * sizeof(float);
    const bool use_smem = (M > 1 || need_rht16) && (smem_bytes <= 40960U); // M=1 reads 2KB x directly from L1 with 0 barriers!

    auto scope = work.scope();
    const __nv_bfloat16* x_eff = x_ptr;
    // Only launch standalone RHT16 when SMEM path isn't used (SMEM path fuses RHT16 inline!)
    if (need_rht16 && !use_smem) {
        Tensor x_rht = work.alloc(DType::BF16, {K, M});
        const int64_t grps = static_cast<int64_t>(M) * (K / 16);
        rht16_input_kernel<<<static_cast<int>((grps + 255) / 256), 256, 0, stream>>>(
            x_ptr, static_cast<__nv_bfloat16*>(x_rht.data), K, M);
        x_eff = static_cast<const __nv_bfloat16*>(x_rht.data);
    }

    auto launch = [&](auto max_m_tag) {
        constexpr int MM = decltype(max_m_tag)::value;
        switch (w.qtype) {
        case QType::BF16:
            if (use_smem) {
                gemv_bf16_kernel<MM, ACCUM, true><<<grid, block, smem_bytes, stream>>>(
                    x_eff, static_cast<const __nv_bfloat16*>(w.payload), out_ptr, N, K, M);
            } else {
                gemv_bf16_kernel<MM, ACCUM, false><<<grid, block, 0, stream>>>(
                    x_eff, static_cast<const __nv_bfloat16*>(w.payload), out_ptr, N, K, M);
            }
            break;
        case QType::FP8_E4M3FN_ROW_BF16:
            if (use_smem) {
                gemv_fp8_kernel<MM, ACCUM, true><<<grid, block, smem_bytes, stream>>>(
                    x_eff, static_cast<const uint8_t*>(w.qdata),
                    static_cast<const __nv_bfloat16*>(w.scales), out_ptr, N, K, M);
            } else {
                gemv_fp8_kernel<MM, ACCUM, false><<<grid, block, 0, stream>>>(
                    x_eff, static_cast<const uint8_t*>(w.qdata),
                    static_cast<const __nv_bfloat16*>(w.scales), out_ptr, N, K, M);
            }
            break;
        case QType::Q8_G32_FP16:
            if (use_smem) {
                gemv_q8_kernel<MM, ACCUM, true><<<grid, block, smem_bytes, stream>>>(
                    x_eff, static_cast<const int8_t*>(w.qdata),
                    static_cast<const __half*>(w.scales), out_ptr, N, K, M);
            } else {
                gemv_q8_kernel<MM, ACCUM, false><<<grid, block, 0, stream>>>(
                    x_eff, static_cast<const int8_t*>(w.qdata),
                    static_cast<const __half*>(w.scales), out_ptr, N, K, M);
            }
            break;
        case QType::NVFP4: {
            const float inv_div = w.weight_scale_divisor > 0.0f ? (1.0f / w.weight_scale_divisor) : 1.0f;
            if (use_smem && need_rht16) {
                gemv_nvfp4_kernel<MM, ACCUM, true, true><<<grid, block, smem_bytes, stream>>>(
                    x_eff, static_cast<const uint8_t*>(w.qdata),
                    static_cast<const uint8_t*>(w.scales), inv_div, out_ptr, N, K, M);
            } else if (use_smem) {
                gemv_nvfp4_kernel<MM, ACCUM, true, false><<<grid, block, smem_bytes, stream>>>(
                    x_eff, static_cast<const uint8_t*>(w.qdata),
                    static_cast<const uint8_t*>(w.scales), inv_div, out_ptr, N, K, M);
            } else {
                gemv_nvfp4_kernel<MM, ACCUM, false, false><<<grid, block, 0, stream>>>(
                    x_eff, static_cast<const uint8_t*>(w.qdata),
                    static_cast<const uint8_t*>(w.scales), inv_div, out_ptr, N, K, M);
            }
            break;
        }
        case QType::MXFP4_E2M1_G32_E8M0:
            if (use_smem) {
                gemv_mxfp4_kernel<MM, ACCUM, true><<<grid, block, smem_bytes, stream>>>(
                    x_eff, static_cast<const uint8_t*>(w.qdata),
                    static_cast<const uint8_t*>(w.scales), out_ptr, N, K, M);
            } else {
                gemv_mxfp4_kernel<MM, ACCUM, false><<<grid, block, 0, stream>>>(
                    x_eff, static_cast<const uint8_t*>(w.qdata),
                    static_cast<const uint8_t*>(w.scales), out_ptr, N, K, M);
            }
            break;
        default:
            throw std::runtime_error("lfm_linear: unsupported weight qtype");
        }
    };

    if (M == 1) { launch(std::integral_constant<int, 1>{}); }
    else if (M == 2) { launch(std::integral_constant<int, 2>{}); }
    else if (M <= 5) { launch(std::integral_constant<int, 5>{}); }
    else if (M <= 10) { launch(std::integral_constant<int, 10>{}); }
    else { launch(std::integral_constant<int, 16>{}); }
}

// ============================================================================
// 2b. Coalesced 128B-Cache-Line SMEM-Staged Blackwell BF16 Tensor-Core GEMM & SwiGLU (M=6..160)
//     Uses mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32:
//     Cooperatively loads 64 rows x 128B compressed weight tiles (16 threads/row x 8B = 128B coalesced!)
//     into 8 KB SMEM, dequants in registers -> 4x-6x faster than uncoalesced loads, >85% GB10 bandwidth!
// ============================================================================

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_u32(float x, float y) {
    const __nv_bfloat162 v = __float22bfloat162_rn(make_float2(x, y));
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Cooperative 128-thread or 64-thread loader: loads N_ROWS (32 or 64) x 128 bytes using uint4 (16B)!
// 8 threads/row x 16B = 128B coalesced cache line per row, 2x fewer load instructions!
template <int N_ROWS, int N_THREADS>
__device__ __forceinline__ void coop_load_128b(
    const uint8_t* __restrict__ src, int64_t row_stride_bytes,
    int32_t blk_n0, int32_t N, int64_t byte_off,
    uint8_t* __restrict__ s_dst) {
    const int tid    = threadIdx.x;
    const int col    = tid & 7;  // 0..7 -> 16 bytes (uint4) each = 128 bytes/row!
    const int r_base = tid >> 3; // 0..7 (64 thr) or 0..15 (128 thr)
    constexpr int R_STRIDE = N_THREADS >> 3;
    constexpr int PASSES   = N_ROWS / R_STRIDE;
    #pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int lr = r_base + p * R_STRIDE;
        const int gr = blk_n0 + lr;
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (gr < N) {
            val = reinterpret_cast<const uint4*>(src + static_cast<int64_t>(gr) * row_stride_bytes + byte_off)[col];
        }
        reinterpret_cast<uint4*>(s_dst + lr * 128)[col] = val;
    }
}

__device__ __forceinline__ void coop_load_64x128b(
    const uint8_t* __restrict__ src, int64_t row_stride_bytes,
    int32_t blk_n0, int32_t N, int64_t byte_off,
    uint8_t* __restrict__ s_dst) {
    coop_load_128b<64, 128>(src, row_stride_bytes, blk_n0, N, byte_off, s_dst);
}

template <int QT>
__device__ __forceinline__ void unpack_w_smem_mma(
    const uint8_t* __restrict__ s_w, const float* __restrict__ s_sc,
    int lr0, int lr1, int tk, int tid4,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
    if constexpr (QT == 0) { // NVFP4: s_w is 64x128B (256 elems/row), tk in 0..15 (16 elems = 8B each)
        const uint8_t* p0 = s_w + lr0 * 128 + tk * 8;
        const uint8_t* p1 = s_w + lr1 * 128 + tk * 8;
        const float s0 = s_sc[lr0 * 16 + tk];
        const float s1 = s_sc[lr1 * 16 + tk];
        const float2 f00 = e2m1x2_to_f32x2(p0[tid4]);
        const float2 f01 = e2m1x2_to_f32x2(p0[tid4 + 4]);
        const float2 f10 = e2m1x2_to_f32x2(p1[tid4]);
        const float2 f11 = e2m1x2_to_f32x2(p1[tid4 + 4]);
        a0 = f32x2_to_bf16x2_u32(f00.x * s0, f00.y * s0);
        a2 = f32x2_to_bf16x2_u32(f01.x * s0, f01.y * s0);
        a1 = f32x2_to_bf16x2_u32(f10.x * s1, f10.y * s1);
        a3 = f32x2_to_bf16x2_u32(f11.x * s1, f11.y * s1);
    } else if constexpr (QT == 1) { // FP8: s_w is 64x128B (128 elems/row), tk in 0..7 (16 elems = 16B each)
        const uint16_t* p0 = reinterpret_cast<const uint16_t*>(s_w + lr0 * 128 + tk * 16);
        const uint16_t* p1 = reinterpret_cast<const uint16_t*>(s_w + lr1 * 128 + tk * 16);
        const float s0 = s_sc[lr0];
        const float s1 = s_sc[lr1];
        const float2 f00 = fp8x2_to_f32x2(p0[tid4]);
        const float2 f01 = fp8x2_to_f32x2(p0[tid4 + 4]);
        const float2 f10 = fp8x2_to_f32x2(p1[tid4]);
        const float2 f11 = fp8x2_to_f32x2(p1[tid4 + 4]);
        a0 = f32x2_to_bf16x2_u32(f00.x * s0, f00.y * s0);
        a2 = f32x2_to_bf16x2_u32(f01.x * s0, f01.y * s0);
        a1 = f32x2_to_bf16x2_u32(f10.x * s1, f10.y * s1);
        a3 = f32x2_to_bf16x2_u32(f11.x * s1, f11.y * s1);
    } else if constexpr (QT == 2) { // Q8: s_w is 64x128B (128 elems/row), tk in 0..7 (16 elems = 16B, 1 scale/32 elems)
        const int8_t* p0 = reinterpret_cast<const int8_t*>(s_w + lr0 * 128 + tk * 16);
        const int8_t* p1 = reinterpret_cast<const int8_t*>(s_w + lr1 * 128 + tk * 16);
        const float s0 = s_sc[lr0 * 4 + (tk >> 1)];
        const float s1 = s_sc[lr1 * 4 + (tk >> 1)];
        a0 = f32x2_to_bf16x2_u32(float(p0[2 * tid4]) * s0, float(p0[2 * tid4 + 1]) * s0);
        a2 = f32x2_to_bf16x2_u32(float(p0[2 * tid4 + 8]) * s0, float(p0[2 * tid4 + 9]) * s0);
        a1 = f32x2_to_bf16x2_u32(float(p1[2 * tid4]) * s1, float(p1[2 * tid4 + 1]) * s1);
        a3 = f32x2_to_bf16x2_u32(float(p1[2 * tid4 + 8]) * s1, float(p1[2 * tid4 + 9]) * s1);
    } else { // BF16: s_w is 64x128B (64 elems/row), tk in 0..3 (16 elems = 32B each)
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(s_w + lr0 * 128 + tk * 32);
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(s_w + lr1 * 128 + tk * 32);
        a0 = p0[tid4]; a2 = p0[tid4 + 4];
        a1 = p1[tid4]; a3 = p1[tid4 + 4];
    }
}

template <int QT, int M_TILES, int WARPS, bool ACCUM, bool SPLIT_K>
__global__ void mma_gemm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const void* __restrict__ w_data,
    const void* __restrict__ w_scales,
    float inv_div,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ split_buf,
    int32_t N, int32_t K, int32_t M, int32_t num_splits) {

    constexpr int N_ROWS  = WARPS * 16; // 32 (WARPS=2) or 64 (WARPS=4)
    constexpr int N_THR   = WARPS * 32;
    constexpr int K_STEP  = (QT == 0) ? 256 : (QT == 3) ? 64 : 128;
    constexpr int N_TILES = K_STEP / 16;

    __shared__ uint8_t s_w[N_ROWS * 128];
    __shared__ float s_sc[N_ROWS * 16];

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int gid    = lane >> 2;
    const int tid4   = lane & 3;
    const int blk_n0 = blockIdx.x * N_ROWS;
    const int lr0    = wid * 16 + gid;
    const int lr1    = lr0 + 8;
    const int row0   = blk_n0 + lr0;
    const int row1   = blk_n0 + lr1;
    const int m_chunk_base = blockIdx.y * (M_TILES * 8);
    const int split_id     = SPLIT_K ? blockIdx.z : 0;

    if constexpr (QT == 1) {
        const auto* fp8_sc = static_cast<const __nv_bfloat16*>(w_scales);
        if (tid < N_ROWS) {
            const int gr = blk_n0 + tid;
            s_sc[tid] = (gr < N) ? __bfloat162float(fp8_sc[gr]) : 0.0f;
        }
    }

    float d0[M_TILES], d1[M_TILES], d2[M_TILES], d3[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) { d0[mt] = d1[mt] = d2[mt] = d3[mt] = 0.0f; }

    const uint8_t* w_bytes = static_cast<const uint8_t*>(w_data);
    const int64_t row_stride = (QT == 0) ? (K >> 1) : (QT == 3) ? (K << 1) : K;
    const int k_tiles_nv = K >> 6;
    const int groups_q8  = K >> 5;

    const int total_steps = K / K_STEP;
    const int steps_per   = SPLIT_K ? ((total_steps + num_splits - 1) / num_splits) : total_steps;
    const int st_beg      = split_id * steps_per;
    const int st_end      = min(total_steps, st_beg + steps_per);

    for (int st = st_beg; st < st_end; ++st) {
        const int k_base = st * K_STEP;
        const int64_t byte_off = (QT == 0) ? (k_base >> 1) : (QT == 3) ? (k_base << 1) : k_base;
        coop_load_128b<N_ROWS, N_THR>(w_bytes, row_stride, blk_n0, N, byte_off, s_w);

        if constexpr (QT == 0) {
            const uint8_t* sc_ptr = static_cast<const uint8_t*>(w_scales);
            const int g_base = k_base >> 4;
            constexpr int SC_PASSES = (N_ROWS * 16) / N_THR;
            #pragma unroll
            for (int p = 0; p < SC_PASSES; ++p) {
                const int idx = tid + p * N_THR;
                const int lr  = idx >> 4;
                const int lg  = idx & 15;
                const int gr  = blk_n0 + lr;
                s_sc[idx] = (gr < N) ? nvfp4_group_scale(sc_ptr, gr, g_base + lg, k_tiles_nv, inv_div) : 0.0f;
            }
        } else if constexpr (QT == 2) {
            const __half* sc_ptr = static_cast<const __half*>(w_scales);
            const int g_base = k_base >> 5;
            constexpr int SC_PASSES = (N_ROWS * 4) / N_THR;
            #pragma unroll
            for (int p = 0; p < SC_PASSES; ++p) {
                const int idx = tid + p * N_THR;
                const int lr  = idx >> 2;
                const int lg  = idx & 3;
                const int gr  = blk_n0 + lr;
                s_sc[idx] = (gr < N) ? __half2float(sc_ptr[static_cast<int64_t>(gr) * groups_q8 + g_base + lg]) : 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int tk = 0; tk < N_TILES; ++tk) {
            const int k0 = k_base + tk * 16;
            uint32_t a0, a1, a2, a3;
            unpack_w_smem_mma<QT>(s_w, s_sc, lr0, lr1, tk, tid4, a0, a1, a2, a3);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int m_row = m_chunk_base + mt * 8 + gid;
                uint32_t b0 = 0u, b1 = 0u;
                if (m_row < M) {
                    const uint32_t* xp = reinterpret_cast<const uint32_t*>(x + static_cast<int64_t>(m_row) * K + k0);
                    b0 = xp[tid4];
                    b1 = xp[tid4 + 4];
                }
                mma_m16n8k16_bf16(d0[mt], d1[mt], d2[mt], d3[mt], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    auto store_val = [&](int r, int c, float val) {
        if (r < N && c < M) {
            const int64_t idx = static_cast<int64_t>(c) * N + r;
            if constexpr (SPLIT_K) {
                split_buf[static_cast<int64_t>(split_id) * M * N + idx] = val;
            } else if constexpr (ACCUM) {
                out[idx] = __float2bfloat16_rn(__bfloat162float(out[idx]) + val);
            } else {
                out[idx] = __float2bfloat16_rn(val);
            }
        }
    };
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int c0 = m_chunk_base + mt * 8 + 2 * tid4;
        const int c1 = c0 + 1;
        store_val(row0, c0, d0[mt]);
        store_val(row0, c1, d1[mt]);
        store_val(row1, c0, d2[mt]);
        store_val(row1, c1, d3[mt]);
    }
}

template <bool ACCUM>
__global__ void splitk_reduce_bf16_kernel(const float* __restrict__ split_buf,
                                          __nv_bfloat16* __restrict__ out,
                                          int64_t total_elems, int32_t num_splits) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_elems) { return; }
    float sum = 0.0f;
    for (int s = 0; s < num_splits; ++s) { sum += split_buf[static_cast<int64_t>(s) * total_elems + idx]; }
    if constexpr (ACCUM) {
        out[idx] = __float2bfloat16_rn(__bfloat162float(out[idx]) + sum);
    } else {
        out[idx] = __float2bfloat16_rn(sum);
    }
}

template <int QT, int M_TILES>
__global__ void mma_swiglu_kernel(
    const __nv_bfloat16* __restrict__ x,
    const void* __restrict__ w1_data, const void* __restrict__ w1_scales, float inv_div1,
    const void* __restrict__ w3_data, const void* __restrict__ w3_scales, float inv_div3,
    __nv_bfloat16* __restrict__ out,
    int32_t I, int32_t K, int32_t M) {

    constexpr int kWarpsPerBlock = 2; // 64 threads = 32 output rows I -> 12 KB SMEM -> 2x occupancy + 240 CTAs!
    constexpr int N_ROWS  = kWarpsPerBlock * 16;
    constexpr int N_THR   = kWarpsPerBlock * 32;
    constexpr int K_STEP  = (QT == 0) ? 256 : (QT == 3) ? 64 : 128;
    constexpr int N_TILES = K_STEP / 16;

    __shared__ uint8_t s_w1[N_ROWS * 128];
    __shared__ uint8_t s_w3[N_ROWS * 128];
    __shared__ float s_sc1[N_ROWS * 16];
    __shared__ float s_sc3[N_ROWS * 16];

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int gid    = lane >> 2;
    const int tid4   = lane & 3;
    const int blk_n0 = blockIdx.x * N_ROWS;
    const int lr0    = wid * 16 + gid;
    const int lr1    = lr0 + 8;
    const int row0   = blk_n0 + lr0;
    const int row1   = blk_n0 + lr1;
    const int m_chunk_base = blockIdx.y * (M_TILES * 8);

    if constexpr (QT == 1) {
        const auto* sc1 = static_cast<const __nv_bfloat16*>(w1_scales);
        const auto* sc3 = static_cast<const __nv_bfloat16*>(w3_scales);
        if (tid < N_ROWS) {
            const int gr = blk_n0 + tid;
            s_sc1[tid] = (gr < I) ? __bfloat162float(sc1[gr]) : 0.0f;
            s_sc3[tid] = (gr < I) ? __bfloat162float(sc3[gr]) : 0.0f;
        }
    }

    float g0[M_TILES], g1[M_TILES], g2[M_TILES], g3[M_TILES];
    float u0[M_TILES], u1[M_TILES], u2[M_TILES], u3[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        g0[mt] = g1[mt] = g2[mt] = g3[mt] = 0.0f;
        u0[mt] = u1[mt] = u2[mt] = u3[mt] = 0.0f;
    }

    const uint8_t* w1_b = static_cast<const uint8_t*>(w1_data);
    const uint8_t* w3_b = static_cast<const uint8_t*>(w3_data);
    const int64_t row_stride = (QT == 0) ? (K >> 1) : (QT == 3) ? (K << 1) : K;
    const int k_tiles_nv = K >> 6;
    const int groups_q8  = K >> 5;

    for (int k_base = 0; k_base < K; k_base += K_STEP) {
        const int64_t byte_off = (QT == 0) ? (k_base >> 1) : (QT == 3) ? (k_base << 1) : k_base;
        coop_load_128b<N_ROWS, N_THR>(w1_b, row_stride, blk_n0, I, byte_off, s_w1);
        coop_load_128b<N_ROWS, N_THR>(w3_b, row_stride, blk_n0, I, byte_off, s_w3);

        if constexpr (QT == 0) {
            const uint8_t* sc1p = static_cast<const uint8_t*>(w1_scales);
            const uint8_t* sc3p = static_cast<const uint8_t*>(w3_scales);
            const int g_base = k_base >> 4;
            constexpr int SC_PASSES = (N_ROWS * 16) / N_THR;
            #pragma unroll
            for (int p = 0; p < SC_PASSES; ++p) {
                const int idx = tid + p * N_THR;
                const int lr  = idx >> 4;
                const int lg  = idx & 15;
                const int gr  = blk_n0 + lr;
                s_sc1[idx] = (gr < I) ? nvfp4_group_scale(sc1p, gr, g_base + lg, k_tiles_nv, inv_div1) : 0.0f;
                s_sc3[idx] = (gr < I) ? nvfp4_group_scale(sc3p, gr, g_base + lg, k_tiles_nv, inv_div3) : 0.0f;
            }
        } else if constexpr (QT == 2) {
            const __half* sc1p = static_cast<const __half*>(w1_scales);
            const __half* sc3p = static_cast<const __half*>(w3_scales);
            const int g_base = k_base >> 5;
            constexpr int SC_PASSES = (N_ROWS * 4) / N_THR;
            #pragma unroll
            for (int p = 0; p < SC_PASSES; ++p) {
                const int idx = tid + p * N_THR;
                const int lr  = idx >> 2;
                const int lg  = idx & 3;
                const int gr  = blk_n0 + lr;
                s_sc1[idx] = (gr < I) ? __half2float(sc1p[static_cast<int64_t>(gr) * groups_q8 + g_base + lg]) : 0.0f;
                s_sc3[idx] = (gr < I) ? __half2float(sc3p[static_cast<int64_t>(gr) * groups_q8 + g_base + lg]) : 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int tk = 0; tk < N_TILES; ++tk) {
            const int k0 = k_base + tk * 16;
            uint32_t ag0, ag1, ag2, ag3, au0, au1, au2, au3;
            unpack_w_smem_mma<QT>(s_w1, s_sc1, lr0, lr1, tk, tid4, ag0, ag1, ag2, ag3);
            unpack_w_smem_mma<QT>(s_w3, s_sc3, lr0, lr1, tk, tid4, au0, au1, au2, au3);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int m_row = m_chunk_base + mt * 8 + gid;
                uint32_t b0 = 0u, b1 = 0u;
                if (m_row < M) {
                    const uint32_t* xp = reinterpret_cast<const uint32_t*>(x + static_cast<int64_t>(m_row) * K + k0);
                    b0 = xp[tid4];
                    b1 = xp[tid4 + 4];
                }
                mma_m16n8k16_bf16(g0[mt], g1[mt], g2[mt], g3[mt], ag0, ag1, ag2, ag3, b0, b1);
                mma_m16n8k16_bf16(u0[mt], u1[mt], u2[mt], u3[mt], au0, au1, au2, au3, b0, b1);
            }
        }
        __syncthreads();
    }

    auto store_sw = [&](int r, int c, float gv, float uv) {
        if (r < I && c < M) {
            out[static_cast<int64_t>(c) * I + r] = __float2bfloat16_rn(silu_f(gv) * uv);
        }
    };
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int c0 = m_chunk_base + mt * 8 + 2 * tid4;
        const int c1 = c0 + 1;
        store_sw(row0, c0, g0[mt], u0[mt]);
        store_sw(row0, c1, g1[mt], u1[mt]);
        store_sw(row1, c0, g2[mt], u2[mt]);
        store_sw(row1, c1, g3[mt], u3[mt]);
    }
}

template <bool ACCUM>
bool dispatch_mma_gemm(const __nv_bfloat16* x_ptr, const Weight& w, __nv_bfloat16* out_ptr,
                       int32_t M, bool need_rht16, WorkspaceArena& work, cudaStream_t stream) {
    int qt = -1;
    const void* wd = nullptr;
    const void* ws = nullptr;
    float inv_div  = 1.0f;
    if (w.qtype == QType::NVFP4) {
        qt = 0; wd = w.qdata; ws = w.scales;
        inv_div = w.weight_scale_divisor > 0.0f ? (1.0f / w.weight_scale_divisor) : 1.0f;
    } else if (w.qtype == QType::FP8_E4M3FN_ROW_BF16) {
        qt = 1; wd = w.qdata; ws = w.scales;
    } else if (w.qtype == QType::Q8_G32_FP16) {
        qt = 2; wd = w.qdata; ws = w.scales;
    } else if (w.qtype == QType::BF16) {
        qt = 3; wd = w.payload;
    } else {
        return false;
    }
    const int32_t N = w.n, K = w.k;
    const int32_t k_align = (qt == 0) ? 256 : (qt == 3) ? 64 : 128;
    if ((K % k_align) != 0) { return false; }

    auto scope = work.scope();
    const __nv_bfloat16* x_eff = x_ptr;
    if (need_rht16) {
        Tensor x_rht = work.alloc(DType::BF16, {K, M});
        const int64_t grps = static_cast<int64_t>(M) * (K / 16);
        rht16_input_kernel<<<static_cast<int>((grps + 255) / 256), 256, 0, stream>>>(
            x_ptr, static_cast<__nv_bfloat16*>(x_rht.data), K, M);
        x_eff = static_cast<const __nv_bfloat16*>(x_rht.data);
    }

    const int32_t total_steps = K / k_align;
    const bool use_2warp = (N <= 2048);
    const int32_t n_ctas = use_2warp ? ((N + 31) / 32) : ((N + 63) / 64);
    const int32_t mt_sel = (M <= 8) ? 1 : (M <= 16) ? 2 : 4;
    const int32_t gy_est = (M + mt_sel * 8 - 1) / (mt_sel * 8);
    int32_t split_k = 1;
    if (n_ctas * gy_est < 96 && total_steps >= 4) {
        const int32_t active_ctas = n_ctas * gy_est;
        split_k = (active_ctas <= 24) ? std::min(8, total_steps / 2)
                : (K >= 4096)         ? std::min(4, total_steps / 2)
                                      : std::min(2, total_steps / 2);
        split_k = std::max(1, split_k);
    }

    float* sp_ptr = nullptr;
    if (split_k > 1) {
        Tensor sp_t = work.alloc(DType::FP32, {N, M * split_k});
        sp_ptr = static_cast<float*>(sp_t.data);
    }

    auto launch_mt = [&](auto mt_tag) {
        constexpr int MT = decltype(mt_tag)::value;
        const int32_t gy = (M + MT * 8 - 1) / (MT * 8);
        if (use_2warp) {
            const dim3 block(64);
            const dim3 grid(n_ctas, gy, split_k);
            if (split_k > 1) {
                if (qt == 0) { mma_gemm_kernel<0, MT, 2, ACCUM, true><<<grid, block, 0, stream>>>(x_eff, wd, ws, inv_div, out_ptr, sp_ptr, N, K, M, split_k); }
                else if (qt == 1) { mma_gemm_kernel<1, MT, 2, ACCUM, true><<<grid, block, 0, stream>>>(x_eff, wd, ws, inv_div, out_ptr, sp_ptr, N, K, M, split_k); }
                else if (qt == 2) { mma_gemm_kernel<2, MT, 2, ACCUM, true><<<grid, block, 0, stream>>>(x_eff, wd, ws, inv_div, out_ptr, sp_ptr, N, K, M, split_k); }
                else { mma_gemm_kernel<3, MT, 2, ACCUM, true><<<grid, block, 0, stream>>>(x_eff, wd, ws, inv_div, out_ptr, sp_ptr, N, K, M, split_k); }
            } else {
                if (qt == 0) { mma_gemm_kernel<0, MT, 2, ACCUM, false><<<grid, block, 0, stream>>>(x_eff, wd, ws, inv_div, out_ptr, nullptr, N, K, M, 1); }
                else if (qt == 1) { mma_gemm_kernel<1, MT, 2, ACCUM, false><<<grid, block, 0, stream>>>(x_eff, wd, ws, inv_div, out_ptr, nullptr, N, K, M, 1); }
                else if (qt == 2) { mma_gemm_kernel<2, MT, 2, ACCUM, false><<<grid, block, 0, stream>>>(x_eff, wd, ws, inv_div, out_ptr, nullptr, N, K, M, 1); }
                else { mma_gemm_kernel<3, MT, 2, ACCUM, false><<<grid, block, 0, stream>>>(x_eff, wd, ws, inv_div, out_ptr, nullptr, N, K, M, 1); }
            }
        } else {
            const dim3 block(128);
            const dim3 grid(n_ctas, gy, split_k);
            if (split_k > 1) {
                if (qt == 0) { mma_gemm_kernel<0, MT, 4, ACCUM, true><<<grid, block, 0, stream>>>(x_eff, wd, ws, inv_div, out_ptr, sp_ptr, N, K, M, split_k); }
                else if (qt == 1) { mma_gemm_kernel<1, MT, 4, ACCUM, true><<<grid, block, 0, stream>>>(x_eff, wd, ws, inv_div, out_ptr, sp_ptr, N, K, M, split_k); }
                else if (qt == 2) { mma_gemm_kernel<2, MT, 4, ACCUM, true><<<grid, block, 0, stream>>>(x_eff, wd, ws, inv_div, out_ptr, sp_ptr, N, K, M, split_k); }
                else { mma_gemm_kernel<3, MT, 4, ACCUM, true><<<grid, block, 0, stream>>>(x_eff, wd, ws, inv_div, out_ptr, sp_ptr, N, K, M, split_k); }
            } else {
                if (qt == 0) { mma_gemm_kernel<0, MT, 4, ACCUM, false><<<grid, block, 0, stream>>>(x_eff, wd, ws, inv_div, out_ptr, nullptr, N, K, M, 1); }
                else if (qt == 1) { mma_gemm_kernel<1, MT, 4, ACCUM, false><<<grid, block, 0, stream>>>(x_eff, wd, ws, inv_div, out_ptr, nullptr, N, K, M, 1); }
                else if (qt == 2) { mma_gemm_kernel<2, MT, 4, ACCUM, false><<<grid, block, 0, stream>>>(x_eff, wd, ws, inv_div, out_ptr, nullptr, N, K, M, 1); }
                else { mma_gemm_kernel<3, MT, 4, ACCUM, false><<<grid, block, 0, stream>>>(x_eff, wd, ws, inv_div, out_ptr, nullptr, N, K, M, 1); }
            }
        }
    };

    if (M <= 8) { launch_mt(std::integral_constant<int, 1>{}); }
    else if (M <= 16) { launch_mt(std::integral_constant<int, 2>{}); }
    else { launch_mt(std::integral_constant<int, 4>{}); }

    if (split_k > 1) {
        const int64_t tot = static_cast<int64_t>(M) * N;
        splitk_reduce_bf16_kernel<ACCUM><<<static_cast<int>((tot + 255) / 256), 256, 0, stream>>>(
            sp_ptr, out_ptr, tot, split_k);
    }
    return true;
}

// ============================================================================
// 3. Fused ShortConv (K=3 for LFM2.5 / 24B-A2B, K=7 for LFM3)
// ============================================================================

template <int K_TAPS>
__global__ void short_conv_batched_kernel(const __nv_bfloat16* __restrict__ bcx,
                                          const __nv_bfloat16* __restrict__ conv_w,
                                          __nv_bfloat16* __restrict__ state_pool,
                                          __nv_bfloat16* __restrict__ state_ring,
                                          const int32_t* __restrict__ lane_ids,
                                          __nv_bfloat16* __restrict__ out,
                                          int32_t B, int32_t T, int32_t H) {
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (h >= H || b >= B) { return; }

    const int lane         = lane_ids[b];
    __nv_bfloat16* lane_st = state_pool + static_cast<int64_t>(lane) * (K_TAPS - 1) * H;
    __nv_bfloat16* lane_rg = (state_ring != nullptr)
                                 ? (state_ring + static_cast<int64_t>(lane) * kMaxVerifyTokens * (K_TAPS - 1) * H)
                                 : nullptr;

    float w[K_TAPS];
    #pragma unroll
    for (int k = 0; k < K_TAPS; ++k) { w[k] = __bfloat162float(conv_w[static_cast<int64_t>(k) * H + h]); }
    float st[K_TAPS - 1];
    #pragma unroll
    for (int k = 0; k < K_TAPS - 1; ++k) { st[k] = __bfloat162float(lane_st[static_cast<int64_t>(k) * H + h]); }

    for (int t = 0; t < T; ++t) {
        const int col = b * T + t;
        const __nv_bfloat16* col_ptr = bcx + static_cast<int64_t>(col) * (3 * H);
        const float bv = __bfloat162float(col_ptr[h]);
        const float cv = __bfloat162float(col_ptr[H + h]);
        const float xv = __bfloat162float(col_ptr[2 * H + h]);
        const float bx = bv * xv;

        float acc = w[K_TAPS - 1] * bx;
        #pragma unroll
        for (int k = 0; k < K_TAPS - 1; ++k) { acc += w[k] * st[k]; }
        out[static_cast<int64_t>(col) * H + h] = __float2bfloat16_rn(cv * acc);

        #pragma unroll
        for (int k = 0; k < K_TAPS - 2; ++k) { st[k] = st[k + 1]; }
        st[K_TAPS - 2] = bx;

        if (lane_rg != nullptr && t < kMaxVerifyTokens) {
            __nv_bfloat16* dst_t = lane_rg + static_cast<int64_t>(t) * (K_TAPS - 1) * H;
            #pragma unroll
            for (int k = 0; k < K_TAPS - 1; ++k) { dst_t[static_cast<int64_t>(k) * H + h] = __float2bfloat16_rn(st[k]); }
        }
    }

    #pragma unroll
    for (int k = 0; k < K_TAPS - 1; ++k) { lane_st[static_cast<int64_t>(k) * H + h] = __float2bfloat16_rn(st[k]); }
}

__global__ void short_conv_restore_ring_kernel(void* const* __restrict__ state_pools,
                                               const void* const* __restrict__ state_rings,
                                               const int32_t* __restrict__ lane_ids,
                                               const int32_t* __restrict__ acc_slots,
                                               int32_t num_conv_layers, int32_t B,
                                               int32_t state_taps, int32_t H) {
    const int cidx = blockIdx.z;
    const int b    = blockIdx.y;
    const int idx  = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot  = state_taps * H;
    if (cidx >= num_conv_layers || b >= B || idx >= tot) { return; }
    const int lane = lane_ids[b];
    const int slot = acc_slots[b];
    auto* dst       = static_cast<__nv_bfloat16*>(state_pools[cidx]) + static_cast<int64_t>(lane) * tot;
    const auto* src = static_cast<const __nv_bfloat16*>(state_rings[cidx]) +
                      (static_cast<int64_t>(lane) * kMaxVerifyTokens + slot) * tot;
    dst[idx] = src[idx];
}

template <int K_TAPS>
__global__ void short_conv_prefill_kernel(const __nv_bfloat16* __restrict__ bcx,
                                          const __nv_bfloat16* __restrict__ conv_w,
                                          __nv_bfloat16* __restrict__ lane_st,
                                          __nv_bfloat16* __restrict__ out,
                                          int32_t T, int32_t H) {
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= H) { return; }

    float w[K_TAPS];
    #pragma unroll
    for (int k = 0; k < K_TAPS; ++k) { w[k] = __bfloat162float(conv_w[static_cast<int64_t>(k) * H + h]); }
    float st[K_TAPS - 1];
    #pragma unroll
    for (int k = 0; k < K_TAPS - 1; ++k) { st[k] = __bfloat162float(lane_st[static_cast<int64_t>(k) * H + h]); }

    for (int t = 0; t < T; ++t) {
        const __nv_bfloat16* col_ptr = bcx + static_cast<int64_t>(t) * (3 * H);
        const float bv = __bfloat162float(col_ptr[h]);
        const float cv = __bfloat162float(col_ptr[H + h]);
        const float xv = __bfloat162float(col_ptr[2 * H + h]);
        const float bx = bv * xv;

        float acc = w[K_TAPS - 1] * bx;
        #pragma unroll
        for (int k = 0; k < K_TAPS - 1; ++k) { acc += w[k] * st[k]; }
        out[static_cast<int64_t>(t) * H + h] = __float2bfloat16_rn(cv * acc);

        #pragma unroll
        for (int k = 0; k < K_TAPS - 2; ++k) { st[k] = st[k + 1]; }
        st[K_TAPS - 2] = bx;
    }

    #pragma unroll
    for (int k = 0; k < K_TAPS - 1; ++k) { lane_st[static_cast<int64_t>(k) * H + h] = __float2bfloat16_rn(st[k]); }
}

// ============================================================================
// 4. Fused QK-RMSNorm + RoPE + Paged KV Append (BF16, FP8, and Q4!)
// ============================================================================

__global__ void qk_norm_rope_kv_append_kernel(
    __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ q_norm,
    const __nv_bfloat16* __restrict__ k_norm,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ block_tables,
    int32_t max_pages_per_lane,
    const int32_t* __restrict__ lane_ids,
    void* __restrict__ k_pages,
    void* __restrict__ v_pages,
    float* __restrict__ k_scales,
    float* __restrict__ v_scales,
    int32_t kv_fmt, // 0=BF16, 1=FP8, 2=Q4
    int32_t B, int32_t T, int32_t Hq, int32_t Hkv, int32_t D,
    float norm_eps, float rope_theta, int32_t rot_dim, int32_t neox_style) {

    const int col = blockIdx.x;
    const int h   = blockIdx.y;
    if (col >= B * T) { return; }

    const int pos      = positions[col];
    const int lane     = threadIdx.x; // 0..31
    const int half_d   = D >> 1;
    const int rot_half = rot_dim >> 1;
    const int elems    = D >> 5;

    if (h < Hq) {
        __nv_bfloat16* qh = q + static_cast<int64_t>(col) * (Hq * D) + h * D;
        float vals[4];
        float sq = 0.0f;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            if (e < elems) {
                const int d = lane + e * 32;
                const float x = __bfloat162float(qh[d]);
                vals[e] = x;
                sq += x * x;
            }
        }
        const float inv = rsqrtf(warp_allreduce_sum(sq) / static_cast<float>(D) + norm_eps);
        __shared__ float s_buf[128];
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            if (e < elems) {
                const int d = lane + e * 32;
                s_buf[d] = vals[e] * inv * __bfloat162float(q_norm[d]);
            }
        }
        __syncwarp();
        for (int pair = lane; pair < half_d; pair += 32) {
            float c = 1.0f, s = 0.0f;
            if (pair < rot_half) {
                const float inv_freq = powf(rope_theta, -2.0f * static_cast<float>(pair) / static_cast<float>(D));
                __sincosf(static_cast<float>(pos) * inv_freq, &s, &c);
            }
            if (neox_style) {
                const float x1 = s_buf[pair];
                const float x2 = s_buf[pair + half_d];
                qh[pair]          = __float2bfloat16_rn(x1 * c - x2 * s);
                qh[pair + half_d] = __float2bfloat16_rn(x2 * c + x1 * s);
            } else {
                const float x1 = s_buf[2 * pair];
                const float x2 = s_buf[2 * pair + 1];
                qh[2 * pair]     = __float2bfloat16_rn(x1 * c - x2 * s);
                qh[2 * pair + 1] = __float2bfloat16_rn(x2 * c + x1 * s);
            }
        }
    } else {
        const int hkv = h - Hq;
        if (hkv >= Hkv) { return; }
        const int b      = col / T;
        const int lid    = lane_ids[b];
        const int pg_idx = pos / kPageTokens;
        const int pg_off = pos % kPageTokens;
        const int phys   = block_tables[lid * max_pages_per_lane + pg_idx];

        const __nv_bfloat16* kh = k + static_cast<int64_t>(col) * (Hkv * D) + hkv * D;
        const __nv_bfloat16* vh = v + static_cast<int64_t>(col) * (Hkv * D) + hkv * D;

        float vals[4];
        float sq = 0.0f;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            if (e < elems) {
                const int d = lane + e * 32;
                const float x = __bfloat162float(kh[d]);
                vals[e] = x;
                sq += x * x;
            }
        }
        const float inv = rsqrtf(warp_allreduce_sum(sq) / static_cast<float>(D) + norm_eps);
        __shared__ float s_k[128];
        __shared__ float s_krot[128];
        __shared__ float s_v[128];
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            if (e < elems) {
                const int d = lane + e * 32;
                s_k[d] = vals[e] * inv * __bfloat162float(k_norm[d]);
                s_v[d] = __bfloat162float(vh[d]);
            }
        }
        __syncwarp();
        for (int pair = lane; pair < half_d; pair += 32) {
            float c = 1.0f, s = 0.0f;
            if (pair < rot_half) {
                const float inv_freq = powf(rope_theta, -2.0f * static_cast<float>(pair) / static_cast<float>(D));
                __sincosf(static_cast<float>(pos) * inv_freq, &s, &c);
            }
            if (neox_style) {
                const float x1 = s_k[pair];
                const float x2 = s_k[pair + half_d];
                s_krot[pair]          = x1 * c - x2 * s;
                s_krot[pair + half_d] = x2 * c + x1 * s;
            } else {
                const float x1 = s_k[2 * pair];
                const float x2 = s_k[2 * pair + 1];
                s_krot[2 * pair]     = x1 * c - x2 * s;
                s_krot[2 * pair + 1] = x2 * c + x1 * s;
            }
        }
        __syncwarp();

        const int64_t slot_base = (static_cast<int64_t>(phys) * Hkv + hkv) * kPageTokens + pg_off;
        if (kv_fmt == 1) { // FP8
            float k_amax = 0.0f, v_amax = 0.0f;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                if (e < elems) {
                    const int d = lane + e * 32;
                    k_amax = fmaxf(k_amax, fabsf(s_krot[d]));
                    v_amax = fmaxf(v_amax, fabsf(s_v[d]));
                }
            }
            const float ks = fmaxf(warp_allreduce_max(k_amax) / 448.0f, 1e-12f);
            const float vs = fmaxf(warp_allreduce_max(v_amax) / 448.0f, 1e-12f);
            if (lane == 0) { k_scales[slot_base] = ks; v_scales[slot_base] = vs; }
            uint8_t* kp = static_cast<uint8_t*>(k_pages) + slot_base * D;
            uint8_t* vp = static_cast<uint8_t*>(v_pages) + slot_base * D;
            const float iks = 1.0f / ks, ivs = 1.0f / vs;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                if (e < elems) {
                    const int d = lane + e * 32;
                    kp[d] = f32_to_fp8_e4m3(s_krot[d] * iks);
                    vp[d] = f32_to_fp8_e4m3(s_v[d] * ivs);
                }
            }
        } else if (kv_fmt == 2) { // Q4 symmetric [-7..+7] packed 2 per byte (bias +8 -> 1..15)
            float k_amax = 0.0f, v_amax = 0.0f;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                if (e < elems) {
                    const int d = lane + e * 32;
                    k_amax = fmaxf(k_amax, fabsf(s_krot[d]));
                    v_amax = fmaxf(v_amax, fabsf(s_v[d]));
                }
            }
            const float ks = fmaxf(warp_allreduce_max(k_amax) / 7.0f, 1e-12f);
            const float vs = fmaxf(warp_allreduce_max(v_amax) / 7.0f, 1e-12f);
            if (lane == 0) { k_scales[slot_base] = ks; v_scales[slot_base] = vs; }
            uint8_t* kp = static_cast<uint8_t*>(k_pages) + slot_base * (D >> 1);
            uint8_t* vp = static_cast<uint8_t*>(v_pages) + slot_base * (D >> 1);
            const float iks = 1.0f / ks, ivs = 1.0f / vs;
            for (int p = lane; p < half_d; p += 32) {
                const int k0 = max(-7, min(7, __float2int_rn(s_krot[2 * p] * iks)));
                const int k1 = max(-7, min(7, __float2int_rn(s_krot[2 * p + 1] * iks)));
                const int v0 = max(-7, min(7, __float2int_rn(s_v[2 * p] * ivs)));
                const int v1 = max(-7, min(7, __float2int_rn(s_v[2 * p + 1] * ivs)));
                kp[p] = static_cast<uint8_t>(((k0 + 8) & 0xF) | (((k1 + 8) & 0xF) << 4));
                vp[p] = static_cast<uint8_t>(((v0 + 8) & 0xF) | (((v1 + 8) & 0xF) << 4));
            }
        } else { // BF16
            __nv_bfloat16* kp = static_cast<__nv_bfloat16*>(k_pages) + slot_base * D;
            __nv_bfloat16* vp = static_cast<__nv_bfloat16*>(v_pages) + slot_base * D;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                if (e < elems) {
                    const int d = lane + e * 32;
                    kp[d] = __float2bfloat16_rn(s_krot[d]);
                    vp[d] = vh[d];
                }
            }
        }
    }
}

// ============================================================================
// 5. Ultra-Fast Page-Tiled GQA + Multi-Lane Shared-Prefix FlashDecoding & FlashPrefill
//    (100% Coalesced 128B loads, 4x GQA reuse, B*4x shared-prefix reuse, fast exp2f!)
// ============================================================================

template <int HEAD_DIM, int KV_FMT>
__device__ __forceinline__ void load_kv_tile16_smem(
    int32_t pg, int32_t tok_off, int32_t hkv, int32_t Hkv,
    const void* __restrict__ k_pages, const void* __restrict__ v_pages,
    const float* __restrict__ k_scales, const float* __restrict__ v_scales,
    float* __restrict__ s_k, float* __restrict__ s_v) {
    // 128 threads cooperatively load 16 consecutive tokens [tok_off .. tok_off+15] of a 64-token KV page.
    constexpr int D_PAD = HEAD_DIM + 4;
    const int tid       = threadIdx.x; // 0..127
    const int tok       = tid >> 3;    // 0..15
    const int chunk     = tid & 7;     // 0..7
    const int64_t slot_base = (static_cast<int64_t>(pg) * Hkv + hkv) * kPageTokens + (tok_off + tok);

    if constexpr (HEAD_DIM == 64) {
        const int d0   = chunk << 3; // 8 elements per thread
        float* dk      = s_k + tok * D_PAD + d0;
        float* dv      = s_v + tok * D_PAD + d0;
        if constexpr (KV_FMT == 1) { // FP8: 8 bytes (uint2) per thread = 1024B coalesced
            const float ks = k_scales[slot_base];
            const float vs = v_scales[slot_base];
            const uint2 kw = reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(k_pages) + slot_base * 64)[chunk];
            const uint2 vw = reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(v_pages) + slot_base * 64)[chunk];
            const float2 k0 = fp8x2_to_f32x2(kw.x & 0xFFFFu), k1 = fp8x2_to_f32x2(kw.x >> 16);
            const float2 k2 = fp8x2_to_f32x2(kw.y & 0xFFFFu), k3 = fp8x2_to_f32x2(kw.y >> 16);
            const float2 v0 = fp8x2_to_f32x2(vw.x & 0xFFFFu), v1 = fp8x2_to_f32x2(vw.x >> 16);
            const float2 v2 = fp8x2_to_f32x2(vw.y & 0xFFFFu), v3 = fp8x2_to_f32x2(vw.y >> 16);
            dk[0] = k0.x * ks; dk[1] = k0.y * ks; dk[2] = k1.x * ks; dk[3] = k1.y * ks;
            dk[4] = k2.x * ks; dk[5] = k2.y * ks; dk[6] = k3.x * ks; dk[7] = k3.y * ks;
            dv[0] = v0.x * vs; dv[1] = v0.y * vs; dv[2] = v1.x * vs; dv[3] = v1.y * vs;
            dv[4] = v2.x * vs; dv[5] = v2.y * vs; dv[6] = v3.x * vs; dv[7] = v3.y * vs;
        } else if constexpr (KV_FMT == 2) { // Q4: 4 bytes (uint32) per thread = 512B coalesced
            const float ks = k_scales[slot_base];
            const float vs = v_scales[slot_base];
            const uint32_t kw = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(k_pages) + slot_base * 32)[chunk];
            const uint32_t vw = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(v_pages) + slot_base * 32)[chunk];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t kb = (kw >> (i * 8)) & 0xFFu;
                const uint32_t vb = (vw >> (i * 8)) & 0xFFu;
                dk[2 * i]     = float(int(kb & 0xFu) - 8) * ks;
                dk[2 * i + 1] = float(int(kb >> 4) - 8) * ks;
                dv[2 * i]     = float(int(vb & 0xFu) - 8) * vs;
                dv[2 * i + 1] = float(int(vb >> 4) - 8) * vs;
            }
        } else { // BF16: 16 bytes (uint4) per thread = 2048B coalesced
            const uint4 kw = reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(k_pages) + slot_base * 64)[chunk];
            const uint4 vw = reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(v_pages) + slot_base * 64)[chunk];
            const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kw);
            const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vw);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 kf = __bfloat1622float2(kb[i]);
                const float2 vf = __bfloat1622float2(vb[i]);
                dk[2 * i] = kf.x; dk[2 * i + 1] = kf.y;
                dv[2 * i] = vf.x; dv[2 * i + 1] = vf.y;
            }
        }
    } else { // HEAD_DIM == 128: 16 elements per thread
        const int d0 = chunk << 4;
        float* dk    = s_k + tok * D_PAD + d0;
        float* dv    = s_v + tok * D_PAD + d0;
        if constexpr (KV_FMT == 1) { // FP8: 16 bytes (uint4) per thread
            const float ks = k_scales[slot_base];
            const float vs = v_scales[slot_base];
            const uint4 kw = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(k_pages) + slot_base * 128)[chunk];
            const uint4 vw = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(v_pages) + slot_base * 128)[chunk];
            const uint32_t kws[4] = {kw.x, kw.y, kw.z, kw.w};
            const uint32_t vws[4] = {vw.x, vw.y, vw.z, vw.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 ka = fp8x2_to_f32x2(kws[i] & 0xFFFFu), kb = fp8x2_to_f32x2(kws[i] >> 16);
                const float2 va = fp8x2_to_f32x2(vws[i] & 0xFFFFu), vb = fp8x2_to_f32x2(vws[i] >> 16);
                dk[4 * i + 0] = ka.x * ks; dk[4 * i + 1] = ka.y * ks; dk[4 * i + 2] = kb.x * ks; dk[4 * i + 3] = kb.y * ks;
                dv[4 * i + 0] = va.x * vs; dv[4 * i + 1] = va.y * vs; dv[4 * i + 2] = vb.x * vs; dv[4 * i + 3] = vb.y * vs;
            }
        } else if constexpr (KV_FMT == 2) { // Q4: 8 bytes (uint2) per thread
            const float ks = k_scales[slot_base];
            const float vs = v_scales[slot_base];
            const uint2 kw = reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(k_pages) + slot_base * 64)[chunk];
            const uint2 vw = reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(v_pages) + slot_base * 64)[chunk];
            const uint32_t kws[2] = {kw.x, kw.y};
            const uint32_t vws[2] = {vw.x, vw.y};
            #pragma unroll
            for (int w = 0; w < 2; ++w) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t kb = (kws[w] >> (i * 8)) & 0xFFu;
                    const uint32_t vb = (vws[w] >> (i * 8)) & 0xFFu;
                    dk[w * 8 + 2 * i]     = float(int(kb & 0xFu) - 8) * ks;
                    dk[w * 8 + 2 * i + 1] = float(int(kb >> 4) - 8) * ks;
                    dv[w * 8 + 2 * i]     = float(int(vb & 0xFu) - 8) * vs;
                    dv[w * 8 + 2 * i + 1] = float(int(vb >> 4) - 8) * vs;
                }
            }
        } else { // BF16: 2 x uint4 (32 bytes) per thread
            const uint4* kp = reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(k_pages) + slot_base * 128) + chunk * 2;
            const uint4* vp = reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(v_pages) + slot_base * 128) + chunk * 2;
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const uint4 kw = kp[u], vw = vp[u];
                const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kw);
                const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vw);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 kf = __bfloat1622float2(kb[i]);
                    const float2 vf = __bfloat1622float2(vb[i]);
                    dk[u * 8 + 2 * i] = kf.x; dk[u * 8 + 2 * i + 1] = kf.y;
                    dv[u * 8 + 2 * i] = vf.x; dv[u * 8 + 2 * i + 1] = vf.y;
                }
            }
        }
    }
}

// 256-thread cooperative loader: loads 32 consecutive tokens [tok_off .. tok_off+31] of a 64-token KV page!
template <int HEAD_DIM, int KV_FMT>
__device__ __forceinline__ void load_kv_tile32_smem(
    int32_t pg, int32_t tok_off, int32_t hkv, int32_t Hkv,
    const void* __restrict__ k_pages, const void* __restrict__ v_pages,
    const float* __restrict__ k_scales, const float* __restrict__ v_scales,
    float* __restrict__ s_k, float* __restrict__ s_v) {
    constexpr int D_PAD = HEAD_DIM + 4;
    const int tid       = threadIdx.x; // 0..255
    const int tok       = tid >> 3;    // 0..31
    const int chunk     = tid & 7;     // 0..7
    const int64_t slot_base = (static_cast<int64_t>(pg) * Hkv + hkv) * kPageTokens + (tok_off + tok);

    if constexpr (HEAD_DIM == 64) {
        const int d0 = chunk << 3;
        float* dk    = s_k + tok * D_PAD + d0;
        float* dv    = s_v + tok * D_PAD + d0;
        if constexpr (KV_FMT == 1) {
            const float ks = k_scales[slot_base], vs = v_scales[slot_base];
            const uint2 kw = reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(k_pages) + slot_base * 64)[chunk];
            const uint2 vw = reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(v_pages) + slot_base * 64)[chunk];
            const float2 k0 = fp8x2_to_f32x2(kw.x & 0xFFFFu), k1 = fp8x2_to_f32x2(kw.x >> 16);
            const float2 k2 = fp8x2_to_f32x2(kw.y & 0xFFFFu), k3 = fp8x2_to_f32x2(kw.y >> 16);
            const float2 v0 = fp8x2_to_f32x2(vw.x & 0xFFFFu), v1 = fp8x2_to_f32x2(vw.x >> 16);
            const float2 v2 = fp8x2_to_f32x2(vw.y & 0xFFFFu), v3 = fp8x2_to_f32x2(vw.y >> 16);
            dk[0] = k0.x * ks; dk[1] = k0.y * ks; dk[2] = k1.x * ks; dk[3] = k1.y * ks;
            dk[4] = k2.x * ks; dk[5] = k2.y * ks; dk[6] = k3.x * ks; dk[7] = k3.y * ks;
            dv[0] = v0.x * vs; dv[1] = v0.y * vs; dv[2] = v1.x * vs; dv[3] = v1.y * vs;
            dv[4] = v2.x * vs; dv[5] = v2.y * vs; dv[6] = v3.x * vs; dv[7] = v3.y * vs;
        } else if constexpr (KV_FMT == 2) {
            const float ks = k_scales[slot_base], vs = v_scales[slot_base];
            const uint32_t kw = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(k_pages) + slot_base * 32)[chunk];
            const uint32_t vw = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(v_pages) + slot_base * 32)[chunk];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t kb = (kw >> (i * 8)) & 0xFFu;
                const uint32_t vb = (vw >> (i * 8)) & 0xFFu;
                dk[2 * i]     = float(int(kb & 0xFu) - 8) * ks;
                dk[2 * i + 1] = float(int(kb >> 4) - 8) * ks;
                dv[2 * i]     = float(int(vb & 0xFu) - 8) * vs;
                dv[2 * i + 1] = float(int(vb >> 4) - 8) * vs;
            }
        } else {
            const uint4 kw = reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(k_pages) + slot_base * 64)[chunk];
            const uint4 vw = reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(v_pages) + slot_base * 64)[chunk];
            const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kw);
            const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vw);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 kf = __bfloat1622float2(kb[i]), vf = __bfloat1622float2(vb[i]);
                dk[2 * i] = kf.x; dk[2 * i + 1] = kf.y;
                dv[2 * i] = vf.x; dv[2 * i + 1] = vf.y;
            }
        }
    } else {
        const int d0 = chunk << 4;
        float* dk    = s_k + tok * D_PAD + d0;
        float* dv    = s_v + tok * D_PAD + d0;
        if constexpr (KV_FMT == 1) {
            const float ks = k_scales[slot_base], vs = v_scales[slot_base];
            const uint4 kw = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(k_pages) + slot_base * 128)[chunk];
            const uint4 vw = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(v_pages) + slot_base * 128)[chunk];
            const uint32_t kws[4] = {kw.x, kw.y, kw.z, kw.w};
            const uint32_t vws[4] = {vw.x, vw.y, vw.z, vw.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 ka = fp8x2_to_f32x2(kws[i] & 0xFFFFu), kb = fp8x2_to_f32x2(kws[i] >> 16);
                const float2 va = fp8x2_to_f32x2(vws[i] & 0xFFFFu), vb = fp8x2_to_f32x2(vws[i] >> 16);
                dk[4 * i + 0] = ka.x * ks; dk[4 * i + 1] = ka.y * ks; dk[4 * i + 2] = kb.x * ks; dk[4 * i + 3] = kb.y * ks;
                dv[4 * i + 0] = va.x * vs; dv[4 * i + 1] = va.y * vs; dv[4 * i + 2] = vb.x * vs; dv[4 * i + 3] = vb.y * vs;
            }
        } else if constexpr (KV_FMT == 2) {
            const float ks = k_scales[slot_base], vs = v_scales[slot_base];
            const uint2 kw = reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(k_pages) + slot_base * 64)[chunk];
            const uint2 vw = reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(v_pages) + slot_base * 64)[chunk];
            const uint32_t kws[2] = {kw.x, kw.y};
            const uint32_t vws[2] = {vw.x, vw.y};
            #pragma unroll
            for (int w = 0; w < 2; ++w) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t kb = (kws[w] >> (i * 8)) & 0xFFu;
                    const uint32_t vb = (vws[w] >> (i * 8)) & 0xFFu;
                    dk[w * 8 + 2 * i]     = float(int(kb & 0xFu) - 8) * ks;
                    dk[w * 8 + 2 * i + 1] = float(int(kb >> 4) - 8) * ks;
                    dv[w * 8 + 2 * i]     = float(int(vb & 0xFu) - 8) * vs;
                    dv[w * 8 + 2 * i + 1] = float(int(vb >> 4) - 8) * vs;
                }
            }
        } else {
            const uint4* kp = reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(k_pages) + slot_base * 128) + chunk * 2;
            const uint4* vp = reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(v_pages) + slot_base * 128) + chunk * 2;
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const uint4 kw = kp[u], vw = vp[u];
                const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kw);
                const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vw);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 kf = __bfloat1622float2(kb[i]), vf = __bfloat1622float2(vb[i]);
                    dk[u * 8 + 2 * i] = kf.x; dk[u * 8 + 2 * i + 1] = kf.y;
                    dv[u * 8 + 2 * i] = vf.x; dv[u * 8 + 2 * i + 1] = vf.y;
                }
            }
        }
    }
}

// ZERO-STACK 1-Head-Per-Warp Shared-Prefix FlashDecoding (NWARPS=4 -> 16-tok tile; NWARPS=8 -> 32-tok tile)
// Used for B=1 (4 warps, 4 heads) and B=2 (8 warps, 8 heads) — 0 bytes stack, ~38 registers, 100% occupancy!
template <int HEAD_DIM, int KV_FMT, int NWARPS>
__global__ void paged_attn_splitk_1hpw_kernel(
    const __nv_bfloat16* __restrict__ q,
    const int32_t* __restrict__ block_tables,
    int32_t max_pages_per_lane,
    const int32_t* __restrict__ lane_ids,
    const int32_t* __restrict__ seq_lens,
    const void* __restrict__ k_pages,
    const void* __restrict__ v_pages,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int32_t B, int32_t Hq, int32_t Hkv,
    int32_t sliding_window, int32_t num_splits) {

    constexpr int TILE  = (NWARPS == 8) ? 32 : 16;
    constexpr int D_PAD = HEAD_DIM + 4;
    constexpr int ELEMS = HEAD_DIM / 32;
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2   = 0.6931471805599453f;

    __shared__ float s_k[TILE * D_PAD];
    __shared__ float s_v[TILE * D_PAD];
    __shared__ int32_t s_lids[16];
    __shared__ int32_t s_kv_start[16];
    __shared__ int32_t s_kv_end[16];

    const int split = blockIdx.x;
    const int hkv   = blockIdx.y;
    const int z_blk = blockIdx.z;
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int gqa   = Hq / Hkv;

    if (tid < B) {
        s_lids[tid]     = lane_ids[tid];
        const int ke    = seq_lens[tid];
        s_kv_end[tid]   = ke;
        s_kv_start[tid] = (sliding_window > 0 && ke > sliding_window) ? (ke - sliding_window) : 0;
    }
    __syncthreads();

    int min_ks = s_kv_start[0], max_ke = s_kv_end[0];
    for (int b = 1; b < B; ++b) {
        min_ks = min(min_ks, s_kv_start[b]);
        max_ke = max(max_ke, s_kv_end[b]);
    }
    const int min_pg = min_ks / kPageTokens;
    const int max_pg = (max_ke + kPageTokens - 1) / kPageTokens;
    const int span   = max_pg - min_pg;
    const int pps    = (span + num_splits - 1) / num_splits;
    const int p_beg  = min_pg + split * pps;
    const int p_end  = min(max_pg, p_beg + pps);

    const int total_heads = B * gqa;
    const int h_idx       = z_blk * NWARPS + wid;
    const bool active     = (h_idx < total_heads);
    const int my_b        = active ? (h_idx / gqa) : 0;
    const int my_hq       = active ? (hkv * gqa + (h_idx - my_b * gqa)) : 0;
    const float scale2    = rsqrtf(static_cast<float>(HEAD_DIM)) * kLog2E;

    float q_reg[ELEMS], o_reg[ELEMS];
    float m_val = -1e30f, l_val = 0.0f;
    if (active) {
        const __nv_bfloat16* qp = q + (static_cast<int64_t>(my_b) * Hq + my_hq) * HEAD_DIM;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
            q_reg[e] = __bfloat162float(qp[lane * ELEMS + e]) * scale2;
            o_reg[e] = 0.0f;
        }
    }

    auto load_tile = [&](int pg, int sub) {
        if constexpr (NWARPS == 8) {
            load_kv_tile32_smem<HEAD_DIM, KV_FMT>(pg, sub, hkv, Hkv, k_pages, v_pages, k_scales, v_scales, s_k, s_v);
        } else {
            load_kv_tile16_smem<HEAD_DIM, KV_FMT>(pg, sub, hkv, Hkv, k_pages, v_pages, k_scales, v_scales, s_k, s_v);
        }
    };

    if (p_beg < p_end) {
        for (int pg_idx = p_beg; pg_idx < p_end; ++pg_idx) {
            const int pg_pos0 = pg_idx * kPageTokens;
            const int pg0     = block_tables[s_lids[0] * max_pages_per_lane + pg_idx];
            bool all_shared   = (B > 1);
            if (all_shared) {
                for (int b = 0; b < B; ++b) {
                    if (pg_pos0 < s_kv_start[b] || pg_pos0 + kPageTokens > s_kv_end[b] ||
                        block_tables[s_lids[b] * max_pages_per_lane + pg_idx] != pg0) {
                        all_shared = false; break;
                    }
                }
            }
            if (B == 1) {
                if (pg_pos0 >= s_kv_end[0] || pg_pos0 + kPageTokens <= s_kv_start[0]) { continue; }
                for (int sub = 0; sub < kPageTokens; sub += TILE) {
                    const int sub_pos0 = pg_pos0 + sub;
                    if (sub_pos0 >= s_kv_end[0] || sub_pos0 + TILE <= s_kv_start[0]) { continue; }
                    load_tile(pg0, sub);
                    __syncthreads();
                    if (active) {
                        const int t_beg = max(0, s_kv_start[0] - sub_pos0);
                        const int t_end = min(TILE, s_kv_end[0] - sub_pos0);
                        for (int tok = t_beg; tok < t_end; ++tok) {
                            const float* tk = s_k + tok * D_PAD + lane * ELEMS;
                            const float* tv = s_v + tok * D_PAD + lane * ELEMS;
                            float dot = 0.0f;
                            #pragma unroll
                            for (int e = 0; e < ELEMS; ++e) { dot += q_reg[e] * tk[e]; }
                            dot = warp_allreduce_sum(dot);
                            const float m_new = fmaxf(m_val, dot);
                            const float eo    = exp2f(m_val - m_new);
                            const float ec    = exp2f(dot - m_new);
                            l_val = l_val * eo + ec;
                            #pragma unroll
                            for (int e = 0; e < ELEMS; ++e) { o_reg[e] = o_reg[e] * eo + ec * tv[e]; }
                            m_val = m_new;
                        }
                    }
                    __syncthreads();
                }
            } else if (all_shared) {
                for (int sub = 0; sub < kPageTokens; sub += TILE) {
                    load_tile(pg0, sub);
                    __syncthreads();
                    if (active) {
                        for (int tok = 0; tok < TILE; ++tok) {
                            const float* tk = s_k + tok * D_PAD + lane * ELEMS;
                            const float* tv = s_v + tok * D_PAD + lane * ELEMS;
                            float dot = 0.0f;
                            #pragma unroll
                            for (int e = 0; e < ELEMS; ++e) { dot += q_reg[e] * tk[e]; }
                            dot = warp_allreduce_sum(dot);
                            const float m_new = fmaxf(m_val, dot);
                            const float eo    = exp2f(m_val - m_new);
                            const float ec    = exp2f(dot - m_new);
                            l_val = l_val * eo + ec;
                            #pragma unroll
                            for (int e = 0; e < ELEMS; ++e) { o_reg[e] = o_reg[e] * eo + ec * tv[e]; }
                            m_val = m_new;
                        }
                    }
                    __syncthreads();
                }
            } else {
                const int b_lo = (z_blk * NWARPS) / gqa;
                const int b_hi = min(B - 1, (z_blk * NWARPS + NWARPS - 1) / gqa);
                for (int b = b_lo; b <= b_hi; ++b) {
                    if (pg_pos0 >= s_kv_end[b] || pg_pos0 + kPageTokens <= s_kv_start[b]) { continue; }
                    const int pgb = block_tables[s_lids[b] * max_pages_per_lane + pg_idx];
                    for (int sub = 0; sub < kPageTokens; sub += TILE) {
                        const int sub_pos0 = pg_pos0 + sub;
                        if (sub_pos0 >= s_kv_end[b] || sub_pos0 + TILE <= s_kv_start[b]) { continue; }
                        load_tile(pgb, sub);
                        __syncthreads();
                        if (active && my_b == b) {
                            const int t_beg = max(0, s_kv_start[b] - sub_pos0);
                            const int t_end = min(TILE, s_kv_end[b] - sub_pos0);
                            for (int tok = t_beg; tok < t_end; ++tok) {
                                const float* tk = s_k + tok * D_PAD + lane * ELEMS;
                                const float* tv = s_v + tok * D_PAD + lane * ELEMS;
                                float dot = 0.0f;
                                #pragma unroll
                                for (int e = 0; e < ELEMS; ++e) { dot += q_reg[e] * tk[e]; }
                                dot = warp_allreduce_sum(dot);
                                const float m_new = fmaxf(m_val, dot);
                                const float eo    = exp2f(m_val - m_new);
                                const float ec    = exp2f(dot - m_new);
                                l_val = l_val * eo + ec;
                                #pragma unroll
                                for (int e = 0; e < ELEMS; ++e) { o_reg[e] = o_reg[e] * eo + ec * tv[e]; }
                                m_val = m_new;
                            }
                        }
                        __syncthreads();
                    }
                }
            }
        }
    }

    if (active) {
        const int64_t meta_idx = (static_cast<int64_t>(my_b) * Hq + my_hq) * num_splits + split;
        if (lane == 0) {
            partial_m[meta_idx] = (l_val > 0.0f) ? (m_val * kLn2) : -1e30f;
            partial_l[meta_idx] = l_val;
        }
        float* dst_o = partial_o + meta_idx * HEAD_DIM;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) { dst_o[lane * ELEMS + e] = o_reg[e]; }
    }
}

// ZERO-STACK 2-Head-Per-Warp Shared-Prefix FlashDecoding (8 warps = 16 heads/CTA, 32-tok tile, 0B stack!)
// Used for B=3..16: 16 heads share every SMEM tile, grid.z = ceil(B*gqa / 16) hits GB10 L2 across z-slices!
template <int HEAD_DIM, int KV_FMT>
__global__ void paged_attn_splitk_2hpw_kernel(
    const __nv_bfloat16* __restrict__ q,
    const int32_t* __restrict__ block_tables,
    int32_t max_pages_per_lane,
    const int32_t* __restrict__ lane_ids,
    const int32_t* __restrict__ seq_lens,
    const void* __restrict__ k_pages,
    const void* __restrict__ v_pages,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int32_t B, int32_t Hq, int32_t Hkv,
    int32_t sliding_window, int32_t num_splits) {

    constexpr int TILE  = 32;
    constexpr int D_PAD = HEAD_DIM + 4;
    constexpr int ELEMS = HEAD_DIM / 32;
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2   = 0.6931471805599453f;

    __shared__ float s_k[TILE * D_PAD];
    __shared__ float s_v[TILE * D_PAD];
    __shared__ int32_t s_lids[16];
    __shared__ int32_t s_kv_start[16];
    __shared__ int32_t s_kv_end[16];

    const int split = blockIdx.x;
    const int hkv   = blockIdx.y;
    const int z_blk = blockIdx.z;
    const int tid   = threadIdx.x; // 256 threads = 8 warps
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int gqa   = Hq / Hkv;

    if (tid < B) {
        s_lids[tid]     = lane_ids[tid];
        const int ke    = seq_lens[tid];
        s_kv_end[tid]   = ke;
        s_kv_start[tid] = (sliding_window > 0 && ke > sliding_window) ? (ke - sliding_window) : 0;
    }
    __syncthreads();

    int min_ks = s_kv_start[0], max_ke = s_kv_end[0];
    for (int b = 1; b < B; ++b) {
        min_ks = min(min_ks, s_kv_start[b]);
        max_ke = max(max_ke, s_kv_end[b]);
    }
    const int min_pg = min_ks / kPageTokens;
    const int max_pg = (max_ke + kPageTokens - 1) / kPageTokens;
    const int span   = max_pg - min_pg;
    const int pps    = (span + num_splits - 1) / num_splits;
    const int p_beg  = min_pg + split * pps;
    const int p_end  = min(max_pg, p_beg + pps);

    const int total_heads = B * gqa;
    const int h0_idx = z_blk * 16 + wid;
    const int h1_idx = h0_idx + 8;
    const bool act0  = (h0_idx < total_heads);
    const bool act1  = (h1_idx < total_heads);
    const int b0 = act0 ? (h0_idx / gqa) : 0;
    const int b1 = act1 ? (h1_idx / gqa) : 0;
    const int hq0 = act0 ? (hkv * gqa + (h0_idx - b0 * gqa)) : 0;
    const int hq1 = act1 ? (hkv * gqa + (h1_idx - b1 * gqa)) : 0;
    const float scale2 = rsqrtf(static_cast<float>(HEAD_DIM)) * kLog2E;

    float q0[ELEMS], q1[ELEMS], o0[ELEMS], o1[ELEMS];
    float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
    if (act0) {
        const __nv_bfloat16* qp = q + (static_cast<int64_t>(b0) * Hq + hq0) * HEAD_DIM;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) { q0[e] = __bfloat162float(qp[lane * ELEMS + e]) * scale2; o0[e] = 0.0f; }
    }
    if (act1) {
        const __nv_bfloat16* qp = q + (static_cast<int64_t>(b1) * Hq + hq1) * HEAD_DIM;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) { q1[e] = __bfloat162float(qp[lane * ELEMS + e]) * scale2; o1[e] = 0.0f; }
    }

    const int b_lo = (z_blk * 16) / gqa;
    const int b_hi = min(B - 1, (z_blk * 16 + 15) / gqa);

    if (p_beg < p_end) {
        for (int pg_idx = p_beg; pg_idx < p_end; ++pg_idx) {
            const int pg_pos0 = pg_idx * kPageTokens;
            const int pg0     = block_tables[s_lids[b_lo] * max_pages_per_lane + pg_idx];
            bool all_shared   = true;
            for (int b = b_lo; b <= b_hi; ++b) {
                if (pg_pos0 < s_kv_start[b] || pg_pos0 + kPageTokens > s_kv_end[b] ||
                    block_tables[s_lids[b] * max_pages_per_lane + pg_idx] != pg0) {
                    all_shared = false; break;
                }
            }
            if (all_shared) {
                for (int sub = 0; sub < kPageTokens; sub += TILE) {
                    load_kv_tile32_smem<HEAD_DIM, KV_FMT>(pg0, sub, hkv, Hkv, k_pages, v_pages, k_scales, v_scales, s_k, s_v);
                    __syncthreads();
                    for (int tok = 0; tok < TILE; ++tok) {
                        const float* tk = s_k + tok * D_PAD + lane * ELEMS;
                        const float* tv = s_v + tok * D_PAD + lane * ELEMS;
                        float kv[ELEMS], vv[ELEMS];
                        #pragma unroll
                        for (int e = 0; e < ELEMS; ++e) { kv[e] = tk[e]; vv[e] = tv[e]; }
                        if (act0) {
                            float dot = 0.0f;
                            #pragma unroll
                            for (int e = 0; e < ELEMS; ++e) { dot += q0[e] * kv[e]; }
                            dot = warp_allreduce_sum(dot);
                            const float mn = fmaxf(m0, dot), eo = exp2f(m0 - mn), ec = exp2f(dot - mn);
                            l0 = l0 * eo + ec;
                            #pragma unroll
                            for (int e = 0; e < ELEMS; ++e) { o0[e] = o0[e] * eo + ec * vv[e]; }
                            m0 = mn;
                        }
                        if (act1) {
                            float dot = 0.0f;
                            #pragma unroll
                            for (int e = 0; e < ELEMS; ++e) { dot += q1[e] * kv[e]; }
                            dot = warp_allreduce_sum(dot);
                            const float mn = fmaxf(m1, dot), eo = exp2f(m1 - mn), ec = exp2f(dot - mn);
                            l1 = l1 * eo + ec;
                            #pragma unroll
                            for (int e = 0; e < ELEMS; ++e) { o1[e] = o1[e] * eo + ec * vv[e]; }
                            m1 = mn;
                        }
                    }
                    __syncthreads();
                }
            } else {
                for (int b = b_lo; b <= b_hi; ++b) {
                    if (pg_pos0 >= s_kv_end[b] || pg_pos0 + kPageTokens <= s_kv_start[b]) { continue; }
                    const int pgb = block_tables[s_lids[b] * max_pages_per_lane + pg_idx];
                    for (int sub = 0; sub < kPageTokens; sub += TILE) {
                        const int sub_pos0 = pg_pos0 + sub;
                        if (sub_pos0 >= s_kv_end[b] || sub_pos0 + TILE <= s_kv_start[b]) { continue; }
                        load_kv_tile32_smem<HEAD_DIM, KV_FMT>(pgb, sub, hkv, Hkv, k_pages, v_pages, k_scales, v_scales, s_k, s_v);
                        __syncthreads();
                        const int t_beg = max(0, s_kv_start[b] - sub_pos0);
                        const int t_end = min(TILE, s_kv_end[b] - sub_pos0);
                        const bool do0  = (act0 && b0 == b);
                        const bool do1  = (act1 && b1 == b);
                        if (do0 || do1) {
                            for (int tok = t_beg; tok < t_end; ++tok) {
                                const float* tk = s_k + tok * D_PAD + lane * ELEMS;
                                const float* tv = s_v + tok * D_PAD + lane * ELEMS;
                                float kv[ELEMS], vv[ELEMS];
                                #pragma unroll
                                for (int e = 0; e < ELEMS; ++e) { kv[e] = tk[e]; vv[e] = tv[e]; }
                                if (do0) {
                                    float dot = 0.0f;
                                    #pragma unroll
                                    for (int e = 0; e < ELEMS; ++e) { dot += q0[e] * kv[e]; }
                                    dot = warp_allreduce_sum(dot);
                                    const float mn = fmaxf(m0, dot), eo = exp2f(m0 - mn), ec = exp2f(dot - mn);
                                    l0 = l0 * eo + ec;
                                    #pragma unroll
                                    for (int e = 0; e < ELEMS; ++e) { o0[e] = o0[e] * eo + ec * vv[e]; }
                                    m0 = mn;
                                }
                                if (do1) {
                                    float dot = 0.0f;
                                    #pragma unroll
                                    for (int e = 0; e < ELEMS; ++e) { dot += q1[e] * kv[e]; }
                                    dot = warp_allreduce_sum(dot);
                                    const float mn = fmaxf(m1, dot), eo = exp2f(m1 - mn), ec = exp2f(dot - mn);
                                    l1 = l1 * eo + ec;
                                    #pragma unroll
                                    for (int e = 0; e < ELEMS; ++e) { o1[e] = o1[e] * eo + ec * vv[e]; }
                                    m1 = mn;
                                }
                            }
                        }
                        __syncthreads();
                    }
                }
            }
        }
    }

    if (act0) {
        const int64_t m_idx = (static_cast<int64_t>(b0) * Hq + hq0) * num_splits + split;
        if (lane == 0) { partial_m[m_idx] = (l0 > 0.0f) ? (m0 * kLn2) : -1e30f; partial_l[m_idx] = l0; }
        float* dst = partial_o + m_idx * HEAD_DIM;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) { dst[lane * ELEMS + e] = o0[e]; }
    }
    if (act1) {
        const int64_t m_idx = (static_cast<int64_t>(b1) * Hq + hq1) * num_splits + split;
        if (lane == 0) { partial_m[m_idx] = (l1 > 0.0f) ? (m1 * kLn2) : -1e30f; partial_l[m_idx] = l1; }
        float* dst = partial_o + m_idx * HEAD_DIM;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) { dst[lane * ELEMS + e] = o1[e]; }
    }
}

// Parallel Per-Lane Tile-Batched FlashDecoding (grid = (num_splits, Hkv, B), 128 threads = 4 warps = GQA-4):
// - Zero cross-lane serialization (100% full parallelism across c=1..10!)
// - 16-token online softmax batching (16x fewer rescale exp2f & o_reg rescales!)
// - 0 bytes stack frame, ~40 registers, 100% coalesced 128B KV loads!
template <int HEAD_DIM, int KV_FMT>
__global__ void paged_attn_splitk_v4_kernel(
    const __nv_bfloat16* __restrict__ q,
    const int32_t* __restrict__ block_tables,
    int32_t max_pages_per_lane,
    const int32_t* __restrict__ lane_ids,
    const int32_t* __restrict__ seq_lens,
    const void* __restrict__ k_pages,
    const void* __restrict__ v_pages,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int32_t Hq, int32_t Hkv,
    int32_t sliding_window, int32_t num_splits) {

    constexpr int TILE  = 16;
    constexpr int D_PAD = HEAD_DIM + 4;
    constexpr int ELEMS = HEAD_DIM / 32;
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2   = 0.6931471805599453f;

    __shared__ float s_k[TILE * D_PAD];
    __shared__ float s_v[TILE * D_PAD];

    const int split = blockIdx.x;
    const int hkv   = blockIdx.y;
    const int b     = blockIdx.z;
    const int wid   = threadIdx.x >> 5; // 0..3 (1 warp per GQA head!)
    const int lane  = threadIdx.x & 31;
    const int gqa   = Hq / Hkv;
    const bool active = (wid < gqa);
    const int hq    = hkv * gqa + wid;

    const int lid      = lane_ids[b];
    const int kv_end   = seq_lens[b];
    const int kv_start = (sliding_window > 0 && kv_end > sliding_window) ? (kv_end - sliding_window) : 0;
    const int min_pg   = kv_start / kPageTokens;
    const int max_pg   = (kv_end + kPageTokens - 1) / kPageTokens;
    const int span     = max_pg - min_pg;
    const int pps      = (span + num_splits - 1) / num_splits;
    const int p_beg    = min_pg + split * pps;
    const int p_end    = min(max_pg, p_beg + pps);

    const float scale2 = rsqrtf(static_cast<float>(HEAD_DIM)) * kLog2E;
    float q_reg[ELEMS], o_reg[ELEMS];
    float m_val = -1e30f, l_val = 0.0f;
    if (active) {
        const __nv_bfloat16* qp = q + (static_cast<int64_t>(b) * Hq + hq) * HEAD_DIM;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
            q_reg[e] = __bfloat162float(qp[lane * ELEMS + e]) * scale2;
            o_reg[e] = 0.0f;
        }
    }

    const int32_t* lane_bt = block_tables + lid * max_pages_per_lane;
    for (int pg_idx = p_beg; pg_idx < p_end; ++pg_idx) {
        const int pg      = lane_bt[pg_idx];
        const int pg_pos0 = pg_idx * kPageTokens;
        for (int sub = 0; sub < kPageTokens; sub += TILE) {
            const int sub_pos0 = pg_pos0 + sub;
            if (sub_pos0 >= kv_end || sub_pos0 + TILE <= kv_start) { continue; }
            load_kv_tile16_smem<HEAD_DIM, KV_FMT>(pg, sub, hkv, Hkv, k_pages, v_pages, k_scales, v_scales, s_k, s_v);
            __syncthreads();
            if (active) {
                const int t_beg = max(0, kv_start - sub_pos0);
                const int t_end = min(TILE, kv_end - sub_pos0);
                // 16-token batched online softmax: ONE rescale per 16 tokens instead of 16 rescales!
                float scores[TILE];
                float m_tile = -1e30f;
                if (t_beg == 0 && t_end == TILE) {
                    #pragma unroll
                    for (int tok = 0; tok < TILE; ++tok) {
                        const float* tk = s_k + tok * D_PAD + lane * ELEMS;
                        float dot = 0.0f;
                        #pragma unroll
                        for (int e = 0; e < ELEMS; ++e) { dot += q_reg[e] * tk[e]; }
                        dot = warp_allreduce_sum(dot);
                        scores[tok] = dot;
                        m_tile = fmaxf(m_tile, dot);
                    }
                    const float m_new = fmaxf(m_val, m_tile);
                    const float eo    = exp2f(m_val - m_new);
                    l_val *= eo;
                    #pragma unroll
                    for (int e = 0; e < ELEMS; ++e) { o_reg[e] *= eo; }
                    m_val = m_new;
                    #pragma unroll
                    for (int tok = 0; tok < TILE; ++tok) {
                        const float w = exp2f(scores[tok] - m_new);
                        l_val += w;
                        const float* tv = s_v + tok * D_PAD + lane * ELEMS;
                        #pragma unroll
                        for (int e = 0; e < ELEMS; ++e) { o_reg[e] += w * tv[e]; }
                    }
                } else {
                    for (int tok = t_beg; tok < t_end; ++tok) {
                        const float* tk = s_k + tok * D_PAD + lane * ELEMS;
                        const float* tv = s_v + tok * D_PAD + lane * ELEMS;
                        float dot = 0.0f;
                        #pragma unroll
                        for (int e = 0; e < ELEMS; ++e) { dot += q_reg[e] * tk[e]; }
                        dot = warp_allreduce_sum(dot);
                        const float m_new = fmaxf(m_val, dot);
                        const float eo    = exp2f(m_val - m_new);
                        const float ec    = exp2f(dot - m_new);
                        l_val = l_val * eo + ec;
                        #pragma unroll
                        for (int e = 0; e < ELEMS; ++e) { o_reg[e] = o_reg[e] * eo + ec * tv[e]; }
                        m_val = m_new;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (active) {
        const int64_t meta_idx = (static_cast<int64_t>(b) * Hq + hq) * num_splits + split;
        if (lane == 0) {
            partial_m[meta_idx] = (l_val > 0.0f) ? (m_val * kLn2) : -1e30f;
            partial_l[meta_idx] = l_val;
        }
        float* dst_o = partial_o + meta_idx * HEAD_DIM;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) { dst_o[lane * ELEMS + e] = o_reg[e]; }
    }
}

// Multi-Query Tile-Batched Verify Attention (for T = 2..16 speculative verify):
// grid = (num_splits, Hkv, B * num_t_blocks), block = 128 (4 warps = GQA-4), each warp handles 4 query tokens!
// 16 queries share EVERY 16-token KV SMEM load -> 12-16x lower KV bandwidth on long-context speculative verify!
template <int HEAD_DIM, int KV_FMT>
__global__ void paged_attn_splitk_verify_kernel(
    const __nv_bfloat16* __restrict__ q,
    const int32_t* __restrict__ block_tables,
    int32_t max_pages_per_lane,
    const int32_t* __restrict__ lane_ids,
    const int32_t* __restrict__ seq_lens,
    const void* __restrict__ k_pages,
    const void* __restrict__ v_pages,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int32_t B, int32_t T, int32_t Hq, int32_t Hkv,
    int32_t sliding_window, int32_t num_splits) {

    constexpr int TILE     = 16;
    constexpr int D_PAD    = HEAD_DIM + 4;
    constexpr int ELEMS    = HEAD_DIM / 32;
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2   = 0.6931471805599453f;

    __shared__ float s_k[TILE * D_PAD];
    __shared__ float s_v[TILE * D_PAD];

    const int split        = blockIdx.x;
    const int hkv          = blockIdx.y;
    const int num_t_blocks = (T + 3) >> 2;
    const int b            = blockIdx.z / num_t_blocks;
    const int t_blk        = blockIdx.z - b * num_t_blocks;
    const int t0           = t_blk * 4;
    const int wid          = threadIdx.x >> 5;
    const int lane         = threadIdx.x & 31;
    const int gqa          = Hq / Hkv;
    const bool active      = (wid < gqa);
    const int hq           = active ? (hkv * gqa + wid) : 0;

    const int lid      = lane_ids[b];
    const int total_sl = seq_lens[b]; // pos0 + T
    const int pos0     = total_sl - T;
    const int t_cnt    = min(4, T - t0);
    const int max_ke   = pos0 + t0 + t_cnt;
    const int min_ks   = (sliding_window > 0 && (pos0 + t0 + 1) > sliding_window)
                             ? (pos0 + t0 + 1 - sliding_window) : 0;
    const int min_pg   = min_ks / kPageTokens;
    const int max_pg   = (max_ke + kPageTokens - 1) / kPageTokens;
    const int span     = max_pg - min_pg;
    const int pps      = (span + num_splits - 1) / num_splits;
    const int p_beg    = min_pg + split * pps;
    const int p_end    = min(max_pg, p_beg + pps);

    const float scale2 = rsqrtf(static_cast<float>(HEAD_DIM)) * kLog2E;
    float q0[ELEMS], q1[ELEMS], q2[ELEMS], q3[ELEMS];
    float o0[ELEMS], o1[ELEMS], o2[ELEMS], o3[ELEMS];
    float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f,   l2 = 0.0f,   l3 = 0.0f;

    auto load_q_tok = [&](int tt, float* qr, float* or_) {
        if (active && tt < t_cnt) {
            const __nv_bfloat16* qp = q + (static_cast<int64_t>(b * T + t0 + tt) * Hq + hq) * HEAD_DIM;
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) { qr[e] = __bfloat162float(qp[lane * ELEMS + e]) * scale2; or_[e] = 0.0f; }
        } else {
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) { qr[e] = 0.0f; or_[e] = 0.0f; }
        }
    };
    load_q_tok(0, q0, o0);
    load_q_tok(1, q1, o1);
    load_q_tok(2, q2, o2);
    load_q_tok(3, q3, o3);

    const int ke0 = pos0 + t0 + 1;
    const int ke1 = pos0 + t0 + 2;
    const int ke2 = pos0 + t0 + 3;
    const int ke3 = pos0 + t0 + 4;
    const int ks0 = (sliding_window > 0 && ke0 > sliding_window) ? (ke0 - sliding_window) : 0;
    const int ks1 = (sliding_window > 0 && ke1 > sliding_window) ? (ke1 - sliding_window) : 0;
    const int ks2 = (sliding_window > 0 && ke2 > sliding_window) ? (ke2 - sliding_window) : 0;
    const int ks3 = (sliding_window > 0 && ke3 > sliding_window) ? (ke3 - sliding_window) : 0;

    for (int pg_idx = p_beg; pg_idx < p_end; ++pg_idx) {
        const int pg      = block_tables[lid * max_pages_per_lane + pg_idx];
        const int pg_pos0 = pg_idx * kPageTokens;
        for (int sub = 0; sub < kPageTokens; sub += TILE) {
            const int sub_pos0 = pg_pos0 + sub;
            if (sub_pos0 >= max_ke) { break; }
            if (sub_pos0 + TILE <= min_ks) { continue; }
            load_kv_tile16_smem<HEAD_DIM, KV_FMT>(pg, sub, hkv, Hkv, k_pages, v_pages, k_scales, v_scales, s_k, s_v);
            __syncthreads();

            if (active) {
                const bool all_in_bounds = (sub_pos0 >= ks3) && (sub_pos0 + TILE <= ke0);
                if (all_in_bounds) {
                    float sc0[TILE], sc1[TILE], sc2[TILE], sc3[TILE];
                    float mt0 = -1e30f, mt1 = -1e30f, mt2 = -1e30f, mt3 = -1e30f;
                    #pragma unroll
                    for (int tok = 0; tok < TILE; ++tok) {
                        const float* tk = s_k + tok * D_PAD + lane * ELEMS;
                        float kv[ELEMS];
                        #pragma unroll
                        for (int e = 0; e < ELEMS; ++e) { kv[e] = tk[e]; }
                        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                        #pragma unroll
                        for (int e = 0; e < ELEMS; ++e) {
                            d0 += q0[e] * kv[e];
                            d1 += q1[e] * kv[e];
                            d2 += q2[e] * kv[e];
                            d3 += q3[e] * kv[e];
                        }
                        d0 = warp_allreduce_sum(d0); sc0[tok] = d0; mt0 = fmaxf(mt0, d0);
                        d1 = warp_allreduce_sum(d1); sc1[tok] = d1; mt1 = fmaxf(mt1, d1);
                        d2 = warp_allreduce_sum(d2); sc2[tok] = d2; mt2 = fmaxf(mt2, d2);
                        d3 = warp_allreduce_sum(d3); sc3[tok] = d3; mt3 = fmaxf(mt3, d3);
                    }
                    const float mn0 = fmaxf(m0, mt0), eo0 = exp2f(m0 - mn0); l0 *= eo0; m0 = mn0;
                    const float mn1 = fmaxf(m1, mt1), eo1 = exp2f(m1 - mn1); l1 *= eo1; m1 = mn1;
                    const float mn2 = fmaxf(m2, mt2), eo2 = exp2f(m2 - mn2); l2 *= eo2; m2 = mn2;
                    const float mn3 = fmaxf(m3, mt3), eo3 = exp2f(m3 - mn3); l3 *= eo3; m3 = mn3;
                    #pragma unroll
                    for (int e = 0; e < ELEMS; ++e) { o0[e] *= eo0; o1[e] *= eo1; o2[e] *= eo2; o3[e] *= eo3; }
                    #pragma unroll
                    for (int tok = 0; tok < TILE; ++tok) {
                        const float* tv = s_v + tok * D_PAD + lane * ELEMS;
                        const float w0 = exp2f(sc0[tok] - mn0); l0 += w0;
                        const float w1 = exp2f(sc1[tok] - mn1); l1 += w1;
                        const float w2 = exp2f(sc2[tok] - mn2); l2 += w2;
                        const float w3 = exp2f(sc3[tok] - mn3); l3 += w3;
                        #pragma unroll
                        for (int e = 0; e < ELEMS; ++e) {
                            const float vv = tv[e];
                            o0[e] += w0 * vv; o1[e] += w1 * vv; o2[e] += w2 * vv; o3[e] += w3 * vv;
                        }
                    }
                } else {
                    for (int tok = 0; tok < TILE; ++tok) {
                        const int kpos = sub_pos0 + tok;
                        if (kpos >= max_ke) { break; }
                        const float* tk = s_k + tok * D_PAD + lane * ELEMS;
                        const float* tv = s_v + tok * D_PAD + lane * ELEMS;
                        float kv[ELEMS], vv[ELEMS];
                        #pragma unroll
                        for (int e = 0; e < ELEMS; ++e) { kv[e] = tk[e]; vv[e] = tv[e]; }
                        auto step_q = [&](int tt, int ks, int ke, const float* qr, float* or_, float& mv, float& lv) {
                            if (tt < t_cnt && kpos >= ks && kpos < ke) {
                                float dot = 0.0f;
                                #pragma unroll
                                for (int e = 0; e < ELEMS; ++e) { dot += qr[e] * kv[e]; }
                                dot = warp_allreduce_sum(dot);
                                const float mn = fmaxf(mv, dot), eo = exp2f(mv - mn), ec = exp2f(dot - mn);
                                lv = lv * eo + ec;
                                #pragma unroll
                                for (int e = 0; e < ELEMS; ++e) { or_[e] = or_[e] * eo + ec * vv[e]; }
                                mv = mn;
                            }
                        };
                        step_q(0, ks0, ke0, q0, o0, m0, l0);
                        step_q(1, ks1, ke1, q1, o1, m1, l1);
                        step_q(2, ks2, ke2, q2, o2, m2, l2);
                        step_q(3, ks3, ke3, q3, o3, m3, l3);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (active) {
        auto store_q = [&](int tt, const float* or_, float mv, float lv) {
            if (tt >= t_cnt) { return; }
            const int64_t meta_idx = ((static_cast<int64_t>(b) * T + (t0 + tt)) * Hq + hq) * num_splits + split;
            if (lane == 0) {
                partial_m[meta_idx] = (lv > 0.0f) ? (mv * kLn2) : -1e30f;
                partial_l[meta_idx] = lv;
            }
            float* dst_o = partial_o + meta_idx * HEAD_DIM;
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) { dst_o[lane * ELEMS + e] = or_[e]; }
        };
        store_q(0, o0, m0, l0);
        store_q(1, o1, m1, l1);
        store_q(2, o2, m2, l2);
        store_q(3, o3, m3, l3);
    }
}

// Blackwell BF16 Tensor-Core FlashAttention-2 Prefill Helpers (180 TFLOPs cuBLAS batched GEMM!)
__global__ void flash_pack_q_kernel(const __nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ q_pack,
                                    int32_t t0, int32_t bq, int32_t Hq, int32_t Hkv, int32_t D) {
    // q: [T, Hkv, gqa, D] -> q_pack: [Hkv, bq * gqa, D]
    const int gqa   = Hq / Hkv;
    const int rows  = bq * gqa;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tot = static_cast<int64_t>(Hkv) * rows * (D >> 3);
    if (idx >= tot) { return; }
    const int d8  = static_cast<int>(idx % (D >> 3));
    const int64_t rem = idx / (D >> 3);
    const int r   = static_cast<int>(rem % rows);
    const int hkv = static_cast<int>(rem / rows);
    const int dt  = r / gqa;
    const int g   = r - dt * gqa;
    const int hq  = hkv * gqa + g;
    const uint4* src = reinterpret_cast<const uint4*>(q + (static_cast<int64_t>(t0 + dt) * Hq + hq) * D);
    uint4* dst       = reinterpret_cast<uint4*>(q_pack + (static_cast<int64_t>(hkv) * rows + r) * D);
    dst[d8]          = src[d8];
}

template <int HEAD_DIM, int KV_FMT>
__global__ void flash_gather_kv_bf16_kernel(
    const int32_t* __restrict__ lane_bt,
    const void* __restrict__ k_pages, const void* __restrict__ v_pages,
    const float* __restrict__ k_scales, const float* __restrict__ v_scales,
    __nv_bfloat16* __restrict__ k_pack, __nv_bfloat16* __restrict__ v_pack,
    int32_t k0, int32_t bk, int32_t Hkv) {
    // Gather [k0 .. k0+bk-1] from paged KV into contiguous BF16 [Hkv, bk, HEAD_DIM]
    const int hkv  = blockIdx.y;
    const int ki   = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (ki >= bk) { return; }
    const int pos   = k0 + ki;
    const int pg    = lane_bt[pos / kPageTokens];
    const int off   = pos % kPageTokens;
    const int64_t slot_base = (static_cast<int64_t>(pg) * Hkv + hkv) * kPageTokens + off;
    const int64_t dst_off   = (static_cast<int64_t>(hkv) * bk + ki) * HEAD_DIM;
    __nv_bfloat16* dk = k_pack + dst_off;
    __nv_bfloat16* dv = v_pack + dst_off;
    constexpr int ELEMS = HEAD_DIM / 32;

    if constexpr (KV_FMT == 1) {
        const float ks = k_scales[slot_base], vs = v_scales[slot_base];
        if constexpr (HEAD_DIM == 64) {
            const float2 kf = fp8x2_to_f32x2(reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(k_pages) + slot_base * 64)[lane]);
            const float2 vf = fp8x2_to_f32x2(reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(v_pages) + slot_base * 64)[lane]);
            reinterpret_cast<__nv_bfloat162*>(dk)[lane] = __float22bfloat162_rn({kf.x * ks, kf.y * ks});
            reinterpret_cast<__nv_bfloat162*>(dv)[lane] = __float22bfloat162_rn({vf.x * vs, vf.y * vs});
        } else {
            const uint32_t k4 = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(k_pages) + slot_base * 128)[lane];
            const uint32_t v4 = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(v_pages) + slot_base * 128)[lane];
            const float2 ka = fp8x2_to_f32x2(k4 & 0xFFFFu), kb = fp8x2_to_f32x2(k4 >> 16);
            const float2 va = fp8x2_to_f32x2(v4 & 0xFFFFu), vb = fp8x2_to_f32x2(v4 >> 16);
            reinterpret_cast<__nv_bfloat162*>(dk)[2 * lane]     = __float22bfloat162_rn({ka.x * ks, ka.y * ks});
            reinterpret_cast<__nv_bfloat162*>(dk)[2 * lane + 1] = __float22bfloat162_rn({kb.x * ks, kb.y * ks});
            reinterpret_cast<__nv_bfloat162*>(dv)[2 * lane]     = __float22bfloat162_rn({va.x * vs, va.y * vs});
            reinterpret_cast<__nv_bfloat162*>(dv)[2 * lane + 1] = __float22bfloat162_rn({vb.x * vs, vb.y * vs});
        }
    } else if constexpr (KV_FMT == 2) {
        const float ks = k_scales[slot_base], vs = v_scales[slot_base];
        if constexpr (HEAD_DIM == 64) {
            const uint8_t kb = (static_cast<const uint8_t*>(k_pages) + slot_base * 32)[lane];
            const uint8_t vb = (static_cast<const uint8_t*>(v_pages) + slot_base * 32)[lane];
            reinterpret_cast<__nv_bfloat162*>(dk)[lane] = __float22bfloat162_rn({float(int(kb & 0xFu) - 8) * ks, float(int(kb >> 4) - 8) * ks});
            reinterpret_cast<__nv_bfloat162*>(dv)[lane] = __float22bfloat162_rn({float(int(vb & 0xFu) - 8) * vs, float(int(vb >> 4) - 8) * vs});
        } else {
            const uint16_t k2 = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(k_pages) + slot_base * 64)[lane];
            const uint16_t v2 = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(v_pages) + slot_base * 64)[lane];
            const uint8_t kb0 = k2 & 0xFFu, kb1 = k2 >> 8, vb0 = v2 & 0xFFu, vb1 = v2 >> 8;
            reinterpret_cast<__nv_bfloat162*>(dk)[2 * lane]     = __float22bfloat162_rn({float(int(kb0 & 0xFu) - 8) * ks, float(int(kb0 >> 4) - 8) * ks});
            reinterpret_cast<__nv_bfloat162*>(dk)[2 * lane + 1] = __float22bfloat162_rn({float(int(kb1 & 0xFu) - 8) * ks, float(int(kb1 >> 4) - 8) * ks});
            reinterpret_cast<__nv_bfloat162*>(dv)[2 * lane]     = __float22bfloat162_rn({float(int(vb0 & 0xFu) - 8) * vs, float(int(vb0 >> 4) - 8) * vs});
            reinterpret_cast<__nv_bfloat162*>(dv)[2 * lane + 1] = __float22bfloat162_rn({float(int(vb1 & 0xFu) - 8) * vs, float(int(vb1 >> 4) - 8) * vs});
        }
    } else {
        const __nv_bfloat16* sk = static_cast<const __nv_bfloat16*>(k_pages) + slot_base * HEAD_DIM;
        const __nv_bfloat16* sv = static_cast<const __nv_bfloat16*>(v_pages) + slot_base * HEAD_DIM;
        #pragma unroll
        for (int e = 0; e < ELEMS; e += 2) {
            reinterpret_cast<__nv_bfloat162*>(dk)[lane * (ELEMS / 2) + (e / 2)] =
                *reinterpret_cast<const __nv_bfloat162*>(sk + lane * ELEMS + e);
            reinterpret_cast<__nv_bfloat162*>(dv)[lane * (ELEMS / 2) + (e / 2)] =
                *reinterpret_cast<const __nv_bfloat162*>(sv + lane * ELEMS + e);
        }
    }
}

__global__ void flash_online_softmax_kernel(
    const float* __restrict__ s_fp32, __nv_bfloat16* __restrict__ p_bf16,
    float* __restrict__ o_acc, float* __restrict__ m_row, float* __restrict__ l_row,
    int32_t pos0, int32_t t0, int32_t k0, int32_t bk, int32_t rows, int32_t gqa,
    int32_t D, int32_t sliding_window) {
    // 1 block of 128 threads (4 warps) handles 4 rows (hkv, r)!
    const int hkv = blockIdx.y;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + wid;
    if (r >= rows) { return; }

    const int dt   = r / gqa;
    const int qpos = pos0 + t0 + dt;
    const int ke   = qpos + 1;
    const int ks   = (sliding_window > 0 && ke > sliding_window) ? (ke - sliding_window) : 0;

    const int64_t row_id = static_cast<int64_t>(hkv) * rows + r;
    const float* sr      = s_fp32 + row_id * bk;
    __nv_bfloat16* pr    = p_bf16 + row_id * bk;

    // Fast skip if entire KV tile is masked out for this Q row
    if (k0 >= ke || k0 + bk <= ks) {
        for (int k = lane; k < bk; k += 32) { pr[k] = __float2bfloat16_rn(0.0f); }
        return;
    }

    float m_tile = -1e30f;
    for (int k = lane; k < bk; k += 32) {
        const int kpos = k0 + k;
        if (kpos >= ks && kpos < ke) { m_tile = fmaxf(m_tile, sr[k]); }
    }
    m_tile = warp_allreduce_max(m_tile);

    const float m_old = m_row[row_id];
    const float m_new = fmaxf(m_old, m_tile);
    const float eo    = (m_old > -1e29f) ? expf(m_old - m_new) : 0.0f;

    float l_tile = 0.0f;
    for (int k = lane; k < bk; k += 32) {
        const int kpos = k0 + k;
        const float w  = (kpos >= ks && kpos < ke) ? expf(sr[k] - m_new) : 0.0f;
        pr[k]          = __float2bfloat16_rn(w);
        l_tile += w;
    }
    l_tile = warp_allreduce_sum(l_tile);

    float* orow = o_acc + row_id * D;
    if (m_old > -1e29f) {
        for (int d = lane; d < D; d += 32) { orow[d] *= eo; }
    }
    if (lane == 0) {
        m_row[row_id] = m_new;
        l_row[row_id] = l_row[row_id] * eo + l_tile;
    }
}

__global__ void flash_finalize_o_kernel(
    const float* __restrict__ o_acc, const float* __restrict__ l_row,
    const __nv_bfloat16* __restrict__ gate_logits, __nv_bfloat16* __restrict__ out,
    int32_t t0, int32_t bq, int32_t Hq, int32_t Hkv, int32_t D) {
    const int gqa  = Hq / Hkv;
    const int rows = bq * gqa;
    const int hkv  = blockIdx.y;
    const int r    = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (r >= rows) { return; }

    const int dt = r / gqa;
    const int g  = r - dt * gqa;
    const int t  = t0 + dt;
    const int hq = hkv * gqa + g;
    const int64_t row_id = static_cast<int64_t>(hkv) * rows + r;
    const float l = l_row[row_id];
    float inv_l   = (l > 0.0f) ? (1.0f / l) : 0.0f;
    if (gate_logits != nullptr) {
        inv_l *= 1.0f / (1.0f + expf(-__bfloat162float(gate_logits[static_cast<int64_t>(t) * Hq + hq])));
    }
    const float* src   = o_acc + row_id * D;
    __nv_bfloat16* dst = out + (static_cast<int64_t>(t) * Hq + hq) * D;
    for (int d = lane; d < D; d += 32) { dst[d] = __float2bfloat16_rn(src[d] * inv_l); }
}

__global__ void fill_fp32_kernel(float* dst, float val, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { dst[i] = val; }
}

// General Split-K Paged FlashDecoding for T > 1 speculative verification (with fast exp2f)
template <int HEAD_DIM, int KV_FMT>
__global__ void paged_attn_splitk_kernel(
    const __nv_bfloat16* __restrict__ q,
    const int32_t* __restrict__ block_tables,
    int32_t max_pages_per_lane,
    const int32_t* __restrict__ lane_ids,
    const int32_t* __restrict__ seq_lens,
    const void* __restrict__ k_pages,
    const void* __restrict__ v_pages,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int32_t B, int32_t T, int32_t Hq, int32_t Hkv,
    int32_t sliding_window, int32_t num_splits) {

    const int split = blockIdx.z;
    const int t     = blockIdx.y;
    const int bhkv  = blockIdx.x;
    const int b     = bhkv / Hkv;
    const int hkv   = bhkv % Hkv;
    const int gqa   = Hq / Hkv;
    const int g_idx = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    if (g_idx >= gqa) { return; }

    const int hq     = hkv * gqa + g_idx;
    const int lid    = lane_ids[b];
    const int slen   = seq_lens[b];
    const int kv_end = slen - T + t + 1;
    const int kv_start = (sliding_window > 0 && kv_end > sliding_window) ? (kv_end - sliding_window) : 0;
    const int kv_len   = kv_end - kv_start;

    const int chunk = (kv_len + num_splits - 1) / num_splits;
    const int s_beg = kv_start + split * chunk;
    const int s_end = min(kv_end, s_beg + chunk);

    const int64_t meta_idx = (((static_cast<int64_t>(b) * T + t) * Hq + hq) * num_splits + split);
    if (s_beg >= s_end) {
        if (lane == 0) {
            partial_m[meta_idx] = -1e30f;
            partial_l[meta_idx] = 0.0f;
        }
        return;
    }

    const float scale = rsqrtf(static_cast<float>(HEAD_DIM));
    const __nv_bfloat16* q_ptr = q + (static_cast<int64_t>(b * T + t) * Hq + hq) * HEAD_DIM;
    const int32_t* lane_bt     = block_tables + lid * max_pages_per_lane;

    // Contiguous layout per lane: lane owns dims [lane * ELEMS .. lane * ELEMS + ELEMS - 1]
    // so every warp reads contiguous 64B (D=64) or 128B (D=128) memory lines with ZERO striding!
    constexpr int ELEMS = HEAD_DIM / 32; // 2 for D=64, 4 for D=128
    float q_reg[ELEMS];
    float o_reg[ELEMS];
    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) {
        q_reg[e] = __bfloat162float(q_ptr[lane * ELEMS + e]) * scale;
        o_reg[e] = 0.0f;
    }

    float m_val = -1e30f;
    float l_val = 0.0f;

    for (int pos = s_beg; pos < s_end; ++pos) {
        const int pg   = lane_bt[pos / kPageTokens];
        const int off  = pos % kPageTokens;
        const int64_t slot_base = (static_cast<int64_t>(pg) * Hkv + hkv) * kPageTokens + off;

        float dot = 0.0f;
        float v_reg[ELEMS];

        if constexpr (KV_FMT == 1) { // FP8 coalesced!
            const float ks = k_scales[slot_base];
            const float vs = v_scales[slot_base];
            if constexpr (HEAD_DIM == 64) {
                const uint16_t k2 = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(k_pages) + slot_base * 64)[lane];
                const uint16_t v2 = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(v_pages) + slot_base * 64)[lane];
                const float2 kf = fp8x2_to_f32x2(k2);
                const float2 vf = fp8x2_to_f32x2(v2);
                dot = (q_reg[0] * kf.x + q_reg[1] * kf.y) * ks;
                v_reg[0] = vf.x * vs; v_reg[1] = vf.y * vs;
            } else { // HEAD_DIM == 128: 32 lanes x uint32 = 128B single cache line!
                const uint32_t k4 = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(k_pages) + slot_base * 128)[lane];
                const uint32_t v4 = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(v_pages) + slot_base * 128)[lane];
                const float2 ka = fp8x2_to_f32x2(k4 & 0xFFFFu);
                const float2 kb = fp8x2_to_f32x2(k4 >> 16);
                const float2 va = fp8x2_to_f32x2(v4 & 0xFFFFu);
                const float2 vb = fp8x2_to_f32x2(v4 >> 16);
                dot = (q_reg[0] * ka.x + q_reg[1] * ka.y + q_reg[2] * kb.x + q_reg[3] * kb.y) * ks;
                v_reg[0] = va.x * vs; v_reg[1] = va.y * vs; v_reg[2] = vb.x * vs; v_reg[3] = vb.y * vs;
            }
        } else if constexpr (KV_FMT == 2) { // Q4 coalesced!
            const float ks = k_scales[slot_base];
            const float vs = v_scales[slot_base];
            if constexpr (HEAD_DIM == 64) {
                const uint8_t kb = (static_cast<const uint8_t*>(k_pages) + slot_base * 32)[lane];
                const uint8_t vb = (static_cast<const uint8_t*>(v_pages) + slot_base * 32)[lane];
                const float k0 = float(int(kb & 0xFu) - 8);
                const float k1 = float(int(kb >> 4) - 8);
                const float v0 = float(int(vb & 0xFu) - 8);
                const float v1 = float(int(vb >> 4) - 8);
                dot = (q_reg[0] * k0 + q_reg[1] * k1) * ks;
                v_reg[0] = v0 * vs; v_reg[1] = v1 * vs;
            } else {
                const uint16_t k2 = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(k_pages) + slot_base * 64)[lane];
                const uint16_t v2 = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(v_pages) + slot_base * 64)[lane];
                const uint8_t kb0 = k2 & 0xFFu, kb1 = k2 >> 8;
                const uint8_t vb0 = v2 & 0xFFu, vb1 = v2 >> 8;
                dot = (q_reg[0] * float(int(kb0 & 0xFu) - 8) + q_reg[1] * float(int(kb0 >> 4) - 8) +
                       q_reg[2] * float(int(kb1 & 0xFu) - 8) + q_reg[3] * float(int(kb1 >> 4) - 8)) * ks;
                v_reg[0] = float(int(vb0 & 0xFu) - 8) * vs; v_reg[1] = float(int(vb0 >> 4) - 8) * vs;
                v_reg[2] = float(int(vb1 & 0xFu) - 8) * vs; v_reg[3] = float(int(vb1 >> 4) - 8) * vs;
            }
        } else { // BF16 coalesced!
            const __nv_bfloat16* kp = static_cast<const __nv_bfloat16*>(k_pages) + slot_base * HEAD_DIM;
            const __nv_bfloat16* vp = static_cast<const __nv_bfloat16*>(v_pages) + slot_base * HEAD_DIM;
            #pragma unroll
            for (int e = 0; e < ELEMS; e += 2) {
                const float2 kf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kp + lane * ELEMS + e));
                const float2 vf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vp + lane * ELEMS + e));
                dot += q_reg[e] * kf.x + q_reg[e + 1] * kf.y;
                v_reg[e] = vf.x; v_reg[e + 1] = vf.y;
            }
        }

        dot = warp_allreduce_sum(dot);
        const float m_new   = fmaxf(m_val, dot);
        const float exp_old = expf(m_val - m_new);
        const float exp_cur = expf(dot - m_new);
        l_val = l_val * exp_old + exp_cur;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) { o_reg[e] = o_reg[e] * exp_old + exp_cur * v_reg[e]; }
        m_val = m_new;
    }

    if (lane == 0) {
        partial_m[meta_idx] = m_val;
        partial_l[meta_idx] = l_val;
    }
    float* dst_o = partial_o + meta_idx * HEAD_DIM;
    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) { dst_o[lane * ELEMS + e] = o_reg[e]; }
}

template <int HEAD_DIM>
__global__ void paged_attn_merge_kernel(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const __nv_bfloat16* __restrict__ gate_logits,
    __nv_bfloat16* __restrict__ out,
    int32_t B, int32_t T, int32_t Hq, int32_t num_splits) {

    const int b    = blockIdx.z;
    const int t    = blockIdx.y;
    const int hq   = blockIdx.x;
    const int lane = threadIdx.x;
    constexpr int ELEMS = HEAD_DIM / 32;

    const int64_t head_base = (static_cast<int64_t>(b) * T + t) * Hq + hq;
    const int64_t meta_base = head_base * num_splits;

    float m_max = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        if (partial_l[meta_base + s] > 0.0f) { m_max = fmaxf(m_max, partial_m[meta_base + s]); }
    }

    float l_tot = 0.0f;
    float o_acc[ELEMS];
    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) { o_acc[e] = 0.0f; }

    for (int s = 0; s < num_splits; ++s) {
        const float ls = partial_l[meta_base + s];
        if (ls <= 0.0f) { continue; }
        const float w   = expf(partial_m[meta_base + s] - m_max);
        l_tot += ls * w;
        const float* po = partial_o + (meta_base + s) * HEAD_DIM;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) { o_acc[e] += po[lane * ELEMS + e] * w; }
    }

    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    if (gate_logits != nullptr) {
        const float g = __bfloat162float(gate_logits[static_cast<int64_t>(b * T + t) * Hq + hq]);
        inv_l *= 1.0f / (1.0f + expf(-g));
    }
    __nv_bfloat16* dst = out + head_base * HEAD_DIM;
    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) { dst[lane * ELEMS + e] = __float2bfloat16_rn(o_acc[e] * inv_l); }
}

// ZERO-STACK 8-Warp Page-Tiled GQA FlashAttention-2 Prefill:
// 256 threads (8 warps), 2 queries/warp (16 queries = 4 Q-tokens x 4 GQA heads/CTA),
// loads 32 KV tokens per tile into SMEM -> 0 bytes stack, ~48 registers, 4-6 blocks/SM!
template <int HEAD_DIM, int KV_FMT>
__global__ void paged_attn_prefill_tiled_kernel(
    const __nv_bfloat16* __restrict__ q,
    const int32_t* __restrict__ lane_bt,
    const void* __restrict__ k_pages,
    const void* __restrict__ v_pages,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const __nv_bfloat16* __restrict__ gate_logits,
    __nv_bfloat16* __restrict__ out,
    int32_t pos0, int32_t T, int32_t Hq, int32_t Hkv, int32_t sliding_window) {

    constexpr int TILE  = 32;
    constexpr int D_PAD = HEAD_DIM + 4;
    constexpr int ELEMS = HEAD_DIM / 32;
    constexpr float kLog2E = 1.4426950408889634f;

    __shared__ float s_k[TILE * D_PAD];
    __shared__ float s_v[TILE * D_PAD];

    const int hkv     = blockIdx.y;
    const int gqa     = Hq / Hkv;
    const int q_base  = blockIdx.x * 16; // 16 (t, g) queries per CTA
    const int wid     = threadIdx.x >> 5; // 0..7
    const int lane    = threadIdx.x & 31;
    const int total_q = T * gqa;

    const int q0_idx = q_base + wid;
    const int q1_idx = q0_idx + 8;
    const bool act0  = (q0_idx < total_q);
    const bool act1  = (q1_idx < total_q);
    const int t0 = act0 ? (q0_idx / gqa) : 0;
    const int t1 = act1 ? (q1_idx / gqa) : 0;
    const int hq0 = act0 ? (hkv * gqa + (q0_idx - t0 * gqa)) : 0;
    const int hq1 = act1 ? (hkv * gqa + (q1_idx - t1 * gqa)) : 0;
    const int ke0 = pos0 + t0 + 1;
    const int ke1 = pos0 + t1 + 1;
    const int ks0 = (sliding_window > 0 && ke0 > sliding_window) ? (ke0 - sliding_window) : 0;
    const int ks1 = (sliding_window > 0 && ke1 > sliding_window) ? (ke1 - sliding_window) : 0;

    const float scale2 = rsqrtf(static_cast<float>(HEAD_DIM)) * kLog2E;
    float q0[ELEMS], q1[ELEMS], o0[ELEMS], o1[ELEMS];
    float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
    if (act0) {
        const __nv_bfloat16* qp = q + (static_cast<int64_t>(t0) * Hq + hq0) * HEAD_DIM;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) { q0[e] = __bfloat162float(qp[lane * ELEMS + e]) * scale2; o0[e] = 0.0f; }
    }
    if (act1) {
        const __nv_bfloat16* qp = q + (static_cast<int64_t>(t1) * Hq + hq1) * HEAD_DIM;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) { q1[e] = __bfloat162float(qp[lane * ELEMS + e]) * scale2; o1[e] = 0.0f; }
    }

    const int t_lo       = q_base / gqa;
    const int t_hi       = min(T - 1, (q_base + 15) / gqa);
    const int blk_min_ks = (sliding_window > 0 && (pos0 + t_lo + 1) > sliding_window)
                               ? (pos0 + t_lo + 1 - sliding_window) : 0;
    const int blk_max_ke = pos0 + t_hi + 1;
    const int pg_beg     = blk_min_ks / kPageTokens;
    const int pg_end     = (blk_max_ke + kPageTokens - 1) / kPageTokens;

    for (int pg_idx = pg_beg; pg_idx < pg_end; ++pg_idx) {
        const int pg      = lane_bt[pg_idx];
        const int pg_pos0 = pg_idx * kPageTokens;
        for (int sub = 0; sub < kPageTokens; sub += TILE) {
            const int sub_pos0 = pg_pos0 + sub;
            if (sub_pos0 >= blk_max_ke) { break; }
            if (sub_pos0 + TILE <= blk_min_ks) { continue; }
            load_kv_tile32_smem<HEAD_DIM, KV_FMT>(pg, sub, hkv, Hkv, k_pages, v_pages, k_scales, v_scales, s_k, s_v);
            __syncthreads();

            for (int tok = 0; tok < TILE; ++tok) {
                const int kpos = sub_pos0 + tok;
                if (kpos >= blk_max_ke) { break; }
                const float* tk = s_k + tok * D_PAD + lane * ELEMS;
                const float* tv = s_v + tok * D_PAD + lane * ELEMS;
                float kv[ELEMS], vv[ELEMS];
                #pragma unroll
                for (int e = 0; e < ELEMS; ++e) { kv[e] = tk[e]; vv[e] = tv[e]; }
                if (act0 && kpos >= ks0 && kpos < ke0) {
                    float dot = 0.0f;
                    #pragma unroll
                    for (int e = 0; e < ELEMS; ++e) { dot += q0[e] * kv[e]; }
                    dot = warp_allreduce_sum(dot);
                    const float mn = fmaxf(m0, dot), eo = exp2f(m0 - mn), ec = exp2f(dot - mn);
                    l0 = l0 * eo + ec;
                    #pragma unroll
                    for (int e = 0; e < ELEMS; ++e) { o0[e] = o0[e] * eo + ec * vv[e]; }
                    m0 = mn;
                }
                if (act1 && kpos >= ks1 && kpos < ke1) {
                    float dot = 0.0f;
                    #pragma unroll
                    for (int e = 0; e < ELEMS; ++e) { dot += q1[e] * kv[e]; }
                    dot = warp_allreduce_sum(dot);
                    const float mn = fmaxf(m1, dot), eo = exp2f(m1 - mn), ec = exp2f(dot - mn);
                    l1 = l1 * eo + ec;
                    #pragma unroll
                    for (int e = 0; e < ELEMS; ++e) { o1[e] = o1[e] * eo + ec * vv[e]; }
                    m1 = mn;
                }
            }
            __syncthreads();
        }
    }

    if (act0) {
        float inv_l = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        if (gate_logits != nullptr) {
            inv_l *= 1.0f / (1.0f + expf(-__bfloat162float(gate_logits[static_cast<int64_t>(t0) * Hq + hq0])));
        }
        __nv_bfloat16* dst = out + (static_cast<int64_t>(t0) * Hq + hq0) * HEAD_DIM;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) { dst[lane * ELEMS + e] = __float2bfloat16_rn(o0[e] * inv_l); }
    }
    if (act1) {
        float inv_l = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        if (gate_logits != nullptr) {
            inv_l *= 1.0f / (1.0f + expf(-__bfloat162float(gate_logits[static_cast<int64_t>(t1) * Hq + hq1])));
        }
        __nv_bfloat16* dst = out + (static_cast<int64_t>(t1) * Hq + hq1) * HEAD_DIM;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) { dst[lane * ELEMS + e] = __float2bfloat16_rn(o1[e] * inv_l); }
    }
}

template <int HEAD_DIM, int KV_FMT>
__global__ void paged_attn_prefill_kernel(
    const __nv_bfloat16* __restrict__ q,
    const int32_t* __restrict__ lane_bt,
    const void* __restrict__ k_pages,
    const void* __restrict__ v_pages,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const __nv_bfloat16* __restrict__ gate_logits,
    __nv_bfloat16* __restrict__ out,
    int32_t pos0, int32_t T, int32_t Hq, int32_t Hkv, int32_t sliding_window) {

    const int hq   = blockIdx.y;
    const int t    = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (t >= T) { return; }

    const int hkv      = hq / (Hq / Hkv);
    const int q_pos    = pos0 + t;
    const int kv_end   = q_pos + 1;
    const int kv_start = (sliding_window > 0 && kv_end > sliding_window) ? (kv_end - sliding_window) : 0;

    constexpr int ELEMS = HEAD_DIM / 32;
    const float scale = rsqrtf(static_cast<float>(HEAD_DIM));
    const __nv_bfloat16* q_ptr = q + (static_cast<int64_t>(t) * Hq + hq) * HEAD_DIM;

    float q_reg[ELEMS], o_reg[ELEMS];
    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) {
        q_reg[e] = __bfloat162float(q_ptr[lane * ELEMS + e]) * scale;
        o_reg[e] = 0.0f;
    }

    float m_val = -1e30f;
    float l_val = 0.0f;

    for (int pos = kv_start; pos < kv_end; ++pos) {
        const int pg  = lane_bt[pos / kPageTokens];
        const int off = pos % kPageTokens;
        const int64_t slot_base = (static_cast<int64_t>(pg) * Hkv + hkv) * kPageTokens + off;

        float dot = 0.0f;
        float v_reg[ELEMS];
        if constexpr (KV_FMT == 1) {
            const float ks = k_scales[slot_base], vs = v_scales[slot_base];
            if constexpr (HEAD_DIM == 64) {
                const float2 kf = fp8x2_to_f32x2(reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(k_pages) + slot_base * 64)[lane]);
                const float2 vf = fp8x2_to_f32x2(reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(v_pages) + slot_base * 64)[lane]);
                dot = (q_reg[0] * kf.x + q_reg[1] * kf.y) * ks;
                v_reg[0] = vf.x * vs; v_reg[1] = vf.y * vs;
            } else {
                const uint32_t k4 = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(k_pages) + slot_base * 128)[lane];
                const uint32_t v4 = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(v_pages) + slot_base * 128)[lane];
                const float2 ka = fp8x2_to_f32x2(k4 & 0xFFFFu), kb = fp8x2_to_f32x2(k4 >> 16);
                const float2 va = fp8x2_to_f32x2(v4 & 0xFFFFu), vb = fp8x2_to_f32x2(v4 >> 16);
                dot = (q_reg[0] * ka.x + q_reg[1] * ka.y + q_reg[2] * kb.x + q_reg[3] * kb.y) * ks;
                v_reg[0] = va.x * vs; v_reg[1] = va.y * vs; v_reg[2] = vb.x * vs; v_reg[3] = vb.y * vs;
            }
        } else if constexpr (KV_FMT == 2) {
            const float ks = k_scales[slot_base], vs = v_scales[slot_base];
            if constexpr (HEAD_DIM == 64) {
                const uint8_t kb = (static_cast<const uint8_t*>(k_pages) + slot_base * 32)[lane];
                const uint8_t vb = (static_cast<const uint8_t*>(v_pages) + slot_base * 32)[lane];
                dot = (q_reg[0] * float(int(kb & 0xFu) - 8) + q_reg[1] * float(int(kb >> 4) - 8)) * ks;
                v_reg[0] = float(int(vb & 0xFu) - 8) * vs; v_reg[1] = float(int(vb >> 4) - 8) * vs;
            } else {
                const uint16_t k2 = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(k_pages) + slot_base * 64)[lane];
                const uint16_t v2 = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(v_pages) + slot_base * 64)[lane];
                const uint8_t kb0 = k2 & 0xFFu, kb1 = k2 >> 8, vb0 = v2 & 0xFFu, vb1 = v2 >> 8;
                dot = (q_reg[0] * float(int(kb0 & 0xFu) - 8) + q_reg[1] * float(int(kb0 >> 4) - 8) +
                       q_reg[2] * float(int(kb1 & 0xFu) - 8) + q_reg[3] * float(int(kb1 >> 4) - 8)) * ks;
                v_reg[0] = float(int(vb0 & 0xFu) - 8) * vs; v_reg[1] = float(int(vb0 >> 4) - 8) * vs;
                v_reg[2] = float(int(vb1 & 0xFu) - 8) * vs; v_reg[3] = float(int(vb1 >> 4) - 8) * vs;
            }
        } else {
            const __nv_bfloat16* kp = static_cast<const __nv_bfloat16*>(k_pages) + slot_base * HEAD_DIM;
            const __nv_bfloat16* vp = static_cast<const __nv_bfloat16*>(v_pages) + slot_base * HEAD_DIM;
            #pragma unroll
            for (int e = 0; e < ELEMS; e += 2) {
                const float2 kf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kp + lane * ELEMS + e));
                const float2 vf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vp + lane * ELEMS + e));
                dot += q_reg[e] * kf.x + q_reg[e + 1] * kf.y;
                v_reg[e] = vf.x; v_reg[e + 1] = vf.y;
            }
        }

        dot = warp_allreduce_sum(dot);
        const float m_new   = fmaxf(m_val, dot);
        const float exp_old = expf(m_val - m_new);
        const float exp_cur = expf(dot - m_new);
        l_val = l_val * exp_old + exp_cur;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) { o_reg[e] = o_reg[e] * exp_old + exp_cur * v_reg[e]; }
        m_val = m_new;
    }

    float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    if (gate_logits != nullptr) {
        const float g = __bfloat162float(gate_logits[static_cast<int64_t>(t) * Hq + hq]);
        inv_l *= 1.0f / (1.0f + expf(-g));
    }
    __nv_bfloat16* dst = out + (static_cast<int64_t>(t) * Hq + hq) * HEAD_DIM;
    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) { dst[lane * ELEMS + e] = __float2bfloat16_rn(o_reg[e] * inv_l); }
}

// ============================================================================
// 6. Coalesced __dp4a Register-Resident 2-Bit Hadamard-32 Screened LM Head
//    (100% coalesced 256B/512B warp loads + hardware __dp4a -> ~25 us instead of 449 us!)
// ============================================================================

__device__ __forceinline__ float had32_warp(float v) {
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const float peer = __shfl_xor_sync(0xffffffffu, v, s);
        v = ((lane & s) == 0) ? (v + peer) : (peer - v);
    }
    return v * 0.17677669529663688f;
}

__device__ __forceinline__ int32_t warp_reduce_sum_i32(int32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) { v += __shfl_down_sync(0xffffffffu, v, off); }
    return v;
}

__device__ __forceinline__ int32_t unpack4_q2_to_i8x4(uint32_t b) {
    const uint32_t c0 = ((b & 0x03u) << 1) - 3u;
    const uint32_t c1 = (((b >> 2) & 0x03u) << 1) - 3u;
    const uint32_t c2 = (((b >> 4) & 0x03u) << 1) - 3u;
    const uint32_t c3 = (((b >> 6) & 0x03u) << 1) - 3u;
    return static_cast<int32_t>((c0 & 0xFFu) | ((c1 & 0xFFu) << 8) |
                                ((c2 & 0xFFu) << 16) | ((c3 & 0xFFu) << 24));
}

// Lane-major coalesced packing:
// For H=1024 (chunks=32): each lane packs its own 32 codes (chunks 0..31) into 1 uint2 -> 256B coalesced per warp!
// For H=2048 (chunks=64): each lane packs its own 64 codes (chunks 0..63) into 1 uint4 -> 512B coalesced per warp!
__global__ void build_screened_lm_head_kernel(const __nv_bfloat16* __restrict__ embed,
                                              uint32_t* __restrict__ q2_codes,
                                              float* __restrict__ row_scales,
                                              int32_t V, int32_t H) {
    const int v = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (v >= V) { return; }
    const int lane   = threadIdx.x & 31;
    const int chunks = H >> 5; // 32 for H=1024, 64 for H=2048
    const int words_per_lane = chunks >> 4; // 2 for H=1024 (uint2), 4 for H=2048 (uint4)
    const __nv_bfloat16* row = embed + static_cast<int64_t>(v) * H;
    uint32_t* dst = q2_codes + static_cast<int64_t>(v) * (32 * words_per_lane) + lane * words_per_lane;

    float sq = 0.0f;
    for (int c = 0; c < chunks; ++c) {
        const float w = __bfloat162float(row[c * 32 + lane]);
        sq += w * w;
    }
    const float rms   = sqrtf(warp_allreduce_sum(sq) / static_cast<float>(H) + 1e-12f);
    const float scale = rms * 0.9957f;
    const float inv_s = 1.0f / scale;
    if (lane == 0) { row_scales[v] = scale; }

    for (int w = 0; w < words_per_lane; ++w) {
        uint32_t packed = 0u;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int c = w * 16 + i;
            const float h = had32_warp(__bfloat162float(row[c * 32 + lane]));
            const float u = h * inv_s;
            const uint32_t code = (u < -1.0f) ? 0u : ((u < 0.0f) ? 1u : ((u < 1.0f) ? 2u : 3u));
            packed |= (code << (2 * i));
        }
        dst[w] = packed;
    }
}

// Quantizes Hadamard-32(x) into lane-major int8x4 words so Pass 1 executes pure __dp4a!
__global__ void had32_transform_x_q8_kernel(const __nv_bfloat16* __restrict__ x,
                                            int32_t* __restrict__ x_q4,
                                            int32_t H, int32_t M) {
    const int m = blockIdx.x;
    if (m >= M) { return; }
    const int lane   = threadIdx.x & 31;
    const int chunks = H >> 5; // 32 or 64
    const int i32_per_lane = chunks >> 2; // 8 for H=1024, 16 for H=2048
    const __nv_bfloat16* xm = x + static_cast<int64_t>(m) * H;
    int32_t* out_m          = x_q4 + static_cast<int64_t>(m) * (32 * i32_per_lane);

    float buf[64];
    float amax = 0.0f;
    for (int c = 0; c < chunks; ++c) {
        const float hv = had32_warp(__bfloat162float(xm[c * 32 + lane]));
        buf[c] = hv;
        amax = fmaxf(amax, fabsf(hv));
    }
    const float inv_sc = 127.0f / fmaxf(warp_allreduce_max(amax), 1e-12f);
    for (int g = 0; g < i32_per_lane; ++g) {
        const int c0 = g * 4;
        const int8_t q0 = static_cast<int8_t>(max(-127, min(127, __float2int_rn(buf[c0 + 0] * inv_sc))));
        const int8_t q1 = static_cast<int8_t>(max(-127, min(127, __float2int_rn(buf[c0 + 1] * inv_sc))));
        const int8_t q2 = static_cast<int8_t>(max(-127, min(127, __float2int_rn(buf[c0 + 2] * inv_sc))));
        const int8_t q3 = static_cast<int8_t>(max(-127, min(127, __float2int_rn(buf[c0 + 3] * inv_sc))));
        const uint32_t word = (static_cast<uint32_t>(static_cast<uint8_t>(q0))) |
                              (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8) |
                              (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16) |
                              (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
        out_m[lane * i32_per_lane + g] = static_cast<int32_t>(word);
    }
}

constexpr int kScreenBlocks = 128;
constexpr int kCandPerBlock = 1;
constexpr int kTotalCands   = kScreenBlocks * kCandPerBlock; // 128 exact BF16 candidates, 2x SMs saturated!

// Ultra-fast coalesced __dp4a Pass 1 for M == 1 (100% register-resident x_q, 0 SMEM loads in inner loop!)
template <int W_PER_LANE> // 2 for H=1024 (uint2), 4 for H=2048 (uint4)
__global__ void screened_q2_dp4a_m1_kernel(const int32_t* __restrict__ x_q4,
                                           const uint32_t* __restrict__ q2_codes,
                                           const float* __restrict__ row_scales,
                                           int32_t* __restrict__ cand_ids,
                                           int32_t valid_v) {
    const int blk  = blockIdx.x;
    const int tid  = threadIdx.x; // 256 threads = 8 warps
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ int32_t s_lut[256];
    s_lut[tid] = unpack4_q2_to_i8x4(static_cast<uint32_t>(tid));
    __syncthreads();

    constexpr int I32_L = W_PER_LANE * 4; // 8 for H=1024, 16 for H=2048
    int32_t xq[I32_L];
    const int32_t* xl = x_q4 + lane * I32_L;
    #pragma unroll
    for (int i = 0; i < I32_L; ++i) { xq[i] = xl[i]; }

    const int rows_per_blk = (valid_v + kScreenBlocks - 1) / kScreenBlocks;
    const int v_beg        = blk * rows_per_blk;
    const int v_end        = min(valid_v, v_beg + rows_per_blk);

    float best = -1e30f;
    int best_v = 0;

    for (int v = v_beg + wid; v < v_end; v += 8) {
        int32_t acc = 0;
        if constexpr (W_PER_LANE == 2) {
            const uint2 cw = reinterpret_cast<const uint2*>(q2_codes)[static_cast<int64_t>(v) * 32 + lane];
            acc = __dp4a(s_lut[cw.x & 0xFFu],          xq[0], acc);
            acc = __dp4a(s_lut[(cw.x >> 8) & 0xFFu],   xq[1], acc);
            acc = __dp4a(s_lut[(cw.x >> 16) & 0xFFu],  xq[2], acc);
            acc = __dp4a(s_lut[(cw.x >> 24) & 0xFFu],  xq[3], acc);
            acc = __dp4a(s_lut[cw.y & 0xFFu],          xq[4], acc);
            acc = __dp4a(s_lut[(cw.y >> 8) & 0xFFu],   xq[5], acc);
            acc = __dp4a(s_lut[(cw.y >> 16) & 0xFFu],  xq[6], acc);
            acc = __dp4a(s_lut[(cw.y >> 24) & 0xFFu],  xq[7], acc);
        } else {
            const uint4 cw = reinterpret_cast<const uint4*>(q2_codes)[static_cast<int64_t>(v) * 32 + lane];
            const uint32_t w[4] = {cw.x, cw.y, cw.z, cw.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                acc = __dp4a(s_lut[w[k] & 0xFFu],          xq[k * 4 + 0], acc);
                acc = __dp4a(s_lut[(w[k] >> 8) & 0xFFu],   xq[k * 4 + 1], acc);
                acc = __dp4a(s_lut[(w[k] >> 16) & 0xFFu],  xq[k * 4 + 2], acc);
                acc = __dp4a(s_lut[(w[k] >> 24) & 0xFFu],  xq[k * 4 + 3], acc);
            }
        }
        const float score = static_cast<float>(warp_reduce_sum_i32(acc)) * row_scales[v];
        if (lane == 0 && score > best) { best = score; best_v = v; }
    }

    __shared__ float s_b[8];
    __shared__ int s_i[8];
    if (lane == 0) { s_b[wid] = best; s_i[wid] = best_v; }
    __syncthreads();
    if (tid == 0) {
        float bv = s_b[0]; int bi = s_i[0];
        for (int w = 1; w < 8; ++w) { if (s_b[w] > bv) { bv = s_b[w]; bi = s_i[w]; } }
        cand_ids[blk] = bi;
    }
}

// Multi-row coalesced __dp4a Pass 1: reads q2_codes ONCE across all M rows (ZERO stack spills!)
template <int W_PER_LANE, int MAX_M>
__global__ void screened_q2_dp4a_multi_kernel(const int32_t* __restrict__ x_q4,
                                              const uint32_t* __restrict__ q2_codes,
                                              const float* __restrict__ row_scales,
                                              int32_t* __restrict__ cand_ids,
                                              int32_t valid_v, int32_t M) {
    const int blk  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    constexpr int I32_L    = W_PER_LANE * 4;
    constexpr int ROW_I32  = 32 * I32_L;

    __shared__ int32_t s_lut[256];
    s_lut[tid] = unpack4_q2_to_i8x4(static_cast<uint32_t>(tid));
    extern __shared__ int32_t s_xq[]; // [M * ROW_I32] (only 10 KB for M=10, H=1024!)
    const int tot_i32 = M * ROW_I32;
    for (int i = tid; i < tot_i32; i += blockDim.x) { s_xq[i] = x_q4[i]; }
    __syncthreads();

    const int rows_per_blk = (valid_v + kScreenBlocks - 1) / kScreenBlocks;
    const int v_beg        = blk * rows_per_blk;
    const int v_end        = min(valid_v, v_beg + rows_per_blk);

    float best[MAX_M];
    int best_v[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) { best[m] = -1e30f; best_v[m] = 0; }

    for (int v = v_beg + wid; v < v_end; v += 8) {
        int32_t wv[I32_L];
        if constexpr (W_PER_LANE == 2) {
            const uint2 cw = reinterpret_cast<const uint2*>(q2_codes)[static_cast<int64_t>(v) * 32 + lane];
            wv[0] = s_lut[cw.x & 0xFFu];         wv[1] = s_lut[(cw.x >> 8) & 0xFFu];
            wv[2] = s_lut[(cw.x >> 16) & 0xFFu]; wv[3] = s_lut[(cw.x >> 24) & 0xFFu];
            wv[4] = s_lut[cw.y & 0xFFu];         wv[5] = s_lut[(cw.y >> 8) & 0xFFu];
            wv[6] = s_lut[(cw.y >> 16) & 0xFFu]; wv[7] = s_lut[(cw.y >> 24) & 0xFFu];
        } else {
            const uint4 cw = reinterpret_cast<const uint4*>(q2_codes)[static_cast<int64_t>(v) * 32 + lane];
            const uint32_t w[4] = {cw.x, cw.y, cw.z, cw.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                wv[k * 4 + 0] = s_lut[w[k] & 0xFFu];         wv[k * 4 + 1] = s_lut[(w[k] >> 8) & 0xFFu];
                wv[k * 4 + 2] = s_lut[(w[k] >> 16) & 0xFFu]; wv[k * 4 + 3] = s_lut[(w[k] >> 24) & 0xFFu];
            }
        }
        const float rsc = row_scales[v];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const int32_t* xm = s_xq + m * ROW_I32 + lane * I32_L;
                int32_t acc = 0;
                #pragma unroll
                for (int i = 0; i < I32_L; ++i) { acc = __dp4a(wv[i], xm[i], acc); }
                const float sc = static_cast<float>(warp_reduce_sum_i32(acc)) * rsc;
                if (lane == 0 && sc > best[m]) { best[m] = sc; best_v[m] = v; }
            }
        }
    }

    __shared__ float s_b[MAX_M][8];
    __shared__ int s_i[MAX_M][8];
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) { if (m < M) { s_b[m][wid] = best[m]; s_i[m][wid] = best_v[m]; } }
    }
    __syncthreads();
    if (tid < M) {
        const int m = tid;
        float bv = s_b[m][0]; int bi = s_i[m][0];
        for (int w = 1; w < 8; ++w) { if (s_b[m][w] > bv) { bv = s_b[m][w]; bi = s_i[m][w]; } }
        cand_ids[m * kTotalCands + blk] = bi;
    }
}

// INT8 Tensor-Core (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32) Screened LM Head Pass 1 (M=4..16):
// 128 threads = 4 warps = 64 vocab rows per iteration, 128B coalesced SMEM tile -> 5x+ faster than __dp4a!
template <int W_PER_LANE, int M_TILES>
__global__ void screened_q2_mma_multi_kernel(const int32_t* __restrict__ x_q4,
                                             const uint32_t* __restrict__ q2_codes,
                                             const float* __restrict__ row_scales,
                                             int32_t* __restrict__ cand_ids,
                                             int32_t valid_v, int32_t M) {
    constexpr int ROW_BYTES = 32 * W_PER_LANE * 4; // 256 (H=1024) or 512 (H=2048)
    constexpr int ROW_I32   = ROW_BYTES;           // 1 byte of q2 -> 1 int32 (4 int8s) of x_q4!
    constexpr int MAX_M     = M_TILES * 8;

    __shared__ uint32_t s_lut[256];
    __shared__ uint8_t s_q2[64 * 128]; // 8 KB coalesced 64x128B tile
    __shared__ float s_best[MAX_M][128];
    __shared__ int32_t s_best_v[MAX_M][128];

    const int blk  = blockIdx.x;
    const int tid  = threadIdx.x; // 0..127 (4 warps)
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tid4 = lane & 3;

    s_lut[tid]       = static_cast<uint32_t>(unpack4_q2_to_i8x4(static_cast<uint32_t>(tid)));
    s_lut[tid + 128] = static_cast<uint32_t>(unpack4_q2_to_i8x4(static_cast<uint32_t>(tid + 128)));

    const int rows_per_blk = (valid_v + kScreenBlocks - 1) / kScreenBlocks;
    const int v_beg        = blk * rows_per_blk;
    const int v_end        = min(valid_v, v_beg + rows_per_blk);

    float best[MAX_M];
    int best_v[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) { best[m] = -1e30f; best_v[m] = 0; }

    const uint8_t* q2_bytes = reinterpret_cast<const uint8_t*>(q2_codes);
    const int lr0 = wid * 16 + gid;
    const int lr1 = lr0 + 8;

    for (int v0 = v_beg; v0 < v_end; v0 += 64) {
        const int r0 = v0 + lr0;
        const int r1 = v0 + lr1;

        int32_t d0[M_TILES], d1[M_TILES], d2[M_TILES], d3[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) { d0[mt] = d1[mt] = d2[mt] = d3[mt] = 0; }

        for (int b_off = 0; b_off < ROW_BYTES; b_off += 128) {
            coop_load_64x128b(q2_bytes, ROW_BYTES, v0, v_end, b_off, s_q2);
            __syncthreads();

            #pragma unroll
            for (int tk = 0; tk < 16; ++tk) { // 16 x 8 bytes = 128 bytes
                const int k_i32 = b_off + tk * 8;
                const uint8_t* p0 = s_q2 + lr0 * 128 + tk * 8;
                const uint8_t* p1 = s_q2 + lr1 * 128 + tk * 8;
                const uint32_t a0 = s_lut[p0[tid4]];
                const uint32_t a2 = s_lut[p0[tid4 + 4]];
                const uint32_t a1 = s_lut[p1[tid4]];
                const uint32_t a3 = s_lut[p1[tid4 + 4]];

                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const int m_row = mt * 8 + gid;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (m_row < M) {
                        const uint32_t* xp = reinterpret_cast<const uint32_t*>(x_q4 + static_cast<int64_t>(m_row) * ROW_I32 + k_i32);
                        b0 = xp[tid4];
                        b1 = xp[tid4 + 4];
                    }
                    mma_m16n8k32_s8(d0[mt], d1[mt], d2[mt], d3[mt], a0, a1, a2, a3, b0, b1);
                }
            }
            __syncthreads();
        }

        const float sc0 = (r0 < v_end) ? row_scales[r0] : 0.0f;
        const float sc1 = (r1 < v_end) ? row_scales[r1] : 0.0f;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int c0 = mt * 8 + 2 * tid4;
            const int c1 = c0 + 1;
            if (r0 < v_end) {
                const float s0 = static_cast<float>(d0[mt]) * sc0;
                const float s1 = static_cast<float>(d1[mt]) * sc0;
                if (s0 > best[c0]) { best[c0] = s0; best_v[c0] = r0; }
                if (s1 > best[c1]) { best[c1] = s1; best_v[c1] = r0; }
            }
            if (r1 < v_end) {
                const float s2 = static_cast<float>(d2[mt]) * sc1;
                const float s3 = static_cast<float>(d3[mt]) * sc1;
                if (s2 > best[c0]) { best[c0] = s2; best_v[c0] = r1; }
                if (s3 > best[c1]) { best[c1] = s3; best_v[c1] = r1; }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            s_best[m][tid]   = best[m];
            s_best_v[m][tid] = best_v[m];
        }
    }
    __syncthreads();

    if (tid < M) {
        const int m = tid;
        float bv = s_best[m][0];
        int bi   = s_best_v[m][0];
        for (int t = 1; t < 128; ++t) {
            if (s_best[m][t] > bv) { bv = s_best[m][t]; bi = s_best_v[m][t]; }
        }
        cand_ids[m * kTotalCands + blk] = bi;
    }
}

__global__ void screened_q2_pass2_exact_kernel(const __nv_bfloat16* __restrict__ x,
                                               const __nv_bfloat16* __restrict__ embed,
                                               const int32_t* __restrict__ cand_ids,
                                               const LfmSampleParam* __restrict__ sample_params,
                                               int32_t* __restrict__ out_ids,
                                               int32_t H, int32_t M) {
    const int m    = blockIdx.x;
    if (m >= M) { return; }
    const int tid  = threadIdx.x; // 256 threads = 8 warps
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    extern __shared__ float s_xm[];
    for (int i = tid; i < H; i += blockDim.x) {
        s_xm[i] = __bfloat162float(x[static_cast<int64_t>(m) * H + i]);
    }
    __syncthreads();

    __shared__ float s_cand_logits[kTotalCands];
    __shared__ int s_cand_tok[kTotalCands];
    __shared__ int s_picked_tok[kTotalCands];
    __shared__ float s_picked_val[kTotalCands];
    __shared__ float s_probs[kTotalCands];
    const int k_vec = H >> 3;

    for (int ci = wid; ci < kTotalCands; ci += 8) {
        const int v = cand_ids[m * kTotalCands + ci];
        const uint4* w_row = reinterpret_cast<const uint4*>(embed + static_cast<int64_t>(v) * H);
        float dot = 0.0f;
        for (int kv = lane; kv < k_vec; kv += 32) {
            const uint4 wv = w_row[kv];
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const int k0 = kv << 3;
            const float4 x0 = *reinterpret_cast<const float4*>(s_xm + k0);
            const float4 x1 = *reinterpret_cast<const float4*>(s_xm + k0 + 4);
            const float2 w0 = __bfloat1622float2(wb[0]);
            const float2 w1 = __bfloat1622float2(wb[1]);
            const float2 w2 = __bfloat1622float2(wb[2]);
            const float2 w3 = __bfloat1622float2(wb[3]);
            dot += w0.x * x0.x + w0.y * x0.y + w1.x * x0.z + w1.y * x0.w +
                   w2.x * x1.x + w2.y * x1.y + w3.x * x1.z + w3.y * x1.w;
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            s_cand_logits[ci] = dot;
            s_cand_tok[ci]    = v;
        }
    }
    __syncthreads();

    if (tid == 0) {
        const float temp = (sample_params != nullptr) ? sample_params[m].temperature : 0.0f;
        if (temp <= 0.0f) {
            float bv = -1e30f;
            int bi   = 0;
            for (int i = 0; i < kTotalCands; ++i) {
                if (s_cand_logits[i] > bv || (s_cand_logits[i] == bv && s_cand_tok[i] < bi)) {
                    bv = s_cand_logits[i];
                    bi = s_cand_tok[i];
                }
            }
            out_ids[m] = bi;
        } else {
            const int raw_k   = sample_params[m].top_k;
            const int top_k   = (raw_k > 0 && raw_k < kTotalCands) ? raw_k : kTotalCands;
            const float top_p = (sample_params[m].top_p > 0.0f && sample_params[m].top_p <= 1.0f)
                                    ? sample_params[m].top_p : 1.0f;
            const float inv_t = 1.0f / temp;

            int n_sel = 0;
            for (int k = 0; k < top_k; ++k) {
                int best_idx = -1;
                float best_v = -1e30f;
                for (int i = 0; i < kTotalCands; ++i) {
                    const float v = s_cand_logits[i];
                    if (v > best_v) { best_v = v; best_idx = i; }
                }
                if (best_idx < 0 || best_v <= -1e29f) { break; }
                const int tok = s_cand_tok[best_idx];
                s_cand_logits[best_idx] = -1e30f;
                bool dup = false;
                for (int j = 0; j < n_sel; ++j) {
                    if (s_picked_tok[j] == tok) { dup = true; break; }
                }
                if (!dup) {
                    s_picked_tok[n_sel] = tok;
                    s_picked_val[n_sel] = best_v;
                    ++n_sel;
                }
            }
            if (n_sel == 0) { out_ids[m] = s_cand_tok[0]; return; }

            const float max_l = s_picked_val[0];
            float sum_p = 0.0f;
            for (int i = 0; i < n_sel; ++i) {
                const float p = expf((s_picked_val[i] - max_l) * inv_t);
                s_probs[i] = p;
                sum_p += p;
            }
            const float p_thresh = top_p * sum_p;
            float kept_sum = 0.0f;
            int n_keep = 0;
            for (int i = 0; i < n_sel; ++i) {
                kept_sum += s_probs[i];
                ++n_keep;
                if (kept_sum >= p_thresh) { break; }
            }
            uint32_t st = sample_params[m].rng_state * 747796405u + 2891336453u;
            uint32_t w  = ((st >> ((st >> 28u) + 4u)) ^ st) * 277803737u;
            w = (w >> 22u) ^ w;
            const float u = static_cast<float>(w >> 8) * (1.0f / 16777216.0f) * kept_sum;
            float acc = 0.0f;
            int chosen = s_picked_tok[0];
            for (int i = 0; i < n_keep; ++i) {
                acc += s_probs[i];
                if (u <= acc) { chosen = s_picked_tok[i]; break; }
            }
            out_ids[m] = chosen;
        }
    }
}

__global__ void screened_q2_pass2_topk_kernel(const __nv_bfloat16* __restrict__ x,
                                              const __nv_bfloat16* __restrict__ embed_bf16,
                                              const int32_t* __restrict__ cand_ids,
                                              int32_t* __restrict__ out_ids,
                                              float* __restrict__ out_logits,
                                              int32_t H, int32_t M, int32_t topk) {
    const int m = blockIdx.x;
    if (m >= M) { return; }
    extern __shared__ float s_xm[];
    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int nwarps = blockDim.x >> 5;

    const __nv_bfloat16* xm = x + static_cast<int64_t>(m) * H;
    for (int i = tid; i < H; i += blockDim.x) { s_xm[i] = __bfloat162float(xm[i]); }
    __syncthreads();

    __shared__ float s_cand_logits[kTotalCands];
    __shared__ int s_cand_tok[kTotalCands];
    const int32_t* cm = cand_ids + static_cast<int64_t>(m) * kTotalCands;
    const int k_vec   = H >> 3;

    for (int ci = wid; ci < kTotalCands; ci += nwarps) {
        const int v = cm[ci];
        const uint4* w_row = reinterpret_cast<const uint4*>(embed_bf16 + static_cast<int64_t>(v) * H);
        float dot = 0.0f;
        for (int kv = lane; kv < k_vec; kv += 32) {
            const uint4 wv = w_row[kv];
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const int k0 = kv << 3;
            const float4 x0 = *reinterpret_cast<const float4*>(s_xm + k0);
            const float4 x1 = *reinterpret_cast<const float4*>(s_xm + k0 + 4);
            const float2 w0 = __bfloat1622float2(wb[0]);
            const float2 w1 = __bfloat1622float2(wb[1]);
            const float2 w2 = __bfloat1622float2(wb[2]);
            const float2 w3 = __bfloat1622float2(wb[3]);
            dot += w0.x * x0.x + w0.y * x0.y + w1.x * x0.z + w1.y * x0.w +
                   w2.x * x1.x + w2.y * x1.y + w3.x * x1.z + w3.y * x1.w;
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            s_cand_logits[ci] = dot;
            s_cand_tok[ci]    = v;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int32_t* dst_i = out_ids + static_cast<int64_t>(m) * topk;
        float* dst_l   = out_logits + static_cast<int64_t>(m) * topk;
        int n_sel = 0;
        for (int iter = 0; iter < kTotalCands && n_sel < topk; ++iter) {
            int best_idx = -1;
            float best_v = -1e30f;
            int best_tok = 0x7fffffff;
            for (int i = 0; i < kTotalCands; ++i) {
                const float v = s_cand_logits[i];
                const int tk  = s_cand_tok[i];
                if (v > best_v || (v == best_v && tk < best_tok)) {
                    best_v = v; best_idx = i; best_tok = tk;
                }
            }
            if (best_idx < 0 || best_v <= -1e29f) { break; }
            s_cand_logits[best_idx] = -1e30f;
            bool dup = false;
            for (int j = 0; j < n_sel; ++j) {
                if (dst_i[j] == best_tok) { dup = true; break; }
            }
            if (!dup) {
                dst_i[n_sel] = best_tok;
                dst_l[n_sel] = best_v;
                ++n_sel;
            }
        }
        for (int k = n_sel; k < topk; ++k) {
            dst_i[k] = (n_sel > 0) ? dst_i[0] : 0;
            dst_l[k] = -1e30f;
        }
    }
}

__global__ void argmax_fp32_kernel(const float* __restrict__ logits, int32_t V, int32_t valid_v,
                                   int32_t* __restrict__ out_ids, int32_t M) {
    const int m = blockIdx.x;
    if (m >= M) { return; }
    const float* row = logits + static_cast<int64_t>(m) * V;
    float bv = -1e30f;
    int bi   = 0;
    for (int i = threadIdx.x; i < valid_v; i += blockDim.x) {
        const float v = row[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    __shared__ float s_v[256];
    __shared__ int s_i[256];
    s_v[threadIdx.x] = bv;
    s_i[threadIdx.x] = bi;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            if (s_v[threadIdx.x + s] > s_v[threadIdx.x] ||
                (s_v[threadIdx.x + s] == s_v[threadIdx.x] && s_i[threadIdx.x + s] < s_i[threadIdx.x])) {
                s_v[threadIdx.x] = s_v[threadIdx.x + s];
                s_i[threadIdx.x] = s_i[threadIdx.x + s];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) { out_ids[m] = s_i[0]; }
}

__global__ void small_bf16_linear_kernel(const __nv_bfloat16* __restrict__ x,
                                         const __nv_bfloat16* __restrict__ w,
                                         __nv_bfloat16* __restrict__ out,
                                         int32_t N, int32_t K, int32_t M) {
    const int row = blockIdx.x;
    const int m   = blockIdx.y;
    if (row >= N || m >= M) { return; }
    const int lane = threadIdx.x & 31;
    const __nv_bfloat16* xm = x + static_cast<int64_t>(m) * K;
    const __nv_bfloat16* wr = w + static_cast<int64_t>(row) * K;
    float sum = 0.0f;
    for (int k = lane * 2; k < K; k += 64) {
        const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xm + k));
        const float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(wr + k));
        sum += xf.x * wf.x + xf.y * wf.y;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) { out[static_cast<int64_t>(m) * N + row] = __float2bfloat16_rn(sum); }
}

// ============================================================================
// 7. LFM2.5-24B-A2B MoE Kernels (3-Tier Grouped-Expert: M=1 0-SMEM, M=2..16 GPU-Grouped 0-SMEM, M>16 Prefill cuBLAS)
// ============================================================================

// Multi-SM Router GEMV: grid = (ceil(E/4), M), 4 warps/CTA (1 warp per expert), 0 SMEM, uint4 coalesced loads!
__global__ void moe_route_gemv_kernel(const __nv_bfloat16* __restrict__ x,
                                      const __nv_bfloat16* __restrict__ gate_w,
                                      float* __restrict__ gate_logits,
                                      int32_t H, int32_t E, int32_t M) {
    const int e = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int m = blockIdx.y;
    if (e >= E || m >= M) { return; }
    const int lane  = threadIdx.x & 31;
    const int h_vec = H >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * H);
    const uint4* gv = reinterpret_cast<const uint4*>(gate_w + static_cast<int64_t>(e) * H);
    float dot = 0.0f;
    for (int kv = lane; kv < h_vec; kv += 32) {
        const uint4 xw = __ldg(xv + kv);
        const uint4 gw = __ldg(gv + kv);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xw);
        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gw);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 xf = __bfloat1622float2(xb[i]);
            const float2 gf = __bfloat1622float2(gb[i]);
            dot += xf.x * gf.x + xf.y * gf.y;
        }
    }
    dot = warp_reduce_sum(dot);
    if (lane == 0) { gate_logits[static_cast<int64_t>(m) * E + e] = dot; }
}

// Warp-parallel top-k router selection (1 warp/token, 0 SMEM, 5-shfl butterfly argmax -> ~1.8 us vs 31 us serial!)
__global__ void moe_route_topk_kernel(const float* __restrict__ gate_logits,
                                      const void* __restrict__ expert_bias,
                                      bool bias_is_fp32, bool use_bias, bool norm_topk, float scale,
                                      int32_t* __restrict__ top_ids, float* __restrict__ top_weights,
                                      int32_t E, int32_t top_k, int32_t M) {
    const int m = blockIdx.x;
    if (m >= M) { return; }
    const int lane   = threadIdx.x & 31;
    const float* row = gate_logits + static_cast<int64_t>(m) * E;

    // Each lane holds up to 4 experts (supports E <= 128 in registers with zero SMEM!)
    float sig[4], sel[4];
    int eid[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = lane + i * 32;
        eid[i] = e;
        if (e < E) {
            const float s = 1.0f / (1.0f + expf(-row[e]));
            float b = 0.0f;
            if (use_bias && expert_bias != nullptr) {
                b = bias_is_fp32 ? static_cast<const float*>(expert_bias)[e]
                                 : __bfloat162float(static_cast<const __nv_bfloat16*>(expert_bias)[e]);
            }
            sig[i] = s;
            sel[i] = s + b;
        } else {
            sig[i] = 0.0f;
            sel[i] = -1e30f;
        }
    }

    int chosen[8];
    float w[8];
    float wsum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float bv = sel[0], bs = sig[0];
        int bi   = eid[0];
        #pragma unroll
        for (int i = 1; i < 4; ++i) {
            if (sel[i] > bv || (sel[i] == bv && eid[i] < bi)) {
                bv = sel[i]; bs = sig[i]; bi = eid[i];
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const float os = __shfl_xor_sync(0xffffffffu, bs, off);
            const int oi   = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bs = os; bi = oi; }
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (eid[i] == bi) { sel[i] = -1e30f; }
        }
        if (lane == 0) {
            chosen[k] = bi;
            w[k]      = bs;
            wsum += bs;
        }
    }
    if (lane == 0) {
        const float inv = norm_topk ? (scale / (wsum + 1e-6f)) : scale;
        for (int k = 0; k < top_k; ++k) {
            top_ids[m * top_k + k]     = chosen[k];
            top_weights[m * top_k + k] = w[k] * inv;
        }
    }
}

// Compile-time QT templated zero-SMEM L1-cached BF16-input expert dot product (QT: 0=NVFP4, 1=FP8, 2=Q8, 3=BF16, 4=MXFP4)
// Zero SMEM + zero runtime branches -> ~28 regs, 6 CTAs/SM occupancy, ~235 GB/s sustained on GB10!
template <int QT, int CN>
__device__ __forceinline__ void dot_expert_row_bf16(const __nv_bfloat16* const xs[CN], const void* w_data,
                                                    const void* w_scales, float w_div, int row, int K,
                                                    int lane, float out_acc[CN]) {
    #pragma unroll
    for (int t = 0; t < CN; ++t) { out_acc[t] = 0.0f; }

    if constexpr (QT == 0) { // NVFP4
        const int k_tiles     = K >> 6;
        const int chunks32    = K >> 5;
        const float inv_div   = w_div > 0.0f ? (1.0f / w_div) : 1.0f;
        const uint4* w_row    = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(w_data) +
                                                               static_cast<int64_t>(row) * (K >> 1));
        const uint8_t* sc_ptr = static_cast<const uint8_t*>(w_scales);
        for (int c32 = lane; c32 < chunks32; c32 += 32) {
            const uint4 p    = __ldg(w_row + c32);
            const uint8_t* b = reinterpret_cast<const uint8_t*>(&p);
            const int g0     = c32 << 1;
            const float sc0  = nvfp4_group_scale(sc_ptr, row, g0, k_tiles, inv_div);
            const float sc1  = nvfp4_group_scale(sc_ptr, row, g0 + 1, k_tiles, inv_div);
            float d0[CN], d1[CN];
            #pragma unroll
            for (int t = 0; t < CN; ++t) { d0[t] = 0.0f; d1[t] = 0.0f; }
            const int k0 = c32 << 5;
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const float2 w0 = e2m1x2_to_f32x2(b[u * 4 + 0]);
                const float2 w1 = e2m1x2_to_f32x2(b[u * 4 + 1]);
                const float2 w2 = e2m1x2_to_f32x2(b[u * 4 + 2]);
                const float2 w3 = e2m1x2_to_f32x2(b[u * 4 + 3]);
                const float2 w4 = e2m1x2_to_f32x2(b[8 + u * 4 + 0]);
                const float2 w5 = e2m1x2_to_f32x2(b[8 + u * 4 + 1]);
                const float2 w6 = e2m1x2_to_f32x2(b[8 + u * 4 + 2]);
                const float2 w7 = e2m1x2_to_f32x2(b[8 + u * 4 + 3]);
                #pragma unroll
                for (int t = 0; t < CN; ++t) {
                    const uint4* xv = reinterpret_cast<const uint4*>(xs[t] + k0);
                    const uint4 x0  = __ldg(xv + u);
                    const uint4 x1  = __ldg(xv + 2 + u);
                    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                    const float2 f0 = __bfloat1622float2(b0[0]), f1 = __bfloat1622float2(b0[1]);
                    const float2 f2 = __bfloat1622float2(b0[2]), f3 = __bfloat1622float2(b0[3]);
                    const float2 f4 = __bfloat1622float2(b1[0]), f5 = __bfloat1622float2(b1[1]);
                    const float2 f6 = __bfloat1622float2(b1[2]), f7 = __bfloat1622float2(b1[3]);
                    d0[t] += w0.x * f0.x + w0.y * f0.y + w1.x * f1.x + w1.y * f1.y +
                             w2.x * f2.x + w2.y * f2.y + w3.x * f3.x + w3.y * f3.y;
                    d1[t] += w4.x * f4.x + w4.y * f4.y + w5.x * f5.x + w5.y * f5.y +
                             w6.x * f6.x + w6.y * f6.y + w7.x * f7.x + w7.y * f7.y;
                }
            }
            #pragma unroll
            for (int t = 0; t < CN; ++t) { out_acc[t] += d0[t] * sc0 + d1[t] * sc1; }
        }
    } else if constexpr (QT == 1) { // FP8_E4M3FN_ROW_BF16
        const float sc     = __bfloat162float(static_cast<const __nv_bfloat16*>(w_scales)[row]);
        const uint4* w_row = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(w_data) +
                                                            static_cast<int64_t>(row) * K);
        const int k_vec    = K >> 4;
        for (int kv = lane; kv < k_vec; kv += 32) {
            const uint4 wv        = __ldg(w_row + kv);
            const uint16_t* pairs = reinterpret_cast<const uint16_t*>(&wv);
            const int k0          = kv << 4;
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const float2 w0 = fp8x2_to_f32x2(pairs[u * 4 + 0]);
                const float2 w1 = fp8x2_to_f32x2(pairs[u * 4 + 1]);
                const float2 w2 = fp8x2_to_f32x2(pairs[u * 4 + 2]);
                const float2 w3 = fp8x2_to_f32x2(pairs[u * 4 + 3]);
                #pragma unroll
                for (int t = 0; t < CN; ++t) {
                    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xs[t] + k0) + u);
                    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    const float2 f0 = __bfloat1622float2(xb[0]), f1 = __bfloat1622float2(xb[1]);
                    const float2 f2 = __bfloat1622float2(xb[2]), f3 = __bfloat1622float2(xb[3]);
                    out_acc[t] += w0.x * f0.x + w0.y * f0.y + w1.x * f1.x + w1.y * f1.y +
                                  w2.x * f2.x + w2.y * f2.y + w3.x * f3.x + w3.y * f3.y;
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < CN; ++t) { out_acc[t] *= sc; }
    } else if constexpr (QT == 2) { // Q8_G32_FP16
        const int groups    = K >> 5;
        const uint4* w_row  = reinterpret_cast<const uint4*>(static_cast<const int8_t*>(w_data) +
                                                             static_cast<int64_t>(row) * K);
        const __half* s_row = static_cast<const __half*>(w_scales) + static_cast<int64_t>(row) * groups;
        const int k_vec     = K >> 4;
        for (int kv = lane; kv < k_vec; kv += 32) {
            const float sc  = __half2float(s_row[kv >> 1]);
            const uint4 wv  = __ldg(w_row + kv);
            const int8_t* b = reinterpret_cast<const int8_t*>(&wv);
            const int k0    = kv << 4;
            float d[CN];
            #pragma unroll
            for (int t = 0; t < CN; ++t) { d[t] = 0.0f; }
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                #pragma unroll
                for (int t = 0; t < CN; ++t) {
                    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xs[t] + k0) + u);
                    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    const float2 f0 = __bfloat1622float2(xb[0]), f1 = __bfloat1622float2(xb[1]);
                    const float2 f2 = __bfloat1622float2(xb[2]), f3 = __bfloat1622float2(xb[3]);
                    d[t] += float(b[u * 8 + 0]) * f0.x + float(b[u * 8 + 1]) * f0.y +
                            float(b[u * 8 + 2]) * f1.x + float(b[u * 8 + 3]) * f1.y +
                            float(b[u * 8 + 4]) * f2.x + float(b[u * 8 + 5]) * f2.y +
                            float(b[u * 8 + 6]) * f3.x + float(b[u * 8 + 7]) * f3.y;
                }
            }
            #pragma unroll
            for (int t = 0; t < CN; ++t) { out_acc[t] += d[t] * sc; }
        }
    } else if constexpr (QT == 4) { // MXFP4
        const int chunks32    = K >> 5;
        const uint4* w_row    = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(w_data) +
                                                               static_cast<int64_t>(row) * (K >> 1));
        const uint8_t* sc_ptr = static_cast<const uint8_t*>(w_scales);
        for (int c32 = lane; c32 < chunks32; c32 += 32) {
            const uint4 p    = __ldg(w_row + c32);
            const uint8_t* b = reinterpret_cast<const uint8_t*>(&p);
            const float sc   = mxfp4_group_scale(sc_ptr, row, c32, chunks32);
            float d[CN];
            #pragma unroll
            for (int t = 0; t < CN; ++t) { d[t] = 0.0f; }
            const int k0 = c32 << 5;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float2 w0 = e2m1x2_to_f32x2(b[u * 4 + 0]);
                const float2 w1 = e2m1x2_to_f32x2(b[u * 4 + 1]);
                const float2 w2 = e2m1x2_to_f32x2(b[u * 4 + 2]);
                const float2 w3 = e2m1x2_to_f32x2(b[u * 4 + 3]);
                #pragma unroll
                for (int t = 0; t < CN; ++t) {
                    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xs[t] + k0) + u);
                    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    const float2 f0 = __bfloat1622float2(xb[0]), f1 = __bfloat1622float2(xb[1]);
                    const float2 f2 = __bfloat1622float2(xb[2]), f3 = __bfloat1622float2(xb[3]);
                    d[t] += w0.x * f0.x + w0.y * f0.y + w1.x * f1.x + w1.y * f1.y +
                            w2.x * f2.x + w2.y * f2.y + w3.x * f3.x + w3.y * f3.y;
                }
            }
            #pragma unroll
            for (int t = 0; t < CN; ++t) { out_acc[t] += d[t] * sc; }
        }
    } else { // BF16
        const uint4* w_row = reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(w_data) +
                                                            static_cast<int64_t>(row) * K);
        const int k_vec    = K >> 3;
        for (int kv = lane; kv < k_vec; kv += 32) {
            const uint4 wv           = __ldg(w_row + kv);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const float2 w0 = __bfloat1622float2(wb[0]), w1 = __bfloat1622float2(wb[1]);
            const float2 w2 = __bfloat1622float2(wb[2]), w3 = __bfloat1622float2(wb[3]);
            #pragma unroll
            for (int t = 0; t < CN; ++t) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xs[t]) + kv);
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                const float2 f0 = __bfloat1622float2(xb[0]), f1 = __bfloat1622float2(xb[1]);
                const float2 f2 = __bfloat1622float2(xb[2]), f3 = __bfloat1622float2(xb[3]);
                out_acc[t] += w0.x * f0.x + w0.y * f0.y + w1.x * f1.x + w1.y * f1.y +
                              w2.x * f2.x + w2.y * f2.y + w3.x * f3.x + w3.y * f3.y;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < CN; ++t) { out_acc[t] = warp_reduce_sum(out_acc[t]); }
}

template <int QT>
__global__ void moe_slot_swiglu_fast_kernel(const __nv_bfloat16* __restrict__ x,
                                            const MoeExpertPointers* __restrict__ table,
                                            const int32_t* __restrict__ top_ids,
                                            __nv_bfloat16* __restrict__ mid,
                                            int32_t H, int32_t Ie, int32_t top_k, int32_t M) {
    const int slot = blockIdx.y;
    const int row  = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (slot >= M * top_k || row >= Ie) { return; }
    const int m    = slot / top_k;
    const int lane = threadIdx.x & 31;
    const int e    = top_ids[slot];
    const MoeExpertPointers ep = table[e];
    const __nv_bfloat16* xs[1] = {x + static_cast<int64_t>(m) * H};
    float g[1], u[1];
    dot_expert_row_bf16<QT, 1>(xs, ep.w1_data, ep.w1_scales, ep.w1_div, row, H, lane, g);
    dot_expert_row_bf16<QT, 1>(xs, ep.w3_data, ep.w3_scales, ep.w3_div, row, H, lane, u);
    if (lane == 0) { mid[static_cast<int64_t>(slot) * Ie + row] = __float2bfloat16_rn(silu_f(g[0]) * u[0]); }
}

template <int QT>
__global__ void moe_slot_down_accum_fast_kernel(const __nv_bfloat16* __restrict__ mid,
                                                const MoeExpertPointers* __restrict__ table,
                                                const int32_t* __restrict__ top_ids,
                                                const float* __restrict__ top_weights,
                                                __nv_bfloat16* __restrict__ out,
                                                int32_t H, int32_t Ie, int32_t top_k,
                                                int32_t M, bool accumulate) {
    const int m   = blockIdx.y;
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (m >= M || row >= H) { return; }
    const int lane = threadIdx.x & 31;
    float total = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int slot = m * top_k + k;
        const int e    = top_ids[slot];
        const float w  = top_weights[slot];
        const MoeExpertPointers ep = table[e];
        const __nv_bfloat16* ms[1] = {mid + static_cast<int64_t>(slot) * Ie};
        float y[1];
        dot_expert_row_bf16<QT, 1>(ms, ep.w2_data, ep.w2_scales, ep.w2_div, row, Ie, lane, y);
        total += w * y[0];
    }
    if (lane == 0) {
        const int64_t idx = static_cast<int64_t>(m) * H + row;
        if (accumulate) { total += __bfloat162float(out[idx]); }
        out[idx] = __float2bfloat16_rn(total);
    }
}

// Path 2 (M in [2..16], 100% CUDA-Graph Safe, 0 SMEM, compile-time QT): GPU-grouped expert weight reuse!
__global__ void moe_group_slots_gpu_kernel(const int32_t* __restrict__ top_ids,
                                           int32_t* __restrict__ exp_counts,
                                           int32_t* __restrict__ exp_toks,
                                           int32_t* __restrict__ exp_slots,
                                           int32_t E, int32_t M, int32_t top_k) {
    __shared__ int32_t s_ids[128];
    const int total = M * top_k;
    if (threadIdx.x < total) { s_ids[threadIdx.x] = top_ids[threadIdx.x]; }
    __syncthreads();
    const int e = threadIdx.x;
    if (e < E) {
        int cnt = 0;
        for (int s = 0; s < total; ++s) {
            if (s_ids[s] == e) {
                exp_toks[e * 16 + cnt]  = s / top_k;
                exp_slots[e * 16 + cnt] = s;
                ++cnt;
            }
        }
        exp_counts[e] = cnt;
    }
}

template <int QT>
__global__ void moe_grouped_swiglu_fast_kernel(const __nv_bfloat16* __restrict__ x,
                                               const MoeExpertPointers* __restrict__ table,
                                               const int32_t* __restrict__ exp_counts,
                                               const int32_t* __restrict__ exp_toks,
                                               const int32_t* __restrict__ exp_slots,
                                               __nv_bfloat16* __restrict__ mid,
                                               int32_t H, int32_t Ie) {
    const int e   = blockIdx.y;
    const int cnt = exp_counts[e];
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (cnt == 0 || row >= Ie) { return; }

    const int lane = threadIdx.x & 31;
    const MoeExpertPointers ep = table[e];

    for (int t0 = 0; t0 < cnt; t0 += 4) {
        const int cn = min(4, cnt - t0);
        if (cn == 1) {
            const __nv_bfloat16* xs[1] = {x + static_cast<int64_t>(exp_toks[e * 16 + t0]) * H};
            float g[1], u[1];
            dot_expert_row_bf16<QT, 1>(xs, ep.w1_data, ep.w1_scales, ep.w1_div, row, H, lane, g);
            dot_expert_row_bf16<QT, 1>(xs, ep.w3_data, ep.w3_scales, ep.w3_div, row, H, lane, u);
            if (lane == 0) {
                const int slot = exp_slots[e * 16 + t0];
                mid[static_cast<int64_t>(slot) * Ie + row] = __float2bfloat16_rn(silu_f(g[0]) * u[0]);
            }
        } else if (cn == 2) {
            const __nv_bfloat16* xs[2] = {
                x + static_cast<int64_t>(exp_toks[e * 16 + t0 + 0]) * H,
                x + static_cast<int64_t>(exp_toks[e * 16 + t0 + 1]) * H,
            };
            float g[2], u[2];
            dot_expert_row_bf16<QT, 2>(xs, ep.w1_data, ep.w1_scales, ep.w1_div, row, H, lane, g);
            dot_expert_row_bf16<QT, 2>(xs, ep.w3_data, ep.w3_scales, ep.w3_div, row, H, lane, u);
            if (lane == 0) {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int slot = exp_slots[e * 16 + t0 + i];
                    mid[static_cast<int64_t>(slot) * Ie + row] = __float2bfloat16_rn(silu_f(g[i]) * u[i]);
                }
            }
        } else if (cn == 3) {
            const __nv_bfloat16* xs[3] = {
                x + static_cast<int64_t>(exp_toks[e * 16 + t0 + 0]) * H,
                x + static_cast<int64_t>(exp_toks[e * 16 + t0 + 1]) * H,
                x + static_cast<int64_t>(exp_toks[e * 16 + t0 + 2]) * H,
            };
            float g[3], u[3];
            dot_expert_row_bf16<QT, 3>(xs, ep.w1_data, ep.w1_scales, ep.w1_div, row, H, lane, g);
            dot_expert_row_bf16<QT, 3>(xs, ep.w3_data, ep.w3_scales, ep.w3_div, row, H, lane, u);
            if (lane == 0) {
                #pragma unroll
                for (int i = 0; i < 3; ++i) {
                    const int slot = exp_slots[e * 16 + t0 + i];
                    mid[static_cast<int64_t>(slot) * Ie + row] = __float2bfloat16_rn(silu_f(g[i]) * u[i]);
                }
            }
        } else {
            const __nv_bfloat16* xs[4] = {
                x + static_cast<int64_t>(exp_toks[e * 16 + t0 + 0]) * H,
                x + static_cast<int64_t>(exp_toks[e * 16 + t0 + 1]) * H,
                x + static_cast<int64_t>(exp_toks[e * 16 + t0 + 2]) * H,
                x + static_cast<int64_t>(exp_toks[e * 16 + t0 + 3]) * H,
            };
            float g[4], u[4];
            dot_expert_row_bf16<QT, 4>(xs, ep.w1_data, ep.w1_scales, ep.w1_div, row, H, lane, g);
            dot_expert_row_bf16<QT, 4>(xs, ep.w3_data, ep.w3_scales, ep.w3_div, row, H, lane, u);
            if (lane == 0) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int slot = exp_slots[e * 16 + t0 + i];
                    mid[static_cast<int64_t>(slot) * Ie + row] = __float2bfloat16_rn(silu_f(g[i]) * u[i]);
                }
            }
        }
    }
}

template <int QT>
__global__ void moe_grouped_down_fast_kernel(const __nv_bfloat16* __restrict__ mid,
                                             const MoeExpertPointers* __restrict__ table,
                                             const int32_t* __restrict__ exp_counts,
                                             const int32_t* __restrict__ exp_slots,
                                             __nv_bfloat16* __restrict__ slot_out,
                                             int32_t H, int32_t Ie) {
    const int e   = blockIdx.y;
    const int cnt = exp_counts[e];
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (cnt == 0 || row >= H) { return; }

    const int lane = threadIdx.x & 31;
    const MoeExpertPointers ep = table[e];

    for (int t0 = 0; t0 < cnt; t0 += 4) {
        const int cn = min(4, cnt - t0);
        if (cn == 1) {
            const int s0 = exp_slots[e * 16 + t0];
            const __nv_bfloat16* ms[1] = {mid + static_cast<int64_t>(s0) * Ie};
            float y[1];
            dot_expert_row_bf16<QT, 1>(ms, ep.w2_data, ep.w2_scales, ep.w2_div, row, Ie, lane, y);
            if (lane == 0) { slot_out[static_cast<int64_t>(s0) * H + row] = __float2bfloat16_rn(y[0]); }
        } else if (cn == 2) {
            const int s0 = exp_slots[e * 16 + t0 + 0], s1 = exp_slots[e * 16 + t0 + 1];
            const __nv_bfloat16* ms[2] = {mid + static_cast<int64_t>(s0) * Ie, mid + static_cast<int64_t>(s1) * Ie};
            float y[2];
            dot_expert_row_bf16<QT, 2>(ms, ep.w2_data, ep.w2_scales, ep.w2_div, row, Ie, lane, y);
            if (lane == 0) {
                slot_out[static_cast<int64_t>(s0) * H + row] = __float2bfloat16_rn(y[0]);
                slot_out[static_cast<int64_t>(s1) * H + row] = __float2bfloat16_rn(y[1]);
            }
        } else if (cn == 3) {
            const int s0 = exp_slots[e * 16 + t0 + 0], s1 = exp_slots[e * 16 + t0 + 1], s2 = exp_slots[e * 16 + t0 + 2];
            const __nv_bfloat16* ms[3] = {
                mid + static_cast<int64_t>(s0) * Ie,
                mid + static_cast<int64_t>(s1) * Ie,
                mid + static_cast<int64_t>(s2) * Ie,
            };
            float y[3];
            dot_expert_row_bf16<QT, 3>(ms, ep.w2_data, ep.w2_scales, ep.w2_div, row, Ie, lane, y);
            if (lane == 0) {
                slot_out[static_cast<int64_t>(s0) * H + row] = __float2bfloat16_rn(y[0]);
                slot_out[static_cast<int64_t>(s1) * H + row] = __float2bfloat16_rn(y[1]);
                slot_out[static_cast<int64_t>(s2) * H + row] = __float2bfloat16_rn(y[2]);
            }
        } else {
            const int s0 = exp_slots[e * 16 + t0 + 0], s1 = exp_slots[e * 16 + t0 + 1];
            const int s2 = exp_slots[e * 16 + t0 + 2], s3 = exp_slots[e * 16 + t0 + 3];
            const __nv_bfloat16* ms[4] = {
                mid + static_cast<int64_t>(s0) * Ie, mid + static_cast<int64_t>(s1) * Ie,
                mid + static_cast<int64_t>(s2) * Ie, mid + static_cast<int64_t>(s3) * Ie,
            };
            float y[4];
            dot_expert_row_bf16<QT, 4>(ms, ep.w2_data, ep.w2_scales, ep.w2_div, row, Ie, lane, y);
            if (lane == 0) {
                slot_out[static_cast<int64_t>(s0) * H + row] = __float2bfloat16_rn(y[0]);
                slot_out[static_cast<int64_t>(s1) * H + row] = __float2bfloat16_rn(y[1]);
                slot_out[static_cast<int64_t>(s2) * H + row] = __float2bfloat16_rn(y[2]);
                slot_out[static_cast<int64_t>(s3) * H + row] = __float2bfloat16_rn(y[3]);
            }
        }
    }
}

__global__ void moe_reduce_slots_kernel(const __nv_bfloat16* __restrict__ slot_out,
                                        const float* __restrict__ top_weights,
                                        __nv_bfloat16* __restrict__ out,
                                        int32_t H, int32_t top_k, int32_t M, bool accumulate) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int m   = blockIdx.y;
    if (row >= H || m >= M) { return; }
    float acc = accumulate ? __bfloat162float(out[static_cast<int64_t>(m) * H + row]) : 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int slot = m * top_k + k;
        acc += top_weights[slot] * __bfloat162float(slot_out[static_cast<int64_t>(slot) * H + row]);
    }
    out[static_cast<int64_t>(m) * H + row] = __float2bfloat16_rn(acc);
}

// Path 3 (M > 16 Prefill): Gather -> Per-Expert Tensor-Core cuBLAS / MMA -> Deterministic Weighted Reduce!
__global__ void moe_gather_rows_kernel(const __nv_bfloat16* __restrict__ x,
                                       const int32_t* __restrict__ gather_toks,
                                       __nv_bfloat16* __restrict__ x_packed,
                                       int32_t H, int32_t total_slots) {
    const int p   = blockIdx.y;
    const int vec = blockIdx.x * blockDim.x + threadIdx.x;
    const int h8  = H >> 3;
    if (p >= total_slots || vec >= h8) { return; }
    const int tok = gather_toks[p];
    reinterpret_cast<uint4*>(x_packed + static_cast<int64_t>(p) * H)[vec] =
        reinterpret_cast<const uint4*>(x + static_cast<int64_t>(tok) * H)[vec];
}

__global__ void moe_reduce_packed_kernel(const __nv_bfloat16* __restrict__ y_packed,
                                         const int32_t* __restrict__ slot_to_packed,
                                         const float* __restrict__ top_weights,
                                         __nv_bfloat16* __restrict__ out,
                                         int32_t H, int32_t top_k, int32_t M, bool accumulate) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int m   = blockIdx.y;
    if (row >= H || m >= M) { return; }
    float acc = accumulate ? __bfloat162float(out[static_cast<int64_t>(m) * H + row]) : 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int slot = m * top_k + k;
        const int p    = slot_to_packed[slot];
        acc += top_weights[slot] * __bfloat162float(y_packed[static_cast<int64_t>(p) * H + row]);
    }
    out[static_cast<int64_t>(m) * H + row] = __float2bfloat16_rn(acc);
}

// ============================================================================
// 8. LFM3-1.7B-DFlash2 Drafter Helpers
// ============================================================================

__global__ void dflash2_rope_interleaved_kernel(__nv_bfloat16* __restrict__ x,
                                                const int32_t* __restrict__ positions,
                                                int32_t B, int32_t T, int32_t heads, int32_t D,
                                                float rope_theta) {
    const int col  = blockIdx.x;
    const int h    = blockIdx.y;
    const int pair = threadIdx.x;
    if (col >= B * T || h >= heads || pair >= (D >> 1)) { return; }
    const int pos        = positions[col];
    const float inv_freq = powf(rope_theta, -2.0f * static_cast<float>(pair) / static_cast<float>(D));
    float s, c;
    __sincosf(static_cast<float>(pos) * inv_freq, &s, &c);
    __nv_bfloat16* ptr = x + (static_cast<int64_t>(col) * heads + h) * D + 2 * pair;
    const float x1 = __bfloat162float(ptr[0]);
    const float x2 = __bfloat162float(ptr[1]);
    ptr[0] = __float2bfloat16_rn(x1 * c - x2 * s);
    ptr[1] = __float2bfloat16_rn(x2 * c + x1 * s);
}

// Exact DFlash2 split two-sided causal dynamic grouped conv (side=0 prepare, side=1 finish+residual)
__global__ void dflash2_conv_prepare_kernel(const __nv_bfloat16* __restrict__ n,
                                            const __nv_bfloat16* __restrict__ base_kernel,
                                            const __nv_bfloat16* __restrict__ delta,
                                            __nv_bfloat16* __restrict__ prepared,
                                            int32_t B, int32_t T, int32_t H, int32_t G) {
    const int h   = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y;
    if (h >= H || col >= B * T) { return; }
    const int t  = col % T;
    const int ng = H / G;
    const int gi = h / G;
    const __nv_bfloat16* dm = delta + static_cast<int64_t>(col) * (4 * ng);
    const float b0 = __bfloat162float(base_kernel[0 * H + h]);
    const float d0 = __bfloat162float(dm[0 * ng + gi]);
    float acc = (b0 + d0) * __bfloat162float(n[static_cast<int64_t>(col) * H + h]);
    if (t > 0) {
        const float b1 = __bfloat162float(base_kernel[1 * H + h]);
        const float d1 = __bfloat162float(dm[1 * ng + gi]);
        acc += (b1 + d1) * __bfloat162float(n[static_cast<int64_t>(col - 1) * H + h]);
    }
    prepared[static_cast<int64_t>(col) * H + h] = __float2bfloat16_rn(acc);
}

__global__ void dflash2_conv_finish_add_kernel(const __nv_bfloat16* __restrict__ z,
                                               const __nv_bfloat16* __restrict__ base_kernel,
                                               const __nv_bfloat16* __restrict__ delta,
                                               __nv_bfloat16* __restrict__ residual,
                                               int32_t B, int32_t T, int32_t H, int32_t G) {
    const int h   = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y;
    if (h >= H || col >= B * T) { return; }
    const int t  = col % T;
    const int ng = H / G;
    const int gi = h / G;
    const __nv_bfloat16* dm = delta + static_cast<int64_t>(col) * (4 * ng);
    const float b0 = __bfloat162float(base_kernel[2 * H + h]);
    const float d0 = __bfloat162float(dm[2 * ng + gi]);
    float acc = (b0 + d0) * __bfloat162float(z[static_cast<int64_t>(col) * H + h]);
    if (t > 0) {
        const float b1 = __bfloat162float(base_kernel[3 * H + h]);
        const float d1 = __bfloat162float(dm[3 * ng + gi]);
        acc += (b1 + d1) * __bfloat162float(z[static_cast<int64_t>(col - 1) * H + h]);
    }
    const int64_t idx = static_cast<int64_t>(col) * H + h;
    residual[idx] = __float2bfloat16_rn(__bfloat162float(residual[idx]) + acc);
}

// RMSNorm + pack non-anchor tail columns [1..K_out] of [H, W, B] -> [H, K_out * B]
__global__ void dflash2_rmsnorm_pack_tail_kernel(const __nv_bfloat16* __restrict__ residual,
                                                 const __nv_bfloat16* __restrict__ weight,
                                                 __nv_bfloat16* __restrict__ out,
                                                 int32_t H, int32_t B, int32_t W, int32_t K_out,
                                                 float eps) {
    const int dst_col = blockIdx.x;
    if (dst_col >= B * K_out) { return; }
    const int b = dst_col / K_out;
    const int i = dst_col - b * K_out; // 0..K_out-1 -> source column (i + 1)
    const int src_col = b * W + (i + 1);
    const __nv_bfloat16* src = residual + static_cast<int64_t>(src_col) * H;
    __nv_bfloat16* dst       = out + static_cast<int64_t>(dst_col) * H;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        const float v = __bfloat162float(src[d]);
        sq += v * v;
    }
    __shared__ float s_sum[8];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    sq = warp_reduce_sum(sq);
    if (lane == 0) { s_sum[wid] = sq; }
    __syncthreads();
    float tot = 0.0f;
    if (wid == 0) {
        tot = (lane < (blockDim.x >> 5)) ? s_sum[lane] : 0.0f;
        tot = warp_allreduce_sum(tot);
        if (lane == 0) { s_sum[0] = rsqrtf(tot / static_cast<float>(H) + eps); }
    }
    __syncthreads();
    const float inv = s_sum[0];
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        dst[d] = __float2bfloat16_rn(__bfloat162float(src[d]) * inv * __bfloat162float(weight[d]));
    }
}

// Conditional Autoregressive Candidate Selector over Top-16 lattice (R=256, 16 candidates, greedy + stochastic!)
__global__ void dflash2_candidate_selector_kernel(
    const int32_t* __restrict__ cand_ids,          // [16, K_out * B]
    const float* __restrict__ unary_scores,        // [16, K_out * B]
    const __nv_bfloat16* __restrict__ proj_hidden, // [rank, K_out * B]
    const int32_t* __restrict__ anchors,           // [B]
    const __nv_bfloat16* __restrict__ pred_cb,     // [rank, V] (row-major [V, rank])
    const __nv_bfloat16* __restrict__ succ_cb,     // [rank, V] (row-major [V, rank])
    const LfmSampleParam* __restrict__ sample_params,
    int32_t* __restrict__ out_drafts,              // [K_out, B]
    float* __restrict__ out_proposal_q,            // [16, K_out, B]
    int32_t B, int32_t K_out, int32_t rank) {

    const int b = blockIdx.x;
    if (b >= B) { return; }
    const int tid  = threadIdx.x; // 0..255 (8 warps)
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_hp[256];
    __shared__ float s_edge[16];
    __shared__ int32_t s_pred;

    if (tid == 0) { s_pred = anchors[b]; }
    __syncthreads();

    const float temp     = (sample_params != nullptr) ? sample_params[b].temperature : 0.0f;
    const uint32_t rng0  = (sample_params != nullptr) ? sample_params[b].rng_state : 0u;

    for (int i = 0; i < K_out; ++i) {
        const int col = b * K_out + i;
        const int pred = s_pred;
        const __nv_bfloat16* p_row = pred_cb + static_cast<int64_t>(pred) * rank;
        const __nv_bfloat16* h_col = proj_hidden + static_cast<int64_t>(col) * rank;
        for (int r = tid; r < rank; r += blockDim.x) {
            s_hp[r] = __bfloat162float(p_row[r]) * __bfloat162float(h_col[r]);
        }
        __syncthreads();

        const int32_t* cids = cand_ids + static_cast<int64_t>(col) * 16;
        const float* u_sc   = unary_scores + static_cast<int64_t>(col) * 16;

        #pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            const int c = wid * 2 + pair;
            const int cid = cids[c];
            const __nv_bfloat16* s_row = succ_cb + static_cast<int64_t>(cid) * rank;
            float dot = 0.0f;
            for (int r = lane; r < rank; r += 32) {
                dot += s_hp[r] * __bfloat162float(s_row[r]);
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0) { s_edge[c] = u_sc[c] + dot; }
        }
        __syncthreads();

        if (tid == 0) {
            float* dst_q = (out_proposal_q != nullptr) ? (out_proposal_q + static_cast<int64_t>(col) * 16) : nullptr;
            int chosen_c = 0;
            if (temp <= 0.0f) {
                float bv = -1e30f;
                for (int c = 0; c < 16; ++c) {
                    if (s_edge[c] > bv) { bv = s_edge[c]; chosen_c = c; }
                }
                if (dst_q != nullptr) {
                    for (int c = 0; c < 16; ++c) { dst_q[c] = (c == chosen_c) ? 1.0f : 0.0f; }
                }
            } else {
                float mx = -1e30f;
                for (int c = 0; c < 16; ++c) { mx = fmaxf(mx, s_edge[c]); }
                const float inv_t = 1.0f / temp;
                float probs[16];
                float sum_p = 0.0f;
                for (int c = 0; c < 16; ++c) {
                    probs[c] = expf((s_edge[c] - mx) * inv_t);
                    sum_p += probs[c];
                }
                const float inv_s = (sum_p > 0.0f) ? (1.0f / sum_p) : (1.0f / 16.0f);
                for (int c = 0; c < 16; ++c) {
                    probs[c] *= inv_s;
                    if (dst_q != nullptr) { dst_q[c] = probs[c]; }
                }
                uint32_t st = (rng0 ^ (static_cast<uint32_t>(i) * 2654435761u)) * 747796405u + 2891336453u;
                uint32_t w  = ((st >> ((st >> 28u) + 4u)) ^ st) * 277803737u;
                w = (w >> 22u) ^ w;
                const float u = static_cast<float>(w >> 8) * (1.0f / 16777216.0f);
                float acc = 0.0f;
                chosen_c = 15;
                for (int c = 0; c < 16; ++c) {
                    acc += probs[c];
                    if (u <= acc) { chosen_c = c; break; }
                }
            }
            const int chosen_tok = cids[chosen_c];
            out_drafts[col] = chosen_tok;
            s_pred = chosen_tok;
        }
        __syncthreads();
    }
}

// Fast Tiled SMEM DFlash2 Bidirectional Attention (16 queries share every 16-tok context KV tile -> 16x less traffic!)
__global__ void dflash2_bidir_attn_tiled_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ q_k,
    const __nv_bfloat16* __restrict__ q_v,
    const __nv_bfloat16* __restrict__ ctx_k,
    const __nv_bfloat16* __restrict__ ctx_v,
    const int32_t* __restrict__ ctx_lens,
    const int32_t* __restrict__ lane_ids,
    __nv_bfloat16* __restrict__ out,
    int32_t ctx_cap, int32_t B, int32_t T, int32_t Hq, int32_t Hkv, int32_t D) {

    constexpr int TILE     = 16;
    constexpr int HD       = 128;
    constexpr int D_PAD    = HD + 4;
    constexpr int ELEMS    = 4;
    constexpr float kLog2E = 1.4426950408889634f;

    __shared__ float s_k[TILE * D_PAD];
    __shared__ float s_v[TILE * D_PAD];

    const int t_blk   = blockIdx.x; // 0..3 (4 query tokens per block)
    const int hkv     = blockIdx.y;
    const int b       = blockIdx.z;
    const int tid     = threadIdx.x; // 0..127 (4 warps = GQA-4)
    const int wid     = tid >> 5;
    const int lane    = tid & 31;
    const int gqa     = Hq / Hkv;
    const bool active = (wid < gqa);
    const int hq      = active ? (hkv * gqa + wid) : 0;
    const int t0      = t_blk * 4;
    const int t_cnt   = min(4, T - t0);

    const int lid  = lane_ids[b];
    const int clen = min(ctx_lens[b], ctx_cap);
    const float scale2 = rsqrtf(static_cast<float>(HD)) * kLog2E;

    float q0[ELEMS], q1[ELEMS], q2[ELEMS], q3[ELEMS];
    float o0[ELEMS], o1[ELEMS], o2[ELEMS], o3[ELEMS];
    float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f,   l2 = 0.0f,   l3 = 0.0f;

    auto load_q_tok = [&](int tt, float* qr, float* or_) {
        if (active && tt < t_cnt) {
            const __nv_bfloat16* qp = q + (static_cast<int64_t>(b * T + t0 + tt) * Hq + hq) * HD;
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) { qr[e] = __bfloat162float(qp[lane * ELEMS + e]) * scale2; or_[e] = 0.0f; }
        } else {
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) { qr[e] = 0.0f; or_[e] = 0.0f; }
        }
    };
    load_q_tok(0, q0, o0);
    load_q_tok(1, q1, o1);
    load_q_tok(2, q2, o2);
    load_q_tok(3, q3, o3);

    auto attend_tile = [&](int valid_toks) {
        if (!active) { return; }
        float sc0[TILE], sc1[TILE], sc2[TILE], sc3[TILE];
        float mt0 = -1e30f, mt1 = -1e30f, mt2 = -1e30f, mt3 = -1e30f;
        for (int tok = 0; tok < valid_toks; ++tok) {
            const float* tk = s_k + tok * D_PAD + lane * ELEMS;
            float kv[ELEMS];
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) { kv[e] = tk[e]; }
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) {
                d0 += q0[e] * kv[e]; d1 += q1[e] * kv[e]; d2 += q2[e] * kv[e]; d3 += q3[e] * kv[e];
            }
            d0 = warp_allreduce_sum(d0); sc0[tok] = d0; mt0 = fmaxf(mt0, d0);
            d1 = warp_allreduce_sum(d1); sc1[tok] = d1; mt1 = fmaxf(mt1, d1);
            d2 = warp_allreduce_sum(d2); sc2[tok] = d2; mt2 = fmaxf(mt2, d2);
            d3 = warp_allreduce_sum(d3); sc3[tok] = d3; mt3 = fmaxf(mt3, d3);
        }
        const float mn0 = fmaxf(m0, mt0), eo0 = exp2f(m0 - mn0); l0 *= eo0; m0 = mn0;
        const float mn1 = fmaxf(m1, mt1), eo1 = exp2f(m1 - mn1); l1 *= eo1; m1 = mn1;
        const float mn2 = fmaxf(m2, mt2), eo2 = exp2f(m2 - mn2); l2 *= eo2; m2 = mn2;
        const float mn3 = fmaxf(m3, mt3), eo3 = exp2f(m3 - mn3); l3 *= eo3; m3 = mn3;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) { o0[e] *= eo0; o1[e] *= eo1; o2[e] *= eo2; o3[e] *= eo3; }
        for (int tok = 0; tok < valid_toks; ++tok) {
            const float* tv = s_v + tok * D_PAD + lane * ELEMS;
            const float w0 = exp2f(sc0[tok] - mn0); l0 += w0;
            const float w1 = exp2f(sc1[tok] - mn1); l1 += w1;
            const float w2 = exp2f(sc2[tok] - mn2); l2 += w2;
            const float w3 = exp2f(sc3[tok] - mn3); l3 += w3;
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) {
                const float vv = tv[e];
                o0[e] += w0 * vv; o1[e] += w1 * vv; o2[e] += w2 * vv; o3[e] += w3 * vv;
            }
        }
    };

    const int tok_t = tid >> 3;  // 0..15
    const int chunk = tid & 7;   // 0..7 -> 16 BF16 elements = 2 x uint4
    const int d0    = chunk << 4;
    const int64_t lane_ctx_base = static_cast<int64_t>(lid) * ctx_cap * Hkv * HD;

    for (int p0 = 0; p0 < clen; p0 += TILE) {
        const int valid = min(TILE, clen - p0);
        if (tok_t < valid) {
            const int64_t off = lane_ctx_base + (static_cast<int64_t>(p0 + tok_t) * Hkv + hkv) * HD + d0;
            const uint4* kp = reinterpret_cast<const uint4*>(ctx_k + off);
            const uint4* vp = reinterpret_cast<const uint4*>(ctx_v + off);
            float* dk = s_k + tok_t * D_PAD + d0;
            float* dv = s_v + tok_t * D_PAD + d0;
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const uint4 kw = kp[u], vw = vp[u];
                const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kw);
                const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vw);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 kf = __bfloat1622float2(kb[i]), vf = __bfloat1622float2(vb[i]);
                    dk[u * 8 + 2 * i] = kf.x; dk[u * 8 + 2 * i + 1] = kf.y;
                    dv[u * 8 + 2 * i] = vf.x; dv[u * 8 + 2 * i + 1] = vf.y;
                }
            }
        }
        __syncthreads();
        attend_tile(valid);
        __syncthreads();
    }

    if (tok_t < T) {
        const int64_t off = (static_cast<int64_t>(b * T + tok_t) * Hkv + hkv) * HD + d0;
        const uint4* kp = reinterpret_cast<const uint4*>(q_k + off);
        const uint4* vp = reinterpret_cast<const uint4*>(q_v + off);
        float* dk = s_k + tok_t * D_PAD + d0;
        float* dv = s_v + tok_t * D_PAD + d0;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const uint4 kw = kp[u], vw = vp[u];
            const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kw);
            const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vw);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 kf = __bfloat1622float2(kb[i]), vf = __bfloat1622float2(vb[i]);
                dk[u * 8 + 2 * i] = kf.x; dk[u * 8 + 2 * i + 1] = kf.y;
                dv[u * 8 + 2 * i] = vf.x; dv[u * 8 + 2 * i + 1] = vf.y;
            }
        }
    }
    __syncthreads();
    attend_tile(T);

    if (active) {
        auto store_q = [&](int tt, const float* or_, float lv) {
            if (tt >= t_cnt) { return; }
            const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
            __nv_bfloat16* dst = out + (static_cast<int64_t>(b * T + t0 + tt) * Hq + hq) * HD;
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) { dst[lane * ELEMS + e] = __float2bfloat16_rn(or_[e] * inv_l); }
        };
        store_q(0, o0, l0);
        store_q(1, o1, l1);
        store_q(2, o2, l2);
        store_q(3, o3, l3);
    }
}

} // namespace

// ============================================================================
// Public Host Launch Wrappers
// ============================================================================

cublasHandle_t get_cublas_handle() {
    static std::mutex mu;
    static cublasHandle_t handle = nullptr;
    std::lock_guard<std::mutex> lock(mu);
    if (handle == nullptr) {
        if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("lfm_kernels: cublasCreate failed");
        }
    }
    return handle;
}

ScreenedLmHead build_screened_lm_head(const Tensor& embed_bf16, cudaStream_t stream) {
    const std::int32_t H = embed_bf16.ne[0];
    const std::int32_t V = embed_bf16.ne[1];
    ScreenedLmHead out;
    out.vocab      = V;
    out.hidden     = H;
    out.q2_codes   = DeviceBuffer(static_cast<std::size_t>(V) * (H / 16) * sizeof(uint32_t));
    out.row_scales = DeviceBuffer(static_cast<std::size_t>(V) * sizeof(float));

    constexpr int kWarps = 4;
    const dim3 block(kWarps * 32);
    const dim3 grid((V + kWarps - 1) / kWarps);
    build_screened_lm_head_kernel<<<grid, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(embed_bf16.data),
        static_cast<uint32_t*>(out.q2_codes.p),
        static_cast<float*>(out.row_scales.p), V, H);
    check_cuda(cudaGetLastError(), "build_screened_lm_head");
    // Pin q2_codes in GB10 24 MiB L2 persisting cache whenever it fits (16.78 MB for 65536x1024!)
    if (out.q2_codes.bytes <= (20ULL << 20)) {
        (void)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, out.q2_codes.bytes);
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.base_ptr  = out.q2_codes.p;
        attr.accessPolicyWindow.num_bytes = out.q2_codes.bytes;
        attr.accessPolicyWindow.hitRatio  = 1.0f;
        attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
        (void)cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    }
    return out;
}

void lfm_embedding(const std::int32_t* ids, const Tensor& table_bf16, Tensor& out, std::int32_t M,
                   cudaStream_t stream) {
    const std::int32_t H = table_bf16.ne[0];
    const int vecs       = H / 8;
    const dim3 block(std::min(256, vecs));
    const dim3 grid((vecs + block.x - 1) / block.x, M);
    embedding_kernel<<<grid, block, 0, stream>>>(
        ids, static_cast<const __nv_bfloat16*>(table_bf16.data),
        static_cast<__nv_bfloat16*>(out.data), H, M);
}

void lfm_rmsnorm(const Tensor& x, const Tensor& weight, float eps, Tensor& out, cudaStream_t stream) {
    const std::int32_t D = x.ne[0];
    const std::int32_t M = x.ne[1];
    const int threads    = (D >= 1024) ? 256 : 128;
    rmsnorm_kernel<<<M, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data),
        static_cast<const __nv_bfloat16*>(weight.data),
        static_cast<__nv_bfloat16*>(out.data), D, M, eps);
}

void lfm_post_norm_residual_add(Tensor& h, const Tensor& x, const Tensor& weight, float eps,
                                cudaStream_t stream) {
    const std::int32_t D = h.ne[0];
    const std::int32_t M = h.ne[1];
    const int threads    = (D >= 1024) ? 256 : 128;
    post_norm_res_add_kernel<<<M, threads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(h.data),
        static_cast<const __nv_bfloat16*>(x.data),
        static_cast<const __nv_bfloat16*>(weight.data), D, M, eps);
}

void lfm_residual_add(Tensor& h, const Tensor& x, cudaStream_t stream) {
    const int64_t pairs = (static_cast<int64_t>(h.ne[0]) * h.ne[1]) / 2;
    residual_add_kernel<<<static_cast<int>((pairs + 255) / 256), 256, 0, stream>>>(
        static_cast<__nv_bfloat16*>(h.data), static_cast<const __nv_bfloat16*>(x.data), pairs);
}

void lfm_linear(const Tensor& x, const Weight& w, Tensor& out, WorkspaceArena& work,
                cudaStream_t stream, bool accumulate) {
    const std::int32_t K = w.k;
    const std::int32_t N = w.n;
    const std::int32_t M = x.ne[1];
    if (M <= 0) { return; }

    const bool need_rht16 = (w.qtype == QType::NVFP4 && w.layout == QuantLayout::BlockScaleK16M128x4Rht16);
    if (M >= 2 && M <= 48 && w.qtype != QType::MXFP4_E2M1_G32_E8M0) {
        const bool ok = accumulate
                            ? dispatch_mma_gemm<true>(static_cast<const __nv_bfloat16*>(x.data), w,
                                                      static_cast<__nv_bfloat16*>(out.data), M, need_rht16, work, stream)
                            : dispatch_mma_gemm<false>(static_cast<const __nv_bfloat16*>(x.data), w,
                                                       static_cast<__nv_bfloat16*>(out.data), M, need_rht16, work, stream);
        if (ok) { return; }
    }
    if (M <= 16) {
        if (accumulate) {
            dispatch_gemv_small<true>(static_cast<const __nv_bfloat16*>(x.data), w,
                                      static_cast<__nv_bfloat16*>(out.data), M, need_rht16, work, stream);
        } else {
            dispatch_gemv_small<false>(static_cast<const __nv_bfloat16*>(x.data), w,
                                       static_cast<__nv_bfloat16*>(out.data), M, need_rht16, work, stream);
        }
        return;
    }

    auto scope = work.scope();
    const __nv_bfloat16* x_ptr = static_cast<const __nv_bfloat16*>(x.data);
    if (need_rht16) {
        Tensor x_rht = work.alloc(DType::BF16, {K, M});
        const int64_t grps = static_cast<int64_t>(M) * (K / 16);
        rht16_input_kernel<<<static_cast<int>((grps + 255) / 256), 256, 0, stream>>>(
            x_ptr, static_cast<__nv_bfloat16*>(x_rht.data), K, M);
        x_ptr = static_cast<const __nv_bfloat16*>(x_rht.data);
    }

    const __nv_bfloat16* w_bf16 = nullptr;
    if (w.qtype == QType::BF16) {
        w_bf16 = static_cast<const __nv_bfloat16*>(w.payload);
    } else {
        Tensor w_tmp = work.alloc(DType::BF16, {K, N});
        auto* dst    = static_cast<__nv_bfloat16*>(w_tmp.data);
        if (w.qtype == QType::FP8_E4M3FN_ROW_BF16) {
            const int64_t pairs = static_cast<int64_t>(N) * (K >> 1);
            dequant_fp8_to_bf16_kernel<<<static_cast<int>((pairs + 255) / 256), 256, 0, stream>>>(
                static_cast<const uint8_t*>(w.qdata),
                static_cast<const __nv_bfloat16*>(w.scales), dst, N, K);
        } else if (w.qtype == QType::Q8_G32_FP16) {
            const int64_t tot = static_cast<int64_t>(N) * K;
            dequant_q8_to_bf16_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0, stream>>>(
                static_cast<const int8_t*>(w.qdata),
                static_cast<const __half*>(w.scales), dst, N, K);
        } else if (w.qtype == QType::NVFP4) {
            const int64_t pairs = static_cast<int64_t>(N) * (K >> 1);
            const float inv_div = w.weight_scale_divisor > 0.0f ? (1.0f / w.weight_scale_divisor) : 1.0f;
            dequant_nvfp4_to_bf16_kernel<<<static_cast<int>((pairs + 255) / 256), 256, 0, stream>>>(
                static_cast<const uint8_t*>(w.qdata),
                static_cast<const uint8_t*>(w.scales), inv_div, dst, N, K);
        } else if (w.qtype == QType::MXFP4_E2M1_G32_E8M0) {
            const int64_t pairs = static_cast<int64_t>(N) * (K >> 1);
            dequant_mxfp4_to_bf16_kernel<<<static_cast<int>((pairs + 255) / 256), 256, 0, stream>>>(
                static_cast<const uint8_t*>(w.qdata),
                static_cast<const uint8_t*>(w.scales), dst, N, K);
        } else {
            throw std::runtime_error("lfm_linear prefill: unsupported weight qtype");
        }
        w_bf16 = dst;
    }

    cublasHandle_t handle = get_cublas_handle();
    cublasSetStream(handle, stream);
    const float alpha = 1.0f;
    const float beta  = accumulate ? 1.0f : 0.0f;
    const cublasStatus_t st = cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K, &alpha, w_bf16, CUDA_R_16BF, K, x_ptr, CUDA_R_16BF, K,
        &beta, out.data, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) { throw std::runtime_error("lfm_linear: cublasGemmEx failed"); }
}

void lfm_linear_swiglu(const Tensor& x, const Weight& w1, const Weight& w3, Tensor& out,
                       WorkspaceArena& work, cudaStream_t stream) {
    const std::int32_t I = w1.n;
    const std::int32_t K = w1.k;
    const std::int32_t M = x.ne[1];
    if (M >= 2 && M <= 48 && I >= 3072 && w1.qtype == w3.qtype && w1.layout == w3.layout &&
        (w1.qtype == QType::NVFP4 || w1.qtype == QType::FP8_E4M3FN_ROW_BF16 ||
         w1.qtype == QType::Q8_G32_FP16 || w1.qtype == QType::BF16)) {
        const int32_t k_align = (w1.qtype == QType::NVFP4) ? 256 : (w1.qtype == QType::BF16) ? 64 : 128;
        if ((K % k_align) == 0) {
        const bool need_rht16 = (w1.qtype == QType::NVFP4 && w1.layout == QuantLayout::BlockScaleK16M128x4Rht16);
        auto scope = work.scope();
        const __nv_bfloat16* x_eff = static_cast<const __nv_bfloat16*>(x.data);
        if (need_rht16) {
            Tensor x_rht = work.alloc(DType::BF16, {K, M});
            const int64_t grps = static_cast<int64_t>(M) * (K / 16);
            rht16_input_kernel<<<static_cast<int>((grps + 255) / 256), 256, 0, stream>>>(
                x_eff, static_cast<__nv_bfloat16*>(x_rht.data), K, M);
            x_eff = static_cast<const __nv_bfloat16*>(x_rht.data);
        }
        const float d1 = w1.weight_scale_divisor > 0.0f ? (1.0f / w1.weight_scale_divisor) : 1.0f;
        const float d3 = w3.weight_scale_divisor > 0.0f ? (1.0f / w3.weight_scale_divisor) : 1.0f;
        const void* wd1 = (w1.qtype == QType::BF16) ? w1.payload : w1.qdata;
        const void* wd3 = (w3.qtype == QType::BF16) ? w3.payload : w3.qdata;
        const int qt = (w1.qtype == QType::NVFP4) ? 0
                     : (w1.qtype == QType::FP8_E4M3FN_ROW_BF16) ? 1
                     : (w1.qtype == QType::Q8_G32_FP16) ? 2 : 3;
        auto launch_sw = [&](auto mt_tag) {
            constexpr int MT = decltype(mt_tag)::value;
            const dim3 block(64);
            const dim3 grid((I + 31) / 32, (M + MT * 8 - 1) / (MT * 8));
            if (qt == 0) { mma_swiglu_kernel<0, MT><<<grid, block, 0, stream>>>(x_eff, wd1, w1.scales, d1, wd3, w3.scales, d3, static_cast<__nv_bfloat16*>(out.data), I, K, M); }
            else if (qt == 1) { mma_swiglu_kernel<1, MT><<<grid, block, 0, stream>>>(x_eff, wd1, w1.scales, d1, wd3, w3.scales, d3, static_cast<__nv_bfloat16*>(out.data), I, K, M); }
            else if (qt == 2) { mma_swiglu_kernel<2, MT><<<grid, block, 0, stream>>>(x_eff, wd1, w1.scales, d1, wd3, w3.scales, d3, static_cast<__nv_bfloat16*>(out.data), I, K, M); }
            else { mma_swiglu_kernel<3, MT><<<grid, block, 0, stream>>>(x_eff, wd1, w1.scales, d1, wd3, w3.scales, d3, static_cast<__nv_bfloat16*>(out.data), I, K, M); }
        };
        if (M <= 8) { launch_sw(std::integral_constant<int, 1>{}); }
        else if (M <= 16) { launch_sw(std::integral_constant<int, 2>{}); }
        else { launch_sw(std::integral_constant<int, 4>{}); }
        return;
        }
    }
    if (M == 1 && w1.qtype == w3.qtype && w1.layout == w3.layout &&
        (w1.qtype == QType::NVFP4 || w1.qtype == QType::FP8_E4M3FN_ROW_BF16)) {
        const std::size_t smem_bytes = static_cast<std::size_t>(M) * K * sizeof(float);
        const bool need_rht16        = (w1.qtype == QType::NVFP4 && w1.layout == QuantLayout::BlockScaleK16M128x4Rht16);
        const bool use_smem          = (M > 1 || need_rht16) && (smem_bytes <= 40960U);

        auto scope = work.scope();
        const __nv_bfloat16* x_ptr = static_cast<const __nv_bfloat16*>(x.data);
        if (need_rht16 && !use_smem) {
            Tensor x_rht = work.alloc(DType::BF16, {K, M});
            const int64_t grps = static_cast<int64_t>(M) * (K / 16);
            rht16_input_kernel<<<static_cast<int>((grps + 255) / 256), 256, 0, stream>>>(
                x_ptr, static_cast<__nv_bfloat16*>(x_rht.data), K, M);
            x_ptr = static_cast<const __nv_bfloat16*>(x_rht.data);
        }

        constexpr int kWarps = 8;
        const dim3 block(kWarps * 32);
        const dim3 grid((I + kWarps - 1) / kWarps);
        auto launch = [&](auto max_m_tag) {
            constexpr int MM = decltype(max_m_tag)::value;
            if (w1.qtype == QType::NVFP4) {
                const float d1 = w1.weight_scale_divisor > 0.0f ? (1.0f / w1.weight_scale_divisor) : 1.0f;
                const float d3 = w3.weight_scale_divisor > 0.0f ? (1.0f / w3.weight_scale_divisor) : 1.0f;
                if (use_smem && need_rht16) {
                    swiglu_nvfp4_kernel<MM, true, true><<<grid, block, smem_bytes, stream>>>(
                        x_ptr, static_cast<const uint8_t*>(w1.qdata), static_cast<const uint8_t*>(w1.scales), d1,
                        static_cast<const uint8_t*>(w3.qdata), static_cast<const uint8_t*>(w3.scales), d3,
                        static_cast<__nv_bfloat16*>(out.data), I, K, M);
                } else if (use_smem) {
                    swiglu_nvfp4_kernel<MM, true, false><<<grid, block, smem_bytes, stream>>>(
                        x_ptr, static_cast<const uint8_t*>(w1.qdata), static_cast<const uint8_t*>(w1.scales), d1,
                        static_cast<const uint8_t*>(w3.qdata), static_cast<const uint8_t*>(w3.scales), d3,
                        static_cast<__nv_bfloat16*>(out.data), I, K, M);
                } else {
                    swiglu_nvfp4_kernel<MM, false, false><<<grid, block, 0, stream>>>(
                        x_ptr, static_cast<const uint8_t*>(w1.qdata), static_cast<const uint8_t*>(w1.scales), d1,
                        static_cast<const uint8_t*>(w3.qdata), static_cast<const uint8_t*>(w3.scales), d3,
                        static_cast<__nv_bfloat16*>(out.data), I, K, M);
                }
            } else {
                if (use_smem) {
                    swiglu_fp8_kernel<MM, true><<<grid, block, smem_bytes, stream>>>(
                        x_ptr, static_cast<const uint8_t*>(w1.qdata), static_cast<const __nv_bfloat16*>(w1.scales),
                        static_cast<const uint8_t*>(w3.qdata), static_cast<const __nv_bfloat16*>(w3.scales),
                        static_cast<__nv_bfloat16*>(out.data), I, K, M);
                } else {
                    swiglu_fp8_kernel<MM, false><<<grid, block, 0, stream>>>(
                        x_ptr, static_cast<const uint8_t*>(w1.qdata), static_cast<const __nv_bfloat16*>(w1.scales),
                        static_cast<const uint8_t*>(w3.qdata), static_cast<const __nv_bfloat16*>(w3.scales),
                        static_cast<__nv_bfloat16*>(out.data), I, K, M);
                }
            }
        };
        if (M == 1) { launch(std::integral_constant<int, 1>{}); }
        else if (M == 2) { launch(std::integral_constant<int, 2>{}); }
        else if (M <= 5) { launch(std::integral_constant<int, 5>{}); }
        else if (M <= 10) { launch(std::integral_constant<int, 10>{}); }
        else { launch(std::integral_constant<int, 16>{}); }
        return;
    }

    auto scope = work.scope();
    Tensor up = work.alloc(DType::BF16, {I, M});
    lfm_linear(x, w1, out, work, stream, false);
    lfm_linear(x, w3, up, work, stream, false);
    const int64_t total = static_cast<int64_t>(I) * M;
    silu_mul_elem_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(out.data), static_cast<const __nv_bfloat16*>(up.data),
        static_cast<__nv_bfloat16*>(out.data), total);
}

void lfm_qkv_proj(const Tensor& x, const Weight& wq, const Weight& wk, const Weight& wv,
                  Tensor& q_out, Tensor& k_out, Tensor& v_out, WorkspaceArena& work,
                  cudaStream_t stream) {
    const std::int32_t M = x.ne[1];
    const std::int32_t K = wq.k;
    if (M <= 3 && wq.qtype == QType::NVFP4 && wk.qtype == QType::NVFP4 && wv.qtype == QType::NVFP4 &&
        wq.layout == wk.layout && wq.layout == wv.layout) {
        const std::size_t smem_bytes = static_cast<std::size_t>(M) * K * sizeof(float);
        const bool use_smem          = (smem_bytes <= 40960U);
        const bool need_rht16        = (wq.layout == QuantLayout::BlockScaleK16M128x4Rht16);
        if (use_smem) {
            constexpr int kWarps = 8;
            const dim3 block(kWarps * 32);
            const dim3 grid((wq.n + wk.n + wv.n + kWarps - 1) / kWarps);
            const float dq = wq.weight_scale_divisor > 0.0f ? (1.0f / wq.weight_scale_divisor) : 1.0f;
            const float dk = wk.weight_scale_divisor > 0.0f ? (1.0f / wk.weight_scale_divisor) : 1.0f;
            const float dv = wv.weight_scale_divisor > 0.0f ? (1.0f / wv.weight_scale_divisor) : 1.0f;
            auto launch = [&](auto max_m_tag) {
                constexpr int MM = decltype(max_m_tag)::value;
                if (need_rht16) {
                    qkv_nvfp4_kernel<MM, true, true><<<grid, block, smem_bytes, stream>>>(
                        static_cast<const __nv_bfloat16*>(x.data),
                        static_cast<const uint8_t*>(wq.qdata), static_cast<const uint8_t*>(wq.scales), dq, wq.n,
                        static_cast<const uint8_t*>(wk.qdata), static_cast<const uint8_t*>(wk.scales), dk, wk.n,
                        static_cast<const uint8_t*>(wv.qdata), static_cast<const uint8_t*>(wv.scales), dv, wv.n,
                        static_cast<__nv_bfloat16*>(q_out.data), static_cast<__nv_bfloat16*>(k_out.data),
                        static_cast<__nv_bfloat16*>(v_out.data), K, M);
                } else {
                    qkv_nvfp4_kernel<MM, true, false><<<grid, block, smem_bytes, stream>>>(
                        static_cast<const __nv_bfloat16*>(x.data),
                        static_cast<const uint8_t*>(wq.qdata), static_cast<const uint8_t*>(wq.scales), dq, wq.n,
                        static_cast<const uint8_t*>(wk.qdata), static_cast<const uint8_t*>(wk.scales), dk, wk.n,
                        static_cast<const uint8_t*>(wv.qdata), static_cast<const uint8_t*>(wv.scales), dv, wv.n,
                        static_cast<__nv_bfloat16*>(q_out.data), static_cast<__nv_bfloat16*>(k_out.data),
                        static_cast<__nv_bfloat16*>(v_out.data), K, M);
                }
            };
            if (M == 1) { launch(std::integral_constant<int, 1>{}); }
            else if (M == 2) { launch(std::integral_constant<int, 2>{}); }
            else if (M <= 4) { launch(std::integral_constant<int, 4>{}); }
            else if (M <= 8) { launch(std::integral_constant<int, 8>{}); }
            else { launch(std::integral_constant<int, 16>{}); }
            return;
        }
    }
    lfm_linear(x, wq, q_out, work, stream, false);
    lfm_linear(x, wk, k_out, work, stream, false);
    lfm_linear(x, wv, v_out, work, stream, false);
}

void lfm_small_bf16_linear(const Tensor& x, const Tensor& w_bf16, std::int32_t N, Tensor& out,
                           cudaStream_t stream) {
    const std::int32_t K = x.ne[0];
    const std::int32_t M = x.ne[1];
    if (M >= 4 && N >= 64) {
        cublasHandle_t handle = get_cublas_handle();
        cublasSetStream(handle, stream);
        const float alpha = 1.0f, beta = 0.0f;
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     w_bf16.data, CUDA_R_16BF, K, x.data, CUDA_R_16BF, K,
                     &beta, out.data, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        return;
    }
    small_bf16_linear_kernel<<<dim3(N, M), 32, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(w_bf16.data),
        static_cast<__nv_bfloat16*>(out.data), N, K, M);
}

void lfm_short_conv_batched(const Tensor& bcx, const Tensor& conv_w, void* conv_state_pool,
                            const std::int32_t* lane_ids, std::int32_t B, std::int32_t T,
                            std::int32_t H, std::int32_t K, Tensor& out, cudaStream_t stream,
                            void* conv_state_ring) {
    const dim3 grid((H + 255) / 256, B);
    if (K == 3) {
        short_conv_batched_kernel<3><<<grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(bcx.data), static_cast<const __nv_bfloat16*>(conv_w.data),
            static_cast<__nv_bfloat16*>(conv_state_pool), static_cast<__nv_bfloat16*>(conv_state_ring),
            lane_ids, static_cast<__nv_bfloat16*>(out.data), B, T, H);
    } else if (K == 7) {
        short_conv_batched_kernel<7><<<grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(bcx.data), static_cast<const __nv_bfloat16*>(conv_w.data),
            static_cast<__nv_bfloat16*>(conv_state_pool), static_cast<__nv_bfloat16*>(conv_state_ring),
            lane_ids, static_cast<__nv_bfloat16*>(out.data), B, T, H);
    } else {
        throw std::runtime_error("lfm_short_conv_batched: unsupported conv_L_cache");
    }
}

void lfm_short_conv_restore_ring(void* const* d_state_pools, const void* const* d_state_rings,
                                 const std::int32_t* d_lane_ids, const std::int32_t* d_acc_slots,
                                 std::int32_t num_conv_layers, std::int32_t B,
                                 std::int32_t state_taps, std::int32_t H, cudaStream_t stream) {
    if (num_conv_layers <= 0 || B <= 0) { return; }
    const int32_t tot = state_taps * H;
    const dim3 grid((tot + 255) / 256, B, num_conv_layers);
    short_conv_restore_ring_kernel<<<grid, 256, 0, stream>>>(
        d_state_pools, d_state_rings, d_lane_ids, d_acc_slots, num_conv_layers, B, state_taps, H);
}

void lfm_short_conv_prefill(const Tensor& bcx, const Tensor& conv_w, void* lane_conv_state,
                            std::int32_t T, std::int32_t H, std::int32_t K, Tensor& out,
                            cudaStream_t stream) {
    const dim3 grid((H + 255) / 256);
    if (K == 3) {
        short_conv_prefill_kernel<3><<<grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(bcx.data), static_cast<const __nv_bfloat16*>(conv_w.data),
            static_cast<__nv_bfloat16*>(lane_conv_state), static_cast<__nv_bfloat16*>(out.data), T, H);
    } else if (K == 7) {
        short_conv_prefill_kernel<7><<<grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(bcx.data), static_cast<const __nv_bfloat16*>(conv_w.data),
            static_cast<__nv_bfloat16*>(lane_conv_state), static_cast<__nv_bfloat16*>(out.data), T, H);
    } else {
        throw std::runtime_error("lfm_short_conv_prefill: unsupported conv_L_cache");
    }
}

void lfm_qk_norm_rope_kv_append(Tensor& q, const Tensor& k, const Tensor& v,
                                const Tensor& q_norm, const Tensor& k_norm,
                                const std::int32_t* positions, const std::int32_t* block_tables,
                                std::int32_t max_pages_per_lane, const std::int32_t* lane_ids,
                                void* k_pages, void* v_pages, float* k_scales, float* v_scales,
                                KvCacheFormat kv_fmt, std::int32_t B, std::int32_t T,
                                std::int32_t Hq, std::int32_t Hkv, std::int32_t D,
                                float norm_eps, float rope_theta, float partial_rotary_factor,
                                bool neox_style, cudaStream_t stream) {
    const int32_t rot_dim = static_cast<int32_t>(std::round(static_cast<float>(D) * partial_rotary_factor));
    qk_norm_rope_kv_append_kernel<<<dim3(B * T, Hq + Hkv), 32, 0, stream>>>(
        static_cast<__nv_bfloat16*>(q.data), static_cast<const __nv_bfloat16*>(k.data),
        static_cast<const __nv_bfloat16*>(v.data), static_cast<const __nv_bfloat16*>(q_norm.data),
        static_cast<const __nv_bfloat16*>(k_norm.data), positions, block_tables, max_pages_per_lane, lane_ids,
        k_pages, v_pages, k_scales, v_scales, static_cast<int32_t>(kv_fmt),
        B, T, Hq, Hkv, D, norm_eps, rope_theta, rot_dim, neox_style ? 1 : 0);
}

void lfm_paged_attention_decode(const Tensor& q, const std::int32_t* block_tables,
                                std::int32_t max_pages_per_lane, const std::int32_t* lane_ids,
                                const std::int32_t* seq_lens, const void* k_pages,
                                const void* v_pages, const float* k_scales, const float* v_scales,
                                KvCacheFormat kv_fmt, const void* gate_logits,
                                std::int32_t B, std::int32_t T, std::int32_t Hq, std::int32_t Hkv,
                                std::int32_t D, std::int32_t sliding_window,
                                std::int32_t num_splits, WorkspaceArena& work, Tensor& out,
                                cudaStream_t stream) {
    auto scope = work.scope();
    const int32_t splits     = std::max<int32_t>(1, num_splits);
    const int32_t total_meta = B * T * Hq * splits;
    Tensor p_o = work.alloc(DType::FP32, {D, total_meta});
    Tensor p_m = work.alloc(DType::FP32, {total_meta});
    Tensor p_l = work.alloc(DType::FP32, {total_meta});

    const int gqa = Hq / Hkv;
    const dim3 mgrid(Hq, T, B);

    auto launch = [&](auto d_tag) {
        constexpr int HD = decltype(d_tag)::value;
        if (T == 1 && B <= 16 && gqa <= 4) {
            const dim3 sgrid(splits, Hkv, B);
            const dim3 sblock(128);
            if (kv_fmt == KvCacheFormat::FP8) {
                paged_attn_splitk_v4_kernel<HD, 1><<<sgrid, sblock, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(q.data), block_tables, max_pages_per_lane, lane_ids, seq_lens,
                    k_pages, v_pages, k_scales, v_scales,
                    static_cast<float*>(p_o.data), static_cast<float*>(p_m.data), static_cast<float*>(p_l.data),
                    Hq, Hkv, sliding_window, splits);
            } else if (kv_fmt == KvCacheFormat::Q4) {
                paged_attn_splitk_v4_kernel<HD, 2><<<sgrid, sblock, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(q.data), block_tables, max_pages_per_lane, lane_ids, seq_lens,
                    k_pages, v_pages, k_scales, v_scales,
                    static_cast<float*>(p_o.data), static_cast<float*>(p_m.data), static_cast<float*>(p_l.data),
                    Hq, Hkv, sliding_window, splits);
            } else {
                paged_attn_splitk_v4_kernel<HD, 0><<<sgrid, sblock, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(q.data), block_tables, max_pages_per_lane, lane_ids, seq_lens,
                    k_pages, v_pages, k_scales, v_scales,
                    static_cast<float*>(p_o.data), static_cast<float*>(p_m.data), static_cast<float*>(p_l.data),
                    Hq, Hkv, sliding_window, splits);
            }
        } else if (T > 1 && gqa <= 4) {
            const int32_t num_tb = (T + 3) >> 2;
            const dim3 vgrid(splits, Hkv, B * num_tb);
            const dim3 vblock(128);
            if (kv_fmt == KvCacheFormat::FP8) {
                paged_attn_splitk_verify_kernel<HD, 1><<<vgrid, vblock, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(q.data), block_tables, max_pages_per_lane, lane_ids, seq_lens,
                    k_pages, v_pages, k_scales, v_scales,
                    static_cast<float*>(p_o.data), static_cast<float*>(p_m.data), static_cast<float*>(p_l.data),
                    B, T, Hq, Hkv, sliding_window, splits);
            } else if (kv_fmt == KvCacheFormat::Q4) {
                paged_attn_splitk_verify_kernel<HD, 2><<<vgrid, vblock, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(q.data), block_tables, max_pages_per_lane, lane_ids, seq_lens,
                    k_pages, v_pages, k_scales, v_scales,
                    static_cast<float*>(p_o.data), static_cast<float*>(p_m.data), static_cast<float*>(p_l.data),
                    B, T, Hq, Hkv, sliding_window, splits);
            } else {
                paged_attn_splitk_verify_kernel<HD, 0><<<vgrid, vblock, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(q.data), block_tables, max_pages_per_lane, lane_ids, seq_lens,
                    k_pages, v_pages, k_scales, v_scales,
                    static_cast<float*>(p_o.data), static_cast<float*>(p_m.data), static_cast<float*>(p_l.data),
                    B, T, Hq, Hkv, sliding_window, splits);
            }
        } else {
            const dim3 block(gqa * 32);
            const dim3 grid(B * Hkv, T, splits);
            if (kv_fmt == KvCacheFormat::FP8) {
                paged_attn_splitk_kernel<HD, 1><<<grid, block, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(q.data), block_tables, max_pages_per_lane, lane_ids, seq_lens,
                    k_pages, v_pages, k_scales, v_scales,
                    static_cast<float*>(p_o.data), static_cast<float*>(p_m.data), static_cast<float*>(p_l.data),
                    B, T, Hq, Hkv, sliding_window, splits);
            } else if (kv_fmt == KvCacheFormat::Q4) {
                paged_attn_splitk_kernel<HD, 2><<<grid, block, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(q.data), block_tables, max_pages_per_lane, lane_ids, seq_lens,
                    k_pages, v_pages, k_scales, v_scales,
                    static_cast<float*>(p_o.data), static_cast<float*>(p_m.data), static_cast<float*>(p_l.data),
                    B, T, Hq, Hkv, sliding_window, splits);
            } else {
                paged_attn_splitk_kernel<HD, 0><<<grid, block, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(q.data), block_tables, max_pages_per_lane, lane_ids, seq_lens,
                    k_pages, v_pages, k_scales, v_scales,
                    static_cast<float*>(p_o.data), static_cast<float*>(p_m.data), static_cast<float*>(p_l.data),
                    B, T, Hq, Hkv, sliding_window, splits);
            }
        }
        paged_attn_merge_kernel<HD><<<mgrid, 32, 0, stream>>>(
            static_cast<const float*>(p_o.data), static_cast<const float*>(p_m.data),
            static_cast<const float*>(p_l.data), static_cast<const __nv_bfloat16*>(gate_logits),
            static_cast<__nv_bfloat16*>(out.data), B, T, Hq, splits);
    };

    if (D == 64) { launch(std::integral_constant<int, 64>{}); }
    else if (D == 128) { launch(std::integral_constant<int, 128>{}); }
    else { throw std::runtime_error("lfm_paged_attention_decode: unsupported head_dim"); }
}

void lfm_paged_attention_prefill(const Tensor& q, const std::int32_t* lane_block_table,
                                 const void* k_pages, const void* v_pages, const float* k_scales,
                                 const float* v_scales, KvCacheFormat kv_fmt,
                                 const void* gate_logits, std::int32_t pos0, std::int32_t T,
                                 std::int32_t Hq, std::int32_t Hkv, std::int32_t D,
                                 std::int32_t sliding_window, WorkspaceArena& work,
                                 Tensor& out, cudaStream_t stream) {
    const int gqa = Hq / Hkv;
    // Use Blackwell BF16 Tensor-Core FlashAttention-2 (L2-resident kBQ=128, kBK=512 -> 12 MB S+P fits 100% in GB10 24 MiB L2!)
    if (T >= 64 && (pos0 + T) >= 256) {
        constexpr int32_t kBQ = 128;
        constexpr int32_t kBK = 512;
        auto scope = work.scope();
        const int32_t max_rows = std::min(T, kBQ) * gqa;
        Tensor q_pack = work.alloc(DType::BF16, {D, max_rows * Hkv});
        Tensor k_pack = work.alloc(DType::BF16, {D, kBK * Hkv});
        Tensor v_pack = work.alloc(DType::BF16, {D, kBK * Hkv});
        Tensor s_fp32 = work.alloc(DType::FP32, {kBK, max_rows * Hkv});
        Tensor p_bf16 = work.alloc(DType::BF16, {kBK, max_rows * Hkv});
        Tensor o_acc  = work.alloc(DType::FP32, {D, max_rows * Hkv});
        Tensor m_row  = work.alloc(DType::FP32, {max_rows * Hkv});
        Tensor l_row  = work.alloc(DType::FP32, {max_rows * Hkv});

        cublasHandle_t handle = get_cublas_handle();
        cublasSetStream(handle, stream);
        const float qk_scale = 1.0f / std::sqrt(static_cast<float>(D));
        const float zero_f   = 0.0f;
        const float one_f    = 1.0f;

        auto gather_kv = [&](int32_t k0, int32_t bk) {
            const dim3 ggrid((bk + 3) / 4, Hkv);
            if (D == 64) {
                if (kv_fmt == KvCacheFormat::FP8) {
                    flash_gather_kv_bf16_kernel<64, 1><<<ggrid, 128, 0, stream>>>(
                        lane_block_table, k_pages, v_pages, k_scales, v_scales,
                        static_cast<__nv_bfloat16*>(k_pack.data), static_cast<__nv_bfloat16*>(v_pack.data), k0, bk, Hkv);
                } else if (kv_fmt == KvCacheFormat::Q4) {
                    flash_gather_kv_bf16_kernel<64, 2><<<ggrid, 128, 0, stream>>>(
                        lane_block_table, k_pages, v_pages, k_scales, v_scales,
                        static_cast<__nv_bfloat16*>(k_pack.data), static_cast<__nv_bfloat16*>(v_pack.data), k0, bk, Hkv);
                } else {
                    flash_gather_kv_bf16_kernel<64, 0><<<ggrid, 128, 0, stream>>>(
                        lane_block_table, k_pages, v_pages, k_scales, v_scales,
                        static_cast<__nv_bfloat16*>(k_pack.data), static_cast<__nv_bfloat16*>(v_pack.data), k0, bk, Hkv);
                }
            } else {
                if (kv_fmt == KvCacheFormat::FP8) {
                    flash_gather_kv_bf16_kernel<128, 1><<<ggrid, 128, 0, stream>>>(
                        lane_block_table, k_pages, v_pages, k_scales, v_scales,
                        static_cast<__nv_bfloat16*>(k_pack.data), static_cast<__nv_bfloat16*>(v_pack.data), k0, bk, Hkv);
                } else if (kv_fmt == KvCacheFormat::Q4) {
                    flash_gather_kv_bf16_kernel<128, 2><<<ggrid, 128, 0, stream>>>(
                        lane_block_table, k_pages, v_pages, k_scales, v_scales,
                        static_cast<__nv_bfloat16*>(k_pack.data), static_cast<__nv_bfloat16*>(v_pack.data), k0, bk, Hkv);
                } else {
                    flash_gather_kv_bf16_kernel<128, 0><<<ggrid, 128, 0, stream>>>(
                        lane_block_table, k_pages, v_pages, k_scales, v_scales,
                        static_cast<__nv_bfloat16*>(k_pack.data), static_cast<__nv_bfloat16*>(v_pack.data), k0, bk, Hkv);
                }
            }
        };

        for (int32_t t0 = 0; t0 < T; t0 += kBQ) {
            const int32_t bq   = std::min(kBQ, T - t0);
            const int32_t rows = bq * gqa;
            const int64_t q_vecs = static_cast<int64_t>(Hkv) * rows * (D >> 3);
            flash_pack_q_kernel<<<static_cast<int>((q_vecs + 255) / 256), 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(q.data), static_cast<__nv_bfloat16*>(q_pack.data),
                t0, bq, Hq, Hkv, D);

            const int64_t tot_rows = static_cast<int64_t>(Hkv) * rows;
            check_cuda(cudaMemsetAsync(o_acc.data, 0, static_cast<std::size_t>(tot_rows) * D * sizeof(float), stream),
                       "zero flash o_acc");
            check_cuda(cudaMemsetAsync(l_row.data, 0, static_cast<std::size_t>(tot_rows) * sizeof(float), stream),
                       "zero flash l_row");
            fill_fp32_kernel<<<static_cast<int>((tot_rows + 255) / 256), 256, 0, stream>>>(
                static_cast<float*>(m_row.data), -1e30f, tot_rows);

            const int32_t blk_min_ks = (sliding_window > 0 && (pos0 + t0 + 1) > sliding_window)
                                           ? (pos0 + t0 + 1 - sliding_window) : 0;
            const int32_t blk_max_ke = pos0 + t0 + bq;

            for (int32_t k0 = blk_min_ks; k0 < blk_max_ke; k0 += kBK) {
                const int32_t bk = std::min(kBK, blk_max_ke - k0);
                gather_kv(k0, bk);

                // GEMM 1: S[Hkv, rows, bk] = qk_scale * Q_pack * K_pack^T
                const cublasStatus_t st1 = cublasGemmStridedBatchedEx(
                    handle, CUBLAS_OP_T, CUBLAS_OP_N,
                    bk, rows, D, &qk_scale,
                    k_pack.data, CUDA_R_16BF, D, static_cast<long long>(bk) * D,
                    q_pack.data, CUDA_R_16BF, D, static_cast<long long>(rows) * D,
                    &zero_f,
                    s_fp32.data, CUDA_R_32F, bk, static_cast<long long>(rows) * bk,
                    Hkv, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (st1 != CUBLAS_STATUS_SUCCESS) { throw std::runtime_error("flash prefill QK gemm failed"); }

                // Causal + sliding-window online softmax + O_acc rescaling
                const dim3 sgrid((rows + 3) / 4, Hkv);
                flash_online_softmax_kernel<<<sgrid, 128, 0, stream>>>(
                    static_cast<const float*>(s_fp32.data), static_cast<__nv_bfloat16*>(p_bf16.data),
                    static_cast<float*>(o_acc.data), static_cast<float*>(m_row.data), static_cast<float*>(l_row.data),
                    pos0, t0, k0, bk, rows, gqa, D, sliding_window);

                // GEMM 2: O_acc[Hkv, rows, D] += P_bf16 * V_pack
                const cublasStatus_t st2 = cublasGemmStridedBatchedEx(
                    handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    D, rows, bk, &one_f,
                    v_pack.data, CUDA_R_16BF, D, static_cast<long long>(bk) * D,
                    p_bf16.data, CUDA_R_16BF, bk, static_cast<long long>(rows) * bk,
                    &one_f,
                    o_acc.data, CUDA_R_32F, D, static_cast<long long>(rows) * D,
                    Hkv, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (st2 != CUBLAS_STATUS_SUCCESS) { throw std::runtime_error("flash prefill PV gemm failed"); }
            }

            const dim3 fgrid((rows + 3) / 4, Hkv);
            flash_finalize_o_kernel<<<fgrid, 128, 0, stream>>>(
                static_cast<const float*>(o_acc.data), static_cast<const float*>(l_row.data),
                static_cast<const __nv_bfloat16*>(gate_logits), static_cast<__nv_bfloat16*>(out.data),
                t0, bq, Hq, Hkv, D);
        }
        return;
    }

    const dim3 tblock(256);
    const dim3 tgrid((T * gqa + 15) / 16, Hkv);
    auto launch = [&](auto d_tag) {
        constexpr int HD = decltype(d_tag)::value;
        if (kv_fmt == KvCacheFormat::FP8) {
            paged_attn_prefill_tiled_kernel<HD, 1><<<tgrid, tblock, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(q.data), lane_block_table, k_pages, v_pages,
                k_scales, v_scales, static_cast<const __nv_bfloat16*>(gate_logits),
                static_cast<__nv_bfloat16*>(out.data), pos0, T, Hq, Hkv, sliding_window);
        } else if (kv_fmt == KvCacheFormat::Q4) {
            paged_attn_prefill_tiled_kernel<HD, 2><<<tgrid, tblock, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(q.data), lane_block_table, k_pages, v_pages,
                k_scales, v_scales, static_cast<const __nv_bfloat16*>(gate_logits),
                static_cast<__nv_bfloat16*>(out.data), pos0, T, Hq, Hkv, sliding_window);
        } else {
            paged_attn_prefill_tiled_kernel<HD, 0><<<tgrid, tblock, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(q.data), lane_block_table, k_pages, v_pages,
                k_scales, v_scales, static_cast<const __nv_bfloat16*>(gate_logits),
                static_cast<__nv_bfloat16*>(out.data), pos0, T, Hq, Hkv, sliding_window);
        }
    };
    if (D == 64) { launch(std::integral_constant<int, 64>{}); }
    else if (D == 128) { launch(std::integral_constant<int, 128>{}); }
    else { throw std::runtime_error("lfm_paged_attention_prefill: unsupported head_dim"); }
}

void lfm_exact_lm_head(const Tensor& x, const Weight& head, Tensor& logits_fp32,
                       WorkspaceArena& work, cudaStream_t stream) {
    const std::int32_t V = head.n;
    const std::int32_t H = head.k;
    const std::int32_t M = x.ne[1];
    if (M <= 0) { return; }

    auto scope = work.scope();
    const void* w_bf16 = head.payload;
    if (head.qtype != QType::BF16) {
        Tensor w_tmp = work.alloc(DType::BF16, {H, V});
        auto* dst    = static_cast<__nv_bfloat16*>(w_tmp.data);
        if (head.qtype == QType::FP8_E4M3FN_ROW_BF16) {
            const int64_t pairs = static_cast<int64_t>(V) * (H >> 1);
            dequant_fp8_to_bf16_kernel<<<static_cast<int>((pairs + 255) / 256), 256, 0, stream>>>(
                static_cast<const uint8_t*>(head.qdata),
                static_cast<const __nv_bfloat16*>(head.scales), dst, V, H);
        } else {
            throw std::runtime_error("lfm_exact_lm_head: unsupported head qtype");
        }
        w_bf16 = dst;
    }

    cublasHandle_t handle = get_cublas_handle();
    cublasSetStream(handle, stream);
    const float alpha = 1.0f, beta = 0.0f;
    const cublasStatus_t st = cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        V, M, H, &alpha, w_bf16, CUDA_R_16BF, H, x.data, CUDA_R_16BF, H,
        &beta, logits_fp32.data, CUDA_R_32F, V, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) { throw std::runtime_error("lfm_exact_lm_head: cublasGemmEx failed"); }
}

void lfm_screened_lm_head_argmax(const Tensor& x, const Tensor& embed_bf16,
                                 const ScreenedLmHead& screened, std::int32_t valid_vocab,
                                 std::int32_t* out_ids, const LfmSampleParam* d_sample_params,
                                 WorkspaceArena& work, cudaStream_t stream) {
    const std::int32_t H  = screened.hidden;
    const std::int32_t vv = std::min(valid_vocab, screened.vocab);
    const std::int32_t M  = x.ne[1];
    auto scope = work.scope();
    const std::int32_t max_c = std::min<std::int32_t>(M, 16);
    Tensor x_q4     = work.alloc(DType::I32, {H / 4, max_c});
    Tensor cand_ids = work.alloc(DType::I32, {kTotalCands, max_c});

    for (std::int32_t c0 = 0; c0 < M; c0 += 16) {
        const std::int32_t cm = std::min<std::int32_t>(16, M - c0);
        const __nv_bfloat16* xc = static_cast<const __nv_bfloat16*>(x.data) + static_cast<int64_t>(c0) * H;
        had32_transform_x_q8_kernel<<<cm, 32, 0, stream>>>(xc, static_cast<int32_t*>(x_q4.data), H, cm);

        auto launch_pass1 = [&](auto wpl_tag) {
            constexpr int WPL = decltype(wpl_tag)::value;
            if (cm == 1) {
                screened_q2_dp4a_m1_kernel<WPL><<<kScreenBlocks, 256, 0, stream>>>(
                    static_cast<const int32_t*>(x_q4.data),
                    static_cast<const uint32_t*>(screened.q2_codes.p),
                    static_cast<const float*>(screened.row_scales.p),
                    static_cast<int32_t*>(cand_ids.data), vv);
            } else if (cm <= 2) {
                const std::size_t smem = static_cast<std::size_t>(cm) * (H / 4) * sizeof(int32_t);
                screened_q2_dp4a_multi_kernel<WPL, 2><<<kScreenBlocks, 256, smem, stream>>>(
                    static_cast<const int32_t*>(x_q4.data), static_cast<const uint32_t*>(screened.q2_codes.p),
                    static_cast<const float*>(screened.row_scales.p), static_cast<int32_t*>(cand_ids.data), vv, cm);
            } else if (cm <= 8) {
                screened_q2_mma_multi_kernel<WPL, 1><<<kScreenBlocks, 128, 0, stream>>>(
                    static_cast<const int32_t*>(x_q4.data), static_cast<const uint32_t*>(screened.q2_codes.p),
                    static_cast<const float*>(screened.row_scales.p), static_cast<int32_t*>(cand_ids.data), vv, cm);
            } else {
                screened_q2_mma_multi_kernel<WPL, 2><<<kScreenBlocks, 128, 0, stream>>>(
                    static_cast<const int32_t*>(x_q4.data), static_cast<const uint32_t*>(screened.q2_codes.p),
                    static_cast<const float*>(screened.row_scales.p), static_cast<int32_t*>(cand_ids.data), vv, cm);
            }
        };

        if (H == 1024) { launch_pass1(std::integral_constant<int, 2>{}); }
        else if (H == 2048) { launch_pass1(std::integral_constant<int, 4>{}); }
        else { throw std::runtime_error("lfm_screened_lm_head: unsupported hidden size"); }

        screened_q2_pass2_exact_kernel<<<cm, 256, static_cast<size_t>(H) * sizeof(float), stream>>>(
            xc, static_cast<const __nv_bfloat16*>(embed_bf16.data),
            static_cast<const int32_t*>(cand_ids.data),
            (d_sample_params != nullptr) ? (d_sample_params + c0) : nullptr,
            out_ids + c0, H, cm);
    }
}

void lfm_screened_lm_head_topk(const Tensor& x, const Tensor& embed_bf16,
                               const ScreenedLmHead& screened, std::int32_t valid_vocab,
                               std::int32_t topk, std::int32_t* out_ids, float* out_logits,
                               WorkspaceArena& work, cudaStream_t stream) {
    const std::int32_t H  = screened.hidden;
    const std::int32_t vv = std::min(valid_vocab, screened.vocab);
    const std::int32_t M  = x.ne[1];
    auto scope = work.scope();
    const std::int32_t max_c = std::min<std::int32_t>(M, 16);
    Tensor x_q4     = work.alloc(DType::I32, {H / 4, max_c});
    Tensor cand_ids = work.alloc(DType::I32, {kTotalCands, max_c});

    for (std::int32_t c0 = 0; c0 < M; c0 += 16) {
        const std::int32_t cm = std::min<std::int32_t>(16, M - c0);
        const __nv_bfloat16* xc = static_cast<const __nv_bfloat16*>(x.data) + static_cast<int64_t>(c0) * H;
        had32_transform_x_q8_kernel<<<cm, 32, 0, stream>>>(xc, static_cast<int32_t*>(x_q4.data), H, cm);

        auto launch_pass1 = [&](auto wpl_tag) {
            constexpr int WPL = decltype(wpl_tag)::value;
            if (cm == 1) {
                screened_q2_dp4a_m1_kernel<WPL><<<kScreenBlocks, 256, 0, stream>>>(
                    static_cast<const int32_t*>(x_q4.data),
                    static_cast<const uint32_t*>(screened.q2_codes.p),
                    static_cast<const float*>(screened.row_scales.p),
                    static_cast<int32_t*>(cand_ids.data), vv);
            } else if (cm <= 2) {
                const std::size_t smem = static_cast<std::size_t>(cm) * (H / 4) * sizeof(int32_t);
                screened_q2_dp4a_multi_kernel<WPL, 2><<<kScreenBlocks, 256, smem, stream>>>(
                    static_cast<const int32_t*>(x_q4.data), static_cast<const uint32_t*>(screened.q2_codes.p),
                    static_cast<const float*>(screened.row_scales.p), static_cast<int32_t*>(cand_ids.data), vv, cm);
            } else if (cm <= 8) {
                screened_q2_mma_multi_kernel<WPL, 1><<<kScreenBlocks, 128, 0, stream>>>(
                    static_cast<const int32_t*>(x_q4.data), static_cast<const uint32_t*>(screened.q2_codes.p),
                    static_cast<const float*>(screened.row_scales.p), static_cast<int32_t*>(cand_ids.data), vv, cm);
            } else {
                screened_q2_mma_multi_kernel<WPL, 2><<<kScreenBlocks, 128, 0, stream>>>(
                    static_cast<const int32_t*>(x_q4.data), static_cast<const uint32_t*>(screened.q2_codes.p),
                    static_cast<const float*>(screened.row_scales.p), static_cast<int32_t*>(cand_ids.data), vv, cm);
            }
        };

        if (H == 1024) { launch_pass1(std::integral_constant<int, 2>{}); }
        else if (H == 2048) { launch_pass1(std::integral_constant<int, 4>{}); }
        else { throw std::runtime_error("lfm_screened_lm_head_topk: unsupported hidden size"); }

        screened_q2_pass2_topk_kernel<<<cm, 256, static_cast<size_t>(H) * sizeof(float), stream>>>(
            xc, static_cast<const __nv_bfloat16*>(embed_bf16.data),
            static_cast<const int32_t*>(cand_ids.data),
            out_ids + static_cast<int64_t>(c0) * topk,
            out_logits + static_cast<int64_t>(c0) * topk, H, cm, topk);
    }
}

void lfm_moe_forward(const Tensor& x, const MoeParameters& moe, std::int32_t E, std::int32_t top_k,
                     std::int32_t Ie, bool use_expert_bias, bool norm_topk_prob,
                     float routed_scaling_factor, Tensor& out, WorkspaceArena& work,
                     cudaStream_t stream, bool accumulate) {
    const std::int32_t H = x.ne[0];
    const std::int32_t M = x.ne[1];
    if (M <= 0) { return; }
    auto scope = work.scope();

    Tensor top_ids     = work.alloc(DType::I32,  {top_k, M});
    Tensor top_weights = work.alloc(DType::FP32, {top_k, M});
    Tensor gate_logits = work.alloc(DType::FP32, {E, M});
    const bool bias_fp32 = (moe.expert_bias.dtype == DType::FP32);

    if (M > 16) {
        cublasHandle_t handle = get_cublas_handle();
        cublasSetStream(handle, stream);
        const float alpha = 1.0f, beta = 0.0f;
        const cublasStatus_t st = cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N, E, M, H, &alpha,
            moe.gate.data, CUDA_R_16BF, H, x.data, CUDA_R_16BF, H,
            &beta, gate_logits.data, CUDA_R_32F, E, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) { throw std::runtime_error("lfm_moe_forward: router cublasGemmEx failed"); }
    } else {
        moe_route_gemv_kernel<<<dim3((E + 3) / 4, M), 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(moe.gate.data),
            static_cast<float*>(gate_logits.data), H, E, M);
    }
    moe_route_topk_kernel<<<M, 32, 0, stream>>>(
        static_cast<const float*>(gate_logits.data), moe.expert_bias.data, bias_fp32,
        use_expert_bias, norm_topk_prob, routed_scaling_factor,
        static_cast<int32_t*>(top_ids.data), static_cast<float*>(top_weights.data), E, top_k, M);

    const bool rht16 = (moe.expert_qtype == QType::NVFP4 && moe.expert_layout == QuantLayout::BlockScaleK16M128x4Rht16);

    // Path 3: Prefill (M > 16) -> Host-grouped expert dispatch hitting Blackwell Tensor-Core cuBLAS / Split-K MMA!
    if (M > 16) {
        const std::int32_t total_slots = M * top_k;
        std::vector<std::int32_t> h_top_ids(total_slots);
        check_cuda(cudaMemcpyAsync(h_top_ids.data(), top_ids.data,
                                   static_cast<std::size_t>(total_slots) * sizeof(std::int32_t),
                                   cudaMemcpyDeviceToHost, stream),
                   "moe prefill d2h top_ids");
        check_cuda(cudaStreamSynchronize(stream), "moe prefill sync top_ids");

        std::vector<std::int32_t> counts(E, 0);
        for (std::int32_t s = 0; s < total_slots; ++s) { ++counts[h_top_ids[s]]; }
        std::vector<std::int32_t> offsets(E + 1, 0);
        for (std::int32_t e = 0; e < E; ++e) { offsets[e + 1] = offsets[e] + counts[e]; }

        std::vector<std::int32_t> cursor = offsets;
        std::vector<std::int32_t> h_gather_toks(total_slots);
        std::vector<std::int32_t> h_slot_to_packed(total_slots);
        for (std::int32_t s = 0; s < total_slots; ++s) {
            const std::int32_t e = h_top_ids[s];
            const std::int32_t p = cursor[e]++;
            h_gather_toks[p]    = s / top_k;
            h_slot_to_packed[s] = p;
        }

        Tensor d_gather_toks    = work.alloc(DType::I32,  {total_slots});
        Tensor d_slot_to_packed = work.alloc(DType::I32,  {total_slots});
        check_cuda(cudaMemcpyAsync(d_gather_toks.data, h_gather_toks.data(),
                                   static_cast<std::size_t>(total_slots) * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, stream),
                   "moe prefill h2d gather");
        check_cuda(cudaMemcpyAsync(d_slot_to_packed.data, h_slot_to_packed.data(),
                                   static_cast<std::size_t>(total_slots) * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, stream),
                   "moe prefill h2d slot_to_packed");

        Tensor x_packed   = work.alloc(DType::BF16, {H,  total_slots});
        Tensor mid_packed = work.alloc(DType::BF16, {Ie, total_slots});
        Tensor y_packed   = work.alloc(DType::BF16, {H,  total_slots});

        const dim3 g_gather(((H >> 3) + 255) / 256, total_slots);
        moe_gather_rows_kernel<<<g_gather, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const int32_t*>(d_gather_toks.data),
            static_cast<__nv_bfloat16*>(x_packed.data), H, total_slots);

        for (std::int32_t e = 0; e < E; ++e) {
            const std::int32_t cnt = counts[e];
            if (cnt == 0) { continue; }
            const std::size_t off = static_cast<std::size_t>(offsets[e]);
            Tensor x_e{static_cast<std::uint8_t*>(x_packed.data) + off * H * 2, DType::BF16, {H, cnt, 1, 1}};
            Tensor m_e{static_cast<std::uint8_t*>(mid_packed.data) + off * Ie * 2, DType::BF16, {Ie, cnt, 1, 1}};
            Tensor y_e{static_cast<std::uint8_t*>(y_packed.data) + off * H * 2, DType::BF16, {H, cnt, 1, 1}};
            lfm_linear_swiglu(x_e, moe.experts[e].w1, moe.experts[e].w3, m_e, work, stream);
            lfm_linear(m_e, moe.experts[e].w2, y_e, work, stream, false);
        }

        const dim3 g_red((H + 255) / 256, M);
        moe_reduce_packed_kernel<<<g_red, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(y_packed.data),
            static_cast<const int32_t*>(d_slot_to_packed.data),
            static_cast<const float*>(top_weights.data),
            static_cast<__nv_bfloat16*>(out.data), H, top_k, M, accumulate);
        return;
    }

    const int qt = (moe.expert_qtype == QType::NVFP4) ? 0
                 : (moe.expert_qtype == QType::FP8_E4M3FN_ROW_BF16) ? 1
                 : (moe.expert_qtype == QType::Q8_G32_FP16) ? 2
                 : (moe.expert_qtype == QType::MXFP4_E2M1_G32_E8M0) ? 4 : 3;

    // Optional RHT-16 input transform (outside expert kernels so expert kernels stay 0-SMEM & 6 CTAs/SM!)
    const __nv_bfloat16* x_eff = static_cast<const __nv_bfloat16*>(x.data);
    if (rht16) {
        Tensor x_rht = work.alloc(DType::BF16, {H, M});
        const int64_t grps = static_cast<int64_t>(M) * (H / 16);
        rht16_input_kernel<<<static_cast<int>((grps + 255) / 256), 256, 0, stream>>>(
            x_eff, static_cast<__nv_bfloat16*>(x_rht.data), H, M);
        x_eff = static_cast<const __nv_bfloat16*>(x_rht.data);
    }

    // Path 2: Batched Decode (M in [2..16]) -> 100% CUDA-Graph Safe, 0-SMEM GPU-Grouped Expert Reuse!
    if (M >= 2 && E <= 128 && M * top_k <= 128) {
        Tensor exp_counts = work.alloc(DType::I32,  {E});
        Tensor exp_toks   = work.alloc(DType::I32,  {16, E});
        Tensor exp_slots  = work.alloc(DType::I32,  {16, E});
        Tensor mid        = work.alloc(DType::BF16, {Ie, M * top_k});
        Tensor slot_out   = work.alloc(DType::BF16, {H,  M * top_k});

        moe_group_slots_gpu_kernel<<<1, 128, 0, stream>>>(
            static_cast<const int32_t*>(top_ids.data),
            static_cast<int32_t*>(exp_counts.data),
            static_cast<int32_t*>(exp_toks.data),
            static_cast<int32_t*>(exp_slots.data), E, M, top_k);

        constexpr int kWarps = 8;
        const dim3 block(kWarps * 32);
        const dim3 g1((Ie + kWarps - 1) / kWarps, E);
        const dim3 g2((H + kWarps - 1) / kWarps, E);

        auto launch_grp = [&](auto qt_tag) {
            constexpr int Q = decltype(qt_tag)::value;
            moe_grouped_swiglu_fast_kernel<Q><<<g1, block, 0, stream>>>(
                x_eff, static_cast<const MoeExpertPointers*>(moe.expert_table.p),
                static_cast<const int32_t*>(exp_counts.data), static_cast<const int32_t*>(exp_toks.data),
                static_cast<const int32_t*>(exp_slots.data), static_cast<__nv_bfloat16*>(mid.data), H, Ie);
            const __nv_bfloat16* mid_eff = static_cast<const __nv_bfloat16*>(mid.data);
            if (rht16) {
                Tensor m_rht = work.alloc(DType::BF16, {Ie, M * top_k});
                const int64_t grps = static_cast<int64_t>(M * top_k) * (Ie / 16);
                rht16_input_kernel<<<static_cast<int>((grps + 255) / 256), 256, 0, stream>>>(
                    mid_eff, static_cast<__nv_bfloat16*>(m_rht.data), Ie, M * top_k);
                mid_eff = static_cast<const __nv_bfloat16*>(m_rht.data);
            }
            moe_grouped_down_fast_kernel<Q><<<g2, block, 0, stream>>>(
                mid_eff, static_cast<const MoeExpertPointers*>(moe.expert_table.p),
                static_cast<const int32_t*>(exp_counts.data), static_cast<const int32_t*>(exp_slots.data),
                static_cast<__nv_bfloat16*>(slot_out.data), H, Ie);
        };
        if (qt == 0) { launch_grp(std::integral_constant<int, 0>{}); }
        else if (qt == 1) { launch_grp(std::integral_constant<int, 1>{}); }
        else if (qt == 2) { launch_grp(std::integral_constant<int, 2>{}); }
        else if (qt == 4) { launch_grp(std::integral_constant<int, 4>{}); }
        else { launch_grp(std::integral_constant<int, 3>{}); }

        const dim3 g_red((H + 255) / 256, M);
        moe_reduce_slots_kernel<<<g_red, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(slot_out.data),
            static_cast<const float*>(top_weights.data),
            static_cast<__nv_bfloat16*>(out.data), H, top_k, M, accumulate);
        return;
    }

    // Path 1: M == 1 (Single-token 0-SMEM 6-CTA/SM fused decode)
    Tensor mid = work.alloc(DType::BF16, {Ie, M * top_k});
    constexpr int kWarps = 8;
    const dim3 block(kWarps * 32);
    const dim3 g1((Ie + kWarps - 1) / kWarps, M * top_k);
    const dim3 g2((H + kWarps - 1) / kWarps, M);

    auto launch_m1 = [&](auto qt_tag) {
        constexpr int Q = decltype(qt_tag)::value;
        moe_slot_swiglu_fast_kernel<Q><<<g1, block, 0, stream>>>(
            x_eff, static_cast<const MoeExpertPointers*>(moe.expert_table.p),
            static_cast<const int32_t*>(top_ids.data), static_cast<__nv_bfloat16*>(mid.data),
            H, Ie, top_k, M);
        const __nv_bfloat16* mid_eff = static_cast<const __nv_bfloat16*>(mid.data);
        if (rht16) {
            Tensor m_rht = work.alloc(DType::BF16, {Ie, M * top_k});
            const int64_t grps = static_cast<int64_t>(M * top_k) * (Ie / 16);
            rht16_input_kernel<<<static_cast<int>((grps + 255) / 256), 256, 0, stream>>>(
                mid_eff, static_cast<__nv_bfloat16*>(m_rht.data), Ie, M * top_k);
            mid_eff = static_cast<const __nv_bfloat16*>(m_rht.data);
        }
        moe_slot_down_accum_fast_kernel<Q><<<g2, block, 0, stream>>>(
            mid_eff, static_cast<const MoeExpertPointers*>(moe.expert_table.p),
            static_cast<const int32_t*>(top_ids.data), static_cast<const float*>(top_weights.data),
            static_cast<__nv_bfloat16*>(out.data), H, Ie, top_k, M, accumulate);
    };
    if (qt == 0) { launch_m1(std::integral_constant<int, 0>{}); }
    else if (qt == 1) { launch_m1(std::integral_constant<int, 1>{}); }
    else if (qt == 2) { launch_m1(std::integral_constant<int, 2>{}); }
    else if (qt == 4) { launch_m1(std::integral_constant<int, 4>{}); }
    else { launch_m1(std::integral_constant<int, 3>{}); }
}

void lfm_dflash2_conv_prepare(const Tensor& residual, const Tensor& norm_w, float eps,
                              const Tensor& base_kernel, const Tensor& kernel_proj,
                              std::int32_t B, std::int32_t T, std::int32_t H, std::int32_t G,
                              Tensor& prepared, Tensor& delta, WorkspaceArena& work,
                              cudaStream_t stream) {
    auto scope = work.scope();
    const std::int32_t M = B * T;
    const std::int32_t kproj_n = 4 * (H / G);
    Tensor n = work.alloc(DType::BF16, {H, M});
    lfm_rmsnorm(residual, norm_w, eps, n, stream);
    lfm_small_bf16_linear(n, kernel_proj, kproj_n, delta, stream);
    dflash2_conv_prepare_kernel<<<dim3((H + 255) / 256, M), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(n.data), static_cast<const __nv_bfloat16*>(base_kernel.data),
        static_cast<const __nv_bfloat16*>(delta.data), static_cast<__nv_bfloat16*>(prepared.data),
        B, T, H, G);
}

void lfm_dflash2_conv_finish_add(const Tensor& z, const Tensor& base_kernel, const Tensor& delta,
                                 std::int32_t B, std::int32_t T, std::int32_t H, std::int32_t G,
                                 Tensor& residual, cudaStream_t stream) {
    const std::int32_t M = B * T;
    dflash2_conv_finish_add_kernel<<<dim3((H + 255) / 256, M), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(z.data), static_cast<const __nv_bfloat16*>(base_kernel.data),
        static_cast<const __nv_bfloat16*>(delta.data), static_cast<__nv_bfloat16*>(residual.data),
        B, T, H, G);
}

void lfm_dflash2_rmsnorm_pack_tail(const Tensor& residual, const Tensor& norm_w, float eps,
                                   std::int32_t B, std::int32_t W, std::int32_t K_out,
                                   Tensor& out_hidden, cudaStream_t stream) {
    const std::int32_t H = residual.ne[0];
    dflash2_rmsnorm_pack_tail_kernel<<<B * K_out, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(residual.data), static_cast<const __nv_bfloat16*>(norm_w.data),
        static_cast<__nv_bfloat16*>(out_hidden.data), H, B, W, K_out, eps);
}

void lfm_dflash2_candidate_selector(const std::int32_t* cand_ids, const float* unary_scores,
                                    const Tensor& proj_hidden, const std::int32_t* anchors,
                                    const Tensor& pred_codebook, const Tensor& succ_codebook,
                                    const LfmSampleParam* d_sample_params,
                                    std::int32_t B, std::int32_t K_out, std::int32_t rank,
                                    std::int32_t* out_drafts, float* out_proposal_q,
                                    cudaStream_t stream) {
    dflash2_candidate_selector_kernel<<<B, 256, 0, stream>>>(
        cand_ids, unary_scores, static_cast<const __nv_bfloat16*>(proj_hidden.data), anchors,
        static_cast<const __nv_bfloat16*>(pred_codebook.data),
        static_cast<const __nv_bfloat16*>(succ_codebook.data),
        d_sample_params, out_drafts, out_proposal_q, B, K_out, rank);
}

void lfm_dflash2_bidirectional_attn(const Tensor& q, const Tensor& q_k, const Tensor& q_v,
                                    const void* ctx_k, const void* ctx_v,
                                    const std::int32_t* ctx_lens, const std::int32_t* lane_ids,
                                    std::int32_t ctx_cap, std::int32_t B, std::int32_t T,
                                    std::int32_t Hq, std::int32_t Hkv, std::int32_t D,
                                    Tensor& out, cudaStream_t stream) {
    const dim3 grid((T + 3) >> 2, Hkv, B);
    dflash2_bidir_attn_tiled_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q.data), static_cast<const __nv_bfloat16*>(q_k.data),
        static_cast<const __nv_bfloat16*>(q_v.data), static_cast<const __nv_bfloat16*>(ctx_k),
        static_cast<const __nv_bfloat16*>(ctx_v), ctx_lens, lane_ids,
        static_cast<__nv_bfloat16*>(out.data), ctx_cap, B, T, Hq, Hkv, D);
}

void lfm_dflash2_rope_interleaved(Tensor& x, const std::int32_t* positions, std::int32_t B,
                                  std::int32_t T, std::int32_t heads, std::int32_t D,
                                  float rope_theta, cudaStream_t stream) {
    dflash2_rope_interleaved_kernel<<<dim3(B * T, heads), D / 2, 0, stream>>>(
        static_cast<__nv_bfloat16*>(x.data), positions, B, T, heads, D, rope_theta);
}

void lfm_argmax_fp32(const Tensor& logits_fp32, std::int32_t valid_vocab, std::int32_t* out_ids,
                     cudaStream_t stream) {
    const std::int32_t V = logits_fp32.ne[0];
    const std::int32_t M = logits_fp32.ne[1];
    argmax_fp32_kernel<<<M, 256, 0, stream>>>(
        static_cast<const float*>(logits_fp32.data), V, valid_vocab, out_ids, M);
}

} // namespace infernix::models::lfm::execution
