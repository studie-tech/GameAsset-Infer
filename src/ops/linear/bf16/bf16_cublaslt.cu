#include "ops/linear/bf16/bf16_cublaslt.h"
#include "core/device.h"

#include <cublasLt.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace infernix::ops::detail {
namespace {

struct Bf16GemmKey {
    std::int32_t n, k, t;
    std::uint8_t mode; // 0 = bf16->bf16, 1 = bf16->fp32, 2 = fp8->fp32
    bool operator==(const Bf16GemmKey& o) const noexcept {
        return n == o.n && k == o.k && t == o.t && mode == o.mode;
    }
};

struct Bf16GemmKeyHash {
    std::size_t operator()(const Bf16GemmKey& x) const noexcept {
        std::size_t h = std::hash<std::int64_t>{}((static_cast<std::int64_t>(x.n) << 20) ^ x.k);
        h ^= std::hash<std::int64_t>{}((static_cast<std::int64_t>(x.t) << 4) ^ x.mode) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

struct CachedWeightEntry {
    __nv_bfloat16* data = nullptr;
    std::int32_t n = 0;
    std::int32_t k = 0;
};

struct CublasLtBf16State {
    std::mutex mu;
    cublasLtHandle_t handle = nullptr;
    void* ws                = nullptr;
    std::size_t ws_bytes    = 32ULL << 20;
    void* scratch           = nullptr;
    std::size_t scratch_bytes = 256ULL << 20;
    struct CachedAlgo {
        bool valid = false;
        cublasLtMatmulAlgo_t algo{};
    };
    std::unordered_map<Bf16GemmKey, CachedAlgo, Bf16GemmKeyHash> algo_cache;
    std::unordered_map<const void*, CachedWeightEntry> weight_cache;

    static CublasLtBf16State& get() {
        static CublasLtBf16State* inst = new CublasLtBf16State();
        return *inst;
    }

    bool ensure_init() {
        if (handle != nullptr) return true;
        if (cublasLtCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
            handle = nullptr;
            return false;
        }
        if (cudaMalloc(&ws, ws_bytes) != cudaSuccess) {
            ws = nullptr;
            ws_bytes = 0;
        }
        if (cudaMalloc(&scratch, scratch_bytes) != cudaSuccess) {
            scratch = nullptr;
            scratch_bytes = 0;
        }
        return true;
    }
};

// Exact Q8_G32_FP16 -> BF16 dequantization (row-major [N, K], 32-element groups)
__global__ void dequant_q8_g32_to_bf16_kernel(
    const std::int8_t* __restrict__ qdata,
    const __half* __restrict__ scales,
    __nv_bfloat16* __restrict__ dst,
    int N, int K, int padded_k) {
    const int row = blockIdx.x;
    const int g   = blockIdx.y * blockDim.x + threadIdx.x;
    const int groups = K >> 5;
    if (row >= N || g >= groups) return;
    const float sc = __half2float(scales[static_cast<std::int64_t>(row) * (padded_k >> 5) + g]);
    const std::int8_t* src = qdata + static_cast<std::int64_t>(row) * padded_k + (g << 5);
    __nv_bfloat16* out = dst + static_cast<std::int64_t>(row) * K + (g << 5);
    #pragma unroll
    for (int i = 0; i < 32; i += 2) {
        const float v0 = static_cast<float>(src[i]) * sc;
        const float v1 = static_cast<float>(src[i + 1]) * sc;
        reinterpret_cast<__nv_bfloat162*>(out)[i >> 1] = __float22bfloat162_rn(make_float2(v0, v1));
    }
}

static __device__ __forceinline__ float decode_e2m1(std::uint8_t nib) {
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kLut[nib & 7U];
    return (nib & 8U) ? -v : v;
}

static __device__ __forceinline__ float decode_ue4m3(std::uint8_t b) {
    __nv_fp8_e4m3 f;
    f.__x = b;
    return float(f);
}

static __device__ __forceinline__ std::int64_t nvfp4_m128x4_scale_off(int row, int group, int scale_tiles_per_row) {
    const int m_tile       = row >> 7;
    const int row_inner    = row & 127;
    const int scale_tile   = group >> 2;
    const int scale_lane   = group & 3;
    const int row_mod32    = row_inner & 31;
    const int row_quartile = row_inner >> 5;
    return static_cast<std::int64_t>(m_tile * scale_tiles_per_row + scale_tile) * 512 +
           row_mod32 * 16 + row_quartile * 4 + scale_lane;
}

// Inverse RHT-16: forward is Q = H_16 * diag(s) / 4 (mask 0xB4D2U).
// Since Q is orthogonal, Q^{-1} = Q^T = diag(s) * H_16 / 4 (butterfly FIRST, signs SECOND!).
static __device__ __forceinline__ void rht16_inverse_inplace(float (&v)[16]) {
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
    constexpr std::uint32_t kMask = 0xB4D2U;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float s = ((kMask >> i) & 1U) ? -0.25f : 0.25f;
        v[i] *= s;
    }
}

template <bool Rht16>
__global__ void dequant_nvfp4_to_bf16_kernel(
    const std::uint8_t* __restrict__ qdata,
    const std::uint8_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ dst,
    int N, int K, float inv_weight_div) {
    const int row = blockIdx.x;
    const int g   = blockIdx.y * blockDim.x + threadIdx.x;
    const int groups = K >> 4;
    if (row >= N || g >= groups) return;
    const int scale_tiles_per_row = groups >> 2;
    const std::uint8_t sb = scales[nvfp4_m128x4_scale_off(row, g, scale_tiles_per_row)];
    const float eff_s = decode_ue4m3(sb) * inv_weight_div;
    const std::uint8_t* qp = qdata + static_cast<std::int64_t>(row) * (K >> 1) + (g << 3);
    float vals[16];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const std::uint8_t byte = qp[i];
        vals[2 * i]     = decode_e2m1(byte & 0x0FU) * eff_s;
        vals[2 * i + 1] = decode_e2m1(byte >> 4) * eff_s;
    }
    if constexpr (Rht16) { rht16_inverse_inplace(vals); }
    __nv_bfloat16* out = dst + static_cast<std::int64_t>(row) * K + (g << 4);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        reinterpret_cast<__nv_bfloat162*>(out)[i] = __float22bfloat162_rn(make_float2(vals[2 * i], vals[2 * i + 1]));
    }
}

__global__ void bf16_split2_kernel(const __nv_bfloat16* __restrict__ src,
                                   __nv_bfloat16* __restrict__ out0,
                                   __nv_bfloat16* __restrict__ out1,
                                   int N, int N0, int N1, int T) {
    const int vec_n = N >> 3;
    const int vn = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int col = static_cast<int>(blockIdx.y);
    if (vn >= vec_n || col >= T) return;
    const int row0 = vn << 3;
    const uint4 v = reinterpret_cast<const uint4*>(src + static_cast<std::size_t>(col) * N)[vn];
    if (row0 < N0) {
        reinterpret_cast<uint4*>(out0 + static_cast<std::size_t>(col) * N0)[vn] = v;
    } else {
        reinterpret_cast<uint4*>(out1 + static_cast<std::size_t>(col) * N1)[(row0 - N0) >> 3] = v;
    }
}

struct Group6Desc {
    __nv_bfloat16* ptr[6];
    int rows[6];
    int off[7];
};

__global__ void bf16_split6_kernel(const __nv_bfloat16* __restrict__ src,
                                   Group6Desc d, int N, int T) {
    const int vec_n = N >> 3;
    const int vn = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int col = static_cast<int>(blockIdx.y);
    if (vn >= vec_n || col >= T) return;
    const int row0 = vn << 3;
    const uint4 v = reinterpret_cast<const uint4*>(src + static_cast<std::size_t>(col) * N)[vn];
    #pragma unroll
    for (int s = 0; s < 6; ++s) {
        if (row0 >= d.off[s] && row0 < d.off[s + 1]) {
            const int local_vn = (row0 - d.off[s]) >> 3;
            reinterpret_cast<uint4*>(d.ptr[s] + static_cast<std::size_t>(col) * d.rows[s])[local_vn] = v;
            return;
        }
    }
}

__global__ void bf16_swiglu_kernel(const __nv_bfloat16* __restrict__ src,
                                   __nv_bfloat16* __restrict__ dst,
                                   int I, int T) {
    const int vec_i = I >> 3;
    const int vi = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int col = static_cast<int>(blockIdx.y);
    if (vi >= vec_i || col >= T) return;
    const int N = 2 * I;
    const __nv_bfloat16* base = src + static_cast<std::size_t>(col) * N;
    const uint4 g = reinterpret_cast<const uint4*>(base)[vi];
    const uint4 u = reinterpret_cast<const uint4*>(base + I)[vi];
    uint4 r;
    const __nv_bfloat162* pg = reinterpret_cast<const __nv_bfloat162*>(&g);
    const __nv_bfloat162* pu = reinterpret_cast<const __nv_bfloat162*>(&u);
    __nv_bfloat162* pr = reinterpret_cast<__nv_bfloat162*>(&r);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 fg = __bfloat1622float2(pg[i]);
        const float2 fu = __bfloat1622float2(pu[i]);
        const float s0 = fg.x / (1.0f + __expf(-fg.x)) * fu.x;
        const float s1 = fg.y / (1.0f + __expf(-fg.y)) * fu.y;
        pr[i] = __float22bfloat162_rn(make_float2(s0, s1));
    }
    reinterpret_cast<uint4*>(dst + static_cast<std::size_t>(col) * I)[vi] = r;
}

__global__ void hc_down_rmsnorm_bf16_kernel(const __nv_bfloat16* __restrict__ residual,
                                            const __nv_bfloat16* __restrict__ norm_w,
                                            const float* __restrict__ inv_rms,
                                            __nv_bfloat16* __restrict__ rn_out,
                                            int hidden, int tokens) {
    const int k     = 4 * hidden;
    const int vec_k = k >> 3;
    const int vk    = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int t     = static_cast<int>(blockIdx.y);
    if (vk >= vec_k || t >= tokens) return;
    const int d0    = vk << 3;
    const int s_idx = d0 / hidden;
    const float inv = inv_rms[static_cast<std::size_t>(t) * 4 + s_idx];

    const uint4 rv = reinterpret_cast<const uint4*>(residual + static_cast<std::size_t>(t) * k)[vk];
    const uint4 wv = reinterpret_cast<const uint4*>(norm_w)[vk];
    const auto* rp = reinterpret_cast<const __nv_bfloat162*>(&rv);
    const auto* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
    uint4 ov;
    auto* op = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 rf = __bfloat1622float2(rp[i]);
        const float2 wf = __bfloat1622float2(wp[i]);
        op[i] = __floats2bfloat162_rn((rf.x * inv) * (1.0f + wf.x), (rf.y * inv) * (1.0f + wf.y));
    }
    reinterpret_cast<uint4*>(rn_out + static_cast<std::size_t>(t) * k)[vk] = ov;
}

__global__ void hc_down_gates_bf16_epilogue_kernel(const float* __restrict__ z_fp32,
                                                   __nv_bfloat16* __restrict__ mix_out,
                                                   float* __restrict__ inject_out,
                                                   int down_n, int tokens) {
    const int row = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int t   = static_cast<int>(blockIdx.y);
    if (row >= down_n || t >= tokens) return;
    const float raw = z_fp32[static_cast<std::size_t>(t) * down_n + row];
    const float v   = __bfloat162float(__float2bfloat16_rn(raw)) * 0.25f;
    const float sig = 1.0f / (1.0f + __expf(-v));
    if (row < 256) {
        mix_out[static_cast<std::size_t>(t) * 256 + row] = __float2bfloat16_rn(v * sig);
    } else if (inject_out != nullptr && row < 260) {
        inject_out[static_cast<std::size_t>(t) * 4 + (row - 256)] = 2.0f * sig;
    }
}

__global__ void hc_up_collapse_epilogue_kernel(const __nv_bfloat16* __restrict__ u_bf16,
                                               const std::uint8_t* __restrict__ hn_fp8,
                                               __nv_bfloat16* __restrict__ x_out,
                                               int hidden, int tokens) {
    const int vec_h = hidden >> 3;
    const int vi    = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int t     = static_cast<int>(blockIdx.y);
    if (vi >= vec_h || t >= tokens) return;
    const int d = vi << 3;
    const std::size_t width = static_cast<std::size_t>(4) * hidden;
    const std::size_t base  = static_cast<std::size_t>(t) * width + d;

    float sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const std::size_t off = base + static_cast<std::size_t>(s) * hidden;
        const uint4 uv = *reinterpret_cast<const uint4*>(u_bf16 + off);
        const auto* up = reinterpret_cast<const __nv_bfloat162*>(&uv);
        const uint2 rv = *reinterpret_cast<const uint2*>(hn_fp8 + off);
        const auto* rp = reinterpret_cast<const std::uint16_t*>(&rv);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 uf = __bfloat1622float2(up[p]);
            const __half2_raw hraw = __nv_cvt_fp8x2_to_halfraw2(rp[p], __NV_E4M3);
            const float2 rf = __half22float2(*reinterpret_cast<const __half2*>(&hraw));
            sum[2 * p]     += (1.0f / (1.0f + __expf(-uf.x))) * rf.x;
            sum[2 * p + 1] += (1.0f / (1.0f + __expf(-uf.y))) * rf.y;
        }
    }
    uint4 out_vec;
    auto* op = reinterpret_cast<__nv_bfloat162*>(&out_vec);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        op[p] = __floats2bfloat162_rn(sum[2 * p] * 0.25f, sum[2 * p + 1] * 0.25f);
    }
    *reinterpret_cast<uint4*>(x_out + static_cast<std::size_t>(t) * hidden + d) = out_vec;
}

__global__ void hc_down_silu_fp8_kernel(const float* __restrict__ in_fp32,
                                        std::uint8_t* __restrict__ out_fp8,
                                        int total) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const float v = __bfloat162float(__float2bfloat16_rn(in_fp32[idx])) * 0.25f;
    const float m_val = __bfloat162float(__float2bfloat16_rn(v / (1.0f + __expf(-v))));
    out_fp8[idx] = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(m_val, __NV_SATFINITE, __NV_E4M3));
}

void run_cublaslt_bf16_or_fp8(const void* a_ptr, const void* b_ptr, void* d_ptr,
                              std::int32_t n, std::int32_t k, std::int32_t t,
                              std::uint8_t mode, cudaStream_t stream) {
    auto& st = CublasLtBf16State::get();
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                            cap_st != cudaStreamCaptureStatusNone);

    const cudaDataType_t ab_type = (mode == 2 || mode == 3) ? CUDA_R_8F_E4M3 : CUDA_R_16BF;
    const cudaDataType_t d_type  = (mode == 0 || mode == 3) ? CUDA_R_16BF : CUDA_R_32F;

    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t lA = nullptr, lB = nullptr, lD = nullptr;
    cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    const cublasOperation_t opA = CUBLAS_OP_T;
    const cublasOperation_t opB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
    cublasLtMatrixLayoutCreate(&lA, ab_type, k, n, k);
    cublasLtMatrixLayoutCreate(&lB, ab_type, k, t, k);
    cublasLtMatrixLayoutCreate(&lD, d_type,  n, t, n);

    cublasLtMatmulAlgo_t algo{};
    bool ok = false;
    {
        std::lock_guard<std::mutex> lock(st.mu);
        if (!capturing) (void)st.ensure_init();
        if (st.handle != nullptr) {
            const std::int32_t t_bucket =
                (t <= 16) ? t :
                (t <= 32) ? ((t + 7) & ~7) :
                (t <= 64) ? ((t + 15) & ~15) :
                (t <= 128) ? ((t + 31) & ~31) :
                (t <= 256) ? 256 :
                (t <= 1024) ? 1024 :
                (t <= 3072) ? 2048 :
                (t <= 6144) ? 4096 : 8192;
            const Bf16GemmKey key{n, k, t_bucket, mode};
            auto it = st.algo_cache.find(key);
            if (it == st.algo_cache.end()) {
                cublasLtMatmulPreference_t pref = nullptr;
                cublasLtMatmulPreferenceCreate(&pref);
                cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                     &st.ws_bytes, sizeof(st.ws_bytes));
                cublasLtMatmulHeuristicResult_t res[16];
                int returned = 0;
                const auto hst = cublasLtMatmulAlgoGetHeuristic(st.handle, desc, lA, lB, lD, lD,
                                                                pref, capturing ? 1 : 16, res, &returned);
                cublasLtMatmulPreferenceDestroy(pref);
                CublasLtBf16State::CachedAlgo entry;
                if (hst == CUBLAS_STATUS_SUCCESS && returned > 0) {
                    entry.valid = true;
                    entry.algo  = res[0].algo;
                    if (!capturing && returned > 1 && st.ws != nullptr) {
                        cudaEvent_t e0 = nullptr, e1 = nullptr;
                        if (cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess) {
                            const float alpha = 1.0f, beta = 0.0f;
                            float best_ms = 1e9f;
                            for (int i = 0; i < returned; ++i) {
                                if (cublasLtMatmul(st.handle, desc, &alpha, a_ptr, lA, b_ptr, lB, &beta,
                                                   nullptr, lD, d_ptr, lD, &res[i].algo, st.ws, st.ws_bytes,
                                                   stream) != CUBLAS_STATUS_SUCCESS) continue;
                                cudaEventRecord(e0, stream);
                                for (int r = 0; r < 2; ++r) {
                                    cublasLtMatmul(st.handle, desc, &alpha, a_ptr, lA, b_ptr, lB, &beta,
                                                   nullptr, lD, d_ptr, lD, &res[i].algo, st.ws, st.ws_bytes, stream);
                                }
                                cudaEventRecord(e1, stream);
                                cudaEventSynchronize(e1);
                                float ms = 1e9f;
                                cudaEventElapsedTime(&ms, e0, e1);
                                if (ms < best_ms) { best_ms = ms; entry.algo = res[i].algo; }
                            }
                        }
                        if (e0) cudaEventDestroy(e0);
                        if (e1) cudaEventDestroy(e1);
                    }
                }
                if (!capturing) {
                    it = st.algo_cache.emplace(key, entry).first;
                } else {
                    // During CUDA-graph capture, use res[0] without poisoning cache
                    if (entry.valid) {
                        const float alpha = 1.0f, beta = 0.0f;
                        ok = (cublasLtMatmul(st.handle, desc, &alpha, a_ptr, lA, b_ptr, lB, &beta,
                                             nullptr, lD, d_ptr, lD, &entry.algo, st.ws, st.ws_bytes, stream) == CUBLAS_STATUS_SUCCESS);
                    }
                    it = st.algo_cache.end();
                }
            }
            if (it != st.algo_cache.end() && it->second.valid) {
                algo = it->second.algo;
                const float alpha = 1.0f, beta = 0.0f;
                auto mst = cublasLtMatmul(st.handle, desc, &alpha, a_ptr, lA, b_ptr, lB, &beta,
                                          nullptr, lD, d_ptr, lD, &algo, st.ws, st.ws_bytes, stream);
                if (mst != CUBLAS_STATUS_SUCCESS) {
                    // Fallback if bucketed algo rejects an unaligned t
                    cublasLtMatmulPreference_t pref = nullptr;
                    cublasLtMatmulPreferenceCreate(&pref);
                    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                         &st.ws_bytes, sizeof(st.ws_bytes));
                    cublasLtMatmulHeuristicResult_t fb{};
                    int ret = 0;
                    if (cublasLtMatmulAlgoGetHeuristic(st.handle, desc, lA, lB, lD, lD, pref, 1, &fb, &ret) == CUBLAS_STATUS_SUCCESS && ret > 0) {
                        mst = cublasLtMatmul(st.handle, desc, &alpha, a_ptr, lA, b_ptr, lB, &beta,
                                             nullptr, lD, d_ptr, lD, &fb.algo, st.ws, st.ws_bytes, stream);
                    }
                    cublasLtMatmulPreferenceDestroy(pref);
                }
                ok = (mst == CUBLAS_STATUS_SUCCESS);
            }
        }
    }
    cublasLtMatrixLayoutDestroy(lA);
    cublasLtMatrixLayoutDestroy(lB);
    cublasLtMatrixLayoutDestroy(lD);
    cublasLtMatmulDescDestroy(desc);
    if (!ok) {
        throw std::runtime_error("bf16_cublaslt: cublasLtMatmul failed (N=" + std::to_string(n) +
                                 " K=" + std::to_string(k) + " T=" + std::to_string(t) +
                                 " mode=" + std::to_string(mode) + ")");
    }
}

} // namespace

bool bf16_cublaslt_enabled() noexcept {
    static const bool en = [] {
        const char* s = std::getenv("INFERNIX_B300_BF16_DENSE");
        if (s != nullptr && std::strcmp(s, "0") == 0) return false;
        return current_device_sm_count() > 64 && !device_has_warp_block_scaled_mma();
    }();
    return en;
}

void bf16_cublaslt_ensure_ready() noexcept {
    if (!bf16_cublaslt_enabled()) return;
    auto& st = CublasLtBf16State::get();
    bool need_pre = false;
    {
        std::lock_guard<std::mutex> lock(st.mu);
        if (st.ensure_init() && st.algo_cache.empty() && st.scratch != nullptr) {
            need_pre = true;
        }
    }
    if (need_pre) {
        // Pre-autotune key Qwen4 decode & prefill buckets on scratch buffer once at startup
        // so CUDA-graph captures NEVER miss cache or fall back to cutlass_80!
        auto* raw   = static_cast<std::uint8_t*>(st.scratch);
        auto* buf_a = reinterpret_cast<const __nv_bfloat16*>(raw);
        auto* buf_b = reinterpret_cast<const __nv_bfloat16*>(raw + (64ULL << 20));
        auto* buf_d = reinterpret_cast<void*>(raw + (128ULL << 20));
        struct Shape { std::int32_t n, k; std::uint8_t mode; };
        static constexpr Shape kShapes[] = {
            {12288, 2048, 0}, {2048, 4096, 0}, {9856, 2048, 0}, {4096, 2048, 0},
            {1024, 2048, 0}, {2048, 512, 0}, {2560, 2048, 0}, {260, 8192, 1},
            {256, 8192, 1}, {8192, 256, 0}
        };
        static constexpr std::int32_t kTs[] = {1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 256, 2048, 4096};
        for (const auto& sh : kShapes) {
            for (const auto t : kTs) {
                const std::size_t bytes_a = static_cast<std::size_t>(sh.n) * sh.k * 2ULL;
                const std::size_t bytes_b = static_cast<std::size_t>(sh.k) * t * 2ULL;
                const std::size_t bytes_d = static_cast<std::size_t>(sh.n) * t * (sh.mode == 0 ? 2ULL : 4ULL);
                if (bytes_a > (64ULL << 20) || bytes_b > (64ULL << 20) || bytes_d > (128ULL << 20)) continue;
                run_cublaslt_bf16_or_fp8(buf_a, buf_b, buf_d, sh.n, sh.k, t, sh.mode, nullptr);
            }
        }
        cudaDeviceSynchronize();
    }
}

static int bf16_mask() noexcept {
    static const int m = [] {
        const char* s = std::getenv("INFERNIX_B300_BF16_MASK");
        return (s && s[0]) ? std::atoi(s) : 31;
    }();
    return m;
}

void bf16_cublaslt_prewarm_weight(const Weight& w, cudaStream_t stream) {
    if (!bf16_cublaslt_enabled() || w.qdata == nullptr || w.n <= 0 || w.k <= 0) return;
    const int mask = bf16_mask();
    if (w.qtype == QType::Q8_G32_FP16 && !(mask & 1)) return;
    if (w.qtype == QType::NVFP4 && w.layout == QuantLayout::BlockScaleK16M128x4 && !(mask & 2)) return;
    if (w.qtype == QType::NVFP4 && w.layout == QuantLayout::BlockScaleK16M128x4Rht16 && !(mask & 4)) return;
    const bool is_q8 = (w.qtype == QType::Q8_G32_FP16 && w.layout == QuantLayout::RowSplit &&
                        w.scales != nullptr && (w.k % 32) == 0);
    const bool is_nvfp4 = (w.qtype == QType::NVFP4 &&
                           (w.layout == QuantLayout::BlockScaleK16M128x4 ||
                            w.layout == QuantLayout::BlockScaleK16M128x4Rht16) &&
                           w.scales != nullptr && (w.n % 128) == 0 && (w.k % 64) == 0);
    if (!is_q8 && !is_nvfp4) return;

    auto& st = CublasLtBf16State::get();
    {
        std::lock_guard<std::mutex> lock(st.mu);
        (void)st.ensure_init();
        if (st.weight_cache.find(w.qdata) != st.weight_cache.end()) return;
    }

    const std::size_t bytes = static_cast<std::size_t>(w.n) * static_cast<std::size_t>(w.k) * sizeof(__nv_bfloat16);
    __nv_bfloat16* buf = nullptr;
    if (cudaMalloc(&buf, bytes) != cudaSuccess) {
        throw std::runtime_error("bf16_cublaslt_prewarm_weight: cudaMalloc failed");
    }
    if (is_q8) {
        const int groups = w.k >> 5;
        const dim3 grid(static_cast<unsigned>(w.n), static_cast<unsigned>((groups + 127) / 128));
        dequant_q8_g32_to_bf16_kernel<<<grid, 128, 0, stream>>>(
            static_cast<const std::int8_t*>(w.qdata),
            static_cast<const __half*>(w.scales),
            buf, w.n, w.k, w.padded_shape[1]);
    } else {
        const int groups = w.k >> 4;
        const dim3 grid(static_cast<unsigned>(w.n), static_cast<unsigned>((groups + 127) / 128));
        const float inv_div = 1.0f / w.weight_scale_divisor;
        if (w.layout == QuantLayout::BlockScaleK16M128x4Rht16) {
            dequant_nvfp4_to_bf16_kernel<true><<<grid, 128, 0, stream>>>(
                static_cast<const std::uint8_t*>(w.qdata),
                static_cast<const std::uint8_t*>(w.scales),
                buf, w.n, w.k, inv_div);
        } else {
            dequant_nvfp4_to_bf16_kernel<false><<<grid, 128, 0, stream>>>(
                static_cast<const std::uint8_t*>(w.qdata),
                static_cast<const std::uint8_t*>(w.scales),
                buf, w.n, w.k, inv_div);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    std::lock_guard<std::mutex> lock(st.mu);
    st.weight_cache.emplace(w.qdata, CachedWeightEntry{buf, w.n, w.k});
}

const __nv_bfloat16* bf16_cublaslt_find(const void* qdata) noexcept {
    if (!bf16_cublaslt_enabled() || qdata == nullptr) return nullptr;
    auto& st = CublasLtBf16State::get();
    std::lock_guard<std::mutex> lock(st.mu);
    const auto it = st.weight_cache.find(qdata);
    return it == st.weight_cache.end() ? nullptr : it->second.data;
}

void* bf16_cublaslt_scratch_ptr() noexcept {
    return CublasLtBf16State::get().scratch;
}

std::size_t bf16_cublaslt_scratch_bytes() noexcept {
    return CublasLtBf16State::get().scratch_bytes;
}

void bf16_cublaslt_gemm(const __nv_bfloat16* x, const __nv_bfloat16* w, void* out,
                        std::int32_t n, std::int32_t k, std::int32_t t,
                        bool out_is_fp32, cudaStream_t stream) {
    run_cublaslt_bf16_or_fp8(w, x, out, n, k, t, out_is_fp32 ? 1 : 0, stream);
}

void bf16_cublaslt_gemm_split2(const __nv_bfloat16* x, const __nv_bfloat16* w,
                               __nv_bfloat16* out0, __nv_bfloat16* out1,
                               std::int32_t n0, std::int32_t n1,
                               std::int32_t k, std::int32_t t, cudaStream_t stream) {
    const std::int32_t n = n0 + n1;
    const std::size_t max_t = std::max<std::size_t>(1, bf16_cublaslt_scratch_bytes() / (static_cast<std::size_t>(n) * 2ULL));
    auto* tmp = static_cast<__nv_bfloat16*>(bf16_cublaslt_scratch_ptr());
    for (std::int32_t pos = 0; pos < t; pos += static_cast<std::int32_t>(max_t)) {
        const std::int32_t chunk = std::min<std::int32_t>(static_cast<std::int32_t>(max_t), t - pos);
        run_cublaslt_bf16_or_fp8(w, x + static_cast<std::size_t>(pos) * k, tmp, n, k, chunk, 0, stream);
        const int vec_n = n >> 3;
        bf16_split2_kernel<<<dim3((vec_n + 255) / 256, static_cast<unsigned>(chunk)), 256, 0, stream>>>(
            tmp, out0 + static_cast<std::size_t>(pos) * n0, out1 + static_cast<std::size_t>(pos) * n1,
            n, n0, n1, chunk);
        CUDA_CHECK(cudaGetLastError());
    }
}

void bf16_cublaslt_gemm_group6(const __nv_bfloat16* x, const __nv_bfloat16* w,
                               __nv_bfloat16* const* parts, const std::int32_t* rows,
                               std::int32_t n, std::int32_t k, std::int32_t t,
                               cudaStream_t stream) {
    const std::size_t max_t = std::max<std::size_t>(1, bf16_cublaslt_scratch_bytes() / (static_cast<std::size_t>(n) * 2ULL));
    auto* tmp = static_cast<__nv_bfloat16*>(bf16_cublaslt_scratch_ptr());
    for (std::int32_t pos = 0; pos < t; pos += static_cast<std::int32_t>(max_t)) {
        const std::int32_t chunk = std::min<std::int32_t>(static_cast<std::int32_t>(max_t), t - pos);
        run_cublaslt_bf16_or_fp8(w, x + static_cast<std::size_t>(pos) * k, tmp, n, k, chunk, 0, stream);
        Group6Desc d{};
        int cur = 0;
        for (int s = 0; s < 6; ++s) {
            d.ptr[s]  = parts[s] + static_cast<std::size_t>(pos) * rows[s];
            d.rows[s] = rows[s];
            d.off[s]  = cur;
            cur += rows[s];
        }
        d.off[6] = cur;
        const int vec_n = n >> 3;
        bf16_split6_kernel<<<dim3((vec_n + 255) / 256, static_cast<unsigned>(chunk)), 256, 0, stream>>>(
            tmp, d, n, chunk);
        CUDA_CHECK(cudaGetLastError());
    }
}

void bf16_cublaslt_gemm_swiglu(const __nv_bfloat16* x, const __nv_bfloat16* w,
                               __nv_bfloat16* out, std::int32_t intermediate,
                               std::int32_t k, std::int32_t t, cudaStream_t stream) {
    const std::int32_t n = 2 * intermediate;
    const std::size_t max_t = std::max<std::size_t>(1, bf16_cublaslt_scratch_bytes() / (static_cast<std::size_t>(n) * 2ULL));
    auto* tmp = static_cast<__nv_bfloat16*>(bf16_cublaslt_scratch_ptr());
    for (std::int32_t pos = 0; pos < t; pos += static_cast<std::int32_t>(max_t)) {
        const std::int32_t chunk = std::min<std::int32_t>(static_cast<std::int32_t>(max_t), t - pos);
        run_cublaslt_bf16_or_fp8(w, x + static_cast<std::size_t>(pos) * k, tmp, n, k, chunk, 0, stream);
        const int vec_i = intermediate >> 3;
        bf16_swiglu_kernel<<<dim3((vec_i + 255) / 256, static_cast<unsigned>(chunk)), 256, 0, stream>>>(
            tmp, out + static_cast<std::size_t>(pos) * intermediate, intermediate, chunk);
        CUDA_CHECK(cudaGetLastError());
    }
}

void fp8_cublaslt_hc_down_gates(const std::uint8_t* hn_fp8, const std::uint8_t* w_fp8,
                                std::int32_t k, std::int32_t tokens,
                                std::uint8_t* mix_fp8, cudaStream_t stream) {
    constexpr std::int32_t n = 256;
    const std::size_t max_t = std::max<std::size_t>(1, bf16_cublaslt_scratch_bytes() / (static_cast<std::size_t>(n) * 4ULL));
    auto* tmp = static_cast<float*>(bf16_cublaslt_scratch_ptr());
    for (std::int32_t pos = 0; pos < tokens; pos += static_cast<std::int32_t>(max_t)) {
        const std::int32_t chunk = std::min<std::int32_t>(static_cast<std::int32_t>(max_t), tokens - pos);
        run_cublaslt_bf16_or_fp8(w_fp8, hn_fp8 + static_cast<std::size_t>(pos) * k, tmp, n, k, chunk, 2, stream);
        const int total = n * chunk;
        hc_down_silu_fp8_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            tmp, mix_fp8 + static_cast<std::size_t>(pos) * n, total);
        CUDA_CHECK(cudaGetLastError());
    }
}

void fp8_cublaslt_hc_up_collapse(const std::uint8_t* m_fp8, const std::uint8_t* w_fp8,
                                 const std::uint8_t* hn_fp8, __nv_bfloat16* x_out,
                                 std::int32_t k, std::int32_t tokens, std::int32_t hidden,
                                 cudaStream_t stream) {
    const std::int32_t n = 4 * hidden;
    const std::size_t max_t = std::max<std::size_t>(1, bf16_cublaslt_scratch_bytes() / (static_cast<std::size_t>(n) * 2ULL));
    auto* tmp = static_cast<__nv_bfloat16*>(bf16_cublaslt_scratch_ptr());
    const int vec_h = hidden >> 3;
    for (std::int32_t pos = 0; pos < tokens; pos += static_cast<std::int32_t>(max_t)) {
        const std::int32_t chunk = std::min<std::int32_t>(static_cast<std::int32_t>(max_t), tokens - pos);
        run_cublaslt_bf16_or_fp8(w_fp8, m_fp8 + static_cast<std::size_t>(pos) * k, tmp, n, k, chunk, 3, stream);
        hc_up_collapse_epilogue_kernel<<<dim3((vec_h + 255) / 256, static_cast<unsigned>(chunk)), 256, 0, stream>>>(
            tmp, hn_fp8 + static_cast<std::size_t>(pos) * n,
            x_out + static_cast<std::size_t>(pos) * hidden, hidden, chunk);
        CUDA_CHECK(cudaGetLastError());
    }
}

void bf16_cublaslt_hc_down_norm_gates(const __nv_bfloat16* residual, const __nv_bfloat16* norm_w,
                                      const float* inv_rms, const __nv_bfloat16* w_bf16,
                                      std::int32_t down_n, std::int32_t k, std::int32_t tokens,
                                      std::int32_t hidden, __nv_bfloat16* mix_out,
                                      float* inject_out, cudaStream_t stream) {
    // Split 256 MiB scratch: first 192 MiB for rn_bf16 [k, chunk], last 64 MiB for z_fp32 [down_n, chunk]
    const std::size_t rn_cap = 192ULL << 20;
    const std::size_t z_cap  = 64ULL << 20;
    const std::size_t max_t1 = rn_cap / (static_cast<std::size_t>(k) * 2ULL);
    const std::size_t max_t2 = z_cap  / (static_cast<std::size_t>(down_n) * 4ULL);
    const std::int32_t max_t = static_cast<std::int32_t>(std::max<std::size_t>(1, std::min(max_t1, max_t2)));

    auto* base    = static_cast<std::uint8_t*>(bf16_cublaslt_scratch_ptr());
    auto* rn_buf  = reinterpret_cast<__nv_bfloat16*>(base);
    auto* z_buf   = reinterpret_cast<float*>(base + rn_cap);
    const int vec_k = k >> 3;

    for (std::int32_t pos = 0; pos < tokens; pos += max_t) {
        const std::int32_t chunk = std::min<std::int32_t>(max_t, tokens - pos);
        hc_down_rmsnorm_bf16_kernel<<<dim3((vec_k + 255) / 256, static_cast<unsigned>(chunk)), 256, 0, stream>>>(
            residual + static_cast<std::size_t>(pos) * k, norm_w,
            inv_rms + static_cast<std::size_t>(pos) * 4, rn_buf, hidden, chunk);
        CUDA_CHECK(cudaGetLastError());

        run_cublaslt_bf16_or_fp8(w_bf16, rn_buf, z_buf, down_n, k, chunk, 1, stream);

        hc_down_gates_bf16_epilogue_kernel<<<dim3((down_n + 255) / 256, static_cast<unsigned>(chunk)), 256, 0, stream>>>(
            z_buf, mix_out + static_cast<std::size_t>(pos) * 256,
            inject_out != nullptr ? (inject_out + static_cast<std::size_t>(pos) * 4) : nullptr,
            down_n, chunk);
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace infernix::ops::detail
