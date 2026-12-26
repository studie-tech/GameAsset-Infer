// infernix::ops - NemoChonk sigmoid router launcher.
#include "ops/launcher/sigmoid_router.h"

#include "ops/kernel/sigmoid_router.cuh"
#include "core/device.h"
#include "core/pdl.cuh"

#include <cstdint>
#include <cstdlib>
#include <cublasLt.h>
#include <mutex>

namespace infernix::ops::detail {
namespace {


cublasLtHandle_t router_lt_handle() {
    static cublasLtHandle_t h = nullptr;
    static std::once_flag once;
    std::call_once(once, []() { cublasLtCreate(&h); });
    return h;
}

void* router_lt_workspace(std::size_t& bytes) {
    static void* ws = nullptr;
    static constexpr std::size_t kWs = 8ULL << 20;
    static std::once_flag once;
    std::call_once(once, []() { cudaMalloc(&ws, kWs); });
    bytes = ws ? kWs : 0;
    return ws;
}

bool& router_lt_ready_flag() {
    static bool ready = false;
    return ready;
}
void ensure_router_lt_ready(cudaStream_t stream) {
    if (router_lt_ready_flag()) return;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return;
    std::size_t dummy = 0;
    if (router_lt_handle() != nullptr && router_lt_workspace(dummy) != nullptr) {
        router_lt_ready_flag() = true;
    }
}
bool try_cublaslt_bf16_router(const void* x, const void* gate, float* scores,
                              std::int32_t k, std::int32_t experts, std::int32_t tokens,
                              cudaStream_t stream) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
                            cap != cudaStreamCaptureStatusNone);
    ensure_router_lt_ready(stream);
    if (!router_lt_ready_flag()) return false;
    (void)capturing;
    cublasLtHandle_t handle = router_lt_handle();
    std::size_t ws_bytes = 0;
    void* ws = router_lt_workspace(ws_bytes);
    if (handle == nullptr || ws == nullptr) return false;

    // Column-major: C[experts, tokens] = gate^T[experts, k] * x[k, tokens]
    // gate is stored row-major [experts, k] == col-major [k, experts], so opA = OP_T!
    // x is stored col-major [k, tokens], so opB = OP_N!
    cublasLtMatmulDesc_t opDesc = nullptr;
    cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    bool ok = false;
    if (cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_16BF, k, experts, k) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_16BF, k, tokens, k) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_32F, experts, tokens, experts) == CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulHeuristicResult_t res{};
        int returned = 0;
        if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                 &ws_bytes, sizeof(ws_bytes));
            if (cublasLtMatmulAlgoGetHeuristic(handle, opDesc, aDesc, bDesc, cDesc, cDesc,
                                               pref, 1, &res, &returned) == CUBLAS_STATUS_SUCCESS &&
                returned > 0) {
                const float alpha = 1.0F, beta = 0.0F;
                if (cublasLtMatmul(handle, opDesc, &alpha, gate, aDesc, x, bDesc, &beta,
                                   scores, cDesc, scores, cDesc, &res.algo, ws, ws_bytes,
                                   stream) == CUBLAS_STATUS_SUCCESS) {
                    ok = true;
                }
            }
            cublasLtMatmulPreferenceDestroy(pref);
        }
    }
    if (cDesc) cublasLtMatrixLayoutDestroy(cDesc);
    if (bDesc) cublasLtMatrixLayoutDestroy(bDesc);
    if (aDesc) cublasLtMatrixLayoutDestroy(aDesc);
    if (opDesc) cublasLtMatmulDescDestroy(opDesc);
    return ok;
}

float parse_env_cap(const char* name) {
    const char* s = std::getenv(name);
    if (s == nullptr || s[0] == '\0') return 0.0F;
    const float v = std::strtof(s, nullptr);
    return (v > 0.0F && v < 0.85F) ? v : 0.0F;
}

template <int kToks, bool kLogitBiasSpace>
void launch_vec_toks(const Tensor& x, const Tensor& gate, const Tensor& scores, std::int32_t k,
                     std::int32_t experts, std::int32_t tokens, cudaStream_t stream) {
    constexpr std::int32_t kWarps   = 2;
    constexpr std::int32_t kThreads = 32 * kWarps;
    const std::uint32_t expert_blocks = static_cast<std::uint32_t>((experts + kWarps - 1) / kWarps);
    const std::uint32_t tok_tiles     = static_cast<std::uint32_t>((tokens + kToks - 1) / kToks);
    const pdl::LaunchConfig scores_cfg{dim3(expert_blocks, tok_tiles), dim3(kThreads), 0, stream};
    CUDA_CHECK(pdl::launch_with(pdl::Dependency::Programmatic, scores_cfg,
                                sigmoid_router_scores_vec_kernel<kWarps, kToks, kLogitBiasSpace>,
                                static_cast<const __nv_bfloat16*>(x.data),
                                static_cast<const __nv_bfloat16*>(gate.data),
                                static_cast<float*>(scores.data), k, experts, tokens));
}

template <bool kLogitBiasSpace>
void sigmoid_router_launch_impl(const Tensor& x, const Tensor& gate, const Tensor& bias,
                                const Tensor& scores, Tensor& idx, Tensor& wt, std::int32_t k,
                                std::int32_t experts, std::int32_t topk, float route_scale,
                                cudaStream_t stream, bool allow_mma, float mass_cap_override,
                                std::int32_t out_topk) {
    const std::int32_t tokens = x.ne[1];
    const bool aligned16 = (reinterpret_cast<std::uintptr_t>(x.data) % 16 == 0) &&
                           (reinterpret_cast<std::uintptr_t>(gate.data) % 16 == 0);
    if (current_device_sm_count() > 64) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
            ensure_router_lt_ready(stream);
        }
    }
    if (kLogitBiasSpace && current_device_sm_count() > 64 && aligned16 && tokens >= 2 &&
        (k & 15) == 0 && (experts & 15) == 0 &&
        try_cublaslt_bf16_router(x.data, gate.data, static_cast<float*>(scores.data), k, experts,
                                 tokens, stream)) {
        // Done via cuBLASLt BF16 tcgen05 (~4.5 us vs 21-155 us)!
    } else if (allow_mma && aligned16 && tokens > 64 && (k & 31) == 0) {
        const pdl::LaunchConfig scores_cfg{
            dim3(static_cast<std::uint32_t>((experts + 127) / 128),
                 static_cast<std::uint32_t>((tokens + 63) / 64)),
            dim3(256), 0, stream};
        CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, scores_cfg,
                                    sigmoid_router_scores_mma_kernel<kLogitBiasSpace>,
                                    static_cast<const __nv_bfloat16*>(x.data),
                                    static_cast<const __nv_bfloat16*>(gate.data),
                                    static_cast<float*>(scores.data), k, experts, tokens));
    } else if (aligned16 && (k & 7) == 0) {
        if (tokens == 1) {
            launch_vec_toks<1, kLogitBiasSpace>(x, gate, scores, k, experts, tokens, stream);
        } else if (tokens == 2) {
            launch_vec_toks<2, kLogitBiasSpace>(x, gate, scores, k, experts, tokens, stream);
        } else if (tokens == 3) {
            launch_vec_toks<3, kLogitBiasSpace>(x, gate, scores, k, experts, tokens, stream);
        } else if (tokens == 4) {
            launch_vec_toks<4, kLogitBiasSpace>(x, gate, scores, k, experts, tokens, stream);
        } else if (tokens <= 8) {
            launch_vec_toks<8, kLogitBiasSpace>(x, gate, scores, k, experts, tokens, stream);
        } else {
            launch_vec_toks<16, kLogitBiasSpace>(x, gate, scores, k, experts, tokens, stream);
        }
    } else {
        constexpr std::int32_t kWarps = 8;
        const std::uint32_t expert_blocks = static_cast<std::uint32_t>((experts + kWarps - 1) / kWarps);
        const pdl::LaunchConfig scores_cfg{dim3(expert_blocks, static_cast<std::uint32_t>(tokens)),
                                           dim3(32 * kWarps), 0, stream};
        CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, scores_cfg,
                                    sigmoid_router_scores_kernel<kWarps, kLogitBiasSpace>,
                                    static_cast<const __nv_bfloat16*>(x.data),
                                    static_cast<const __nv_bfloat16*>(gate.data),
                                    static_cast<float*>(scores.data), k, experts, tokens));
    }

    static const float s_prefill_cap = parse_env_cap("INFERNIX_PREFILL_MOE_MASS_CAP");
    static const float s_decode_cap  = parse_env_cap("INFERNIX_DECODE_MOE_MASS_CAP");
    const float mass_cap =
        (mass_cap_override >= 0.0F) ? mass_cap_override : ((tokens > 64) ? s_prefill_cap : s_decode_cap);
    const bool renorm_kept          = (tokens <= 64) || (mass_cap_override >= 0.0F);
    const std::int32_t eff_out_topk = (out_topk > 0 && out_topk <= topk) ? out_topk : topk;

    if (experts <= 512 && topk <= 10) {
        const pdl::LaunchConfig select_cfg{dim3(static_cast<std::uint32_t>(tokens)), dim3(128), 0, stream};
        CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, select_cfg,
                                    sigmoid_router_select_fast512_kernel<kLogitBiasSpace>,
                                    static_cast<const float*>(scores.data),
                                    static_cast<const float*>(bias.data),
                                    static_cast<std::int32_t*>(idx.data),
                                    static_cast<float*>(wt.data), experts, topk, route_scale,
                                    mass_cap, renorm_kept, eff_out_topk));
    } else {
        const pdl::LaunchConfig select_cfg{dim3(static_cast<std::uint32_t>(tokens)), dim3(256),
                                           static_cast<std::size_t>(experts) * sizeof(float), stream};
        CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, select_cfg,
                                    sigmoid_router_select_kernel<kLogitBiasSpace>,
                                    static_cast<const float*>(scores.data),
                                    static_cast<const float*>(bias.data),
                                    static_cast<std::int32_t*>(idx.data),
                                    static_cast<float*>(wt.data), experts, topk, route_scale,
                                    mass_cap, renorm_kept, eff_out_topk));
    }
}

} // namespace

void sigmoid_router_launch(const Tensor& x, const Tensor& gate, const Tensor& bias, const Tensor& scores,
                           Tensor& idx, Tensor& wt, std::int32_t k, std::int32_t experts,
                           std::int32_t topk, float route_scale, cudaStream_t stream,
                           bool allow_mma, float mass_cap_override, std::int32_t out_topk,
                           bool logit_bias_space) {
    if (logit_bias_space) {
        sigmoid_router_launch_impl<true>(x, gate, bias, scores, idx, wt, k, experts, topk,
                                         route_scale, stream, allow_mma, mass_cap_override, out_topk);
    } else {
        sigmoid_router_launch_impl<false>(x, gate, bias, scores, idx, wt, k, experts, topk,
                                          route_scale, stream, allow_mma, mass_cap_override, out_topk);
    }
}

} // namespace infernix::ops::detail
