#pragma once

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace infernix::ops::detail {

[[nodiscard]] bool bf16_cublaslt_enabled() noexcept;

void bf16_cublaslt_ensure_ready() noexcept;
void bf16_cublaslt_preautotune_all() noexcept;

// Pre-dequantizes a Q8_G32_FP16 or NVFP4 weight to exact BF16 (with inverse RHT-16 folded in)
// on sm_103a (> 64 SMs, no warp block-scaled MMA). Safe to call repeatedly; caches by weight.qdata.
void bf16_cublaslt_prewarm_weight(const Weight& weight, cudaStream_t stream = nullptr);

// Returns cached BF16 [N, K] row-major weight pointer for weight.qdata, or nullptr if not cached.
[[nodiscard]] const __nv_bfloat16* bf16_cublaslt_find(const void* qdata) noexcept;

// Reusable device scratch buffer (256 MiB, allocated during bf16_cublaslt_ensure_ready before capture).
[[nodiscard]] void* bf16_cublaslt_scratch_ptr() noexcept;
[[nodiscard]] std::size_t bf16_cublaslt_scratch_bytes() noexcept;

// Y[N, T] = W[N, K] * X[K, T], column-major columns (X is [K, T] BF16, W is [N, K] row-major BF16).
// out_is_fp32: true -> out is FP32 [N, T]; false -> out is BF16 [N, T].
void bf16_cublaslt_gemm(const __nv_bfloat16* x, const __nv_bfloat16* w, void* out,
                        std::int32_t n, std::int32_t k, std::int32_t t,
                        bool out_is_fp32, cudaStream_t stream);

void bf16_cublaslt_gemm_split2(const __nv_bfloat16* x, const __nv_bfloat16* w,
                               __nv_bfloat16* out0, __nv_bfloat16* out1,
                               std::int32_t n0, std::int32_t n1,
                               std::int32_t k, std::int32_t t, cudaStream_t stream);

void bf16_cublaslt_gemm_group6(const __nv_bfloat16* x, const __nv_bfloat16* w,
                               __nv_bfloat16* const* parts, const std::int32_t* rows,
                               std::int32_t n, std::int32_t k, std::int32_t t,
                               cudaStream_t stream);

void bf16_cublaslt_gemm_swiglu(const __nv_bfloat16* x, const __nv_bfloat16* w,
                               __nv_bfloat16* out, std::int32_t intermediate,
                               std::int32_t k, std::int32_t t, cudaStream_t stream);

// Accelerates hc_down_hn_fp8_gates on sm_103a via cuBLASLt FP8xFP8->FP32 + fused silu(v/4)->FP8.
void fp8_cublaslt_hc_down_gates(const std::uint8_t* hn_fp8, const std::uint8_t* w_fp8,
                                std::int32_t k, std::int32_t tokens,
                                std::uint8_t* mix_fp8, cudaStream_t stream);

// Accelerates hc_up_collapse_hn_fp8 on sm_103a via cuBLASLt FP8xFP8->BF16 + fused 4-stream collapse.
void fp8_cublaslt_hc_up_collapse(const std::uint8_t* m_fp8, const std::uint8_t* w_fp8,
                                 const std::uint8_t* hn_fp8, __nv_bfloat16* x_out,
                                 std::int32_t k, std::int32_t tokens, std::int32_t hidden,
                                 cudaStream_t stream);

// Accelerates hc_down_norm_gates (BF16 residual) on sm_103a via RMSNorm + cuBLASLt BF16->FP32 + gates epilogue.
void bf16_cublaslt_hc_down_norm_gates(const __nv_bfloat16* residual, const __nv_bfloat16* norm_w,
                                      const float* inv_rms, const __nv_bfloat16* w_bf16,
                                      std::int32_t down_n, std::int32_t k, std::int32_t tokens,
                                      std::int32_t hidden, __nv_bfloat16* mix_out,
                                      float* inject_out, cudaStream_t stream);

} // namespace infernix::ops::detail
