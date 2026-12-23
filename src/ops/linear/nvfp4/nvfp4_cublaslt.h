#pragma once

#include "core/tensor.h"
#include "core/weight.h"
#include "infernix/ops/linear.h"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace infernix::ops::detail {

[[nodiscard]] bool nvfp4_cublaslt_eligible(std::int32_t n, std::int32_t k) noexcept;

void nvfp4_cublaslt_ensure_ready() noexcept;

[[nodiscard]] std::size_t nvfp4_cublaslt_workspace_bytes(std::int32_t n, std::int32_t k,
                                                         LinearPolicy policy,
                                                         std::int32_t max_tokens) noexcept;

void nvfp4_cublaslt_linear(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                           WorkspaceArena& workspace, cudaStream_t stream);

void nvfp4_cublaslt_linear_split2(const Tensor& x, const Weight& weight,
                                  Tensor& out0, Tensor& out1, LinearPolicy policy,
                                  WorkspaceArena& workspace, cudaStream_t stream);

[[nodiscard]] Weight convert_fp8_row_bf16_to_nvfp4(const Weight& fp8_w,
                                                   std::vector<void*>& owned_buffers,
                                                   cudaStream_t stream = nullptr);

} // namespace infernix::ops::detail
