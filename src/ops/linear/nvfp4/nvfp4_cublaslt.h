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

[[nodiscard]] std::size_t nvfp4_cublaslt_workspace_bytes(std::int32_t n, std::int32_t k,
                                                         std::int32_t max_tokens) noexcept;

void nvfp4_cublaslt_linear(const Tensor& x, const Weight& weight, Tensor& out,
                           WorkspaceArena& workspace, cudaStream_t stream);

// Load-time GPU conversion of an FP8_E4M3FN_ROW_BF16 weight [N, K] (N%128==0, K%64==0) into
// QType::NVFP4 (QuantLayout::BlockScaleK16M128x4: E2M1 codes + 128x4 swizzled UE4M3 block scales).
// Allocates a single device payload buffer and appends it to `owned_buffers`.
[[nodiscard]] Weight convert_fp8_row_bf16_to_nvfp4(const Weight& fp8_w,
                                                   std::vector<void*>& owned_buffers,
                                                   cudaStream_t stream = nullptr);

} // namespace infernix::ops::detail
