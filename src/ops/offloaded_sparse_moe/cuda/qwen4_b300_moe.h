#pragma once

#include "core/tensor.h"
#include "infernix/ops/offloaded_sparse_moe.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace infernix::ops {

[[nodiscard]] bool qwen4_b300_moe_enabled() noexcept;

// Pre-repacks a device-resident Qwen4-35B-A3B (H=2048, I=512, E=256) NVFP4 rg16 expert bank
// into coalesced row-major NVFP4 (decode) + MXFP8 (tcgen05 prefill) on sm_103a (>64 SMs, >80 GiB free VRAM).
void qwen4_b300_moe_prewarm_layer(const void* device_records, std::uint64_t record_stride,
                                  const offloaded_moe::ExpertScales* device_scales,
                                  std::uint32_t experts, cudaStream_t stream = nullptr);

// Attempts to run Qwen4-35B-A3B MoE (both decode T<=128 and tcgen05 prefill T>128) on sm_103a.
// Returns true if executed, false to fall back to the existing path.
[[nodiscard]] bool qwen4_b300_moe_try(const Tensor& x, const MoeDispatch& dispatch,
                                      const MoeExpertSource& source, int top_k, int max_jobs,
                                      std::uint16_t* h_plane, __nv_bfloat16* outputs,
                                      cudaStream_t stream);

} // namespace infernix::ops
