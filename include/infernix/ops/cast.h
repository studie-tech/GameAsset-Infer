#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops {

/**
 * Op: cast_fp32_to_bf16
 *
 * Math / indexing:
 *   destination[i] = round_to_bf16_rne(source[i]) for every logical element i.
 *
 * Logical shapes:
 *   Source and destination have identical shapes and contiguous element order.
 *
 * Supported domain:
 *   Source is FP32 and destination is BF16. Contiguous aligned element counts divisible by four
 *   or two use vector routes; all other contiguous shapes use the scalar route.
 *
 * Numeric:
 *   Each FP32 value is converted independently with round-to-nearest-even.
 *
 * Effects:
 *   Writes the full destination. Source and destination must not alias.
 *
 * Workspace:
 *   None. The Op has no state side effect beyond writing destination.
 */
void cast_fp32_to_bf16(const Tensor& source, Tensor& destination, cudaStream_t stream);

// Splits a packed feature-major BF16 tensor [src_stride, T] into up to 6 contiguous
// BF16 output tensors [width[i], T] at feature offsets off[i] (all multiples of 8).
void split_packed_bf16(const Tensor& src, int count, Tensor* const* dsts,
                       const std::int32_t* offsets, cudaStream_t stream);


struct GdpReplayScatterTargets {
    static constexpr std::int32_t kMaxLanes = 16;
    std::uint16_t* v_dst[kMaxLanes]  = {};
    float* kn_dst[kMaxLanes]         = {};
    float* dec_dst[kMaxLanes]        = {};
    float* beta_dst[kMaxLanes]       = {};
};

void scatter_gdp_replay_records(std::int32_t lanes, std::int32_t tokens_per_lane,
                                const Tensor& vc, const Tensor& k_norm, const Tensor& decay,
                                const Tensor& beta, const GdpReplayScatterTargets& targets,
                                cudaStream_t stream);

} // namespace infernix::ops
