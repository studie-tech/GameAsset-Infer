#include "infernix/ops/offloaded_sparse_moe.h"

#include "core/device.h"
#include "ops/common/canonical_math.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

namespace infernix::ops {
namespace {

using bf16 = __nv_bfloat16;

// xl_col: BF16 [G * H_lat, T] -> xl_slab: BF16 [H_lat, T * G] (group g at slab g * T + t).
// Vectorized 16-byte (8 BF16 elements) copies; H_lat is a multiple of 64 (1792).
__global__ void latent_pack_slabs_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst,
                                         int h_vec, int groups, int tokens) {
    const int total = h_vec * groups * tokens;
    for (int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); idx < total;
         idx += static_cast<int>(gridDim.x * blockDim.x)) {
        const int v  = idx % h_vec;
        const int gt = idx / h_vec;
        const int g  = gt % groups;
        const int t  = gt / groups;
        // src index: token t, group g, vec v -> (t * groups + g) * h_vec + v == idx!
        // dst index: slab g * tokens + t, vec v -> (g * tokens + t) * h_vec + v
        const std::size_t dst_idx = (static_cast<std::size_t>(g) * tokens + t) * h_vec + v;
        dst[dst_idx]              = src[idx];
    }
}

// outputs: BF16 [H_lat, K * T] -> z: BF16 [G * H_lat, T]
// Each block handles one (t, g) pair; threads stride across H_lat in FP32 and round once to BF16.
__global__ void latent_group_combine_kernel(const std::uint16_t* __restrict__ outputs,
                                            const std::int32_t* __restrict__ ids,
                                            const float* __restrict__ weights,
                                            const std::int32_t* __restrict__ labels,
                                            const std::int32_t* __restrict__ valid_columns, int mask_width,
                                            int h_lat, int top_k, int groups, int tokens,
                                            std::uint16_t* __restrict__ z) {
    const int tg = static_cast<int>(blockIdx.x);
    const int t  = tg / groups;
    const int g  = tg % groups;
    if (t >= tokens) { return; }

    const bool masked = valid_columns != nullptr && (t % mask_width) >= valid_columns[t / mask_width];
    std::uint16_t* dst = z + (static_cast<std::size_t>(t) * groups + g) * h_lat;

    if (masked) {
        for (int i = static_cast<int>(threadIdx.x); i < h_lat; i += static_cast<int>(blockDim.x)) {
            dst[i] = 0;
        }
        return;
    }

    // Cache matching slots for this (t, g) in shared memory (at most 16 top_k).
    __shared__ int match_slots[16];
    __shared__ float match_weights[16];
    __shared__ int match_count;
    if (threadIdx.x == 0) {
        int n = 0;
        for (int k = 0; k < top_k; ++k) {
            const int e = ids[t * top_k + k];
            if (labels[e] == g) {
                match_slots[n]   = t * top_k + k;
                match_weights[n] = weights[t * top_k + k];
                ++n;
            }
        }
        match_count = n;
    }
    __syncthreads();

    const int n     = match_count;
    const int h_vec = h_lat / 8;
    auto* dst4      = reinterpret_cast<uint4*>(dst);
    if (masked || n == 0) {
        const uint4 zero4 = make_uint4(0U, 0U, 0U, 0U);
        for (int v = static_cast<int>(threadIdx.x); v < h_vec; v += static_cast<int>(blockDim.x)) {
            dst4[v] = zero4;
        }
        return;
    }

    for (int v = static_cast<int>(threadIdx.x); v < h_vec; v += static_cast<int>(blockDim.x)) {
        float acc[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll 4
        for (int m = 0; m < n; ++m) {
            const float w = match_weights[m];
            const uint4 raw = reinterpret_cast<const uint4*>(
                outputs + static_cast<std::size_t>(match_slots[m]) * h_lat)[v];
            const std::uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[2 * j]     += w * canon::bf16_to_f32(static_cast<std::uint16_t>(words[j] & 0xFFFFU));
                acc[2 * j + 1] += w * canon::bf16_to_f32(static_cast<std::uint16_t>(words[j] >> 16));
            }
        }
        std::uint32_t out_w[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const std::uint32_t lo = canon::f32_to_bf16_rn(acc[2 * j]);
            const std::uint32_t hi = canon::f32_to_bf16_rn(acc[2 * j + 1]);
            out_w[j]               = lo | (hi << 16);
        }
        dst4[v] = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
    }
}

} // namespace

void latent_pack_slabs(const Tensor& xl_col, std::int32_t groups, Tensor& xl_slab, cudaStream_t stream) {
    if (xl_col.dtype != DType::BF16 || xl_slab.dtype != DType::BF16 || groups <= 0) {
        throw std::invalid_argument("latent_pack_slabs: expects BF16 tensors and groups > 0");
    }
    const int T     = static_cast<int>(xl_col.ne[1]);
    const int h_lat = static_cast<int>(xl_slab.ne[0]);
    if (xl_col.ne[0] != h_lat * groups || xl_slab.ne[1] != T * groups || (h_lat % 8) != 0) {
        throw std::invalid_argument("latent_pack_slabs: shape mismatch");
    }
    if (T == 1) {
        if (xl_col.data != xl_slab.data) {
            CUDA_CHECK(cudaMemcpyAsync(xl_slab.data, xl_col.data, xl_col.bytes(), cudaMemcpyDeviceToDevice, stream));
        }
        return;
    }
    const int h_vec  = h_lat / 8;
    const int total  = h_vec * static_cast<int>(groups) * T;
    constexpr int kB = 256;
    const int grid   = std::min(1024, (total + kB - 1) / kB);
    latent_pack_slabs_kernel<<<grid, kB, 0, stream>>>(
        static_cast<const uint4*>(xl_col.data), static_cast<uint4*>(xl_slab.data), h_vec, static_cast<int>(groups), T);
    CUDA_CHECK(cudaGetLastError());
}

void latent_group_combine(const Tensor& outputs, const MoeRouting& routing, const std::int32_t* labels,
                          std::int32_t groups, Tensor& z, cudaStream_t stream) {
    if (outputs.dtype != DType::BF16 || z.dtype != DType::BF16 || labels == nullptr || groups <= 0) {
        throw std::invalid_argument("latent_group_combine: invalid arguments");
    }
    const int h_lat = static_cast<int>(outputs.ne[0]);
    const int top_k = static_cast<int>(routing.ids.ne[0]);
    const int T     = static_cast<int>(routing.ids.ne[1]);
    if (outputs.ne[1] != top_k * T || z.ne[0] != h_lat * groups || z.ne[1] != T || top_k > 16) {
        throw std::invalid_argument("latent_group_combine: shape mismatch");
    }
    constexpr int kB = 256;
    const int grid   = T * static_cast<int>(groups);
    latent_group_combine_kernel<<<grid, kB, 0, stream>>>(
        static_cast<const std::uint16_t*>(outputs.data), static_cast<const std::int32_t*>(routing.ids.data),
        static_cast<const float*>(routing.weights.data), labels, routing.mask.valid,
        static_cast<int>(routing.mask.width), h_lat, top_k, static_cast<int>(groups), T,
        static_cast<std::uint16_t*>(z.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops
