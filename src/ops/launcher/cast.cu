#include "ops/launcher/cast.h"

#include "core/device.h"
#include "ops/common/math.h"
#include "ops/kernel/cast.cuh"

#include <algorithm>
#include <cstdint>

namespace infernix::ops::detail {
namespace {

constexpr int kBlock   = 256;
constexpr int kGridCap = 4096;

int cast_grid(std::int64_t work_items) {
    return static_cast<int>(std::max<std::int64_t>(
        1,
        std::min<std::int64_t>(div_up(work_items, static_cast<std::int64_t>(kBlock)), kGridCap)));
}

} // namespace

void cast_fp32_to_bf16_launch(const Tensor& source, Tensor& destination, cudaStream_t stream) {
    const std::int64_t count = source.numel();
    const auto source_addr   = reinterpret_cast<std::uintptr_t>(source.data);
    const auto dest_addr     = reinterpret_cast<std::uintptr_t>(destination.data);
    if ((count % 4) == 0 && (source_addr & 0xfu) == 0 && (dest_addr & 0x7u) == 0) {
        const std::int64_t vectors = count / 4;
        cast_fp32_to_bf16_x4_kernel<<<cast_grid(vectors), kBlock, 0, stream>>>(
            static_cast<const float4*>(source.data), static_cast<Bf16x4*>(destination.data),
            vectors);
    } else if ((count % 2) == 0 && (source_addr & 0x7u) == 0 && (dest_addr & 0x3u) == 0) {
        const std::int64_t pairs = count / 2;
        cast_fp32_to_bf16_x2_kernel<<<cast_grid(pairs), kBlock, 0, stream>>>(
            static_cast<const float2*>(source.data), static_cast<__nv_bfloat162*>(destination.data),
            pairs);
    } else {
        cast_fp32_to_bf16_scalar_kernel<<<cast_grid(count), kBlock, 0, stream>>>(
            static_cast<const float*>(source.data), static_cast<__nv_bfloat16*>(destination.data),
            count);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops::detail

namespace infernix::ops {
namespace {

struct SplitPackedBf16Args {
    __nv_bfloat16* dst[6];
    std::int32_t off8[6];
    std::int32_t width8[6];
    std::int32_t end8[6];
    std::int32_t count;
};

__global__ void __launch_bounds__(256)
split_packed_bf16_u4_kernel(const __nv_bfloat16* __restrict__ src, std::int32_t src_stride8,
                            std::int32_t total8, std::int32_t tokens, SplitPackedBf16Args args) {
    const std::int32_t t = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t idx = static_cast<std::int32_t>(blockIdx.x) * 256 + static_cast<std::int32_t>(threadIdx.x);
    if (t >= tokens || idx >= total8) return;
    const uint4* src_col = reinterpret_cast<const uint4*>(src) + static_cast<std::int64_t>(t) * src_stride8;
    int seg = 0;
#pragma unroll
    for (int i = 0; i < 6; ++i) {
        if (i < args.count && idx >= args.end8[i]) seg = i + 1;
    }
    if (seg >= args.count) return;
    const std::int32_t local8 = idx - (seg == 0 ? 0 : args.end8[seg - 1]);
    const uint4 val = src_col[args.off8[seg] + local8];
    uint4* dst_col  = reinterpret_cast<uint4*>(args.dst[seg]) + static_cast<std::int64_t>(t) * args.width8[seg];
    dst_col[local8] = val;
}

} // namespace

void split_packed_bf16(const Tensor& src, int count, Tensor* const* dsts,
                       const std::int32_t* offsets, cudaStream_t stream) {
    SplitPackedBf16Args args{};
    args.count = count;
    std::int32_t run8 = 0;
    for (int i = 0; i < count; ++i) {
        args.dst[i]    = static_cast<__nv_bfloat16*>(dsts[i]->data);
        args.off8[i]   = offsets[i] >> 3;
        args.width8[i] = dsts[i]->ne[0] >> 3;
        run8          += args.width8[i];
        args.end8[i]   = run8;
    }
    const std::int32_t tokens = src.ne[1];
    const std::int32_t src_stride8 = src.ne[0] >> 3;
    const dim3 grid(static_cast<unsigned>((run8 + 255) / 256), static_cast<unsigned>(tokens));
    split_packed_bf16_u4_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src.data), src_stride8, run8, tokens, args);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops
