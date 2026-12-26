// Inkling 2 Mini's DFlash2 drafter's MLP down [2304,6912] in NVFP4 (block_scale_k16_m128x4_v1; tools/convert recipe
// inkling2_mini_dflash2_nvfp4_mlp), 16-bit activations at every width (the drafter's Uses are A16Only;
// linear_dynamic_grouped_conv_add's NVFP4 route projects with it, then finishes): the [5120,4096] drafter shape's A16
// sliced-K and MMA ladder, with at most 4 K-warps in its sliced-K schedules (a block K of 256: 6912 = 27 x 256 is no
// multiple of 8 warps' 512). No A4 route and no column-invariant one.
#include "ops/linear/nvfp4/nvfp4_shapes.h"
#include "ops/linear/nvfp4/nvfp4_launch.cuh"
#include "ops/linear/nvfp4/nvfp4_instances.cuh"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"
#include "ops/linear/nvfp4/nvfp4_format.h"
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cmath>
#include <cstring>


namespace infernix::ops::detail {
namespace {
using Geometry = Nvfp4Geometry<2304, 6912>;
Nvfp4Launch select_a16(int tokens) {
    // The 1-2 column GEMV and SIMT schedules read K in phases of 512 (2304 and 6912 are not multiples): every width
    // to 8 takes the 8-token sliced-K tile (the drafter projects 8 columns a row).
    if (tokens <= 8) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<8, 4, 2>>;
    if (tokens <= 16) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<16, 4, 2>>;
    if (tokens <= 24) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<32, 4, 1>>;
    if (tokens <= 32) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<32, 4, 2>>;
    if (tokens <= 48) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<32, 2, 2>>;
    if (tokens <= 64) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<64, 2, 2>>;
    if (tokens <= 128)
        return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 64, 128, 32, 16, 2, 1>>;
    return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>;
}

void launch_a16(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    select_a16(x.ne[1])(x, w, y, stream);
}

bool uses_a4(std::int32_t, std::int32_t) { return false; }
} // namespace

const Nvfp4LinearShape kNvfp4N2304K6912{2304, 6912, launch_a16, nullptr, uses_a4};

namespace {
template <int N, int K>
Nvfp4Launch select_a16_dflash(int tokens) {
    using G = Nvfp4Geometry<N, K>;
    if (tokens <= 8) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<8, 4, 2>>;
    if (tokens <= 16) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<16, 4, 1, 2>>;
    if (tokens <= 24) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<24, 4, 1, 2>>;
    if (tokens <= 32) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<32, 4, 1, 2>>;
    if (tokens <= 48) return nvfp4_linear_a16_mma<G, Nvfp4A16MmaSchedule<32, 64, 128, 16, 16, 1, 3>>;
    if (tokens <= 64) return nvfp4_linear_a16_mma<G, Nvfp4A16MmaSchedule<64, 64, 128, 32, 16, 2, 1>>;
    if (tokens <= 128) return nvfp4_linear_a16_mma<G, Nvfp4A16MmaSchedule<64, 64, 128, 32, 16, 2, 1>>;
    return nvfp4_linear_a16_mma<G, Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>;
}

void launch_a16_2048_6144(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    select_a16_dflash<2048, 6144>(x.ne[1])(x, w, y, stream);
}
void launch_a16_2048_2048(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    select_a16_dflash<2048, 2048>(x.ne[1])(x, w, y, stream);
}
void launch_a16_2048_10240(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    select_a16_dflash<2048, 10240>(x.ne[1])(x, w, y, stream);
}

__global__ void q8_row_amax_kernel(const std::int8_t* __restrict__ codes,
                                   const __half* __restrict__ scales,
                                   std::int32_t n, std::int32_t k,
                                   std::uint32_t* __restrict__ out_amax_bits) {
    const std::int64_t total_groups = static_cast<std::int64_t>(n) * (k / 32);
    const std::int64_t tid = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    float local_max = 0.0f;
    for (std::int64_t g = tid; g < total_groups; g += stride) {
        const float sc = fabsf(__half2float(scales[g]));
        const std::int8_t* p = codes + g * 32;
        int max_i = 0;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            int v = static_cast<int>(p[i]);
            v = v < 0 ? -v : v;
            if (v > max_i) max_i = v;
        }
        float gm = static_cast<float>(max_i) * sc;
        if (gm > local_max) local_max = gm;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, offset));
    }
    if ((threadIdx.x & 31) == 0 && local_max > 0.0f) {
        atomicMax(out_amax_bits, __float_as_uint(local_max));
    }
}

__global__ void q8_to_nvfp4_pack_kernel(const std::int8_t* __restrict__ q8_codes,
                                        const __half* __restrict__ q8_scales,
                                        std::int32_t n, std::int32_t k,
                                        float divisor,
                                        std::uint8_t* __restrict__ dst_codes,
                                        std::uint8_t* __restrict__ dst_scales,
                                        float* __restrict__ dst_divisor) {
    const std::int32_t groups_per_row = k / 16;
    const std::int64_t total_groups = static_cast<std::int64_t>(n) * groups_per_row;
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx == 0) { *dst_divisor = divisor; }
    if (idx >= total_groups) return;

    const std::int32_t row = static_cast<std::int32_t>(idx / groups_per_row);
    const std::int32_t g   = static_cast<std::int32_t>(idx % groups_per_row);
    const float q8_sc = __half2float(q8_scales[static_cast<std::int64_t>(row) * (k / 32) + (g >> 1)]);
    const float combined = q8_sc * divisor;
    const std::int8_t* src = q8_codes + static_cast<std::int64_t>(row) * k + g * 16;

    float v[16];
    float gmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        v[i] = static_cast<float>(src[i]) * combined;
        gmax = fmaxf(gmax, fabsf(v[i]));
    }

    const float raw_s = fminf(gmax * (1.0f / 6.0f), 448.0f);
    const __nv_fp8_e4m3 fp8_s(raw_s);
    const std::uint8_t s_byte = fp8_s.__x;
    const float s_f32 = static_cast<float>(fp8_s);
    const float inv_s = (s_f32 > 0.0f) ? (1.0f / s_f32) : 0.0f;

    float2 vals[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        vals[i] = make_float2(v[2 * i] * inv_s, v[2 * i + 1] * inv_s);
    }
    std::uint32_t lo = 0, hi = 0;
    pack_nvfp4_e2m1x16(vals, lo, hi);

    reinterpret_cast<uint2*>(dst_codes)[idx] = make_uint2(lo, hi);
    dst_scales[nvfp4_scale_byte_offset(row, g, k)] = s_byte;
}
} // namespace

const Nvfp4LinearShape kNvfp4N2048K6144{2048, 6144, launch_a16_2048_6144, nullptr, uses_a4};
const Nvfp4LinearShape kNvfp4N2048K2048{2048, 2048, launch_a16_2048_2048, nullptr, uses_a4};
const Nvfp4LinearShape kNvfp4N2048K10240{2048, 10240, launch_a16_2048_10240, nullptr, uses_a4};

std::size_t nvfp4_weight_required_bytes(std::int32_t n, std::int32_t k) {
    const std::size_t elems = static_cast<std::size_t>(n) * static_cast<std::size_t>(k);
    const std::size_t code_bytes = elems / 2;
    const std::size_t scale_off = ((code_bytes + 255) / 256) * 256;
    const std::size_t scale_bytes = elems / 16;
    return ((scale_off + scale_bytes + sizeof(float) + 255) / 256) * 256;
}

Weight quantize_q8_to_nvfp4_device(const Weight& q8, void* dst_payload, std::size_t dst_bytes,
                                   cudaStream_t stream) {
    const std::int32_t n = q8.n, k = q8.k;
    const std::size_t elems = static_cast<std::size_t>(n) * static_cast<std::size_t>(k);
    const std::size_t code_bytes = elems / 2;
    const std::size_t scale_off = ((code_bytes + 255) / 256) * 256;
    const std::size_t scale_bytes = elems / 16;
    const std::size_t req = scale_off + scale_bytes + sizeof(float);
    if (dst_bytes < req) throw std::invalid_argument("quantize_q8_to_nvfp4_device: buffer too small");

    auto* base = static_cast<std::uint8_t*>(dst_payload);
    auto* dst_codes = base;
    auto* dst_scales = base + scale_off;
    auto* dst_div = reinterpret_cast<float*>(base + scale_off + scale_bytes);

    std::uint32_t* d_amax = reinterpret_cast<std::uint32_t*>(dst_div);
    CUDA_CHECK(cudaMemsetAsync(d_amax, 0, sizeof(std::uint32_t), stream));
    q8_row_amax_kernel<<<256, 256, 0, stream>>>(
        static_cast<const std::int8_t*>(q8.qdata),
        static_cast<const __half*>(q8.scales), n, k, d_amax);
    CUDA_CHECK(cudaGetLastError());

    std::uint32_t h_amax_bits = 0;
    CUDA_CHECK(cudaMemcpyAsync(&h_amax_bits, d_amax, sizeof(h_amax_bits), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    float h_amax = 0.0f;
    std::memcpy(&h_amax, &h_amax_bits, sizeof(float));
    const float divisor = (h_amax > 1e-6f) ? (6.0f * 448.0f / h_amax) : 1.0f;

    const std::int64_t total_g16 = static_cast<std::int64_t>(n) * (k / 16);
    const int blocks = static_cast<int>((total_g16 + 255) / 256);
    q8_to_nvfp4_pack_kernel<<<blocks, 256, 0, stream>>>(
        static_cast<const std::int8_t*>(q8.qdata),
        static_cast<const __half*>(q8.scales), n, k, divisor,
        dst_codes, dst_scales, dst_div);
    CUDA_CHECK(cudaGetLastError());

    Weight w{};
    w.qtype = QType::NVFP4;
    w.layout = QuantLayout::BlockScaleK16M128x4;
    w.scale_dtype = DType::FP8_E4M3FN;
    w.group_size = 16;
    w.group = 16;
    w.ndim = 2;
    w.n = n;
    w.k = k;
    w.shape[0] = n; w.shape[1] = k; w.shape[2] = 1; w.shape[3] = 1;
    w.padded_shape[0] = n; w.padded_shape[1] = k; w.padded_shape[2] = 1; w.padded_shape[3] = 1;
    w.payload = dst_payload;
    w.payload_bytes = req;
    w.qdata = dst_codes;
    w.scales = dst_scales;
    w.weight_scale_divisor = divisor;
    w.input_scale_divisor = 1.0f;
    return w;
}
} // namespace infernix::ops::detail
