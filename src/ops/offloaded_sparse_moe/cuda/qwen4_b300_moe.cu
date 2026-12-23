#include "ops/offloaded_sparse_moe/cuda/qwen4_b300_moe.h"
#include "core/device.h"
#include "ops/offloaded_sparse_moe/cpu/w4a4_expert.h"
#include "ops/offloaded_sparse_moe/cuda/wide_expert.h"

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace infernix::ops {
namespace {

constexpr int kH = 2048;
constexpr int kI = 512;
constexpr int kGU = 2 * kI; // 1024
constexpr int kUnitBytes = 144;
constexpr std::size_t kGateUpBytesRg16 = static_cast<std::size_t>(kGU / 16) * (kH / 16) * kUnitBytes;

// tcgen05 MXFP8 constants (M=128, N=256, K=128)
constexpr int kTcgM = 128;
constexpr int kTcgN = 256;
constexpr int kTcgK = 128;
constexpr int kTcgStages = 3;
constexpr std::size_t kTcgABytes   = kTcgM * kTcgK; // 16384 B
constexpr std::size_t kTcgBBytes   = kTcgN * kTcgK; // 32768 B
constexpr std::size_t kTcgSfaBytes = 512;
constexpr std::size_t kTcgSfbBytes = 1024;
constexpr std::size_t kTcgStageBytes = kTcgABytes + kTcgBBytes + kTcgSfaBytes + kTcgSfbBytes; // 50688 B
constexpr std::size_t kTcgSmemBytes  = kTcgStages * kTcgStageBytes + 256; // ~152 KB

// tcgen05 NVFP4 constants (M=128, N=256, K=256 elements = 128 bytes!)
constexpr int kTcg4Stages = 4;
constexpr std::size_t kTcg4SfaBytes   = 2048; // 4 x 512 B
constexpr std::size_t kTcg4SfbBytes   = 4096; // 4 x 1024 B
constexpr std::size_t kTcg4StageBytes = kTcgABytes + kTcgBBytes + kTcg4SfaBytes + kTcg4SfbBytes; // 55296 B
constexpr std::size_t kTcg4SmemBytes  = kTcg4Stages * kTcg4StageBytes + 256; // 166144 B (~162 KB)
constexpr float kHGlobalScale = 2.0f;

static bool b300_moe_use_nvfp4() noexcept {
    static const bool en = [] {
        const char* s = std::getenv("INFERNIX_B300_MOE_MODE");
        if (s != nullptr && std::strcmp(s, "mxfp8") == 0) return false;
        return true; // default: native sm_103a tcgen05 NVFP4 (half HBM traffic, 0 GB extra weight VRAM!)
    }();
    return en;
}

static int b300_moe_tcg5_min_t() noexcept {
    static const int v = [] {
        const char* s = std::getenv("INFERNIX_B300_MOE_TCG5_MIN_T");
        if (s != nullptr && s[0] != 0) {
            const int parsed = std::atoi(s);
            return parsed > 0 ? parsed : 1;
        }
        return 1;
    }();
    return v;
}

static int b300_moe_decode_max_t() noexcept {
    static const int v = [] {
        const char* s = std::getenv("INFERNIX_B300_MOE_DECODE_MAX_T");
        if (s != nullptr && s[0] != 0) return std::atoi(s);
        return 0;
    }();
    return v;
}

static bool b300_moe_use_n128() noexcept {
    static const bool en = [] {
        const char* s = std::getenv("INFERNIX_B300_MOE_N128");
        if (s != nullptr && std::strcmp(s, "1") == 0) return true;
        return false; // default: N=256 3-stage persistent tcgen05 (A/B proved +7% faster than N=128!)
    }();
    return en;
}

constexpr int kTcgN128 = 128;
constexpr int kTcg4N128Stages = 2;
constexpr std::size_t kTcgB128Bytes       = static_cast<std::size_t>(kTcgN128) * 128; // 16384 B
constexpr std::size_t kTcg4Sfb128Bytes    = 2048; // 4 x 512 B
constexpr std::size_t kTcg4N128StageBytes = kTcgABytes + kTcgB128Bytes + kTcg4SfaBytes + kTcg4Sfb128Bytes; // 36864 B
constexpr std::size_t kTcg4N128SmemBytes  = kTcg4N128Stages * kTcg4N128StageBytes + 256; // 73984 B (~72 KB -> 2 CTAs/SM!)

static bool b300_moe_prefill_enabled() noexcept {
    static const bool en = [] {
        const char* s = std::getenv("INFERNIX_B300_MOE_PREFILL");
        return !(s != nullptr && std::strcmp(s, "0") == 0);
    }();
    return en;
}

CUtensorMap make_tma_2d_u8_sw128(void* ptr, int cols_k, int rows_mn, int box_k, int box_mn) {
    CUtensorMap map{};
    cuuint64_t gdim[2] = {static_cast<cuuint64_t>(cols_k), static_cast<cuuint64_t>(rows_mn)};
    cuuint64_t gstr[1] = {static_cast<cuuint64_t>(cols_k)};
    cuuint32_t bdim[2] = {static_cast<cuuint32_t>(box_k), static_cast<cuuint32_t>(box_mn)};
    cuuint32_t estr[2] = {1, 1};
    const CUresult st = cuTensorMapEncodeTiled(
        &map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, ptr, gdim, gstr, bdim, estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (st != CUDA_SUCCESS) {
        throw std::runtime_error("qwen4_b300_moe: cuTensorMapEncodeTiled failed: " + std::to_string(int(st)));
    }
    return map;
}

struct RepackedLayer {
    // Native row-major NVFP4 weights (1.77 MB/expert)
    std::uint8_t* gu_q = nullptr; // [E, 1024, 1024]
    std::uint8_t* gu_s = nullptr; // [E, 1024, 128]
    std::uint8_t* dn_q = nullptr; // [E, 2048, 256]
    std::uint8_t* dn_s = nullptr; // [E, 2048, 32]
    CUtensorMap* tmaps_gu4 = nullptr; // [E] on device (N=256)
    CUtensorMap* tmaps_dn4 = nullptr; // [E] on device (N=256)
    CUtensorMap* tmaps_gu4_n128 = nullptr; // [E] on device (N=128, 2-CTA/SM)
    CUtensorMap* tmaps_dn4_n128 = nullptr; // [E] on device (N=128, 2-CTA/SM)
    // Optional MXFP8 weights (only allocated when INFERNIX_B300_MOE_MODE=mxfp8)
    std::uint8_t* gu_fp8 = nullptr; // [E, 1024, 2048]
    std::uint8_t* gu_sf  = nullptr; // [E, 1024, 64]
    std::uint8_t* dn_fp8 = nullptr; // [E, 2048, 512]
    std::uint8_t* dn_sf  = nullptr; // [E, 2048, 16]
    CUtensorMap* tmaps_gu = nullptr; // [E] on device
    CUtensorMap* tmaps_dn = nullptr; // [E] on device
    std::uint32_t experts = 0;
    bool has_nvfp4   = false;
    bool has_mxfp8   = false;
};

struct PrefillScratch {
    std::uint8_t* x_buf = nullptr; // [max_p + kTcgM, 2048] (holds FP8 [2048] or NVFP4 [1024])
    std::uint8_t* x_sf  = nullptr; // [max_p + kTcgM, 128]  (holds UE8M0 [64] or UE4M3 [128])
    std::uint8_t* h_buf = nullptr; // [max_p + kTcgM, 512]  (holds FP8 [512] or NVFP4 [256])
    std::uint8_t* h_sf  = nullptr; // [max_p + kTcgM, 32]   (holds UE8M0 [16] or UE4M3 [32])
    float*        x_rscale    = nullptr; // [max_p + kTcgM]
    std::int32_t* tile_expert = nullptr;
    std::int32_t* tile_start  = nullptr;
    std::int32_t* tile_count  = nullptr;
    std::int32_t* total_tiles = nullptr;
    CUtensorMap tmapA_x{};
    CUtensorMap tmapA_h{};
    CUtensorMap tmapA_x4{};
    CUtensorMap tmapA_h4{};
    int max_p = 0;
    int max_tiles = 0;
};

struct Qwen4B300MoeState {
    std::mutex mu;
    std::unordered_map<const void*, RepackedLayer> layers;
    PrefillScratch scratch{};

    static Qwen4B300MoeState& get() {
        static Qwen4B300MoeState* inst = new Qwen4B300MoeState();
        return *inst;
    }

    bool ensure_scratch(int need_p) {
        if (scratch.max_p >= need_p && scratch.x_buf != nullptr) return true;
        int cap = std::max(need_p, 131072); // 16384 tok * 8 top_k
        cap = (cap + 127) & ~127;
        const int cap_pad = cap + kTcgM;
        const int mt = std::max((cap / 2) + 512, 4096);
        if (scratch.x_buf != nullptr) {
            cudaFree(scratch.x_buf);
            scratch = PrefillScratch{};
        }
        const std::size_t b_xf = static_cast<std::size_t>(cap_pad) * kH;
        const std::size_t b_xs = static_cast<std::size_t>(cap_pad) * (kH / 16);
        const std::size_t b_hf = static_cast<std::size_t>(cap_pad) * kI;
        const std::size_t b_hs = static_cast<std::size_t>(cap_pad) * (kI / 16);
        const std::size_t b_rs = static_cast<std::size_t>(cap_pad) * sizeof(float);
        const std::size_t b_tl = static_cast<std::size_t>(mt * 3 + 4) * sizeof(std::int32_t);
        const std::size_t total = ((b_xf + 255) & ~255ULL) + ((b_xs + 255) & ~255ULL) +
                                  ((b_hf + 255) & ~255ULL) + ((b_hs + 255) & ~255ULL) +
                                  ((b_rs + 255) & ~255ULL) + b_tl + 1024;
        void* mem = nullptr;
        if (cudaMalloc(&mem, total) != cudaSuccess) return false;
        auto* p = static_cast<std::uint8_t*>(mem);
        scratch.x_buf    = p; p += ((b_xf + 255) & ~255ULL);
        scratch.x_sf     = p; p += ((b_xs + 255) & ~255ULL);
        scratch.h_buf    = p; p += ((b_hf + 255) & ~255ULL);
        scratch.h_sf     = p; p += ((b_hs + 255) & ~255ULL);
        scratch.x_rscale = reinterpret_cast<float*>(p); p += ((b_rs + 255) & ~255ULL);
        scratch.tile_expert = reinterpret_cast<std::int32_t*>(p);
        scratch.tile_start  = scratch.tile_expert + mt;
        scratch.tile_count  = scratch.tile_start + mt;
        scratch.total_tiles = scratch.tile_count + mt;
        scratch.tmapA_x  = make_tma_2d_u8_sw128(scratch.x_buf, kH,     cap_pad, kTcgK, kTcgM);
        scratch.tmapA_h  = make_tma_2d_u8_sw128(scratch.h_buf, kI,     cap_pad, kTcgK, kTcgM);
        scratch.tmapA_x4 = make_tma_2d_u8_sw128(scratch.x_buf, kH / 2, cap_pad, 128,   kTcgM);
        scratch.tmapA_h4 = make_tma_2d_u8_sw128(scratch.h_buf, kI / 2, cap_pad, 128,   kTcgM);
        scratch.max_p     = cap;
        scratch.max_tiles = mt;
        return true;
    }
};

static __device__ __forceinline__ float e4m3_scale_safe(std::uint8_t word) {
    const unsigned u = static_cast<unsigned>(word) & 0x7FU;
    if (u == 0x7FU) return 0.0f;
    const unsigned e = (u >> 3) & 15U;
    const unsigned m = u & 7U;
    const int scaled = (e == 0U) ? static_cast<int>(m) : static_cast<int>((8U + m) << (e - 1U));
    return static_cast<float>(scaled) * (1.0f / 512.0f);
}

static __device__ __forceinline__ float2 decode_e2m1x2_f2(std::uint8_t packed) {
    union {
        unsigned bits;
        __half2 h2;
    } out;
    asm("{\n"
        ".reg .b8 p;\n"
        "mov.b32 {p, _, _, _}, %1;\n"
        "cvt.rn.f16x2.e2m1x2 %0, p;\n"
        "}\n"
        : "=r"(out.bits)
        : "r"(static_cast<unsigned>(packed)));
    return __half22float2(out.h2);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
static __device__ __forceinline__ __half2 decode_e2m1x2_h2(std::uint8_t packed) {
    union {
        unsigned bits;
        __half2 h2;
    } out;
    asm("{\n"
        ".reg .b8 p;\n"
        "mov.b32 {p, _, _, _}, %1;\n"
        "cvt.rn.f16x2.e2m1x2 %0, p;\n"
        "}\n"
        : "=r"(out.bits)
        : "r"(static_cast<unsigned>(packed)));
    return out.h2;
}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200
static __device__ __forceinline__ std::uint8_t pack_e2m1x2_f32(float a, float b) {
    std::uint32_t r = 0;
    asm("{\n"
        ".reg .b8 tmp;\n"
        "cvt.rn.satfinite.e2m1x2.f32 tmp, %2, %1;\n"
        "mov.b32 %0, {tmp, 0, 0, 0};\n"
        "}\n"
        : "=r"(r) : "f"(a), "f"(b));
    return static_cast<std::uint8_t>(r & 0xFFU);
}
#endif

static __device__ __forceinline__ std::uint8_t ue8m0_from_amax(float amax, float& inv_scale) {
    if (!(amax > 0.0f)) {
        inv_scale = 1.0f;
        return 127U;
    }
    const float ratio     = amax * (1.0f / 448.0f);
    const std::uint32_t b = __float_as_uint(ratio);
    int exp               = static_cast<int>((b >> 23) & 0xFFU) + ((b & 0x7FFFFFU) ? 1 : 0);
    exp                   = exp < 1 ? 1 : (exp > 254 ? 254 : exp);
    inv_scale             = __uint_as_float(static_cast<std::uint32_t>(254 - exp) << 23);
    return static_cast<std::uint8_t>(exp);
}

static __device__ __forceinline__ int entry_col_fast(int entry, int top_k, int shared_first) {
    return (shared_first > 0 && entry >= shared_first) ? (entry - shared_first) : (entry / top_k);
}

// Repack rg16 -> row-major NVFP4
template <int RowGroups, int Blocks>
__global__ void repack_rg16_to_rowmajor_kernel(
    const std::uint8_t* __restrict__ base,
    std::uint64_t record_stride,
    std::size_t matrix_offset,
    std::uint8_t* __restrict__ dst_q,
    std::uint8_t* __restrict__ dst_s) {
    const int e  = static_cast<int>(blockIdx.x);
    const int rg = static_cast<int>(blockIdx.y);
    const int b  = static_cast<int>(threadIdx.x);
    if (b >= Blocks) return;

    const std::uint8_t* unit =
        base + static_cast<std::size_t>(e) * record_stride + matrix_offset +
        static_cast<std::size_t>(rg * Blocks + b) * kUnitBytes;

    constexpr int N = RowGroups * 16;
    constexpr int K = Blocks * 16;
    auto pack4 = [](std::uint32_t w, int shift) -> std::uint16_t {
        const std::uint32_t n0 = (w >> (0  + shift)) & 0xFU;
        const std::uint32_t n1 = (w >> (8  + shift)) & 0xFU;
        const std::uint32_t n2 = (w >> (16 + shift)) & 0xFU;
        const std::uint32_t n3 = (w >> (24 + shift)) & 0xFU;
        return static_cast<std::uint16_t>(n0 | (n1 << 4) | (n2 << 8) | (n3 << 12));
    };
    for (int r = 0; r < 16; ++r) {
        const std::size_t row_idx = static_cast<std::size_t>(e) * N + rg * 16 + r;
        const int shift = (r < 8) ? 0 : 4;
        const int off   = 4 * (r & 7);
        const std::uint32_t c0 = *reinterpret_cast<const std::uint32_t*>(unit + 0  + off);
        const std::uint32_t c1 = *reinterpret_cast<const std::uint32_t*>(unit + 32 + off);
        const std::uint32_t c2 = *reinterpret_cast<const std::uint32_t*>(unit + 64 + off);
        const std::uint32_t c3 = *reinterpret_cast<const std::uint32_t*>(unit + 96 + off);
        const std::uint64_t q8 =
            static_cast<std::uint64_t>(pack4(c0, shift)) |
            (static_cast<std::uint64_t>(pack4(c1, shift)) << 16) |
            (static_cast<std::uint64_t>(pack4(c2, shift)) << 32) |
            (static_cast<std::uint64_t>(pack4(c3, shift)) << 48);
        *reinterpret_cast<std::uint64_t*>(dst_q + row_idx * (K / 2) + b * 8) = q8;
        dst_s[row_idx * Blocks + b] = unit[128 + r];
    }
}

// Convert row-major NVFP4 -> MXFP8 (only used when INFERNIX_B300_MOE_MODE=mxfp8)
template <int N, int K, bool IsGateUp>
__global__ void convert_rowmajor_nvfp4_to_mxfp8_kernel(
    const std::uint8_t* __restrict__ src_q,
    const std::uint8_t* __restrict__ src_s,
    const offloaded_moe::ExpertScales* __restrict__ scales,
    std::uint8_t* __restrict__ dst_fp8,
    std::uint8_t* __restrict__ dst_sf) {
    const int e   = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int g32 = static_cast<int>(threadIdx.x);
    if (g32 >= K / 32) return;

    const std::size_t row_idx = static_cast<std::size_t>(e) * N + row;
    const auto sc = scales[e];
    const float alpha = IsGateUp ? ((row & 1) ? sc.alpha_up : sc.alpha_gate) : sc.alpha_down;

    const std::uint8_t* qp = src_q + row_idx * (K / 2) + g32 * 16;
    const std::uint8_t* sp = src_s + row_idx * (K / 16) + g32 * 2;
    const float s0 = e4m3_scale_safe(sp[0]) * alpha;
    const float s1 = e4m3_scale_safe(sp[1]) * alpha;

    float vals[32];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float2 p = decode_e2m1x2_f2(qp[i]);
        vals[2 * i]     = p.x * s0;
        vals[2 * i + 1] = p.y * s0;
        amax = fmaxf(amax, fmaxf(fabsf(vals[2 * i]), fabsf(vals[2 * i + 1])));
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float2 p = decode_e2m1x2_f2(qp[8 + i]);
        vals[16 + 2 * i]     = p.x * s1;
        vals[16 + 2 * i + 1] = p.y * s1;
        amax = fmaxf(amax, fmaxf(fabsf(vals[16 + 2 * i]), fabsf(vals[16 + 2 * i + 1])));
    }

    float inv_s = 1.0f;
    const std::uint8_t ue = ue8m0_from_amax(amax, inv_s);
    dst_sf[row_idx * (K / 32) + g32] = ue;

    std::uint8_t* out = dst_fp8 + row_idx * K + g32 * 32;
    #pragma unroll
    for (int i = 0; i < 32; i += 4) {
        __nv_fp8_e4m3 q0(vals[i + 0] * inv_s), q1(vals[i + 1] * inv_s),
                      q2(vals[i + 2] * inv_s), q3(vals[i + 3] * inv_s);
        *reinterpret_cast<std::uint32_t*>(out + i) =
            static_cast<std::uint32_t>(*reinterpret_cast<std::uint8_t*>(&q0)) |
            (static_cast<std::uint32_t>(*reinterpret_cast<std::uint8_t*>(&q1)) << 8) |
            (static_cast<std::uint32_t>(*reinterpret_cast<std::uint8_t*>(&q2)) << 16) |
            (static_cast<std::uint32_t>(*reinterpret_cast<std::uint8_t*>(&q3)) << 24);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200
__device__ __forceinline__ std::uint64_t tcg5_smem_desc(std::uint32_t smem_addr, std::uint32_t lbo,
                                                        std::uint32_t sbo, std::uint32_t swizzle) {
    std::uint64_t d = 0;
    d |= static_cast<std::uint64_t>((smem_addr >> 4) & 0x3FFFU);
    d |= static_cast<std::uint64_t>((lbo >> 4) & 0x3FFFU) << 16;
    d |= static_cast<std::uint64_t>((sbo >> 4) & 0x3FFFU) << 32;
    d |= static_cast<std::uint64_t>(1U) << 46;
    d |= static_cast<std::uint64_t>(swizzle & 0x7U) << 61;
    return d;
}

__device__ __forceinline__ std::uint32_t tcg5_idesc_mxfp8(int n_dim, int sfa_id, int sfb_id) {
    std::uint32_t idesc = 0;
    idesc |= static_cast<std::uint32_t>(sfb_id & 3) << 4;
    idesc |= static_cast<std::uint32_t>((n_dim >> 3) & 0x3F) << 17;
    idesc |= static_cast<std::uint32_t>(1U) << 23; // UE8M0
    idesc |= static_cast<std::uint32_t>((128 >> 4) & 0x1F) << 24;
    idesc |= static_cast<std::uint32_t>(sfa_id & 3) << 29;
    return idesc;
}

__device__ __forceinline__ std::uint32_t tcg5_idesc_nvfp4(int n_dim) {
    std::uint32_t idesc = 0;
    idesc |= static_cast<std::uint32_t>(1U) << 7;  // E2M1
    idesc |= static_cast<std::uint32_t>(1U) << 10; // E2M1
    idesc |= static_cast<std::uint32_t>((n_dim >> 3) & 0x3F) << 17;
    // bit 23 = 0 -> UE4M3 (E4M3FN)
    idesc |= static_cast<std::uint32_t>((128 >> 4) & 0x1F) << 24;
    return idesc;
}

__device__ __forceinline__ void tcg5_mbar_init(std::uint64_t* m, std::uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                 :: "r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(m))), "r"(count));
}

__device__ __forceinline__ void tcg5_mbar_arrive_tx(std::uint64_t* m, std::uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(m))), "r"(bytes));
}

__device__ __forceinline__ void tcg5_mbar_wait(std::uint64_t* m, std::uint32_t phase) {
    const std::uint32_t a = static_cast<std::uint32_t>(__cvta_generic_to_shared(m));
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "L_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        "@!p bra L_%=;\n"
        "}\n" :: "r"(a), "r"(phase));
}

__device__ __forceinline__ void tcg5_tma_2d(void* smem, const CUtensorMap* tmap,
                                            std::uint64_t* mbar, int c0, int c1) {
    const std::uint32_t s = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem));
    const std::uint32_t m = static_cast<std::uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%3, %4}], [%2];\n"
        :: "r"(s), "l"(tmap), "r"(m), "r"(c0), "r"(c1) : "memory");
}
#endif

// Parallel 256-thread tile planner (< 1.5 us)
__global__ void __launch_bounds__(256) build_prefill_tile_plan_kernel(
    const std::int32_t* __restrict__ offsets,
    int experts, int max_tiles,
    std::int32_t* __restrict__ tile_expert,
    std::int32_t* __restrict__ tile_start,
    std::int32_t* __restrict__ tile_count,
    std::int32_t* __restrict__ total_tiles) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    int s = 0, cnt = 0, nt = 0;
    if (tid < experts) {
        s   = offsets[tid];
        cnt = offsets[tid + 1] - s;
        nt  = (cnt > 0) ? ((cnt + kTcgM - 1) >> 7) : 0;
    }
    int val = nt;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xFFFFFFFFU, val, d);
        if (lane >= d) val += up;
    }
    __shared__ int warp_totals[8];
    if (lane == 31) warp_totals[warp] = val;
    __syncthreads();
    if (warp == 0) {
        int wt = (lane < 8) ? warp_totals[lane] : 0;
        #pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            const int up = __shfl_up_sync(0xFFFFFFFFU, wt, d);
            if (lane >= d) wt += up;
        }
        if (lane < 8) warp_totals[lane] = wt;
    }
    __syncthreads();
    const int warp_base = (warp > 0) ? warp_totals[warp - 1] : 0;
    const int base = warp_base + val - nt;
    for (int k = 0; k < nt; ++k) {
        const int idx = base + k;
        if (idx < max_tiles) {
            tile_expert[idx] = tid;
            tile_start[idx]  = s + k * kTcgM;
            const int rem    = cnt - k * kTcgM;
            tile_count[idx]  = rem < kTcgM ? rem : kTcgM;
        }
    }
    if (tid == 255) {
        const int tot = warp_totals[7];
        total_tiles[0] = tot < max_tiles ? tot : max_tiles;
    }
}


// ============================================================================
// PART A0: Native sm_103a W4A16 Exact k1/k2 Bandwidth-Saturated Decode MoE!
// ============================================================================

__global__ void __launch_bounds__(256) build_decode_tile_plan_kernel(
    const std::int32_t* __restrict__ offsets,
    int experts, int max_tiles,
    std::int32_t* __restrict__ tile_expert,
    std::int32_t* __restrict__ tile_start,
    std::int32_t* __restrict__ tile_count,
    std::int32_t* __restrict__ total_tiles) {
    const int tid = static_cast<int>(threadIdx.x);
    int cnt = 0, st = 0, ntiles = 0;
    if (tid < experts) {
        st = offsets[tid];
        cnt = offsets[tid + 1] - st;
        ntiles = (cnt > 0) ? ((cnt + 1) >> 1) : 0; // max 2 tokens per decode tile (k1/k2)
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    int val = ntiles;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int prev = __shfl_up_sync(0xFFFFFFFFU, val, d);
        if (lane >= d) val += prev;
    }
    __shared__ int warp_sums[8];
    if (lane == 31) warp_sums[warp] = val;
    __syncthreads();
    if (warp == 0) {
        int ws = (lane < 8) ? warp_sums[lane] : 0;
        #pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            const int prev = __shfl_up_sync(0xFFFFFFFFU, ws, d);
            if (lane >= d) ws += prev;
        }
        if (lane < 8) warp_sums[lane] = ws;
    }
    __syncthreads();
    const int base = (warp > 0 ? warp_sums[warp - 1] : 0) + val - ntiles;
    if (tid < experts) {
        for (int k = 0; k < ntiles; ++k) {
            const int idx = base + k;
            if (idx < max_tiles) {
                tile_expert[idx] = tid;
                tile_start[idx]  = st + k * 2;
                const int rem    = cnt - k * 2;
                tile_count[idx]  = rem < 2 ? rem : 2;
            }
        }
    }
    if (tid == 255) {
        const int tot = warp_sums[7];
        total_tiles[0] = tot < max_tiles ? tot : max_tiles;
    }
}

__global__ void __launch_bounds__(256, 4) qwen4_b300_decode_up_kernel(
    const __nv_bfloat16* __restrict__ x,
    const std::uint8_t* __restrict__ gu_q,
    const std::uint8_t* __restrict__ gu_s,
    const offloaded_moe::ExpertScales* __restrict__ scales,
    const std::int32_t* __restrict__ entries,
    const std::int32_t* __restrict__ tile_expert,
    const std::int32_t* __restrict__ tile_start,
    const std::int32_t* __restrict__ tile_count,
    const std::int32_t* __restrict__ total_tiles,
    int top_k, int shared_first,
    __nv_bfloat16* __restrict__ h_bf16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    constexpr int kBlocksPerTile = 8;
    const int total_work = total_tiles[0] * kBlocksPerTile;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ __half2 s_x[2][kH / 2];

    auto dot_block16_h2 = [](std::uint32_t w0, std::uint32_t w1, const __half2* xp) -> float {
        __half2 acc = __hmul2(decode_e2m1x2_h2(w0 & 0xFFU), xp[0]);
        acc = __hfma2(decode_e2m1x2_h2((w0 >> 8) & 0xFFU),  xp[1], acc);
        acc = __hfma2(decode_e2m1x2_h2((w0 >> 16) & 0xFFU), xp[2], acc);
        acc = __hfma2(decode_e2m1x2_h2(w0 >> 24),           xp[3], acc);
        acc = __hfma2(decode_e2m1x2_h2(w1 & 0xFFU),         xp[4], acc);
        acc = __hfma2(decode_e2m1x2_h2((w1 >> 8) & 0xFFU),  xp[5], acc);
        acc = __hfma2(decode_e2m1x2_h2((w1 >> 16) & 0xFFU), xp[6], acc);
        acc = __hfma2(decode_e2m1x2_h2(w1 >> 24),           xp[7], acc);
        const float2 f = __half22float2(acc);
        return f.x + f.y;
    };

    for (int wid = static_cast<int>(blockIdx.x); wid < total_work; wid += static_cast<int>(gridDim.x)) {
        const int tile_idx = wid / kBlocksPerTile;
        const int blk      = wid - tile_idx * kBlocksPerTile;
        const int m        = tile_count[tile_idx];
        if (m <= 0) continue;

        const int e    = tile_expert[tile_idx];
        const int row0 = tile_start[tile_idx];
        {
            const int col0 = entry_col_fast(entries[row0], top_k, shared_first);
            const uint4 v0 = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(col0) * kH)[tid];
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
            #pragma unroll
            for (int i = 0; i < 4; ++i) s_x[0][tid * 4 + i] = __float22half2_rn(__bfloat1622float2(b0[i]));
            if (m == 2) {
                const int col1 = entry_col_fast(entries[row0 + 1], top_k, shared_first);
                const uint4 v1 = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(col1) * kH)[tid];
                const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
                #pragma unroll
                for (int i = 0; i < 4; ++i) s_x[1][tid * 4 + i] = __float22half2_rn(__bfloat1622float2(b1[i]));
            }
        }
        __syncthreads();

        const __half2* xp0 = &s_x[0][lane * 32];
        const __half2* xp1 = &s_x[1][lane * 32];
        const offloaded_moe::ExpertScales sc = scales[e];

        #pragma unroll 2
        for (int it = 0; it < 8; ++it) {
            const int j = blk * 64 + it * 8 + warp;
            const std::size_t g_row = static_cast<std::size_t>(e) * kGU + static_cast<std::size_t>(2 * j);
            const std::size_t u_row = g_row + 1;

            const uint4 gq0 = __ldg(reinterpret_cast<const uint4*>(gu_q + g_row * (kH / 2)) + lane * 2);
            const uint4 gq1 = __ldg(reinterpret_cast<const uint4*>(gu_q + g_row * (kH / 2)) + lane * 2 + 1);
            const std::uint32_t gs4 = __ldg(reinterpret_cast<const std::uint32_t*>(gu_s + g_row * (kH / 16)) + lane);

            const uint4 uq0 = __ldg(reinterpret_cast<const uint4*>(gu_q + u_row * (kH / 2)) + lane * 2);
            const uint4 uq1 = __ldg(reinterpret_cast<const uint4*>(gu_q + u_row * (kH / 2)) + lane * 2 + 1);
            const std::uint32_t us4 = __ldg(reinterpret_cast<const std::uint32_t*>(gu_s + u_row * (kH / 16)) + lane);

            const float gs0 = e4m3_scale_safe(gs4 & 0xFFU);
            const float gs1 = e4m3_scale_safe((gs4 >> 8) & 0xFFU);
            const float gs2 = e4m3_scale_safe((gs4 >> 16) & 0xFFU);
            const float gs3 = e4m3_scale_safe(gs4 >> 24);
            const float us0 = e4m3_scale_safe(us4 & 0xFFU);
            const float us1 = e4m3_scale_safe((us4 >> 8) & 0xFFU);
            const float us2 = e4m3_scale_safe((us4 >> 16) & 0xFFU);
            const float us3 = e4m3_scale_safe(us4 >> 24);

            float g0 = fmaf(dot_block16_h2(gq0.x, gq0.y, xp0 + 0),  gs0, 0.0f);
            g0       = fmaf(dot_block16_h2(gq0.z, gq0.w, xp0 + 8),  gs1, g0);
            g0       = fmaf(dot_block16_h2(gq1.x, gq1.y, xp0 + 16), gs2, g0);
            g0       = fmaf(dot_block16_h2(gq1.z, gq1.w, xp0 + 24), gs3, g0);

            float u0 = fmaf(dot_block16_h2(uq0.x, uq0.y, xp0 + 0),  us0, 0.0f);
            u0       = fmaf(dot_block16_h2(uq0.z, uq0.w, xp0 + 8),  us1, u0);
            u0       = fmaf(dot_block16_h2(uq1.x, uq1.y, xp0 + 16), us2, u0);
            u0       = fmaf(dot_block16_h2(uq1.z, uq1.w, xp0 + 24), us3, u0);

            float g1 = 0.0f, u1 = 0.0f;
            if (m == 2) {
                g1 = fmaf(dot_block16_h2(gq0.x, gq0.y, xp1 + 0),  gs0, 0.0f);
                g1 = fmaf(dot_block16_h2(gq0.z, gq0.w, xp1 + 8),  gs1, g1);
                g1 = fmaf(dot_block16_h2(gq1.x, gq1.y, xp1 + 16), gs2, g1);
                g1 = fmaf(dot_block16_h2(gq1.z, gq1.w, xp1 + 24), gs3, g1);

                u1 = fmaf(dot_block16_h2(uq0.x, uq0.y, xp1 + 0),  us0, 0.0f);
                u1 = fmaf(dot_block16_h2(uq0.z, uq0.w, xp1 + 8),  us1, u1);
                u1 = fmaf(dot_block16_h2(uq1.x, uq1.y, xp1 + 16), us2, u1);
                u1 = fmaf(dot_block16_h2(uq1.z, uq1.w, xp1 + 24), us3, u1);
            }

            #pragma unroll
            for (int d = 16; d >= 1; d >>= 1) {
                g0 += __shfl_xor_sync(0xFFFFFFFFU, g0, d);
                u0 += __shfl_xor_sync(0xFFFFFFFFU, u0, d);
                if (m == 2) {
                    g1 += __shfl_xor_sync(0xFFFFFFFFU, g1, d);
                    u1 += __shfl_xor_sync(0xFFFFFFFFU, u1, d);
                }
            }
            if (lane == 0) {
                const float sg0 = g0 * sc.alpha_gate;
                const float su0 = u0 * sc.alpha_up;
                h_bf16[static_cast<std::size_t>(row0) * kI + j] = __float2bfloat16_rn((sg0 / (1.0f + __expf(-sg0))) * su0);
                if (m == 2) {
                    const float sg1 = g1 * sc.alpha_gate;
                    const float su1 = u1 * sc.alpha_up;
                    h_bf16[static_cast<std::size_t>(row0 + 1) * kI + j] = __float2bfloat16_rn((sg1 / (1.0f + __expf(-sg1))) * su1);
                }
            }
        }
        __syncthreads();
    }
#else
    (void)x; (void)gu_q; (void)gu_s; (void)scales; (void)entries;
    (void)tile_expert; (void)tile_start; (void)tile_count; (void)total_tiles;
    (void)top_k; (void)shared_first; (void)h_bf16;
#endif
}

__global__ void __launch_bounds__(256, 4) qwen4_b300_decode_down_kernel(
    const __nv_bfloat16* __restrict__ h_bf16,
    const std::uint8_t* __restrict__ dn_q,
    const std::uint8_t* __restrict__ dn_s,
    const offloaded_moe::ExpertScales* __restrict__ scales,
    const std::int32_t* __restrict__ entries,
    const std::int32_t* __restrict__ tile_expert,
    const std::int32_t* __restrict__ tile_start,
    const std::int32_t* __restrict__ tile_count,
    const std::int32_t* __restrict__ total_tiles,
    __nv_bfloat16* __restrict__ outputs) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    constexpr int kBlocksPerTile = 16;
    const int total_work = total_tiles[0] * kBlocksPerTile;
    const int tid = static_cast<int>(threadIdx.x);
    const int hw  = tid >> 4;
    const int sl  = tid & 15;

    __shared__ float s_h[2][kI];
    __shared__ __nv_bfloat16 s_out[2][128];

    auto dot_block16_f32 = [](std::uint32_t w0, std::uint32_t w1, const float* hp) -> float {
        float acc = 0.0f;
        const float2 p0 = decode_e2m1x2_f2(w0 & 0xFFU);         acc = fmaf(p0.x, hp[0],  fmaf(p0.y, hp[1],  acc));
        const float2 p1 = decode_e2m1x2_f2((w0 >> 8) & 0xFFU);  acc = fmaf(p1.x, hp[2],  fmaf(p1.y, hp[3],  acc));
        const float2 p2 = decode_e2m1x2_f2((w0 >> 16) & 0xFFU); acc = fmaf(p2.x, hp[4],  fmaf(p2.y, hp[5],  acc));
        const float2 p3 = decode_e2m1x2_f2(w0 >> 24);           acc = fmaf(p3.x, hp[6],  fmaf(p3.y, hp[7],  acc));
        const float2 p4 = decode_e2m1x2_f2(w1 & 0xFFU);         acc = fmaf(p4.x, hp[8],  fmaf(p4.y, hp[9],  acc));
        const float2 p5 = decode_e2m1x2_f2((w1 >> 8) & 0xFFU);  acc = fmaf(p5.x, hp[10], fmaf(p5.y, hp[11], acc));
        const float2 p6 = decode_e2m1x2_f2((w1 >> 16) & 0xFFU); acc = fmaf(p6.x, hp[12], fmaf(p6.y, hp[13], acc));
        const float2 p7 = decode_e2m1x2_f2(w1 >> 24);           acc = fmaf(p7.x, hp[14], fmaf(p7.y, hp[15], acc));
        return acc;
    };

    for (int wid = static_cast<int>(blockIdx.x); wid < total_work; wid += static_cast<int>(gridDim.x)) {
        const int tile_idx = wid / kBlocksPerTile;
        const int blk      = wid - tile_idx * kBlocksPerTile;
        const int m        = tile_count[tile_idx];
        if (m <= 0) continue;

        const int e    = tile_expert[tile_idx];
        const int row0 = tile_start[tile_idx];
        if (tid < 64) {
            const uint4 v0 = reinterpret_cast<const uint4*>(h_bf16 + static_cast<std::size_t>(row0) * kI)[tid];
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(b0[i]);
                s_h[0][tid * 8 + 2 * i]     = f.x;
                s_h[0][tid * 8 + 2 * i + 1] = f.y;
            }
            if (m == 2) {
                const uint4 v1 = reinterpret_cast<const uint4*>(h_bf16 + static_cast<std::size_t>(row0 + 1) * kI)[tid];
                const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f = __bfloat1622float2(b1[i]);
                    s_h[1][tid * 8 + 2 * i]     = f.x;
                    s_h[1][tid * 8 + 2 * i + 1] = f.y;
                }
            }
        }
        __syncthreads();

        const float* hp0 = &s_h[0][sl * 32];
        const float* hp1 = &s_h[1][sl * 32];
        const float ad = scales[e].alpha_down;

        #pragma unroll 2
        for (int it = 0; it < 8; ++it) {
            const int local_r = it * 16 + hw;
            const int r_out   = blk * 128 + local_r;
            const std::size_t d_row = static_cast<std::size_t>(e) * kH + static_cast<std::size_t>(r_out);

            const uint4 dq = __ldg(reinterpret_cast<const uint4*>(dn_q + d_row * (kI / 2)) + sl);
            const std::uint16_t ds2 = __ldg(reinterpret_cast<const std::uint16_t*>(dn_s + d_row * (kI / 16)) + sl);
            const float s0 = e4m3_scale_safe(ds2 & 0xFFU);
            const float s1 = e4m3_scale_safe(ds2 >> 8);

            float a0 = fmaf(dot_block16_f32(dq.x, dq.y, hp0 + 0),  s0, 0.0f);
            a0       = fmaf(dot_block16_f32(dq.z, dq.w, hp0 + 16), s1, a0);
            float a1 = 0.0f;
            if (m == 2) {
                a1 = fmaf(dot_block16_f32(dq.x, dq.y, hp1 + 0),  s0, 0.0f);
                a1 = fmaf(dot_block16_f32(dq.z, dq.w, hp1 + 16), s1, a1);
            }

            #pragma unroll
            for (int d = 8; d >= 1; d >>= 1) {
                a0 += __shfl_xor_sync(0xFFFFFFFFU, a0, d);
                if (m == 2) a1 += __shfl_xor_sync(0xFFFFFFFFU, a1, d);
            }
            if (sl == 0) {
                s_out[0][local_r] = __float2bfloat16_rn(a0 * ad);
                if (m == 2) s_out[1][local_r] = __float2bfloat16_rn(a1 * ad);
            }
        }
        __syncthreads();
        if (tid < 16) {
            const int col_base = blk * 128 + tid * 8;
            const int entry0 = entries[row0];
            *reinterpret_cast<uint4*>(outputs + static_cast<std::size_t>(entry0) * kH + col_base) =
                reinterpret_cast<const uint4*>(s_out[0])[tid];
            if (m == 2) {
                const int entry1 = entries[row0 + 1];
                *reinterpret_cast<uint4*>(outputs + static_cast<std::size_t>(entry1) * kH + col_base) =
                    reinterpret_cast<const uint4*>(s_out[1])[tid];
            }
        }
        __syncthreads();
    }
#else
    (void)h_bf16; (void)dn_q; (void)dn_s; (void)scales; (void)entries;
    (void)tile_expert; (void)tile_start; (void)tile_count; (void)total_tiles; (void)outputs;
#endif
}

// ============================================================================
// PART A1: Native sm_103a tcgen05 NVFP4 (E2M1 x E2M1 + UE4M3 per-16) MoE!
// ============================================================================

__global__ void __launch_bounds__(256) gather_quant_x_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const std::int32_t* __restrict__ entries,
    const std::int32_t* __restrict__ offsets,
    int experts, int top_k, int shared_first, int total_p,
    std::uint8_t* __restrict__ out_q,
    std::uint8_t* __restrict__ out_sf,
    float* __restrict__ out_rscale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200
    const int p = static_cast<int>(blockIdx.x);
    const int active_p = offsets[experts];
    if (p >= total_p || p >= active_p) return;

    const int col = entry_col_fast(entries[p], top_k, shared_first);
    const __nv_bfloat16* x_row = x + static_cast<std::size_t>(col) * kH;

    const int tid  = static_cast<int>(threadIdx.x); // 256 threads * 8 elems = 2048!
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint4 v = reinterpret_cast<const uint4*>(x_row)[tid];
    const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&v);
    float vals[8];
    float local_amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(pb[i]);
        vals[2 * i]     = f.x;
        vals[2 * i + 1] = f.y;
        local_amax = fmaxf(local_amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    // Group-of-16 amax (pair tid with tid^1!)
    const float g_amax = fmaxf(local_amax, __shfl_xor_sync(0xFFFFFFFFU, local_amax, 1));

    // Row-wide amax for overflow-proof row_scale (>= 1.0f)
    float w_amax = g_amax;
    #pragma unroll
    for (int d = 2; d < 32; d <<= 1) {
        w_amax = fmaxf(w_amax, __shfl_xor_sync(0xFFFFFFFFU, w_amax, d));
    }
    __shared__ float warp_max[8];
    if (lane == 0) warp_max[warp] = w_amax;
    __syncthreads();
    float row_amax = warp_max[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) row_amax = fmaxf(row_amax, warp_max[w]);
    const float rscale = fmaxf(1.0f, row_amax * (1.0f / (6.0f * 256.0f)));
    if (tid == 0) out_rscale[p] = rscale;

    const float s_raw = (g_amax / rscale) * (1.0f / 6.0f);
    const std::uint8_t s_byte = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(s_raw, __NV_SATFINITE, __NV_E4M3));
    const float s_q = e4m3_scale_safe(s_byte);
    const float inv = (s_q > 0.0f) ? (1.0f / (s_q * rscale)) : 0.0f;

    if ((tid & 1) == 0) {
        out_sf[static_cast<std::size_t>(p) * (kH / 16) + (tid >> 1)] = s_byte;
    }

    const std::uint8_t b0 = pack_e2m1x2_f32(vals[0] * inv, vals[1] * inv);
    const std::uint8_t b1 = pack_e2m1x2_f32(vals[2] * inv, vals[3] * inv);
    const std::uint8_t b2 = pack_e2m1x2_f32(vals[4] * inv, vals[5] * inv);
    const std::uint8_t b3 = pack_e2m1x2_f32(vals[6] * inv, vals[7] * inv);
    const std::uint32_t word = static_cast<std::uint32_t>(b0) |
                               (static_cast<std::uint32_t>(b1) << 8) |
                               (static_cast<std::uint32_t>(b2) << 16) |
                               (static_cast<std::uint32_t>(b3) << 24);
    reinterpret_cast<std::uint32_t*>(out_q + static_cast<std::size_t>(p) * (kH / 2))[tid] = word;
#else
    (void)x; (void)entries; (void)offsets; (void)experts; (void)top_k;
    (void)shared_first; (void)total_p; (void)out_q; (void)out_sf; (void)out_rscale;
#endif
}

template <bool IsGateUp>
__global__ void __launch_bounds__(256, 1) qwen4_tcg5_nvfp4_grouped_kernel(
    const __grid_constant__ CUtensorMap tmapA,
    const CUtensorMap* __restrict__ tmapsB,
    const std::uint8_t* __restrict__ sfa_all,
    const std::uint8_t* __restrict__ sfb_all,
    const offloaded_moe::ExpertScales* __restrict__ scales,
    const float* __restrict__ x_rscale,
    const std::int32_t* __restrict__ tile_expert,
    const std::int32_t* __restrict__ tile_start,
    const std::int32_t* __restrict__ tile_count,
    const std::int32_t* __restrict__ total_tiles,
    const std::int32_t* __restrict__ entries,
    std::uint8_t* __restrict__ out_h_q,
    std::uint8_t* __restrict__ out_h_sf,
    __nv_bfloat16* __restrict__ out_bf16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200
    constexpr int N_dim = IsGateUp ? kGU : kH;
    constexpr int K_dim = IsGateUp ? kH  : kI;
    constexpr int num_k = K_dim / 256; // 8 for gate_up, 2 for down!
    constexpr int k16   = K_dim / 16;  // 128 for gate_up, 32 for down
    constexpr int kNumNTiles = N_dim / kTcgN; // 4 for gate_up, 8 for down

    const int n_tiles_total = total_tiles[0];
    const int total_work = n_tiles_total * kNumNTiles;
    if (static_cast<int>(blockIdx.x) >= total_work) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;

    extern __shared__ __align__(128) std::uint8_t sm[];
    auto stage_A   = [&](int s) -> std::uint8_t* { return sm + s * kTcg4StageBytes; };
    auto stage_B   = [&](int s) -> std::uint8_t* { return sm + s * kTcg4StageBytes + kTcgABytes; };
    auto stage_SFA = [&](int s) -> std::uint8_t* { return sm + s * kTcg4StageBytes + kTcgABytes + kTcgBBytes; };
    auto stage_SFB = [&](int s) -> std::uint8_t* { return sm + s * kTcg4StageBytes + kTcgABytes + kTcgBBytes + kTcg4SfaBytes; };

    auto* mbar_area   = reinterpret_cast<std::uint64_t*>(sm + kTcg4Stages * kTcg4StageBytes);
    auto* tma_mb      = mbar_area;
    auto* mma_mb      = mbar_area + kTcg4Stages;
    auto* tmem_base_s = reinterpret_cast<std::uint32_t*>(mbar_area + 2 * kTcg4Stages);

    if (warp == 0) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;\n"
                     :: "r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(tmem_base_s))));
    }
    __syncthreads();

    const std::uint32_t tb        = *tmem_base_s;
    const std::uint32_t tsfa_base = tb + 256; // 4 x 16 = 64 cols [256..319]
    const std::uint32_t tsfb_base = tb + 320; // 4 x 32 = 128 cols [320..447]

    for (int wid = static_cast<int>(blockIdx.x); wid < total_work; wid += static_cast<int>(gridDim.x)) {
    const int tile_idx = wid / kNumNTiles;
    const int n_tile   = wid - tile_idx * kNumNTiles;
    const int m_valid  = tile_count[tile_idx];
    if (m_valid <= 0) continue;

    const int e    = tile_expert[tile_idx];
    const int row0 = tile_start[tile_idx];
    const int n0   = n_tile * kTcgN;
    const CUtensorMap* tmapB = tmapsB + e;

    if (tid == 0) {
        for (int s = 0; s < kTcg4Stages; ++s) {
            tcg5_mbar_init(&tma_mb[s], 1);
            tcg5_mbar_init(&mma_mb[s], 1);
        }
    }
    __syncthreads();

    auto issue_tma = [&](int k_step, int s) {
        if (tid == 0) {
            tcg5_mbar_arrive_tx(&tma_mb[s], kTcgABytes + kTcgBBytes);
            tcg5_tma_2d(stage_A(s), &tmapA, &tma_mb[s], k_step * 128, row0);
            tcg5_tma_2d(stage_B(s), tmapB,  &tma_mb[s], k_step * 128, n0);
        }
    };

    auto load_scales = [&](int k_step, int s) {
        std::uint8_t* sSFA = stage_SFA(s);
        std::uint8_t* sSFB = stage_SFB(s);
        if (tid < 128) {
            const uint4 v = *reinterpret_cast<const uint4*>(
                sfa_all + static_cast<std::size_t>(row0 + tid) * k16 + k_step * 16);
            const int dp = tid & 31, grp = tid >> 5;
            const int off = dp * 16 + grp * 4;
            *reinterpret_cast<std::uint32_t*>(sSFA + 0 * 512 + off) = v.x;
            *reinterpret_cast<std::uint32_t*>(sSFA + 1 * 512 + off) = v.y;
            *reinterpret_cast<std::uint32_t*>(sSFA + 2 * 512 + off) = v.z;
            *reinterpret_cast<std::uint32_t*>(sSFA + 3 * 512 + off) = v.w;
        }
        {
            const uint4 v = *reinterpret_cast<const uint4*>(
                sfb_all + static_cast<std::size_t>(e * N_dim + n0 + tid) * k16 + k_step * 16);
            const int blk = tid >> 7, r = tid & 127;
            const int dp = r & 31, grp = r >> 5;
            const int off = blk * 512 + dp * 16 + grp * 4;
            *reinterpret_cast<std::uint32_t*>(sSFB + 0 * 1024 + off) = v.x;
            *reinterpret_cast<std::uint32_t*>(sSFB + 1 * 1024 + off) = v.y;
            *reinterpret_cast<std::uint32_t*>(sSFB + 2 * 1024 + off) = v.z;
            *reinterpret_cast<std::uint32_t*>(sSFB + 3 * 1024 + off) = v.w;
        }
    };

    auto issue_mma = [&](int k_step, int s) {
        if (tid != 0) return;
        std::uint8_t* sA   = stage_A(s);
        std::uint8_t* sB   = stage_B(s);
        std::uint8_t* sSFA = stage_SFA(s);
        std::uint8_t* sSFB = stage_SFB(s);
        const std::uint32_t tsfa = tsfa_base + s * 16;
        const std::uint32_t tsfb = tsfb_base + s * 32;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n"
                         :: "r"(tsfa + g * 4), "l"(tcg5_smem_desc(static_cast<std::uint32_t>(__cvta_generic_to_shared(sSFA + g * 512)), 16, 128, 0)));
            asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n"
                         :: "r"(tsfb + g * 8), "l"(tcg5_smem_desc(static_cast<std::uint32_t>(__cvta_generic_to_shared(sSFB + g * 1024)), 16, 128, 0)));
            asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n"
                         :: "r"(tsfb + g * 8 + 4), "l"(tcg5_smem_desc(static_cast<std::uint32_t>(__cvta_generic_to_shared(sSFB + g * 1024 + 512)), 16, 128, 0)));
        }
        const std::uint32_t id = tcg5_idesc_nvfp4(256);
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const std::uint64_t dA = tcg5_smem_desc(
                static_cast<std::uint32_t>(__cvta_generic_to_shared(sA + g * 32)), 16, 1024, 2);
            const std::uint64_t dB = tcg5_smem_desc(
                static_cast<std::uint32_t>(__cvta_generic_to_shared(sB + g * 32)), 16, 1024, 2);
            const int en = (k_step == 0 && g == 0) ? 0 : 1;
            asm volatile(
                "{\n"
                ".reg .pred p;\n"
                "setp.ne.s32 p, %5, 0;\n"
                "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X "
                "[%0], %1, %2, %3, [%4], [%6], p;\n"
                "}\n"
                :: "r"(tb), "l"(dA), "l"(dB), "r"(id), "r"(tsfa + g * 4), "r"(en), "r"(tsfb + g * 8));
        }
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                     :: "r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(&mma_mb[s]))));
    };

    std::uint32_t tma_ph[kTcg4Stages] = {};
    std::uint32_t mma_ph[kTcg4Stages] = {};

    for (int k = 0; k < 3 && k < num_k; ++k) {
        issue_tma(k, k & 3);
        load_scales(k, k & 3);
    }

    for (int k = 0; k < num_k; ++k) {
        const int s = k & 3;
        tcg5_mbar_wait(&tma_mb[s], tma_ph[s]);
        tma_ph[s] ^= 1U;
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();
        issue_mma(k, s);

        const int next_tma = k + 3;
        if (next_tma < num_k) {
            const int ns = next_tma & 3;
            if (next_tma >= 4) {
                tcg5_mbar_wait(&mma_mb[ns], mma_ph[ns]);
                mma_ph[ns] ^= 1U;
                __syncthreads();
            }
            issue_tma(next_tma, ns);
            load_scales(next_tma, ns);
        }
    }
    tcg5_mbar_wait(&mma_mb[(num_k - 1) % kTcg4Stages], mma_ph[(num_k - 1) % kTcg4Stages]);
    __syncthreads();

    const auto sc = scales[e];
    if constexpr (IsGateUp) {
        // 128 rows x 256 interleaved (gate,up) -> 128 rows x 128 intermediates NVFP4 (64B + 8B scale per row)
        std::uint8_t* smC = sm;        // 128 * 64 = 8192 B
        std::uint8_t* smS = sm + 8192; // 128 * 8  = 1024 B
        if (tid < 128) {
            const float rs = (tid < m_valid) ? x_rscale[row0 + tid] : 1.0f;
            const float ag = sc.alpha_gate * rs;
            const float au = sc.alpha_up   * rs;
            #pragma unroll
            for (int blk = 0; blk < 8; ++blk) { // 8 groups of 16 intermediates (32 raw cols each)
                float a[32];
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
                    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n"
                    : "=f"(a[0]), "=f"(a[1]), "=f"(a[2]), "=f"(a[3]), "=f"(a[4]), "=f"(a[5]), "=f"(a[6]), "=f"(a[7]),
                      "=f"(a[8]), "=f"(a[9]), "=f"(a[10]), "=f"(a[11]), "=f"(a[12]), "=f"(a[13]), "=f"(a[14]), "=f"(a[15]),
                      "=f"(a[16]), "=f"(a[17]), "=f"(a[18]), "=f"(a[19]), "=f"(a[20]), "=f"(a[21]), "=f"(a[22]), "=f"(a[23]),
                      "=f"(a[24]), "=f"(a[25]), "=f"(a[26]), "=f"(a[27]), "=f"(a[28]), "=f"(a[29]), "=f"(a[30]), "=f"(a[31])
                    : "r"(tb + blk * 32));
                asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
                if (tid < m_valid) {
                    float h[16];
                    float amax = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        const float g = a[2 * j] * ag;
                        const float u = a[2 * j + 1] * au;
                        const float v = (g / (1.0f + __expf(-g))) * u;
                        h[j] = v;
                        amax = fmaxf(amax, fabsf(v));
                    }
                    const float s_raw = (amax * (1.0f / kHGlobalScale)) * (1.0f / 6.0f);
                    const std::uint8_t sb = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(s_raw, __NV_SATFINITE, __NV_E4M3));
                    smS[tid * 8 + blk] = sb;
                    const float sq = e4m3_scale_safe(sb);
                    const float inv = (sq > 0.0f) ? (1.0f / (sq * kHGlobalScale)) : 0.0f;

                    std::uint8_t* dst = smC + tid * 64 + blk * 8;
                    const std::uint32_t w0 =
                        static_cast<std::uint32_t>(pack_e2m1x2_f32(h[0] * inv, h[1] * inv)) |
                        (static_cast<std::uint32_t>(pack_e2m1x2_f32(h[2] * inv, h[3] * inv)) << 8) |
                        (static_cast<std::uint32_t>(pack_e2m1x2_f32(h[4] * inv, h[5] * inv)) << 16) |
                        (static_cast<std::uint32_t>(pack_e2m1x2_f32(h[6] * inv, h[7] * inv)) << 24);
                    const std::uint32_t w1 =
                        static_cast<std::uint32_t>(pack_e2m1x2_f32(h[8] * inv, h[9] * inv)) |
                        (static_cast<std::uint32_t>(pack_e2m1x2_f32(h[10] * inv, h[11] * inv)) << 8) |
                        (static_cast<std::uint32_t>(pack_e2m1x2_f32(h[12] * inv, h[13] * inv)) << 16) |
                        (static_cast<std::uint32_t>(pack_e2m1x2_f32(h[14] * inv, h[15] * inv)) << 24);
                    *reinterpret_cast<uint2*>(dst) = make_uint2(w0, w1);
                }
            }
        }
        __syncthreads();
        const int i0_bytes = n_tile * 64; // 0, 64, 128, 192
        const int s0_bytes = n_tile * 8;  // 0, 8, 16, 24
        std::uint8_t* c_out = out_h_q  + static_cast<std::size_t>(row0) * (kI / 2) + i0_bytes;
        std::uint8_t* s_out = out_h_sf + static_cast<std::size_t>(row0) * (kI / 16) + s0_bytes;
        // 4 uint4 (64 B) per row -> 256 threads = 64 rows/step!
        const int c16 = tid & 3;
        const int r0  = tid >> 2;
        for (int r = r0; r < m_valid; r += 64) {
            *reinterpret_cast<uint4*>(c_out + static_cast<std::size_t>(r) * (kI / 2) + c16 * 16) =
                *reinterpret_cast<const uint4*>(smC + r * 64 + c16 * 16);
        }
        if (tid < m_valid) {
            *reinterpret_cast<uint2*>(s_out + static_cast<std::size_t>(tid) * (kI / 16)) =
                *reinterpret_cast<const uint2*>(smS + tid * 8);
        }
    } else {
        const float ad = sc.alpha_down * kHGlobalScale;
        __nv_bfloat16* smC = reinterpret_cast<__nv_bfloat16*>(sm); // 128 * 256 * 2 = 65536 B
        if (tid < 128) {
            #pragma unroll
            for (int c0 = 0; c0 < 256; c0 += 32) {
                float acc[32];
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
                    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n"
                    : "=f"(acc[0]), "=f"(acc[1]), "=f"(acc[2]), "=f"(acc[3]), "=f"(acc[4]), "=f"(acc[5]), "=f"(acc[6]), "=f"(acc[7]),
                      "=f"(acc[8]), "=f"(acc[9]), "=f"(acc[10]), "=f"(acc[11]), "=f"(acc[12]), "=f"(acc[13]), "=f"(acc[14]), "=f"(acc[15]),
                      "=f"(acc[16]), "=f"(acc[17]), "=f"(acc[18]), "=f"(acc[19]), "=f"(acc[20]), "=f"(acc[21]), "=f"(acc[22]), "=f"(acc[23]),
                      "=f"(acc[24]), "=f"(acc[25]), "=f"(acc[26]), "=f"(acc[27]), "=f"(acc[28]), "=f"(acc[29]), "=f"(acc[30]), "=f"(acc[31])
                    : "r"(tb + c0));
                asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
                if (tid < m_valid) {
                    __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(smC + tid * 256 + c0);
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        dst[i] = __float22bfloat162_rn(make_float2(acc[2 * i] * ad, acc[2 * i + 1] * ad));
                    }
                }
            }
        }
        __syncthreads();
        const int c8 = tid & 31;
        const int r0 = tid >> 5;
        for (int r = r0; r < m_valid; r += 8) {
            const int entry = entries[row0 + r];
            *reinterpret_cast<uint4*>(out_bf16 + static_cast<std::size_t>(entry) * kH + n0 + c8 * 8) =
                *reinterpret_cast<const uint4*>(smC + r * 256 + c8 * 8);
        }
    }
    __syncthreads();
    } // end persistent wid loop

    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;\n" :: "r"(tb));
    }
#else
    (void)tmapA; (void)tmapsB; (void)sfa_all; (void)sfb_all; (void)scales; (void)x_rscale;
    (void)tile_expert; (void)tile_start; (void)tile_count; (void)total_tiles;
    (void)entries; (void)out_h_q; (void)out_h_sf; (void)out_bf16;
#endif
}

template <bool IsGateUp>
__global__ void __launch_bounds__(256, 2) qwen4_tcg5_nvfp4_n128_2cta_kernel(
    const __grid_constant__ CUtensorMap tmapA,
    const CUtensorMap* __restrict__ tmapsB,
    const std::uint8_t* __restrict__ sfa_all,
    const std::uint8_t* __restrict__ sfb_all,
    const offloaded_moe::ExpertScales* __restrict__ scales,
    const float* __restrict__ x_rscale,
    const std::int32_t* __restrict__ tile_expert,
    const std::int32_t* __restrict__ tile_start,
    const std::int32_t* __restrict__ tile_count,
    const std::int32_t* __restrict__ total_tiles,
    const std::int32_t* __restrict__ entries,
    std::uint8_t* __restrict__ out_h_q,
    std::uint8_t* __restrict__ out_h_sf,
    __nv_bfloat16* __restrict__ out_bf16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= total_tiles[0]) return;
    const int m_valid = tile_count[tile_idx];
    if (m_valid <= 0) return;

    constexpr int N_dim = IsGateUp ? kGU : kH;
    constexpr int K_dim = IsGateUp ? kH  : kI;
    constexpr int num_k = K_dim / 256;
    constexpr int k16   = K_dim / 16;

    const int e      = tile_expert[tile_idx];
    const int row0   = tile_start[tile_idx];
    const int n_tile = static_cast<int>(blockIdx.x);
    const int n0     = n_tile * kTcgN128;
    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;

    extern __shared__ __align__(128) std::uint8_t sm[];
    auto stage_A   = [&](int s) -> std::uint8_t* { return sm + s * kTcg4N128StageBytes; };
    auto stage_B   = [&](int s) -> std::uint8_t* { return sm + s * kTcg4N128StageBytes + kTcgABytes; };
    auto stage_SFA = [&](int s) -> std::uint8_t* { return sm + s * kTcg4N128StageBytes + kTcgABytes + kTcgB128Bytes; };
    auto stage_SFB = [&](int s) -> std::uint8_t* { return sm + s * kTcg4N128StageBytes + kTcgABytes + kTcgB128Bytes + kTcg4SfaBytes; };

    auto* mbar_area   = reinterpret_cast<std::uint64_t*>(sm + kTcg4N128Stages * kTcg4N128StageBytes);
    auto* tma_mb      = mbar_area;
    auto* mma_mb      = mbar_area + kTcg4N128Stages;
    auto* tmem_base_s = reinterpret_cast<std::uint32_t*>(mbar_area + 2 * kTcg4N128Stages);

    if (tid == 0) {
        for (int s = 0; s < kTcg4N128Stages; ++s) {
            tcg5_mbar_init(&tma_mb[s], 1);
            tcg5_mbar_init(&mma_mb[s], 1);
        }
    }
    if (warp == 0) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 256;\n"
                     :: "r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(tmem_base_s))));
    }
    __syncthreads();

    const std::uint32_t tb        = *tmem_base_s;
    const std::uint32_t tsfa_base = tb + 128;
    const std::uint32_t tsfb_base = tb + 160;
    const CUtensorMap* tmapB      = tmapsB + e;

    auto issue_tma = [&](int k_step, int s) {
        if (tid == 0) {
            tcg5_mbar_arrive_tx(&tma_mb[s], kTcgABytes + kTcgB128Bytes);
            tcg5_tma_2d(stage_A(s), &tmapA, &tma_mb[s], k_step * 128, row0);
            tcg5_tma_2d(stage_B(s), tmapB,  &tma_mb[s], k_step * 128, n0);
        }
    };

    auto load_scales = [&](int k_step, int s) {
        std::uint8_t* sSFA = stage_SFA(s);
        std::uint8_t* sSFB = stage_SFB(s);
        if (tid < 128) {
            const uint4 va = *reinterpret_cast<const uint4*>(
                sfa_all + static_cast<std::size_t>(row0 + tid) * k16 + k_step * 16);
            const int dp = tid & 31, grp = tid >> 5;
            const int off = dp * 16 + grp * 4;
            *reinterpret_cast<std::uint32_t*>(sSFA + 0 * 512 + off) = va.x;
            *reinterpret_cast<std::uint32_t*>(sSFA + 1 * 512 + off) = va.y;
            *reinterpret_cast<std::uint32_t*>(sSFA + 2 * 512 + off) = va.z;
            *reinterpret_cast<std::uint32_t*>(sSFA + 3 * 512 + off) = va.w;
        } else {
            const int r = tid - 128;
            const uint4 vb = *reinterpret_cast<const uint4*>(
                sfb_all + static_cast<std::size_t>(e * N_dim + n0 + r) * k16 + k_step * 16);
            const int dp = r & 31, grp = r >> 5;
            const int off = dp * 16 + grp * 4;
            *reinterpret_cast<std::uint32_t*>(sSFB + 0 * 512 + off) = vb.x;
            *reinterpret_cast<std::uint32_t*>(sSFB + 1 * 512 + off) = vb.y;
            *reinterpret_cast<std::uint32_t*>(sSFB + 2 * 512 + off) = vb.z;
            *reinterpret_cast<std::uint32_t*>(sSFB + 3 * 512 + off) = vb.w;
        }
    };

    auto issue_mma = [&](int k_step, int s) {
        if (tid != 0) return;
        std::uint8_t* sA   = stage_A(s);
        std::uint8_t* sB   = stage_B(s);
        std::uint8_t* sSFA = stage_SFA(s);
        std::uint8_t* sSFB = stage_SFB(s);
        const std::uint32_t tsfa_s = tsfa_base + s * 16;
        const std::uint32_t tsfb_s = tsfb_base + s * 16;
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const std::uint64_t da = tcg5_smem_desc(
                static_cast<std::uint32_t>(__cvta_generic_to_shared(sSFA + kk * 512)), 16, 128, 0);
            asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n" :: "r"(tsfa_s + kk * 4), "l"(da));
            const std::uint64_t db = tcg5_smem_desc(
                static_cast<std::uint32_t>(__cvta_generic_to_shared(sSFB + kk * 512)), 16, 128, 0);
            asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n" :: "r"(tsfb_s + kk * 4), "l"(db));
        }
        const std::uint32_t idesc = tcg5_idesc_nvfp4(128);
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const std::uint64_t dA = tcg5_smem_desc(
                static_cast<std::uint32_t>(__cvta_generic_to_shared(sA + kk * 32)), 16, 1024, 2);
            const std::uint64_t dB = tcg5_smem_desc(
                static_cast<std::uint32_t>(__cvta_generic_to_shared(sB + kk * 32)), 16, 1024, 2);
            const int accum = (k_step == 0 && kk == 0) ? 0 : 1;
            asm volatile(
                "{\n.reg .pred p;\nsetp.ne.s32 p, %6, 0;\n"
                "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X "
                "[%0], %1, %2, %3, [%4], [%5], p;\n}\n"
                :: "r"(tb), "l"(dA), "l"(dB), "r"(idesc),
                   "r"(tsfa_s + kk * 4), "r"(tsfb_s + kk * 4), "r"(accum));
        }
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                     :: "r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(&mma_mb[s]))));
    };

    int tma_phase[kTcg4N128Stages] = {};
    int mma_phase[kTcg4N128Stages] = {};
    const int kPre = (num_k < kTcg4N128Stages) ? num_k : kTcg4N128Stages;
    for (int k = 0; k < kPre; ++k) {
        issue_tma(k, k);
        load_scales(k, k);
    }
    for (int k = 0; k < num_k; ++k) {
        const int s = k % kTcg4N128Stages;
        if (tid == 0) {
            tcg5_mbar_wait(&tma_mb[s], tma_phase[s]);
            tma_phase[s] ^= 1;
        }
        __syncthreads();
        issue_mma(k, s);
        if (k + kPre < num_k) {
            const int kn = k + kPre;
            const int sn = kn % kTcg4N128Stages;
            if (tid == 0) {
                tcg5_mbar_wait(&mma_mb[sn], mma_phase[sn]);
                mma_phase[sn] ^= 1;
            }
            __syncthreads();
            issue_tma(kn, sn);
            load_scales(kn, sn);
        }
    }
    const int last_s = (num_k - 1) % kTcg4N128Stages;
    if (tid == 0) tcg5_mbar_wait(&mma_mb[last_s], mma_phase[last_s]);
    __syncthreads();

    const offloaded_moe::ExpertScales sc = scales[e];
    if constexpr (IsGateUp) {
        std::uint8_t* smC = sm;
        std::uint8_t* smS = sm + 4096;
        if (tid < 128) {
            const float rs = (tid < m_valid) ? x_rscale[row0 + tid] : 1.0f;
            const float ag = sc.alpha_gate * rs;
            const float au = sc.alpha_up   * rs;
            #pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                float a[32];
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
                    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n"
                    : "=f"(a[0]), "=f"(a[1]), "=f"(a[2]), "=f"(a[3]), "=f"(a[4]), "=f"(a[5]), "=f"(a[6]), "=f"(a[7]),
                      "=f"(a[8]), "=f"(a[9]), "=f"(a[10]), "=f"(a[11]), "=f"(a[12]), "=f"(a[13]), "=f"(a[14]), "=f"(a[15]),
                      "=f"(a[16]), "=f"(a[17]), "=f"(a[18]), "=f"(a[19]), "=f"(a[20]), "=f"(a[21]), "=f"(a[22]), "=f"(a[23]),
                      "=f"(a[24]), "=f"(a[25]), "=f"(a[26]), "=f"(a[27]), "=f"(a[28]), "=f"(a[29]), "=f"(a[30]), "=f"(a[31])
                    : "r"(tb + blk * 32));
                asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
                if (tid < m_valid) {
                    float h[16];
                    float amax = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        const float g = a[2 * j] * ag;
                        const float u = a[2 * j + 1] * au;
                        const float v = (g / (1.0f + __expf(-g))) * u;
                        h[j] = v;
                        amax = fmaxf(amax, fabsf(v));
                    }
                    const float s_raw = (amax * (1.0f / kHGlobalScale)) * (1.0f / 6.0f);
                    const std::uint8_t sb = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(s_raw, __NV_SATFINITE, __NV_E4M3));
                    smS[tid * 4 + blk] = sb;
                    const float sq = e4m3_scale_safe(sb);
                    const float inv = (sq > 0.0f) ? (1.0f / (sq * kHGlobalScale)) : 0.0f;
                    std::uint8_t* dst = smC + tid * 32 + blk * 8;
                    const std::uint32_t w0 =
                        static_cast<std::uint32_t>(pack_e2m1x2_f32(h[0] * inv, h[1] * inv)) |
                        (static_cast<std::uint32_t>(pack_e2m1x2_f32(h[2] * inv, h[3] * inv)) << 8) |
                        (static_cast<std::uint32_t>(pack_e2m1x2_f32(h[4] * inv, h[5] * inv)) << 16) |
                        (static_cast<std::uint32_t>(pack_e2m1x2_f32(h[6] * inv, h[7] * inv)) << 24);
                    const std::uint32_t w1 =
                        static_cast<std::uint32_t>(pack_e2m1x2_f32(h[8] * inv, h[9] * inv)) |
                        (static_cast<std::uint32_t>(pack_e2m1x2_f32(h[10] * inv, h[11] * inv)) << 8) |
                        (static_cast<std::uint32_t>(pack_e2m1x2_f32(h[12] * inv, h[13] * inv)) << 16) |
                        (static_cast<std::uint32_t>(pack_e2m1x2_f32(h[14] * inv, h[15] * inv)) << 24);
                    *reinterpret_cast<uint2*>(dst) = make_uint2(w0, w1);
                }
            }
        }
        __syncthreads();
        const int i0_bytes = n_tile * 32;
        const int s0_bytes = n_tile * 4;
        std::uint8_t* c_out = out_h_q  + static_cast<std::size_t>(row0) * (kI / 2) + i0_bytes;
        std::uint8_t* s_out = out_h_sf + static_cast<std::size_t>(row0) * (kI / 16) + s0_bytes;
        const int c16 = tid & 1;
        const int r0  = tid >> 1;
        if (r0 < m_valid) {
            *reinterpret_cast<uint4*>(c_out + static_cast<std::size_t>(r0) * (kI / 2) + c16 * 16) =
                *reinterpret_cast<const uint4*>(smC + r0 * 32 + c16 * 16);
        }
        if (tid < m_valid) {
            *reinterpret_cast<std::uint32_t*>(s_out + static_cast<std::size_t>(tid) * (kI / 16)) =
                *reinterpret_cast<const std::uint32_t*>(smS + tid * 4);
        }
    } else {
        const float ad = sc.alpha_down * kHGlobalScale;
        __nv_bfloat16* smC = reinterpret_cast<__nv_bfloat16*>(sm);
        if (tid < 128) {
            #pragma unroll
            for (int c0 = 0; c0 < 128; c0 += 32) {
                float acc[32];
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
                    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n"
                    : "=f"(acc[0]), "=f"(acc[1]), "=f"(acc[2]), "=f"(acc[3]), "=f"(acc[4]), "=f"(acc[5]), "=f"(acc[6]), "=f"(acc[7]),
                      "=f"(acc[8]), "=f"(acc[9]), "=f"(acc[10]), "=f"(acc[11]), "=f"(acc[12]), "=f"(acc[13]), "=f"(acc[14]), "=f"(acc[15]),
                      "=f"(acc[16]), "=f"(acc[17]), "=f"(acc[18]), "=f"(acc[19]), "=f"(acc[20]), "=f"(acc[21]), "=f"(acc[22]), "=f"(acc[23]),
                      "=f"(acc[24]), "=f"(acc[25]), "=f"(acc[26]), "=f"(acc[27]), "=f"(acc[28]), "=f"(acc[29]), "=f"(acc[30]), "=f"(acc[31])
                    : "r"(tb + c0));
                asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
                if (tid < m_valid) {
                    __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(smC + tid * 128 + c0);
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        dst[i] = __float22bfloat162_rn(make_float2(acc[2 * i] * ad, acc[2 * i + 1] * ad));
                    }
                }
            }
        }
        __syncthreads();
        const int c8 = tid & 15;
        const int r0 = tid >> 4;
        for (int r = r0; r < m_valid; r += 16) {
            const int entry = entries[row0 + r];
            *reinterpret_cast<uint4*>(out_bf16 + static_cast<std::size_t>(entry) * kH + n0 + c8 * 8) =
                *reinterpret_cast<const uint4*>(smC + r * 128 + c8 * 8);
        }
    }

    __syncthreads();
    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 256;\n" :: "r"(tb));
    }
#else
    (void)tmapA; (void)tmapsB; (void)sfa_all; (void)sfb_all; (void)scales; (void)x_rscale;
    (void)tile_expert; (void)tile_start; (void)tile_count; (void)total_tiles;
    (void)entries; (void)out_h_q; (void)out_h_sf; (void)out_bf16;
#endif
}

// ============================================================================
// PART A2: Native sm_103a tcgen05 MXFP8 Grouped MoE (INFERNIX_B300_MOE_MODE=mxfp8)
// ============================================================================

__global__ void __launch_bounds__(256) gather_quant_x_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const std::int32_t* __restrict__ entries,
    const std::int32_t* __restrict__ offsets,
    int experts, int top_k, int shared_first, int total_p,
    std::uint8_t* __restrict__ out_fp8,
    std::uint8_t* __restrict__ out_sf) {
    const int p = static_cast<int>(blockIdx.x);
    const int active_p = offsets[experts];
    if (p >= total_p || p >= active_p) return;
    const int col = entry_col_fast(entries[p], top_k, shared_first);
    const __nv_bfloat16* x_row = x + static_cast<std::size_t>(col) * kH;
    std::uint8_t* c_row        = out_fp8 + static_cast<std::size_t>(p) * kH;
    std::uint8_t* s_row        = out_sf + static_cast<std::size_t>(p) * (kH / 32);

    const int tid      = static_cast<int>(threadIdx.x);
    const int g        = tid >> 2;
    const int sub_lane = tid & 3;
    const int col0     = g * 32 + sub_lane * 8;

    const uint4 v = *reinterpret_cast<const uint4*>(x_row + col0);
    const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&v);
    float vals[8];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(pb[i]);
        vals[2 * i]     = f.x;
        vals[2 * i + 1] = f.y;
        amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 2));

    float inv_s = 1.0f;
    const std::uint8_t ue = ue8m0_from_amax(amax, inv_s);
    if (sub_lane == 0) s_row[g] = ue;

    std::uint32_t w0, w1;
    {
        __nv_fp8_e4m3 q0(vals[0] * inv_s), q1(vals[1] * inv_s), q2(vals[2] * inv_s), q3(vals[3] * inv_s);
        w0 = static_cast<std::uint32_t>(*reinterpret_cast<std::uint8_t*>(&q0)) |
             (static_cast<std::uint32_t>(*reinterpret_cast<std::uint8_t*>(&q1)) << 8) |
             (static_cast<std::uint32_t>(*reinterpret_cast<std::uint8_t*>(&q2)) << 16) |
             (static_cast<std::uint32_t>(*reinterpret_cast<std::uint8_t*>(&q3)) << 24);
    }
    {
        __nv_fp8_e4m3 q4(vals[4] * inv_s), q5(vals[5] * inv_s), q6(vals[6] * inv_s), q7(vals[7] * inv_s);
        w1 = static_cast<std::uint32_t>(*reinterpret_cast<std::uint8_t*>(&q4)) |
             (static_cast<std::uint32_t>(*reinterpret_cast<std::uint8_t*>(&q5)) << 8) |
             (static_cast<std::uint32_t>(*reinterpret_cast<std::uint8_t*>(&q6)) << 16) |
             (static_cast<std::uint32_t>(*reinterpret_cast<std::uint8_t*>(&q7)) << 24);
    }
    *reinterpret_cast<uint2*>(c_row + col0) = make_uint2(w0, w1);
}

template <bool IsGateUp>
__global__ void __launch_bounds__(256, 1) qwen4_tcg5_mxfp8_grouped_kernel(
    const __grid_constant__ CUtensorMap tmapA,
    const CUtensorMap* __restrict__ tmapsB,
    const std::uint8_t* __restrict__ sfa_all,
    const std::uint8_t* __restrict__ sfb_all,
    const std::int32_t* __restrict__ tile_expert,
    const std::int32_t* __restrict__ tile_start,
    const std::int32_t* __restrict__ tile_count,
    const std::int32_t* __restrict__ total_tiles,
    const std::int32_t* __restrict__ entries,
    std::uint8_t* __restrict__ out_h_fp8,
    std::uint8_t* __restrict__ out_h_sf,
    __nv_bfloat16* __restrict__ out_bf16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= total_tiles[0]) return;
    const int m_valid = tile_count[tile_idx];
    if (m_valid <= 0) return;

    constexpr int N_dim = IsGateUp ? kGU : kH;
    constexpr int K_dim = IsGateUp ? kH  : kI;
    constexpr int num_k = K_dim / kTcgK;
    constexpr int k32   = K_dim / 32;

    const int e    = tile_expert[tile_idx];
    const int row0 = tile_start[tile_idx];
    const int n0   = static_cast<int>(blockIdx.x) * kTcgN;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;

    extern __shared__ __align__(128) std::uint8_t sm[];
    auto stage_A   = [&](int s) -> std::uint8_t* { return sm + s * kTcgStageBytes; };
    auto stage_B   = [&](int s) -> std::uint8_t* { return sm + s * kTcgStageBytes + kTcgABytes; };
    auto stage_SFA = [&](int s) -> std::uint8_t* { return sm + s * kTcgStageBytes + kTcgABytes + kTcgBBytes; };
    auto stage_SFB = [&](int s) -> std::uint8_t* { return sm + s * kTcgStageBytes + kTcgABytes + kTcgBBytes + kTcgSfaBytes; };

    auto* mbar_area  = reinterpret_cast<std::uint64_t*>(sm + kTcgStages * kTcgStageBytes);
    auto* tma_mb     = mbar_area;
    auto* mma_mb     = mbar_area + kTcgStages;
    auto* tmem_base_s = reinterpret_cast<std::uint32_t*>(mbar_area + 2 * kTcgStages);

    if (tid == 0) {
        for (int s = 0; s < kTcgStages; ++s) {
            tcg5_mbar_init(&tma_mb[s], 1);
            tcg5_mbar_init(&mma_mb[s], 1);
        }
    }
    if (warp == 0) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;\n"
                     :: "r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(tmem_base_s))));
    }
    __syncthreads();

    const std::uint32_t tb   = *tmem_base_s;
    const std::uint32_t tsfa = tb + 256;
    const std::uint32_t tsfb = tb + 260;
    const CUtensorMap* tmapB = tmapsB + e;

    auto issue_tma = [&](int k_step, int s) {
        if (tid == 0) {
            tcg5_mbar_arrive_tx(&tma_mb[s], kTcgABytes + kTcgBBytes);
            tcg5_tma_2d(stage_A(s), &tmapA, &tma_mb[s], k_step * kTcgK, row0);
            tcg5_tma_2d(stage_B(s), tmapB,  &tma_mb[s], k_step * kTcgK, n0);
        }
    };

    auto load_scales = [&](int k_step, int s) {
        std::uint8_t* sSFA = stage_SFA(s);
        std::uint8_t* sSFB = stage_SFB(s);
        if (tid < 128) {
            const int dp = tid & 31, grp = tid >> 5;
            *reinterpret_cast<std::uint32_t*>(sSFA + dp * 16 + grp * 4) =
                *reinterpret_cast<const std::uint32_t*>(sfa_all + static_cast<std::size_t>(row0 + tid) * k32 + k_step * 4);
        }
        {
            const int blk = tid >> 7, r = tid & 127;
            const int dp = r & 31, grp = r >> 5;
            *reinterpret_cast<std::uint32_t*>(sSFB + blk * 512 + dp * 16 + grp * 4) =
                *reinterpret_cast<const std::uint32_t*>(sfb_all + static_cast<std::size_t>(e * N_dim + n0 + tid) * k32 + k_step * 4);
        }
    };

    auto issue_mma = [&](int k_step, int s) {
        if (tid != 0) return;
        std::uint8_t* sA   = stage_A(s);
        std::uint8_t* sB   = stage_B(s);
        std::uint8_t* sSFA = stage_SFA(s);
        std::uint8_t* sSFB = stage_SFB(s);
        asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n"
                     :: "r"(tsfa), "l"(tcg5_smem_desc(static_cast<std::uint32_t>(__cvta_generic_to_shared(sSFA)), 16, 128, 0)));
        asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n"
                     :: "r"(tsfb), "l"(tcg5_smem_desc(static_cast<std::uint32_t>(__cvta_generic_to_shared(sSFB)), 16, 128, 0)));
        asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n"
                     :: "r"(tsfb + 4), "l"(tcg5_smem_desc(static_cast<std::uint32_t>(__cvta_generic_to_shared(sSFB + 512)), 16, 128, 0)));
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const std::uint64_t dA = tcg5_smem_desc(
                static_cast<std::uint32_t>(__cvta_generic_to_shared(sA + g * 32)), 16, 1024, 2);
            const std::uint64_t dB = tcg5_smem_desc(
                static_cast<std::uint32_t>(__cvta_generic_to_shared(sB + g * 32)), 16, 1024, 2);
            const std::uint32_t id = tcg5_idesc_mxfp8(256, g, g);
            const int en = (k_step == 0 && g == 0) ? 0 : 1;
            asm volatile(
                "{\n"
                ".reg .pred p;\n"
                "setp.ne.s32 p, %5, 0;\n"
                "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X "
                "[%0], %1, %2, %3, [%4], [%6], p;\n"
                "}\n"
                :: "r"(tb), "l"(dA), "l"(dB), "r"(id), "r"(tsfa), "r"(en), "r"(tsfb));
        }
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                     :: "r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(&mma_mb[s]))));
    };

    std::uint32_t tma_ph[kTcgStages] = {};
    std::uint32_t mma_ph[kTcgStages] = {};

    for (int k = 0; k < 2 && k < num_k; ++k) {
        issue_tma(k, k % kTcgStages);
        load_scales(k, k % kTcgStages);
    }

    for (int k = 0; k < num_k; ++k) {
        const int s = k % kTcgStages;
        tcg5_mbar_wait(&tma_mb[s], tma_ph[s]);
        tma_ph[s] ^= 1U;
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();
        issue_mma(k, s);

        const int next_tma = k + 2;
        if (next_tma < num_k) {
            const int ns = next_tma % kTcgStages;
            if (next_tma >= kTcgStages) {
                tcg5_mbar_wait(&mma_mb[ns], mma_ph[ns]);
                mma_ph[ns] ^= 1U;
                __syncthreads();
            }
            issue_tma(next_tma, ns);
            load_scales(next_tma, ns);
        }
    }
    tcg5_mbar_wait(&mma_mb[(num_k - 1) % kTcgStages], mma_ph[(num_k - 1) % kTcgStages]);
    __syncthreads();

    if constexpr (IsGateUp) {
        std::uint8_t* smC = sm;
        std::uint8_t* smS = sm + 16384;
        if (tid < 128) {
            #pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                float a0[32], a1[32];
                const int c0 = blk * 64;
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
                    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n"
                    : "=f"(a0[0]), "=f"(a0[1]), "=f"(a0[2]), "=f"(a0[3]), "=f"(a0[4]), "=f"(a0[5]), "=f"(a0[6]), "=f"(a0[7]),
                      "=f"(a0[8]), "=f"(a0[9]), "=f"(a0[10]), "=f"(a0[11]), "=f"(a0[12]), "=f"(a0[13]), "=f"(a0[14]), "=f"(a0[15]),
                      "=f"(a0[16]), "=f"(a0[17]), "=f"(a0[18]), "=f"(a0[19]), "=f"(a0[20]), "=f"(a0[21]), "=f"(a0[22]), "=f"(a0[23]),
                      "=f"(a0[24]), "=f"(a0[25]), "=f"(a0[26]), "=f"(a0[27]), "=f"(a0[28]), "=f"(a0[29]), "=f"(a0[30]), "=f"(a0[31])
                    : "r"(tb + c0));
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
                    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n"
                    : "=f"(a1[0]), "=f"(a1[1]), "=f"(a1[2]), "=f"(a1[3]), "=f"(a1[4]), "=f"(a1[5]), "=f"(a1[6]), "=f"(a1[7]),
                      "=f"(a1[8]), "=f"(a1[9]), "=f"(a1[10]), "=f"(a1[11]), "=f"(a1[12]), "=f"(a1[13]), "=f"(a1[14]), "=f"(a1[15]),
                      "=f"(a1[16]), "=f"(a1[17]), "=f"(a1[18]), "=f"(a1[19]), "=f"(a1[20]), "=f"(a1[21]), "=f"(a1[22]), "=f"(a1[23]),
                      "=f"(a1[24]), "=f"(a1[25]), "=f"(a1[26]), "=f"(a1[27]), "=f"(a1[28]), "=f"(a1[29]), "=f"(a1[30]), "=f"(a1[31])
                    : "r"(tb + c0 + 32));
                asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
                if (tid < m_valid) {
                    float h[32];
                    float amax = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        const float g0 = a0[2 * j], u0 = a0[2 * j + 1];
                        const float v0 = (g0 / (1.0f + __expf(-g0))) * u0;
                        h[j] = v0;
                        amax = fmaxf(amax, fabsf(v0));
                        const float g1 = a1[2 * j], u1 = a1[2 * j + 1];
                        const float v1 = (g1 / (1.0f + __expf(-g1))) * u1;
                        h[16 + j] = v1;
                        amax = fmaxf(amax, fabsf(v1));
                    }
                    float inv_s = 1.0f;
                    smS[tid * 4 + blk] = ue8m0_from_amax(amax, inv_s);
                    std::uint8_t* dst = smC + tid * 128 + blk * 32;
                    #pragma unroll
                    for (int j = 0; j < 32; j += 4) {
                        __nv_fp8_e4m3 q0(h[j + 0] * inv_s), q1(h[j + 1] * inv_s),
                                      q2(h[j + 2] * inv_s), q3(h[j + 3] * inv_s);
                        *reinterpret_cast<std::uint32_t*>(dst + j) =
                            static_cast<std::uint32_t>(*reinterpret_cast<std::uint8_t*>(&q0)) |
                            (static_cast<std::uint32_t>(*reinterpret_cast<std::uint8_t*>(&q1)) << 8) |
                            (static_cast<std::uint32_t>(*reinterpret_cast<std::uint8_t*>(&q2)) << 16) |
                            (static_cast<std::uint32_t>(*reinterpret_cast<std::uint8_t*>(&q3)) << 24);
                    }
                }
            }
        }
        __syncthreads();
        const int i0 = n0 >> 1;
        std::uint8_t* c_out = out_h_fp8 + static_cast<std::size_t>(row0) * kI + i0;
        std::uint8_t* s_out = out_h_sf  + static_cast<std::size_t>(row0) * (kI / 32) + (i0 >> 5);
        const int c16 = tid & 7;
        const int r0  = tid >> 3;
        for (int r = r0; r < m_valid; r += 32) {
            *reinterpret_cast<uint4*>(c_out + static_cast<std::size_t>(r) * kI + c16 * 16) =
                *reinterpret_cast<const uint4*>(smC + r * 128 + c16 * 16);
        }
        if (tid < m_valid) {
            *reinterpret_cast<std::uint32_t*>(s_out + static_cast<std::size_t>(tid) * (kI / 32)) =
                *reinterpret_cast<const std::uint32_t*>(smS + tid * 4);
        }
    } else {
        __nv_bfloat16* smC = reinterpret_cast<__nv_bfloat16*>(sm);
        if (tid < 128) {
            #pragma unroll
            for (int c0 = 0; c0 < 256; c0 += 32) {
                float acc[32];
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
                    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n"
                    : "=f"(acc[0]), "=f"(acc[1]), "=f"(acc[2]), "=f"(acc[3]), "=f"(acc[4]), "=f"(acc[5]), "=f"(acc[6]), "=f"(acc[7]),
                      "=f"(acc[8]), "=f"(acc[9]), "=f"(acc[10]), "=f"(acc[11]), "=f"(acc[12]), "=f"(acc[13]), "=f"(acc[14]), "=f"(acc[15]),
                      "=f"(acc[16]), "=f"(acc[17]), "=f"(acc[18]), "=f"(acc[19]), "=f"(acc[20]), "=f"(acc[21]), "=f"(acc[22]), "=f"(acc[23]),
                      "=f"(acc[24]), "=f"(acc[25]), "=f"(acc[26]), "=f"(acc[27]), "=f"(acc[28]), "=f"(acc[29]), "=f"(acc[30]), "=f"(acc[31])
                    : "r"(tb + c0));
                asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
                if (tid < m_valid) {
                    __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(smC + tid * 256 + c0);
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        dst[i] = __float22bfloat162_rn(make_float2(acc[2 * i], acc[2 * i + 1]));
                    }
                }
            }
        }
        __syncthreads();
        const int c8 = tid & 31;
        const int r0 = tid >> 5;
        for (int r = r0; r < m_valid; r += 8) {
            const int entry = entries[row0 + r];
            *reinterpret_cast<uint4*>(out_bf16 + static_cast<std::size_t>(entry) * kH + n0 + c8 * 8) =
                *reinterpret_cast<const uint4*>(smC + r * 256 + c8 * 8);
        }
    }

    __syncthreads();
    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;\n" :: "r"(tb));
    }
#else
    (void)tmapA; (void)tmapsB; (void)sfa_all; (void)sfb_all;
    (void)tile_expert; (void)tile_start; (void)tile_count; (void)total_tiles;
    (void)entries; (void)out_h_fp8; (void)out_h_sf; (void)out_bf16;
#endif
}

} // namespace

bool qwen4_b300_moe_enabled() noexcept {
    static const bool en = [] {
        const char* s = std::getenv("INFERNIX_B300_MOE");
        if (s != nullptr && std::strcmp(s, "0") == 0) return false;
        return current_device_sm_count() > 64 && !device_has_warp_block_scaled_mma();
    }();
    return en;
}

void qwen4_b300_moe_prewarm_layer(const void* device_records, std::uint64_t record_stride,
                                  const offloaded_moe::ExpertScales* device_scales, std::uint32_t experts,
                                  cudaStream_t stream) {
    if (!qwen4_b300_moe_enabled() || device_records == nullptr || experts == 0 || device_scales == nullptr) {
        return;
    }
    auto& st = Qwen4B300MoeState::get();
    {
        std::lock_guard<std::mutex> lock(st.mu);
        if (st.layers.find(device_records) != st.layers.end()) return;
    }

    const std::size_t gu_q_b = static_cast<std::size_t>(experts) * kGU * (kH / 2);
    const std::size_t gu_s_b = static_cast<std::size_t>(experts) * kGU * (kH / 16);
    const std::size_t dn_q_b = static_cast<std::size_t>(experts) * kH * (kI / 2);
    const std::size_t dn_s_b = static_cast<std::size_t>(experts) * kH * (kI / 16);
    const std::size_t tm_b   = static_cast<std::size_t>(experts) * sizeof(CUtensorMap);
    const std::size_t dec_bytes =
        ((gu_q_b + 255) & ~255ULL) + ((gu_s_b + 255) & ~255ULL) +
        ((dn_q_b + 255) & ~255ULL) + ((dn_s_b + 255) & ~255ULL) +
        4 * ((tm_b + 255) & ~255ULL);

    void* dec_mem = nullptr;
    if (cudaMalloc(&dec_mem, dec_bytes) != cudaSuccess) {
        throw std::runtime_error("qwen4_b300_moe_prewarm_layer: nvfp4 cudaMalloc failed");
    }

    RepackedLayer layer{};
    layer.experts = experts;
    auto* p = static_cast<std::uint8_t*>(dec_mem);
    layer.gu_q = p; p += ((gu_q_b + 255) & ~255ULL);
    layer.gu_s = p; p += ((gu_s_b + 255) & ~255ULL);
    layer.dn_q = p; p += ((dn_q_b + 255) & ~255ULL);
    layer.dn_s = p; p += ((dn_s_b + 255) & ~255ULL);
    layer.tmaps_gu4      = reinterpret_cast<CUtensorMap*>(p); p += ((tm_b + 255) & ~255ULL);
    layer.tmaps_dn4      = reinterpret_cast<CUtensorMap*>(p); p += ((tm_b + 255) & ~255ULL);
    layer.tmaps_gu4_n128 = reinterpret_cast<CUtensorMap*>(p); p += ((tm_b + 255) & ~255ULL);
    layer.tmaps_dn4_n128 = reinterpret_cast<CUtensorMap*>(p);

    const auto* base = static_cast<const std::uint8_t*>(device_records);
    repack_rg16_to_rowmajor_kernel<kGU / 16, kH / 16><<<dim3(experts, kGU / 16), kH / 16, 0, stream>>>(
        base, record_stride, 0, layer.gu_q, layer.gu_s);
    repack_rg16_to_rowmajor_kernel<kH / 16, kI / 16><<<dim3(experts, kH / 16), kI / 16, 0, stream>>>(
        base, record_stride, kGateUpBytesRg16, layer.dn_q, layer.dn_s);
    CUDA_CHECK(cudaGetLastError());

    std::vector<CUtensorMap> h_gu4(experts), h_dn4(experts), h_gu4_128(experts), h_dn4_128(experts);
    for (std::uint32_t e = 0; e < experts; ++e) {
        h_gu4[e]     = make_tma_2d_u8_sw128(layer.gu_q + static_cast<std::size_t>(e) * kGU * (kH / 2),
                                            kH / 2, kGU, 128, kTcgN);
        h_dn4[e]     = make_tma_2d_u8_sw128(layer.dn_q + static_cast<std::size_t>(e) * kH * (kI / 2),
                                            kI / 2, kH, 128, kTcgN);
        h_gu4_128[e] = make_tma_2d_u8_sw128(layer.gu_q + static_cast<std::size_t>(e) * kGU * (kH / 2),
                                            kH / 2, kGU, 128, kTcgN128);
        h_dn4_128[e] = make_tma_2d_u8_sw128(layer.dn_q + static_cast<std::size_t>(e) * kH * (kI / 2),
                                            kI / 2, kH, 128, kTcgN128);
    }
    CUDA_CHECK(cudaMemcpyAsync(layer.tmaps_gu4,      h_gu4.data(),     tm_b, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(layer.tmaps_dn4,      h_dn4.data(),     tm_b, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(layer.tmaps_gu4_n128, h_gu4_128.data(), tm_b, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(layer.tmaps_dn4_n128, h_dn4_128.data(), tm_b, cudaMemcpyHostToDevice, stream));
    layer.has_nvfp4 = true;

    {
        std::lock_guard<std::mutex> lock(st.mu);
        (void)st.ensure_scratch(131072);
    }

    // Only build MXFP8 weight copies if explicitly requested via INFERNIX_B300_MOE_MODE=mxfp8
    if (!b300_moe_use_nvfp4() && b300_moe_prefill_enabled()) {
        std::size_t free_b = 0, total_b = 0;
        const std::size_t gu_f_b = static_cast<std::size_t>(experts) * kGU * kH;
        const std::size_t gu_u_b = static_cast<std::size_t>(experts) * kGU * (kH / 32);
        const std::size_t dn_f_b = static_cast<std::size_t>(experts) * kH * kI;
        const std::size_t dn_u_b = static_cast<std::size_t>(experts) * kH * (kI / 32);
        const std::size_t pre_bytes =
            ((gu_f_b + 255) & ~255ULL) + ((gu_u_b + 255) & ~255ULL) +
            ((dn_f_b + 255) & ~255ULL) + ((dn_u_b + 255) & ~255ULL) +
            2 * ((tm_b + 255) & ~255ULL);
        void* pre_mem = nullptr;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > pre_bytes + (4ULL << 30) &&
            cudaMalloc(&pre_mem, pre_bytes) == cudaSuccess) {
            auto* q = static_cast<std::uint8_t*>(pre_mem);
            layer.gu_fp8   = q; q += ((gu_f_b + 255) & ~255ULL);
            layer.gu_sf    = q; q += ((gu_u_b + 255) & ~255ULL);
            layer.dn_fp8   = q; q += ((dn_f_b + 255) & ~255ULL);
            layer.dn_sf    = q; q += ((dn_u_b + 255) & ~255ULL);
            layer.tmaps_gu = reinterpret_cast<CUtensorMap*>(q); q += ((tm_b + 255) & ~255ULL);
            layer.tmaps_dn = reinterpret_cast<CUtensorMap*>(q);

            convert_rowmajor_nvfp4_to_mxfp8_kernel<kGU, kH, true><<<dim3(experts, kGU), kH / 32, 0, stream>>>(
                layer.gu_q, layer.gu_s, device_scales, layer.gu_fp8, layer.gu_sf);
            convert_rowmajor_nvfp4_to_mxfp8_kernel<kH, kI, false><<<dim3(experts, kH), kI / 32, 0, stream>>>(
                layer.dn_q, layer.dn_s, device_scales, layer.dn_fp8, layer.dn_sf);
            CUDA_CHECK(cudaGetLastError());

            std::vector<CUtensorMap> h_gu(experts), h_dn(experts);
            for (std::uint32_t e = 0; e < experts; ++e) {
                h_gu[e] = make_tma_2d_u8_sw128(layer.gu_fp8 + static_cast<std::size_t>(e) * kGU * kH,
                                               kH, kGU, kTcgK, kTcgN);
                h_dn[e] = make_tma_2d_u8_sw128(layer.dn_fp8 + static_cast<std::size_t>(e) * kH * kI,
                                               kI, kH, kTcgK, kTcgN);
            }
            CUDA_CHECK(cudaMemcpyAsync(layer.tmaps_gu, h_gu.data(), tm_b, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(layer.tmaps_dn, h_dn.data(), tm_b, cudaMemcpyHostToDevice, stream));
            layer.has_mxfp8 = true;
        }
    }

    std::lock_guard<std::mutex> lock(st.mu);
    st.layers.emplace(device_records, layer);
}

bool qwen4_b300_moe_try(const Tensor& x, const MoeDispatch& dispatch,
                        const MoeExpertSource& source, int top_k, int max_jobs,
                        std::uint16_t* h_plane, __nv_bfloat16* outputs,
                        cudaStream_t stream) {
    (void)h_plane;
    if (!qwen4_b300_moe_enabled() || !b300_moe_prefill_enabled() ||
        source.host_records == nullptr || max_jobs <= 0 || x.ne[1] <= 0) {
        return false;
    }
    const int T = static_cast<int>(x.ne[1]);
    if (T < b300_moe_tcg5_min_t()) return false;

    RepackedLayer layer{};
    PrefillScratch sc{};
    {
        auto& st = Qwen4B300MoeState::get();
        std::lock_guard<std::mutex> lock(st.mu);
        const auto it = st.layers.find(source.host_records);
        if (it == st.layers.end()) return false;
        layer = it->second;
        sc    = st.scratch;
    }

    const bool use_nvfp4 = b300_moe_use_nvfp4() && layer.has_nvfp4;
    if (!use_nvfp4 && !layer.has_mxfp8) return false;

    const int total_p = T * top_k;
    if (total_p > sc.max_p) {
        auto& st = Qwen4B300MoeState::get();
        std::lock_guard<std::mutex> lock(st.mu);
        if (!st.ensure_scratch(total_p)) return false;
        sc = st.scratch;
    }

    if (use_nvfp4 && T <= b300_moe_decode_max_t()) {
        const int dec_bound = std::min(total_p, ((total_p + 1) >> 1) + static_cast<int>(layer.experts));
        const int dec_tiles = std::min(sc.max_tiles, std::max(1, dec_bound));
        build_decode_tile_plan_kernel<<<1, 256, 0, stream>>>(
            dispatch.offsets, static_cast<int>(layer.experts), dec_tiles,
            sc.tile_expert, sc.tile_start, sc.tile_count, sc.total_tiles);
        auto* h_bf16 = reinterpret_cast<__nv_bfloat16*>(sc.x_buf);
        static const int max_dec_ctas = current_device_sm_count() * 4;
        const unsigned up_ctas = static_cast<unsigned>(std::min(max_dec_ctas, dec_tiles * 8));
        const unsigned dn_ctas = static_cast<unsigned>(std::min(max_dec_ctas, dec_tiles * 16));
        qwen4_b300_decode_up_kernel<<<up_ctas, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), layer.gu_q, layer.gu_s, source.scales,
            dispatch.entries, sc.tile_expert, sc.tile_start, sc.tile_count, sc.total_tiles,
            top_k, dispatch.shared_first, h_bf16);
        qwen4_b300_decode_down_kernel<<<dn_ctas, 256, 0, stream>>>(
            h_bf16, layer.dn_q, layer.dn_s, source.scales,
            dispatch.entries, sc.tile_expert, sc.tile_start, sc.tile_count, sc.total_tiles,
            outputs);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    const int bound_tiles = std::min(total_p, (total_p >> 7) + static_cast<int>(layer.experts));
    const int max_tiles = std::min(sc.max_tiles, std::max(1, bound_tiles));
    build_prefill_tile_plan_kernel<<<1, 256, 0, stream>>>(
        dispatch.offsets, static_cast<int>(layer.experts), max_tiles,
        sc.tile_expert, sc.tile_start, sc.tile_count, sc.total_tiles);

    if (use_nvfp4) {
        static const bool configured4 = [] {
            cudaFuncSetAttribute(qwen4_tcg5_nvfp4_grouped_kernel<true>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(kTcg4SmemBytes));
            cudaFuncSetAttribute(qwen4_tcg5_nvfp4_grouped_kernel<false>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(kTcg4SmemBytes));
            return true;
        }();
        (void)configured4;

        gather_quant_x_nvfp4_kernel<<<static_cast<unsigned>(total_p), 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), dispatch.entries,
            dispatch.offsets, static_cast<int>(layer.experts),
            top_k, dispatch.shared_first, total_p, sc.x_buf, sc.x_sf, sc.x_rscale);

        if (b300_moe_use_n128()) {
            static const bool configured4_128 = [] {
                cudaFuncSetAttribute(qwen4_tcg5_nvfp4_n128_2cta_kernel<true>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(kTcg4N128SmemBytes));
                cudaFuncSetAttribute(qwen4_tcg5_nvfp4_n128_2cta_kernel<false>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(kTcg4N128SmemBytes));
                return true;
            }();
            (void)configured4_128;
            qwen4_tcg5_nvfp4_n128_2cta_kernel<true><<<dim3(kGU / kTcgN128, static_cast<unsigned>(max_tiles)), 256, kTcg4N128SmemBytes, stream>>>(
                sc.tmapA_x4, layer.tmaps_gu4_n128, sc.x_sf, layer.gu_s, source.scales, sc.x_rscale,
                sc.tile_expert, sc.tile_start, sc.tile_count, sc.total_tiles,
                dispatch.entries, sc.h_buf, sc.h_sf, nullptr);
            qwen4_tcg5_nvfp4_n128_2cta_kernel<false><<<dim3(kH / kTcgN128, static_cast<unsigned>(max_tiles)), 256, kTcg4N128SmemBytes, stream>>>(
                sc.tmapA_h4, layer.tmaps_dn4_n128, sc.h_sf, layer.dn_s, source.scales, sc.x_rscale,
                sc.tile_expert, sc.tile_start, sc.tile_count, sc.total_tiles,
                dispatch.entries, nullptr, nullptr, outputs);
        } else {
            static const int sm_count = current_device_sm_count();
            const unsigned grid_gu = static_cast<unsigned>(std::min(sm_count, max_tiles * (kGU / kTcgN)));
            const unsigned grid_dn = static_cast<unsigned>(std::min(sm_count, max_tiles * (kH / kTcgN)));
            qwen4_tcg5_nvfp4_grouped_kernel<true><<<grid_gu, 256, kTcg4SmemBytes, stream>>>(
                sc.tmapA_x4, layer.tmaps_gu4, sc.x_sf, layer.gu_s, source.scales, sc.x_rscale,
                sc.tile_expert, sc.tile_start, sc.tile_count, sc.total_tiles,
                dispatch.entries, sc.h_buf, sc.h_sf, nullptr);
            qwen4_tcg5_nvfp4_grouped_kernel<false><<<grid_dn, 256, kTcg4SmemBytes, stream>>>(
                sc.tmapA_h4, layer.tmaps_dn4, sc.h_sf, layer.dn_s, source.scales, sc.x_rscale,
                sc.tile_expert, sc.tile_start, sc.tile_count, sc.total_tiles,
                dispatch.entries, nullptr, nullptr, outputs);
        }
    } else {
        static const bool configured8 = [] {
            cudaFuncSetAttribute(qwen4_tcg5_mxfp8_grouped_kernel<true>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(kTcgSmemBytes));
            cudaFuncSetAttribute(qwen4_tcg5_mxfp8_grouped_kernel<false>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(kTcgSmemBytes));
            return true;
        }();
        (void)configured8;

        gather_quant_x_mxfp8_kernel<<<static_cast<unsigned>(total_p), 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), dispatch.entries,
            dispatch.offsets, static_cast<int>(layer.experts),
            top_k, dispatch.shared_first, total_p, sc.x_buf, sc.x_sf);

        qwen4_tcg5_mxfp8_grouped_kernel<true><<<dim3(kGU / kTcgN, static_cast<unsigned>(max_tiles)), 256, kTcgSmemBytes, stream>>>(
            sc.tmapA_x, layer.tmaps_gu, sc.x_sf, layer.gu_sf,
            sc.tile_expert, sc.tile_start, sc.tile_count, sc.total_tiles,
            dispatch.entries, sc.h_buf, sc.h_sf, nullptr);
        qwen4_tcg5_mxfp8_grouped_kernel<false><<<dim3(kH / kTcgN, static_cast<unsigned>(max_tiles)), 256, kTcgSmemBytes, stream>>>(
            sc.tmapA_h, layer.tmaps_dn, sc.h_sf, layer.dn_sf,
            sc.tile_expert, sc.tile_start, sc.tile_count, sc.total_tiles,
            dispatch.entries, nullptr, nullptr, outputs);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

} // namespace infernix::ops
