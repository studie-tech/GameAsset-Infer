#pragma once
// Blackwell datacenter (sm_100a/sm_103a) TMA + tcgen05.mma grouped MXFP4 MoE prefill kernels.
// Uses lossless MXFP8 (E4M3 + per-32 UE8M0) activations x native E2M1 + UE8M0 weights via
// tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X with fused UP activation
// (clamped relu2 -> MXFP8) epilogue. Guarded on __CUDA_ARCH__ in [1000, 1200) for sm_121a safety.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace infernix::ops {

namespace mxfp4_tcg5_detail {

constexpr int kTileM     = 128;
constexpr int kTileN     = 256;
constexpr int kTileK     = 128; // 4 x K=32 MXFP4 groups per stage
constexpr int kThreads   = 256;
constexpr int kTmaStages = 3;
constexpr int kMmaStages = 2;

constexpr std::size_t kABytes    = 128 * 128;       // 16384 B (SWIZZLE_128B)
constexpr std::size_t kBRawBytes = 256 * 64;        // 16384 B
constexpr std::size_t kSfbRBytes = 16 * 64;         // 1024 B
constexpr std::size_t kBMmaBytes = 4 * 2 * 256 * 16;// 32768 B
constexpr std::size_t kSfaBytes  = 512;
constexpr std::size_t kSfbBytes  = 1024;
constexpr std::size_t kSmemBytes =
    kTmaStages * (kABytes + kBRawBytes + kSfbRBytes) +
    kMmaStages * (kBMmaBytes + kSfaBytes + kSfbBytes) + 64;

__device__ __forceinline__ float fast_tanhf_tcg5(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ std::uint8_t ue8m0_from_amax_e4m3(float amax, float& inv_scale) {
    if (amax <= 0.0F) {
        inv_scale = 1.0F;
        return 127U;
    }
    const float ratio      = amax * (1.0F / 448.0F);
    const std::uint32_t b  = __float_as_uint(ratio);
    int exp                = static_cast<int>((b >> 23) & 0xFFU) + ((b & 0x7FFFFFU) ? 1 : 0);
    exp                    = exp < 1 ? 1 : (exp > 254 ? 254 : exp);
    inv_scale              = __uint_as_float(static_cast<std::uint32_t>(254 - exp) << 23);
    return static_cast<std::uint8_t>(exp);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200

__device__ __forceinline__ std::uint64_t make_smem_desc(std::uint32_t smem_addr, std::uint32_t lbo,
                                                        std::uint32_t sbo,
                                                        std::uint32_t swizzle = 0) {
    std::uint64_t d = 0;
    d |= static_cast<std::uint64_t>((smem_addr >> 4) & 0x3FFFU);
    d |= static_cast<std::uint64_t>((lbo >> 4) & 0x3FFFU) << 16;
    d |= static_cast<std::uint64_t>((sbo >> 4) & 0x3FFFU) << 32;
    d |= static_cast<std::uint64_t>(1U) << 46;
    d |= static_cast<std::uint64_t>(swizzle & 0x7U) << 61;
    return d;
}

__device__ __forceinline__ std::uint32_t make_idesc(int n_dim, int a_fmt, int b_fmt, int sfa_id,
                                                    int sfb_id) {
    std::uint32_t idesc = 0;
    idesc |= static_cast<std::uint32_t>(sfb_id & 3) << 4;
    idesc |= static_cast<std::uint32_t>(a_fmt & 7) << 7;
    idesc |= static_cast<std::uint32_t>(b_fmt & 7) << 10;
    idesc |= static_cast<std::uint32_t>((n_dim >> 3) & 0x3F) << 17;
    idesc |= static_cast<std::uint32_t>(1U) << 23;
    idesc |= static_cast<std::uint32_t>((128 >> 4) & 0x1F) << 24;
    idesc |= static_cast<std::uint32_t>(sfa_id & 3) << 29;
    return idesc;
}

__device__ __forceinline__ void mbar_init(std::uint64_t* m, std::uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                 :: "r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(m))), "r"(count));
}

__device__ __forceinline__ void mbar_arrive_tx(std::uint64_t* m, std::uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(m))), "r"(bytes));
}

__device__ __forceinline__ void mbar_wait(std::uint64_t* m, std::uint32_t phase) {
    const std::uint32_t a = static_cast<std::uint32_t>(__cvta_generic_to_shared(m));
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "L_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        "@!p bra L_%=;\n"
        "}\n" :: "r"(a), "r"(phase));
}

__device__ __forceinline__ void tma_load_2d(void* smem, const CUtensorMap* tmap,
                                            std::uint64_t* mbar, int c0, int c1) {
    const std::uint32_t s = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem));
    const std::uint32_t m = static_cast<std::uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%3, %4}], [%2];\n"
        :: "r"(s), "l"(tmap), "r"(m), "r"(c0), "r"(c1) : "memory");
}

#endif

} // namespace mxfp4_tcg5_detail

// Coalesced BF16 -> MXFP8 (E4M3 + UE8M0 per 32 elems) gather-quantization for sorted MoE tokens.
// Grid: dim3(total), Block: 256 threads (4 threads per 32-element group -> 16B coalesced loads).
__global__ void __launch_bounds__(256)
mxfp4_moe_quant_gather_mxfp8_kernel(const __nv_bfloat16* __restrict__ x,
                                    const std::int32_t* __restrict__ sorted_tok,
                                    std::uint8_t* __restrict__ out_codes,
                                    std::uint8_t* __restrict__ out_scales,
                                    std::int32_t k_dim) {
    const std::int32_t s   = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t tok = sorted_tok[s];
    const __nv_bfloat16* x_row = x + static_cast<std::int64_t>(tok) * k_dim;
    std::uint8_t* c_row        = out_codes + static_cast<std::int64_t>(s) * k_dim;
    std::uint8_t* s_row        = out_scales + static_cast<std::int64_t>(s) * (k_dim >> 5);

    const int tid      = static_cast<int>(threadIdx.x);
    const int sub_lane = tid & 3;
    const int groups   = k_dim >> 5;
    for (int g = tid >> 2; g < groups; g += 64) {
        const int col0 = (g << 5) + (sub_lane << 3);
        const uint4 raw = *reinterpret_cast<const uint4*>(x_row + col0);
        const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float vals[8];
        float amax = 0.0F;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(pairs[i]);
            vals[i * 2 + 0] = f.x;
            vals[i * 2 + 1] = f.y;
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
        // Reduce amax across the 4 threads owning this 32-element group
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 2));
        float inv_s = 1.0F;
        const std::uint8_t ue = mxfp4_tcg5_detail::ue8m0_from_amax_e4m3(amax, inv_s);
        if (sub_lane == 0) s_row[g] = ue;

        std::uint32_t w0 = 0, w1 = 0;
        {
            __nv_fp8_e4m3 q0(vals[0] * inv_s), q1(vals[1] * inv_s),
                          q2(vals[2] * inv_s), q3(vals[3] * inv_s);
            w0 = static_cast<std::uint32_t>(*reinterpret_cast<std::uint8_t*>(&q0)) |
                 (static_cast<std::uint32_t>(*reinterpret_cast<std::uint8_t*>(&q1)) << 8) |
                 (static_cast<std::uint32_t>(*reinterpret_cast<std::uint8_t*>(&q2)) << 16) |
                 (static_cast<std::uint32_t>(*reinterpret_cast<std::uint8_t*>(&q3)) << 24);
        }
        {
            __nv_fp8_e4m3 q4(vals[4] * inv_s), q5(vals[5] * inv_s),
                          q6(vals[6] * inv_s), q7(vals[7] * inv_s);
            w1 = static_cast<std::uint32_t>(*reinterpret_cast<std::uint8_t*>(&q4)) |
                 (static_cast<std::uint32_t>(*reinterpret_cast<std::uint8_t*>(&q5)) << 8) |
                 (static_cast<std::uint32_t>(*reinterpret_cast<std::uint8_t*>(&q6)) << 16) |
                 (static_cast<std::uint32_t>(*reinterpret_cast<std::uint8_t*>(&q7)) << 24);
        }
        *reinterpret_cast<uint2*>(c_row + col0) = make_uint2(w0, w1);
    }
}

// Device-side per-expert CUtensorMap table builder (4 arrays in < 2 us).
__global__ void __launch_bounds__(128)
mxfp4_moe_build_tmaps_kernel(CUtensorMap* __restrict__ out_w1, const CUtensorMap tmpl_w1,
                             CUtensorMap* __restrict__ out_s1, const CUtensorMap tmpl_s1,
                             CUtensorMap* __restrict__ out_w2, const CUtensorMap tmpl_w2,
                             CUtensorMap* __restrict__ out_s2, const CUtensorMap tmpl_s2,
                             const std::uint64_t* __restrict__ table, std::int32_t experts) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200
    const int e = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (e >= experts) return;
    out_w1[e] = tmpl_w1;
    out_s1[e] = tmpl_s1;
    out_w2[e] = tmpl_w2;
    out_s2[e] = tmpl_s2;
    asm volatile("tensormap.replace.tile.global_address.global.b1024.b64 [%0], %1;\n"
                 :: "l"(&out_w1[e]), "l"(reinterpret_cast<void*>(table[e * 4 + 0])) : "memory");
    asm volatile("tensormap.replace.tile.global_address.global.b1024.b64 [%0], %1;\n"
                 :: "l"(&out_s1[e]), "l"(reinterpret_cast<void*>(table[e * 4 + 1])) : "memory");
    asm volatile("tensormap.replace.tile.global_address.global.b1024.b64 [%0], %1;\n"
                 :: "l"(&out_w2[e]), "l"(reinterpret_cast<void*>(table[e * 4 + 2])) : "memory");
    asm volatile("tensormap.replace.tile.global_address.global.b1024.b64 [%0], %1;\n"
                 :: "l"(&out_s2[e]), "l"(reinterpret_cast<void*>(table[e * 4 + 3])) : "memory");
#else
    (void)out_w1; (void)tmpl_w1; (void)out_s1; (void)tmpl_s1;
    (void)out_w2; (void)tmpl_w2; (void)out_s2; (void)tmpl_s2;
    (void)table; (void)experts;
#endif
}

// Pure TMA + tcgen05 grouped MXFP4 MoE GEMM (kTileM=128, kTileN=256, kTileK=128).
// kIsUp == true:  fuses BF16-rounded clamped_relu2 + MXFP8 quantization into out_codes/out_scales.
// kIsUp == false: writes coalesced BF16 output to out_bf16.
template <bool kIsUp>
__global__ void __launch_bounds__(256, 1)
mxfp4_grouped_tcg5_kernel(const __grid_constant__ CUtensorMap tmapA,
                          const CUtensorMap* __restrict__ tmapsB,
                          const CUtensorMap* __restrict__ tmapsSFB,
                          const std::uint8_t* __restrict__ sfa_all,
                          const std::int32_t* __restrict__ tile_expert,
                          const std::int32_t* __restrict__ tile_start,
                          const std::int32_t* __restrict__ tile_count,
                          const std::int32_t* __restrict__ total_tiles,
                          std::uint8_t* __restrict__ out_codes,
                          std::uint8_t* __restrict__ out_scales,
                          __nv_bfloat16* __restrict__ out_bf16,
                          std::int32_t n_dim, std::int32_t k_dim, float clamp_scale,
                          const std::uint64_t* __restrict__ live_mask = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200
    using namespace mxfp4_tcg5_detail;

    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= total_tiles[0]) return;
    const int m_valid = tile_count[tile_idx];
    if (m_valid <= 0) return;

    const int e    = tile_expert[tile_idx];
    const int row0 = tile_start[tile_idx];
    const int n0   = static_cast<int>(blockIdx.x) * kTileN;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;

    if constexpr (kIsUp) {
        if (live_mask != nullptr && (n_dim & 255) == 0) {
            const std::uint64_t* lm =
                live_mask + static_cast<std::int64_t>(e) * (n_dim >> 6) + (n0 >> 6);
            if ((lm[0] | lm[1] | lm[2] | lm[3]) == 0ULL) {
                std::uint8_t* c_out = out_codes + static_cast<std::int64_t>(row0) * n_dim + n0;
                std::uint8_t* s_out =
                    out_scales + static_cast<std::int64_t>(row0) * (n_dim >> 5) + (n0 >> 5);
                const int c16  = tid & 15;
                const int r0   = tid >> 4;
                const uint4 z4 = make_uint4(0U, 0U, 0U, 0U);
                for (int r = r0; r < m_valid; r += 16) {
                    *reinterpret_cast<uint4*>(c_out + static_cast<std::int64_t>(r) * n_dim +
                                              c16 * 16) = z4;
                }
                if (tid < m_valid) {
                    *reinterpret_cast<std::uint64_t*>(
                        s_out + static_cast<std::int64_t>(tid) * (n_dim >> 5)) = 0ULL;
                }
                return;
            }
        }
    }

    const int num_k_full = k_dim >> 7;
    __shared__ std::uint8_t s_active_k[64];
    __shared__ int s_n_active;
    if constexpr (!kIsUp) {
        if (tid == 0) {
            int na = 0;
            if (live_mask != nullptr && num_k_full <= 64 && (k_dim & 127) == 0) {
                const std::uint64_t* lm_e =
                    live_mask + static_cast<std::int64_t>(e) * (k_dim >> 6);
                for (int ks = 0; ks < num_k_full; ++ks) {
                    if ((lm_e[ks * 2] | lm_e[ks * 2 + 1]) != 0ULL) {
                        s_active_k[na++] = static_cast<std::uint8_t>(ks);
                    }
                }
            } else {
                for (int ks = 0; ks < num_k_full; ++ks) {
                    s_active_k[na++] = static_cast<std::uint8_t>(ks);
                }
            }
            s_n_active = na;
        }
        __syncthreads();
        if (s_n_active == 0) {
            __nv_bfloat16* b_out = out_bf16 + static_cast<std::int64_t>(row0) * n_dim + n0;
            const int c8   = tid & 31;
            const int r0   = tid >> 5;
            const uint4 z4 = make_uint4(0U, 0U, 0U, 0U);
            for (int r = r0; r < m_valid; r += 8) {
                *reinterpret_cast<uint4*>(b_out + static_cast<std::int64_t>(r) * n_dim + c8 * 8) =
                    z4;
            }
            return;
        }
    }
    const int num_k = kIsUp ? num_k_full : s_n_active;

    extern __shared__ __align__(128) std::uint8_t sm[];
    std::uint8_t* smA     = sm;
    std::uint8_t* smB_raw = smA + kTmaStages * kABytes;
    std::uint8_t* smSFB_r = smB_raw + kTmaStages * kBRawBytes;
    std::uint8_t* smB_mma = smSFB_r + kTmaStages * kSfbRBytes;
    std::uint8_t* smSFA   = smB_mma + kMmaStages * kBMmaBytes;
    std::uint8_t* smSFB   = smSFA + kMmaStages * kSfaBytes;
    std::uint64_t* tma_mb = reinterpret_cast<std::uint64_t*>(smSFB + kMmaStages * kSfbBytes);
    std::uint64_t* mma_mb = tma_mb + kTmaStages;
    std::uint32_t* tmem_p = reinterpret_cast<std::uint32_t*>(mma_mb + kMmaStages);

    if (warp == 0) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;\n"
                     :: "r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(tmem_p))));
    }
    if (tid < kTmaStages) mbar_init(&tma_mb[tid], 1);
    if (tid < kMmaStages) mbar_init(&mma_mb[tid], 1);
    __syncthreads();
    const std::uint32_t tb   = *tmem_p;
    const std::uint32_t tsfa = tb + 256;
    const std::uint32_t tsfb = tb + 272;

    const CUtensorMap* tmapB_e   = &tmapsB[e];
    const CUtensorMap* tmapSFB_e = &tmapsSFB[e];
    const int k32                = k_dim >> 5;
    const std::uint8_t* sfa_e    = sfa_all + static_cast<std::int64_t>(row0) * k32;

    auto issue_tma = [&](int k_step, int ts) {
        if (tid != 0) return;
        const int k0 = k_step << 7;
        const int g0 = k_step << 2;
        mbar_arrive_tx(&tma_mb[ts],
                       static_cast<std::uint32_t>(kABytes + kBRawBytes + kSfbRBytes));
        tma_load_2d(smA     + ts * kABytes,    &tmapA,    &tma_mb[ts], k0,      row0);
        tma_load_2d(smB_raw + ts * kBRawBytes, tmapB_e,   &tma_mb[ts], k0 >> 1, n0);
        tma_load_2d(smSFB_r + ts * kSfbRBytes, tmapSFB_e, &tma_mb[ts], g0 << 4, n0 >> 4);
    };

    auto unpack_smem = [&](int k_step, int ts, int ms) {
        const std::uint8_t* srcB = smB_raw + ts * kBRawBytes;
        std::uint8_t* dstB       = smB_mma + ms * kBMmaBytes;
        const int g              = tid & 3;
        const int r0             = tid >> 2;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int r   = r0 + ri * 64;
            const uint4 v = *reinterpret_cast<const uint4*>(srcB + r * 64 + g * 16);
            *reinterpret_cast<uint2*>(dstB + ((static_cast<std::size_t>(g) * 2 + 0) * 256 + r) * 16) =
                make_uint2(v.x, v.y);
            *reinterpret_cast<uint2*>(dstB + ((static_cast<std::size_t>(g) * 2 + 1) * 256 + r) * 16) =
                make_uint2(v.z, v.w);
        }
        const int g0        = k_step << 2;
        std::uint8_t* sSFA  = smSFA + ms * kSfaBytes;
        std::uint8_t* sSFB  = smSFB + ms * kSfbBytes;
        if (tid < 128) {
            const std::uint32_t sf =
                (tid < m_valid) ? *reinterpret_cast<const std::uint32_t*>(
                                      sfa_e + static_cast<std::int64_t>(tid) * k32 + g0)
                                : 0U;
            *reinterpret_cast<std::uint32_t*>(sSFA + (tid & 31) * 16 + (tid >> 5) * 4) = sf;
        } else if (tid < 192) {
            const int idx   = tid - 128;
            const int rb    = idx >> 2;
            const int gg    = idx & 3;
            const uint4 v   = *reinterpret_cast<const uint4*>(smSFB_r + ts * kSfbRBytes + rb * 64 + gg * 16);
            const int rbase = rb * 16;
            const int sub   = rbase >> 7;
            const int rl0   = rbase & 127;
            const int w4    = rl0 >> 5;
            const int r32   = rl0 & 31;
            const std::uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const std::uint32_t val = words[w];
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    sSFB[sub * 512 + (r32 + w * 4 + b) * 16 + w4 * 4 + gg] =
                        static_cast<std::uint8_t>(val >> (b * 8));
                }
            }
        }
    };

    auto issue_mma = [&](int k_step, int ts, int ms) {
        if (tid != 0) return;
        std::uint8_t* sA   = smA + ts * kABytes;
        std::uint8_t* sB   = smB_mma + ms * kBMmaBytes;
        std::uint8_t* sSFA = smSFA + ms * kSfaBytes;
        std::uint8_t* sSFB = smSFB + ms * kSfbBytes;
        asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n"
                     :: "r"(tsfa), "l"(make_smem_desc(static_cast<std::uint32_t>(__cvta_generic_to_shared(sSFA)), 16, 128, 0)));
        asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n"
                     :: "r"(tsfb), "l"(make_smem_desc(static_cast<std::uint32_t>(__cvta_generic_to_shared(sSFB)), 16, 128, 0)));
        asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n"
                     :: "r"(tsfb + 4), "l"(make_smem_desc(static_cast<std::uint32_t>(__cvta_generic_to_shared(sSFB + 512)), 16, 128, 0)));
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const std::uint64_t dA = make_smem_desc(
                static_cast<std::uint32_t>(__cvta_generic_to_shared(sA + g * 32)), 16, 1024, 2);
            const std::uint64_t dB = make_smem_desc(
                static_cast<std::uint32_t>(__cvta_generic_to_shared(sB + g * 8192)), 4096, 128, 0);
            const std::uint32_t id = make_idesc(256, 0, 5, g, g);
            const int en           = (k_step == 0 && g == 0) ? 0 : 1;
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
                     :: "r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(&mma_mb[ms]))));
    };

    std::uint32_t tma_ph[kTmaStages] = {};
    std::uint32_t mma_ph[kMmaStages] = {};

    auto k_phys = [&](int k_idx) -> int {
        return kIsUp ? k_idx : static_cast<int>(s_active_k[k_idx]);
    };
    for (int k = 0; k < 2 && k < num_k; ++k) issue_tma(k_phys(k), k % kTmaStages);
    mbar_wait(&tma_mb[0], tma_ph[0]);
    tma_ph[0] ^= 1U;
    unpack_smem(k_phys(0), 0, 0);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();

    for (int k = 0; k < num_k; ++k) {
        const int ts = k % kTmaStages;
        const int ms = k & 1;
        issue_mma(k, ts, ms);
        const int tma_k = k + 2;
        if (tma_k < num_k) {
            if (k >= 1) {
                mbar_wait(&mma_mb[(k - 1) & 1], mma_ph[(k - 1) & 1]);
                mma_ph[(k - 1) & 1] ^= 1U;
                __syncthreads();
            }
            issue_tma(k_phys(tma_k), tma_k % kTmaStages);
        } else if (k >= 1 && k + 1 < num_k) {
            mbar_wait(&mma_mb[(k - 1) & 1], mma_ph[(k - 1) & 1]);
            mma_ph[(k - 1) & 1] ^= 1U;
            __syncthreads();
        }
        const int nxt_k = k + 1;
        if (nxt_k < num_k) {
            const int nts = nxt_k % kTmaStages;
            const int nms = nxt_k & 1;
            mbar_wait(&tma_mb[nts], tma_ph[nts]);
            tma_ph[nts] ^= 1U;
            unpack_smem(k_phys(nxt_k), nts, nms);
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            __syncthreads();
        }
    }
    mbar_wait(&mma_mb[(num_k - 1) & 1], mma_ph[(num_k - 1) & 1]);
    __syncthreads();

    if constexpr (kIsUp) {
        const float inv_clamp = 1.0F / clamp_scale;
        std::uint8_t* smC     = sm;
        std::uint8_t* smS     = sm + 32768;
        if (tid < 128) {
#pragma unroll
            for (int c0 = 0; c0 < 256; c0 += 32) {
                float acc[32];
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
                    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n"
                    : "=f"(acc[0]), "=f"(acc[1]), "=f"(acc[2]), "=f"(acc[3]),
                      "=f"(acc[4]), "=f"(acc[5]), "=f"(acc[6]), "=f"(acc[7]),
                      "=f"(acc[8]), "=f"(acc[9]), "=f"(acc[10]), "=f"(acc[11]),
                      "=f"(acc[12]), "=f"(acc[13]), "=f"(acc[14]), "=f"(acc[15]),
                      "=f"(acc[16]), "=f"(acc[17]), "=f"(acc[18]), "=f"(acc[19]),
                      "=f"(acc[20]), "=f"(acc[21]), "=f"(acc[22]), "=f"(acc[23]),
                      "=f"(acc[24]), "=f"(acc[25]), "=f"(acc[26]), "=f"(acc[27]),
                      "=f"(acc[28]), "=f"(acc[29]), "=f"(acc[30]), "=f"(acc[31])
                    : "r"(tb + c0));
                asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
                if (tid < m_valid) {
                    float amax = 0.0F;
#pragma unroll
                    for (int i = 0; i < 32; ++i) {
                        const float h = __bfloat162float(__float2bfloat16_rn(acc[i]));
                        const float c = clamp_scale * fast_tanhf_tcg5(h * inv_clamp);
                        const float r = c > 0.0F ? c : 0.0F;
                        const float v = r * r;
                        acc[i]        = v;
                        amax          = fmaxf(amax, v);
                    }
                    float inv_s = 1.0F;
                    smS[tid * 8 + (c0 >> 5)] = ue8m0_from_amax_e4m3(amax, inv_s);
                    std::uint8_t* dst        = smC + tid * 256 + c0;
#pragma unroll
                    for (int i = 0; i < 32; i += 4) {
                        __nv_fp8_e4m3 f0(acc[i + 0] * inv_s), f1(acc[i + 1] * inv_s),
                                      f2(acc[i + 2] * inv_s), f3(acc[i + 3] * inv_s);
                        *reinterpret_cast<std::uint32_t*>(dst + i) =
                            static_cast<std::uint32_t>(*reinterpret_cast<std::uint8_t*>(&f0)) |
                            (static_cast<std::uint32_t>(*reinterpret_cast<std::uint8_t*>(&f1)) << 8) |
                            (static_cast<std::uint32_t>(*reinterpret_cast<std::uint8_t*>(&f2)) << 16) |
                            (static_cast<std::uint32_t>(*reinterpret_cast<std::uint8_t*>(&f3)) << 24);
                    }
                }
            }
        }
        __syncthreads();
        std::uint8_t* c_out = out_codes + static_cast<std::int64_t>(row0) * n_dim + n0;
        std::uint8_t* s_out = out_scales + static_cast<std::int64_t>(row0) * (n_dim >> 5) + (n0 >> 5);
        const int c16 = tid & 15;
        const int r0  = tid >> 4;
        for (int r = r0; r < m_valid; r += 16) {
            *reinterpret_cast<uint4*>(c_out + static_cast<std::int64_t>(r) * n_dim + c16 * 16) =
                *reinterpret_cast<const uint4*>(smC + r * 256 + c16 * 16);
        }
        if (tid < m_valid) {
            *reinterpret_cast<std::uint64_t*>(s_out + static_cast<std::int64_t>(tid) * (n_dim >> 5)) =
                *reinterpret_cast<const std::uint64_t*>(smS + tid * 8);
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
                    : "=f"(acc[0]), "=f"(acc[1]), "=f"(acc[2]), "=f"(acc[3]),
                      "=f"(acc[4]), "=f"(acc[5]), "=f"(acc[6]), "=f"(acc[7]),
                      "=f"(acc[8]), "=f"(acc[9]), "=f"(acc[10]), "=f"(acc[11]),
                      "=f"(acc[12]), "=f"(acc[13]), "=f"(acc[14]), "=f"(acc[15]),
                      "=f"(acc[16]), "=f"(acc[17]), "=f"(acc[18]), "=f"(acc[19]),
                      "=f"(acc[20]), "=f"(acc[21]), "=f"(acc[22]), "=f"(acc[23]),
                      "=f"(acc[24]), "=f"(acc[25]), "=f"(acc[26]), "=f"(acc[27]),
                      "=f"(acc[28]), "=f"(acc[29]), "=f"(acc[30]), "=f"(acc[31])
                    : "r"(tb + c0));
                asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
                if (tid < m_valid) {
                    auto p2 = [](float a, float b) -> std::uint32_t {
                        __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
                        return *reinterpret_cast<std::uint32_t*>(&h);
                    };
                    __nv_bfloat16* dst = smC + tid * 256 + c0;
                    *reinterpret_cast<uint4*>(dst + 0) =
                        make_uint4(p2(acc[0], acc[1]), p2(acc[2], acc[3]), p2(acc[4], acc[5]), p2(acc[6], acc[7]));
                    *reinterpret_cast<uint4*>(dst + 8) =
                        make_uint4(p2(acc[8], acc[9]), p2(acc[10], acc[11]), p2(acc[12], acc[13]), p2(acc[14], acc[15]));
                    *reinterpret_cast<uint4*>(dst + 16) =
                        make_uint4(p2(acc[16], acc[17]), p2(acc[18], acc[19]), p2(acc[20], acc[21]), p2(acc[22], acc[23]));
                    *reinterpret_cast<uint4*>(dst + 24) =
                        make_uint4(p2(acc[24], acc[25]), p2(acc[26], acc[27]), p2(acc[28], acc[29]), p2(acc[30], acc[31]));
                }
            }
        }
        __syncthreads();
        __nv_bfloat16* c_out = out_bf16 + static_cast<std::int64_t>(row0) * n_dim + n0;
        const int c8 = tid & 31;
        const int r0 = tid >> 5;
        for (int r = r0; r < m_valid; r += 8) {
            *reinterpret_cast<uint4*>(c_out + static_cast<std::int64_t>(r) * n_dim + c8 * 8) =
                *reinterpret_cast<const uint4*>(smC + r * 256 + c8 * 8);
        }
    }
    __syncthreads();
    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;\n" :: "r"(tb));
    }
#else
    (void)tmapA; (void)tmapsB; (void)tmapsSFB; (void)sfa_all;
    (void)tile_expert; (void)tile_start; (void)tile_count; (void)total_tiles;
    (void)out_codes; (void)out_scales; (void)out_bf16;
    (void)n_dim; (void)k_dim; (void)clamp_scale;
#endif
}

} // namespace infernix::ops
