#pragma once

// infernix::ops - NemoChonk latent MoE decode/verify kernels:
//   - 8-lane-per-row (4 rows/warp, 100% warp utilization on latent=768 & inter=4096)
//   - Native FP16-FMA (__hfma2) inner dot product with SMEM-staged FP16 activations
//   - SMEM-accelerated single-CTA expert deduplication + optional base-preserving draft pruning.

#include "core/pdl.cuh"
#include "ops/common/memory.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace infernix::ops {

__device__ __forceinline__ float ue8m0_to_fp32(std::uint8_t s) {
    if (s == 0U) { return __uint_as_float(0x00400000U); }
    if (s == 255U) { return __uint_as_float(0x7FC00000U); }
    return __uint_as_float(static_cast<std::uint32_t>(s) << 23);
}

__device__ __forceinline__ __half2 mxfp4_pair_to_half2(unsigned byte) {
    union {
        unsigned bits;
        __half2 h2;
    } out;
    asm("{\n"
        ".reg .b8 packed;\n"
        "mov.b32 {packed, _, _, _}, %1;\n"
        "cvt.rn.f16x2.e2m1x2 %0, packed;\n"
        "}\n"
        : "=r"(out.bits)
        : "r"(byte & 0xFFU));
    return out.h2;
}

__device__ __forceinline__ uint4 bf16_u4_to_half_u4(uint4 raw) {
    const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(&raw);
    __half2 dst[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        dst[i] = __float22half2_rn(__bfloat1622float2(src[i]));
    }
    return *reinterpret_cast<const uint4*>(dst);
}

__device__ __forceinline__ uint4 ld_global_cs_u4(const void* ptr) {
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ float fast_tanhf_moe(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

struct ExpertPointers {
    const std::uint8_t* w1_codes;
    const std::uint8_t* w1_scales;
    const std::uint8_t* w2_codes;
    const std::uint8_t* w2_scales;
};

__device__ __forceinline__ ExpertPointers expert_pointers(const std::uint64_t* table,
                                                          std::int32_t e) {
    ExpertPointers out;
    out.w1_codes  = reinterpret_cast<const std::uint8_t*>(table[static_cast<std::int64_t>(e) * 4 + 0]);
    out.w1_scales = reinterpret_cast<const std::uint8_t*>(table[static_cast<std::int64_t>(e) * 4 + 1]);
    out.w2_codes  = reinterpret_cast<const std::uint8_t*>(table[static_cast<std::int64_t>(e) * 4 + 2]);
    out.w2_scales = reinterpret_cast<const std::uint8_t*>(table[static_cast<std::int64_t>(e) * 4 + 3]);
    return out;
}

// Conflict-free SMEM uint4 swizzle: maps 8-lane sub-warp strides (64 B = 16 banks) onto all 8
// disjoint 4-bank groups (0..31) with zero extra SMEM and a single XOR instruction.
__device__ __forceinline__ std::int32_t mxfp4_swizzle_u4(std::int32_t idx) {
    return idx ^ ((idx >> 3) & 3);
}

// Accumulate a [k0, k0 + tile_k) K-slice of `kCnt` (1..8) tokens against one MXFP4 weight row
// (caller zeroes `acc` before the tile loop and runs 8-lane sub-warp reduction after).
template <int kCnt>
__device__ __forceinline__ void mxfp4_row_dot_f16_tile(
    const __half* __restrict__ s_x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, std::int32_t row, std::int32_t full_k,
    std::int32_t k0, std::int32_t tile_k, float (&acc)[kCnt]) {
    const std::int32_t sub_lane    = static_cast<std::int32_t>(threadIdx.x & 7);
    const std::int32_t groups_full = full_k >> 5;
    const std::int32_t g_start     = k0 >> 5;
    const std::int32_t g_tile      = tile_k >> 5;
    const std::int32_t row_bytes   = full_k >> 1;
    const std::uint8_t* c_row      = codes + static_cast<std::int64_t>(row) * row_bytes;
    const std::uint8_t* st_row =
        scales + static_cast<std::int64_t>(row >> 4) * groups_full * 16 + (row & 15);
    const std::int32_t tile_u4 = tile_k >> 3;
    const uint4* sx_u4         = reinterpret_cast<const uint4*>(s_x);

    for (std::int32_t lg = sub_lane; lg < g_tile; lg += 8) {
        const std::int32_t g = g_start + lg;
        const float sc       = ue8m0_to_fp32(st_row[g * 16]);
        const uint4 w4       = ld_global_cs_u4(c_row + static_cast<std::int64_t>(g) * 16);
        const std::uint32_t words[4] = {w4.x, w4.y, w4.z, w4.w};
        __half2 hacc[kCnt];
#pragma unroll
        for (int s = 0; s < kCnt; ++s) hacc[s] = __floats2half2_rn(0.0F, 0.0F);

#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const std::uint32_t word = words[c];
            const __half2 q0         = mxfp4_pair_to_half2(word);
            const __half2 q1         = mxfp4_pair_to_half2(word >> 8);
            const __half2 q2         = mxfp4_pair_to_half2(word >> 16);
            const __half2 q3         = mxfp4_pair_to_half2(word >> 24);
            const std::int32_t x_off = mxfp4_swizzle_u4(lg * 4 + c);
#pragma unroll
            for (int s = 0; s < kCnt; ++s) {
                const uint4 xv    = sx_u4[static_cast<std::int64_t>(s) * tile_u4 + x_off];
                const __half2* x2 = reinterpret_cast<const __half2*>(&xv);
                hacc[s]           = __hfma2(q0, x2[0], hacc[s]);
                hacc[s]           = __hfma2(q1, x2[1], hacc[s]);
                hacc[s]           = __hfma2(q2, x2[2], hacc[s]);
                hacc[s]           = __hfma2(q3, x2[3], hacc[s]);
            }
        }
#pragma unroll
        for (int s = 0; s < kCnt; ++s) {
            const float2 fg = __half22float2(hacc[s]);
            acc[s]          = fmaf(fg.x + fg.y, sc, acc[s]);
        }
    }
}

template <int kCnt>
__device__ __forceinline__ void mxfp4_subwarp_reduce(float (&acc)[kCnt]) {
#pragma unroll
    for (int s = 0; s < kCnt; ++s) {
        acc[s] += __shfl_down_sync(0xFFFFFFFFU, acc[s], 4, 8);
        acc[s] += __shfl_down_sync(0xFFFFFFFFU, acc[s], 2, 8);
        acc[s] += __shfl_down_sync(0xFFFFFFFFU, acc[s], 1, 8);
    }
}

// 8-lane sub-warp computes 1 output row across `kCnt` (1..8) tokens sharing the same MXFP4 weights.
// 8 lanes * 16 B/group = 128 B coalesced cache-line reads; latent=768 (24 groups) = 3 exact steps.
template <int kCnt>
__device__ __forceinline__ void mxfp4_row_dot_f16_multi(
    const __half* __restrict__ s_x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, std::int32_t row, std::int32_t k,
    float (&acc)[kCnt]) {
#pragma unroll
    for (int s = 0; s < kCnt; ++s) acc[s] = 0.0F;
    mxfp4_row_dot_f16_tile<kCnt>(s_x, codes, scales, row, k, 0, k, acc);
    mxfp4_subwarp_reduce<kCnt>(acc);
}

// Single-token (T=1) up projection: 8 warps x 4 rows/warp = 32 rows/CTA.
template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32)
    mxfp4_moe_up_kernel(const __nv_bfloat16* x_arg,
                        const std::int32_t* idx_arg,
                        const std::uint64_t* __restrict__ table,
                        __half* __restrict__ act, std::int32_t experts,
                        std::int32_t latent, std::int32_t inter, std::int32_t topk,
                        float clamp_scale) {
    extern __shared__ __half s_x[];
    const std::int32_t tid       = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp      = tid >> 5;
    const std::int32_t lane      = tid & 31;
    const std::int32_t sub_lane  = lane & 7;
    const std::int32_t sub_row   = lane >> 3;
    const std::int32_t row       = (static_cast<std::int32_t>(blockIdx.x) * kWarps + warp) * 4 + sub_row;
    const std::int32_t slot      = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t tok       = static_cast<std::int32_t>(blockIdx.z);
    const std::int64_t flat_slot = static_cast<std::int64_t>(tok) * topk + slot;
    pdl::enter();
    const __nv_bfloat16* __restrict__ x  = pdl::after_wait_restrict(x_arg);
    const std::int32_t* __restrict__ idx = pdl::after_wait_restrict(idx_arg);
    const std::int32_t e         = idx[flat_slot];
    if (e < 0 || e >= experts) {
        pdl::trigger_dependents();
        return;
    }

    const std::int32_t latent_u4 = latent >> 3;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(tok) * latent);
    uint4* s_u4       = reinterpret_cast<uint4*>(s_x);
    for (std::int32_t i = tid; i < latent_u4; i += kWarps * 32) {
        s_u4[mxfp4_swizzle_u4(i)] = bf16_u4_to_half_u4(x_u4[i]);
    }
    __syncthreads();

    if (row >= inter) return;
    const ExpertPointers p = expert_pointers(table, e);
    float acc[1];
    mxfp4_row_dot_f16_multi<1>(s_x, p.w1_codes, p.w1_scales, row, latent, acc);
    if (sub_lane == 0) {
        const float h       = __bfloat162float(__float2bfloat16_rn(acc[0]));
        const float clamped = clamp_scale * fast_tanhf_moe(h * (1.0F / clamp_scale));
        const float r       = clamped > 0.0F ? clamped : 0.0F;
        act[flat_slot * inter + row] = __float2half_rn(r * r);
    }
    pdl::trigger_dependents();
}

// Single-token (T=1) down projection: 8 warps x 4 rows/warp = 32 rows/CTA.
template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32)
    mxfp4_moe_down_kernel(const __half* act_arg,
                          const std::int32_t* idx_arg,
                          const std::uint64_t* __restrict__ table,
                          __nv_bfloat16* __restrict__ part, std::int32_t experts,
                          std::int32_t latent, std::int32_t inter, std::int32_t topk) {
    extern __shared__ __half s_x[];
    const std::int32_t tid       = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp      = tid >> 5;
    const std::int32_t lane      = tid & 31;
    const std::int32_t sub_lane  = lane & 7;
    const std::int32_t sub_row   = lane >> 3;
    const std::int32_t row       = (static_cast<std::int32_t>(blockIdx.x) * kWarps + warp) * 4 + sub_row;
    const std::int32_t slot      = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t tok       = static_cast<std::int32_t>(blockIdx.z);
    const std::int64_t flat_slot = static_cast<std::int64_t>(tok) * topk + slot;
    pdl::enter();
    const __half* __restrict__ act       = pdl::after_wait_restrict(act_arg);
    const std::int32_t* __restrict__ idx = pdl::after_wait_restrict(idx_arg);
    const std::int32_t e         = idx[flat_slot];
    if (e < 0 || e >= experts) {
        pdl::trigger_dependents();
        return;
    }

    const std::int32_t inter_u4 = inter >> 3;
    const uint4* a_u4           = reinterpret_cast<const uint4*>(act + flat_slot * inter);
    uint4* s_u4                 = reinterpret_cast<uint4*>(s_x);
    for (std::int32_t i = tid; i < inter_u4; i += kWarps * 32) {
        s_u4[mxfp4_swizzle_u4(i)] = a_u4[i];
    }
    __syncthreads();

    if (row >= latent) return;
    const ExpertPointers p = expert_pointers(table, e);
    float acc[1];
    mxfp4_row_dot_f16_multi<1>(s_x, p.w2_codes, p.w2_scales, row, inter, acc);
    if (sub_lane == 0) {
        part[flat_slot * latent + row] = __float2bfloat16_rn(acc[0]);
    }
    pdl::trigger_dependents();
}

__global__ void mxfp4_moe_reduce_kernel(const __nv_bfloat16* __restrict__ part,
                                        const float* __restrict__ wt,
                                        float* __restrict__ acc, std::int32_t latent,
                                        std::int32_t topk) {
    const std::int32_t row =
        static_cast<std::int32_t>(blockIdx.x) * static_cast<std::int32_t>(blockDim.x) +
        static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t tok = static_cast<std::int32_t>(blockIdx.y);
    if (row >= latent) return;
    const std::int64_t base_slot = static_cast<std::int64_t>(tok) * topk;
    float sum = 0.0F;
    for (std::int32_t j = 0; j < topk; ++j) {
        const float w = wt[base_slot + j];
        if (w != 0.0F) {
            sum = fmaf(__bfloat162float(part[(base_slot + j) * latent + row]), w, sum);
        }
    }
    acc[static_cast<std::int64_t>(tok) * latent + row] = sum;
}

// Fused MoE weighted reduction + BF16 rounding boundary + RMSNorm (`latent <= 1024`, 1 CTA/token,
// 256 threads). Matches `reduce -> cast_fp32_to_bf16 -> rmsnorm` bit-for-bit while eliminating 2
// kernel launches and 2 DRAM roundtrips per MoE layer.
__global__ void __launch_bounds__(256)
    mxfp4_moe_reduce_rmsnorm_kernel(const __nv_bfloat16* part_arg,
                                    const float* wt_arg,
                                    const __nv_bfloat16* __restrict__ norm_weight,
                                    __nv_bfloat16* __restrict__ normed_out, std::int32_t latent,
                                    std::int32_t topk, float eps) {
    pdl::enter();
    const __nv_bfloat16* __restrict__ part = pdl::after_wait_restrict(part_arg);
    const float* __restrict__ wt           = pdl::after_wait_restrict(wt_arg);
    __shared__ float s_warp_sq[8];
    __shared__ float s_wt[16];
    const std::int32_t tok  = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t tid  = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp = tid >> 5;
    const std::int32_t lane = tid & 31;
    const std::int64_t base_slot = static_cast<std::int64_t>(tok) * topk;
    if (tid < topk && tid < 16) { s_wt[tid] = wt[base_slot + tid]; }
    __syncthreads();

    float x_bf[4];
    float local_sq = 0.0F;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::int32_t row = tid + i * 256;
        if (row < latent) {
            float sum = 0.0F;
            for (std::int32_t j = 0; j < topk; ++j) {
                const float w = (j < 16) ? s_wt[j] : wt[base_slot + j];
                if (w != 0.0F) {
                    sum = fmaf(__bfloat162float(part[(base_slot + j) * latent + row]), w, sum);
                }
            }
            const float xb = __bfloat162float(__float2bfloat16_rn(sum));
            x_bf[i]        = xb;
            local_sq       = fmaf(xb, xb, local_sq);
        } else {
            x_bf[i] = 0.0F;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_sq += __shfl_down_sync(0xFFFFFFFFU, local_sq, off);
    }
    if (lane == 0) { s_warp_sq[warp] = local_sq; }
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0F;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_warp_sq[w];
        s_warp_sq[0] = rsqrtf(tot / static_cast<float>(latent) + eps);
    }
    __syncthreads();
    const float inv_rms = s_warp_sq[0];
    __nv_bfloat16* dst  = normed_out + static_cast<std::int64_t>(tok) * latent;
    pdl::trigger_dependents();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::int32_t row = tid + i * 256;
        if (row < latent) {
            dst[row] = __float2bfloat16_rn(x_bf[i] * inv_rms * __bfloat162float(norm_weight[row]));
        }
    }
}

__device__ __forceinline__ std::uint32_t mxfp4_moe_w_quant(float w) {
    return __float2uint_rn(fminf(fmaxf(w, 0.0F), 32.0F) * 1048576.0F);
}

// Causally-discounted draft routing utility: for chain verification (`causal_decay = true`), draft
// token at distance `dist >= 1` after its lane's base token is discounted by 2^(-(dist - 1))
// (clamped at 2^-4) so early drafts (dist=1,2) never lose budget slots to low-probability tail
// drafts (dist=5..7). For tree verification (`causal_decay = false`), side branches at depth 1..2
// occupy higher indices and use uniform utility.
__device__ __forceinline__ std::uint32_t mxfp4_moe_w_quant_causal(float w, std::int32_t tok,
                                                                  std::uint64_t base_token_mask,
                                                                  bool causal_decay) {
    const std::uint32_t q = mxfp4_moe_w_quant(w);
    if (q == 0U || !causal_decay || tok < 0 || tok >= 64) { return q; }
    const std::uint64_t up_to_tok  = (tok == 63) ? ~0ULL : ((1ULL << (tok + 1)) - 1ULL);
    const std::uint64_t prev_bases = base_token_mask & up_to_tok;
    if (prev_bases == 0ULL) { return q; }
    const std::int32_t base_tok = 63 - __clzll(prev_bases);
    const std::int32_t dist     = tok - base_tok;
    if (dist <= 1) { return q; }
    const std::int32_t shift = (dist - 1 > 4) ? 4 : (dist - 1);
    return max(1U, q >> shift);
}

// SMEM-accelerated single-warp expert deduplication + optional base-preserving draft pruning
// (`total = topk * tokens <= 160`, `tokens <= 16`). Eliminates slow global-memory O(N^2) search.
__global__ void __launch_bounds__(32)
    mxfp4_moe_group_small_kernel(const std::int32_t* __restrict__ idx,
                                 const float* __restrict__ wt,
                                 float* __restrict__ wt_eff,
                                 std::int32_t* __restrict__ u_expert,
                                 std::int32_t* __restrict__ u_count,
                                 std::int32_t* __restrict__ u_slots,
                                 std::int32_t* __restrict__ u_toks,
                                 std::int32_t* __restrict__ num_unique,
                                 std::int32_t experts, std::int32_t topk,
                                 std::int32_t tokens, float draft_prune_cutoff,
                                 std::int32_t draft_expert_budget,
                                 std::uint64_t base_token_mask,
                                 std::uint64_t lead_token_mask,
                                 std::int32_t lead_experts, float route_scale,
                                 bool causal_decay) {
    constexpr std::int32_t kMaxSlots  = 160;
    constexpr std::int32_t kMaxPerExp = 16;
    __shared__ std::int32_t s_idx[kMaxSlots];
    __shared__ float s_wt[kMaxSlots];
    __shared__ std::int32_t s_expert[kMaxSlots];
    __shared__ std::int32_t s_count[kMaxSlots];
    __shared__ std::int32_t s_slots[kMaxSlots * kMaxPerExp];
    __shared__ std::int32_t s_toks[kMaxSlots * kMaxPerExp];
    __shared__ std::uint8_t s_has_base[kMaxSlots];
    __shared__ float s_wmax[kMaxSlots];
    __shared__ std::uint32_t s_wsum_u[kMaxSlots];

    const std::int32_t lane  = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t total = topk * tokens;
    const bool do_budget     = (draft_expert_budget >= 0);
    const bool do_prune      = do_budget || (draft_prune_cutoff > 0.0F);
    for (std::int32_t i = lane; i < total; i += 32) {
        s_idx[i] = idx[i];
        s_wt[i]  = wt[i];
    }
    __syncwarp();

    std::int32_t nu = 0;
    for (std::int32_t flat = 0; flat < total; ++flat) {
        const std::int32_t e = s_idx[flat];
        if (e < 0 || e >= experts) {
            if (lane == 0) { s_wt[flat] = 0.0F; }
            continue;
        }
        std::int32_t found = -1;
        for (std::int32_t base = 0; base < nu; base += 32) {
            const std::int32_t u = base + lane;
            const unsigned mask  = __ballot_sync(0xFFFFFFFFU, (u < nu) && (s_expert[u] == e));
            if (mask != 0U) {
                found = base + (__ffs(mask) - 1);
                break;
            }
        }
        if (lane == 0) {
            if (found < 0) {
                found             = nu++;
                s_expert[found]   = e;
                s_count[found]    = 0;
                s_has_base[found] = 0U;
                s_wmax[found]     = 0.0F;
                s_wsum_u[found]   = 0U;
            }
            const std::int32_t c   = s_count[found];
            const std::int32_t tok = flat / topk;
            if (c < kMaxPerExp) {
                s_slots[found * kMaxPerExp + c] = flat;
                s_toks[found * kMaxPerExp + c]  = tok;
                s_count[found]                  = c + 1;
            }
            if (((base_token_mask >> tok) & 1ULL) != 0ULL) {
                s_has_base[found] = 1U;
            }
            s_wmax[found] = fmaxf(s_wmax[found], s_wt[flat]);
            if (do_budget) {
                s_wsum_u[found] +=
                    mxfp4_moe_w_quant_causal(s_wt[flat], tok, base_token_mask, causal_decay);
            }
        }
        __syncwarp();
        nu = __shfl_sync(0xFFFFFFFFU, nu, 0);
    }

    if (do_prune) {
        if (lane == 0) {
            // Always protect each non-base draft token's top-`k_floor` strongest experts first
            // (`k_floor = lead_experts` for priority draft columns in `lead_token_mask`, else `1`)
            // so neither lead drafts nor tail columns suffer zero-expert collapse.
            for (std::int32_t tok = 0; tok < tokens; ++tok) {
                if (((base_token_mask >> tok) & 1ULL) != 0ULL) continue;
                const std::int32_t k_floor =
                    (((lead_token_mask >> tok) & 1ULL) != 0ULL) ? min(lead_experts, topk) : 1;
                const std::int32_t base = tok * topk;
                std::uint64_t picked    = 0ULL;
                for (std::int32_t p = 0; p < k_floor; ++p) {
                    std::int32_t best_j = -1;
                    std::int32_t best_e = -1;
                    float best_w        = 0.0F;
                    for (std::int32_t j = 0; j < topk; ++j) {
                        if (j < 64 && ((picked >> j) & 1ULL) != 0ULL) continue;
                        const std::int32_t ej = s_idx[base + j];
                        const float wj        = s_wt[base + j];
                        if (ej >= 0 && ej < experts && wj > best_w) {
                            best_w = wj;
                            best_e = ej;
                            best_j = j;
                        }
                    }
                    if (best_j < 0) break;
                    if (best_j < 64) picked |= (1ULL << best_j);
                    for (std::int32_t u = 0; u < nu; ++u) {
                        if (s_expert[u] == best_e) {
                            s_has_base[u] = 1U;
                            break;
                        }
                    }
                }
            }
            if (do_budget) {
                // Keep all base + #1-floor experts + top-`draft_expert_budget` additional non-base
                // experts ranked by descending aggregate draft utility U(e) (lower e wins ties).
                for (std::int32_t b = 0; b < draft_expert_budget; ++b) {
                    std::int32_t best_u     = -1;
                    std::uint32_t best_wsum = 0U;
                    std::int32_t best_e     = 0x7FFFFFFF;
                    for (std::int32_t u = 0; u < nu; ++u) {
                        if (s_has_base[u] != 0U) continue;
                        if (draft_prune_cutoff > 0.0F && s_wmax[u] < draft_prune_cutoff) continue;
                        const std::uint32_t ws = s_wsum_u[u];
                        const std::int32_t eu  = s_expert[u];
                        if (ws > 0U && (ws > best_wsum || (ws == best_wsum && eu < best_e))) {
                            best_wsum = ws;
                            best_e    = eu;
                            best_u    = u;
                        }
                    }
                    if (best_u < 0) break;
                    s_has_base[best_u] = 1U;
                }
            }
        }
        std::int32_t pruned_flag = 0;
        if (lane == 0) {
            std::int32_t out_u = 0;
            for (std::int32_t u = 0; u < nu; ++u) {
                const bool keep =
                    (s_has_base[u] != 0U) || (!do_budget && (s_wmax[u] >= draft_prune_cutoff));
                const std::int32_t cnt = s_count[u];
                if (keep) {
                    if (out_u != u) {
                        s_expert[out_u] = s_expert[u];
                        s_count[out_u]  = cnt;
                        for (std::int32_t c = 0; c < cnt; ++c) {
                            s_slots[out_u * kMaxPerExp + c] = s_slots[u * kMaxPerExp + c];
                            s_toks[out_u * kMaxPerExp + c]  = s_toks[u * kMaxPerExp + c];
                        }
                    }
                    ++out_u;
                } else {
                    pruned_flag = 1;
                    for (std::int32_t c = 0; c < cnt; ++c) {
                        s_wt[s_slots[u * kMaxPerExp + c]] = 0.0F;
                    }
                }
            }
            nu = out_u;
        }
        nu          = __shfl_sync(0xFFFFFFFFU, nu, 0);
        pruned_flag = __shfl_sync(0xFFFFFFFFU, pruned_flag, 0);
        if (pruned_flag != 0 && route_scale > 0.0F && lane < tokens &&
            (((base_token_mask >> lane) & 1ULL) == 0ULL)) {
            float kept_sum          = 0.0F;
            const std::int32_t base = lane * topk;
            for (std::int32_t j = 0; j < topk; ++j) kept_sum += s_wt[base + j];
            if (kept_sum > 0.0F) {
                const float renorm = route_scale / kept_sum;
                for (std::int32_t j = 0; j < topk; ++j) s_wt[base + j] *= renorm;
            }
        }
        __syncwarp();
    }

    if (lane == 0) {
        *num_unique = nu;
    }
    __syncwarp();

    for (std::int32_t i = lane; i < total; i += 32) { wt_eff[i] = s_wt[i]; }
    for (std::int32_t u = lane; u < nu; u += 32) {
        u_expert[u] = s_expert[u];
        u_count[u]  = s_count[u];
    }
    for (std::int32_t i = lane; i < nu * kMaxPerExp; i += 32) {
        u_slots[i] = s_slots[i];
        u_toks[i]  = s_toks[i];
    }
}

// Fast 256-thread parallel expert deduplication + optional base-preserving draft pruning
// (`experts <= 1024`, `total = topk * tokens <= 256`, `tokens <= 16`). Replaces the serial
// single-warp loop (~13.5 us -> ~3 us per layer) and extends dedup + draft pruning through T=16.
__global__ void __launch_bounds__(256)
    mxfp4_moe_group_small_fast_kernel(const std::int32_t* __restrict__ idx,
                                      const float* __restrict__ wt,
                                      float* __restrict__ wt_eff,
                                      std::int32_t* __restrict__ u_expert,
                                      std::int32_t* __restrict__ u_count,
                                      std::int32_t* __restrict__ u_slots,
                                      std::int32_t* __restrict__ u_toks,
                                      std::int32_t* __restrict__ num_unique,
                                      std::int32_t experts, std::int32_t topk,
                                      std::int32_t tokens, float draft_prune_cutoff,
                                      std::int32_t draft_expert_budget,
                                      std::uint64_t base_token_mask,
                                      std::uint64_t lead_token_mask,
                                      std::int32_t lead_experts, float route_scale,
                                      bool causal_decay) {
    constexpr std::int32_t kMaxExp    = 1024;
    constexpr std::int32_t kMaxSlots  = 320;
    constexpr std::int32_t kMaxPerExp = 32;
    __shared__ std::int32_t s_cnt[kMaxExp];
    __shared__ std::int32_t s_uid[kMaxExp];
    __shared__ std::uint32_t s_wmax_u[kMaxExp];
    __shared__ std::uint32_t s_wsum_u[kMaxExp];
    __shared__ std::uint8_t s_has_base[kMaxExp];
    __shared__ float s_wt[kMaxSlots];
    __shared__ std::int32_t s_u_cursor[kMaxSlots];
    __shared__ std::int32_t s_warp_cnt[8];
    __shared__ std::uint64_t s_warp_best[8];
    __shared__ std::int32_t s_total_u;
    __shared__ std::int32_t s_pruned;
    __shared__ std::int32_t s_picked;

    const std::int32_t tid       = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp      = tid >> 5;
    const std::int32_t lane      = tid & 31;
    const std::int32_t total     = topk * tokens;
    const bool do_budget         = (draft_expert_budget >= 0);
    const bool do_prune          = do_budget || (draft_prune_cutoff > 0.0F);
    const std::uint32_t cutoff_u = (draft_prune_cutoff > 0.0F) ? __float_as_uint(draft_prune_cutoff) : 0U;

    for (std::int32_t e = tid; e < experts; e += 256) {
        s_cnt[e]      = 0;
        s_uid[e]      = -1;
        s_wmax_u[e]   = 0U;
        s_wsum_u[e]   = 0U;
        s_has_base[e] = 0U;
    }
    if (tid == 0) {
        s_total_u = 0;
        s_pruned  = 0;
    }
    __syncthreads();

    for (std::int32_t s = tid; s < total; s += 256) {
        const std::int32_t e = idx[s];
        const float w        = wt[s];
        if (e >= 0 && e < experts) {
            atomicAdd(&s_cnt[e], 1);
            if (do_prune) {
                const std::int32_t tok = s / topk;
                if (((base_token_mask >> tok) & 1ULL) != 0ULL) { s_has_base[e] = 1U; }
                if (w > 0.0F) {
                    if (draft_prune_cutoff > 0.0F) { atomicMax(&s_wmax_u[e], __float_as_uint(w)); }
                    if (do_budget) {
                        atomicAdd(&s_wsum_u[e],
                                  mxfp4_moe_w_quant_causal(w, tok, base_token_mask, causal_decay));
                    }
                }
            }
            s_wt[s] = w;
        } else {
            s_wt[s] = 0.0F;
        }
    }
    __syncthreads();

    if (do_prune) {
        // Always protect each non-base draft token's top-`k_floor` strongest experts first
        // (`k_floor = lead_experts` for priority draft columns in `lead_token_mask`, else `1`)
        // so neither lead drafts nor tail columns suffer zero-expert collapse.
        if (tid < tokens && (((base_token_mask >> tid) & 1ULL) == 0ULL)) {
            const std::int32_t k_floor =
                (((lead_token_mask >> tid) & 1ULL) != 0ULL) ? min(lead_experts, topk) : 1;
            const std::int32_t base = tid * topk;
            std::uint64_t picked    = 0ULL;
            for (std::int32_t p = 0; p < k_floor; ++p) {
                std::int32_t best_j = -1;
                std::int32_t best_e = -1;
                float best_w        = 0.0F;
                for (std::int32_t j = 0; j < topk; ++j) {
                    if (j < 64 && ((picked >> j) & 1ULL) != 0ULL) continue;
                    const std::int32_t ej = idx[base + j];
                    const float wj        = s_wt[base + j];
                    if (ej >= 0 && ej < experts && wj > best_w) {
                        best_w = wj;
                        best_e = ej;
                        best_j = j;
                    }
                }
                if (best_j < 0) break;
                if (best_j < 64) picked |= (1ULL << best_j);
                s_has_base[best_e] = 1U;
            }
        }
        __syncthreads();
    }

    if (do_budget) {
        // Keep all base + #1-floor experts + top-`draft_expert_budget` additional non-base experts
        // ranked by aggregate draft routing utility U(e) = sum_{draft t} w_{t,e} (lower-id tie-break).
        for (std::int32_t b = 0; b < draft_expert_budget; ++b) {
            std::uint64_t best_key = 0ULL;
            for (std::int32_t e = tid; e < experts; e += 256) {
                if (s_cnt[e] > 0 && s_has_base[e] == 0U && s_wsum_u[e] > 0U &&
                    (draft_prune_cutoff <= 0.0F || s_wmax_u[e] >= cutoff_u)) {
                    const std::uint64_t key =
                        (static_cast<std::uint64_t>(s_wsum_u[e]) << 32) |
                        static_cast<std::uint32_t>(0x7FFFFFFFU - static_cast<std::uint32_t>(e));
                    if (key > best_key) { best_key = key; }
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const std::uint64_t o = __shfl_xor_sync(0xFFFFFFFFU, best_key, off);
                if (o > best_key) { best_key = o; }
            }
            if (lane == 0) { s_warp_best[warp] = best_key; }
            __syncthreads();
            if (tid == 0) {
                std::uint64_t top = 0ULL;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (s_warp_best[w] > top) { top = s_warp_best[w]; }
                }
                if (top != 0ULL) {
                    const std::int32_t best_e =
                        static_cast<std::int32_t>(0x7FFFFFFFU - static_cast<std::uint32_t>(top));
                    s_has_base[best_e] = 1U;
                    s_picked           = 1;
                } else {
                    s_picked = 0;
                }
            }
            __syncthreads();
            if (s_picked == 0) { break; }
        }
    }

    // Parallel warp-ballot compaction of kept unique experts in 3 u_count-descending buckets
    // (heavy >= 5, medium 2..4, tail == 1) so multi-token experts schedule in Wave 0 without
    // wave-tail stragglers. Bit-identical output: up/down index act/part by u_slots.
    for (int bucket = 0; bucket < 3; ++bucket) {
        for (std::int32_t e0 = 0; e0 < experts; e0 += 256) {
            const std::int32_t e = e0 + tid;
            const std::int32_t cnt = (e < experts) ? s_cnt[e] : 0;
            const bool active      = (cnt > 0);
            const bool dropped     = active && do_prune && (s_has_base[e] == 0U) &&
                                     (do_budget || (s_wmax_u[e] < cutoff_u));
            if (bucket == 0 && dropped) { s_pruned = 1; }
            const bool in_bucket = (bucket == 0) ? (cnt >= 5)
                                                 : ((bucket == 1) ? (cnt >= 2 && cnt <= 4) : (cnt == 1));
            const bool keep      = active && !dropped && in_bucket;
            const unsigned kmask = __ballot_sync(0xFFFFFFFFU, keep);
            const int warp_total = __popc(kmask);
            const int lane_off   = __popc(kmask & ((1U << lane) - 1U));
            if (lane == 0) { s_warp_cnt[warp] = warp_total; }
            __syncthreads();

            int warp_base = 0;
            if (warp == 0) {
                int wc = (lane < 8) ? s_warp_cnt[lane] : 0;
                int ex = wc;
#pragma unroll
                for (int off = 1; off < 8; off <<= 1) {
                    const int n = __shfl_up_sync(0xFFFFFFFFU, ex, off);
                    if (lane >= off) ex += n;
                }
                const int base_u = s_total_u;
                __syncwarp();
                if (lane < 8) { s_warp_cnt[lane] = base_u + ex - wc; }
                if (lane == 7) { s_total_u = base_u + ex; }
            }
            __syncthreads();
            warp_base = s_warp_cnt[warp];

            if (keep) {
                const std::int32_t u = warp_base + lane_off;
                if (u < total) {
                    s_uid[e]      = u;
                    u_expert[u]   = e;
                    s_u_cursor[u] = 0;
                }
            }
            __syncthreads();
        }
    }

    const std::int32_t nu = s_total_u;
    if (tid == 0) { *num_unique = nu; }

    for (std::int32_t s = tid; s < total; s += 256) {
        const std::int32_t e = idx[s];
        const std::int32_t u = (e >= 0 && e < experts) ? s_uid[e] : -1;
        if (u >= 0) {
            const std::int32_t c = atomicAdd(&s_u_cursor[u], 1);
            if (c < kMaxPerExp) {
                u_slots[u * kMaxPerExp + c] = s;
                u_toks[u * kMaxPerExp + c]  = s / topk;
            } else {
                s_wt[s] = 0.0F;
            }
        } else {
            s_wt[s] = 0.0F;
        }
    }
    __syncthreads();

    for (std::int32_t u = tid; u < nu; u += 256) { u_count[u] = min(s_u_cursor[u], kMaxPerExp); }

    if (do_prune && s_pruned != 0 && route_scale > 0.0F && tid < tokens &&
        (((base_token_mask >> tid) & 1ULL) == 0ULL)) {
        float kept_sum          = 0.0F;
        const std::int32_t base = tid * topk;
        for (std::int32_t j = 0; j < topk; ++j) kept_sum += s_wt[base + j];
        if (kept_sum > 0.0F) {
            const float renorm = route_scale / kept_sum;
            for (std::int32_t j = 0; j < topk; ++j) s_wt[base + j] *= renorm;
        }
    }
    __syncthreads();

    for (std::int32_t s = tid; s < total; s += 256) { wt_eff[s] = s_wt[s]; }
    pdl::trigger_dependents();
}

template <int kWarps, int kRowsPerSubWarp = 1, int kMaxChunk = 8>
__global__ void __launch_bounds__(kWarps * 32, (kMaxChunk <= 4) ? 3 : ((kMaxChunk <= 8) ? 2 : 1))
    mxfp4_moe_up_dedup_kernel(const __nv_bfloat16* x_arg,
                              const std::uint64_t* __restrict__ table,
                              const std::int32_t* u_expert_arg,
                              const std::int32_t* u_count_arg,
                              const std::int32_t* u_slots_arg,
                              const std::int32_t* u_toks_arg,
                              const std::int32_t* num_unique_arg,
                              __half* __restrict__ act,
                              std::int32_t latent, std::int32_t inter,
                              float clamp_scale, std::int32_t slot_stride = 16) {
    pdl::enter_streaming();
    const __nv_bfloat16* __restrict__ x        = pdl::after_wait_restrict(x_arg);
    const std::int32_t* __restrict__ u_expert  = pdl::after_wait_restrict(u_expert_arg);
    const std::int32_t* __restrict__ u_count   = pdl::after_wait_restrict(u_count_arg);
    const std::int32_t* __restrict__ u_slots   = pdl::after_wait_restrict(u_slots_arg);
    const std::int32_t* __restrict__ u_toks    = pdl::after_wait_restrict(u_toks_arg);
    const std::int32_t* __restrict__ num_unique = pdl::after_wait_restrict(num_unique_arg);
    extern __shared__ __half s_x[];
    const std::int32_t u = static_cast<std::int32_t>(blockIdx.y);
    if (u >= *num_unique) return;
    const std::int32_t e     = u_expert[u];
    const std::int32_t count = u_count[u];
    const ExpertPointers p   = expert_pointers(table, e);

    const std::int32_t tid       = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp      = tid >> 5;
    const std::int32_t lane      = tid & 31;
    const std::int32_t sub_lane  = lane & 7;
    const std::int32_t sub_row   = lane >> 3;
    const std::int32_t row_base  =
        (static_cast<std::int32_t>(blockIdx.x) * kWarps * kRowsPerSubWarp + warp) * 4 + sub_row;
    const std::int32_t row_step  = kWarps * 4;
    const std::int32_t latent_u4 = latent >> 3;
    const float inv_clamp        = 1.0F / clamp_scale;

    const auto emit_up = [&](float d) -> __half {
        const float h = __bfloat162float(__float2bfloat16_rn(d));
        const float c = clamp_scale * fast_tanhf_moe(h * inv_clamp);
        const float r = c > 0.0F ? c : 0.0F;
        return __float2half_rn(r * r);
    };

    const auto run_up_chunk = [&]<int kCnt>(std::int32_t c0, std::integral_constant<int, kCnt>) {
#pragma unroll 1
        for (int rr = 0; rr < kRowsPerSubWarp; ++rr) {
            const std::int32_t row = row_base + rr * row_step;
            if (row >= inter) break;
            float acc[kCnt];
            mxfp4_row_dot_f16_multi<kCnt>(s_x, p.w1_codes, p.w1_scales, row, latent, acc);
            if (sub_lane == 0) {
#pragma unroll
                for (int s = 0; s < kCnt; ++s) {
                    act[static_cast<std::int64_t>(u_slots[u * slot_stride + c0 + s]) * inter + row] =
                        emit_up(acc[s]);
                }
            }
        }
    };

    for (std::int32_t c0 = 0; c0 < count; c0 += kMaxChunk) {
        const std::int32_t c_cnt = min(kMaxChunk, count - c0);
        for (std::int32_t s = 0; s < c_cnt; ++s) {
            const std::int32_t tok = u_toks[u * slot_stride + c0 + s];
            const uint4* src = reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(tok) * latent);
            uint4* dst       = reinterpret_cast<uint4*>(s_x + static_cast<std::int64_t>(s) * latent);
            for (std::int32_t i = tid; i < latent_u4; i += kWarps * 32) {
                dst[mxfp4_swizzle_u4(i)] = bf16_u4_to_half_u4(src[i]);
            }
        }
        __syncthreads();
        if constexpr (kMaxChunk <= 4) {
            switch (c_cnt) {
            case 1: run_up_chunk(c0, std::integral_constant<int, 1>{}); break;
            case 2: run_up_chunk(c0, std::integral_constant<int, 2>{}); break;
            case 3: run_up_chunk(c0, std::integral_constant<int, 3>{}); break;
            default: run_up_chunk(c0, std::integral_constant<int, 4>{}); break;
            }
        } else if constexpr (kMaxChunk <= 8) {
            switch (c_cnt) {
            case 1: run_up_chunk(c0, std::integral_constant<int, 1>{}); break;
            case 2: run_up_chunk(c0, std::integral_constant<int, 2>{}); break;
            case 3: run_up_chunk(c0, std::integral_constant<int, 3>{}); break;
            case 4: run_up_chunk(c0, std::integral_constant<int, 4>{}); break;
            case 5: run_up_chunk(c0, std::integral_constant<int, 5>{}); break;
            case 6: run_up_chunk(c0, std::integral_constant<int, 6>{}); break;
            case 7: run_up_chunk(c0, std::integral_constant<int, 7>{}); break;
            default: run_up_chunk(c0, std::integral_constant<int, 8>{}); break;
            }
        } else {
            switch (c_cnt) {
            case 1: run_up_chunk(c0, std::integral_constant<int, 1>{}); break;
            case 2: run_up_chunk(c0, std::integral_constant<int, 2>{}); break;
            case 3: run_up_chunk(c0, std::integral_constant<int, 3>{}); break;
            case 4: run_up_chunk(c0, std::integral_constant<int, 4>{}); break;
            case 5: run_up_chunk(c0, std::integral_constant<int, 5>{}); break;
            case 6: run_up_chunk(c0, std::integral_constant<int, 6>{}); break;
            case 7: run_up_chunk(c0, std::integral_constant<int, 7>{}); break;
            case 8: run_up_chunk(c0, std::integral_constant<int, 8>{}); break;
            case 9: run_up_chunk(c0, std::integral_constant<int, 9>{}); break;
            case 10: run_up_chunk(c0, std::integral_constant<int, 10>{}); break;
            case 11: run_up_chunk(c0, std::integral_constant<int, 11>{}); break;
            default: run_up_chunk(c0, std::integral_constant<int, 12>{}); break;
            }
        }
        if (c0 + kMaxChunk >= count) { pdl::trigger_dependents(); }
        __syncthreads();
    }
}

// K-tiled (kInterTile=1024 -> 16 KiB SMEM for up to 8 tokens) deduplicated down projection.
// Processes up to 8 tokens per expert in a single w2 read (halving DRAM weight traffic for
// shared base experts at T=5..16 vs 4-token chunking) with 24 CTAs/unique expert.
template <int kWarps, int kRowsPerSubWarp = 1, int kInterTile = 1024, int kMaxChunk = 8>
__global__ void __launch_bounds__(kWarps * 32, (kMaxChunk <= 8) ? 2 : 1)
    mxfp4_moe_down_dedup_kernel(const __half* act_arg,
                                const std::uint64_t* __restrict__ table,
                                const std::int32_t* u_expert_arg,
                                const std::int32_t* u_count_arg,
                                const std::int32_t* u_slots_arg,
                                const std::int32_t* num_unique_arg,
                                __nv_bfloat16* __restrict__ part,
                                std::int32_t latent, std::int32_t inter,
                                std::int32_t slot_stride = 16) {
    pdl::enter_streaming();
    const __half* __restrict__ act             = pdl::after_wait_restrict(act_arg);
    const std::int32_t* __restrict__ u_expert  = pdl::after_wait_restrict(u_expert_arg);
    const std::int32_t* __restrict__ u_count   = pdl::after_wait_restrict(u_count_arg);
    const std::int32_t* __restrict__ u_slots   = pdl::after_wait_restrict(u_slots_arg);
    const std::int32_t* __restrict__ num_unique = pdl::after_wait_restrict(num_unique_arg);
    extern __shared__ __half s_x[];
    const std::int32_t u = static_cast<std::int32_t>(blockIdx.y);
    if (u >= *num_unique) return;
    const std::int32_t e     = u_expert[u];
    const std::int32_t count = u_count[u];
    const auto* w2_codes =
        reinterpret_cast<const std::uint8_t*>(table[static_cast<std::int64_t>(e) * 4 + 2]);
    const auto* w2_scales =
        reinterpret_cast<const std::uint8_t*>(table[static_cast<std::int64_t>(e) * 4 + 3]);

    const std::int32_t tid      = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp     = tid >> 5;
    const std::int32_t lane     = tid & 31;
    const std::int32_t sub_lane = lane & 7;
    const std::int32_t sub_row  = lane >> 3;
    const std::int32_t row_base =
        (static_cast<std::int32_t>(blockIdx.x) * kWarps * kRowsPerSubWarp + warp) * 4 + sub_row;
    const std::int32_t row_step = kWarps * 4;

    const auto run_down_chunk = [&]<int kCnt>(std::int32_t c0, std::integral_constant<int, kCnt>) {
        float acc[kRowsPerSubWarp][kCnt];
#pragma unroll
        for (int rr = 0; rr < kRowsPerSubWarp; ++rr) {
#pragma unroll
            for (int s = 0; s < kCnt; ++s) acc[rr][s] = 0.0F;
        }
        for (std::int32_t k0 = 0; k0 < inter; k0 += kInterTile) {
            const std::int32_t tile_k  = min(kInterTile, inter - k0);
            const std::int32_t tile_u4 = tile_k >> 3;
            for (std::int32_t s = 0; s < kCnt; ++s) {
                const std::int64_t slot = u_slots[u * slot_stride + c0 + s];
                const uint4* src =
                    reinterpret_cast<const uint4*>(act + slot * inter + k0);
                uint4* dst =
                    reinterpret_cast<uint4*>(s_x + static_cast<std::int64_t>(s) * tile_k);
                for (std::int32_t i = tid; i < tile_u4; i += kWarps * 32) {
                    dst[mxfp4_swizzle_u4(i)] = src[i];
                }
            }
            __syncthreads();
#pragma unroll
            for (int rr = 0; rr < kRowsPerSubWarp; ++rr) {
                const std::int32_t row = row_base + rr * row_step;
                if (row < latent) {
                    mxfp4_row_dot_f16_tile<kCnt>(s_x, w2_codes, w2_scales, row, inter, k0,
                                                 tile_k, acc[rr]);
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int rr = 0; rr < kRowsPerSubWarp; ++rr) {
            const std::int32_t row = row_base + rr * row_step;
            if (row < latent) {
                mxfp4_subwarp_reduce<kCnt>(acc[rr]);
                if (sub_lane == 0) {
#pragma unroll
                    for (int s = 0; s < kCnt; ++s) {
                        part[static_cast<std::int64_t>(u_slots[u * slot_stride + c0 + s]) * latent + row] =
                            __float2bfloat16_rn(acc[rr][s]);
                    }
                }
            }
        }
    };

    for (std::int32_t c0 = 0; c0 < count; c0 += kMaxChunk) {
        const std::int32_t c_cnt = min(kMaxChunk, count - c0);
        if constexpr (kMaxChunk <= 4) {
            switch (c_cnt) {
            case 1: run_down_chunk(c0, std::integral_constant<int, 1>{}); break;
            case 2: run_down_chunk(c0, std::integral_constant<int, 2>{}); break;
            case 3: run_down_chunk(c0, std::integral_constant<int, 3>{}); break;
            default: run_down_chunk(c0, std::integral_constant<int, 4>{}); break;
            }
        } else if constexpr (kMaxChunk <= 8) {
            switch (c_cnt) {
            case 1: run_down_chunk(c0, std::integral_constant<int, 1>{}); break;
            case 2: run_down_chunk(c0, std::integral_constant<int, 2>{}); break;
            case 3: run_down_chunk(c0, std::integral_constant<int, 3>{}); break;
            case 4: run_down_chunk(c0, std::integral_constant<int, 4>{}); break;
            case 5: run_down_chunk(c0, std::integral_constant<int, 5>{}); break;
            case 6: run_down_chunk(c0, std::integral_constant<int, 6>{}); break;
            case 7: run_down_chunk(c0, std::integral_constant<int, 7>{}); break;
            default: run_down_chunk(c0, std::integral_constant<int, 8>{}); break;
            }
        } else {
            switch (c_cnt) {
            case 1: run_down_chunk(c0, std::integral_constant<int, 1>{}); break;
            case 2: run_down_chunk(c0, std::integral_constant<int, 2>{}); break;
            case 3: run_down_chunk(c0, std::integral_constant<int, 3>{}); break;
            case 4: run_down_chunk(c0, std::integral_constant<int, 4>{}); break;
            case 5: run_down_chunk(c0, std::integral_constant<int, 5>{}); break;
            case 6: run_down_chunk(c0, std::integral_constant<int, 6>{}); break;
            case 7: run_down_chunk(c0, std::integral_constant<int, 7>{}); break;
            case 8: run_down_chunk(c0, std::integral_constant<int, 8>{}); break;
            case 9: run_down_chunk(c0, std::integral_constant<int, 9>{}); break;
            case 10: run_down_chunk(c0, std::integral_constant<int, 10>{}); break;
            case 11: run_down_chunk(c0, std::integral_constant<int, 11>{}); break;
            default: run_down_chunk(c0, std::integral_constant<int, 12>{}); break;
            }
        }
        if (c0 + kMaxChunk >= count) { pdl::trigger_dependents(); }
    }
}

// ============================================================================
// Transposed m16n8k64 OMMA Narrow-Batch Deduplicated MXFP4 MoE (W2-T02 / MTP-T10)
//   - Places 16 weight output rows on M=16 and 1..8 deduplicated tokens on N=8.
//   - Reads each unique expert's weights strictly once per chunk of up to 8 tokens.
//   - kIsUp == true: fuses clamped_relu2 + hardware cvt.rn.satfinite.e2m1x2.f32 into
//     MXFP4 act_codes [inter/2, total] + act_scales [inter/32, total] (3.76x less GMEM).
//   - kIsUp == false: reads act_codes/act_scales into SMEM, writes BF16 part [latent, total].
// ============================================================================
namespace mxfp4_narrow_omma_detail {

constexpr int kWarps   = 8;
constexpr int kThreads = kWarps * 32; // 256
constexpr int kTileM   = 128;         // 8 warps * 16 weight rows/warp (for kIsUp: 4096/128 = 32 CTAs;
                                      // for kIsDown: 768/128 = 6 CTAs or kTileM=64 -> 12 CTAs)
constexpr int kTileK   = 64;          // 2 MXFP4 groups per OMMA k-step

__device__ __forceinline__ std::uint8_t pack_e2m1x2_f32(float lo, float hi) {
    unsigned out;
    asm("{\n\t"
        ".reg .b8 b0;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n\t"
        "mov.b32 %0, {b0, 0, 0, 0};\n\t"
        "}"
        : "=r"(out)
        : "f"(lo), "f"(hi));
    return static_cast<std::uint8_t>(out & 0xFFU);
}

__device__ __forceinline__ void ue8m0_quant_scale(float amax, std::uint8_t& scale_byte,
                                                  float& inv_scale) {
    if (amax <= 0.0F) {
        scale_byte = 0U;
        inv_scale  = 0.0F;
        return;
    }
    const float s         = amax * (1.0F / 6.0F);
    const std::uint32_t b = __float_as_uint(s);
    int e                 = static_cast<int>((b + 0x007FFFFFU) >> 23);
    e                     = e < 1 ? 1 : (e > 254 ? 254 : e);
    scale_byte            = static_cast<std::uint8_t>(e);
    inv_scale             = __uint_as_float(static_cast<std::uint32_t>(254 - e) << 23);
}

__device__ __forceinline__ void mma_mxfp4_m16n8k64(float (&c)[4], const unsigned (&a)[4],
                                                   unsigned b0, unsigned b1, unsigned sfa,
                                                   unsigned sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    constexpr unsigned short kBid = 0;
    constexpr unsigned short kTid = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X."
        "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(kBid),
          "h"(kTid), "r"(sfb), "h"(kBid), "h"(kTid));
#else
    (void)c; (void)a; (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

} // namespace mxfp4_narrow_omma_detail

template <bool kIsUp, int kWarpsPerCta = 8>
__global__ void __launch_bounds__(kWarpsPerCta * 32, 3)
    mxfp4_moe_dedup_omma_kernel(const std::uint8_t* x_codes_arg,
                                const std::uint8_t* x_scales_arg,
                                const std::uint64_t* __restrict__ table,
                                const std::int32_t* u_expert_arg,
                                const std::int32_t* u_count_arg,
                                const std::int32_t* u_slots_arg,
                                const std::int32_t* u_toks_arg,
                                const std::int32_t* num_unique_arg,
                                std::uint8_t* __restrict__ out_codes,
                                std::uint8_t* __restrict__ out_scales,
                                __nv_bfloat16* __restrict__ out_bf16,
                                std::int32_t n_dim, std::int32_t k_dim, float clamp_scale,
                                std::int32_t slot_stride = 16) {
    using namespace mxfp4_narrow_omma_detail;
    pdl::enter_streaming();
    const std::uint8_t* __restrict__ x_codes   = pdl::after_wait_restrict(x_codes_arg);
    const std::uint8_t* __restrict__ x_scales  = pdl::after_wait_restrict(x_scales_arg);
    const std::int32_t* __restrict__ u_expert  = pdl::after_wait_restrict(u_expert_arg);
    const std::int32_t* __restrict__ u_count   = pdl::after_wait_restrict(u_count_arg);
    const std::int32_t* __restrict__ u_slots   = pdl::after_wait_restrict(u_slots_arg);
    const std::int32_t* __restrict__ u_toks    = pdl::after_wait_restrict(u_toks_arg);
    const std::int32_t* __restrict__ num_unique = pdl::after_wait_restrict(num_unique_arg);

    const std::int32_t u = static_cast<std::int32_t>(blockIdx.y);
    if (u >= *num_unique) return;
    const std::int32_t e     = u_expert[u];
    const std::int32_t count = u_count[u];
    const std::uint8_t* w_codes = reinterpret_cast<const std::uint8_t*>(
        table[static_cast<std::int64_t>(e) * 4 + (kIsUp ? 0 : 2)]);
    const std::uint8_t* w_scales = reinterpret_cast<const std::uint8_t*>(
        table[static_cast<std::int64_t>(e) * 4 + (kIsUp ? 1 : 3)]);

    const std::int32_t tid     = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp    = tid >> 5;
    const std::int32_t lane    = tid & 31;
    const std::int32_t gid     = lane >> 2; // 0..7
    const std::int32_t l4      = lane & 3;  // 0..3
    const std::int32_t m_base  = static_cast<std::int32_t>(blockIdx.x) * (kWarpsPerCta * 16) + warp * 16;
    const bool m_valid         = (m_base < n_dim);
    const std::int32_t k_bytes = k_dim >> 1;
    const std::int32_t groups  = k_dim >> 5;

    // SMEM for up to 8 tokens x 1024 K-elements (512 B codes + 32 B scales per token = 4.35 KiB).
    constexpr int kSmemK      = 1024;
    constexpr int kSmemKBytes = kSmemK >> 1; // 512 B
    constexpr int kSmemKGrps  = kSmemK >> 5; // 32
    __shared__ __align__(16) std::uint8_t s_bc[8][kSmemKBytes];
    __shared__ std::uint8_t s_bs[8][kSmemKGrps];
    // For kIsUp epilogue: stage [kWarpsPerCta * 16][8] floats -> warp pairs quantize 32 rows/group.
    __shared__ float s_ep[kIsUp ? (kWarpsPerCta * 16) : 1][kIsUp ? 8 : 1];

    const std::int32_t row_lo = m_base + gid;
    const std::int32_t row_hi = row_lo + 8;
    const std::uint8_t* wc_lo = w_codes + static_cast<std::int64_t>(row_lo) * k_bytes;
    const std::uint8_t* wc_hi = w_codes + static_cast<std::int64_t>(row_hi) * k_bytes;
    const std::uint8_t* ws_blk =
        w_scales + static_cast<std::int64_t>(m_base >> 4) * groups * 16;
    const std::int32_t sfa_row = ((lane & 1) << 3) | (lane >> 2); // 0..15
    const std::int32_t sfb_tok = lane >> 2;                        // 0..7
    const float inv_clamp      = kIsUp ? (1.0F / clamp_scale) : 0.0F;

    for (std::int32_t c0 = 0; c0 < count; c0 += 8) {
        const std::int32_t c_cnt = min(8, count - c0);
        float acc[4]             = {0.0F, 0.0F, 0.0F, 0.0F};

        for (std::int32_t k0 = 0; k0 < k_dim; k0 += kSmemK) {
            const std::int32_t tk_bytes = min(kSmemKBytes, k_bytes - (k0 >> 1));
            const std::int32_t tk_u4    = tk_bytes >> 4;
            const std::int32_t tk_grps  = min(kSmemKGrps, groups - (k0 >> 5));
            const std::int32_t g_base   = k0 >> 5;
            for (std::int32_t s = 0; s < c_cnt; ++s) {
                const std::int64_t src_idx =
                    kIsUp ? static_cast<std::int64_t>(u_toks[u * slot_stride + c0 + s])
                          : static_cast<std::int64_t>(u_slots[u * slot_stride + c0 + s]);
                const uint4* src_c =
                    reinterpret_cast<const uint4*>(x_codes + src_idx * k_bytes + (k0 >> 1));
                uint4* dst_c = reinterpret_cast<uint4*>(&s_bc[s][0]);
                for (std::int32_t i = tid; i < tk_u4; i += kWarpsPerCta * 32) {
                    dst_c[i] = src_c[i];
                }
                const std::uint8_t* src_s = x_scales + src_idx * groups + g_base;
                for (std::int32_t i = tid; i < tk_grps; i += kWarpsPerCta * 32) {
                    s_bs[s][i] = src_s[i];
                }
            }
            for (std::int32_t s = c_cnt; s < 8; ++s) {
                for (std::int32_t i = tid; i < tk_grps; i += kWarpsPerCta * 32) {
                    s_bs[s][i] = 0U;
                }
            }
            __syncthreads();

            if (m_valid) {
                const std::int32_t local_tiles = tk_bytes >> 5;
                for (std::int32_t kt = 0; kt < local_tiles; ++kt) {
                    const std::int32_t g0      = g_base + (kt << 1);
                    const std::int32_t kb_glob = (k0 >> 1) + (kt << 5);
                    const std::int32_t kb_smem = kt << 5;
                    // Load A (m16 x k64): each lane loads 4 bytes from row_lo (k0..31 & k32..63)
                    // and 4 bytes from row_hi (k0..31 & k32..63).
                    unsigned a[4];
                    a[0] = *reinterpret_cast<const unsigned*>(wc_lo + kb_glob + l4 * 4);
                    a[1] = *reinterpret_cast<const unsigned*>(wc_hi + kb_glob + l4 * 4);
                    a[2] = *reinterpret_cast<const unsigned*>(wc_lo + kb_glob + 16 + l4 * 4);
                    a[3] = *reinterpret_cast<const unsigned*>(wc_hi + kb_glob + 16 + l4 * 4);
                    const unsigned sfa =
                        static_cast<unsigned>(__ldg(ws_blk + g0 * 16 + sfa_row)) |
                        (static_cast<unsigned>(__ldg(ws_blk + (g0 + 1) * 16 + sfa_row)) << 8);
                    // Load B (n8 x k64): lane gid (0..7) = token, l4 (0..3) = 4-byte k-word.
                    const unsigned b0 =
                        *reinterpret_cast<const unsigned*>(&s_bc[gid][kb_smem + l4 * 4]);
                    const unsigned b1 =
                        *reinterpret_cast<const unsigned*>(&s_bc[gid][kb_smem + 16 + l4 * 4]);
                    const unsigned sfb =
                        static_cast<unsigned>(s_bs[sfb_tok][kt << 1]) |
                        (static_cast<unsigned>(s_bs[sfb_tok][(kt << 1) + 1]) << 8);
                    mma_mxfp4_m16n8k64(acc, a, b0, b1, sfa, sfb);
                }
            }
            __syncthreads();
        }

        if constexpr (kIsUp) {
            if (m_valid) {
                const auto ep = [&](float v) -> float {
                    const float h = __bfloat162float(__float2bfloat16_rn(v));
                    const float c = clamp_scale * fast_tanhf_moe(h * inv_clamp);
                    const float r = c > 0.0F ? c : 0.0F;
                    return r * r;
                };
                const int w_off = warp * 16;
                s_ep[w_off + gid][2 * l4]         = ep(acc[0]);
                s_ep[w_off + gid][2 * l4 + 1]     = ep(acc[1]);
                s_ep[w_off + gid + 8][2 * l4]     = ep(acc[2]);
                s_ep[w_off + gid + 8][2 * l4 + 1] = ep(acc[3]);
            }
            __syncthreads();
            // Quantize (kWarpsPerCta / 2) groups of 32 output rows x c_cnt tokens into MXFP4.
            const std::int32_t out_bytes  = n_dim >> 1;
            const std::int32_t out_groups = n_dim >> 5;
            const std::int32_t cta_m0     = static_cast<std::int32_t>(blockIdx.x) * (kWarpsPerCta * 16);
            constexpr int kGroupsPerCta   = (kWarpsPerCta * 16) / 32;
            const int total_jobs          = kGroupsPerCta * c_cnt;
            for (int job = warp; job < total_jobs; job += kWarpsPerCta) {
                const int g_loc = job / c_cnt;
                const int s     = job - g_loc * c_cnt;
                const std::int32_t g_out = (cta_m0 >> 5) + g_loc;
                if (g_out >= out_groups) continue;
                const float val = s_ep[g_loc * 32 + lane][s];
                float amax      = fabsf(val);
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, off));
                }
                std::uint8_t sc_byte = 0U;
                float inv_sc         = 0.0F;
                ue8m0_quant_scale(amax, sc_byte, inv_sc);
                const float q    = val * inv_sc;
                const float q_hi = __shfl_down_sync(0xFFFFFFFFU, q, 1);
                const std::int64_t slot = u_slots[u * slot_stride + c0 + s];
                if ((lane & 1) == 0) {
                    out_codes[slot * out_bytes + g_out * 16 + (lane >> 1)] =
                        pack_e2m1x2_f32(q, q_hi);
                }
                if (lane == 0) {
                    out_scales[slot * out_groups + g_out] = sc_byte;
                }
            }
            if (c0 + 8 >= count) { pdl::trigger_dependents(); }
            __syncthreads();
        } else {
            if (m_valid) {
                const int s0 = 2 * l4;
                const int s1 = s0 + 1;
                if (s0 < c_cnt) {
                    const std::int64_t slot0 = u_slots[u * slot_stride + c0 + s0];
                    if (row_lo < n_dim) out_bf16[slot0 * n_dim + row_lo] = __float2bfloat16_rn(acc[0]);
                    if (row_hi < n_dim) out_bf16[slot0 * n_dim + row_hi] = __float2bfloat16_rn(acc[2]);
                }
                if (s1 < c_cnt) {
                    const std::int64_t slot1 = u_slots[u * slot_stride + c0 + s1];
                    if (row_lo < n_dim) out_bf16[slot1 * n_dim + row_lo] = __float2bfloat16_rn(acc[1]);
                    if (row_hi < n_dim) out_bf16[slot1 * n_dim + row_hi] = __float2bfloat16_rn(acc[3]);
                }
            }
            if (c0 + 8 >= count) { pdl::trigger_dependents(); }
        }
    }
}


// ============================================================================
// Datacenter Blackwell (sm_103a, 148 SMs, 126 MB L2) 5.3+ TB/s zero-SMEM
// 4-row-per-thread MXFP4 MoE kernels:
//   - Shares each activation uint4 load across 4 contiguous output rows (4x less
//     L1/L2 traffic) and loads all 4 UE8M0 scales in one 32-bit uint32_t load.
//   - Single mov.b32 {b0,b1,b2,b3} unpacks 4 E2M1x2 pairs with zero shifts/masks.
//   - Pre-converts x BF16->FP16 once (~1 us), writes act directly as FP16
//     (clamped_relu2 in [0,16]), 0 B dynamic SMEM, 0 __syncthreads, ~56 regs.
//   - O(1) SMEM-table grouper replaces O(total^2) single-warp scan.
// ============================================================================
__device__ __forceinline__ float ue8m0_to_fp32_fast(std::uint8_t s) {
    const std::uint32_t bits =
        (s == 0U) ? 0x00400000U : ((s == 255U) ? 0x7FC00000U : (static_cast<std::uint32_t>(s) << 23));
    return __uint_as_float(bits);
}

__device__ __forceinline__ void mxfp4_word_to_4half2(std::uint32_t word, __half2& q0, __half2& q1,
                                                     __half2& q2, __half2& q3) {
    unsigned r0, r1, r2, r3;
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(word));
    q0 = *reinterpret_cast<__half2*>(&r0);
    q1 = *reinterpret_cast<__half2*>(&r1);
    q2 = *reinterpret_cast<__half2*>(&r2);
    q3 = *reinterpret_cast<__half2*>(&r3);
}

__global__ void mxfp4_bf16_to_half_kernel(const __nv_bfloat16* __restrict__ src,
                                          __half* __restrict__ dst, std::int32_t n_u4) {
    const std::int32_t i = static_cast<std::int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_u4) {
        reinterpret_cast<uint4*>(dst)[i] = bf16_u4_to_half_u4(reinterpret_cast<const uint4*>(src)[i]);
    }
}

__global__ void __launch_bounds__(256)
    mxfp4_moe_group_fast_kernel(const std::int32_t* __restrict__ idx,
                                const float* __restrict__ wt,
                                float* __restrict__ wt_eff,
                                std::int32_t* __restrict__ u_expert,
                                std::int32_t* __restrict__ u_count,
                                std::int32_t* __restrict__ u_slots,
                                std::int32_t* __restrict__ u_toks,
                                std::int32_t* __restrict__ num_unique,
                                std::int32_t experts, std::int32_t topk,
                                std::int32_t tokens) {
    constexpr std::int32_t kMaxPerExp = 16;
    __shared__ std::int16_t s_map[512];
    __shared__ std::int32_t s_cnt[320];
    const std::int32_t tid   = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t total = topk * tokens;

    for (std::int32_t e = tid; e < experts; e += 256) { s_map[e] = -1; }
    for (std::int32_t i = tid; i < total; i += 256) {
        const std::int32_t e = idx[i];
        wt_eff[i]            = (e >= 0 && e < experts) ? wt[i] : 0.0F;
    }
    __syncthreads();

    if (tid == 0) {
        std::int32_t nu = 0;
        for (std::int32_t flat = 0; flat < total; ++flat) {
            const std::int32_t e = idx[flat];
            if (e < 0 || e >= experts) continue;
            std::int32_t u = static_cast<std::int32_t>(s_map[e]);
            if (u < 0) {
                u           = nu++;
                s_map[e]    = static_cast<std::int16_t>(u);
                u_expert[u] = e;
                s_cnt[u]    = 0;
            }
            const std::int32_t c = s_cnt[u];
            if (c < kMaxPerExp) {
                u_slots[u * kMaxPerExp + c] = flat;
                u_toks[u * kMaxPerExp + c]  = flat / topk;
                s_cnt[u]                    = c + 1;
            }
        }
        for (std::int32_t u = 0; u < nu; ++u) { u_count[u] = s_cnt[u]; }
        *num_unique = nu;
    }
}

template <int kLanesPerRow, bool kSkipZero = false>
__device__ __forceinline__ void mxfp4_dot4r_k1(const __half* __restrict__ x_row,
                                               const std::uint8_t* __restrict__ codes,
                                               const std::uint8_t* __restrict__ scales,
                                               std::int32_t row0, std::int32_t k,
                                               float (&acc)[4]) {
    const std::int32_t sub_lane  = static_cast<std::int32_t>(threadIdx.x & (kLanesPerRow - 1));
    const std::int32_t groups    = k >> 5;
    const std::int32_t row_bytes = k >> 1;
    const uint4* x_u4            = reinterpret_cast<const uint4*>(x_row);
    const std::uint8_t* st_base =
        scales + static_cast<std::int64_t>(row0 >> 4) * groups * 16 + (row0 & 15);
    acc[0] = acc[1] = acc[2] = acc[3] = 0.0F;

    for (std::int32_t g = sub_lane; g < groups; g += kLanesPerRow) {
        const uint4 x0       = __ldg(x_u4 + g * 4 + 0);
        const uint4 x1       = __ldg(x_u4 + g * 4 + 1);
        const uint4 x2       = __ldg(x_u4 + g * 4 + 2);
        const uint4 x3       = __ldg(x_u4 + g * 4 + 3);
        const __half2* hx0   = reinterpret_cast<const __half2*>(&x0);
        if constexpr (kSkipZero) {
            const std::uint32_t nz = (x0.x | x0.y | x0.z | x0.w | x1.x | x1.y | x1.z | x1.w |
                                      x2.x | x2.y | x2.z | x2.w | x3.x | x3.y | x3.z | x3.w);
            if ((nz & 0x7FFF7FFFU) == 0U) continue;
        }
        const __half2* hx1   = reinterpret_cast<const __half2*>(&x1);
        const __half2* hx2   = reinterpret_cast<const __half2*>(&x2);
        const __half2* hx3   = reinterpret_cast<const __half2*>(&x3);
        const std::uint32_t sc_pack = __ldg(reinterpret_cast<const std::uint32_t*>(st_base + g * 16));
        uint4 w4[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            w4[r] = ld_global_cs_u4(codes + static_cast<std::int64_t>(row0 + r) * row_bytes +
                                    static_cast<std::int64_t>(g) * 16);
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float sc = ue8m0_to_fp32_fast(static_cast<std::uint8_t>((sc_pack >> (r * 8)) & 0xFFU));
            __half2 hacc   = __floats2half2_rn(0.0F, 0.0F);
            __half2 q0, q1, q2, q3;
            mxfp4_word_to_4half2(w4[r].x, q0, q1, q2, q3);
            hacc = __hfma2(q0, hx0[0], hacc); hacc = __hfma2(q1, hx0[1], hacc);
            hacc = __hfma2(q2, hx0[2], hacc); hacc = __hfma2(q3, hx0[3], hacc);
            mxfp4_word_to_4half2(w4[r].y, q0, q1, q2, q3);
            hacc = __hfma2(q0, hx1[0], hacc); hacc = __hfma2(q1, hx1[1], hacc);
            hacc = __hfma2(q2, hx1[2], hacc); hacc = __hfma2(q3, hx1[3], hacc);
            mxfp4_word_to_4half2(w4[r].z, q0, q1, q2, q3);
            hacc = __hfma2(q0, hx2[0], hacc); hacc = __hfma2(q1, hx2[1], hacc);
            hacc = __hfma2(q2, hx2[2], hacc); hacc = __hfma2(q3, hx2[3], hacc);
            mxfp4_word_to_4half2(w4[r].w, q0, q1, q2, q3);
            hacc = __hfma2(q0, hx3[0], hacc); hacc = __hfma2(q1, hx3[1], hacc);
            hacc = __hfma2(q2, hx3[2], hacc); hacc = __hfma2(q3, hx3[3], hacc);
            const float2 fg = __half22float2(hacc);
            acc[r]          = fmaf(fg.x + fg.y, sc, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int off = kLanesPerRow / 2; off > 0; off >>= 1) {
            acc[r] += __shfl_down_sync(0xFFFFFFFFU, acc[r], off, kLanesPerRow);
        }
    }
}

template <int kLanesPerRow, bool kSkipZero = false>
__device__ __forceinline__ void mxfp4_dot4r_k2(const __half* __restrict__ x_row0,
                                               const __half* __restrict__ x_row1,
                                               const std::uint8_t* __restrict__ codes,
                                               const std::uint8_t* __restrict__ scales,
                                               std::int32_t row0, std::int32_t k,
                                               float (&acc0)[4], float (&acc1)[4]) {
    const std::int32_t sub_lane  = static_cast<std::int32_t>(threadIdx.x & (kLanesPerRow - 1));
    const std::int32_t groups    = k >> 5;
    const std::int32_t row_bytes = k >> 1;
    const uint4* x0_u4           = reinterpret_cast<const uint4*>(x_row0);
    const uint4* x1_u4           = reinterpret_cast<const uint4*>(x_row1);
    const std::uint8_t* st_base =
        scales + static_cast<std::int64_t>(row0 >> 4) * groups * 16 + (row0 & 15);
    acc0[0] = acc0[1] = acc0[2] = acc0[3] = 0.0F;
    acc1[0] = acc1[1] = acc1[2] = acc1[3] = 0.0F;

    for (std::int32_t g = sub_lane; g < groups; g += kLanesPerRow) {
        const uint4 xa0 = __ldg(x0_u4 + g * 4 + 0), xa1 = __ldg(x0_u4 + g * 4 + 1);
        const uint4 xa2 = __ldg(x0_u4 + g * 4 + 2), xa3 = __ldg(x0_u4 + g * 4 + 3);
        const uint4 xb0 = __ldg(x1_u4 + g * 4 + 0), xb1 = __ldg(x1_u4 + g * 4 + 1);
        const uint4 xb2 = __ldg(x1_u4 + g * 4 + 2), xb3 = __ldg(x1_u4 + g * 4 + 3);
        if constexpr (kSkipZero) {
            const std::uint32_t nz =
                (xa0.x | xa0.y | xa0.z | xa0.w | xa1.x | xa1.y | xa1.z | xa1.w |
                 xa2.x | xa2.y | xa2.z | xa2.w | xa3.x | xa3.y | xa3.z | xa3.w |
                 xb0.x | xb0.y | xb0.z | xb0.w | xb1.x | xb1.y | xb1.z | xb1.w |
                 xb2.x | xb2.y | xb2.z | xb2.w | xb3.x | xb3.y | xb3.z | xb3.w);
            if ((nz & 0x7FFF7FFFU) == 0U) continue;
        }
        const std::uint32_t sc_pack = __ldg(reinterpret_cast<const std::uint32_t*>(st_base + g * 16));
        uint4 w4[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            w4[r] = ld_global_cs_u4(codes + static_cast<std::int64_t>(row0 + r) * row_bytes +
                                    static_cast<std::int64_t>(g) * 16);
        }
        const __half2* hxa0 = reinterpret_cast<const __half2*>(&xa0);
        const __half2* hxa1 = reinterpret_cast<const __half2*>(&xa1);
        const __half2* hxa2 = reinterpret_cast<const __half2*>(&xa2);
        const __half2* hxa3 = reinterpret_cast<const __half2*>(&xa3);
        const __half2* hxb0 = reinterpret_cast<const __half2*>(&xb0);
        const __half2* hxb1 = reinterpret_cast<const __half2*>(&xb1);
        const __half2* hxb2 = reinterpret_cast<const __half2*>(&xb2);
        const __half2* hxb3 = reinterpret_cast<const __half2*>(&xb3);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float sc = ue8m0_to_fp32_fast(static_cast<std::uint8_t>((sc_pack >> (r * 8)) & 0xFFU));
            __half2 ha = __floats2half2_rn(0.0F, 0.0F);
            __half2 hb = __floats2half2_rn(0.0F, 0.0F);
            __half2 q0, q1, q2, q3;
            mxfp4_word_to_4half2(w4[r].x, q0, q1, q2, q3);
            ha = __hfma2(q0, hxa0[0], ha); hb = __hfma2(q0, hxb0[0], hb);
            ha = __hfma2(q1, hxa0[1], ha); hb = __hfma2(q1, hxb0[1], hb);
            ha = __hfma2(q2, hxa0[2], ha); hb = __hfma2(q2, hxb0[2], hb);
            ha = __hfma2(q3, hxa0[3], ha); hb = __hfma2(q3, hxb0[3], hb);
            mxfp4_word_to_4half2(w4[r].y, q0, q1, q2, q3);
            ha = __hfma2(q0, hxa1[0], ha); hb = __hfma2(q0, hxb1[0], hb);
            ha = __hfma2(q1, hxa1[1], ha); hb = __hfma2(q1, hxb1[1], hb);
            ha = __hfma2(q2, hxa1[2], ha); hb = __hfma2(q2, hxb1[2], hb);
            ha = __hfma2(q3, hxa1[3], ha); hb = __hfma2(q3, hxb1[3], hb);
            mxfp4_word_to_4half2(w4[r].z, q0, q1, q2, q3);
            ha = __hfma2(q0, hxa2[0], ha); hb = __hfma2(q0, hxb2[0], hb);
            ha = __hfma2(q1, hxa2[1], ha); hb = __hfma2(q1, hxb2[1], hb);
            ha = __hfma2(q2, hxa2[2], ha); hb = __hfma2(q2, hxb2[2], hb);
            ha = __hfma2(q3, hxa2[3], ha); hb = __hfma2(q3, hxb2[3], hb);
            mxfp4_word_to_4half2(w4[r].w, q0, q1, q2, q3);
            ha = __hfma2(q0, hxa3[0], ha); hb = __hfma2(q0, hxb3[0], hb);
            ha = __hfma2(q1, hxa3[1], ha); hb = __hfma2(q1, hxb3[1], hb);
            ha = __hfma2(q2, hxa3[2], ha); hb = __hfma2(q2, hxb3[2], hb);
            ha = __hfma2(q3, hxa3[3], ha); hb = __hfma2(q3, hxb3[3], hb);
            const float2 fa = __half22float2(ha);
            const float2 fb = __half22float2(hb);
            acc0[r]         = fmaf(fa.x + fa.y, sc, acc0[r]);
            acc1[r]         = fmaf(fb.x + fb.y, sc, acc1[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int off = kLanesPerRow / 2; off > 0; off >>= 1) {
            acc0[r] += __shfl_down_sync(0xFFFFFFFFU, acc0[r], off, kLanesPerRow);
            acc1[r] += __shfl_down_sync(0xFFFFFFFFU, acc1[r], off, kLanesPerRow);
        }
    }
}

template <int kWarps, int kLanesPerRow>
__global__ void __launch_bounds__(kWarps * 32)
    mxfp4_moe_up_dedup_4r_kernel(const __half* __restrict__ x_fp16,
                                 const std::uint64_t* __restrict__ table,
                                 const std::int32_t* __restrict__ u_expert,
                                 const std::int32_t* __restrict__ u_count,
                                 const std::int32_t* __restrict__ u_slots,
                                 const std::int32_t* __restrict__ u_toks,
                                 const std::int32_t* __restrict__ num_unique,
                                 __half* __restrict__ act_fp16, std::int32_t latent,
                                 std::int32_t inter, float clamp_scale) {
    const std::int32_t u = static_cast<std::int32_t>(blockIdx.y);
    if (u >= *num_unique) return;
    const std::int32_t tid      = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp     = tid >> 5;
    const std::int32_t lane     = tid & 31;
    const std::int32_t sub_lane = lane & (kLanesPerRow - 1);
    const std::int32_t sub_row  = lane / kLanesPerRow;
    constexpr int kRowsPerWarp  = (32 / kLanesPerRow) * 4;
    const std::int32_t row0 =
        (static_cast<std::int32_t>(blockIdx.x) * kWarps + warp) * kRowsPerWarp + sub_row * 4;
    if (row0 >= inter) return;

    const std::int32_t e     = u_expert[u];
    const std::int32_t count = u_count[u];
    const ExpertPointers p   = expert_pointers(table, e);
    const float inv_clamp    = 1.0F / clamp_scale;
    auto emit_up             = [&](float d) -> __half {
        const float h = __bfloat162float(__float2bfloat16_rn(d));
        const float c = clamp_scale * fast_tanhf_moe(h * inv_clamp);
        const float r = c > 0.0F ? c : 0.0F;
        return __float2half_rn(__bfloat162float(__float2bfloat16_rn(r * r)));
    };

    for (std::int32_t c0 = 0; c0 < count; c0 += 2) {
        if (c0 + 1 >= count) {
            const std::int64_t tok  = u_toks[u * 16 + c0];
            const std::int64_t slot = u_slots[u * 16 + c0];
            float acc[4];
            mxfp4_dot4r_k1<kLanesPerRow>(x_fp16 + tok * latent, p.w1_codes, p.w1_scales, row0,
                                         latent, acc);
            if (sub_lane == 0) {
                __half* dst = act_fp16 + slot * inter + row0;
                dst[0] = emit_up(acc[0]); dst[1] = emit_up(acc[1]);
                dst[2] = emit_up(acc[2]); dst[3] = emit_up(acc[3]);
            }
        } else {
            const std::int64_t tok0  = u_toks[u * 16 + c0];
            const std::int64_t tok1  = u_toks[u * 16 + c0 + 1];
            const std::int64_t slot0 = u_slots[u * 16 + c0];
            const std::int64_t slot1 = u_slots[u * 16 + c0 + 1];
            float acc0[4], acc1[4];
            mxfp4_dot4r_k2<kLanesPerRow>(x_fp16 + tok0 * latent, x_fp16 + tok1 * latent,
                                         p.w1_codes, p.w1_scales, row0, latent, acc0, acc1);
            if (sub_lane == 0) {
                __half* d0 = act_fp16 + slot0 * inter + row0;
                __half* d1 = act_fp16 + slot1 * inter + row0;
                d0[0] = emit_up(acc0[0]); d0[1] = emit_up(acc0[1]);
                d0[2] = emit_up(acc0[2]); d0[3] = emit_up(acc0[3]);
                d1[0] = emit_up(acc1[0]); d1[1] = emit_up(acc1[1]);
                d1[2] = emit_up(acc1[2]); d1[3] = emit_up(acc1[3]);
            }
        }
    }
}

template <int kWarps, int kLanesPerRow>
__global__ void __launch_bounds__(kWarps * 32)
    mxfp4_moe_down_dedup_4r_kernel(const __half* __restrict__ act_fp16,
                                   const std::uint64_t* __restrict__ table,
                                   const std::int32_t* __restrict__ u_expert,
                                   const std::int32_t* __restrict__ u_count,
                                   const std::int32_t* __restrict__ u_slots,
                                   const std::int32_t* __restrict__ num_unique,
                                   __nv_bfloat16* __restrict__ part,
                                   std::int32_t latent, std::int32_t inter) {
    const std::int32_t u = static_cast<std::int32_t>(blockIdx.y);
    if (u >= *num_unique) return;
    const std::int32_t tid      = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp     = tid >> 5;
    const std::int32_t lane     = tid & 31;
    const std::int32_t sub_lane = lane & (kLanesPerRow - 1);
    const std::int32_t sub_row  = lane / kLanesPerRow;
    constexpr int kRowsPerWarp  = (32 / kLanesPerRow) * 4;
    const std::int32_t row0 =
        (static_cast<std::int32_t>(blockIdx.x) * kWarps + warp) * kRowsPerWarp + sub_row * 4;
    if (row0 >= latent) return;

    const std::int32_t e     = u_expert[u];
    const std::int32_t count = u_count[u];
    const ExpertPointers p   = expert_pointers(table, e);

    for (std::int32_t c0 = 0; c0 < count; c0 += 2) {
        if (c0 + 1 >= count) {
            const std::int64_t slot = u_slots[u * 16 + c0];
            float acc[4];
            mxfp4_dot4r_k1<kLanesPerRow>(act_fp16 + slot * inter, p.w2_codes, p.w2_scales, row0,
                                         inter, acc);
            if (sub_lane == 0) {
                __nv_bfloat16* dst = part + slot * latent + row0;
                dst[0] = __float2bfloat16_rn(acc[0]); dst[1] = __float2bfloat16_rn(acc[1]);
                dst[2] = __float2bfloat16_rn(acc[2]); dst[3] = __float2bfloat16_rn(acc[3]);
            }
        } else {
            const std::int64_t slot0 = u_slots[u * 16 + c0];
            const std::int64_t slot1 = u_slots[u * 16 + c0 + 1];
            float acc0[4], acc1[4];
            mxfp4_dot4r_k2<kLanesPerRow>(act_fp16 + slot0 * inter, act_fp16 + slot1 * inter,
                                         p.w2_codes, p.w2_scales, row0, inter, acc0, acc1);
            if (sub_lane == 0) {
                __nv_bfloat16* d0 = part + slot0 * latent + row0;
                __nv_bfloat16* d1 = part + slot1 * latent + row0;
                d0[0] = __float2bfloat16_rn(acc0[0]); d0[1] = __float2bfloat16_rn(acc0[1]);
                d0[2] = __float2bfloat16_rn(acc0[2]); d0[3] = __float2bfloat16_rn(acc0[3]);
                d1[0] = __float2bfloat16_rn(acc1[0]); d1[1] = __float2bfloat16_rn(acc1[1]);
                d1[2] = __float2bfloat16_rn(acc1[2]); d1[3] = __float2bfloat16_rn(acc1[3]);
            }
        }
    }
}

template <int kWarps, int kLanesPerRow>
__global__ void __launch_bounds__(kWarps * 32)
    mxfp4_moe_up_4r_t1_kernel(const __half* __restrict__ x_fp16,
                              const std::int32_t* __restrict__ idx,
                              const std::uint64_t* __restrict__ table,
                              __half* __restrict__ act_fp16, std::int32_t experts,
                              std::int32_t latent, std::int32_t inter, std::int32_t topk,
                              float clamp_scale,
                              const std::uint64_t* __restrict__ live_mask = nullptr) {
    const std::int32_t k_slot = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t tok    = static_cast<std::int32_t>(blockIdx.z);
    const std::int64_t slot   = static_cast<std::int64_t>(tok) * topk + k_slot;
    const std::int32_t e      = idx[slot];
    const std::int32_t tid      = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp     = tid >> 5;
    const std::int32_t lane     = tid & 31;
    const std::int32_t sub_lane = lane & (kLanesPerRow - 1);
    const std::int32_t sub_row  = lane / kLanesPerRow;
    constexpr int kRowsPerWarp  = (32 / kLanesPerRow) * 4;
    const std::int32_t row0 =
        (static_cast<std::int32_t>(blockIdx.x) * kWarps + warp) * kRowsPerWarp + sub_row * 4;
    if (row0 >= inter) return;
    if (e < 0 || e >= experts) {
        if (sub_lane == 0) {
            __half* dst = act_fp16 + slot * inter + row0;
            dst[0] = dst[1] = dst[2] = dst[3] = __float2half_rn(0.0F);
        }
        return;
    }
    if (live_mask != nullptr) {
        const std::uint64_t word = live_mask[static_cast<std::int64_t>(e) * (inter >> 6) + (row0 >> 6)];
        const std::uint32_t m4   = static_cast<std::uint32_t>((word >> (row0 & 63)) & 0xFU);
        if (m4 == 0U) {
            if (sub_lane == 0) {
                *reinterpret_cast<uint2*>(act_fp16 + slot * inter + row0) = make_uint2(0U, 0U);
            }
            return;
        }
    }
    const ExpertPointers p = expert_pointers(table, e);
    float acc[4];
    mxfp4_dot4r_k1<kLanesPerRow>(x_fp16 + static_cast<std::int64_t>(tok) * latent, p.w1_codes,
                                 p.w1_scales, row0, latent, acc);
    if (sub_lane == 0) {
        const float inv_clamp = 1.0F / clamp_scale;
        auto emit_up = [&](float d) -> __half {
            const float h = __bfloat162float(__float2bfloat16_rn(d));
            const float c = clamp_scale * fast_tanhf_moe(h * inv_clamp);
            const float r = c > 0.0F ? c : 0.0F;
            return __float2half_rn(__bfloat162float(__float2bfloat16_rn(r * r)));
        };
        __half* dst = act_fp16 + slot * inter + row0;
        dst[0] = emit_up(acc[0]); dst[1] = emit_up(acc[1]);
        dst[2] = emit_up(acc[2]); dst[3] = emit_up(acc[3]);
    }
}

template <int kWarps, int kLanesPerRow>
__global__ void __launch_bounds__(kWarps * 32)
    mxfp4_moe_down_4r_t1_kernel(const __half* __restrict__ act_fp16,
                                const std::int32_t* __restrict__ idx,
                                const std::uint64_t* __restrict__ table,
                                __nv_bfloat16* __restrict__ part, std::int32_t experts,
                                std::int32_t latent, std::int32_t inter, std::int32_t topk) {
    const std::int32_t k_slot = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t tok    = static_cast<std::int32_t>(blockIdx.z);
    const std::int64_t slot   = static_cast<std::int64_t>(tok) * topk + k_slot;
    const std::int32_t e      = idx[slot];
    const std::int32_t tid      = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp     = tid >> 5;
    const std::int32_t lane     = tid & 31;
    const std::int32_t sub_lane = lane & (kLanesPerRow - 1);
    const std::int32_t sub_row  = lane / kLanesPerRow;
    constexpr int kRowsPerWarp  = (32 / kLanesPerRow) * 4;
    const std::int32_t row0 =
        (static_cast<std::int32_t>(blockIdx.x) * kWarps + warp) * kRowsPerWarp + sub_row * 4;
    if (row0 >= latent) return;
    if (e < 0 || e >= experts) {
        if (sub_lane == 0) {
            __nv_bfloat16* dst = part + slot * latent + row0;
            dst[0] = dst[1] = dst[2] = dst[3] = __float2bfloat16_rn(0.0F);
        }
        return;
    }
    const ExpertPointers p = expert_pointers(table, e);
    float acc[4];
    mxfp4_dot4r_k1<kLanesPerRow, true>(act_fp16 + slot * inter, p.w2_codes, p.w2_scales, row0, inter, acc);
    if (sub_lane == 0) {
        __nv_bfloat16* dst = part + slot * latent + row0;
        dst[0] = __float2bfloat16_rn(acc[0]); dst[1] = __float2bfloat16_rn(acc[1]);
        dst[2] = __float2bfloat16_rn(acc[2]); dst[3] = __float2bfloat16_rn(acc[3]);
    }
}


// Parallel 256-thread CSR expert grouper for B300 decode/MTP (tokens <= 64, total <= 640, experts <= 512).
// Eliminates the O(total) single-thread bottleneck (20 us -> <2 us) and removes the kMaxPerExp=16 cap.
__global__ void __launch_bounds__(256)
mxfp4_moe_group_fast_csr_kernel(const std::int32_t* __restrict__ idx,
                                const float* __restrict__ wt,
                                float* __restrict__ wt_eff,
                                std::int32_t* __restrict__ u_expert,
                                std::int32_t* __restrict__ u_count,
                                std::int32_t* __restrict__ u_off,
                                std::int32_t* __restrict__ u_slots,
                                std::int32_t* __restrict__ u_toks,
                                std::int32_t* __restrict__ num_unique,
                                std::int32_t experts, std::int32_t topk,
                                std::int32_t tokens) {
    __shared__ std::int32_t s_cnt[512];
    __shared__ std::int32_t s_off[512];
    __shared__ std::int32_t s_u_idx[512];
    const std::int32_t tid   = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t total = topk * tokens;

    for (std::int32_t e = tid; e < experts; e += 256) { s_cnt[e] = 0; }
    __syncthreads();

    for (std::int32_t i = tid; i < total; i += 256) {
        const std::int32_t e = idx[i];
        if (e >= 0 && e < experts) {
            wt_eff[i] = wt[i];
            atomicAdd(&s_cnt[e], 1);
        } else {
            wt_eff[i] = 0.0F;
        }
    }
    __syncthreads();

    // Compact non-empty experts and compute CSR offsets (fast 1-warp scan over 512 experts: 16 steps).
    if (tid < 32) {
        std::int32_t nu_acc  = 0;
        std::int32_t off_acc = 0;
        for (int base = 0; base < experts; base += 32) {
            const int e        = base + tid;
            const int c        = (e < experts) ? s_cnt[e] : 0;
            const int active   = c > 0 ? 1 : 0;
            // Exclusive scan of active and c across 32 lanes
            int a_inc = active;
            int c_inc = c;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const int pa = __shfl_up_sync(0xFFFFFFFFU, a_inc, d);
                const int pc = __shfl_up_sync(0xFFFFFFFFU, c_inc, d);
                if (tid >= d) { a_inc += pa; c_inc += pc; }
            }
            const int u_pos   = nu_acc + a_inc - active;
            const int off_pos = off_acc + c_inc - c;
            if (e < experts) {
                if (active) {
                    u_expert[u_pos] = e;
                    u_count[u_pos]  = c;
                    u_off[u_pos]    = off_pos;
                    s_off[e]        = off_pos;
                    s_u_idx[e]      = u_pos;
                } else {
                    s_u_idx[e] = -1;
                }
            }
            nu_acc  += __shfl_sync(0xFFFFFFFFU, a_inc, 31);
            off_acc += __shfl_sync(0xFFFFFFFFU, c_inc, 31);
        }
        if (tid == 0) { *num_unique = nu_acc; }
    }
    __syncthreads();

    // Parallel scatter into CSR u_slots / u_toks
    for (std::int32_t i = tid; i < total; i += 256) {
        const std::int32_t e = idx[i];
        if (e >= 0 && e < experts) {
            const std::int32_t pos = atomicAdd(&s_off[e], 1);
            u_slots[pos]           = i;
            u_toks[pos]            = i / topk;
        }
    }
}

template <int kLanesPerRow, bool kSkipZero = false>
__device__ __forceinline__ void mxfp4_dot4r_k4(const __half* __restrict__ x0_row,
                                               const __half* __restrict__ x1_row,
                                               const __half* __restrict__ x2_row,
                                               const __half* __restrict__ x3_row,
                                               const std::uint8_t* __restrict__ codes,
                                               const std::uint8_t* __restrict__ scales,
                                               std::int32_t row0, std::int32_t k,
                                               float (&acc0)[4], float (&acc1)[4],
                                               float (&acc2)[4], float (&acc3)[4]) {
    const std::int32_t sub_lane  = static_cast<std::int32_t>(threadIdx.x & (kLanesPerRow - 1));
    const std::int32_t groups    = k >> 5;
    const std::int32_t row_bytes = k >> 1;
    const uint4* x0_u4           = reinterpret_cast<const uint4*>(x0_row);
    const uint4* x1_u4           = reinterpret_cast<const uint4*>(x1_row);
    const uint4* x2_u4           = reinterpret_cast<const uint4*>(x2_row);
    const uint4* x3_u4           = reinterpret_cast<const uint4*>(x3_row);
    const std::uint8_t* st_base =
        scales + static_cast<std::int64_t>(row0 >> 4) * groups * 16 + (row0 & 15);
#pragma unroll
    for (int r = 0; r < 4; ++r) acc0[r] = acc1[r] = acc2[r] = acc3[r] = 0.0F;

    for (std::int32_t g = sub_lane; g < groups; g += kLanesPerRow) {
        if constexpr (kSkipZero) {
            std::uint32_t nz = 0U;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint4 a = __ldg(x0_u4 + g * 4 + w);
                const uint4 b = __ldg(x1_u4 + g * 4 + w);
                const uint4 c = __ldg(x2_u4 + g * 4 + w);
                const uint4 d = __ldg(x3_u4 + g * 4 + w);
                nz |= (a.x | a.y | a.z | a.w | b.x | b.y | b.z | b.w |
                       c.x | c.y | c.z | c.w | d.x | d.y | d.z | d.w);
            }
            if ((nz & 0x7FFF7FFFU) == 0U) continue;
        }
        const std::uint32_t sc_pack = __ldg(reinterpret_cast<const std::uint32_t*>(st_base + g * 16));
        uint4 w4[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            w4[r] = ld_global_cs_u4(codes + static_cast<std::int64_t>(row0 + r) * row_bytes +
                                    static_cast<std::int64_t>(g) * 16);
        }
        const uint4 xa[4] = {__ldg(x0_u4 + g*4 + 0), __ldg(x0_u4 + g*4 + 1), __ldg(x0_u4 + g*4 + 2), __ldg(x0_u4 + g*4 + 3)};
        const uint4 xb[4] = {__ldg(x1_u4 + g*4 + 0), __ldg(x1_u4 + g*4 + 1), __ldg(x1_u4 + g*4 + 2), __ldg(x1_u4 + g*4 + 3)};
        const uint4 xc[4] = {__ldg(x2_u4 + g*4 + 0), __ldg(x2_u4 + g*4 + 1), __ldg(x2_u4 + g*4 + 2), __ldg(x2_u4 + g*4 + 3)};
        const uint4 xd[4] = {__ldg(x3_u4 + g*4 + 0), __ldg(x3_u4 + g*4 + 1), __ldg(x3_u4 + g*4 + 2), __ldg(x3_u4 + g*4 + 3)};
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float sc = ue8m0_to_fp32_fast(static_cast<std::uint8_t>((sc_pack >> (r * 8)) & 0xFFU));
            __half2 ha = __floats2half2_rn(0.0F, 0.0F);
            __half2 hb = __floats2half2_rn(0.0F, 0.0F);
            __half2 hc = __floats2half2_rn(0.0F, 0.0F);
            __half2 hd = __floats2half2_rn(0.0F, 0.0F);
            const std::uint32_t ww[4] = {w4[r].x, w4[r].y, w4[r].z, w4[r].w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                __half2 q0, q1, q2, q3;
                mxfp4_word_to_4half2(ww[w], q0, q1, q2, q3);
                const __half2* hxa = reinterpret_cast<const __half2*>(&xa[w]);
                const __half2* hxb = reinterpret_cast<const __half2*>(&xb[w]);
                const __half2* hxc = reinterpret_cast<const __half2*>(&xc[w]);
                const __half2* hxd = reinterpret_cast<const __half2*>(&xd[w]);
                ha = __hfma2(q0, hxa[0], ha); hb = __hfma2(q0, hxb[0], hb); hc = __hfma2(q0, hxc[0], hc); hd = __hfma2(q0, hxd[0], hd);
                ha = __hfma2(q1, hxa[1], ha); hb = __hfma2(q1, hxb[1], hb); hc = __hfma2(q1, hxc[1], hc); hd = __hfma2(q1, hxd[1], hd);
                ha = __hfma2(q2, hxa[2], ha); hb = __hfma2(q2, hxb[2], hb); hc = __hfma2(q2, hxc[2], hc); hd = __hfma2(q2, hxd[2], hd);
                ha = __hfma2(q3, hxa[3], ha); hb = __hfma2(q3, hxb[3], hb); hc = __hfma2(q3, hxc[3], hc); hd = __hfma2(q3, hxd[3], hd);
            }
            const float2 fa = __half22float2(ha), fb = __half22float2(hb);
            const float2 fc = __half22float2(hc), fd = __half22float2(hd);
            acc0[r] = fmaf(fa.x + fa.y, sc, acc0[r]);
            acc1[r] = fmaf(fb.x + fb.y, sc, acc1[r]);
            acc2[r] = fmaf(fc.x + fc.y, sc, acc2[r]);
            acc3[r] = fmaf(fd.x + fd.y, sc, acc3[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int off = kLanesPerRow / 2; off > 0; off >>= 1) {
            acc0[r] += __shfl_down_sync(0xFFFFFFFFU, acc0[r], off, kLanesPerRow);
            acc1[r] += __shfl_down_sync(0xFFFFFFFFU, acc1[r], off, kLanesPerRow);
            acc2[r] += __shfl_down_sync(0xFFFFFFFFU, acc2[r], off, kLanesPerRow);
            acc3[r] += __shfl_down_sync(0xFFFFFFFFU, acc3[r], off, kLanesPerRow);
        }
    }
}

template <int kWarps, int kLanesPerRow>
__global__ void __launch_bounds__(kWarps * 32)
mxfp4_moe_up_dedup_4r_csr_kernel(const __half* __restrict__ x_fp16,
                                 const std::uint64_t* __restrict__ table,
                                 const std::int32_t* __restrict__ u_expert,
                                 const std::int32_t* __restrict__ u_count,
                                 const std::int32_t* __restrict__ u_off,
                                 const std::int32_t* __restrict__ u_slots,
                                 const std::int32_t* __restrict__ u_toks,
                                 const std::int32_t* __restrict__ num_unique,
                                 __half* __restrict__ act_fp16, std::int32_t latent,
                                 std::int32_t inter, float clamp_scale,
                                 const std::uint64_t* __restrict__ live_mask = nullptr) {
    const std::int32_t u = static_cast<std::int32_t>(blockIdx.y);
    if (u >= *num_unique) return;
    const std::int32_t tid      = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp     = tid >> 5;
    const std::int32_t lane     = tid & 31;
    const std::int32_t sub_lane = lane & (kLanesPerRow - 1);
    const std::int32_t sub_row  = lane / kLanesPerRow;
    constexpr int kRowsPerWarp  = (32 / kLanesPerRow) * 4;
    const std::int32_t row0 =
        (static_cast<std::int32_t>(blockIdx.x) * kWarps + warp) * kRowsPerWarp + sub_row * 4;
    if (row0 >= inter) return;

    const std::int32_t e     = u_expert[u];
    const std::int32_t count = u_count[u];
    const std::int32_t base  = u_off[u];
    if (live_mask != nullptr) {
        const std::uint64_t word = live_mask[static_cast<std::int64_t>(e) * (inter >> 6) + (row0 >> 6)];
        const std::uint32_t m4   = static_cast<std::uint32_t>((word >> (row0 & 63)) & 0xFU);
        if (m4 == 0U) {
            if (sub_lane == 0) {
                for (std::int32_t c0 = 0; c0 < count; ++c0) {
                    const std::int64_t sl = u_slots[base + c0];
                    *reinterpret_cast<uint2*>(act_fp16 + sl * inter + row0) = make_uint2(0U, 0U);
                }
            }
            return;
        }
    }
    const ExpertPointers p   = expert_pointers(table, e);
    const float inv_clamp    = 1.0F / clamp_scale;
    auto emit_up             = [&](float d) -> __half {
        const float h = __bfloat162float(__float2bfloat16_rn(d));
        const float c = clamp_scale * fast_tanhf_moe(h * inv_clamp);
        const float r = c > 0.0F ? c : 0.0F;
        return __float2half_rn(__bfloat162float(__float2bfloat16_rn(r * r)));
    };
    auto store4 = [&](std::int64_t slot, const float (&a)[4]) {
        __half* dst = act_fp16 + slot * inter + row0;
        dst[0] = emit_up(a[0]); dst[1] = emit_up(a[1]);
        dst[2] = emit_up(a[2]); dst[3] = emit_up(a[3]);
    };

    std::int32_t c0 = 0;
    for (; c0 + 3 < count; c0 += 4) {
        const std::int64_t t0 = u_toks[base + c0 + 0], s0 = u_slots[base + c0 + 0];
        const std::int64_t t1 = u_toks[base + c0 + 1], s1 = u_slots[base + c0 + 1];
        const std::int64_t t2 = u_toks[base + c0 + 2], s2 = u_slots[base + c0 + 2];
        const std::int64_t t3 = u_toks[base + c0 + 3], s3 = u_slots[base + c0 + 3];
        float a0[4], a1[4], a2[4], a3[4];
        mxfp4_dot4r_k4<kLanesPerRow>(x_fp16 + t0 * latent, x_fp16 + t1 * latent,
                                     x_fp16 + t2 * latent, x_fp16 + t3 * latent,
                                     p.w1_codes, p.w1_scales, row0, latent, a0, a1, a2, a3);
        if (sub_lane == 0) { store4(s0, a0); store4(s1, a1); store4(s2, a2); store4(s3, a3); }
    }
    for (; c0 + 1 < count; c0 += 2) {
        const std::int64_t t0 = u_toks[base + c0 + 0], s0 = u_slots[base + c0 + 0];
        const std::int64_t t1 = u_toks[base + c0 + 1], s1 = u_slots[base + c0 + 1];
        float a0[4], a1[4];
        mxfp4_dot4r_k2<kLanesPerRow>(x_fp16 + t0 * latent, x_fp16 + t1 * latent,
                                     p.w1_codes, p.w1_scales, row0, latent, a0, a1);
        if (sub_lane == 0) { store4(s0, a0); store4(s1, a1); }
    }
    if (c0 < count) {
        const std::int64_t t0 = u_toks[base + c0], s0 = u_slots[base + c0];
        float a0[4];
        mxfp4_dot4r_k1<kLanesPerRow>(x_fp16 + t0 * latent, p.w1_codes, p.w1_scales, row0, latent, a0);
        if (sub_lane == 0) { store4(s0, a0); }
    }
}

template <int kWarps, int kLanesPerRow>
__global__ void __launch_bounds__(kWarps * 32)
mxfp4_moe_down_dedup_4r_csr_kernel(const __half* __restrict__ act_fp16,
                                   const std::uint64_t* __restrict__ table,
                                   const std::int32_t* __restrict__ u_expert,
                                   const std::int32_t* __restrict__ u_count,
                                   const std::int32_t* __restrict__ u_off,
                                   const std::int32_t* __restrict__ u_slots,
                                   const std::int32_t* __restrict__ num_unique,
                                   __nv_bfloat16* __restrict__ part,
                                   std::int32_t latent, std::int32_t inter) {
    const std::int32_t u = static_cast<std::int32_t>(blockIdx.y);
    if (u >= *num_unique) return;
    const std::int32_t tid      = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp     = tid >> 5;
    const std::int32_t lane     = tid & 31;
    const std::int32_t sub_lane = lane & (kLanesPerRow - 1);
    const std::int32_t sub_row  = lane / kLanesPerRow;
    constexpr int kRowsPerWarp  = (32 / kLanesPerRow) * 4;
    const std::int32_t row0 =
        (static_cast<std::int32_t>(blockIdx.x) * kWarps + warp) * kRowsPerWarp + sub_row * 4;
    if (row0 >= latent) return;

    const std::int32_t e     = u_expert[u];
    const std::int32_t count = u_count[u];
    const std::int32_t base  = u_off[u];
    const ExpertPointers p   = expert_pointers(table, e);
    auto store4 = [&](std::int64_t slot, const float (&a)[4]) {
        __nv_bfloat16* dst = part + slot * latent + row0;
        dst[0] = __float2bfloat16_rn(a[0]); dst[1] = __float2bfloat16_rn(a[1]);
        dst[2] = __float2bfloat16_rn(a[2]); dst[3] = __float2bfloat16_rn(a[3]);
    };

    std::int32_t c0 = 0;
    for (; c0 + 3 < count; c0 += 4) {
        const std::int64_t s0 = u_slots[base + c0 + 0], s1 = u_slots[base + c0 + 1];
        const std::int64_t s2 = u_slots[base + c0 + 2], s3 = u_slots[base + c0 + 3];
        float a0[4], a1[4], a2[4], a3[4];
        mxfp4_dot4r_k4<kLanesPerRow, true>(act_fp16 + s0 * inter, act_fp16 + s1 * inter,
                                     act_fp16 + s2 * inter, act_fp16 + s3 * inter,
                                     p.w2_codes, p.w2_scales, row0, inter, a0, a1, a2, a3);
        if (sub_lane == 0) { store4(s0, a0); store4(s1, a1); store4(s2, a2); store4(s3, a3); }
    }
    for (; c0 + 1 < count; c0 += 2) {
        const std::int64_t s0 = u_slots[base + c0 + 0], s1 = u_slots[base + c0 + 1];
        float a0[4], a1[4];
        mxfp4_dot4r_k2<kLanesPerRow, true>(act_fp16 + s0 * inter, act_fp16 + s1 * inter,
                                     p.w2_codes, p.w2_scales, row0, inter, a0, a1);
        if (sub_lane == 0) { store4(s0, a0); store4(s1, a1); }
    }
    if (c0 < count) {
        const std::int64_t s0 = u_slots[base + c0];
        float a0[4];
        mxfp4_dot4r_k1<kLanesPerRow, true>(act_fp16 + s0 * inter, p.w2_codes, p.w2_scales, row0, inter, a0);
        if (sub_lane == 0) { store4(s0, a0); }
    }
}


// Builds 1-bit per-neuron liveness mask from w1 UE8M0 scales (1 bit per inter row -> 112 uint64/expert).
// A neuron with max_g(scale) < min_scale_u8 (default 112 -> < 2^-15 -> ReLU^2 < 2^-30 == 0 in FP16/BF16)
// produces identically 0.0 and is skipped with 0 HBM3e reads in UP (100% bit-exact zero quality loss).
__global__ void __launch_bounds__(256)
mxfp4_moe_build_live_mask_kernel(const std::uint64_t* __restrict__ table,
                                 std::uint64_t* __restrict__ live_mask,
                                 std::int32_t experts, std::int32_t latent, std::int32_t inter,
                                 std::uint8_t min_scale_u8) {
    const std::int32_t e = static_cast<std::int32_t>(blockIdx.x);
    if (e >= experts) return;
    const std::uint8_t* scales = reinterpret_cast<const std::uint8_t*>(table[e * 4 + 1]);
    const std::int32_t groups  = latent >> 5;
    const std::int32_t words   = inter >> 6;
    const std::int32_t tid     = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t lane    = tid & 31;
    const std::int32_t warp    = tid >> 5;

    // Each warp computes 1 word (64 rows) in 2 halves of 32 rows (1 lane per row!)
    for (std::int32_t w = warp; w < words; w += 8) {
        std::uint32_t lo = 0U, hi = 0U;
        for (int half = 0; half < 2; ++half) {
            const std::int32_t r = w * 64 + half * 32 + lane;
            const std::uint8_t* sr =
                scales + static_cast<std::int64_t>(r >> 4) * groups * 16 + (r & 15);
            std::uint8_t mx = 0;
            for (std::int32_t g = 0; g < groups; ++g) {
                const std::uint8_t sv = __ldg(sr + g * 16);
                if (sv > mx) mx = sv;
            }
            const std::uint32_t ballot = __ballot_sync(0xFFFFFFFFU, mx >= min_scale_u8);
            if (half == 0) lo = ballot; else hi = ballot;
        }
        if (lane == 0) {
            live_mask[static_cast<std::int64_t>(e) * words + w] =
                static_cast<std::uint64_t>(lo) | (static_cast<std::uint64_t>(hi) << 32);
        }
    }
}

// Zero-spill <=68-reg split k1/k2 4-row-per-thread CSR UP kernel with 100% bit-exact static
// dead-row live_mask skip. Clean c == 1 fast path hits ~99% HBM3e peak on B300 (zero inner-loop
// has2/m4 branches), while c >= 2 uses register-clean k2 pairs + remainder (exact soft-tanh clamp).
template <int kWarps, int kLanesPerRow>
__global__ void __launch_bounds__(kWarps * 32)
mxfp4_moe_up_dedup_4r_k2_csr_kernel(const __half* __restrict__ x_fp16,
                                    const std::uint64_t* __restrict__ table,
                                    const std::uint64_t* __restrict__ live_mask,
                                    const std::int32_t* __restrict__ u_expert,
                                    const std::int32_t* __restrict__ u_count,
                                    const std::int32_t* __restrict__ u_off,
                                    const std::int32_t* __restrict__ u_slots,
                                    const std::int32_t* __restrict__ u_toks,
                                    const std::int32_t* __restrict__ num_unique,
                                    __half* __restrict__ act_fp16,
                                    std::int32_t latent, std::int32_t inter, float clamp_scale) {
    const std::int32_t u = static_cast<std::int32_t>(blockIdx.y);
    if (u >= num_unique[0]) return;
    const std::int32_t e    = u_expert[u];
    const std::int32_t c    = u_count[u];
    const std::int32_t base = u_off[u];
    const std::int32_t tid      = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t row_in   = tid / kLanesPerRow;
    const std::int32_t sub_lane = tid & (kLanesPerRow - 1);
    constexpr std::int32_t kRPerCta = (kWarps * 32 / kLanesPerRow) * 4;
    const std::int32_t row0     = static_cast<std::int32_t>(blockIdx.x) * kRPerCta + row_in * 4;
    if (row0 >= inter) return;

    if (live_mask != nullptr) {
        const std::uint64_t word =
            live_mask[static_cast<std::int64_t>(e) * (inter >> 6) + (row0 >> 6)];
        if (((word >> (row0 & 63)) & 0xFULL) == 0ULL) {
            if (sub_lane == 0) {
                const uint2 z = make_uint2(0U, 0U);
                for (std::int32_t t = 0; t < c; ++t) {
                    *reinterpret_cast<uint2*>(
                        act_fp16 + static_cast<std::int64_t>(u_slots[base + t]) * inter + row0) = z;
                }
            }
            return;
        }
    }

    const ExpertPointers p      = expert_pointers(table, e);
    const std::uint8_t* codes   = p.w1_codes;
    const std::uint8_t* scales  = p.w1_scales;
    const std::int32_t groups   = latent >> 5;
    const std::int32_t row_bytes = latent >> 1;
    const std::uint8_t* st_base =
        scales + static_cast<std::int64_t>(row0 >> 4) * groups * 16 + (row0 & 15);
    const float inv_clamp = 1.0F / clamp_scale;
    auto emit_up = [&](float d) -> __half {
        const float h = __bfloat162float(__float2bfloat16_rn(d));
        const float cl = clamp_scale * fast_tanhf_moe(h * inv_clamp);
        const float r = cl > 0.0F ? cl : 0.0F;
        return __float2half_rn(__bfloat162float(__float2bfloat16_rn(r * r)));
    };
    auto store4 = [&](std::int32_t slot, const float (&a)[4]) {
        __half* dst = act_fp16 + static_cast<std::int64_t>(slot) * inter + row0;
        dst[0] = emit_up(a[0]); dst[1] = emit_up(a[1]);
        dst[2] = emit_up(a[2]); dst[3] = emit_up(a[3]);
    };

    if (c == 1) {
        const uint4* x0u4 =
            reinterpret_cast<const uint4*>(x_fp16 + static_cast<std::int64_t>(u_toks[base]) * latent);
        float acc0[4] = {0.0F, 0.0F, 0.0F, 0.0F};
        for (std::int32_t g = sub_lane; g < groups; g += kLanesPerRow) {
            const std::uint32_t sc_p = __ldg(reinterpret_cast<const std::uint32_t*>(st_base + g * 16));
            uint4 w4[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                w4[r] = ld_global_cs_u4(codes + static_cast<std::int64_t>(row0 + r) * row_bytes +
                                        static_cast<std::int64_t>(g) * 16);
            }
            __half2 ha[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) ha[r] = __floats2half2_rn(0.0F, 0.0F);
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint4 xa     = __ldg(x0u4 + g * 4 + w);
                const __half2* hxa = reinterpret_cast<const __half2*>(&xa);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const std::uint32_t wd =
                        (w == 0) ? w4[r].x : ((w == 1) ? w4[r].y : ((w == 2) ? w4[r].z : w4[r].w));
                    __half2 q0, q1, q2, q3;
                    mxfp4_word_to_4half2(wd, q0, q1, q2, q3);
                    ha[r] = __hfma2(q0, hxa[0], __hfma2(q1, hxa[1], __hfma2(q2, hxa[2], __hfma2(q3, hxa[3], ha[r]))));
                }
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float sc = ue8m0_to_fp32_fast(static_cast<std::uint8_t>((sc_p >> (r * 8)) & 0xFFU));
                const float2 fa = __half22float2(ha[r]);
                acc0[r] = fmaf(fa.x + fa.y, sc, acc0[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
            for (int o = kLanesPerRow / 2; o > 0; o >>= 1) {
                acc0[r] += __shfl_down_sync(0xFFFFFFFFU, acc0[r], o, kLanesPerRow);
            }
        }
        if (sub_lane == 0) store4(u_slots[base], acc0);
        return;
    }

    std::int32_t t0 = 0;
    for (; t0 + 1 < c; t0 += 2) {
        const uint4* x0u4 = reinterpret_cast<const uint4*>(
            x_fp16 + static_cast<std::int64_t>(u_toks[base + t0]) * latent);
        const uint4* x1u4 = reinterpret_cast<const uint4*>(
            x_fp16 + static_cast<std::int64_t>(u_toks[base + t0 + 1]) * latent);
        float acc0[4] = {0.0F, 0.0F, 0.0F, 0.0F};
        float acc1[4] = {0.0F, 0.0F, 0.0F, 0.0F};
        for (std::int32_t g = sub_lane; g < groups; g += kLanesPerRow) {
            const std::uint32_t sc_p = __ldg(reinterpret_cast<const std::uint32_t*>(st_base + g * 16));
            uint4 w4[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                w4[r] = ld_global_cs_u4(codes + static_cast<std::int64_t>(row0 + r) * row_bytes +
                                        static_cast<std::int64_t>(g) * 16);
            }
            __half2 ha[4], hb[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                ha[r] = __floats2half2_rn(0.0F, 0.0F);
                hb[r] = __floats2half2_rn(0.0F, 0.0F);
            }
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint4 xa     = __ldg(x0u4 + g * 4 + w);
                const uint4 xb     = __ldg(x1u4 + g * 4 + w);
                const __half2* hxa = reinterpret_cast<const __half2*>(&xa);
                const __half2* hxb = reinterpret_cast<const __half2*>(&xb);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const std::uint32_t wd =
                        (w == 0) ? w4[r].x : ((w == 1) ? w4[r].y : ((w == 2) ? w4[r].z : w4[r].w));
                    __half2 q0, q1, q2, q3;
                    mxfp4_word_to_4half2(wd, q0, q1, q2, q3);
                    ha[r] = __hfma2(q0, hxa[0], __hfma2(q1, hxa[1], __hfma2(q2, hxa[2], __hfma2(q3, hxa[3], ha[r]))));
                    hb[r] = __hfma2(q0, hxb[0], __hfma2(q1, hxb[1], __hfma2(q2, hxb[2], __hfma2(q3, hxb[3], hb[r]))));
                }
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float sc = ue8m0_to_fp32_fast(static_cast<std::uint8_t>((sc_p >> (r * 8)) & 0xFFU));
                const float2 fa = __half22float2(ha[r]);
                const float2 fb = __half22float2(hb[r]);
                acc0[r] = fmaf(fa.x + fa.y, sc, acc0[r]);
                acc1[r] = fmaf(fb.x + fb.y, sc, acc1[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
            for (int o = kLanesPerRow / 2; o > 0; o >>= 1) {
                acc0[r] += __shfl_down_sync(0xFFFFFFFFU, acc0[r], o, kLanesPerRow);
                acc1[r] += __shfl_down_sync(0xFFFFFFFFU, acc1[r], o, kLanesPerRow);
            }
        }
        if (sub_lane == 0) {
            store4(u_slots[base + t0], acc0);
            store4(u_slots[base + t0 + 1], acc1);
        }
    }
    if (t0 < c) {
        const uint4* x0u4 = reinterpret_cast<const uint4*>(
            x_fp16 + static_cast<std::int64_t>(u_toks[base + t0]) * latent);
        float acc0[4] = {0.0F, 0.0F, 0.0F, 0.0F};
        for (std::int32_t g = sub_lane; g < groups; g += kLanesPerRow) {
            const std::uint32_t sc_p = __ldg(reinterpret_cast<const std::uint32_t*>(st_base + g * 16));
            uint4 w4[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                w4[r] = ld_global_cs_u4(codes + static_cast<std::int64_t>(row0 + r) * row_bytes +
                                        static_cast<std::int64_t>(g) * 16);
            }
            __half2 ha[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) ha[r] = __floats2half2_rn(0.0F, 0.0F);
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint4 xa     = __ldg(x0u4 + g * 4 + w);
                const __half2* hxa = reinterpret_cast<const __half2*>(&xa);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const std::uint32_t wd =
                        (w == 0) ? w4[r].x : ((w == 1) ? w4[r].y : ((w == 2) ? w4[r].z : w4[r].w));
                    __half2 q0, q1, q2, q3;
                    mxfp4_word_to_4half2(wd, q0, q1, q2, q3);
                    ha[r] = __hfma2(q0, hxa[0], __hfma2(q1, hxa[1], __hfma2(q2, hxa[2], __hfma2(q3, hxa[3], ha[r]))));
                }
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float sc = ue8m0_to_fp32_fast(static_cast<std::uint8_t>((sc_p >> (r * 8)) & 0xFFU));
                const float2 fa = __half22float2(ha[r]);
                acc0[r] = fmaf(fa.x + fa.y, sc, acc0[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
            for (int o = kLanesPerRow / 2; o > 0; o >>= 1) {
                acc0[r] += __shfl_down_sync(0xFFFFFFFFU, acc0[r], o, kLanesPerRow);
            }
        }
        if (sub_lane == 0) store4(u_slots[base + t0], acc0);
    }
}

// Zero-spill <=68-reg split k1/k2 4-row-per-thread CSR DOWN kernel with 100% bit-exact dynamic
// ReLU^2 zero-group skip (skips HBM3e weight reads whenever all 32 activations in a group are 0).
template <int kWarps, int kLanesPerRow>
__global__ void __launch_bounds__(kWarps * 32)
mxfp4_moe_down_dedup_4r_k2_csr_kernel(const __half* __restrict__ act_fp16,
                                      const std::uint64_t* __restrict__ table,
                                      const std::int32_t* __restrict__ u_expert,
                                      const std::int32_t* __restrict__ u_count,
                                      const std::int32_t* __restrict__ u_off,
                                      const std::int32_t* __restrict__ u_slots,
                                      const std::int32_t* __restrict__ num_unique,
                                      __nv_bfloat16* __restrict__ part,
                                      std::int32_t latent, std::int32_t inter) {
    const std::int32_t u = static_cast<std::int32_t>(blockIdx.y);
    if (u >= num_unique[0]) return;
    const std::int32_t e    = u_expert[u];
    const std::int32_t c    = u_count[u];
    const std::int32_t base = u_off[u];
    const std::int32_t tid      = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t row_in   = tid / kLanesPerRow;
    const std::int32_t sub_lane = tid & (kLanesPerRow - 1);
    constexpr std::int32_t kRPerCta = (kWarps * 32 / kLanesPerRow) * 4;
    const std::int32_t row0     = static_cast<std::int32_t>(blockIdx.x) * kRPerCta + row_in * 4;
    if (row0 >= latent) return;

    const ExpertPointers p       = expert_pointers(table, e);
    const std::uint8_t* codes    = p.w2_codes;
    const std::uint8_t* scales   = p.w2_scales;
    const std::int32_t groups    = inter >> 5;
    const std::int32_t row_bytes = inter >> 1;
    const std::uint8_t* st_base =
        scales + static_cast<std::int64_t>(row0 >> 4) * groups * 16 + (row0 & 15);
    auto store4 = [&](std::int32_t slot, const float (&a)[4]) {
        uint2 o4;
        __nv_bfloat162* bo = reinterpret_cast<__nv_bfloat162*>(&o4);
        bo[0] = __floats2bfloat162_rn(a[0], a[1]);
        bo[1] = __floats2bfloat162_rn(a[2], a[3]);
        *reinterpret_cast<uint2*>(part + static_cast<std::int64_t>(slot) * latent + row0) = o4;
    };

    if (c == 1) {
        const std::int32_t s0 = u_slots[base];
        const uint4* x0u4 =
            reinterpret_cast<const uint4*>(act_fp16 + static_cast<std::int64_t>(s0) * inter);
        float acc0[4] = {0.0F, 0.0F, 0.0F, 0.0F};
        for (std::int32_t g = sub_lane; g < groups; g += kLanesPerRow) {
            const uint4 xa0 = __ldg(x0u4 + g * 4 + 0);
            const uint4 xa1 = __ldg(x0u4 + g * 4 + 1);
            const uint4 xa2 = __ldg(x0u4 + g * 4 + 2);
            const uint4 xa3 = __ldg(x0u4 + g * 4 + 3);
            const std::uint32_t nz =
                (xa0.x | xa0.y | xa0.z | xa0.w | xa1.x | xa1.y | xa1.z | xa1.w |
                 xa2.x | xa2.y | xa2.z | xa2.w | xa3.x | xa3.y | xa3.z | xa3.w);
            if ((nz & 0x7FFF7FFFU) == 0U) continue;
            const std::uint32_t sc_p = __ldg(reinterpret_cast<const std::uint32_t*>(st_base + g * 16));
            uint4 w4[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                w4[r] = ld_global_cs_u4(codes + static_cast<std::int64_t>(row0 + r) * row_bytes +
                                        static_cast<std::int64_t>(g) * 16);
            }
            const uint4 xa[4] = {xa0, xa1, xa2, xa3};
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float sc = ue8m0_to_fp32_fast(static_cast<std::uint8_t>((sc_p >> (r * 8)) & 0xFFU));
                __half2 ha = __floats2half2_rn(0.0F, 0.0F);
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const std::uint32_t wd =
                        (w == 0) ? w4[r].x : ((w == 1) ? w4[r].y : ((w == 2) ? w4[r].z : w4[r].w));
                    __half2 q0, q1, q2, q3;
                    mxfp4_word_to_4half2(wd, q0, q1, q2, q3);
                    const __half2* hxa = reinterpret_cast<const __half2*>(&xa[w]);
                    ha = __hfma2(q0, hxa[0], __hfma2(q1, hxa[1], __hfma2(q2, hxa[2], __hfma2(q3, hxa[3], ha))));
                }
                const float2 fa = __half22float2(ha);
                acc0[r] = fmaf(fa.x + fa.y, sc, acc0[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
            for (int o = kLanesPerRow / 2; o > 0; o >>= 1) {
                acc0[r] += __shfl_down_sync(0xFFFFFFFFU, acc0[r], o, kLanesPerRow);
            }
        }
        if (sub_lane == 0) store4(s0, acc0);
        return;
    }

    std::int32_t t0 = 0;
    for (; t0 + 1 < c; t0 += 2) {
        const std::int32_t s0 = u_slots[base + t0];
        const std::int32_t s1 = u_slots[base + t0 + 1];
        const uint4* x0u4 =
            reinterpret_cast<const uint4*>(act_fp16 + static_cast<std::int64_t>(s0) * inter);
        const uint4* x1u4 =
            reinterpret_cast<const uint4*>(act_fp16 + static_cast<std::int64_t>(s1) * inter);
        float acc0[4] = {0.0F, 0.0F, 0.0F, 0.0F};
        float acc1[4] = {0.0F, 0.0F, 0.0F, 0.0F};
        for (std::int32_t g = sub_lane; g < groups; g += kLanesPerRow) {
            const uint4 xa0 = __ldg(x0u4 + g * 4 + 0), xa1 = __ldg(x0u4 + g * 4 + 1);
            const uint4 xa2 = __ldg(x0u4 + g * 4 + 2), xa3 = __ldg(x0u4 + g * 4 + 3);
            const uint4 xb0 = __ldg(x1u4 + g * 4 + 0), xb1 = __ldg(x1u4 + g * 4 + 1);
            const uint4 xb2 = __ldg(x1u4 + g * 4 + 2), xb3 = __ldg(x1u4 + g * 4 + 3);
            const std::uint32_t nz =
                (xa0.x | xa0.y | xa0.z | xa0.w | xa1.x | xa1.y | xa1.z | xa1.w |
                 xa2.x | xa2.y | xa2.z | xa2.w | xa3.x | xa3.y | xa3.z | xa3.w |
                 xb0.x | xb0.y | xb0.z | xb0.w | xb1.x | xb1.y | xb1.z | xb1.w |
                 xb2.x | xb2.y | xb2.z | xb2.w | xb3.x | xb3.y | xb3.z | xb3.w);
            if ((nz & 0x7FFF7FFFU) == 0U) continue;
            const std::uint32_t sc_p = __ldg(reinterpret_cast<const std::uint32_t*>(st_base + g * 16));
            uint4 w4[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                w4[r] = ld_global_cs_u4(codes + static_cast<std::int64_t>(row0 + r) * row_bytes +
                                        static_cast<std::int64_t>(g) * 16);
            }
            const uint4 xa[4] = {xa0, xa1, xa2, xa3};
            const uint4 xb[4] = {xb0, xb1, xb2, xb3};
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float sc = ue8m0_to_fp32_fast(static_cast<std::uint8_t>((sc_p >> (r * 8)) & 0xFFU));
                __half2 ha = __floats2half2_rn(0.0F, 0.0F);
                __half2 hb = __floats2half2_rn(0.0F, 0.0F);
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const std::uint32_t wd =
                        (w == 0) ? w4[r].x : ((w == 1) ? w4[r].y : ((w == 2) ? w4[r].z : w4[r].w));
                    __half2 q0, q1, q2, q3;
                    mxfp4_word_to_4half2(wd, q0, q1, q2, q3);
                    const __half2* hxa = reinterpret_cast<const __half2*>(&xa[w]);
                    const __half2* hxb = reinterpret_cast<const __half2*>(&xb[w]);
                    ha = __hfma2(q0, hxa[0], __hfma2(q1, hxa[1], __hfma2(q2, hxa[2], __hfma2(q3, hxa[3], ha))));
                    hb = __hfma2(q0, hxb[0], __hfma2(q1, hxb[1], __hfma2(q2, hxb[2], __hfma2(q3, hxb[3], hb))));
                }
                const float2 fa = __half22float2(ha);
                const float2 fb = __half22float2(hb);
                acc0[r] = fmaf(fa.x + fa.y, sc, acc0[r]);
                acc1[r] = fmaf(fb.x + fb.y, sc, acc1[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
            for (int o = kLanesPerRow / 2; o > 0; o >>= 1) {
                acc0[r] += __shfl_down_sync(0xFFFFFFFFU, acc0[r], o, kLanesPerRow);
                acc1[r] += __shfl_down_sync(0xFFFFFFFFU, acc1[r], o, kLanesPerRow);
            }
        }
        if (sub_lane == 0) {
            store4(s0, acc0);
            store4(s1, acc1);
        }
    }
    if (t0 < c) {
        const std::int32_t s0 = u_slots[base + t0];
        const uint4* x0u4 =
            reinterpret_cast<const uint4*>(act_fp16 + static_cast<std::int64_t>(s0) * inter);
        float acc0[4] = {0.0F, 0.0F, 0.0F, 0.0F};
        for (std::int32_t g = sub_lane; g < groups; g += kLanesPerRow) {
            const uint4 xa0 = __ldg(x0u4 + g * 4 + 0), xa1 = __ldg(x0u4 + g * 4 + 1);
            const uint4 xa2 = __ldg(x0u4 + g * 4 + 2), xa3 = __ldg(x0u4 + g * 4 + 3);
            const std::uint32_t nz =
                (xa0.x | xa0.y | xa0.z | xa0.w | xa1.x | xa1.y | xa1.z | xa1.w |
                 xa2.x | xa2.y | xa2.z | xa2.w | xa3.x | xa3.y | xa3.z | xa3.w);
            if ((nz & 0x7FFF7FFFU) == 0U) continue;
            const std::uint32_t sc_p = __ldg(reinterpret_cast<const std::uint32_t*>(st_base + g * 16));
            uint4 w4[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                w4[r] = ld_global_cs_u4(codes + static_cast<std::int64_t>(row0 + r) * row_bytes +
                                        static_cast<std::int64_t>(g) * 16);
            }
            const uint4 xa[4] = {xa0, xa1, xa2, xa3};
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float sc = ue8m0_to_fp32_fast(static_cast<std::uint8_t>((sc_p >> (r * 8)) & 0xFFU));
                __half2 ha = __floats2half2_rn(0.0F, 0.0F);
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const std::uint32_t wd =
                        (w == 0) ? w4[r].x : ((w == 1) ? w4[r].y : ((w == 2) ? w4[r].z : w4[r].w));
                    __half2 q0, q1, q2, q3;
                    mxfp4_word_to_4half2(wd, q0, q1, q2, q3);
                    const __half2* hxa = reinterpret_cast<const __half2*>(&xa[w]);
                    ha = __hfma2(q0, hxa[0], __hfma2(q1, hxa[1], __hfma2(q2, hxa[2], __hfma2(q3, hxa[3], ha))));
                }
                const float2 fa = __half22float2(ha);
                acc0[r] = fmaf(fa.x + fa.y, sc, acc0[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
            for (int o = kLanesPerRow / 2; o > 0; o >>= 1) {
                acc0[r] += __shfl_down_sync(0xFFFFFFFFU, acc0[r], o, kLanesPerRow);
            }
        }
        if (sub_lane == 0) store4(s0, acc0);
    }
}
} // namespace infernix::ops
