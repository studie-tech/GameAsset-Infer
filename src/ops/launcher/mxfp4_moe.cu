// infernix::ops - NemoChonk latent MoE launcher (decode/verify dedup + prefill BF16/OMMA A4).
#include "ops/launcher/mxfp4_moe.h"

#include "ops/kernel/mxfp4_moe.cuh"
#include "ops/kernel/mxfp4_moe_prefill.cuh"
#include "ops/kernel/mxfp4_moe_prefill_tcg5.cuh"
#include <cuda.h>
#include "core/device.h"
#include "core/pdl.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace infernix::ops::detail {
namespace {


const std::uint64_t* get_or_build_live_mask(const void* table_ptr, std::int32_t experts,
                                            std::int32_t latent, std::int32_t inter,
                                            cudaStream_t stream) {
    static const bool s_enabled = []() {
        const char* e = std::getenv("INFERNIX_MOE_LIVE_MASK");
        return (e == nullptr || e[0] != '0');
    }();
    if (!s_enabled || current_device_sm_count() <= 64 || (inter & 63) != 0 || (latent & 31) != 0 ||
        experts < 128 || inter < 4096 || table_ptr == nullptr) {
        return nullptr;
    }
    struct Key {
        const void* ptr;
        std::int32_t e, l, i;
        bool operator==(const Key& o) const { return ptr == o.ptr && e == o.e && l == o.l && i == o.i; }
    };
    struct KeyHash {
        std::size_t operator()(const Key& k) const {
            return reinterpret_cast<std::uintptr_t>(k.ptr) ^ (static_cast<std::size_t>(k.e) << 1) ^
                   (static_cast<std::size_t>(k.i) << 17);
        }
    };
    static std::mutex s_mu;
    static std::unordered_map<Key, std::uint64_t*, KeyHash> s_cache;
    const Key key{table_ptr, experts, latent, inter};
    {
        std::lock_guard<std::mutex> lk(s_mu);
        auto it = s_cache.find(key);
        if (it != s_cache.end()) return it->second;
    }
    // Never cudaMalloc inside CUDA graph capture! Warmup builds the cache for all layers first.
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    const std::size_t words = static_cast<std::size_t>(experts) * static_cast<std::size_t>(inter >> 6);
    std::uint64_t* d_mask = nullptr;
    if (cudaMalloc(&d_mask, words * sizeof(std::uint64_t)) != cudaSuccess) {
        return nullptr;
    }
    // Build on the calling stream so it's ordered before the kernel; min_scale_u8=112 -> < 2^-15 -> ReLU^2 < 2^-30 == 0.
    mxfp4_moe_build_live_mask_kernel<<<static_cast<std::uint32_t>(experts), 256, 0, stream>>>(
        static_cast<const std::uint64_t*>(table_ptr), d_mask, experts, latent, inter, 112U);
    if (cudaGetLastError() != cudaSuccess) {
        cudaFree(d_mask);
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(s_mu);
    auto [it, inserted] = s_cache.emplace(key, d_mask);
    if (!inserted) {
        cudaFree(d_mask);
        return it->second;
    }
    return d_mask;
}

float parse_draft_prune_env() {
    const char* s = std::getenv("INFERNIX_DRAFT_EXPERT_PRUNE");
    if (s == nullptr || s[0] == '\0') return 0.0F;
    const float v = std::strtof(s, nullptr);
    return (v > 0.0F && v < 1.0F) ? v : 0.0F;
}

std::int32_t parse_draft_budget_env() {
    const char* s = std::getenv("INFERNIX_DRAFT_EXPERT_BUDGET");
    if (s == nullptr || s[0] == '\0') return -1;
    char* end    = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (end == s || v < 0 || v > 1024) return -1;
    return static_cast<std::int32_t>(v);
}

std::int32_t parse_draft_lead_experts_env() {
    const char* s = std::getenv("INFERNIX_DRAFT_LEAD_EXPERTS");
    if (s == nullptr || s[0] == '\0') return 4;
    char* end    = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (end == s || v < 1 || v > 10) return 4;
    return static_cast<std::int32_t>(v);
}

int prefill_moe_a4_env_override() {
    static const int mode = [] {
        const char* s = std::getenv("INFERNIX_PREFILL_MOE_A4");
        if (s == nullptr || s[0] == '\0') return -1;
        return s[0] == '1' ? 1 : 0;
    }();
    return mode;
}

int prefill_moe_tcg5_env_override() {
    static const int mode = [] {
        const char* s = std::getenv("INFERNIX_PREFILL_MOE_TCG5");
        if (s == nullptr || s[0] == '\0') return -1;
        return s[0] == '0' ? 0 : 1;
    }();
    return mode;
}

} // namespace

void mxfp4_moe_batch_launch(const Tensor& x, const Tensor& idx, const Tensor& wt,
                            const Tensor& table, std::int32_t experts, std::int32_t topk,
                            std::int32_t latent, std::int32_t inter, float clamp_scale,
                            Tensor& act, Tensor& part, Tensor& acc, cudaStream_t stream,
                            WorkspaceArena* workspace, bool allow_draft_prune,
                            std::uint64_t base_token_mask, float route_scale,
                            const Tensor* rmsnorm_weight, float rmsnorm_eps,
                            Tensor* normed_out, bool causal_decay, std::int32_t batch_lanes,
                            std::uint64_t lead_token_mask, bool allow_a4) {
    constexpr std::int32_t kWarps      = 8;
    constexpr std::int32_t kRowsPerCta = kWarps * 4; // 4 rows/warp (8 lanes/row)
    constexpr std::int32_t kThreads    = 32 * kWarps;
    const std::int32_t tokens          = x.ne[1];
    const std::int32_t total           = topk * tokens;

    const std::uint64_t* live_mask_all =
        (current_device_sm_count() > 64 && (inter % 64 == 0) && (latent % 32 == 0))
            ? get_or_build_live_mask(table.data, experts, latent, inter, stream)
            : nullptr;

    static const float s_draft_prune_top = parse_draft_prune_env();
    const float draft_prune_cutoff_top =
        (allow_draft_prune && s_draft_prune_top > 0.0F) ? (s_draft_prune_top * route_scale) : 0.0F;
    if (current_device_sm_count() > 64 && workspace != nullptr && tokens > 1 && tokens <= 64 &&
        total <= 640 && experts <= 512 && draft_prune_cutoff_top <= 0.0F &&
        (inter % 16 == 0) && (latent % 16 == 0)) {
        auto scope               = workspace->scope();
        const std::int32_t max_u = std::min(total, experts);
        Tensor wt_eff            = workspace->alloc(DType::FP32, {topk, tokens});
        Tensor u_expert          = workspace->alloc(DType::I32, {max_u});
        Tensor u_count           = workspace->alloc(DType::I32, {max_u});
        Tensor u_off             = workspace->alloc(DType::I32, {max_u});
        Tensor u_slots           = workspace->alloc(DType::I32, {total});
        Tensor u_toks            = workspace->alloc(DType::I32, {total});
        Tensor num_unique        = workspace->alloc(DType::I32, {1});

        const pdl::LaunchConfig grp_cfg{dim3(1), dim3(256), 0, stream};
        CUDA_CHECK(pdl::launch_with(
            pdl::Dependency::Serialized, grp_cfg, mxfp4_moe_group_fast_csr_kernel,
            static_cast<const std::int32_t*>(idx.data),
            static_cast<const float*>(wt.data),
            static_cast<float*>(wt_eff.data),
            static_cast<std::int32_t*>(u_expert.data),
            static_cast<std::int32_t*>(u_count.data),
            static_cast<std::int32_t*>(u_off.data),
            static_cast<std::int32_t*>(u_slots.data),
            static_cast<std::int32_t*>(u_toks.data),
            static_cast<std::int32_t*>(num_unique.data), experts, topk, tokens));

        Tensor x_fp16          = workspace->alloc(DType::FP16, {latent, tokens});
        const std::int32_t xu4 = (latent * tokens) >> 3;
        const pdl::LaunchConfig cvt_cfg{
            dim3(static_cast<std::uint32_t>((xu4 + 255) / 256)), dim3(256), 0, stream};
        CUDA_CHECK(pdl::launch_with(
            pdl::Dependency::Serialized, cvt_cfg, mxfp4_bf16_to_half_kernel,
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<__half*>(x_fp16.data), xu4));

        constexpr std::int32_t kWUp = 4, kLUp = 8, kRUp = kWUp * (32 / kLUp) * 4;
        const pdl::LaunchConfig up_cfg{
            dim3(static_cast<std::uint32_t>((inter + kRUp - 1) / kRUp),
                 static_cast<std::uint32_t>(max_u)),
            dim3(kWUp * 32), 0, stream};
        constexpr std::int32_t kWDn = 4, kLDn = 16, kRDn = kWDn * (32 / kLDn) * 4;
        const pdl::LaunchConfig down_cfg{
            dim3(static_cast<std::uint32_t>((latent + kRDn - 1) / kRDn),
                 static_cast<std::uint32_t>(max_u)),
            dim3(kWDn * 32), 0, stream};
        CUDA_CHECK(pdl::launch_with(
            pdl::Dependency::Serialized, up_cfg, mxfp4_moe_up_dedup_4r_k2_csr_kernel<kWUp, kLUp>,
            static_cast<const __half*>(x_fp16.data),
            static_cast<const std::uint64_t*>(table.data), live_mask_all,
            static_cast<const std::int32_t*>(u_expert.data),
            static_cast<const std::int32_t*>(u_count.data),
            static_cast<const std::int32_t*>(u_off.data),
            static_cast<const std::int32_t*>(u_slots.data),
            static_cast<const std::int32_t*>(u_toks.data),
            static_cast<const std::int32_t*>(num_unique.data),
            static_cast<__half*>(act.data), latent, inter, clamp_scale));
        CUDA_CHECK(pdl::launch_with(
            pdl::Dependency::Serialized, down_cfg, mxfp4_moe_down_dedup_4r_k2_csr_kernel<kWDn, kLDn>,
            static_cast<const __half*>(act.data),
            static_cast<const std::uint64_t*>(table.data),
            static_cast<const std::int32_t*>(u_expert.data),
            static_cast<const std::int32_t*>(u_count.data),
            static_cast<const std::int32_t*>(u_off.data),
            static_cast<const std::int32_t*>(u_slots.data),
            static_cast<const std::int32_t*>(num_unique.data),
            static_cast<__nv_bfloat16*>(part.data), latent, inter));

        const pdl::LaunchConfig reduce_cfg{
            dim3(static_cast<std::uint32_t>((latent + 255) / 256),
                 static_cast<std::uint32_t>(tokens)),
            dim3(256), 0, stream};
        CUDA_CHECK(pdl::launch_with(
            pdl::Dependency::Serialized, reduce_cfg, mxfp4_moe_reduce_kernel,
            static_cast<const __nv_bfloat16*>(part.data),
            static_cast<const float*>(wt_eff.data),
            static_cast<float*>(acc.data), latent, topk));
        return;
    }

    constexpr std::int32_t kInterTile = 1024;
    const std::int32_t max_chunk      = (tokens <= 4) ? 4 : ((tokens <= 8) ? 8 : 12);
    const std::int32_t down_max_chunk = (tokens <= 4) ? 4 : 8;
    const std::size_t up_dedup_smem   = static_cast<std::size_t>(max_chunk) * latent * sizeof(__half);
    const std::size_t down_dedup_smem =
        static_cast<std::size_t>(down_max_chunk) * std::min<std::int32_t>(kInterTile, inter) * sizeof(__half);
    const std::int32_t max_dedup_toks = (experts <= 1024) ? 32 : 16;
    const std::int32_t slot_stride    = max_dedup_toks;
    const bool total_ok = (experts <= 1024) ? (total <= 320) : (total <= 160);
    const bool use_dedup =
        (workspace != nullptr) && (tokens > 1) && (tokens <= max_dedup_toks) && (topk <= 64) &&
        total_ok && (up_dedup_smem <= 49152) && (down_dedup_smem <= 49152);

    if (use_dedup) {
        static const float s_draft_prune         = parse_draft_prune_env();
        static const std::int32_t s_draft_budget = parse_draft_budget_env();
        static const std::int32_t s_lead_experts = parse_draft_lead_experts_env();
        const float draft_prune_cutoff =
            (allow_draft_prune && s_draft_prune > 0.0F) ? (s_draft_prune * route_scale) : 0.0F;
        const std::int32_t lanes_clamped = std::max<std::int32_t>(1, batch_lanes);
        const std::int32_t draft_expert_budget =
            (allow_draft_prune && s_draft_budget >= 0)
                ? (s_draft_budget + (lanes_clamped - 1))
                : -1;
        const std::uint64_t eff_lead_mask = allow_draft_prune ? lead_token_mask : 0ULL;
        // Root-coalesced multi-lane draft budgeting: 100% of cross-lane root-woken experts
        // (s_has_base[e] == 1) remain free for all draft columns; scale marginal lead_experts
        // down with batch concurrency to bound draft-only LPDDR5X reads at c=2..4.
        const std::int32_t eff_lead_experts =
            (lanes_clamped >= 3) ? std::min<std::int32_t>(s_lead_experts, 2)
                                 : ((lanes_clamped == 2) ? std::min<std::int32_t>(s_lead_experts, 3)
                                                         : s_lead_experts);

        auto scope        = workspace->scope();
        Tensor wt_eff     = workspace->alloc(DType::FP32, {topk, tokens});
        Tensor u_expert   = workspace->alloc(DType::I32, {total});
        Tensor u_count    = workspace->alloc(DType::I32, {total});
        Tensor u_slots    = workspace->alloc(DType::I32, {total * slot_stride});
        Tensor u_toks     = workspace->alloc(DType::I32, {total * slot_stride});
        Tensor num_unique = workspace->alloc(DType::I32, {1});

        if (experts <= 1024) {
            const pdl::LaunchConfig grp_cfg{dim3(1), dim3(256), 0, stream};
            CUDA_CHECK(pdl::launch_with(
                pdl::Dependency::Serialized, grp_cfg, mxfp4_moe_group_small_fast_kernel,
                static_cast<const std::int32_t*>(idx.data),
                static_cast<const float*>(wt.data),
                static_cast<float*>(wt_eff.data),
                static_cast<std::int32_t*>(u_expert.data),
                static_cast<std::int32_t*>(u_count.data),
                static_cast<std::int32_t*>(u_slots.data),
                static_cast<std::int32_t*>(u_toks.data),
                static_cast<std::int32_t*>(num_unique.data), experts, topk, tokens,
                draft_prune_cutoff, draft_expert_budget, base_token_mask, eff_lead_mask,
                eff_lead_experts, route_scale, causal_decay));
        } else {
            const pdl::LaunchConfig grp_cfg{dim3(1), dim3(32), 0, stream};
            CUDA_CHECK(pdl::launch_with(
                pdl::Dependency::Serialized, grp_cfg, mxfp4_moe_group_small_kernel,
                static_cast<const std::int32_t*>(idx.data),
                static_cast<const float*>(wt.data),
                static_cast<float*>(wt_eff.data),
                static_cast<std::int32_t*>(u_expert.data),
                static_cast<std::int32_t*>(u_count.data),
                static_cast<std::int32_t*>(u_slots.data),
                static_cast<std::int32_t*>(u_toks.data),
                static_cast<std::int32_t*>(num_unique.data), experts, topk, tokens,
                draft_prune_cutoff, draft_expert_budget, base_token_mask, eff_lead_mask,
                eff_lead_experts, route_scale, causal_decay));
        }

        static const int s_narrow_a4_env = []() {
            const char* s = std::getenv("INFERNIX_NARROW_MOE_A4");
            if (s == nullptr || s[0] == '\0') return -1;
            return (s[0] == '1') ? 1 : 0;
        }();
        const bool use_narrow_omma =
            ((s_narrow_a4_env >= 0) ? (s_narrow_a4_env == 1) : allow_a4) &&
            (latent % 64 == 0) && (inter % 64 == 0);

        if (use_narrow_omma) {
            Tensor x_codes    = workspace->alloc(DType::U8, {latent >> 1, tokens});
            Tensor x_scales   = workspace->alloc(DType::U8, {latent >> 5, tokens});
            Tensor act_codes  = workspace->alloc(DType::U8, {inter >> 1, total});
            Tensor act_scales = workspace->alloc(DType::U8, {inter >> 5, total});

            const pdl::LaunchConfig qx_cfg{dim3(static_cast<std::uint32_t>(tokens)), dim3(256), 0,
                                           stream};
            CUDA_CHECK(pdl::launch_with(
                pdl::Dependency::Serialized, qx_cfg, mxfp4_quantize_bf16_kernel,
                static_cast<const __nv_bfloat16*>(x.data),
                static_cast<std::uint8_t*>(x_codes.data),
                static_cast<std::uint8_t*>(x_scales.data), latent, tokens));

            constexpr std::int32_t kUpOmmaWarps = 8;
            constexpr std::int32_t kUpOmmaRows  = kUpOmmaWarps * 16; // 128 rows/CTA -> 32 CTAs/exp
            const pdl::LaunchConfig up_cfg{
                dim3(static_cast<std::uint32_t>((inter + kUpOmmaRows - 1) / kUpOmmaRows),
                     static_cast<std::uint32_t>(total)),
                dim3(kUpOmmaWarps * 32), 0, stream};
            CUDA_CHECK(pdl::launch_with(
                pdl::Dependency::Programmatic, up_cfg,
                mxfp4_moe_dedup_omma_kernel<true, kUpOmmaWarps>,
                static_cast<const std::uint8_t*>(x_codes.data),
                static_cast<const std::uint8_t*>(x_scales.data),
                static_cast<const std::uint64_t*>(table.data),
                static_cast<const std::int32_t*>(u_expert.data),
                static_cast<const std::int32_t*>(u_count.data),
                static_cast<const std::int32_t*>(u_slots.data),
                static_cast<const std::int32_t*>(u_toks.data),
                static_cast<const std::int32_t*>(num_unique.data),
                static_cast<std::uint8_t*>(act_codes.data),
                static_cast<std::uint8_t*>(act_scales.data),
                static_cast<__nv_bfloat16*>(nullptr), inter, latent, clamp_scale, slot_stride));

            constexpr std::int32_t kDnOmmaWarps = 4;
            constexpr std::int32_t kDnOmmaRows  = kDnOmmaWarps * 16; // 64 rows/CTA -> 12 CTAs/exp
            const pdl::LaunchConfig down_cfg{
                dim3(static_cast<std::uint32_t>((latent + kDnOmmaRows - 1) / kDnOmmaRows),
                     static_cast<std::uint32_t>(total)),
                dim3(kDnOmmaWarps * 32), 0, stream};
            CUDA_CHECK(pdl::launch_with(
                pdl::Dependency::Programmatic, down_cfg,
                mxfp4_moe_dedup_omma_kernel<false, kDnOmmaWarps>,
                static_cast<const std::uint8_t*>(act_codes.data),
                static_cast<const std::uint8_t*>(act_scales.data),
                static_cast<const std::uint64_t*>(table.data),
                static_cast<const std::int32_t*>(u_expert.data),
                static_cast<const std::int32_t*>(u_count.data),
                static_cast<const std::int32_t*>(u_slots.data),
                static_cast<const std::int32_t*>(u_toks.data),
                static_cast<const std::int32_t*>(num_unique.data),
                static_cast<std::uint8_t*>(nullptr),
                static_cast<std::uint8_t*>(nullptr),
                static_cast<__nv_bfloat16*>(part.data), latent, inter, clamp_scale, slot_stride));
        } else {
            constexpr std::int32_t kUpRowsPerSubWarp = 4;
            constexpr std::int32_t kUpRowsPerCta     = kRowsPerCta * kUpRowsPerSubWarp; // 128 rows/CTA
            const pdl::LaunchConfig up_cfg{
                dim3(static_cast<std::uint32_t>((inter + kUpRowsPerCta - 1) / kUpRowsPerCta),
                     static_cast<std::uint32_t>(total)),
                dim3(kThreads), up_dedup_smem, stream};
            CUDA_CHECK(pdl::launch_with(
                pdl::Dependency::Programmatic, up_cfg,
                (tokens <= 4) ? mxfp4_moe_up_dedup_kernel<kWarps, kUpRowsPerSubWarp, 4>
                              : ((tokens <= 8) ? mxfp4_moe_up_dedup_kernel<kWarps, kUpRowsPerSubWarp, 8>
                                               : mxfp4_moe_up_dedup_kernel<kWarps, kUpRowsPerSubWarp, 12>),
                static_cast<const __nv_bfloat16*>(x.data),
                static_cast<const std::uint64_t*>(table.data),
                static_cast<const std::int32_t*>(u_expert.data),
                static_cast<const std::int32_t*>(u_count.data),
                static_cast<const std::int32_t*>(u_slots.data),
                static_cast<const std::int32_t*>(u_toks.data),
                static_cast<const std::int32_t*>(num_unique.data),
                static_cast<__half*>(act.data), latent, inter, clamp_scale, slot_stride));

            constexpr std::int32_t kDownRowsPerSubWarp = 1;
            constexpr std::int32_t kDownRowsPerCta     = kRowsPerCta * kDownRowsPerSubWarp; // 32 rows/CTA
            const pdl::LaunchConfig down_cfg{
                dim3(static_cast<std::uint32_t>((latent + kDownRowsPerCta - 1) / kDownRowsPerCta),
                     static_cast<std::uint32_t>(total)),
                dim3(kThreads), down_dedup_smem, stream};
            CUDA_CHECK(pdl::launch_with(
                pdl::Dependency::Programmatic, down_cfg,
                (tokens <= 4)
                    ? mxfp4_moe_down_dedup_kernel<kWarps, kDownRowsPerSubWarp, kInterTile, 4>
                    : mxfp4_moe_down_dedup_kernel<kWarps, kDownRowsPerSubWarp, kInterTile, 8>,
                static_cast<const __half*>(act.data),
                static_cast<const std::uint64_t*>(table.data),
                static_cast<const std::int32_t*>(u_expert.data),
                static_cast<const std::int32_t*>(u_count.data),
                static_cast<const std::int32_t*>(u_slots.data),
                static_cast<const std::int32_t*>(num_unique.data),
                static_cast<__nv_bfloat16*>(part.data), latent, inter, slot_stride));
        }

        if (normed_out != nullptr && rmsnorm_weight != nullptr && latent <= 1024) {
            const pdl::LaunchConfig reduce_cfg{dim3(static_cast<std::uint32_t>(tokens)), dim3(256),
                                               0, stream};
            CUDA_CHECK(pdl::launch_with(
                pdl::Dependency::Programmatic, reduce_cfg, mxfp4_moe_reduce_rmsnorm_kernel,
                static_cast<const __nv_bfloat16*>(part.data),
                static_cast<const float*>(wt_eff.data),
                static_cast<const __nv_bfloat16*>(rmsnorm_weight->data),
                static_cast<__nv_bfloat16*>(normed_out->data), latent, topk, rmsnorm_eps));
        } else {
            const pdl::LaunchConfig reduce_cfg{
                dim3(static_cast<std::uint32_t>((latent + 255) / 256),
                     static_cast<std::uint32_t>(tokens)),
                dim3(256), 0, stream};
            CUDA_CHECK(pdl::launch_with(
                pdl::Dependency::Serialized, reduce_cfg, mxfp4_moe_reduce_kernel,
                static_cast<const __nv_bfloat16*>(part.data),
                static_cast<const float*>(wt_eff.data),
                static_cast<float*>(acc.data), latent, topk));
        }
        return;
    }

    if (current_device_sm_count() > 64 && workspace != nullptr && (inter % 16 == 0) &&
        (latent % 16 == 0)) {
        auto scope             = workspace->scope();
        Tensor x_fp16          = workspace->alloc(DType::FP16, {latent, tokens});
        const std::int32_t xu4 = (latent * tokens) >> 3;
        const pdl::LaunchConfig cvt_cfg{
            dim3(static_cast<std::uint32_t>((xu4 + 255) / 256)), dim3(256), 0, stream};
        CUDA_CHECK(pdl::launch_with(
            pdl::Dependency::Serialized, cvt_cfg, mxfp4_bf16_to_half_kernel,
            static_cast<const __nv_bfloat16*>(x.data), static_cast<__half*>(x_fp16.data), xu4));
        constexpr std::int32_t kWUp = 4, kLUp = 16, kRUp = kWUp * (32 / kLUp) * 4;
        const pdl::LaunchConfig up_cfg{
            dim3(static_cast<std::uint32_t>((inter + kRUp - 1) / kRUp),
                 static_cast<std::uint32_t>(topk), static_cast<std::uint32_t>(tokens)),
            dim3(kWUp * 32), 0, stream};
        CUDA_CHECK(pdl::launch_with(
            pdl::Dependency::Serialized, up_cfg, mxfp4_moe_up_4r_t1_kernel<kWUp, kLUp>,
            static_cast<const __half*>(x_fp16.data), static_cast<const std::int32_t*>(idx.data),
            static_cast<const std::uint64_t*>(table.data), static_cast<__half*>(act.data),
            experts, latent, inter, topk, clamp_scale, live_mask_all));
        constexpr std::int32_t kWDn = 4, kLDn = 32, kRDn = kWDn * (32 / kLDn) * 4;
        const pdl::LaunchConfig down_cfg{
            dim3(static_cast<std::uint32_t>((latent + kRDn - 1) / kRDn),
                 static_cast<std::uint32_t>(topk), static_cast<std::uint32_t>(tokens)),
            dim3(kWDn * 32), 0, stream};
        CUDA_CHECK(pdl::launch_with(
            pdl::Dependency::Serialized, down_cfg, mxfp4_moe_down_4r_t1_kernel<kWDn, kLDn>,
            static_cast<const __half*>(act.data), static_cast<const std::int32_t*>(idx.data),
            static_cast<const std::uint64_t*>(table.data), static_cast<__nv_bfloat16*>(part.data),
            experts, latent, inter, topk));
        const pdl::LaunchConfig reduce_cfg{
            dim3(static_cast<std::uint32_t>((latent + 255) / 256), static_cast<std::uint32_t>(tokens)),
            dim3(256), 0, stream};
        CUDA_CHECK(pdl::launch_with(
            pdl::Dependency::Serialized, reduce_cfg, mxfp4_moe_reduce_kernel,
            static_cast<const __nv_bfloat16*>(part.data), static_cast<const float*>(wt.data),
            static_cast<float*>(acc.data), latent, topk));
        return;
    }

    const std::size_t up_smem   = static_cast<std::size_t>(latent) * sizeof(__nv_bfloat16);
    const std::size_t down_smem = static_cast<std::size_t>(inter) * sizeof(__nv_bfloat16);
    const pdl::LaunchConfig up_cfg{
        dim3(static_cast<std::uint32_t>((inter + kRowsPerCta - 1) / kRowsPerCta),
             static_cast<std::uint32_t>(topk), static_cast<std::uint32_t>(tokens)),
        dim3(kThreads), up_smem, stream};
    CUDA_CHECK(pdl::launch_with(pdl::Dependency::Programmatic, up_cfg, mxfp4_moe_up_kernel<kWarps>,
                                static_cast<const __nv_bfloat16*>(x.data),
                                static_cast<const std::int32_t*>(idx.data),
                                static_cast<const std::uint64_t*>(table.data),
                                static_cast<__half*>(act.data), experts, latent, inter,
                                topk, clamp_scale));
    const pdl::LaunchConfig down_cfg{
        dim3(static_cast<std::uint32_t>((latent + kRowsPerCta - 1) / kRowsPerCta),
             static_cast<std::uint32_t>(topk), static_cast<std::uint32_t>(tokens)),
        dim3(kThreads), down_smem, stream};
    CUDA_CHECK(pdl::launch_with(pdl::Dependency::Programmatic, down_cfg,
                                mxfp4_moe_down_kernel<kWarps>,
                                static_cast<const __half*>(act.data),
                                static_cast<const std::int32_t*>(idx.data),
                                static_cast<const std::uint64_t*>(table.data),
                                static_cast<__nv_bfloat16*>(part.data), experts, latent, inter,
                                topk));
    if (normed_out != nullptr && rmsnorm_weight != nullptr && latent <= 1024) {
        const pdl::LaunchConfig reduce_cfg{dim3(static_cast<std::uint32_t>(tokens)), dim3(256), 0,
                                           stream};
        CUDA_CHECK(pdl::launch_with(
            pdl::Dependency::Programmatic, reduce_cfg, mxfp4_moe_reduce_rmsnorm_kernel,
            static_cast<const __nv_bfloat16*>(part.data), static_cast<const float*>(wt.data),
            static_cast<const __nv_bfloat16*>(rmsnorm_weight->data),
            static_cast<__nv_bfloat16*>(normed_out->data), latent, topk, rmsnorm_eps));
    } else {
        const pdl::LaunchConfig reduce_cfg{
            dim3(static_cast<std::uint32_t>((latent + 255) / 256),
                 static_cast<std::uint32_t>(tokens)),
            dim3(256), 0, stream};
        CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, reduce_cfg, mxfp4_moe_reduce_kernel,
                                    static_cast<const __nv_bfloat16*>(part.data),
                                    static_cast<const float*>(wt.data),
                                    static_cast<float*>(acc.data), latent, topk));
    }
}

void mxfp4_moe_prefill_launch(const Tensor& x, const Tensor& idx, const Tensor& wt,
                              const Tensor& table, std::int32_t experts, std::int32_t topk,
                              std::int32_t latent, std::int32_t inter, float clamp_scale,
                              WorkspaceArena& arena, Tensor& acc, cudaStream_t stream,
                              bool allow_a4, bool allow_draft_prune,
                              std::uint64_t base_token_mask, float route_scale,
                              bool causal_decay, std::uint64_t lead_token_mask) {
    const std::int32_t tokens        = x.ne[1];
    const auto* x_base               = static_cast<const __nv_bfloat16*>(x.data);
    const auto* idx_base             = static_cast<const std::int32_t*>(idx.data);
    const auto* wt_base              = static_cast<const float*>(wt.data);
    const auto* tbl                  = static_cast<const std::uint64_t*>(table.data);
    auto* acc_base                   = static_cast<float*>(acc.data);
    static const float s_draft_prune         = parse_draft_prune_env();
    static const std::int32_t s_draft_budget = parse_draft_budget_env();
    static const std::int32_t s_lead_experts = parse_draft_lead_experts_env();
    const float draft_prune_cutoff =
        (allow_draft_prune && s_draft_prune > 0.0F && tokens <= 64)
            ? (s_draft_prune * route_scale)
            : 0.0F;
    const std::int32_t draft_expert_budget =
        (allow_draft_prune && tokens <= 64) ? s_draft_budget : -1;
    const std::uint64_t eff_lead_mask = (allow_draft_prune && tokens <= 64) ? lead_token_mask : 0ULL;
    const int env_a4 = prefill_moe_a4_env_override();
    const bool want_a4 = (env_a4 >= 0) ? (env_a4 == 1) : allow_a4;
    const bool use_a4 = device_has_warp_block_scaled_mma() && want_a4 && (latent % 64 == 0) &&
                        (inter % 64 == 0);
    const int cc = current_device_compute_capability();
    const int env_tcg5 = prefill_moe_tcg5_env_override();
    const bool use_tcg5 = (!use_a4) && (env_tcg5 != 0) && (cc >= 100 && cc < 120) &&
                          (latent % 256 == 0) && (inter % 256 == 0) &&
                          (static_cast<std::size_t>(current_device_max_smem_optin()) >=
                           mxfp4_tcg5_detail::kSmemBytes);
    // A4 OMMA uses 4x smaller act storage (MXFP4) so up to 16384-token chunks fit cleanly and
    // amortize routed expert weight reads across long-context prefills; BF16 path stays at 2048.
    const std::int32_t kMaxChunk = use_a4 ? 32768 : (current_device_sm_count() > 64 ? 8192 : 2048);
    const std::int32_t tile_m =
        use_a4 ? mxfp4_a4_detail::kTileM
               : (use_tcg5 ? mxfp4_tcg5_detail::kTileM : mxfp4_moe_prefill_detail::kTileM);
    if (use_tcg5) {
        static bool tcg5_smem_configured = false;
        if (!tcg5_smem_configured) {
            CUDA_CHECK(cudaFuncSetAttribute(mxfp4_grouped_tcg5_kernel<true>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(mxfp4_tcg5_detail::kSmemBytes)));
            CUDA_CHECK(cudaFuncSetAttribute(mxfp4_grouped_tcg5_kernel<false>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(mxfp4_tcg5_detail::kSmemBytes)));
            tcg5_smem_configured = true;
        }
    }

    for (std::int32_t off = 0; off < tokens; off += kMaxChunk) {
        const std::int32_t chunk     = std::min(kMaxChunk, tokens - off);
        const std::int32_t total     = topk * chunk;
        const std::int32_t max_tiles = std::min(total, (total + tile_m - 1) / tile_m + experts);
        auto scope = arena.scope();
        Tensor expert_offsets = arena.alloc(DType::I32, {experts + 1});
        Tensor sorted_tok     = arena.alloc(DType::I32, {total});
        Tensor tok_to_sorted  = arena.alloc(DType::I32, {total});
        Tensor tile_expert    = arena.alloc(DType::I32, {max_tiles});
        Tensor tile_start     = arena.alloc(DType::I32, {max_tiles});
        Tensor tile_count     = arena.alloc(DType::I32, {max_tiles});
        Tensor total_tiles    = arena.alloc(DType::I32, {1});
        Tensor part           = arena.alloc(DType::BF16, {latent, total});
        const bool chunk_prune =
            (draft_prune_cutoff > 0.0F || draft_expert_budget >= 0) && (off == 0) && (chunk <= 64);
        Tensor wt_eff          = chunk_prune ? arena.alloc(DType::FP32, {topk, chunk}) : Tensor{};

        const auto* x_c   = x_base + static_cast<std::int64_t>(off) * latent;
        const auto* idx_c = idx_base + static_cast<std::int64_t>(off) * topk;
        const auto* wt_c  = wt_base + static_cast<std::int64_t>(off) * topk;
        auto* acc_c       = acc_base + static_cast<std::int64_t>(off) * latent;

        const pdl::LaunchConfig sort_cfg{dim3(1), dim3(512), 0, stream};
        CUDA_CHECK(pdl::launch_with(
            pdl::Dependency::Serialized, sort_cfg, mxfp4_moe_group_sort_kernel, idx_c,
            chunk_prune ? wt_c : static_cast<const float*>(nullptr),
            chunk_prune ? static_cast<float*>(wt_eff.data) : static_cast<float*>(nullptr),
            static_cast<std::int32_t*>(expert_offsets.data),
            static_cast<std::int32_t*>(sorted_tok.data),
            static_cast<std::int32_t*>(tok_to_sorted.data),
            static_cast<std::int32_t*>(tile_expert.data),
            static_cast<std::int32_t*>(tile_start.data),
            static_cast<std::int32_t*>(tile_count.data),
            static_cast<std::int32_t*>(total_tiles.data), experts, topk, chunk, max_tiles,
            tile_m, chunk_prune ? draft_prune_cutoff : 0.0F,
            chunk_prune ? draft_expert_budget : -1, base_token_mask, route_scale, causal_decay,
            chunk_prune ? eff_lead_mask : 0ULL, s_lead_experts));

        if (use_a4) {
            Tensor x_codes    = arena.alloc(DType::U8, {latent >> 1, chunk});
            Tensor x_scales   = arena.alloc(DType::U8, {latent >> 5, chunk});
            Tensor act_codes  = arena.alloc(DType::U8, {inter >> 1, total});
            Tensor act_scales = arena.alloc(DType::U8, {inter >> 5, total});

            const pdl::LaunchConfig qx_cfg{dim3(static_cast<std::uint32_t>(chunk)), dim3(256), 0, stream};
            CUDA_CHECK(pdl::launch_with(
                pdl::Dependency::Serialized, qx_cfg, mxfp4_quantize_bf16_kernel, x_c,
                static_cast<std::uint8_t*>(x_codes.data),
                static_cast<std::uint8_t*>(x_scales.data), latent, chunk));

            const pdl::LaunchConfig up_cfg{
                dim3(static_cast<std::uint32_t>((inter + mxfp4_a4_detail::kTileN - 1) /
                                                mxfp4_a4_detail::kTileN),
                     static_cast<std::uint32_t>(max_tiles)),
                dim3(mxfp4_a4_detail::kThreads), 0, stream};
            CUDA_CHECK(pdl::launch_with(
                pdl::Dependency::Serialized, up_cfg, mxfp4_grouped_mma_a4_kernel<true>,
                static_cast<const std::uint8_t*>(x_codes.data),
                static_cast<const std::uint8_t*>(x_scales.data), tbl,
                static_cast<const std::int32_t*>(sorted_tok.data),
                static_cast<const std::int32_t*>(tile_expert.data),
                static_cast<const std::int32_t*>(tile_start.data),
                static_cast<const std::int32_t*>(tile_count.data),
                static_cast<const std::int32_t*>(total_tiles.data),
                static_cast<std::uint8_t*>(act_codes.data),
                static_cast<std::uint8_t*>(act_scales.data),
                static_cast<__nv_bfloat16*>(nullptr), inter, latent, clamp_scale));

            const pdl::LaunchConfig down_cfg{
                dim3(static_cast<std::uint32_t>((latent + mxfp4_a4_detail::kTileN - 1) /
                                                mxfp4_a4_detail::kTileN),
                     static_cast<std::uint32_t>(max_tiles)),
                dim3(mxfp4_a4_detail::kThreads), 0, stream};
            CUDA_CHECK(pdl::launch_with(
                pdl::Dependency::Serialized, down_cfg, mxfp4_grouped_mma_a4_kernel<false>,
                static_cast<const std::uint8_t*>(act_codes.data),
                static_cast<const std::uint8_t*>(act_scales.data), tbl,
                static_cast<const std::int32_t*>(sorted_tok.data),
                static_cast<const std::int32_t*>(tile_expert.data),
                static_cast<const std::int32_t*>(tile_start.data),
                static_cast<const std::int32_t*>(tile_count.data),
                static_cast<const std::int32_t*>(total_tiles.data),
                static_cast<std::uint8_t*>(nullptr),
                static_cast<std::uint8_t*>(nullptr),
                static_cast<__nv_bfloat16*>(part.data), latent, inter, clamp_scale));
        } else if (use_tcg5) {
            Tensor x_codes    = arena.alloc(DType::U8, {latent, total});
            Tensor x_scales   = arena.alloc(DType::U8, {latent >> 5, total});
            Tensor act_codes  = arena.alloc(DType::U8, {inter, total});
            Tensor act_scales = arena.alloc(DType::U8, {inter >> 5, total});
            Tensor tmaps_buf  = arena.alloc(DType::U8, {static_cast<std::int32_t>(4 * experts * sizeof(CUtensorMap))});
            auto* tmaps_w1    = reinterpret_cast<CUtensorMap*>(tmaps_buf.data);
            auto* tmaps_s1    = tmaps_w1 + experts;
            auto* tmaps_w2    = tmaps_s1 + experts;
            auto* tmaps_s2    = tmaps_w2 + experts;

            const pdl::LaunchConfig qx_cfg{dim3(static_cast<std::uint32_t>(total)), dim3(256), 0, stream};
            CUDA_CHECK(pdl::launch_with(
                pdl::Dependency::Serialized, qx_cfg, mxfp4_moe_quant_gather_mxfp8_kernel, x_c,
                static_cast<const std::int32_t*>(sorted_tok.data),
                static_cast<std::uint8_t*>(x_codes.data),
                static_cast<std::uint8_t*>(x_scales.data), latent));

            CUtensorMap tmapA_up{}, tmapA_dn{}, tmpl_w1{}, tmpl_s1{}, tmpl_w2{}, tmpl_s2{};
            const cuuint32_t estr[2] = {1U, 1U};
            {
                const cuuint64_t gdim[2] = {static_cast<cuuint64_t>(latent), static_cast<cuuint64_t>(total)};
                const cuuint64_t gstr[1] = {static_cast<cuuint64_t>(latent)};
                const cuuint32_t bdim[2] = {128U, 128U};
                (void)cuTensorMapEncodeTiled(&tmapA_up, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, x_codes.data,
                                             gdim, gstr, bdim, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                             CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
            }
            {
                const cuuint64_t gdim[2] = {static_cast<cuuint64_t>(inter), static_cast<cuuint64_t>(total)};
                const cuuint64_t gstr[1] = {static_cast<cuuint64_t>(inter)};
                const cuuint32_t bdim[2] = {128U, 128U};
                (void)cuTensorMapEncodeTiled(&tmapA_dn, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, act_codes.data,
                                             gdim, gstr, bdim, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                             CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
            }
            {
                const cuuint64_t gdim[2] = {static_cast<cuuint64_t>(latent >> 1), static_cast<cuuint64_t>(inter)};
                const cuuint64_t gstr[1] = {static_cast<cuuint64_t>(latent >> 1)};
                const cuuint32_t bdim[2] = {64U, 256U};
                (void)cuTensorMapEncodeTiled(&tmpl_w1, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, x_codes.data,
                                             gdim, gstr, bdim, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                             CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
            }
            {
                const cuuint64_t gdim[2] = {static_cast<cuuint64_t>((latent >> 5) * 16), static_cast<cuuint64_t>(inter >> 4)};
                const cuuint64_t gstr[1] = {static_cast<cuuint64_t>((latent >> 5) * 16)};
                const cuuint32_t bdim[2] = {64U, 16U};
                (void)cuTensorMapEncodeTiled(&tmpl_s1, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, x_codes.data,
                                             gdim, gstr, bdim, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                             CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
            }
            {
                const cuuint64_t gdim[2] = {static_cast<cuuint64_t>(inter >> 1), static_cast<cuuint64_t>(latent)};
                const cuuint64_t gstr[1] = {static_cast<cuuint64_t>(inter >> 1)};
                const cuuint32_t bdim[2] = {64U, 256U};
                (void)cuTensorMapEncodeTiled(&tmpl_w2, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, x_codes.data,
                                             gdim, gstr, bdim, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                             CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
            }
            {
                const cuuint64_t gdim[2] = {static_cast<cuuint64_t>((inter >> 5) * 16), static_cast<cuuint64_t>(latent >> 4)};
                const cuuint64_t gstr[1] = {static_cast<cuuint64_t>((inter >> 5) * 16)};
                const cuuint32_t bdim[2] = {64U, 16U};
                (void)cuTensorMapEncodeTiled(&tmpl_s2, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, x_codes.data,
                                             gdim, gstr, bdim, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                             CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
            }

            const pdl::LaunchConfig tm_cfg{dim3(static_cast<std::uint32_t>((experts + 127) / 128)),
                                           dim3(128), 0, stream};
            CUDA_CHECK(pdl::launch_with(
                pdl::Dependency::Serialized, tm_cfg, mxfp4_moe_build_tmaps_kernel,
                tmaps_w1, tmpl_w1, tmaps_s1, tmpl_s1, tmaps_w2, tmpl_w2, tmaps_s2, tmpl_s2,
                tbl, experts));

            const pdl::LaunchConfig up_cfg{
                dim3(static_cast<std::uint32_t>(inter / mxfp4_tcg5_detail::kTileN),
                     static_cast<std::uint32_t>(max_tiles)),
                dim3(mxfp4_tcg5_detail::kThreads), mxfp4_tcg5_detail::kSmemBytes, stream};
            const std::uint64_t* prefill_live_mask =
                ((inter % 64 == 0) && (latent % 32 == 0))
                    ? get_or_build_live_mask(table.data, experts, latent, inter, stream)
                    : nullptr;
            CUDA_CHECK(pdl::launch_with(
                pdl::Dependency::Serialized, up_cfg, mxfp4_grouped_tcg5_kernel<true>,
                tmapA_up, tmaps_w1, tmaps_s1, static_cast<const std::uint8_t*>(x_scales.data),
                static_cast<const std::int32_t*>(tile_expert.data),
                static_cast<const std::int32_t*>(tile_start.data),
                static_cast<const std::int32_t*>(tile_count.data),
                static_cast<const std::int32_t*>(total_tiles.data),
                static_cast<std::uint8_t*>(act_codes.data),
                static_cast<std::uint8_t*>(act_scales.data),
                static_cast<__nv_bfloat16*>(nullptr), inter, latent, clamp_scale,
                prefill_live_mask));

            const pdl::LaunchConfig down_cfg{
                dim3(static_cast<std::uint32_t>(latent / mxfp4_tcg5_detail::kTileN),
                     static_cast<std::uint32_t>(max_tiles)),
                dim3(mxfp4_tcg5_detail::kThreads), mxfp4_tcg5_detail::kSmemBytes, stream};
            CUDA_CHECK(pdl::launch_with(
                pdl::Dependency::Serialized, down_cfg, mxfp4_grouped_tcg5_kernel<false>,
                tmapA_dn, tmaps_w2, tmaps_s2, static_cast<const std::uint8_t*>(act_scales.data),
                static_cast<const std::int32_t*>(tile_expert.data),
                static_cast<const std::int32_t*>(tile_start.data),
                static_cast<const std::int32_t*>(tile_count.data),
                static_cast<const std::int32_t*>(total_tiles.data),
                static_cast<std::uint8_t*>(nullptr),
                static_cast<std::uint8_t*>(nullptr),
                static_cast<__nv_bfloat16*>(part.data), latent, inter, clamp_scale,
                prefill_live_mask));
        } else {
            Tensor act = arena.alloc(DType::BF16, {inter, total});
            const pdl::LaunchConfig up_cfg{
                dim3(static_cast<std::uint32_t>((inter + mxfp4_moe_prefill_detail::kTileN - 1) /
                                                mxfp4_moe_prefill_detail::kTileN),
                     static_cast<std::uint32_t>(max_tiles)),
                dim3(mxfp4_moe_prefill_detail::kThreads), 0, stream};
            CUDA_CHECK(pdl::launch_with(
                pdl::Dependency::Serialized, up_cfg, mxfp4_grouped_mma_kernel<true>, x_c, tbl,
                static_cast<const std::int32_t*>(sorted_tok.data),
                static_cast<const std::int32_t*>(tile_expert.data),
                static_cast<const std::int32_t*>(tile_start.data),
                static_cast<const std::int32_t*>(tile_count.data),
                static_cast<const std::int32_t*>(total_tiles.data),
                static_cast<__nv_bfloat16*>(act.data), inter, latent, clamp_scale));

            const pdl::LaunchConfig down_cfg{
                dim3(static_cast<std::uint32_t>((latent + mxfp4_moe_prefill_detail::kTileN - 1) /
                                                mxfp4_moe_prefill_detail::kTileN),
                     static_cast<std::uint32_t>(max_tiles)),
                dim3(mxfp4_moe_prefill_detail::kThreads), 0, stream};
            CUDA_CHECK(pdl::launch_with(
                pdl::Dependency::Serialized, down_cfg, mxfp4_grouped_mma_kernel<false>,
                static_cast<const __nv_bfloat16*>(act.data), tbl,
                static_cast<const std::int32_t*>(sorted_tok.data),
                static_cast<const std::int32_t*>(tile_expert.data),
                static_cast<const std::int32_t*>(tile_start.data),
                static_cast<const std::int32_t*>(tile_count.data),
                static_cast<const std::int32_t*>(total_tiles.data),
                static_cast<__nv_bfloat16*>(part.data), latent, inter, clamp_scale));
        }

        const pdl::LaunchConfig red_cfg{
            dim3(static_cast<std::uint32_t>((latent + 255) / 256),
                 static_cast<std::uint32_t>(chunk)),
            dim3(256), 0, stream};
        CUDA_CHECK(pdl::launch_with(
            pdl::Dependency::Serialized, red_cfg, mxfp4_moe_sorted_reduce_kernel,
            static_cast<const __nv_bfloat16*>(part.data),
            chunk_prune ? static_cast<const float*>(wt_eff.data) : wt_c,
            static_cast<const std::int32_t*>(tok_to_sorted.data), acc_c, latent, topk));
    }
}

void mxfp4_moe_token_launch(const Tensor& x, const Tensor& idx, const Tensor& wt,
                            const Tensor& table, std::int32_t experts, std::int32_t topk,
                            std::int32_t latent, std::int32_t inter, float clamp_scale,
                            Tensor& act, Tensor& part, Tensor& acc, cudaStream_t stream) {
    mxfp4_moe_batch_launch(x, idx, wt, table, experts, topk, latent, inter, clamp_scale, act, part,
                           acc, stream, nullptr);
}

} // namespace infernix::ops::detail
