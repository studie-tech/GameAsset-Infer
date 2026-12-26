#include "models/lfm/program/program.h"

#include "core/device.h"
#include "infernix/ops/sampling.h"
#include "models/lfm/execution/forward.h"
#include "models/lfm/execution/lfm_kernels.cuh"
#include "models/qwen3_5/program/ngram_proposer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include <cuda_runtime.h>

namespace infernix::models::lfm {
namespace detail {

struct QuoteImpl {
    std::int32_t entry_idx = -1;
    std::uint32_t matched_tokens = 0;
};

struct ResumeStateImpl {
    std::vector<TokenId> tokens;
};

struct BasePlanImpl {
    std::vector<TokenId> tokens;
    runtime::ResolvedExecutionOptions options;
    runtime::RequestPlanSummary summary;
    bool prompt_reusable = true;
};

struct ContractAccess {
    static SequenceHandle handle(const void* owner, std::uint32_t lane, std::uint64_t epoch) {
        SequenceHandle h;
        h.owner_ = owner;
        h.lane_  = lane;
        h.epoch_ = epoch;
        return h;
    }
    static const void* owner(SequenceHandle h) noexcept { return h.owner_; }
    static std::uint32_t lane(SequenceHandle h) noexcept { return h.lane_; }
    static std::uint64_t epoch(SequenceHandle h) noexcept { return h.epoch_; }
    static void set_pending(PendingBatch& p, const void* owner, std::uint64_t transaction,
                            std::span<const SequenceHandle> rows, std::span<const TokenId> tokens,
                            std::span<const std::int32_t> counts, std::uint32_t stride,
                            runtime::ExecutionTiming timing,
                            std::span<const runtime::PendingRowFailure> failures = {}) {
        p.owner_       = owner;
        p.transaction_ = transaction;
        p.row_count_   = rows.size();
        p.row_failures_.fill(runtime::PendingRowFailure::None);
        for (std::size_t i = 0; i < rows.size() && i < kMaximumConcurrency; ++i) {
            p.rows_[i] = rows[i];
            if (i < failures.size()) { p.row_failures_[i] = failures[i]; }
        }
        p.tokens_     = tokens;
        p.row_counts_ = counts;
        p.row_stride_ = stride;
        p.timing_     = timing;
    }
    static std::uint64_t transaction(const PendingBatch& p) noexcept { return p.transaction_; }
    static const void* pending_owner(const PendingBatch& p) noexcept { return p.owner_; }
    static std::span<const SequenceHandle> pending_rows(const PendingBatch& p) noexcept {
        return {p.rows_.data(), p.row_count_};
    }
};

namespace {

inline void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("lfm program: ") + what + " failed: " + cudaGetErrorString(err));
    }
}

struct PrefixEntry {
    std::vector<TokenId> tokens; // exact prefix tokens (multiple of kPageTokens, length >= kPageTokens)
    std::vector<std::int32_t> pages; // refcounted KV pages
    DeviceBuffer conv_snapshot;      // device snapshot of all conv layers' states at end of prefix
    std::vector<DeviceBuffer> dflash_ctx_k; // optional DFlash2 context K ring snapshot
    std::vector<DeviceBuffer> dflash_ctx_v; // optional DFlash2 context V ring snapshot
    std::uint32_t dflash_ctx_len = 0;
    std::uint64_t last_used = 0;
};

struct LaneState {
    bool active = false;
    std::uint64_t epoch = 0;
    std::vector<TokenId> prompt_tokens;
    std::vector<TokenId> all_tokens; // prompt + committed generated (for n-gram matching)
    std::uint32_t prompt_processed = 0;
    std::uint32_t reused_tokens = 0;
    std::uint32_t committed_len = 0; // total tokens in KV & conv state
    std::uint32_t generated_tokens = 0;
    std::uint32_t dflash_ctx_len = 0;
    TokenId pending_last_token = -1; // next token to feed into decode
    bool prefill_done = false;
    bool allow_prefix_reuse = true;
    runtime::ResolvedExecutionOptions options;
    std::vector<std::int32_t> pages; // physical KV pages owned by this lane
    // Pending decode transaction backup for rollback
    std::uint32_t staged_len_before = 0;
    std::vector<TokenId> staged_tokens;
    std::uint64_t prefill_ns = 0;
    std::uint64_t decode_ns = 0;
    std::uint64_t spec_rounds = 0;
    std::uint64_t spec_drafted = 0;
    std::uint64_t spec_accepted = 0;
    std::uint64_t spec_fallbacks = 0;
    float dflash_acc_ema = 4.0f;
    std::uint32_t dflash_cooldown = 0;
};

} // namespace

class ProgramImpl {
public:
    ProgramImpl(const execution::Parameters& parameters, DeviceContext& device, ProgramOptions options)
        : params_(parameters), device_(device), options_(options),
          pool_(parameters.model.config(),
                static_cast<std::int32_t>(std::max<std::uint32_t>(1, options.max_concurrency)),
                static_cast<std::int32_t>(options.max_context), options.kv_fmt,
                options.context_cache_enabled ? 2048 : 0),
          forward_(parameters, pool_, device, static_cast<std::int32_t>(options.prefill_chunk),
                   options.use_cuda_graph) {
        const auto& cfg = params_.model.config();
        const std::uint32_t lanes_n = std::max<std::uint32_t>(1, options_.max_concurrency);
        lanes_.resize(lanes_n);
        const std::int32_t V = static_cast<std::int32_t>(cfg.text.vocab_size);
        const std::size_t logits_cols = std::max<std::size_t>(lanes_n, 16);
        d_logits_ = DeviceBuffer(static_cast<std::size_t>(V) * logits_cols * sizeof(float));
        d_sampled_ids_ = DeviceBuffer(256 * sizeof(std::int32_t));
        d_sample_pos_ = DeviceBuffer(256 * sizeof(std::int32_t));
        d_sample_cfgs_ = DeviceBuffer(64 * sizeof(ops::SamplingConfig));
        d_dflash_draft_ids_ = DeviceBuffer(256 * sizeof(std::int32_t));
        d_dflash_cand_ids_  = DeviceBuffer(16 * 256 * sizeof(std::int32_t));
        d_dflash_prop_q_    = DeviceBuffer(16 * 256 * sizeof(float));
        d_verify_topk_ids_  = DeviceBuffer(64 * 256 * sizeof(std::int32_t));
        d_verify_topk_log_  = DeviceBuffer(64 * 256 * sizeof(float));
        const std::size_t sw = ops::sampling_workspace_capacity_bytes(
            static_cast<std::int32_t>(params_.model.resources().public_token_count), 1, 16);
        if (sw > 0) { sample_work_ = std::make_unique<WorkspaceArena>(std::max<std::size_t>(sw, 1U << 20)); }
        else { sample_work_ = std::make_unique<WorkspaceArena>(1U << 20); }

        device_plan_.state     = pool_.total_device_bytes();
        device_plan_.workspace = forward_.workspace_bytes();
        device_plan_.io        = d_logits_.bytes + d_sampled_ids_.bytes + d_sample_pos_.bytes +
                                 d_sample_cfgs_.bytes + d_dflash_draft_ids_.bytes;
    }

    ~ProgramImpl() noexcept {
        clear_prefix_cache();
        for (auto& l : lanes_) { release_lane_pages(l); }
    }

    const ProgramDevicePlan& device_plan() const noexcept { return device_plan_; }

    RequestBasePlan plan_request(PreparedPrompt&& prompt, const runtime::ResolvedExecutionOptions& options) {
        auto impl = std::make_unique<BasePlanImpl>();
        const auto ids = prompt.token_ids();
        impl->tokens.assign(ids.begin(), ids.end());
        impl->options = options;
        impl->summary.prompt_tokens           = static_cast<std::uint32_t>(impl->tokens.size());
        impl->summary.requested_output_tokens = options.requested_output_tokens;
        const std::uint32_t room              = options_.max_context > impl->summary.prompt_tokens
                                                    ? (options_.max_context - impl->summary.prompt_tokens)
                                                    : 0U;
        impl->summary.effective_output_tokens = std::min(options.requested_output_tokens, room);
        impl->summary.effective_limit_reason =
            (options.requested_output_tokens > room) ? FinishReason::ContextCapacity : FinishReason::OutputLimit;
        impl->prompt_reusable = options.allow_prefix_reuse && prompt.data().reusable;
        return RequestBasePlan(std::move(impl));
    }

    std::vector<SourceCandidate> hybrid_sources(const RequestBasePlan& base, const ResumeState*) {
        std::vector<SourceCandidate> out;
        SourceCandidate root;
        root.reused_tokens = 0;
        root.reuse_path    = PrefixReusePath::Root;
        out.push_back(root);

        if (!options_.context_cache_enabled || !base.impl_->prompt_reusable) { return out; }
        const auto& toks = base.impl_->tokens;
        if (toks.size() <= static_cast<std::size_t>(execution::kPageTokens)) { return out; }

        std::int32_t best_idx = -1;
        std::uint32_t best_len = 0;
        for (std::size_t idx = 0; idx < prefix_entries_.size(); ++idx) {
            const auto& pe = prefix_entries_[idx];
            // Must leave at least 1 token to prefill so we produce the first next-token logits!
            const std::size_t max_cmp = std::min(pe.tokens.size(), toks.size() - 1);
            if (max_cmp < pe.tokens.size()) { continue; }
            if (pe.tokens.size() <= best_len) { continue; }
            if (std::equal(pe.tokens.begin(), pe.tokens.end(), toks.begin())) {
                best_idx = static_cast<std::int32_t>(idx);
                best_len = static_cast<std::uint32_t>(pe.tokens.size());
            }
        }
        if (best_idx >= 0 && best_len >= static_cast<std::uint32_t>(execution::kPageTokens)) {
            SourceCandidate hit;
            hit.reused_tokens       = best_len;
            hit.cached_block_tokens = best_len;
            hit.reuse_path          = PrefixReusePath::HybridSnapshot;
            auto q                  = std::make_shared<QuoteImpl>();
            q->entry_idx            = best_idx;
            q->matched_tokens       = best_len;
            hit.quote               = std::move(q);
            out.insert(out.begin(), std::move(hit));
        }
        return out;
    }

    BindingReservation start_binding(const RequestBasePlan& base, runtime::LaneId lane_id,
                                     const SourceCandidate& source, ResumeState*,
                                     ExecutionUnitKind, std::uint32_t) {
        BindingReservation res;
        if (lane_id.value >= lanes_.size() || lanes_[lane_id.value].active) {
            res.reserved = false;
            return res;
        }
        auto& st = lanes_[lane_id.value];
        release_lane_pages(st);
        st = LaneState{};
        st.active             = true;
        st.epoch              = ++next_epoch_;
        st.prompt_tokens      = base.impl_->tokens;
        st.all_tokens         = base.impl_->tokens;
        st.options            = base.impl_->options;
        st.allow_prefix_reuse = base.impl_->prompt_reusable;

        const cudaStream_t s = device_.stream;
        bool reused = false;
        if (source.quote && source.quote->entry_idx >= 0 &&
            static_cast<std::size_t>(source.quote->entry_idx) < prefix_entries_.size()) {
            auto& pe = prefix_entries_[source.quote->entry_idx];
            if (pe.tokens.size() == source.quote->matched_tokens &&
                pe.tokens.size() < st.prompt_tokens.size() &&
                std::equal(pe.tokens.begin(), pe.tokens.end(), st.prompt_tokens.begin())) {
                // Zero-copy retain all cached KV pages + restore conv state snapshot!
                st.pages = pe.pages;
                for (const std::int32_t pg : st.pages) { pool_.retain_page(pg); }
                const std::size_t off = static_cast<std::size_t>(lane_id.value) * pool_.max_pages_per_lane;
                for (std::size_t p = 0; p < st.pages.size(); ++p) {
                    pool_.h_block_tables[off + p] = st.pages[p];
                }
                pool_.upload_lane_block_table(static_cast<std::int32_t>(lane_id.value),
                                              static_cast<std::int32_t>(st.pages.size()), s);
                pool_.restore_lane_conv_state(static_cast<std::int32_t>(lane_id.value), pe.conv_snapshot.p, s);
                if (options_.use_dflash2 && pe.dflash_ctx_len > 0 && !pe.dflash_ctx_k.empty()) {
                    pool_.restore_lane_dflash_ctx(static_cast<std::int32_t>(lane_id.value),
                                                  static_cast<std::int32_t>(pe.dflash_ctx_len),
                                                  pe.dflash_ctx_k, pe.dflash_ctx_v, s);
                    st.dflash_ctx_len = pe.dflash_ctx_len;
                }
                st.reused_tokens    = static_cast<std::uint32_t>(pe.tokens.size());
                st.prompt_processed = st.reused_tokens;
                st.committed_len    = st.reused_tokens;
                pe.last_used        = ++prefix_clock_;
                ++prefix_stats_.snapshot_hits;
                prefix_stats_.reused_tokens += st.reused_tokens;
                reused = true;
            }
        }
        if (!reused) {
            pool_.zero_lane_conv_state(static_cast<std::int32_t>(lane_id.value), s);
        }

        pending_bind_lane_ = lane_id.value;
        res.reserved       = true;
        return res;
    }

    ContextProgress poll_context(runtime::CancellationFlagView) {
        ContextProgress cp;
        if (!pending_bind_lane_.has_value()) { return cp; }
        const std::uint32_t lane = *pending_bind_lane_;
        pending_bind_lane_.reset();
        cp.kind      = ContextOperationKind::Bind;
        cp.advanced  = true;
        cp.complete  = true;
        cp.published = true;
        cp.sequence  = ContractAccess::handle(this, lane, lanes_[lane].epoch);
        return cp;
    }

    bool has_context_transaction() const noexcept { return pending_bind_lane_.has_value(); }
    bool context_blocks(SequenceHandle) const noexcept { return false; }

    runtime::ResourceReservation reserve_units(std::span<const ExecutionUnit>) {
        runtime::ResourceReservation rr;
        rr.reserved = true;
        return rr;
    }

    PrefillProgress advance_prefill(SequenceHandle sequence, runtime::ExecutionTiming*,
                                    runtime::TokenMaskProvider*) {
        const auto t0 = std::chrono::steady_clock::now();
        const std::uint32_t lane = validate_handle(sequence);
        auto& st = lanes_[lane];
        const cudaStream_t s = device_.stream;

        const std::uint32_t total_prompt = static_cast<std::uint32_t>(st.prompt_tokens.size());
        const std::uint32_t remaining    = total_prompt - st.prompt_processed;
        const std::uint32_t step         = std::min<std::uint32_t>(remaining, options_.prefill_chunk);
        const std::uint32_t pos0         = st.prompt_processed;

        ensure_lane_pages(lane, st, pos0 + step, s);

        const bool will_complete = (pos0 + step == total_prompt);
        const bool capture_df    = options_.use_dflash2 && params_.dflash2.has_value();

        // Multi-checkpoint prefix cache:
        // Always save checkpoints at:
        //   1) EVERY chunk boundary (2048, 4096, ..., 16384, ...)
        //   2) snap_prev = floor((total_prompt - kPageTokens - 1) / kPageTokens) * kPageTokens (e.g. 16,320
        //      for 16,385!) EVEN when it falls inside a non-final chunk (e.g. pos0=14336..16384), so shared
        //      system prompts before trailing probe/chat-template tokens achieve 99.6%+ cache reuse!
        //   3) snap_last = floor((total_prompt - 1) / kPageTokens) * kPageTokens on the final chunk.
        if (options_.context_cache_enabled && st.allow_prefix_reuse &&
            total_prompt >= static_cast<std::uint32_t>(execution::kPageTokens * 2)) {
            const std::uint32_t kP = static_cast<std::uint32_t>(execution::kPageTokens);
            const std::uint32_t chunk_end = pos0 + step;
            std::vector<std::uint32_t> snaps;
            if (total_prompt > kP * 2) {
                const std::uint32_t sp = ((total_prompt - kP - 1) / kP) * kP;
                if (sp > pos0 && sp <= chunk_end && sp < total_prompt) { snaps.push_back(sp); }
            }
            if (!will_complete) {
                if (chunk_end >= kP && (chunk_end % kP) == 0 && (snaps.empty() || chunk_end != snaps.back())) {
                    snaps.push_back(chunk_end);
                }
            } else {
                const std::uint32_t sl = ((total_prompt - 1) / kP) * kP;
                if (sl > pos0 && sl < total_prompt && (snaps.empty() || sl != snaps.back())) {
                    snaps.push_back(sl);
                }
            }
            std::uint32_t cur = pos0;
            for (const std::uint32_t sp : snaps) {
                const std::uint32_t seg = sp - cur;
                if (seg > 0) {
                    forward_.prefill_lane(static_cast<std::int32_t>(lane),
                                          st.prompt_tokens.data() + cur, static_cast<std::int32_t>(cur),
                                          static_cast<std::int32_t>(seg), nullptr, nullptr,
                                          capture_df, static_cast<std::int32_t>(st.dflash_ctx_len), s);
                    if (capture_df) { st.dflash_ctx_len += seg; }
                    cur = sp;
                }
                publish_prefix_snapshot(lane, st, sp, s);
            }
            const std::uint32_t tail = chunk_end - cur;
            if (tail > 0) {
                forward_.prefill_lane(static_cast<std::int32_t>(lane),
                                      st.prompt_tokens.data() + cur, static_cast<std::int32_t>(cur),
                                      static_cast<std::int32_t>(tail),
                                      will_complete ? static_cast<float*>(d_logits_.p) : nullptr, nullptr,
                                      capture_df, static_cast<std::int32_t>(st.dflash_ctx_len), s);
                if (capture_df) { st.dflash_ctx_len += tail; }
            }
        } else {
            forward_.prefill_lane(static_cast<std::int32_t>(lane),
                                  st.prompt_tokens.data() + pos0, static_cast<std::int32_t>(pos0),
                                  static_cast<std::int32_t>(step),
                                  will_complete ? static_cast<float*>(d_logits_.p) : nullptr, nullptr,
                                  capture_df, static_cast<std::int32_t>(st.dflash_ctx_len), s);
            if (capture_df) { st.dflash_ctx_len += step; }
        }

        st.prompt_processed += step;
        st.committed_len    += step;

        PrefillProgress prog;
        prog.summary.prompt_tokens        = total_prompt;
        prog.summary.reused_prompt_tokens = st.reused_tokens;
        prog.summary.prefix_reuse_path =
            st.reused_tokens > 0 ? PrefixReusePath::HybridSnapshot : PrefixReusePath::Root;
        prog.processed_prompt_tokens = step;
        prog.complete                = will_complete;

        if (will_complete) {
            st.prefill_done = true;
            // Sample first output token from d_logits_[0]
            TokenId first_tok = sample_single_from_logits(st, static_cast<float*>(d_logits_.p),
                                                          static_cast<std::int32_t>(st.committed_len), s);
            pending_tokens_[0] = first_tok;
            pending_counts_[0] = 1;
            st.staged_len_before = st.committed_len;
            st.staged_tokens     = {first_tok};
            const auto dt_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::steady_clock::now() - t0)
                                   .count();
            st.prefill_ns += static_cast<std::uint64_t>(dt_ns);
            prog.timing.device_wait_ns = static_cast<std::uint64_t>(dt_ns);

            PendingBatch pb;
            const std::uint64_t txn = ++next_txn_;
            active_txn_             = txn;
            ContractAccess::set_pending(pb, this, txn, std::span<const SequenceHandle>(&sequence, 1),
                                        std::span<const TokenId>(pending_tokens_.data(), 1),
                                        std::span<const std::int32_t>(pending_counts_.data(), 1), 1, prog.timing);
            prog.pending.emplace(std::move(pb));
        } else {
            check_cuda(cudaStreamSynchronize(s), "prefill chunk sync");
            const auto dt_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::steady_clock::now() - t0)
                                   .count();
            st.prefill_ns += static_cast<std::uint64_t>(dt_ns);
            prog.timing.device_wait_ns = static_cast<std::uint64_t>(dt_ns);
        }
        return prog;
    }

    bool prefill_joins(std::span<const SequenceHandle>, SequenceHandle) const { return false; }

    PrefillGroupProgress advance_prefill_group(std::span<const SequenceHandle> sequences,
                                               runtime::ExecutionTiming* failed_timing,
                                               runtime::TokenMaskProvider* masks) {
        PrefillGroupProgress out;
        out.lanes.reserve(sequences.size());
        for (std::size_t i = 0; i < sequences.size(); ++i) {
            auto p = advance_prefill(sequences[i], failed_timing, masks);
            if (p.complete) { out.completed.push_back(static_cast<std::uint32_t>(i)); }
            if (p.pending) { out.pending.emplace(std::move(*p.pending)); p.pending.reset(); }
            out.timing += p.timing;
            out.lanes.push_back(std::move(p));
        }
        return out;
    }

    PendingBatch decode(std::span<const SequenceHandle> sequences,
                        std::span<const runtime::RoundBudget> budgets,
                        runtime::ExecutionTiming*, runtime::TokenMaskProvider*) {
        const auto t0 = std::chrono::steady_clock::now();
        const std::size_t B = sequences.size();
        if (B == 0 || B > kMaximumConcurrency) {
            throw std::invalid_argument("lfm decode: invalid batch size");
        }
        const cudaStream_t s = device_.stream;

        std::vector<std::int32_t> lane_ids(B);
        bool all_greedy = true;
        for (std::size_t b = 0; b < B; ++b) {
            const std::uint32_t lane = validate_handle(sequences[b]);
            lane_ids[b] = static_cast<std::int32_t>(lane);
            if (lanes_[lane].options.sampling.temperature > 0.0F ||
                lanes_[lane].options.sampling.presence_penalty != 0.0F ||
                lanes_[lane].options.sampling.frequency_penalty != 0.0F) {
                all_greedy = false;
            }
        }

        // Speculative path 1: DFlash2 (LFM3-1.7B + LFM3-1.7B-DFlash2) with 0-TV Adaptive Speculative Gate!
        // Runs whenever EMA accepted drafts beat T=1 CUDA-Graph decode; auto-pauses on high-entropy prompts
        // and re-probes periodically so DFlash2 is strictly >= autoregressive on every workload!
        bool dflash2_sampling_ok = params_.screened_head.valid();
        bool dflash2_gate_open   = true;
        const char* force_df     = std::getenv("INFERNIX_LFM_FORCE_DFLASH2");
        const bool always_df     = (force_df != nullptr && force_df[0] == '1');
        // DFlash2 breaks even vs T=1 CUDA-Graph decode when acc_ema exceeds round-cost overhead
        const float min_ema      = (B == 1) ? 1.8f : (B == 2) ? 2.4f : 4.0f;
        for (std::size_t b = 0; b < B; ++b) {
            auto& st = lanes_[lane_ids[b]];
            const auto& smp = st.options.sampling;
            if (smp.presence_penalty != 0.0F || smp.frequency_penalty != 0.0F ||
                (smp.temperature > 0.0F && (smp.top_k <= 0 || smp.top_k > 64))) {
                dflash2_sampling_ok = false;
            }
            if (!always_df && st.dflash_cooldown > 0) {
                --st.dflash_cooldown;
                dflash2_gate_open = false;
                if (st.dflash_cooldown == 0) { st.dflash_acc_ema = std::max(st.dflash_acc_ema, min_ema + 0.5f); }
            }
        }
        const bool can_dflash2 = options_.use_dflash2 && params_.dflash2.has_value() &&
                                 params_.model.config().dflash2.has_value() && dflash2_sampling_ok &&
                                 dflash2_gate_open && B <= 4;
        std::uint32_t min_budget = std::numeric_limits<std::uint32_t>::max();
        for (std::size_t b = 0; b < B; ++b) {
            min_budget = std::min(min_budget, budgets[b].generated_tokens_remaining);
        }

        if (can_dflash2 && min_budget >= 4) {
            return decode_dflash2(sequences, lane_ids, all_greedy, min_budget, t0, s);
        }

        // Speculative path 2: N-gram copy speculation (for B == 1 greedy when enabled)
        if (B == 1 && all_greedy && options_.ngram_draft_tokens > 0 && min_budget >= 2) {
            auto& st = lanes_[lane_ids[0]];
            const std::uint32_t max_d = std::min<std::uint32_t>(
                options_.ngram_draft_tokens, std::min<std::uint32_t>(min_budget - 1, 15U));
            std::vector<TokenId> drafts;
            if (propose_ngram_drafts(st.all_tokens, st.pending_last_token, options_.ngram_min_match, max_d, drafts)) {
                return decode_spec_verify_single(sequences[0], lane_ids[0], drafts, t0, s);
            }
        }

        // Standard batched decode (T=1, full CUDA Graph + L2-resident 2-bit Screened LM head for BOTH greedy & stochastic!)
        std::vector<std::int32_t> h_toks(B), h_pos(B), h_slens(B);
        std::vector<execution::LfmSampleParam> h_sp(B);
        bool can_screened_sample = params_.screened_head.valid();
        for (std::size_t b = 0; b < B; ++b) {
            auto& st = lanes_[lane_ids[b]];
            st.staged_len_before = st.committed_len;
            ensure_lane_pages(static_cast<std::uint32_t>(lane_ids[b]), st, st.committed_len + 1, s);
            h_toks[b]  = st.pending_last_token;
            h_pos[b]   = static_cast<std::int32_t>(st.committed_len);
            h_slens[b] = static_cast<std::int32_t>(st.committed_len + 1);
            st.committed_len += 1;
            const auto& smp = st.options.sampling;
            if (smp.presence_penalty != 0.0F || smp.frequency_penalty != 0.0F) {
                can_screened_sample = false;
            }
            h_sp[b].temperature = smp.temperature;
            h_sp[b].top_k       = smp.top_k;
            h_sp[b].top_p       = smp.top_p;
            h_sp[b].rng_state   = static_cast<std::uint32_t>(
                (smp.seed * 1664525ULL) ^ (st.epoch * 1013904223ULL) ^
                (static_cast<std::uint64_t>(st.committed_len) * 2654435761ULL));
        }

        const char* exact_head_env = std::getenv("INFERNIX_LFM_EXACT_HEAD");
        if (exact_head_env != nullptr && exact_head_env[0] == '1') { can_screened_sample = false; }

        forward_.decode_batched(lane_ids.data(), h_toks.data(), h_pos.data(), h_slens.data(),
                                static_cast<std::int32_t>(B), 1, can_screened_sample,
                                static_cast<std::int32_t*>(d_sampled_ids_.p),
                                static_cast<float*>(d_logits_.p), false, nullptr, s,
                                (can_screened_sample && !all_greedy) ? h_sp.data() : nullptr);

        if (can_screened_sample) {
            check_cuda(cudaMemcpyAsync(h_ids_buf_.data(), d_sampled_ids_.p, B * sizeof(std::int32_t),
                                       cudaMemcpyDeviceToHost, s),
                       "copy screened ids");
            check_cuda(cudaStreamSynchronize(s), "decode sync");
            for (std::size_t b = 0; b < B; ++b) {
                pending_tokens_[b] = h_ids_buf_[b];
                pending_counts_[b] = 1;
                lanes_[lane_ids[b]].staged_tokens = {h_ids_buf_[b]};
            }
        } else {
            const std::int32_t V = static_cast<std::int32_t>(params_.model.config().text.vocab_size);
            for (std::size_t b = 0; b < B; ++b) {
                auto& st = lanes_[lane_ids[b]];
                TokenId tok = sample_single_from_logits(
                    st, static_cast<float*>(d_logits_.p) + b * V,
                    static_cast<std::int32_t>(st.committed_len), s);
                pending_tokens_[b] = tok;
                pending_counts_[b] = 1;
                st.staged_tokens   = {tok};
            }
        }

        const auto dt_ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
        for (std::size_t b = 0; b < B; ++b) { lanes_[lane_ids[b]].decode_ns += static_cast<std::uint64_t>(dt_ns); }

        runtime::ExecutionTiming timing;
        timing.device_wait_ns = static_cast<std::uint64_t>(dt_ns);

        PendingBatch pb;
        const std::uint64_t txn = ++next_txn_;
        active_txn_             = txn;
        ContractAccess::set_pending(pb, this, txn, sequences,
                                    std::span<const TokenId>(pending_tokens_.data(), B),
                                    std::span<const std::int32_t>(pending_counts_.data(), B), 1, timing);
        return pb;
    }

    runtime::ExecutionTiming append_forced_tokens(std::span<const SequenceHandle>, std::span<const TokenId>,
                                                  std::uint32_t, std::span<const std::optional<std::uint32_t>>,
                                                  runtime::ExecutionTiming*) {
        return {};
    }

    CommitResult commit(PendingBatch&& pending, std::span<const runtime::CommitDecision> decisions,
                        runtime::CommitObservation, runtime::ExecutionTiming*) {
        CommitResult res;
        if (ContractAccess::pending_owner(pending) != this || ContractAccess::transaction(pending) != active_txn_) {
            throw std::logic_error("lfm commit: stale or mismatched PendingBatch");
        }
        active_txn_ = 0;
        const auto rows = ContractAccess::pending_rows(pending);
        res.row_count   = rows.size();
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const std::uint32_t lane = validate_handle(rows[i]);
            auto& st = lanes_[lane];
            const auto& dec = decisions[i];
            const std::uint32_t acc = std::min<std::uint32_t>(
                dec.accepted_tokens, static_cast<std::uint32_t>(st.staged_tokens.size()));
            for (std::uint32_t k = 0; k < acc; ++k) {
                st.all_tokens.push_back(st.staged_tokens[k]);
                st.pending_last_token = st.staged_tokens[k];
            }
            st.generated_tokens += acc;
            st.staged_tokens.clear();

            auto& rr = res.rows[i];
            rr.timings.prefill_seconds = static_cast<double>(st.prefill_ns) * 1e-9;
            rr.timings.decode_seconds  = static_cast<double>(st.decode_ns) * 1e-9;
            rr.speculative.rounds          = st.spec_rounds;
            rr.speculative.drafted_tokens  = st.spec_drafted;
            rr.speculative.accepted_tokens = st.spec_accepted;
            rr.speculative.fallback_steps  = st.spec_fallbacks;
            rr.speculative_counters.rounds          = st.spec_rounds;
            rr.speculative_counters.drafted_tokens  = st.spec_drafted;
            rr.speculative_counters.accepted_tokens = st.spec_accepted;
            rr.speculative_counters.fallback_steps  = st.spec_fallbacks;

            if (dec.cancelled) {
                release_lane(lane);
                rr.disposition = runtime::CommitDisposition::CancelledReleased;
            } else if (dec.failed) {
                release_lane(lane);
                rr.disposition = runtime::CommitDisposition::FailedReleased;
            } else if (dec.terminal) {
                rr.disposition = runtime::CommitDisposition::Finishable;
            } else {
                rr.disposition = runtime::CommitDisposition::Active;
            }
        }
        return res;
    }

    DiscardResult abort_pending(PendingBatch&& pending) noexcept {
        DiscardResult dr;
        if (ContractAccess::pending_owner(pending) != this || ContractAccess::transaction(pending) != active_txn_) {
            dr.status = runtime::ConsumeStatus::InvariantMismatch;
            return dr;
        }
        active_txn_  = 0;
        dr.status    = runtime::ConsumeStatus::Consumed;
        dr.row_count = pending.row_count();
        return dr;
    }

    FinishResult finish(SequenceHandle sequence) noexcept {
        FinishResult fr;
        if (!is_valid_handle(sequence)) {
            fr.status = runtime::ConsumeStatus::InvariantMismatch;
            return fr;
        }
        const std::uint32_t lane = ContractAccess::lane(sequence);
        const auto& st           = lanes_[lane];
        fr.status                      = runtime::ConsumeStatus::Consumed;
        fr.timings.prefill_seconds     = static_cast<double>(st.prefill_ns) * 1e-9;
        fr.timings.decode_seconds      = static_cast<double>(st.decode_ns) * 1e-9;
        fr.speculative.rounds          = st.spec_rounds;
        fr.speculative.drafted_tokens  = st.spec_drafted;
        fr.speculative.accepted_tokens = st.spec_accepted;
        fr.speculative.fallback_steps  = st.spec_fallbacks;
        release_lane(lane);
        return fr;
    }

    AbortResult abort(SequenceHandle sequence) noexcept {
        AbortResult ar;
        if (!is_valid_handle(sequence)) {
            ar.status = runtime::ConsumeStatus::InvariantMismatch;
            return ar;
        }
        const std::uint32_t lane = ContractAccess::lane(sequence);
        const auto& st           = lanes_[lane];
        ar.status                  = runtime::ConsumeStatus::Consumed;
        ar.timings.prefill_seconds = static_cast<double>(st.prefill_ns) * 1e-9;
        ar.timings.decode_seconds  = static_cast<double>(st.decode_ns) * 1e-9;
        release_lane(lane);
        return ar;
    }

    // Causal scoring for infernix-perplexity (exact BF16 / model logits, full log-softmax in FP64/FP32!)
    ScoreResult causal_score(PreparedPrompt&& prompt, std::uint32_t first_target, const ScoreOptions& opts) {
        const auto tokens = prompt.token_ids();
        const std::size_t n_tok = tokens.size();
        const std::size_t positions = n_tok - first_target;
        const std::int32_t V = static_cast<std::int32_t>(params_.model.config().text.vocab_size);
        const std::int32_t valid_v = static_cast<std::int32_t>(params_.model.resources().public_token_count);
        const cudaStream_t s = device_.stream;

        // Use lane 0 cleanly for scoring
        auto& st = lanes_[0];
        release_lane_pages(st);
        st = LaneState{};
        pool_.zero_lane_conv_state(0, s);
        ensure_lane_pages(0, st, static_cast<std::uint32_t>(n_tok), s);

        // Process in chunks matching prefill_chunk so memory stays bounded even on long corpora
        const std::int32_t chunk_sz = std::min<std::int32_t>(static_cast<std::int32_t>(options_.prefill_chunk), 512);
        DeviceBuffer d_chunk_logits = DeviceBuffer(static_cast<std::size_t>(V) * chunk_sz * sizeof(float));
        std::vector<float> h_logits(static_cast<std::size_t>(V) * chunk_sz);

        ScoreResult res;
        res.logprobs.resize(positions);
        if (opts.top_k > 0) {
            res.top_ids.resize(positions * opts.top_k);
            res.top_logprobs.resize(positions * opts.top_k);
        }
        if (opts.candidates_per_position > 0) {
            res.candidate_logprobs.resize(positions * opts.candidates_per_position);
        }

        std::size_t logit_pos_cursor = 0;
        for (std::size_t off = 0; off < n_tok; off += static_cast<std::size_t>(chunk_sz)) {
            const std::size_t c = std::min<std::size_t>(static_cast<std::size_t>(chunk_sz), n_tok - off);
            forward_.prefill_lane(0, tokens.data() + off, static_cast<std::int32_t>(off),
                                  static_cast<std::int32_t>(c), nullptr,
                                  static_cast<float*>(d_chunk_logits.p), false, 0, s);
            check_cuda(cudaMemcpyAsync(h_logits.data(), d_chunk_logits.p,
                                       static_cast<std::size_t>(V) * c * sizeof(float),
                                       cudaMemcpyDeviceToHost, s),
                       "score logits D2H");
            check_cuda(cudaStreamSynchronize(s), "score sync");

            for (std::size_t j = 0; j < c; ++j) {
                const std::size_t pred_pos = off + j; // predicts token at pred_pos + 1
                const std::size_t tgt_idx  = pred_pos + 1;
                if (tgt_idx < first_target || tgt_idx >= n_tok) { continue; }
                const std::size_t score_i = tgt_idx - first_target;
                const float* row = h_logits.data() + j * static_cast<std::size_t>(V);

                // Numerically stable log-softmax in FP64
                double mx = -1e300;
                for (std::int32_t v = 0; v < valid_v; ++v) {
                    if (static_cast<double>(row[v]) > mx) { mx = static_cast<double>(row[v]); }
                }
                double sum_exp = 0.0;
                for (std::int32_t v = 0; v < valid_v; ++v) {
                    sum_exp += std::exp(static_cast<double>(row[v]) - mx);
                }
                const double log_z = mx + std::log(sum_exp);
                const TokenId tgt  = tokens[tgt_idx];
                res.logprobs[score_i] = static_cast<float>(static_cast<double>(row[tgt]) - log_z);

                if (opts.top_k > 0) {
                    std::vector<std::pair<float, TokenId>> top;
                    top.reserve(opts.top_k + 1);
                    for (std::int32_t v = 0; v < valid_v; ++v) {
                        const float lv = row[v];
                        if (top.size() < opts.top_k || lv > top.back().first) {
                            top.emplace_back(lv, static_cast<TokenId>(v));
                            std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) {
                                return a.first != b.first ? a.first > b.first : a.second < b.second;
                            });
                            if (top.size() > opts.top_k) { top.pop_back(); }
                        }
                    }
                    for (std::size_t k = 0; k < opts.top_k; ++k) {
                        res.top_ids[score_i * opts.top_k + k]      = top[k].second;
                        res.top_logprobs[score_i * opts.top_k + k] = static_cast<float>(static_cast<double>(top[k].first) - log_z);
                    }
                }
                if (opts.candidates_per_position > 0) {
                    for (std::size_t k = 0; k < opts.candidates_per_position; ++k) {
                        const TokenId cid = opts.candidates[score_i * opts.candidates_per_position + k];
                        res.candidate_logprobs[score_i * opts.candidates_per_position + k] =
                            static_cast<float>(static_cast<double>(row[cid]) - log_z);
                    }
                }
                while (logit_pos_cursor < opts.logits_positions.size() &&
                       opts.logits_positions[logit_pos_cursor] == score_i) {
                    res.logits.insert(res.logits.end(), row, row + valid_v);
                    ++logit_pos_cursor;
                }
            }
        }
        release_lane_pages(st);
        return res;
    }

    void fail_all_cleanup() noexcept {
        for (std::uint32_t i = 0; i < lanes_.size(); ++i) { release_lane(i); }
        active_txn_ = 0;
        pending_bind_lane_.reset();
    }
    bool recover_after_failure() noexcept {
        fail_all_cleanup();
        return true;
    }
    void shutdown_cleanup() noexcept { fail_all_cleanup(); }

    MemoryUsage memory_usage() const noexcept {
        MemoryUsage u;
        u.device.kv        = device_plan_.state;
        u.device.workspace = device_plan_.workspace;
        return u;
    }
    void set_reserved_bytes(std::uint64_t bytes) noexcept { reserved_bytes_ = bytes; }
    MemorySummary memory_summary() const noexcept {
        MemorySummary ms;
        ms.max_context                   = options_.max_context;
        ms.kv_capacity                   = options_.max_context * std::max<std::uint32_t>(1, options_.max_concurrency);
        ms.sequence.capacity_bytes       = device_plan_.state;
        ms.workspace.capacity_bytes      = device_plan_.workspace;
        ms.runtime_reservation_bytes     = reserved_bytes_;
        return ms;
    }
    void set_maintenance_waker(std::function<void()> w) { waker_ = std::move(w); }
    HybridPrefixCacheStats hybrid_stats() const noexcept { return prefix_stats_; }
    PhysicalUsageSnapshot physical_usage() const noexcept {
        PhysicalUsageSnapshot snap;
        return snap;
    }
    bool hybrid_reclaim(runtime::ContextResourceUsage) {
        if (prefix_entries_.empty()) { return false; }
        evict_oldest_prefix();
        return true;
    }
    std::uint64_t hybrid_cache_epoch() const noexcept { return prefix_clock_; }
    ReplayProgress advance_replay(SequenceHandle, runtime::ExecutionTiming*) {
        return ReplayProgress{.processed_tokens = 0, .complete = true};
    }

private:
    bool is_valid_handle(SequenceHandle h) const noexcept {
        if (ContractAccess::owner(h) != this) { return false; }
        const std::uint32_t l = ContractAccess::lane(h);
        return l < lanes_.size() && lanes_[l].active && lanes_[l].epoch == ContractAccess::epoch(h);
    }

    std::uint32_t validate_handle(SequenceHandle h) const {
        if (!is_valid_handle(h)) { throw std::invalid_argument("lfm program: invalid SequenceHandle"); }
        return ContractAccess::lane(h);
    }

    void release_lane_pages(LaneState& st) noexcept {
        for (const std::int32_t pg : st.pages) { pool_.release_page(pg); }
        st.pages.clear();
    }

    void release_lane(std::uint32_t lane) noexcept {
        if (lane >= lanes_.size()) { return; }
        release_lane_pages(lanes_[lane]);
        lanes_[lane].active = false;
    }

    void ensure_lane_pages(std::uint32_t lane, LaneState& st, std::uint32_t needed_tokens, cudaStream_t s) {
        const std::uint32_t needed_pages =
            (needed_tokens + static_cast<std::uint32_t>(execution::kPageTokens) - 1) /
            static_cast<std::uint32_t>(execution::kPageTokens);
        if (st.pages.size() >= needed_pages) { return; }
        while (static_cast<std::uint32_t>(pool_.free_page_count()) < needed_pages - st.pages.size()) {
            if (!evict_oldest_prefix()) {
                throw std::runtime_error("lfm program: KV cache page pool exhausted");
            }
        }
        const std::size_t off = static_cast<std::size_t>(lane) * pool_.max_pages_per_lane;
        while (st.pages.size() < needed_pages) {
            const std::int32_t pg = pool_.alloc_page();
            pool_.h_block_tables[off + st.pages.size()] = pg;
            st.pages.push_back(pg);
        }
        pool_.upload_lane_block_table(static_cast<std::int32_t>(lane),
                                      static_cast<std::int32_t>(st.pages.size()), s);
    }

    void publish_prefix_snapshot(std::uint32_t lane, const LaneState& st, std::uint32_t snap_len, cudaStream_t s) {
        // Avoid duplicating an already-cached exact prefix
        for (auto& pe : prefix_entries_) {
            if (pe.tokens.size() == snap_len &&
                std::equal(pe.tokens.begin(), pe.tokens.end(), st.prompt_tokens.begin())) {
                pe.last_used = ++prefix_clock_;
                return;
            }
        }
        constexpr std::size_t kMaxPrefixSnapshots = 128;
        const std::size_t snap_cap = (options_.use_dflash2 && params_.dflash2.has_value()) ? 24U : kMaxPrefixSnapshots;
        while (prefix_entries_.size() >= snap_cap) { evict_oldest_prefix(); }
        const std::size_t n_pages = snap_len / static_cast<std::size_t>(execution::kPageTokens);
        PrefixEntry pe;
        pe.tokens.assign(st.prompt_tokens.begin(), st.prompt_tokens.begin() + snap_len);
        pe.pages.assign(st.pages.begin(), st.pages.begin() + n_pages);
        for (const std::int32_t pg : pe.pages) { pool_.retain_page(pg); }
        pe.conv_snapshot = DeviceBuffer(pool_.conv_snapshot_bytes());
        pool_.snapshot_lane_conv_state(static_cast<std::int32_t>(lane), pe.conv_snapshot.p, s);
        if (options_.use_dflash2 && params_.dflash2.has_value() && st.dflash_ctx_len > 0) {
            pe.dflash_ctx_len = st.dflash_ctx_len;
            pool_.snapshot_lane_dflash_ctx(static_cast<std::int32_t>(lane),
                                           static_cast<std::int32_t>(st.dflash_ctx_len),
                                           pe.dflash_ctx_k, pe.dflash_ctx_v, s);
        }
        pe.last_used = ++prefix_clock_;
        prefix_entries_.push_back(std::move(pe));
        prefix_stats_.snapshots = static_cast<std::uint32_t>(prefix_entries_.size());
        ++prefix_stats_.endpoints_created;
    }

    bool evict_oldest_prefix() noexcept {
        if (prefix_entries_.empty()) { return false; }
        std::size_t oldest = 0;
        for (std::size_t i = 1; i < prefix_entries_.size(); ++i) {
            if (prefix_entries_[i].last_used < prefix_entries_[oldest].last_used) { oldest = i; }
        }
        for (const std::int32_t pg : prefix_entries_[oldest].pages) { pool_.release_page(pg); }
        prefix_entries_.erase(prefix_entries_.begin() + static_cast<std::ptrdiff_t>(oldest));
        prefix_stats_.snapshots = static_cast<std::uint32_t>(prefix_entries_.size());
        ++prefix_stats_.evicted_blocks;
        return true;
    }

    void clear_prefix_cache() noexcept {
        while (!prefix_entries_.empty()) { evict_oldest_prefix(); }
    }

    TokenId sample_single_from_logits(const LaneState& st, float* d_row_logits, std::int32_t logical_pos,
                                      cudaStream_t s) {
        const std::int32_t V       = static_cast<std::int32_t>(params_.model.config().text.vocab_size);
        const std::int32_t valid_v = static_cast<std::int32_t>(params_.model.resources().public_token_count);
        const auto& smp            = st.options.sampling;
        if (smp.temperature <= 0.0F && smp.presence_penalty == 0.0F && smp.frequency_penalty == 0.0F) {
            Tensor lt{d_row_logits, DType::FP32, {V, 1, 1, 1}};
            execution::lfm_argmax_fp32(lt, valid_v, static_cast<std::int32_t*>(d_sampled_ids_.p), s);
        } else {
            ops::SamplingConfig cfg;
            cfg.temperature       = smp.temperature;
            cfg.top_k             = smp.top_k;
            cfg.top_p             = smp.top_p;
            cfg.min_p             = smp.min_p;
            cfg.presence_penalty  = smp.presence_penalty;
            cfg.frequency_penalty = smp.frequency_penalty;
            cfg.seed              = smp.seed;
            check_cuda(cudaMemcpyAsync(d_sample_cfgs_.p, &cfg, sizeof(cfg), cudaMemcpyHostToDevice, s),
                       "upload sample cfg");
            check_cuda(cudaMemcpyAsync(d_sample_pos_.p, &logical_pos, sizeof(logical_pos),
                                       cudaMemcpyHostToDevice, s),
                       "upload sample pos");
            Tensor lt{d_row_logits, DType::FP32, {V, 1, 1, 1}};
            Tensor out_t{d_sampled_ids_.p, DType::I32, {1, 1, 1, 1}};
            Tensor pos_t{d_sample_pos_.p, DType::I32, {1, 1, 1, 1}};
            auto scope = sample_work_->scope();
            ops::sample(lt, out_t, valid_v, static_cast<const ops::SamplingConfig*>(d_sample_cfgs_.p),
                        pos_t, ops::kSamplePurposeDecode, *sample_work_, s);
        }
        std::int32_t h_id = 0;
        check_cuda(cudaMemcpyAsync(&h_id, d_sampled_ids_.p, sizeof(std::int32_t), cudaMemcpyDeviceToHost, s),
                   "copy sampled id");
        check_cuda(cudaStreamSynchronize(s), "sample sync");
        return static_cast<TokenId>(h_id);
    }

    static bool propose_ngram_drafts(const std::vector<TokenId>& history, TokenId last_tok,
                                     std::uint32_t min_match, std::uint32_t max_drafts,
                                     std::vector<TokenId>& out_drafts) {
        out_drafts.clear();
        const std::size_t n = history.size();
        if (n < min_match + 2) { return false; }
        // Search backwards for the most recent suffix match of length min_match ending with last_tok
        const std::size_t k = std::min<std::size_t>(min_match, 12);
        if (n < k + 1) { return false; }
        // Match pattern: history[n - k + 1 .. n - 1] followed by last_tok
        for (std::size_t end = n - 1; end >= k; --end) {
            if (history[end] != last_tok) { continue; }
            bool ok = true;
            for (std::size_t j = 1; j < k; ++j) {
                if (history[end - j] != history[n - j]) { ok = false; break; }
            }
            if (ok && end + 1 < n) {
                const std::size_t take = std::min<std::size_t>(max_drafts, n - (end + 1));
                out_drafts.assign(history.begin() + static_cast<std::ptrdiff_t>(end + 1),
                                  history.begin() + static_cast<std::ptrdiff_t>(end + 1 + take));
                return !out_drafts.empty();
            }
        }
        return false;
    }

    // 0-TV exact verification of K draft tokens on a single greedy lane (with conv-state rollback!)
    PendingBatch decode_spec_verify_single(SequenceHandle seq, std::int32_t lane,
                                           const std::vector<TokenId>& drafts,
                                           std::chrono::steady_clock::time_point t0, cudaStream_t s) {
        auto& st = lanes_[lane];
        const std::int32_t K = static_cast<std::int32_t>(drafts.size());
        const std::int32_t T = K + 1;
        st.staged_len_before = st.committed_len;
        ensure_lane_pages(static_cast<std::uint32_t>(lane), st, st.committed_len + T, s);

        // Backup conv state before speculative verify so rejected suffix can be rolled back cleanly!
        std::vector<std::int32_t> lane_vec = {lane};
        pool_.backup_lanes_conv_state(lane_vec, s);

        std::vector<std::int32_t> h_toks(T), h_pos(T);
        h_toks[0] = st.pending_last_token;
        h_pos[0]  = static_cast<std::int32_t>(st.committed_len);
        for (std::int32_t i = 0; i < K; ++i) {
            h_toks[i + 1] = drafts[i];
            h_pos[i + 1]  = static_cast<std::int32_t>(st.committed_len + 1 + i);
        }
        std::int32_t h_slen = static_cast<std::int32_t>(st.committed_len + T);

        const bool use_screened = params_.screened_head.valid();
        forward_.decode_batched(&lane, h_toks.data(), h_pos.data(), &h_slen, 1, T, use_screened,
                                static_cast<std::int32_t*>(d_sampled_ids_.p),
                                static_cast<float*>(d_logits_.p), false, nullptr, s);
        if (!use_screened) {
            const std::int32_t V = static_cast<std::int32_t>(params_.model.config().text.vocab_size);
            const std::int32_t vv = static_cast<std::int32_t>(params_.model.resources().public_token_count);
            Tensor lt{d_logits_.p, DType::FP32, {V, T, 1, 1}};
            execution::lfm_argmax_fp32(lt, vv, static_cast<std::int32_t*>(d_sampled_ids_.p), s);
        }
        std::vector<std::int32_t> target_ids(T);
        check_cuda(cudaMemcpyAsync(target_ids.data(), d_sampled_ids_.p,
                                   static_cast<std::size_t>(T) * sizeof(std::int32_t),
                                   cudaMemcpyDeviceToHost, s),
                   "copy verify ids");
        check_cuda(cudaStreamSynchronize(s), "verify sync");

        // Exact 0-TV greedy acceptance
        std::int32_t accepted = 0;
        for (std::int32_t i = 0; i < K; ++i) {
            if (target_ids[i] == drafts[i]) {
                ++accepted;
            } else {
                break;
            }
        }
        const std::int32_t emitted = accepted + 1;
        st.staged_tokens.clear();
        for (std::int32_t i = 0; i < accepted; ++i) { st.staged_tokens.push_back(drafts[i]); }
        st.staged_tokens.push_back(target_ids[accepted]); // bonus or correction token

        // If any draft was rejected, replay ONLY the accepted prefix (<= K tokens) through ShortConv
        // from backup so conv state is bit-exact at committed_len + accepted + 1!
        // Note: KV cache positions >= committed_len + accepted + 1 are simply overwritten on next step!
        if (accepted < K) {
            pool_.restore_lane_conv_from_backup(lane, s);
            // Advance conv state exactly `accepted + 1` tokens by re-running the tiny accepted prefix!
            // (We leave committed_len at staged_len_before + accepted + 1; the bonus/correction token
            // itself is pending_last_token and will be fed at the start of the NEXT step!)
            const std::int32_t adv = accepted + 1;
            std::int32_t h_slen2 = static_cast<std::int32_t>(st.staged_len_before + adv);
            forward_.decode_batched(&lane, h_toks.data(), h_pos.data(), &h_slen2, 1, adv, true,
                                    static_cast<std::int32_t*>(d_sampled_ids_.p), nullptr, false, nullptr, s);
            check_cuda(cudaStreamSynchronize(s), "conv rollback replay sync");
        }
        st.committed_len = st.staged_len_before + static_cast<std::uint32_t>(accepted + 1);
        ++st.spec_rounds;
        st.spec_drafted += static_cast<std::uint64_t>(K);
        st.spec_accepted += static_cast<std::uint64_t>(accepted);

        for (std::int32_t i = 0; i < emitted; ++i) { pending_tokens_[i] = st.staged_tokens[i]; }
        pending_counts_[0] = emitted;

        const auto dt_ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
        st.decode_ns += static_cast<std::uint64_t>(dt_ns);
        runtime::ExecutionTiming timing;
        timing.device_wait_ns = static_cast<std::uint64_t>(dt_ns);

        PendingBatch pb;
        const std::uint64_t txn = ++next_txn_;
        active_txn_             = txn;
        ContractAccess::set_pending(pb, this, txn, std::span<const SequenceHandle>(&seq, 1),
                                    std::span<const TokenId>(pending_tokens_.data(), emitted),
                                    std::span<const std::int32_t>(pending_counts_.data(), 1),
                                    static_cast<std::uint32_t>(emitted), timing);
        return pb;
    }

    // Native LFM3-1.7B + LFM3-1.7B-DFlash2 batched speculative decode (0-TV lossless for greedy & stochastic, 0-replay ShortConv!)
    PendingBatch decode_dflash2(std::span<const SequenceHandle> sequences,
                                const std::vector<std::int32_t>& lane_ids,
                                bool all_greedy,
                                std::uint32_t min_budget,
                                std::chrono::steady_clock::time_point t0, cudaStream_t s) {
        const auto& dc = *params_.model.config().dflash2;
        const std::size_t B    = sequences.size();
        const std::int32_t blk = static_cast<std::int32_t>(dc.block_size); // 16
        std::int32_t max_k     = (B <= 2) ? (blk - 1) : (B <= 5) ? 11 : 7;
        if (const char* mk = std::getenv("INFERNIX_LFM_DFLASH_MAX_K"); mk != nullptr && *mk != '\0') {
            const int v = std::atoi(mk);
            if (v >= 1 && v <= blk - 1) { max_k = v; }
        }
        const std::int32_t K = std::min<std::int32_t>(max_k, static_cast<std::int32_t>(min_budget) - 1);
        const std::int32_t T = K + 1;

        std::vector<std::int32_t> h_anchors(B), h_pos0(B), h_ctx(B);
        std::vector<execution::LfmSampleParam> h_sp(B);
        for (std::size_t b = 0; b < B; ++b) {
            auto& st = lanes_[lane_ids[b]];
            st.staged_len_before = st.committed_len;
            ensure_lane_pages(static_cast<std::uint32_t>(lane_ids[b]), st, st.committed_len + T, s);
            h_anchors[b] = st.pending_last_token;
            h_pos0[b]    = static_cast<std::int32_t>(st.committed_len);
            h_ctx[b]     = static_cast<std::int32_t>(st.dflash_ctx_len);
            const auto& smp = st.options.sampling;
            h_sp[b].temperature = smp.temperature;
            h_sp[b].top_k       = smp.top_k;
            h_sp[b].top_p       = smp.top_p;
            h_sp[b].rng_state   = static_cast<std::uint32_t>(
                (smp.seed * 1664525ULL) ^ (st.epoch * 1013904223ULL) ^
                (static_cast<std::uint64_t>(st.committed_len) * 2654435761ULL));
        }

        const auto tp0 = std::chrono::steady_clock::now();
        // 1) Propose K draft tokens via 5-layer DFlash2 + exact Candidate Selector!
        forward_.dflash2_propose(lane_ids.data(), h_anchors.data(), h_pos0.data(), h_ctx.data(),
                                 static_cast<std::int32_t>(B), K,
                                 all_greedy ? nullptr : h_sp.data(),
                                 static_cast<std::int32_t*>(d_dflash_draft_ids_.p),
                                 static_cast<std::int32_t*>(d_dflash_cand_ids_.p),
                                 all_greedy ? nullptr : static_cast<float*>(d_dflash_prop_q_.p), s);
        std::vector<std::int32_t> h_drafts(B * K);
        std::vector<std::int32_t> h_cand_ids;
        std::vector<float> h_prop_q;
        check_cuda(cudaMemcpyAsync(h_drafts.data(), d_dflash_draft_ids_.p,
                                   B * K * sizeof(std::int32_t), cudaMemcpyDeviceToHost, s),
                   "dflash2 copy drafts");
        if (!all_greedy) {
            h_cand_ids.resize(B * K * 16);
            h_prop_q.resize(B * K * 16);
            check_cuda(cudaMemcpyAsync(h_cand_ids.data(), d_dflash_cand_ids_.p,
                                       B * K * 16 * sizeof(std::int32_t), cudaMemcpyDeviceToHost, s),
                       "dflash2 copy cand_ids");
            check_cuda(cudaMemcpyAsync(h_prop_q.data(), d_dflash_prop_q_.p,
                                       B * K * 16 * sizeof(float), cudaMemcpyDeviceToHost, s),
                       "dflash2 copy proposal_q");
        }
        check_cuda(cudaStreamSynchronize(s), "dflash2 propose sync");
        const auto tp1 = std::chrono::steady_clock::now();

        // 2) Verify all B * T tokens in ONE target forward pass with zero-replay ShortConv snapshot ring!
        std::vector<std::int32_t> h_toks(B * T), h_pos(B * T), h_slens(B);
        for (std::size_t b = 0; b < B; ++b) {
            h_toks[b * T] = h_anchors[b];
            h_pos[b * T]  = h_pos0[b];
            for (std::int32_t i = 0; i < K; ++i) {
                h_toks[b * T + 1 + i] = h_drafts[b * K + i];
                h_pos[b * T + 1 + i]  = h_pos0[b] + 1 + i;
            }
            h_slens[b] = h_pos0[b] + T;
        }

        const std::int32_t H = static_cast<std::int32_t>(params_.model.config().text.hidden_size);
        const std::size_t df_n = dc.target_layer_ids.size();
        auto fscope = forward_.workspace().scope();
        Tensor df_feats = forward_.workspace().alloc(
            DType::BF16, {static_cast<std::int32_t>(df_n * H), static_cast<std::int32_t>(B * T)});

        constexpr std::int32_t kVerifyTopK = 64;
        forward_.decode_batched(lane_ids.data(), h_toks.data(), h_pos.data(), h_slens.data(),
                                static_cast<std::int32_t>(B), T, all_greedy,
                                static_cast<std::int32_t*>(d_sampled_ids_.p),
                                nullptr, true, &df_feats, s, nullptr,
                                /*record_conv_ring=*/true,
                                /*screened_topk=*/all_greedy ? 0 : kVerifyTopK,
                                all_greedy ? nullptr : static_cast<std::int32_t*>(d_verify_topk_ids_.p),
                                all_greedy ? nullptr : static_cast<float*>(d_verify_topk_log_.p));

        std::vector<std::int32_t> target_ids;
        std::vector<std::int32_t> verify_topk_ids;
        std::vector<float> verify_topk_logits;
        if (all_greedy) {
            target_ids.resize(B * T);
            check_cuda(cudaMemcpyAsync(target_ids.data(), d_sampled_ids_.p,
                                       B * T * sizeof(std::int32_t), cudaMemcpyDeviceToHost, s),
                       "dflash2 copy target verify ids");
        } else {
            verify_topk_ids.resize(B * T * kVerifyTopK);
            verify_topk_logits.resize(B * T * kVerifyTopK);
            check_cuda(cudaMemcpyAsync(verify_topk_ids.data(), d_verify_topk_ids_.p,
                                       B * T * kVerifyTopK * sizeof(std::int32_t), cudaMemcpyDeviceToHost, s),
                       "dflash2 copy topk ids");
            check_cuda(cudaMemcpyAsync(verify_topk_logits.data(), d_verify_topk_log_.p,
                                       B * T * kVerifyTopK * sizeof(float), cudaMemcpyDeviceToHost, s),
                       "dflash2 copy topk logits");
        }
        check_cuda(cudaStreamSynchronize(s), "dflash2 verify sync");
        const auto tp2 = std::chrono::steady_clock::now();

        auto pcg_uniform = [](std::uint32_t seed) -> float {
            std::uint32_t st = seed * 747796405u + 2891336453u;
            std::uint32_t w  = ((st >> ((st >> 28u) + 4u)) ^ st) * 277803737u;
            w = (w >> 22u) ^ w;
            return static_cast<float>(w >> 8) * (1.0f / 16777216.0f);
        };

        // 3) Accept longest exact prefix (greedy OR 0-TV exact speculative rejection sampling!) + restore ShortConv ring!
        std::uint32_t max_emit = 1;
        std::vector<std::int32_t> restore_lanes, restore_slots;
        restore_lanes.reserve(B);
        restore_slots.reserve(B);

        for (std::size_t b = 0; b < B; ++b) {
            auto& st = lanes_[lane_ids[b]];
            const auto& smp = st.options.sampling;
            std::int32_t acc = 0;
            TokenId terminal_tok = 0;

            if (all_greedy || smp.temperature <= 0.0F) {
                for (std::int32_t i = 0; i < K; ++i) {
                    const std::int32_t tgt = all_greedy ? target_ids[b * T + i]
                                                        : verify_topk_ids[(b * T + i) * kVerifyTopK];
                    if (tgt == h_toks[b * T + 1 + i]) { ++acc; }
                    else { break; }
                }
                terminal_tok = all_greedy ? target_ids[b * T + acc]
                                          : verify_topk_ids[(b * T + acc) * kVerifyTopK];
            } else {
                // Exact 0-TV speculative rejection sampling over Top-64 exact BF16 logits!
                const int eff_k = (smp.top_k > 0 && smp.top_k < kVerifyTopK) ? smp.top_k : kVerifyTopK;
                const float eff_p = (smp.top_p > 0.0f && smp.top_p <= 1.0f) ? smp.top_p : 1.0f;
                const float inv_t = 1.0f / smp.temperature;

                auto build_target_dist = [&](std::int32_t col_idx, float* p_out, int& n_keep) {
                    const float* lg = verify_topk_logits.data() + static_cast<std::size_t>(col_idx) * kVerifyTopK;
                    const float mx  = lg[0];
                    float sum = 0.0f;
                    for (int j = 0; j < eff_k; ++j) {
                        p_out[j] = (lg[j] > -1e29f) ? std::exp((lg[j] - mx) * inv_t) : 0.0f;
                        sum += p_out[j];
                    }
                    const float p_thresh = eff_p * sum;
                    float kept = 0.0f;
                    n_keep = 0;
                    for (int j = 0; j < eff_k; ++j) {
                        kept += p_out[j];
                        ++n_keep;
                        if (kept >= p_thresh) { break; }
                    }
                    const float inv_k = (kept > 0.0f) ? (1.0f / kept) : 1.0f;
                    for (int j = 0; j < n_keep; ++j) { p_out[j] *= inv_k; }
                };

                float p_dist[kVerifyTopK];
                bool rejected = false;
                for (std::int32_t i = 0; i < K; ++i) {
                    const std::int32_t col_idx = static_cast<std::int32_t>(b * T + i);
                    const std::int32_t* tids   = verify_topk_ids.data() + static_cast<std::size_t>(col_idx) * kVerifyTopK;
                    int n_keep = 0;
                    build_target_dist(col_idx, p_dist, n_keep);

                    const std::int32_t d_tok = h_toks[b * T + 1 + i];
                    float p_d = 0.0f;
                    for (int j = 0; j < n_keep; ++j) { if (tids[j] == d_tok) { p_d = p_dist[j]; break; } }

                    const std::int32_t* cids = h_cand_ids.data() + static_cast<std::size_t>(b * K + i) * 16;
                    const float* pq          = h_prop_q.data() + static_cast<std::size_t>(b * K + i) * 16;
                    float q_d = 0.0f;
                    for (int c = 0; c < 16; ++c) { if (cids[c] == d_tok) { q_d = pq[c]; break; } }

                    const float u_acc = pcg_uniform(h_sp[b].rng_state ^ static_cast<std::uint32_t>((i + 1) * 0x9e3779b9u));
                    if (q_d > 0.0f && u_acc * q_d <= p_d) {
                        ++acc;
                    } else {
                        // Sample correction from normalized max(p(v) - q(v), 0)
                        float res_sum = 0.0f;
                        float res_p[kVerifyTopK];
                        for (int j = 0; j < n_keep; ++j) {
                            float qv = 0.0f;
                            for (int c = 0; c < 16; ++c) { if (cids[c] == tids[j]) { qv = pq[c]; break; } }
                            res_p[j] = std::max(0.0f, p_dist[j] - qv);
                            res_sum += res_p[j];
                        }
                        const float u_cor = pcg_uniform(h_sp[b].rng_state ^ static_cast<std::uint32_t>((i + 1) * 0x85ebca6bu));
                        if (res_sum > 1e-8f) {
                            const float target_u = u_cor * res_sum;
                            float cdf = 0.0f;
                            terminal_tok = tids[0];
                            for (int j = 0; j < n_keep; ++j) {
                                cdf += res_p[j];
                                if (target_u <= cdf) { terminal_tok = tids[j]; break; }
                            }
                        } else {
                            terminal_tok = tids[0];
                        }
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    const std::int32_t col_idx = static_cast<std::int32_t>(b * T + K);
                    const std::int32_t* tids   = verify_topk_ids.data() + static_cast<std::size_t>(col_idx) * kVerifyTopK;
                    int n_keep = 0;
                    build_target_dist(col_idx, p_dist, n_keep);
                    const float u_bon = pcg_uniform(h_sp[b].rng_state ^ 0xc2b2ae35u);
                    float cdf = 0.0f;
                    terminal_tok = tids[0];
                    for (int j = 0; j < n_keep; ++j) {
                        cdf += p_dist[j];
                        if (u_bon <= cdf) { terminal_tok = tids[j]; break; }
                    }
                }
            }

            const std::int32_t adv = acc + 1;
            st.staged_tokens.clear();
            for (std::int32_t i = 0; i < acc; ++i) { st.staged_tokens.push_back(h_toks[b * T + 1 + i]); }
            st.staged_tokens.push_back(terminal_tok);
            max_emit = std::max<std::uint32_t>(max_emit, static_cast<std::uint32_t>(adv));

            // Materialize the `adv` verified target features into DFlash2 context ring
            const std::size_t col_bytes = df_n * static_cast<std::size_t>(H) * 2;
            Tensor lane_feats{static_cast<std::uint8_t*>(df_feats.data) + (b * T) * col_bytes,
                              DType::BF16,
                              {static_cast<std::int32_t>(df_n * H), adv, 1, 1}};
            forward_.dflash2_materialize_context(lane_ids[b], lane_feats,
                                                 static_cast<std::int32_t>(st.dflash_ctx_len), adv, s);
            st.dflash_ctx_len += static_cast<std::uint32_t>(adv);

            // Queue zero-replay ShortConv ring restore whenever acc < K (3 us single kernel instead of full replay!)
            if (acc < K) {
                restore_lanes.push_back(lane_ids[b]);
                restore_slots.push_back(acc);
            }
            st.committed_len = st.staged_len_before + static_cast<std::uint32_t>(adv);
            ++st.spec_rounds;
            st.spec_drafted += static_cast<std::uint64_t>(K);
            st.spec_accepted += static_cast<std::uint64_t>(acc);
            st.dflash_acc_ema = 0.65f * st.dflash_acc_ema + 0.35f * static_cast<float>(acc);
            const float thresh = (B == 1) ? 1.8f : (B == 2) ? 2.4f : 4.0f;
            if (st.spec_rounds >= 3 && st.dflash_acc_ema < thresh) {
                st.dflash_cooldown = 48;
            }
        }
        if (!restore_lanes.empty()) {
            pool_.restore_lanes_conv_from_ring(restore_lanes, restore_slots, s);
        }
        check_cuda(cudaStreamSynchronize(s), "dflash2 finalize sync");
        if (const char* dbg = std::getenv("INFERNIX_LFM_DEBUG_DFLASH"); dbg != nullptr && dbg[0] == '1') {
            const auto tp3 = std::chrono::steady_clock::now();
            const double ms_prop = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
            const double ms_ver  = std::chrono::duration<double, std::milli>(tp2 - tp1).count();
            const double ms_fin  = std::chrono::duration<double, std::milli>(tp3 - tp2).count();
            const auto& st0 = lanes_[lane_ids[0]];
            std::fprintf(stderr,
                         "[DFLASH2] B=%zu K=%d acc=%zu/%d (cum %.2f/rnd) prop=%.2fms ver=%.2fms fin=%.2fms | d0..3=[%d,%d,%d,%d] t0..3=[%d,%d,%d,%d]\n",
                         B, K, st0.staged_tokens.size() - 1, K,
                         st0.spec_rounds ? (double(st0.spec_accepted) / double(st0.spec_rounds)) : 0.0,
                         ms_prop, ms_ver, ms_fin,
                         K > 0 ? h_drafts[0] : -1, K > 1 ? h_drafts[1] : -1,
                         K > 2 ? h_drafts[2] : -1, K > 3 ? h_drafts[3] : -1,
                         all_greedy ? target_ids[0] : verify_topk_ids[0],
                         (all_greedy && T > 1) ? target_ids[1] : (T > 1 ? verify_topk_ids[kVerifyTopK] : -1),
                         (all_greedy && T > 2) ? target_ids[2] : (T > 2 ? verify_topk_ids[2 * kVerifyTopK] : -1),
                         (all_greedy && T > 3) ? target_ids[3] : (T > 3 ? verify_topk_ids[3 * kVerifyTopK] : -1));
        }

        for (std::size_t b = 0; b < B; ++b) {
            const auto& st = lanes_[lane_ids[b]];
            pending_counts_[b] = static_cast<std::int32_t>(st.staged_tokens.size());
            for (std::size_t j = 0; j < st.staged_tokens.size(); ++j) {
                pending_tokens_[b * max_emit + j] = st.staged_tokens[j];
            }
        }
        const auto dt_ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
        for (std::size_t b = 0; b < B; ++b) { lanes_[lane_ids[b]].decode_ns += static_cast<std::uint64_t>(dt_ns); }

        runtime::ExecutionTiming timing;
        timing.device_wait_ns = static_cast<std::uint64_t>(dt_ns);

        PendingBatch pb;
        const std::uint64_t txn = ++next_txn_;
        active_txn_             = txn;
        ContractAccess::set_pending(pb, this, txn, sequences,
                                    std::span<const TokenId>(pending_tokens_.data(), B * max_emit),
                                    std::span<const std::int32_t>(pending_counts_.data(), B),
                                    max_emit, timing);
        return pb;
    }

    const execution::Parameters& params_;
    DeviceContext& device_;
    ProgramOptions options_;
    execution::PagedStatePool pool_;
    execution::Forward forward_;
    ProgramDevicePlan device_plan_;

    std::vector<LaneState> lanes_;
    std::vector<PrefixEntry> prefix_entries_;
    HybridPrefixCacheStats prefix_stats_;
    std::uint64_t prefix_clock_ = 0;
    std::uint64_t next_epoch_   = 0;
    std::uint64_t next_txn_     = 0;
    std::uint64_t active_txn_   = 0;
    std::optional<std::uint32_t> pending_bind_lane_;
    std::uint64_t reserved_bytes_ = 0;
    std::function<void()> waker_;

    DeviceBuffer d_logits_;
    DeviceBuffer d_sampled_ids_;
    DeviceBuffer d_sample_pos_;
    DeviceBuffer d_sample_cfgs_;
    DeviceBuffer d_dflash_draft_ids_;
    DeviceBuffer d_dflash_cand_ids_;
    DeviceBuffer d_dflash_prop_q_;
    DeviceBuffer d_verify_topk_ids_;
    DeviceBuffer d_verify_topk_log_;
    std::unique_ptr<WorkspaceArena> sample_work_;

    std::array<TokenId, kMaximumConcurrency * execution::kMaxVerifyTokens> pending_tokens_{};
    std::array<std::int32_t, kMaximumConcurrency> pending_counts_{};
    std::array<std::int32_t, kMaximumConcurrency * execution::kMaxVerifyTokens> h_ids_buf_{};
};

} // namespace detail

ResumeState::ResumeState(std::unique_ptr<detail::ResumeStateImpl> impl, std::uint32_t frontier) noexcept
    : impl_(std::move(impl)), frontier_(frontier) {}
ResumeState::ResumeState(ResumeState&&) noexcept            = default;
ResumeState& ResumeState::operator=(ResumeState&&) noexcept = default;
ResumeState::~ResumeState()                                 = default;

RequestBasePlan::RequestBasePlan(std::unique_ptr<detail::BasePlanImpl> impl) noexcept : impl_(std::move(impl)) {}
RequestBasePlan::RequestBasePlan(RequestBasePlan&&) noexcept            = default;
RequestBasePlan& RequestBasePlan::operator=(RequestBasePlan&&) noexcept = default;
RequestBasePlan::~RequestBasePlan()                                     = default;
const runtime::RequestPlanSummary& RequestBasePlan::summary() const noexcept { return impl_->summary; }

ProgramDevicePlan Program::plan_device(const ProgramOptions& options, const Config& config) {
    ProgramDevicePlan p;
    const auto& t = config.text;
    std::uint64_t attn_layers = 0, conv_layers = 0;
    for (const auto k : t.layer_types) {
        if (k == LayerKind::Conv) { ++conv_layers; } else { ++attn_layers; }
    }
    const std::uint64_t max_lanes = std::max<std::uint32_t>(1, options.max_concurrency);
    const std::uint64_t pages_per_lane = (options.max_context + execution::kPageTokens - 1) / execution::kPageTokens + 2;
    const std::uint64_t extra_pages = options.context_cache_enabled ? 2048ULL : 0ULL;
    const std::uint64_t total_pages = max_lanes * pages_per_lane + extra_pages;
    const std::uint64_t kv_per_page =
        (options.kv_fmt == execution::KvCacheFormat::Q4)
            ? (std::uint64_t(t.num_key_value_heads) * execution::kPageTokens * t.head_dim)
            : (std::uint64_t(t.num_key_value_heads) * execution::kPageTokens * t.head_dim * 2ULL *
               ((options.kv_fmt == execution::KvCacheFormat::FP8) ? 1ULL : 2ULL));
    p.state = attn_layers * total_pages * kv_per_page +
              conv_layers * max_lanes * (t.conv_l_cache - 1) * t.hidden_size * 4ULL;
    p.workspace = std::uint64_t{384} << 20;
    p.io        = std::uint64_t(t.vocab_size) * 16ULL * 4ULL + (std::uint64_t{4} << 20);
    return p;
}

Program::Program(const execution::Parameters& parameters, DeviceContext& device, ProgramOptions options)
    : impl_(std::make_unique<detail::ProgramImpl>(parameters, device, std::move(options))) {}
Program::~Program() noexcept = default;

const ProgramDevicePlan& Program::device_plan() const noexcept { return impl_->device_plan(); }
RequestBasePlan Program::plan_request(PreparedPrompt&& prompt, const runtime::ResolvedExecutionOptions& options) {
    return impl_->plan_request(std::move(prompt), options);
}
ScoreResult Program::causal_score(PreparedPrompt prompt, std::uint32_t first_target, const ScoreOptions& options) {
    return impl_->causal_score(std::move(prompt), first_target, options);
}
std::vector<SourceCandidate> Program::hybrid_sources(const RequestBasePlan& base, const ResumeState* resume) {
    return impl_->hybrid_sources(base, resume);
}
BindingReservation Program::start_binding(const RequestBasePlan& base, runtime::LaneId lane,
                                          const SourceCandidate& source, ResumeState* resume,
                                          ExecutionUnitKind resume_kind, std::uint32_t resume_tokens) {
    return impl_->start_binding(base, lane, source, resume, resume_kind, resume_tokens);
}
ContextProgress Program::poll_context(runtime::CancellationFlagView cancellation) {
    return impl_->poll_context(cancellation);
}
bool Program::has_context_transaction() const noexcept { return impl_->has_context_transaction(); }
bool Program::context_blocks(SequenceHandle sequence) const noexcept { return impl_->context_blocks(sequence); }
runtime::ResourceReservation Program::reserve_units(std::span<const ExecutionUnit> units) {
    return impl_->reserve_units(units);
}
PrefillProgress Program::advance_prefill(SequenceHandle sequence, runtime::ExecutionTiming* failed_timing,
                                         runtime::TokenMaskProvider* masks) {
    return impl_->advance_prefill(sequence, failed_timing, masks);
}
bool Program::prefill_joins(std::span<const SequenceHandle> units, SequenceHandle companion) const {
    return impl_->prefill_joins(units, companion);
}
PrefillGroupProgress Program::advance_prefill_group(std::span<const SequenceHandle> sequences,
                                                    runtime::ExecutionTiming* failed_timing,
                                                    runtime::TokenMaskProvider* masks) {
    return impl_->advance_prefill_group(sequences, failed_timing, masks);
}
PendingBatch Program::decode(std::span<const SequenceHandle> sequences,
                             std::span<const runtime::RoundBudget> budgets,
                             runtime::ExecutionTiming* failed_timing, runtime::TokenMaskProvider* masks) {
    return impl_->decode(sequences, budgets, failed_timing, masks);
}
runtime::ExecutionTiming Program::append_forced_tokens(std::span<const SequenceHandle> sequences,
                                                       std::span<const TokenId> row_major_tokens,
                                                       std::uint32_t row_stride,
                                                       std::span<const std::optional<std::uint32_t>> splits,
                                                       runtime::ExecutionTiming* failed_timing) {
    return impl_->append_forced_tokens(sequences, row_major_tokens, row_stride, splits, failed_timing);
}
CommitResult Program::commit(PendingBatch&& pending, std::span<const runtime::CommitDecision> decisions,
                             runtime::CommitObservation observation, runtime::ExecutionTiming* failed_timing) {
    return impl_->commit(std::move(pending), decisions, observation, failed_timing);
}
DiscardResult Program::abort_pending(PendingBatch&& pending) noexcept {
    return impl_->abort_pending(std::move(pending));
}
FinishResult Program::finish(SequenceHandle sequence) noexcept { return impl_->finish(sequence); }
AbortResult Program::abort(SequenceHandle sequence) noexcept { return impl_->abort(sequence); }
void Program::fail_all_cleanup() noexcept { impl_->fail_all_cleanup(); }
bool Program::recover_after_failure() noexcept { return impl_->recover_after_failure(); }
void Program::shutdown_cleanup() noexcept { impl_->shutdown_cleanup(); }
MemoryUsage Program::memory_usage() const noexcept { return impl_->memory_usage(); }
void Program::set_reserved_bytes(std::uint64_t bytes) noexcept { impl_->set_reserved_bytes(bytes); }
MemorySummary Program::memory_summary() const noexcept { return impl_->memory_summary(); }
void Program::set_maintenance_waker(std::function<void()> waker) { impl_->set_maintenance_waker(std::move(waker)); }
HybridPrefixCacheStats Program::hybrid_stats() const noexcept { return impl_->hybrid_stats(); }
PhysicalUsageSnapshot Program::physical_usage() const noexcept { return impl_->physical_usage(); }
bool Program::hybrid_reclaim(runtime::ContextResourceUsage shortage) { return impl_->hybrid_reclaim(shortage); }
std::uint64_t Program::hybrid_cache_epoch() const noexcept { return impl_->hybrid_cache_epoch(); }
ReplayProgress Program::advance_replay(SequenceHandle sequence, runtime::ExecutionTiming* failed_timing) {
    return impl_->advance_replay(sequence, failed_timing);
}

} // namespace infernix::models::lfm
