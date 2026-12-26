#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "models/lfm/execution/lfm_kernels.cuh"
#include "models/lfm/execution/parameters.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace infernix::models::lfm::execution {

struct PagedStatePool {
    const Config& config;
    KvCacheFormat kv_fmt = KvCacheFormat::FP8;
    std::int32_t max_lanes = 16;
    std::int32_t max_pages_per_lane = 0;
    std::int32_t total_pages = 0;
    std::int32_t num_attn_layers = 0;
    std::int32_t num_conv_layers = 0;

    // Layer index -> attn_idx or conv_idx
    std::vector<std::int32_t> layer_to_attn;
    std::vector<std::int32_t> layer_to_conv;

    // Paged KV cache per attention layer:
    //   BF16: [total_pages, Hkv, kPageTokens, D] * 2 bytes
    //   FP8:  [total_pages, Hkv, kPageTokens, D] * 1 byte + FP32 scales [total_pages, Hkv, kPageTokens]
    std::vector<DeviceBuffer> k_pages;
    std::vector<DeviceBuffer> v_pages;
    std::vector<DeviceBuffer> k_scales;
    std::vector<DeviceBuffer> v_scales;

    // ShortConv state per conv layer: [max_lanes, conv_l_cache - 1, H] BF16
    std::vector<DeviceBuffer> conv_states;
    // Backup conv state per conv layer for speculative rollback: [max_lanes, conv_l_cache - 1, H] BF16
    std::vector<DeviceBuffer> conv_states_backup;
    // Zero-replay ShortConv snapshot ring per conv layer: [max_lanes, kMaxVerifyTokens, conv_l_cache - 1, H] BF16
    std::vector<DeviceBuffer> conv_state_rings;
    DeviceBuffer d_conv_state_ptrs;
    DeviceBuffer d_conv_ring_ptrs;
    DeviceBuffer d_restore_lanes;
    DeviceBuffer d_restore_slots;

    // Device block tables: [max_lanes, max_pages_per_lane] I32
    DeviceBuffer block_tables;
    std::vector<std::int32_t> h_block_tables;

    // Optional DFlash2 context K/V ring buffers per drafter layer: [max_lanes, ctx_cap, Hkv_d, D_d] BF16
    std::int32_t dflash_ctx_cap = 0;
    std::vector<DeviceBuffer> dflash_ctx_k;
    std::vector<DeviceBuffer> dflash_ctx_v;

    // Free physical page stack + refcounts for zero-copy prefix cache sharing
    std::vector<std::int32_t> free_pages;
    std::vector<std::int32_t> page_refcounts;

    PagedStatePool(const Config& cfg, std::int32_t max_lanes_, std::int32_t max_context_,
                   KvCacheFormat kv_fmt_, std::int32_t extra_prefix_pages = 2048);

    [[nodiscard]] std::int32_t alloc_page();
    void retain_page(std::int32_t page);
    void release_page(std::int32_t page);
    [[nodiscard]] std::int32_t free_page_count() const noexcept {
        return static_cast<std::int32_t>(free_pages.size());
    }
    [[nodiscard]] std::uint64_t total_device_bytes() const noexcept;

    void upload_lane_block_table(std::int32_t lane, std::int32_t num_pages, cudaStream_t stream);
    void zero_lane_conv_state(std::int32_t lane, cudaStream_t stream);
    void snapshot_lane_conv_state(std::int32_t lane, void* dst_device_buf, cudaStream_t stream) const;
    void restore_lane_conv_state(std::int32_t lane, const void* src_device_buf, cudaStream_t stream);
    void backup_lanes_conv_state(const std::vector<std::int32_t>& lanes, cudaStream_t stream);
    void restore_lane_conv_from_backup(std::int32_t lane, cudaStream_t stream);
    void restore_lanes_conv_from_ring(const std::vector<std::int32_t>& lanes,
                                      const std::vector<std::int32_t>& acc_slots, cudaStream_t stream);
    void snapshot_lane_dflash_ctx(std::int32_t lane, std::int32_t ctx_len,
                                  std::vector<DeviceBuffer>& dst_k, std::vector<DeviceBuffer>& dst_v,
                                  cudaStream_t stream) const;
    void restore_lane_dflash_ctx(std::int32_t lane, std::int32_t ctx_len,
                                 const std::vector<DeviceBuffer>& src_k,
                                 const std::vector<DeviceBuffer>& src_v, cudaStream_t stream);
    [[nodiscard]] std::size_t conv_snapshot_bytes() const noexcept;
};

struct CapturedDecodeGraph {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    std::int32_t B = 0;
    std::int32_t T = 0;
    bool greedy_screened = false;

    ~CapturedDecodeGraph();
    CapturedDecodeGraph() = default;
    CapturedDecodeGraph(CapturedDecodeGraph&& o) noexcept;
    CapturedDecodeGraph& operator=(CapturedDecodeGraph&& o) noexcept;
    CapturedDecodeGraph(const CapturedDecodeGraph&) = delete;
    CapturedDecodeGraph& operator=(const CapturedDecodeGraph&) = delete;
};

class Forward {
public:
    Forward(const Parameters& params, PagedStatePool& pool, DeviceContext& device,
            std::int32_t prefill_chunk, bool use_cuda_graph);
    ~Forward();

    // Prefill T tokens on a single lane starting at absolute position pos0.
    // If out_last_logits is non-null, writes FP32 [V] logits for the last token.
    // If out_all_logits is non-null, writes FP32 [V, T] logits for all tokens (causal scoring).
    // If capture_dflash_ctx is true (and dflash2 exists), materializes DFlash2 context K/V into ring.
    void prefill_lane(std::int32_t lane, const std::int32_t* h_tokens, std::int32_t pos0,
                      std::int32_t T, float* d_last_logits, float* d_all_logits,
                      bool capture_dflash_ctx, std::int32_t dflash_ctx_pos0, cudaStream_t stream);

    // Batched decode/verify step: B lanes, each with T tokens (1 for standard decode, 2..16 for verify).
    // If screened_sample == true: uses L2-resident 2-bit Hadamard-32 + exact BF16 Top-128 LM head
    // to write sampled token ids directly into d_out_ids[B * T] (24x faster LM head, 100% CUDA Graph captured!).
    // If h_sample_params != nullptr, applies per-row temp/top_k/top_p inside the CUDA Graph; otherwise exact greedy.
    // Otherwise (screened_sample == false): writes exact FP32 [V, B*T] logits into d_out_logits.
    void decode_batched(const std::int32_t* h_lane_ids, const std::int32_t* h_tokens,
                        const std::int32_t* h_positions, const std::int32_t* h_seq_lens,
                        std::int32_t B, std::int32_t T, bool screened_sample,
                        std::int32_t* d_out_ids, float* d_out_logits,
                        bool capture_dflash_features, Tensor* dflash_feat_out, cudaStream_t stream,
                        const LfmSampleParam* h_sample_params = nullptr,
                        bool record_conv_ring = false,
                        std::int32_t screened_topk = 0,
                        std::int32_t* d_out_topk_ids = nullptr,
                        float* d_out_topk_logits = nullptr);

    // DFlash2: materialize context K/V from target features [5*H, W] at positions [ctx_pos0..ctx_pos0+W-1]
    void dflash2_materialize_context(std::int32_t lane, const Tensor& target_features,
                                     std::int32_t ctx_pos0, std::int32_t W, cudaStream_t stream);

    // DFlash2: propose K_out (<= block_size - 1) draft tokens + Top-16 candidate lattice & proposal_q
    // from anchor token at position pos0 for B lanes using exact split dynamic grouped conv + candidate selector.
    void dflash2_propose(const std::int32_t* h_lane_ids, const std::int32_t* h_anchor_tokens,
                         const std::int32_t* h_pos0, const std::int32_t* h_ctx_lens,
                         std::int32_t B, std::int32_t K_out,
                         const LfmSampleParam* h_sample_params,
                         std::int32_t* d_out_drafts, std::int32_t* d_out_cand_ids,
                         float* d_out_proposal_q, cudaStream_t stream);

    [[nodiscard]] WorkspaceArena& workspace() noexcept { return work_; }
    [[nodiscard]] std::uint64_t workspace_bytes() const noexcept { return work_.capacity(); }

private:
    void run_decode_body(std::int32_t B, std::int32_t T, bool screened_sample, bool use_sample_params,
                         std::int32_t* d_out_ids, float* d_out_logits,
                         bool capture_dflash_features, Tensor* dflash_feat_out,
                         bool record_conv_ring, std::int32_t screened_topk,
                         std::int32_t* d_out_topk_ids, float* d_out_topk_logits,
                         cudaStream_t stream);

    void run_dflash2_propose_body(std::int32_t B, std::int32_t K_out, bool use_sp,
                                  std::int32_t* d_out_drafts, std::int32_t* d_out_cand_ids,
                                  float* d_out_proposal_q, cudaStream_t stream);

    const Parameters& params_;
    PagedStatePool& pool_;
    DeviceContext& device_;
    std::int32_t prefill_chunk_ = 2048;
    bool use_cuda_graph_        = true;
    WorkspaceArena work_;

    // Fixed device buffers for CUDA Graph-safe decode/verify inputs
    DeviceBuffer d_lane_ids_;
    DeviceBuffer d_tokens_;
    DeviceBuffer d_positions_;
    DeviceBuffer d_seq_lens_;
    DeviceBuffer d_sample_params_;
    DeviceBuffer d_graph_out_ids_;    // [16 * 16] I32
    DeviceBuffer d_graph_out_logits_; // [V * 16] FP32 (for small-B non-screened graph)
    DeviceBuffer d_prefill_tokens_;
    DeviceBuffer d_prefill_positions_;
    DeviceBuffer d_prefill_lane_id_;
    DeviceBuffer d_dflash_ctx_lens_;
    DeviceBuffer d_dflash_block_pos_;
    DeviceBuffer d_dflash_block_toks_;
    DeviceBuffer d_dflash_anchors_;
    DeviceBuffer d_graph_dflash_feats_;
    DeviceBuffer d_graph_topk_ids_;
    DeviceBuffer d_graph_topk_logits_;
    DeviceBuffer d_graph_df_drafts_;
    DeviceBuffer d_graph_df_cands_;
    DeviceBuffer d_graph_df_prop_q_;

    std::unordered_map<std::uint64_t, CapturedDecodeGraph> decode_graphs_;
    std::unordered_map<std::uint64_t, CapturedDecodeGraph> dflash_propose_graphs_;
};

} // namespace infernix::models::lfm::execution
