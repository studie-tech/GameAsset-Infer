#include "models/lfm/execution/forward.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace infernix::models::lfm::execution {
namespace {

inline void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("lfm forward: ") + what + " failed: " + cudaGetErrorString(err));
    }
}

std::size_t compute_workspace_bytes(const Config& cfg, std::int32_t prefill_chunk) {
    const auto& t         = cfg.text;
    const std::size_t H   = t.hidden_size;
    const std::size_t I   = std::max<std::size_t>(t.intermediate_size, t.moe_intermediate_size);
    const std::size_t M   = static_cast<std::size_t>(std::max<std::int32_t>(prefill_chunk, 256));
    // Largest weight dequant scratch for prefill (3*H*H or I*H in BF16)
    const std::size_t max_w_elems = std::max<std::size_t>(3 * H * H, std::max<std::size_t>(I * H, t.vocab_size * H));
    const std::size_t w_scratch   = max_w_elems * 2;
    // Activations: h, x_norm, bcx(3*H), q/k/v/attn_out, ffn_mid(I), residual scratch, split-K partials, MoE packed
    const std::size_t moe_bytes =
        (t.num_experts > 0)
            ? (M * t.num_experts_per_tok * (2 * H + t.moe_intermediate_size) * 2)
            : 0;
    const std::size_t act_bytes = M * (10 * H + 3 * I) * 2 + moe_bytes + (std::size_t{64} << 20);
    return std::max<std::size_t>(w_scratch + act_bytes, std::size_t{256} << 20);
}

} // namespace

// ============================================================================
// PagedStatePool
// ============================================================================

PagedStatePool::PagedStatePool(const Config& cfg, std::int32_t max_lanes_, std::int32_t max_context_,
                               KvCacheFormat kv_fmt_, std::int32_t extra_prefix_pages)
    : config(cfg), kv_fmt(kv_fmt_), max_lanes(max_lanes_) {
    const auto& t = cfg.text;
    max_pages_per_lane = (max_context_ + kPageTokens - 1) / kPageTokens + 2;
    // Allocate enough pages for all lanes + shared prefix cache pool (capped sensibly)
    total_pages = max_lanes * max_pages_per_lane + extra_prefix_pages;

    layer_to_attn.assign(t.num_hidden_layers, -1);
    layer_to_conv.assign(t.num_hidden_layers, -1);
    for (std::uint32_t i = 0; i < t.num_hidden_layers; ++i) {
        if (t.layer_types[i] == LayerKind::Conv) {
            layer_to_conv[i] = num_conv_layers++;
        } else {
            layer_to_attn[i] = num_attn_layers++;
        }
    }

    const std::size_t kv_page_bytes =
        (kv_fmt == KvCacheFormat::Q4)
            ? (static_cast<std::size_t>(t.num_key_value_heads) * kPageTokens * (t.head_dim / 2))
            : (static_cast<std::size_t>(t.num_key_value_heads) * kPageTokens * t.head_dim *
               ((kv_fmt == KvCacheFormat::FP8) ? 1U : 2U));
    const std::size_t kv_bytes = static_cast<std::size_t>(total_pages) * kv_page_bytes;
    const std::size_t sc_bytes =
        static_cast<std::size_t>(total_pages) * t.num_key_value_heads * kPageTokens * sizeof(float);

    k_pages.resize(num_attn_layers);
    v_pages.resize(num_attn_layers);
    const bool has_scales = (kv_fmt == KvCacheFormat::FP8 || kv_fmt == KvCacheFormat::Q4);
    if (has_scales) {
        k_scales.resize(num_attn_layers);
        v_scales.resize(num_attn_layers);
    }
    for (std::int32_t a = 0; a < num_attn_layers; ++a) {
        k_pages[a] = DeviceBuffer(kv_bytes);
        v_pages[a] = DeviceBuffer(kv_bytes);
        if (has_scales) {
            k_scales[a] = DeviceBuffer(sc_bytes);
            v_scales[a] = DeviceBuffer(sc_bytes);
        }
    }

    const std::size_t conv_layer_bytes =
        static_cast<std::size_t>(max_lanes) * (t.conv_l_cache - 1) * t.hidden_size * 2;
    const std::size_t conv_ring_bytes =
        static_cast<std::size_t>(max_lanes) * kMaxVerifyTokens * (t.conv_l_cache - 1) * t.hidden_size * 2;
    conv_states.resize(num_conv_layers);
    conv_states_backup.resize(num_conv_layers);
    conv_state_rings.resize(num_conv_layers);
    std::vector<void*> h_st_ptrs(num_conv_layers), h_rg_ptrs(num_conv_layers);
    for (std::int32_t c = 0; c < num_conv_layers; ++c) {
        conv_states[c]        = DeviceBuffer(conv_layer_bytes);
        conv_states_backup[c] = DeviceBuffer(conv_layer_bytes);
        conv_state_rings[c]   = DeviceBuffer(conv_ring_bytes);
        check_cuda(cudaMemset(conv_states[c].p, 0, conv_layer_bytes), "zero conv_states");
        check_cuda(cudaMemset(conv_states_backup[c].p, 0, conv_layer_bytes), "zero conv_states_backup");
        h_st_ptrs[c] = conv_states[c].p;
        h_rg_ptrs[c] = conv_state_rings[c].p;
    }
    if (num_conv_layers > 0) {
        d_conv_state_ptrs = DeviceBuffer(static_cast<std::size_t>(num_conv_layers) * sizeof(void*));
        d_conv_ring_ptrs  = DeviceBuffer(static_cast<std::size_t>(num_conv_layers) * sizeof(void*));
        check_cuda(cudaMemcpy(d_conv_state_ptrs.p, h_st_ptrs.data(),
                              static_cast<std::size_t>(num_conv_layers) * sizeof(void*), cudaMemcpyHostToDevice),
                   "upload conv_state_ptrs");
        check_cuda(cudaMemcpy(d_conv_ring_ptrs.p, h_rg_ptrs.data(),
                              static_cast<std::size_t>(num_conv_layers) * sizeof(void*), cudaMemcpyHostToDevice),
                   "upload conv_ring_ptrs");
    }
    d_restore_lanes = DeviceBuffer(64 * sizeof(std::int32_t));
    d_restore_slots = DeviceBuffer(64 * sizeof(std::int32_t));

    const std::size_t bt_count = static_cast<std::size_t>(max_lanes) * max_pages_per_lane;
    h_block_tables.assign(bt_count, 0);
    block_tables = DeviceBuffer(bt_count * sizeof(std::int32_t));
    check_cuda(cudaMemset(block_tables.p, 0, bt_count * sizeof(std::int32_t)), "zero block_tables");

    free_pages.reserve(total_pages);
    page_refcounts.assign(total_pages, 0);
    for (std::int32_t p = total_pages - 1; p >= 0; --p) {
        free_pages.push_back(p);
    }

    if (cfg.dflash2.has_value()) {
        const auto& dc = *cfg.dflash2;
        dflash_ctx_cap = 512; // cyclic context window for DFlash2 drafter (configurable via env)
        if (const char* cap_env = std::getenv("INFERNIX_LFM_DFLASH_CTX_CAP"); cap_env != nullptr && *cap_env != '\0') {
            const int v = std::atoi(cap_env);
            if (v >= 128 && v <= 4096) { dflash_ctx_cap = v; }
        }
        const std::size_t ring_bytes =
            static_cast<std::size_t>(max_lanes) * dflash_ctx_cap * dc.num_key_value_heads * dc.head_dim * 2;
        dflash_ctx_k.resize(dc.num_hidden_layers);
        dflash_ctx_v.resize(dc.num_hidden_layers);
        for (std::uint32_t l = 0; l < dc.num_hidden_layers; ++l) {
            dflash_ctx_k[l] = DeviceBuffer(ring_bytes);
            dflash_ctx_v[l] = DeviceBuffer(ring_bytes);
        }
    }
}

std::int32_t PagedStatePool::alloc_page() {
    if (free_pages.empty()) {
        throw std::runtime_error("lfm state pool: out of KV cache pages");
    }
    const std::int32_t pg = free_pages.back();
    free_pages.pop_back();
    page_refcounts[pg] = 1;
    return pg;
}

void PagedStatePool::retain_page(std::int32_t page) {
    if (page >= 0 && page < total_pages) { ++page_refcounts[page]; }
}

void PagedStatePool::release_page(std::int32_t page) {
    if (page < 0 || page >= total_pages) { return; }
    if (page_refcounts[page] <= 0) { return; }
    if (--page_refcounts[page] == 0) {
        free_pages.push_back(page);
    }
}

std::uint64_t PagedStatePool::total_device_bytes() const noexcept {
    std::uint64_t tot = block_tables.bytes;
    for (const auto& b : k_pages) { tot += b.bytes; }
    for (const auto& b : v_pages) { tot += b.bytes; }
    for (const auto& b : k_scales) { tot += b.bytes; }
    for (const auto& b : v_scales) { tot += b.bytes; }
    for (const auto& b : conv_states) { tot += b.bytes; }
    for (const auto& b : conv_states_backup) { tot += b.bytes; }
    for (const auto& b : conv_state_rings) { tot += b.bytes; }
    for (const auto& b : dflash_ctx_k) { tot += b.bytes; }
    for (const auto& b : dflash_ctx_v) { tot += b.bytes; }
    return tot;
}

void PagedStatePool::upload_lane_block_table(std::int32_t lane, std::int32_t num_pages, cudaStream_t stream) {
    if (num_pages <= 0) { return; }
    const std::size_t off = static_cast<std::size_t>(lane) * max_pages_per_lane;
    check_cuda(cudaMemcpyAsync(static_cast<std::int32_t*>(block_tables.p) + off,
                               h_block_tables.data() + off,
                               static_cast<std::size_t>(num_pages) * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream),
               "upload lane block table");
}

std::size_t PagedStatePool::conv_snapshot_bytes() const noexcept {
    const auto& t = config.text;
    return static_cast<std::size_t>(num_conv_layers) * (t.conv_l_cache - 1) * t.hidden_size * 2;
}

void PagedStatePool::zero_lane_conv_state(std::int32_t lane, cudaStream_t stream) {
    const auto& t = config.text;
    const std::size_t lane_bytes = static_cast<std::size_t>(t.conv_l_cache - 1) * t.hidden_size * 2;
    for (std::int32_t c = 0; c < num_conv_layers; ++c) {
        auto* dst = static_cast<std::uint8_t*>(conv_states[c].p) + static_cast<std::size_t>(lane) * lane_bytes;
        check_cuda(cudaMemsetAsync(dst, 0, lane_bytes, stream), "zero_lane_conv_state");
    }
}

void PagedStatePool::snapshot_lane_conv_state(std::int32_t lane, void* dst_device_buf,
                                              cudaStream_t stream) const {
    const auto& t = config.text;
    const std::size_t lane_bytes = static_cast<std::size_t>(t.conv_l_cache - 1) * t.hidden_size * 2;
    auto* dst = static_cast<std::uint8_t*>(dst_device_buf);
    for (std::int32_t c = 0; c < num_conv_layers; ++c) {
        const auto* src =
            static_cast<const std::uint8_t*>(conv_states[c].p) + static_cast<std::size_t>(lane) * lane_bytes;
        check_cuda(cudaMemcpyAsync(dst + static_cast<std::size_t>(c) * lane_bytes, src, lane_bytes,
                                   cudaMemcpyDeviceToDevice, stream),
                   "snapshot_lane_conv_state");
    }
}

void PagedStatePool::restore_lane_conv_state(std::int32_t lane, const void* src_device_buf,
                                             cudaStream_t stream) {
    const auto& t = config.text;
    const std::size_t lane_bytes = static_cast<std::size_t>(t.conv_l_cache - 1) * t.hidden_size * 2;
    const auto* src = static_cast<const std::uint8_t*>(src_device_buf);
    for (std::int32_t c = 0; c < num_conv_layers; ++c) {
        auto* dst = static_cast<std::uint8_t*>(conv_states[c].p) + static_cast<std::size_t>(lane) * lane_bytes;
        check_cuda(cudaMemcpyAsync(dst, src + static_cast<std::size_t>(c) * lane_bytes, lane_bytes,
                                   cudaMemcpyDeviceToDevice, stream),
                   "restore_lane_conv_state");
    }
}

void PagedStatePool::backup_lanes_conv_state(const std::vector<std::int32_t>& lanes, cudaStream_t stream) {
    const auto& t = config.text;
    const std::size_t lane_bytes = static_cast<std::size_t>(t.conv_l_cache - 1) * t.hidden_size * 2;
    for (const std::int32_t lane : lanes) {
        for (std::int32_t c = 0; c < num_conv_layers; ++c) {
            const auto* src =
                static_cast<const std::uint8_t*>(conv_states[c].p) + static_cast<std::size_t>(lane) * lane_bytes;
            auto* dst =
                static_cast<std::uint8_t*>(conv_states_backup[c].p) + static_cast<std::size_t>(lane) * lane_bytes;
            check_cuda(cudaMemcpyAsync(dst, src, lane_bytes, cudaMemcpyDeviceToDevice, stream),
                       "backup_lanes_conv_state");
        }
    }
}

void PagedStatePool::restore_lane_conv_from_backup(std::int32_t lane, cudaStream_t stream) {
    const auto& t = config.text;
    const std::size_t lane_bytes = static_cast<std::size_t>(t.conv_l_cache - 1) * t.hidden_size * 2;
    for (std::int32_t c = 0; c < num_conv_layers; ++c) {
        const auto* src =
            static_cast<const std::uint8_t*>(conv_states_backup[c].p) + static_cast<std::size_t>(lane) * lane_bytes;
        auto* dst =
            static_cast<std::uint8_t*>(conv_states[c].p) + static_cast<std::size_t>(lane) * lane_bytes;
        check_cuda(cudaMemcpyAsync(dst, src, lane_bytes, cudaMemcpyDeviceToDevice, stream),
                   "restore_lane_conv_from_backup");
    }
}

void PagedStatePool::restore_lanes_conv_from_ring(const std::vector<std::int32_t>& lanes,
                                                  const std::vector<std::int32_t>& acc_slots,
                                                  cudaStream_t stream) {
    if (num_conv_layers <= 0 || lanes.empty()) { return; }
    const std::int32_t B = static_cast<std::int32_t>(lanes.size());
    check_cuda(cudaMemcpyAsync(d_restore_lanes.p, lanes.data(), static_cast<std::size_t>(B) * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream),
               "upload restore lanes");
    check_cuda(cudaMemcpyAsync(d_restore_slots.p, acc_slots.data(), static_cast<std::size_t>(B) * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream),
               "upload restore slots");
    const auto& t = config.text;
    lfm_short_conv_restore_ring(
        static_cast<void* const*>(d_conv_state_ptrs.p),
        static_cast<const void* const*>(d_conv_ring_ptrs.p),
        static_cast<const std::int32_t*>(d_restore_lanes.p),
        static_cast<const std::int32_t*>(d_restore_slots.p),
        num_conv_layers, B, static_cast<std::int32_t>(t.conv_l_cache - 1),
        static_cast<std::int32_t>(t.hidden_size), stream);
}

void PagedStatePool::snapshot_lane_dflash_ctx(std::int32_t lane, std::int32_t ctx_len,
                                              std::vector<DeviceBuffer>& dst_k,
                                              std::vector<DeviceBuffer>& dst_v,
                                              cudaStream_t stream) const {
    if (!config.dflash2.has_value() || ctx_len <= 0 || dflash_ctx_k.empty()) { return; }
    const auto& dc = *config.dflash2;
    const std::int32_t saved    = std::min(ctx_len, dflash_ctx_cap);
    const std::size_t tok_bytes = static_cast<std::size_t>(dc.num_key_value_heads) * dc.head_dim * 2;
    const std::size_t cp_bytes  = static_cast<std::size_t>(saved) * tok_bytes;
    const std::size_t lane_off  = static_cast<std::size_t>(lane) * dflash_ctx_cap * tok_bytes;
    dst_k.resize(dc.num_hidden_layers);
    dst_v.resize(dc.num_hidden_layers);
    for (std::uint32_t l = 0; l < dc.num_hidden_layers; ++l) {
        dst_k[l] = DeviceBuffer(cp_bytes);
        dst_v[l] = DeviceBuffer(cp_bytes);
        check_cuda(cudaMemcpyAsync(dst_k[l].p, static_cast<const std::uint8_t*>(dflash_ctx_k[l].p) + lane_off,
                                   cp_bytes, cudaMemcpyDeviceToDevice, stream),
                   "snapshot dflash ctx k");
        check_cuda(cudaMemcpyAsync(dst_v[l].p, static_cast<const std::uint8_t*>(dflash_ctx_v[l].p) + lane_off,
                                   cp_bytes, cudaMemcpyDeviceToDevice, stream),
                   "snapshot dflash ctx v");
    }
}

void PagedStatePool::restore_lane_dflash_ctx(std::int32_t lane, std::int32_t ctx_len,
                                             const std::vector<DeviceBuffer>& src_k,
                                             const std::vector<DeviceBuffer>& src_v,
                                             cudaStream_t stream) {
    if (!config.dflash2.has_value() || ctx_len <= 0 || src_k.empty() || dflash_ctx_k.empty()) { return; }
    const auto& dc = *config.dflash2;
    const std::size_t tok_bytes = static_cast<std::size_t>(dc.num_key_value_heads) * dc.head_dim * 2;
    const std::size_t lane_off  = static_cast<std::size_t>(lane) * dflash_ctx_cap * tok_bytes;
    for (std::uint32_t l = 0; l < dc.num_hidden_layers && l < src_k.size(); ++l) {
        check_cuda(cudaMemcpyAsync(static_cast<std::uint8_t*>(dflash_ctx_k[l].p) + lane_off,
                                   src_k[l].p, src_k[l].bytes, cudaMemcpyDeviceToDevice, stream),
                   "restore dflash ctx k");
        check_cuda(cudaMemcpyAsync(static_cast<std::uint8_t*>(dflash_ctx_v[l].p) + lane_off,
                                   src_v[l].p, src_v[l].bytes, cudaMemcpyDeviceToDevice, stream),
                   "restore dflash ctx v");
    }
}

// ============================================================================
// CapturedDecodeGraph
// ============================================================================

CapturedDecodeGraph::~CapturedDecodeGraph() {
    if (exec != nullptr) { cudaGraphExecDestroy(exec); }
    if (graph != nullptr) { cudaGraphDestroy(graph); }
}

CapturedDecodeGraph::CapturedDecodeGraph(CapturedDecodeGraph&& o) noexcept
    : graph(o.graph), exec(o.exec), B(o.B), T(o.T), greedy_screened(o.greedy_screened) {
    o.graph = nullptr;
    o.exec  = nullptr;
}

CapturedDecodeGraph& CapturedDecodeGraph::operator=(CapturedDecodeGraph&& o) noexcept {
    if (this != &o) {
        if (exec != nullptr) { cudaGraphExecDestroy(exec); }
        if (graph != nullptr) { cudaGraphDestroy(graph); }
        graph           = o.graph;
        exec            = o.exec;
        B               = o.B;
        T               = o.T;
        greedy_screened = o.greedy_screened;
        o.graph         = nullptr;
        o.exec          = nullptr;
    }
    return *this;
}

// ============================================================================
// Forward
// ============================================================================

Forward::Forward(const Parameters& params, PagedStatePool& pool, DeviceContext& device,
                 std::int32_t prefill_chunk, bool use_cuda_graph)
    : params_(params), pool_(pool), device_(device),
      prefill_chunk_(std::max<std::int32_t>(prefill_chunk, 256)),
      use_cuda_graph_(use_cuda_graph),
      work_(compute_workspace_bytes(params.model.config(), prefill_chunk_)) {
    const auto& t = params_.model.config().text;
    d_lane_ids_          = DeviceBuffer(64 * sizeof(std::int32_t));
    d_tokens_            = DeviceBuffer(256 * sizeof(std::int32_t));
    d_positions_         = DeviceBuffer(256 * sizeof(std::int32_t));
    d_seq_lens_          = DeviceBuffer(64 * sizeof(std::int32_t));
    d_sample_params_     = DeviceBuffer(64 * sizeof(LfmSampleParam));
    d_graph_out_ids_     = DeviceBuffer(256 * sizeof(std::int32_t));
    d_graph_out_logits_  = DeviceBuffer(static_cast<std::size_t>(t.vocab_size) * 16 * sizeof(float));
    d_prefill_tokens_    = DeviceBuffer(static_cast<std::size_t>(prefill_chunk_) * sizeof(std::int32_t));
    d_prefill_positions_ = DeviceBuffer(static_cast<std::size_t>(prefill_chunk_) * sizeof(std::int32_t));
    d_prefill_lane_id_   = DeviceBuffer(sizeof(std::int32_t));
    d_dflash_ctx_lens_   = DeviceBuffer(64 * sizeof(std::int32_t));
    d_dflash_block_pos_  = DeviceBuffer(256 * sizeof(std::int32_t));
    d_dflash_block_toks_ = DeviceBuffer(256 * sizeof(std::int32_t));
    d_dflash_anchors_    = DeviceBuffer(64 * sizeof(std::int32_t));
    if (params_.model.config().dflash2.has_value()) {
        const auto& dc = *params_.model.config().dflash2;
        const std::size_t df_cols = 160; // up to B=10, T=16
        d_graph_dflash_feats_ = DeviceBuffer(dc.target_layer_ids.size() * t.hidden_size * df_cols * 2);
        d_graph_topk_ids_     = DeviceBuffer(64 * df_cols * sizeof(std::int32_t));
        d_graph_topk_logits_  = DeviceBuffer(64 * df_cols * sizeof(float));
        d_graph_df_drafts_    = DeviceBuffer(df_cols * sizeof(std::int32_t));
        d_graph_df_cands_     = DeviceBuffer(16 * df_cols * sizeof(std::int32_t));
        d_graph_df_prop_q_    = DeviceBuffer(16 * df_cols * sizeof(float));
    }
    // Pre-warm cuBLAS at startup so the first prefill has zero cold-init stall!
    (void)get_cublas_handle();
}

Forward::~Forward() = default;

void Forward::prefill_lane(std::int32_t lane, const std::int32_t* h_tokens, std::int32_t pos0,
                           std::int32_t T, float* d_last_logits, float* d_all_logits,
                           bool capture_dflash_ctx, std::int32_t dflash_ctx_pos0, cudaStream_t stream) {
    const auto& cfg = params_.model.config();
    const auto& t   = cfg.text;
    const std::int32_t H   = static_cast<std::int32_t>(t.hidden_size);
    const std::int32_t V   = static_cast<std::int32_t>(t.vocab_size);
    const std::int32_t Hq  = static_cast<std::int32_t>(t.num_attention_heads);
    const std::int32_t Hkv = static_cast<std::int32_t>(t.num_key_value_heads);
    const std::int32_t D   = static_cast<std::int32_t>(t.head_dim);
    const std::int32_t I   = static_cast<std::int32_t>(t.intermediate_size);
    const std::int32_t K   = static_cast<std::int32_t>(t.conv_l_cache);

    std::vector<std::int32_t> h_pos(prefill_chunk_);
    check_cuda(cudaMemcpyAsync(d_prefill_lane_id_.p, &lane, sizeof(std::int32_t), cudaMemcpyHostToDevice, stream),
               "upload prefill lane");

    for (std::int32_t off = 0; off < T; off += prefill_chunk_) {
        const std::int32_t chunk = std::min(prefill_chunk_, T - off);
        const std::int32_t cpos0 = pos0 + off;
        for (std::int32_t i = 0; i < chunk; ++i) { h_pos[i] = cpos0 + i; }

        check_cuda(cudaMemcpyAsync(d_prefill_tokens_.p, h_tokens + off,
                                   static_cast<std::size_t>(chunk) * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, stream),
                   "upload prefill tokens");
        check_cuda(cudaMemcpyAsync(d_prefill_positions_.p, h_pos.data(),
                                   static_cast<std::size_t>(chunk) * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, stream),
                   "upload prefill positions");

        auto scope = work_.scope();
        Tensor h      = work_.alloc(DType::BF16, {H, chunk});
        Tensor x_norm = work_.alloc(DType::BF16, {H, chunk});
        Tensor op_out = work_.alloc(DType::BF16, {H, chunk});

        // Optional DFlash2 target hidden-state capture buffer
        const bool want_df = capture_dflash_ctx && cfg.dflash2.has_value() && params_.dflash2.has_value();
        Tensor df_feats;
        std::size_t df_n = 0;
        if (want_df) {
            df_n     = cfg.dflash2->target_layer_ids.size();
            df_feats = work_.alloc(DType::BF16, {static_cast<std::int32_t>(df_n * H), chunk});
        }

        lfm_embedding(static_cast<const std::int32_t*>(d_prefill_tokens_.p),
                      params_.token_embedding, h, chunk, stream);

        const std::int32_t* lane_bt =
            static_cast<const std::int32_t*>(pool_.block_tables.p) + lane * pool_.max_pages_per_lane;

        for (std::uint32_t li = 0; li < t.num_hidden_layers; ++li) {
            const auto& lp = params_.layers[li];
            lfm_rmsnorm(h, lp.operator_norm, t.norm_eps, x_norm, stream);

            {
                auto lscope = work_.scope();
                if (lp.kind == LayerKind::Conv) {
                    Tensor bcx  = work_.alloc(DType::BF16, {3 * H, chunk});
                    Tensor cy   = work_.alloc(DType::BF16, {H, chunk});
                    lfm_linear(x_norm, lp.conv.in_proj, bcx, work_, stream, false);
                    const std::int32_t cidx = pool_.layer_to_conv[li];
                    const std::size_t lane_bytes = static_cast<std::size_t>(K - 1) * H * 2;
                    void* lane_st = static_cast<std::uint8_t*>(pool_.conv_states[cidx].p) +
                                    static_cast<std::size_t>(lane) * lane_bytes;
                    lfm_short_conv_prefill(bcx, lp.conv.conv, lane_st, chunk, H, K, cy, stream);
                    lfm_linear(cy, lp.conv.out_proj, op_out, work_, stream, false);
                } else {
                    Tensor q     = work_.alloc(DType::BF16, {Hq * D, chunk});
                    Tensor k     = work_.alloc(DType::BF16, {Hkv * D, chunk});
                    Tensor v     = work_.alloc(DType::BF16, {Hkv * D, chunk});
                    Tensor a_out = work_.alloc(DType::BF16, {Hq * D, chunk});
                    lfm_qkv_proj(x_norm, lp.attn.q_proj, lp.attn.k_proj, lp.attn.v_proj, q, k, v, work_, stream);

                    void* gate_ptr = nullptr;
                    Tensor gate_t;
                    if (t.has_attn_gate && lp.attn.gate_proj.data != nullptr) {
                        gate_t = work_.alloc(DType::BF16, {Hq, chunk});
                        lfm_small_bf16_linear(x_norm, lp.attn.gate_proj, Hq, gate_t, stream);
                        gate_ptr = gate_t.data;
                    }

                    const bool is_sw = (lp.kind == LayerKind::SlidingAttention);
                    const float theta   = is_sw ? t.sliding_rope_theta : t.rope_theta;
                    const float partial = is_sw ? t.sliding_partial_rotary_factor : t.partial_rotary_factor;
                    const std::int32_t sw = is_sw ? static_cast<std::int32_t>(t.sliding_window) : 0;
                    const std::int32_t aidx = pool_.layer_to_attn[li];
                    const bool has_sc = (pool_.kv_fmt == KvCacheFormat::FP8 || pool_.kv_fmt == KvCacheFormat::Q4);
                    float* ks = has_sc ? static_cast<float*>(pool_.k_scales[aidx].p) : nullptr;
                    float* vs = has_sc ? static_cast<float*>(pool_.v_scales[aidx].p) : nullptr;

                    lfm_qk_norm_rope_kv_append(
                        q, k, v, lp.attn.q_norm, lp.attn.k_norm,
                        static_cast<const std::int32_t*>(d_prefill_positions_.p),
                        static_cast<const std::int32_t*>(pool_.block_tables.p), pool_.max_pages_per_lane,
                        static_cast<const std::int32_t*>(d_prefill_lane_id_.p),
                        pool_.k_pages[aidx].p, pool_.v_pages[aidx].p, ks, vs, pool_.kv_fmt,
                        1, chunk, Hq, Hkv, D, t.norm_eps, theta, partial, true, stream);

                    lfm_paged_attention_prefill(
                        q, lane_bt, pool_.k_pages[aidx].p, pool_.v_pages[aidx].p, ks, vs, pool_.kv_fmt,
                        gate_ptr, cpos0, chunk, Hq, Hkv, D, sw, work_, a_out, stream);

                    lfm_linear(a_out, lp.attn.out_proj, op_out, work_, stream, false);
                }
            }

            if (t.use_sandwich_norm) {
                lfm_post_norm_residual_add(h, op_out, lp.post_operator_norm, t.norm_eps, stream);
            } else {
                lfm_residual_add(h, op_out, stream);
            }

            // FFN (Dense SwiGLU or MoE)
            lfm_rmsnorm(h, lp.ffn_norm, t.norm_eps, x_norm, stream);
            {
                auto fscope = work_.scope();
                if (lp.is_moe) {
                    if (t.use_sandwich_norm) {
                        lfm_moe_forward(x_norm, lp.moe, static_cast<std::int32_t>(t.num_experts),
                                        static_cast<std::int32_t>(t.num_experts_per_tok),
                                        static_cast<std::int32_t>(t.moe_intermediate_size),
                                        t.use_expert_bias, t.norm_topk_prob, t.routed_scaling_factor,
                                        op_out, work_, stream, false);
                        lfm_post_norm_residual_add(h, op_out, lp.post_ffn_norm, t.norm_eps, stream);
                    } else {
                        lfm_moe_forward(x_norm, lp.moe, static_cast<std::int32_t>(t.num_experts),
                                        static_cast<std::int32_t>(t.num_experts_per_tok),
                                        static_cast<std::int32_t>(t.moe_intermediate_size),
                                        t.use_expert_bias, t.norm_topk_prob, t.routed_scaling_factor,
                                        h, work_, stream, true);
                    }
                } else {
                    Tensor mid = work_.alloc(DType::BF16, {I, chunk});
                    lfm_linear_swiglu(x_norm, lp.mlp.w1, lp.mlp.w3, mid, work_, stream);
                    if (t.use_sandwich_norm) {
                        lfm_linear(mid, lp.mlp.w2, op_out, work_, stream, false);
                        lfm_post_norm_residual_add(h, op_out, lp.post_ffn_norm, t.norm_eps, stream);
                    } else {
                        lfm_linear(mid, lp.mlp.w2, h, work_, stream, true);
                    }
                }
            }

            if (want_df) {
                for (std::size_t ti = 0; ti < df_n; ++ti) {
                    if (cfg.dflash2->target_layer_ids[ti] == li) {
                        // Copy h [H, chunk] into slice ti of df_feats [df_n * H, chunk] (2D pitched copy!)
                        const std::size_t row_bytes = static_cast<std::size_t>(H) * 2;
                        check_cuda(cudaMemcpy2DAsync(
                                       static_cast<std::uint8_t*>(df_feats.data) + ti * row_bytes,
                                       df_n * row_bytes, h.data, row_bytes, row_bytes, chunk,
                                       cudaMemcpyDeviceToDevice, stream),
                                   "capture dflash2 prefill features");
                    }
                }
            }
        }

        if (want_df) {
            dflash2_materialize_context(lane, df_feats, dflash_ctx_pos0 + off, chunk, stream);
        }

        // Compute output logits if requested
        const bool is_last_chunk = (off + chunk == T);
        if (d_all_logits != nullptr) {
            lfm_rmsnorm(h, params_.final_norm, t.norm_eps, x_norm, stream);
            Tensor logits_chunk{d_all_logits + static_cast<std::size_t>(off) * V, DType::FP32, {V, chunk, 1, 1}};
            lfm_exact_lm_head(x_norm, params_.output_head, logits_chunk, work_, stream);
        } else if (is_last_chunk && d_last_logits != nullptr) {
            Tensor h_last{static_cast<std::uint8_t*>(h.data) + static_cast<std::size_t>(chunk - 1) * H * 2,
                          DType::BF16,
                          {H, 1, 1, 1}};
            Tensor x_last = work_.alloc(DType::BF16, {H, 1});
            lfm_rmsnorm(h_last, params_.final_norm, t.norm_eps, x_last, stream);
            Tensor logits_last{d_last_logits, DType::FP32, {V, 1, 1, 1}};
            lfm_exact_lm_head(x_last, params_.output_head, logits_last, work_, stream);
        }
    }
}

void Forward::run_decode_body(std::int32_t B, std::int32_t T, bool screened_sample, bool use_sample_params,
                              std::int32_t* d_out_ids, float* d_out_logits,
                              bool capture_dflash_features, Tensor* dflash_feat_out,
                              bool record_conv_ring, std::int32_t screened_topk,
                              std::int32_t* d_out_topk_ids, float* d_out_topk_logits,
                              cudaStream_t stream) {
    const auto& cfg = params_.model.config();
    const auto& t   = cfg.text;
    const std::int32_t M   = B * T;
    const std::int32_t H   = static_cast<std::int32_t>(t.hidden_size);
    const std::int32_t V   = static_cast<std::int32_t>(t.vocab_size);
    const std::int32_t Hq  = static_cast<std::int32_t>(t.num_attention_heads);
    const std::int32_t Hkv = static_cast<std::int32_t>(t.num_key_value_heads);
    const std::int32_t D   = static_cast<std::int32_t>(t.head_dim);
    const std::int32_t I   = static_cast<std::int32_t>(t.intermediate_size);
    const std::int32_t K   = static_cast<std::int32_t>(t.conv_l_cache);

    // Scale splits cleanly with B and T so grid saturates all 48 GB10 SMs with zero serialization!
    const std::int32_t num_splits = (T > 1)
                                        ? ((B == 1) ? 8 : (B <= 2) ? 6 : 4)
                                        : ((B == 1) ? ((Hkv <= 4) ? 24 : 16)
                                         : (B == 2) ? ((Hkv <= 4) ? 16 : 12)
                                         : (B <= 5) ? 8
                                                    : 6);

    auto scope = work_.scope();
    Tensor h      = work_.alloc(DType::BF16, {H, M});
    Tensor x_norm = work_.alloc(DType::BF16, {H, M});
    Tensor op_out = work_.alloc(DType::BF16, {H, M});

    lfm_embedding(static_cast<const std::int32_t*>(d_tokens_.p), params_.token_embedding, h, M, stream);

    const std::size_t df_n = (capture_dflash_features && cfg.dflash2.has_value())
                                 ? cfg.dflash2->target_layer_ids.size()
                                 : 0;

    for (std::uint32_t li = 0; li < t.num_hidden_layers; ++li) {
        const auto& lp = params_.layers[li];
        lfm_rmsnorm(h, lp.operator_norm, t.norm_eps, x_norm, stream);

        {
            auto lscope = work_.scope();
            if (lp.kind == LayerKind::Conv) {
                Tensor bcx = work_.alloc(DType::BF16, {3 * H, M});
                Tensor cy  = work_.alloc(DType::BF16, {H, M});
                lfm_linear(x_norm, lp.conv.in_proj, bcx, work_, stream, false);
                const std::int32_t cidx = pool_.layer_to_conv[li];
                lfm_short_conv_batched(bcx, lp.conv.conv, pool_.conv_states[cidx].p,
                                       static_cast<const std::int32_t*>(d_lane_ids_.p),
                                       B, T, H, K, cy, stream,
                                       (record_conv_ring && T > 1) ? pool_.conv_state_rings[cidx].p : nullptr);
                if (t.use_sandwich_norm) {
                    lfm_linear(cy, lp.conv.out_proj, op_out, work_, stream, false);
                } else {
                    lfm_linear(cy, lp.conv.out_proj, h, work_, stream, true);
                }
            } else {
                Tensor q     = work_.alloc(DType::BF16, {Hq * D, M});
                Tensor k     = work_.alloc(DType::BF16, {Hkv * D, M});
                Tensor v     = work_.alloc(DType::BF16, {Hkv * D, M});
                Tensor a_out = work_.alloc(DType::BF16, {Hq * D, M});
                lfm_qkv_proj(x_norm, lp.attn.q_proj, lp.attn.k_proj, lp.attn.v_proj, q, k, v, work_, stream);

                void* gate_ptr = nullptr;
                Tensor gate_t;
                if (t.has_attn_gate && lp.attn.gate_proj.data != nullptr) {
                    gate_t = work_.alloc(DType::BF16, {Hq, M});
                    lfm_small_bf16_linear(x_norm, lp.attn.gate_proj, Hq, gate_t, stream);
                    gate_ptr = gate_t.data;
                }

                const bool is_sw = (lp.kind == LayerKind::SlidingAttention);
                const float theta   = is_sw ? t.sliding_rope_theta : t.rope_theta;
                const float partial = is_sw ? t.sliding_partial_rotary_factor : t.partial_rotary_factor;
                const std::int32_t sw = is_sw ? static_cast<std::int32_t>(t.sliding_window) : 0;
                const std::int32_t aidx = pool_.layer_to_attn[li];
                const bool has_sc = (pool_.kv_fmt == KvCacheFormat::FP8 || pool_.kv_fmt == KvCacheFormat::Q4);
                float* ks = has_sc ? static_cast<float*>(pool_.k_scales[aidx].p) : nullptr;
                float* vs = has_sc ? static_cast<float*>(pool_.v_scales[aidx].p) : nullptr;

                lfm_qk_norm_rope_kv_append(
                    q, k, v, lp.attn.q_norm, lp.attn.k_norm,
                    static_cast<const std::int32_t*>(d_positions_.p),
                    static_cast<const std::int32_t*>(pool_.block_tables.p), pool_.max_pages_per_lane,
                    static_cast<const std::int32_t*>(d_lane_ids_.p),
                    pool_.k_pages[aidx].p, pool_.v_pages[aidx].p, ks, vs, pool_.kv_fmt,
                    B, T, Hq, Hkv, D, t.norm_eps, theta, partial, true, stream);

                lfm_paged_attention_decode(
                    q, static_cast<const std::int32_t*>(pool_.block_tables.p), pool_.max_pages_per_lane,
                    static_cast<const std::int32_t*>(d_lane_ids_.p),
                    static_cast<const std::int32_t*>(d_seq_lens_.p),
                    pool_.k_pages[aidx].p, pool_.v_pages[aidx].p, ks, vs, pool_.kv_fmt,
                    gate_ptr, B, T, Hq, Hkv, D, sw, num_splits, work_, a_out, stream);

                if (t.use_sandwich_norm) {
                    lfm_linear(a_out, lp.attn.out_proj, op_out, work_, stream, false);
                } else {
                    lfm_linear(a_out, lp.attn.out_proj, h, work_, stream, true);
                }
            }
        }

        if (t.use_sandwich_norm) {
            lfm_post_norm_residual_add(h, op_out, lp.post_operator_norm, t.norm_eps, stream);
        }

        lfm_rmsnorm(h, lp.ffn_norm, t.norm_eps, x_norm, stream);
        {
            auto fscope = work_.scope();
            if (lp.is_moe) {
                if (t.use_sandwich_norm) {
                    lfm_moe_forward(x_norm, lp.moe, static_cast<std::int32_t>(t.num_experts),
                                    static_cast<std::int32_t>(t.num_experts_per_tok),
                                    static_cast<std::int32_t>(t.moe_intermediate_size),
                                    t.use_expert_bias, t.norm_topk_prob, t.routed_scaling_factor,
                                    op_out, work_, stream, false);
                    lfm_post_norm_residual_add(h, op_out, lp.post_ffn_norm, t.norm_eps, stream);
                } else {
                    lfm_moe_forward(x_norm, lp.moe, static_cast<std::int32_t>(t.num_experts),
                                    static_cast<std::int32_t>(t.num_experts_per_tok),
                                    static_cast<std::int32_t>(t.moe_intermediate_size),
                                    t.use_expert_bias, t.norm_topk_prob, t.routed_scaling_factor,
                                    h, work_, stream, true);
                }
            } else {
                Tensor mid = work_.alloc(DType::BF16, {I, M});
                lfm_linear_swiglu(x_norm, lp.mlp.w1, lp.mlp.w3, mid, work_, stream);
                if (t.use_sandwich_norm) {
                    lfm_linear(mid, lp.mlp.w2, op_out, work_, stream, false);
                    lfm_post_norm_residual_add(h, op_out, lp.post_ffn_norm, t.norm_eps, stream);
                } else {
                    lfm_linear(mid, lp.mlp.w2, h, work_, stream, true);
                }
            }
        }

        if (df_n > 0 && dflash_feat_out != nullptr) {
            for (std::size_t ti = 0; ti < df_n; ++ti) {
                if (cfg.dflash2->target_layer_ids[ti] == li) {
                    const std::size_t row_bytes = static_cast<std::size_t>(H) * 2;
                    check_cuda(cudaMemcpy2DAsync(
                                   static_cast<std::uint8_t*>(dflash_feat_out->data) + ti * row_bytes,
                                   df_n * row_bytes, h.data, row_bytes, row_bytes, M,
                                   cudaMemcpyDeviceToDevice, stream),
                               "capture dflash2 decode features");
                }
            }
        }
    }

    lfm_rmsnorm(h, params_.final_norm, t.norm_eps, x_norm, stream);

    if (screened_topk > 0 && params_.screened_head.valid() &&
        d_out_topk_ids != nullptr && d_out_topk_logits != nullptr) {
        lfm_screened_lm_head_topk(x_norm, params_.token_embedding, params_.screened_head,
                                  static_cast<std::int32_t>(params_.model.resources().public_token_count),
                                  screened_topk, d_out_topk_ids, d_out_topk_logits, work_, stream);
    } else if (screened_sample && params_.screened_head.valid() && d_out_ids != nullptr) {
        const LfmSampleParam* sp = use_sample_params
                                       ? static_cast<const LfmSampleParam*>(d_sample_params_.p)
                                       : nullptr;
        lfm_screened_lm_head_argmax(x_norm, params_.token_embedding, params_.screened_head,
                                    static_cast<std::int32_t>(params_.model.resources().public_token_count),
                                    d_out_ids, sp, work_, stream);
    } else if (d_out_logits != nullptr) {
        Tensor logits_t{d_out_logits, DType::FP32, {V, M, 1, 1}};
        lfm_exact_lm_head(x_norm, params_.output_head, logits_t, work_, stream);
    }
}

void Forward::decode_batched(const std::int32_t* h_lane_ids, const std::int32_t* h_tokens,
                             const std::int32_t* h_positions, const std::int32_t* h_seq_lens,
                             std::int32_t B, std::int32_t T, bool screened_sample,
                             std::int32_t* d_out_ids, float* d_out_logits,
                             bool capture_dflash_features, Tensor* dflash_feat_out,
                             cudaStream_t stream, const LfmSampleParam* h_sample_params,
                             bool record_conv_ring, std::int32_t screened_topk,
                             std::int32_t* d_out_topk_ids, float* d_out_topk_logits) {
    const std::int32_t M = B * T;
    const bool use_sp    = (h_sample_params != nullptr);
    check_cuda(cudaMemcpyAsync(d_lane_ids_.p, h_lane_ids, static_cast<std::size_t>(B) * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream),
               "upload decode lane_ids");
    check_cuda(cudaMemcpyAsync(d_tokens_.p, h_tokens, static_cast<std::size_t>(M) * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream),
               "upload decode tokens");
    check_cuda(cudaMemcpyAsync(d_positions_.p, h_positions, static_cast<std::size_t>(M) * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream),
               "upload decode positions");
    check_cuda(cudaMemcpyAsync(d_seq_lens_.p, h_seq_lens, static_cast<std::size_t>(B) * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream),
               "upload decode seq_lens");
    if (use_sp) {
        check_cuda(cudaMemcpyAsync(d_sample_params_.p, h_sample_params,
                                   static_cast<std::size_t>(M) * sizeof(LfmSampleParam),
                                   cudaMemcpyHostToDevice, stream),
                   "upload decode sample_params");
    }

    // Full CUDA Graph capture for BOTH standard decode AND DFlash2 speculative verify (M <= 160)!
    const bool can_graph = use_cuda_graph_ && M <= 160 &&
                           (!capture_dflash_features || d_graph_dflash_feats_.p != nullptr) &&
                           (screened_topk > 0
                                ? (d_graph_topk_ids_.p != nullptr && params_.screened_head.valid())
                                : (screened_sample ? (d_out_ids != nullptr && params_.screened_head.valid())
                                                   : (d_out_logits != nullptr && M <= 16)));
    if (can_graph) {
        const std::uint64_t key = (static_cast<std::uint64_t>(B) << 24) |
                                  (static_cast<std::uint64_t>(T) << 16) |
                                  (static_cast<std::uint64_t>(screened_topk) << 8) |
                                  (capture_dflash_features ? 8ULL : 0ULL) |
                                  (record_conv_ring ? 4ULL : 0ULL) |
                                  (screened_sample ? 2ULL : 0ULL) |
                                  (use_sp ? 1ULL : 0ULL);
        auto it = decode_graphs_.find(key);
        if (it == decode_graphs_.end()) {
            std::int32_t* graph_ids    = static_cast<std::int32_t*>(d_graph_out_ids_.p);
            float* graph_logits        = static_cast<float*>(d_graph_out_logits_.p);
            std::int32_t* graph_tk_ids = static_cast<std::int32_t*>(d_graph_topk_ids_.p);
            float* graph_tk_log        = static_cast<float*>(d_graph_topk_logits_.p);
            Tensor graph_df_t;
            if (capture_dflash_features && params_.model.config().dflash2.has_value()) {
                const std::int32_t df_w = static_cast<std::int32_t>(
                    params_.model.config().dflash2->target_layer_ids.size() * params_.model.config().text.hidden_size);
                graph_df_t = Tensor{d_graph_dflash_feats_.p, DType::BF16, {df_w, M, 1, 1}};
            }
            cudaGraph_t g = nullptr;
            check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "begin graph capture");
            run_decode_body(B, T, screened_sample, use_sp, graph_ids, graph_logits,
                            capture_dflash_features, capture_dflash_features ? &graph_df_t : nullptr,
                            record_conv_ring, screened_topk,
                            screened_topk > 0 ? graph_tk_ids : nullptr,
                            screened_topk > 0 ? graph_tk_log : nullptr, stream);
            check_cuda(cudaStreamEndCapture(stream, &g), "end graph capture");
            cudaGraphExec_t exec = nullptr;
            check_cuda(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0), "instantiate graph");
            CapturedDecodeGraph cg;
            cg.graph = g; cg.exec = exec; cg.B = B; cg.T = T; cg.greedy_screened = screened_sample;
            it = decode_graphs_.emplace(key, std::move(cg)).first;
        }
        check_cuda(cudaGraphLaunch(it->second.exec, stream), "launch decode graph");
        if (capture_dflash_features && dflash_feat_out != nullptr && dflash_feat_out->data != d_graph_dflash_feats_.p) {
            const std::size_t bytes =
                static_cast<std::size_t>(dflash_feat_out->ne[0]) * static_cast<std::size_t>(M) * 2;
            check_cuda(cudaMemcpyAsync(dflash_feat_out->data, d_graph_dflash_feats_.p, bytes,
                                       cudaMemcpyDeviceToDevice, stream),
                       "copy graph dflash feats");
        }
        if (screened_topk > 0) {
            if (d_out_topk_ids != nullptr && d_out_topk_ids != d_graph_topk_ids_.p) {
                check_cuda(cudaMemcpyAsync(d_out_topk_ids, d_graph_topk_ids_.p,
                                           static_cast<std::size_t>(M) * screened_topk * sizeof(std::int32_t),
                                           cudaMemcpyDeviceToDevice, stream),
                           "copy graph topk ids");
            }
            if (d_out_topk_logits != nullptr && d_out_topk_logits != d_graph_topk_logits_.p) {
                check_cuda(cudaMemcpyAsync(d_out_topk_logits, d_graph_topk_logits_.p,
                                           static_cast<std::size_t>(M) * screened_topk * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream),
                           "copy graph topk logits");
            }
        } else if (screened_sample) {
            if (d_out_ids != d_graph_out_ids_.p) {
                check_cuda(cudaMemcpyAsync(d_out_ids, d_graph_out_ids_.p,
                                           static_cast<std::size_t>(M) * sizeof(std::int32_t),
                                           cudaMemcpyDeviceToDevice, stream),
                           "copy graph out_ids");
            }
        } else {
            const std::size_t V = params_.model.config().text.vocab_size;
            if (d_out_logits != d_graph_out_logits_.p) {
                check_cuda(cudaMemcpyAsync(d_out_logits, d_graph_out_logits_.p,
                                           V * static_cast<std::size_t>(M) * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream),
                           "copy graph out_logits");
            }
        }
        return;
    }

    run_decode_body(B, T, screened_sample, use_sp, d_out_ids, d_out_logits, capture_dflash_features,
                    dflash_feat_out, record_conv_ring, screened_topk, d_out_topk_ids, d_out_topk_logits, stream);
}

void Forward::dflash2_materialize_context(std::int32_t lane, const Tensor& target_features,
                                          std::int32_t ctx_pos0, std::int32_t W, cudaStream_t stream) {
    if (!params_.dflash2.has_value() || !params_.model.config().dflash2.has_value() || W <= 0) { return; }
    const auto& dc = *params_.model.config().dflash2;
    const auto& dp = *params_.dflash2;
    const std::int32_t H   = static_cast<std::int32_t>(dc.hidden_size);
    const std::int32_t Hkv = static_cast<std::int32_t>(dc.num_key_value_heads);
    const std::int32_t D   = static_cast<std::int32_t>(dc.head_dim);

    auto scope = work_.scope();
    Tensor ctx_h = work_.alloc(DType::BF16, {H, W});
    lfm_linear(target_features, dp.fc, ctx_h, work_, stream, false);
    lfm_rmsnorm(ctx_h, dp.hidden_norm, dc.norm_eps, ctx_h, stream);

    std::vector<std::int32_t> h_pos(W);
    for (std::int32_t i = 0; i < W; ++i) { h_pos[i] = ctx_pos0 + i; }
    Tensor d_pos = work_.alloc(DType::I32, {W});
    check_cuda(cudaMemcpyAsync(d_pos.data, h_pos.data(), static_cast<std::size_t>(W) * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream),
               "dflash2 ctx pos");

    Tensor k_tmp = work_.alloc(DType::BF16, {Hkv * D, W});
    Tensor v_tmp = work_.alloc(DType::BF16, {Hkv * D, W});

    for (std::uint32_t l = 0; l < dc.num_hidden_layers; ++l) {
        const auto& dl = dp.layers[l];
        lfm_linear(ctx_h, dl.k_proj, k_tmp, work_, stream, false);
        lfm_linear(ctx_h, dl.v_proj, v_tmp, work_, stream, false);
        // Per-head K RMSNorm + interleaved RoPE
        Tensor k_heads{k_tmp.data, DType::BF16, {D, Hkv * W, 1, 1}};
        lfm_rmsnorm(k_heads, dl.k_norm, dc.norm_eps, k_heads, stream);
        lfm_dflash2_rope_interleaved(k_tmp, static_cast<const std::int32_t*>(d_pos.data), 1, W, Hkv, D,
                                     dc.rope_theta, stream);
        // Copy into cyclic ring buffer [max_lanes, dflash_ctx_cap, Hkv, D]
        const std::size_t tok_bytes = static_cast<std::size_t>(Hkv) * D * 2;
        const std::size_t lane_off  = static_cast<std::size_t>(lane) * pool_.dflash_ctx_cap * tok_bytes;
        auto* dst_k = static_cast<std::uint8_t*>(pool_.dflash_ctx_k[l].p) + lane_off;
        auto* dst_v = static_cast<std::uint8_t*>(pool_.dflash_ctx_v[l].p) + lane_off;
        // Write contiguous wrap-around spans
        std::int32_t rem = W;
        std::int32_t src_off = 0;
        std::int32_t cur_pos = ctx_pos0;
        while (rem > 0) {
            const std::int32_t slot = cur_pos % pool_.dflash_ctx_cap;
            const std::int32_t run  = std::min(rem, pool_.dflash_ctx_cap - slot);
            check_cuda(cudaMemcpyAsync(dst_k + static_cast<std::size_t>(slot) * tok_bytes,
                                       static_cast<const std::uint8_t*>(k_tmp.data) +
                                           static_cast<std::size_t>(src_off) * tok_bytes,
                                       static_cast<std::size_t>(run) * tok_bytes,
                                       cudaMemcpyDeviceToDevice, stream),
                       "dflash2 copy ctx_k");
            check_cuda(cudaMemcpyAsync(dst_v + static_cast<std::size_t>(slot) * tok_bytes,
                                       static_cast<const std::uint8_t*>(v_tmp.data) +
                                           static_cast<std::size_t>(src_off) * tok_bytes,
                                       static_cast<std::size_t>(run) * tok_bytes,
                                       cudaMemcpyDeviceToDevice, stream),
                       "dflash2 copy ctx_v");
            cur_pos += run;
            src_off += run;
            rem -= run;
        }
    }
}

void Forward::run_dflash2_propose_body(std::int32_t B, std::int32_t K_out, bool use_sp,
                                       std::int32_t* d_out_drafts, std::int32_t* d_out_cand_ids,
                                       float* d_out_proposal_q, cudaStream_t stream) {
    const auto& dc = *params_.model.config().dflash2;
    const auto& dp = *params_.dflash2;
    const std::int32_t W    = static_cast<std::int32_t>(dc.block_size); // 16
    const std::int32_t M    = B * W;
    const std::int32_t H    = static_cast<std::int32_t>(dc.hidden_size);
    const std::int32_t Hq   = static_cast<std::int32_t>(dc.num_attention_heads);
    const std::int32_t Hkv  = static_cast<std::int32_t>(dc.num_key_value_heads);
    const std::int32_t D    = static_cast<std::int32_t>(dc.head_dim);
    const std::int32_t I    = static_cast<std::int32_t>(dc.intermediate_size);
    const std::int32_t G    = static_cast<std::int32_t>(dc.conv_group_size);
    const std::int32_t ng   = H / G;
    const std::int32_t rank = static_cast<std::int32_t>(dc.selector_rank);

    auto scope = work_.scope();
    Tensor h        = work_.alloc(DType::BF16, {H, M});
    Tensor prepared = work_.alloc(DType::BF16, {H, M});
    Tensor delta    = work_.alloc(DType::BF16, {4 * ng, M});
    Tensor op_out   = work_.alloc(DType::BF16, {H, M});
    Tensor q        = work_.alloc(DType::BF16, {Hq * D, M});
    Tensor k        = work_.alloc(DType::BF16, {Hkv * D, M});
    Tensor v        = work_.alloc(DType::BF16, {Hkv * D, M});
    Tensor a_out    = work_.alloc(DType::BF16, {Hq * D, M});
    Tensor mid      = work_.alloc(DType::BF16, {I, M});

    lfm_embedding(static_cast<const std::int32_t*>(d_dflash_block_toks_.p), params_.token_embedding, h, M, stream);

    for (std::uint32_t l = 0; l < dc.num_hidden_layers; ++l) {
        const auto& dl = dp.layers[l];
        lfm_dflash2_conv_prepare(h, dl.input_layernorm, dc.norm_eps,
                                 dl.attn_conv_base_kernel, dl.attn_conv_kernel_proj,
                                 B, W, H, G, prepared, delta, work_, stream);
        lfm_qkv_proj(prepared, dl.q_proj, dl.k_proj, dl.v_proj, q, k, v, work_, stream);
        Tensor q_heads{q.data, DType::BF16, {D, Hq * M, 1, 1}};
        Tensor k_heads{k.data, DType::BF16, {D, Hkv * M, 1, 1}};
        lfm_rmsnorm(q_heads, dl.q_norm, dc.norm_eps, q_heads, stream);
        lfm_rmsnorm(k_heads, dl.k_norm, dc.norm_eps, k_heads, stream);
        lfm_dflash2_rope_interleaved(q, static_cast<const std::int32_t*>(d_dflash_block_pos_.p), B, W, Hq, D,
                                     dc.rope_theta, stream);
        lfm_dflash2_rope_interleaved(k, static_cast<const std::int32_t*>(d_dflash_block_pos_.p), B, W, Hkv, D,
                                     dc.rope_theta, stream);
        lfm_dflash2_bidirectional_attn(
            q, k, v, pool_.dflash_ctx_k[l].p, pool_.dflash_ctx_v[l].p,
            static_cast<const std::int32_t*>(d_dflash_ctx_lens_.p),
            static_cast<const std::int32_t*>(d_lane_ids_.p), pool_.dflash_ctx_cap,
            B, W, Hq, Hkv, D, a_out, stream);
        lfm_linear(a_out, dl.out_proj, op_out, work_, stream, false);
        lfm_dflash2_conv_finish_add(op_out, dl.attn_conv_base_kernel, delta, B, W, H, G, h, stream);

        lfm_dflash2_conv_prepare(h, dl.post_attention_layernorm, dc.norm_eps,
                                 dl.mlp_conv_base_kernel, dl.mlp_conv_kernel_proj,
                                 B, W, H, G, prepared, delta, work_, stream);
        lfm_linear_swiglu(prepared, dl.w1, dl.w3, mid, work_, stream);
        lfm_linear(mid, dl.w2, op_out, work_, stream, false);
        lfm_dflash2_conv_finish_add(op_out, dl.mlp_conv_base_kernel, delta, B, W, H, G, h, stream);
    }

    const std::int32_t tail_cols = B * K_out;
    Tensor tail_h = work_.alloc(DType::BF16, {H, tail_cols});
    lfm_dflash2_rmsnorm_pack_tail(h, dp.norm, dc.norm_eps, B, W, K_out, tail_h, stream);

    Tensor unary_scores = work_.alloc(DType::FP32, {16, tail_cols});
    lfm_screened_lm_head_topk(tail_h, params_.token_embedding, params_.screened_head,
                              static_cast<std::int32_t>(params_.model.resources().public_token_count),
                              16, d_out_cand_ids, static_cast<float*>(unary_scores.data), work_, stream);

    Tensor proj_h = work_.alloc(DType::BF16, {rank, tail_cols});
    lfm_small_bf16_linear(tail_h, dp.selector_hidden_proj, rank, proj_h, stream);

    lfm_dflash2_candidate_selector(
        d_out_cand_ids, static_cast<const float*>(unary_scores.data), proj_h,
        static_cast<const std::int32_t*>(d_dflash_anchors_.p),
        dp.selector_pred_codebook, dp.selector_succ_codebook,
        use_sp ? static_cast<const LfmSampleParam*>(d_sample_params_.p) : nullptr,
        B, K_out, rank, d_out_drafts, d_out_proposal_q, stream);
}

void Forward::dflash2_propose(const std::int32_t* h_lane_ids, const std::int32_t* h_anchor_tokens,
                              const std::int32_t* h_pos0, const std::int32_t* h_ctx_lens,
                              std::int32_t B, std::int32_t K_out,
                              const LfmSampleParam* h_sample_params,
                              std::int32_t* d_out_drafts, std::int32_t* d_out_cand_ids,
                              float* d_out_proposal_q, cudaStream_t stream) {
    if (!params_.dflash2.has_value() || !params_.model.config().dflash2.has_value()) { return; }
    const auto& dc       = *params_.model.config().dflash2;
    const std::int32_t W = static_cast<std::int32_t>(dc.block_size);
    const std::int32_t M = B * W;
    const bool use_sp    = (h_sample_params != nullptr);

    std::vector<std::int32_t> h_btoks(M, params_.model.config().text.pad_token_id);
    std::vector<std::int32_t> h_bpos(M, 0);
    for (std::int32_t b = 0; b < B; ++b) {
        h_btoks[b * W] = h_anchor_tokens[b];
        for (std::int32_t t = 0; t < W; ++t) { h_bpos[b * W + t] = h_pos0[b] + t; }
    }
    check_cuda(cudaMemcpyAsync(d_lane_ids_.p, h_lane_ids, static_cast<std::size_t>(B) * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream),
               "dflash2 lane_ids");
    check_cuda(cudaMemcpyAsync(d_dflash_anchors_.p, h_anchor_tokens,
                               static_cast<std::size_t>(B) * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream),
               "dflash2 anchors");
    check_cuda(cudaMemcpyAsync(d_dflash_ctx_lens_.p, h_ctx_lens, static_cast<std::size_t>(B) * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream),
               "dflash2 ctx_lens");
    check_cuda(cudaMemcpyAsync(d_dflash_block_toks_.p, h_btoks.data(),
                               static_cast<std::size_t>(M) * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream),
               "dflash2 block_toks");
    check_cuda(cudaMemcpyAsync(d_dflash_block_pos_.p, h_bpos.data(),
                               static_cast<std::size_t>(M) * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream),
               "dflash2 block_pos");
    if (use_sp) {
        check_cuda(cudaMemcpyAsync(d_sample_params_.p, h_sample_params,
                                   static_cast<std::size_t>(B) * sizeof(LfmSampleParam),
                                   cudaMemcpyHostToDevice, stream),
                   "dflash2 sample_params");
    }

    if (use_cuda_graph_ && M <= 160 && d_graph_df_drafts_.p != nullptr) {
        const std::uint64_t key = (static_cast<std::uint64_t>(B) << 16) |
                                  (static_cast<std::uint64_t>(K_out) << 2) |
                                  (use_sp ? 1ULL : 0ULL);
        auto it = dflash_propose_graphs_.find(key);
        if (it == dflash_propose_graphs_.end()) {
            cudaGraph_t g = nullptr;
            check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "begin dflash graph capture");
            run_dflash2_propose_body(B, K_out, use_sp,
                                     static_cast<std::int32_t*>(d_graph_df_drafts_.p),
                                     static_cast<std::int32_t*>(d_graph_df_cands_.p),
                                     use_sp ? static_cast<float*>(d_graph_df_prop_q_.p) : nullptr, stream);
            check_cuda(cudaStreamEndCapture(stream, &g), "end dflash graph capture");
            cudaGraphExec_t exec = nullptr;
            check_cuda(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0), "instantiate dflash graph");
            CapturedDecodeGraph cg;
            cg.graph = g; cg.exec = exec; cg.B = B; cg.T = K_out;
            it = dflash_propose_graphs_.emplace(key, std::move(cg)).first;
        }
        check_cuda(cudaGraphLaunch(it->second.exec, stream), "launch dflash propose graph");
        const std::size_t tail = static_cast<std::size_t>(B) * K_out;
        if (d_out_drafts != nullptr && d_out_drafts != d_graph_df_drafts_.p) {
            check_cuda(cudaMemcpyAsync(d_out_drafts, d_graph_df_drafts_.p, tail * sizeof(std::int32_t),
                                       cudaMemcpyDeviceToDevice, stream),
                       "copy df drafts");
        }
        if (use_sp && d_out_cand_ids != nullptr && d_out_cand_ids != d_graph_df_cands_.p) {
            check_cuda(cudaMemcpyAsync(d_out_cand_ids, d_graph_df_cands_.p, tail * 16 * sizeof(std::int32_t),
                                       cudaMemcpyDeviceToDevice, stream),
                       "copy df cands");
        }
        if (use_sp && d_out_proposal_q != nullptr && d_out_proposal_q != d_graph_df_prop_q_.p) {
            check_cuda(cudaMemcpyAsync(d_out_proposal_q, d_graph_df_prop_q_.p, tail * 16 * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream),
                       "copy df prop_q");
        }
        return;
    }

    run_dflash2_propose_body(B, K_out, use_sp, d_out_drafts, d_out_cand_ids, d_out_proposal_q, stream);
}

} // namespace infernix::models::lfm::execution
