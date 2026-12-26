#pragma once

#include "core/weight_view.h"

#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace infernix::models::lfm {

struct WeightId {
    std::size_t index = std::numeric_limits<std::size_t>::max();
    friend bool operator==(WeightId, WeightId) = default;
    [[nodiscard]] bool valid() const noexcept { return index != std::numeric_limits<std::size_t>::max(); }
};

struct BoundWeight {
    std::string name;
    WeightView view;
};

struct ConvWeights {
    WeightId in_proj;  // [3*H, H]
    WeightId conv;     // [K, H] BF16 tap-major
    WeightId out_proj; // [H, H]
};

struct AttentionWeights {
    WeightId q_proj;   // [Hq*D, H]
    WeightId k_proj;   // [Hkv*D, H]
    WeightId v_proj;   // [Hkv*D, H]
    WeightId out_proj; // [H, Hq*D]
    WeightId q_norm;   // [D] BF16
    WeightId k_norm;   // [D] BF16
    WeightId gate_proj; // [Hq, H] BF16 (LFM3 only)
};

struct DenseMlpWeights {
    WeightId w1; // [I, H] (gate)
    WeightId w2; // [H, I] (down)
    WeightId w3; // [I, H] (up)
};

struct ExpertWeights {
    WeightId w1; // [Ie, H]
    WeightId w2; // [H, Ie]
    WeightId w3; // [Ie, H]
};

struct MoeWeights {
    WeightId gate;        // [E, H] BF16
    WeightId expert_bias; // [E] FP32
    std::vector<ExpertWeights> experts;
};

struct LayerWeights {
    WeightId operator_norm;
    WeightId ffn_norm;
    WeightId post_operator_norm; // LFM3 sandwich norm
    WeightId post_ffn_norm;      // LFM3 sandwich norm
    bool is_conv = false;
    bool is_moe = false;
    ConvWeights conv;
    AttentionWeights attn;
    DenseMlpWeights mlp;
    MoeWeights moe;
};

struct DFlash2LayerWeights {
    WeightId input_layernorm;
    WeightId post_attention_layernorm;
    WeightId attn_conv_base_kernel;
    WeightId attn_conv_kernel_proj;
    WeightId mlp_conv_base_kernel;
    WeightId mlp_conv_kernel_proj;
    WeightId q_proj, k_proj, v_proj, out_proj;
    WeightId q_norm, k_norm;
    WeightId w1, w2, w3;
};

struct DFlash2Weights {
    WeightId fc;
    WeightId hidden_norm;
    WeightId norm;
    WeightId selector_hidden_proj;
    WeightId selector_pred_codebook;
    WeightId selector_succ_codebook;
    std::vector<DFlash2LayerWeights> layers;
};

struct TextWeights {
    WeightId token_embedding;
    WeightId output_head; // invalid when tied to token_embedding
    WeightId final_norm;
    std::vector<LayerWeights> layers;
    std::optional<DFlash2Weights> dflash2;
};

} // namespace infernix::models::lfm
