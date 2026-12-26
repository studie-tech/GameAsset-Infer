#pragma once

#include "models/load_options.h"
#include "models/registry.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace infernix::models::lfm {

enum class LayerKind : std::uint8_t {
    Conv = 0,
    FullAttention = 1,
    SlidingAttention = 2,
};

struct TextConfig {
    std::string architecture; // Lfm2ForCausalLM | Lfm3ForCausalLM | Lfm2MoeForCausalLM
    std::string model_type;   // lfm2 | lfm3 | lfm2_moe
    std::uint32_t hidden_size = 0;
    std::uint32_t vocab_size = 0;
    std::uint32_t num_hidden_layers = 0;
    std::uint32_t max_position_embeddings = 0;
    std::uint32_t num_attention_heads = 0;
    std::uint32_t num_key_value_heads = 0;
    std::uint32_t head_dim = 0;
    std::uint32_t intermediate_size = 0;
    float norm_eps = 1e-5F;
    std::uint32_t conv_l_cache = 3;
    bool conv_bias = false;
    bool tie_word_embeddings = true;
    bool use_sandwich_norm = false;
    bool has_attn_gate = false;
    std::uint32_t sliding_window = 0;
    std::vector<LayerKind> layer_types;
    float rope_theta = 1e6F;
    float partial_rotary_factor = 1.0F;
    float sliding_rope_theta = 1e4F;
    float sliding_partial_rotary_factor = 1.0F;
    std::int32_t bos_token_id = 1;
    std::int32_t eos_token_id = 7;
    std::int32_t pad_token_id = 0;

    // MoE fields (active when model_type == "lfm2_moe")
    bool is_moe = false;
    std::uint32_t num_dense_layers = 0;
    std::uint32_t num_experts = 0;
    std::uint32_t num_experts_per_tok = 0;
    std::uint32_t moe_intermediate_size = 0;
    bool use_expert_bias = false;
    bool norm_topk_prob = true;
    float routed_scaling_factor = 1.0F;

    [[nodiscard]] std::uint32_t query_width() const noexcept { return num_attention_heads * head_dim; }
    [[nodiscard]] std::uint32_t kv_width() const noexcept { return num_key_value_heads * head_dim; }
    [[nodiscard]] std::uint32_t gqa_ratio() const noexcept { return num_attention_heads / num_key_value_heads; }
    [[nodiscard]] bool layer_is_moe(std::uint32_t layer) const noexcept {
        return is_moe && layer >= num_dense_layers;
    }
};

struct DFlash2Config {
    std::uint32_t hidden_size = 0;
    std::uint32_t num_attention_heads = 0;
    std::uint32_t num_key_value_heads = 0;
    std::uint32_t head_dim = 0;
    std::uint32_t intermediate_size = 0;
    std::uint32_t num_hidden_layers = 0;
    std::uint32_t block_size = 16;
    std::uint32_t prediction_tokens = 15;
    std::vector<std::uint32_t> target_layer_ids;
    std::uint32_t max_position_embeddings = 128000;
    float rope_theta = 1e6F;
    float norm_eps = 1e-5F;
    std::uint32_t conv_kernel_size = 2;
    std::uint32_t conv_group_size = 16;
    std::uint32_t selector_rank = 256;
    std::uint32_t selector_top_k = 16;
    std::uint32_t vocab_size = 0;
    bool rope_is_neox_style = false;
};

struct Config {
    TextConfig text;
    std::optional<DFlash2Config> dflash2;
};

[[nodiscard]] Config parse_config(const nlohmann::json& text_json,
                                  const nlohmann::json* dflash2_json = nullptr);

} // namespace infernix::models::lfm
