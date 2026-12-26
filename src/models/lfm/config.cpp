#include "models/lfm/config.h"

#include "artifact/schema.h"

#include <stdexcept>
#include <string>

namespace infernix::models::lfm {

using artifact::ArtifactError;

Config parse_config(const nlohmann::json& text_json, const nlohmann::json* dflash2_json) {
    Config out;
    auto& t = out.text;
    const auto& archs = text_json.at("architectures");
    if (!archs.is_array() || archs.size() != 1 || !archs[0].is_string()) {
        throw ArtifactError("LFM text config missing single architectures string");
    }
    t.architecture = archs[0].get<std::string>();
    t.model_type   = text_json.at("model_type").get<std::string>();
    t.hidden_size  = text_json.at("hidden_size").get<std::uint32_t>();
    t.vocab_size   = text_json.at("vocab_size").get<std::uint32_t>();
    t.num_hidden_layers       = text_json.at("num_hidden_layers").get<std::uint32_t>();
    t.max_position_embeddings = text_json.at("max_position_embeddings").get<std::uint32_t>();
    t.num_attention_heads     = text_json.at("num_attention_heads").get<std::uint32_t>();
    t.num_key_value_heads     = text_json.at("num_key_value_heads").get<std::uint32_t>();
    t.head_dim                = text_json.at("head_dim").get<std::uint32_t>();
    t.intermediate_size       = text_json.at("intermediate_size").get<std::uint32_t>();
    t.norm_eps                = text_json.value("norm_eps", 1e-5F);
    t.conv_l_cache            = text_json.value("conv_L_cache", 3U);
    t.conv_bias               = text_json.value("conv_bias", false);
    t.tie_word_embeddings     = text_json.value("tie_word_embeddings", true);
    t.use_sandwich_norm       = text_json.value("use_sandwich_norm", false);
    t.has_attn_gate           = text_json.value("has_attn_gate", t.model_type == "lfm3");
    t.sliding_window          = text_json.value("sliding_window", 0U);
    t.rope_theta              = text_json.value("rope_theta", 1e6F);
    t.partial_rotary_factor   = text_json.value("partial_rotary_factor", 1.0F);
    t.sliding_rope_theta      = text_json.value("sliding_rope_theta", 1e4F);
    t.sliding_partial_rotary_factor = text_json.value("sliding_partial_rotary_factor", 1.0F);
    t.bos_token_id            = text_json.value("bos_token_id", 1);
    t.eos_token_id            = text_json.value("eos_token_id", 7);
    t.pad_token_id            = text_json.value("pad_token_id", 0);

    const auto& ltypes = text_json.at("layer_types");
    if (!ltypes.is_array() || ltypes.size() != t.num_hidden_layers) {
        throw ArtifactError("LFM layer_types length mismatch");
    }
    t.layer_types.reserve(t.num_hidden_layers);
    for (const auto& item : ltypes) {
        const std::string s = item.get<std::string>();
        if (s == "conv") {
            t.layer_types.push_back(LayerKind::Conv);
        } else if (s == "full_attention") {
            t.layer_types.push_back(LayerKind::FullAttention);
        } else if (s == "sliding_attention") {
            t.layer_types.push_back(LayerKind::SlidingAttention);
        } else {
            throw ArtifactError("LFM unsupported layer_type: " + s);
        }
    }

    t.is_moe = (t.model_type == "lfm2_moe");
    if (t.is_moe) {
        t.num_dense_layers      = text_json.value("num_dense_layers", 2U);
        t.num_experts           = text_json.at("num_experts").get<std::uint32_t>();
        t.num_experts_per_tok   = text_json.at("num_experts_per_tok").get<std::uint32_t>();
        t.moe_intermediate_size = text_json.at("moe_intermediate_size").get<std::uint32_t>();
        t.use_expert_bias       = text_json.value("use_expert_bias", true);
        t.norm_topk_prob        = text_json.value("norm_topk_prob", true);
        t.routed_scaling_factor = text_json.value("routed_scaling_factor", 1.0F);
    }

    if (dflash2_json != nullptr) {
        DFlash2Config d;
        d.hidden_size             = dflash2_json->at("hidden_size").get<std::uint32_t>();
        d.num_attention_heads     = dflash2_json->at("num_attention_heads").get<std::uint32_t>();
        d.num_key_value_heads     = dflash2_json->at("num_key_value_heads").get<std::uint32_t>();
        d.head_dim                = dflash2_json->at("head_dim").get<std::uint32_t>();
        d.intermediate_size       = dflash2_json->at("intermediate_size").get<std::uint32_t>();
        d.num_hidden_layers       = dflash2_json->at("num_hidden_layers").get<std::uint32_t>();
        d.block_size              = dflash2_json->value("block_size", 16U);
        d.prediction_tokens       = dflash2_json->value("prediction_tokens", 15U);
        d.target_layer_ids        = dflash2_json->at("target_layer_ids").get<std::vector<std::uint32_t>>();
        d.max_position_embeddings = dflash2_json->value("max_position_embeddings", 128000U);
        d.rope_theta              = dflash2_json->value("rope_theta", 1e6F);
        d.norm_eps                = dflash2_json->value("norm_eps", 1e-5F);
        d.conv_kernel_size        = dflash2_json->value("conv_kernel_size", 2U);
        d.conv_group_size         = dflash2_json->value("conv_group_size", 16U);
        d.selector_rank           = dflash2_json->value("selector_rank", 256U);
        d.selector_top_k          = dflash2_json->value("selector_top_k", 16U);
        d.vocab_size              = dflash2_json->value("vocab_size", t.vocab_size);
        d.rope_is_neox_style      = dflash2_json->value("rope_is_neox_style", false);
        out.dflash2               = std::move(d);
    }

    return out;
}

} // namespace infernix::models::lfm
