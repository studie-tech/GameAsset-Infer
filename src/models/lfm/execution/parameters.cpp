#include "models/lfm/execution/parameters.h"
#include "models/lfm/execution/lfm_kernels.cuh"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace infernix::models::lfm::execution {
namespace {

Tensor make_tensor(const Model& model, WeightId id, std::initializer_list<std::int32_t> shape) {
    return weight_tensor(model.weight(id).view, shape);
}

Weight make_weight(const Model& model, WeightId id) {
    try {
        Weight w = device_native_weight(model.weight(id).view);
        if (w.qtype == QType::NVFP4 && w.input_scale_divisor == 0.0F) {
            w.input_scale_divisor = 1.0F;
        }
        return w;
    } catch (const std::exception& error) {
        throw std::runtime_error(model.weight(id).name + ": " + error.what());
    }
}

} // namespace

Parameters::Parameters(const Model& src_model, cudaStream_t stream) : model(src_model) {
    const auto& cfg = model.config();
    const auto& t   = cfg.text;
    const auto& tw  = model.weights();

    const std::int32_t H = static_cast<std::int32_t>(t.hidden_size);
    const std::int32_t V = static_cast<std::int32_t>(t.vocab_size);

    token_embedding = make_tensor(model, tw.token_embedding, {H, V});
    final_norm      = make_tensor(model, tw.final_norm, {H});
    if (tw.output_head.valid()) {
        output_head = make_weight(model, tw.output_head);
    } else {
        output_head = make_weight(model, tw.token_embedding);
    }

    // Build 0-TV Hadamard-32 screened LM head directly on GPU when output head is BF16 (always true for tied LFM)
    if (output_head.qtype == QType::BF16 && (H % 32 == 0)) {
        screened_head = build_screened_lm_head(token_embedding, stream);
    }

    layers.resize(t.num_hidden_layers);
    for (std::uint32_t i = 0; i < t.num_hidden_layers; ++i) {
        const auto& lw = tw.layers[i];
        auto& lp       = layers[i];
        lp.kind        = t.layer_types[i];
        lp.is_moe      = lw.is_moe;
        lp.operator_norm = make_tensor(model, lw.operator_norm, {H});
        lp.ffn_norm      = make_tensor(model, lw.ffn_norm, {H});
        if (t.use_sandwich_norm) {
            lp.post_operator_norm = make_tensor(model, lw.post_operator_norm, {H});
            lp.post_ffn_norm      = make_tensor(model, lw.post_ffn_norm, {H});
        }

        if (lp.kind == LayerKind::Conv) {
            lp.conv.in_proj  = make_weight(model, lw.conv.in_proj);
            lp.conv.conv     = make_tensor(model, lw.conv.conv, {H, static_cast<std::int32_t>(t.conv_l_cache)});
            lp.conv.out_proj = make_weight(model, lw.conv.out_proj);
        } else {
            lp.attn.q_proj   = make_weight(model, lw.attn.q_proj);
            lp.attn.k_proj   = make_weight(model, lw.attn.k_proj);
            lp.attn.v_proj   = make_weight(model, lw.attn.v_proj);
            lp.attn.out_proj = make_weight(model, lw.attn.out_proj);
            lp.attn.q_norm   = make_tensor(model, lw.attn.q_norm, {static_cast<std::int32_t>(t.head_dim)});
            lp.attn.k_norm   = make_tensor(model, lw.attn.k_norm, {static_cast<std::int32_t>(t.head_dim)});
            if (t.has_attn_gate && lw.attn.gate_proj.valid()) {
                lp.attn.gate_proj = make_tensor(model, lw.attn.gate_proj,
                                                {H, static_cast<std::int32_t>(t.num_attention_heads)});
            }
        }

        if (lp.is_moe) {
            const std::int32_t E = static_cast<std::int32_t>(t.num_experts);
            lp.moe.gate        = make_tensor(model, lw.moe.gate, {H, E});
            lp.moe.expert_bias = make_tensor(model, lw.moe.expert_bias, {E});
            lp.moe.experts.resize(t.num_experts);
            std::vector<MoeExpertPointers> h_table(t.num_experts);
            for (std::uint32_t e = 0; e < t.num_experts; ++e) {
                auto& ep = lp.moe.experts[e];
                ep.w1    = make_weight(model, lw.moe.experts[e].w1);
                ep.w2    = make_weight(model, lw.moe.experts[e].w2);
                ep.w3    = make_weight(model, lw.moe.experts[e].w3);
                if (e == 0) {
                    lp.moe.expert_qtype  = ep.w1.qtype;
                    lp.moe.expert_layout = ep.w1.layout;
                }
                h_table[e] = MoeExpertPointers{
                    .w1_data   = ep.w1.qtype == QType::BF16 ? ep.w1.payload : ep.w1.qdata,
                    .w1_scales = ep.w1.scales,
                    .w1_div    = ep.w1.weight_scale_divisor,
                    .w2_data   = ep.w2.qtype == QType::BF16 ? ep.w2.payload : ep.w2.qdata,
                    .w2_scales = ep.w2.scales,
                    .w2_div    = ep.w2.weight_scale_divisor,
                    .w3_data   = ep.w3.qtype == QType::BF16 ? ep.w3.payload : ep.w3.qdata,
                    .w3_scales = ep.w3.scales,
                    .w3_div    = ep.w3.weight_scale_divisor,
                };
            }
            const std::size_t bytes = h_table.size() * sizeof(MoeExpertPointers);
            lp.moe.expert_table = DeviceBuffer(bytes);
            if (cudaMemcpyAsync(lp.moe.expert_table.p, h_table.data(), bytes, cudaMemcpyHostToDevice, stream) !=
                cudaSuccess) {
                throw std::runtime_error("lfm parameters: failed to upload MoE expert pointer table");
            }
        } else {
            lp.mlp.w1 = make_weight(model, lw.mlp.w1);
            lp.mlp.w2 = make_weight(model, lw.mlp.w2);
            lp.mlp.w3 = make_weight(model, lw.mlp.w3);
        }
    }

    if (cfg.dflash2.has_value() && tw.dflash2.has_value()) {
        const auto& dc = *cfg.dflash2;
        const auto& dw = *tw.dflash2;
        const std::int32_t dh    = static_cast<std::int32_t>(dc.hidden_size);
        const std::int32_t rank  = static_cast<std::int32_t>(dc.selector_rank);
        const std::int32_t dv    = static_cast<std::int32_t>(dc.vocab_size);
        const std::int32_t dd    = static_cast<std::int32_t>(dc.head_dim);
        const std::int32_t dk    = static_cast<std::int32_t>(dc.conv_kernel_size);
        const std::int32_t kproj = static_cast<std::int32_t>(dc.conv_kernel_size * 2 * (dc.hidden_size / dc.conv_group_size));

        DFlash2Parameters dp;
        dp.fc                     = make_weight(model, dw.fc);
        dp.hidden_norm            = make_tensor(model, dw.hidden_norm, {dh});
        dp.norm                   = make_tensor(model, dw.norm, {dh});
        dp.selector_hidden_proj   = make_tensor(model, dw.selector_hidden_proj, {dh, rank});
        dp.selector_pred_codebook = make_tensor(model, dw.selector_pred_codebook, {rank, dv});
        dp.selector_succ_codebook = make_tensor(model, dw.selector_succ_codebook, {rank, dv});
        dp.layers.resize(dc.num_hidden_layers);
        for (std::uint32_t i = 0; i < dc.num_hidden_layers; ++i) {
            const auto& dlw = dw.layers[i];
            auto& dlp       = dp.layers[i];
            dlp.input_layernorm          = make_tensor(model, dlw.input_layernorm, {dh});
            dlp.post_attention_layernorm = make_tensor(model, dlw.post_attention_layernorm, {dh});
            dlp.attn_conv_base_kernel    = make_tensor(model, dlw.attn_conv_base_kernel, {dh, 2, dk});
            dlp.attn_conv_kernel_proj    = make_tensor(model, dlw.attn_conv_kernel_proj, {dh, kproj});
            dlp.mlp_conv_base_kernel     = make_tensor(model, dlw.mlp_conv_base_kernel, {dh, 2, dk});
            dlp.mlp_conv_kernel_proj     = make_tensor(model, dlw.mlp_conv_kernel_proj, {dh, kproj});
            dlp.q_proj   = make_weight(model, dlw.q_proj);
            dlp.k_proj   = make_weight(model, dlw.k_proj);
            dlp.v_proj   = make_weight(model, dlw.v_proj);
            dlp.out_proj = make_weight(model, dlw.out_proj);
            dlp.q_norm   = make_tensor(model, dlw.q_norm, {dd});
            dlp.k_norm   = make_tensor(model, dlw.k_norm, {dd});
            dlp.w1       = make_weight(model, dlw.w1);
            dlp.w2       = make_weight(model, dlw.w2);
            dlp.w3       = make_weight(model, dlw.w3);
        }
        dflash2 = std::move(dp);
    }
}

Parameters::~Parameters() = default;

} // namespace infernix::models::lfm::execution
