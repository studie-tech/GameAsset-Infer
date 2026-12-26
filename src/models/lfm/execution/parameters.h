#pragma once

#include "core/device.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "models/lfm/model.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace infernix::models::lfm::execution {

// Lightweight 2-bit Hadamard-32 + exact BF16 Top-128 screened LM head (supports H=1024 & H=2048).
// For 65536 x 1024, q2_codes is 16.78 MB -> fits 100% inside GB10's 24 MiB L2 cache!
struct ScreenedLmHead {
    std::int32_t vocab  = 0;
    std::int32_t hidden = 0;
    DeviceBuffer q2_codes;   // uint32 [vocab, hidden / 16] (2 bits per Had-32 coeff)
    DeviceBuffer row_scales; // float  [vocab]

    [[nodiscard]] bool valid() const noexcept {
        return vocab > 0 && hidden > 0 && q2_codes.p != nullptr && row_scales.p != nullptr;
    }
    [[nodiscard]] std::size_t device_bytes() const noexcept {
        return q2_codes.bytes + row_scales.bytes;
    }
};

struct ConvParameters {
    Weight in_proj;  // [3*H, H]
    Tensor conv;     // BF16 [H, K] (stored tap-major [K, H])
    Weight out_proj; // [H, H]
};

struct AttentionParameters {
    Weight q_proj;    // [Hq*D, H]
    Weight k_proj;    // [Hkv*D, H]
    Weight v_proj;    // [Hkv*D, H]
    Weight out_proj;  // [H, Hq*D]
    Tensor q_norm;    // BF16 [D]
    Tensor k_norm;    // BF16 [D]
    Tensor gate_proj; // BF16 [H, Hq] (row-major [Hq, H]), empty unless has_attn_gate
};

struct DenseMlpParameters {
    Weight w1; // [I, H]
    Weight w2; // [H, I]
    Weight w3; // [I, H]
};

struct MoeExpertPointers {
    const void* w1_data;
    const void* w1_scales;
    float w1_div;
    const void* w2_data;
    const void* w2_scales;
    float w2_div;
    const void* w3_data;
    const void* w3_scales;
    float w3_div;
};

struct MoeParameters {
    Tensor gate;        // BF16 [H, E] (row-major [E, H])
    Tensor expert_bias; // FP32 or BF16 [E]
    std::vector<DenseMlpParameters> experts;
    QType expert_qtype = QType::BF16;
    QuantLayout expert_layout = QuantLayout::Contiguous;
    DeviceBuffer expert_table; // MoeExpertPointers[E] on device for zero-overhead GPU dispatch
};

struct LayerParameters {
    LayerKind kind = LayerKind::Conv;
    Tensor operator_norm;
    Tensor ffn_norm;
    Tensor post_operator_norm; // LFM3 sandwich norm
    Tensor post_ffn_norm;      // LFM3 sandwich norm
    bool is_moe = false;
    ConvParameters conv;
    AttentionParameters attn;
    DenseMlpParameters mlp;
    MoeParameters moe;
};

struct DFlash2LayerParameters {
    Tensor input_layernorm;
    Tensor post_attention_layernorm;
    Tensor attn_conv_base_kernel; // BF16 [H, 2, K]
    Tensor attn_conv_kernel_proj; // BF16 [H, kproj_n]
    Tensor mlp_conv_base_kernel;
    Tensor mlp_conv_kernel_proj;
    Weight q_proj, k_proj, v_proj, out_proj;
    Tensor q_norm, k_norm;
    Weight w1, w2, w3;
};

struct DFlash2Parameters {
    Weight fc;
    Tensor hidden_norm;
    Tensor norm;
    Tensor selector_hidden_proj;   // BF16 [H, rank]
    Tensor selector_pred_codebook; // BF16 [rank, V]
    Tensor selector_succ_codebook; // BF16 [rank, V]
    std::vector<DFlash2LayerParameters> layers;
};

struct Parameters {
    const Model& model;
    Tensor token_embedding;  // BF16 [H, V] (row-major [V, H])
    Weight output_head;      // [V, H] (tied to token_embedding when tie_word_embeddings=true)
    Tensor final_norm;       // BF16 [H]
    std::vector<LayerParameters> layers;
    std::optional<DFlash2Parameters> dflash2;
    ScreenedLmHead screened_head;

    Parameters(const Model& model, cudaStream_t stream);
    ~Parameters();
    Parameters(const Parameters&)            = delete;
    Parameters& operator=(const Parameters&) = delete;
};

} // namespace infernix::models::lfm::execution
