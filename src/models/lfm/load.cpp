#include "models/lfm/load.h"

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "artifact/views.h"
#include "models/lfm/frontend/resources.h"
#include "models/lfm/weights.h"
#include "models/registry.h"

#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace infernix::models::lfm {

using artifact::ArtifactError;
using artifact::Residency;
using artifact::Shape;

bool is_lfm(const artifact::Reader& reader) {
    const auto& config = reader.directory().component("text").config;
    if (!config.contains("architectures") || !config.contains("model_type")) { return false; }
    const auto& names = config.at("architectures");
    if (!names.is_array() || names.size() != 1 || !names[0].is_string() ||
        !config.at("model_type").is_string()) {
        return false;
    }
    try {
        return resolve_architecture(names[0].get<std::string>(),
                                    config.at("model_type").get<std::string>()) == Architecture::Lfm;
    } catch (const std::invalid_argument&) {
        return false;
    }
}

namespace {

struct PendingWeight {
    artifact::ParameterReference reference;
};

class Bindings {
public:
    explicit Bindings(artifact::Binder& binder) : binder_(binder) {}

    WeightId parameter(std::string name, Shape shape, std::optional<QType> exact_format = {}) {
        if (ids_.contains(name)) { throw ArtifactError(name + ": duplicate parameter declaration"); }
        PendingWeight pending;
        pending.reference = binder_.parameter(name, shape, Residency::Device, exact_format);
        const WeightId id{weights.size()};
        ids_.emplace(name, id);
        weights.push_back(std::move(pending));
        return id;
    }

    WeightId direct(std::string name, Shape shape, QType format = QType::BF16) {
        return parameter(std::move(name), std::move(shape), format);
    }

    WeightId linear(std::string name, Shape shape) {
        return parameter(std::move(name), std::move(shape));
    }

    bool contains(const std::string& name) const { return binder_.contains(name); }

    std::vector<PendingWeight> weights;

private:
    artifact::Binder& binder_;
    std::map<std::string, WeightId, std::less<>> ids_;
};

TextWeights bind_text(Bindings& b, const Config& c) {
    const auto& t         = c.text;
    const std::uint64_t h = t.hidden_size;
    const std::uint64_t v = t.vocab_size;

    TextWeights out;
    out.token_embedding = b.direct("text/token_embedding", {v, h}, QType::BF16);
    out.final_norm      = b.direct("text/final_norm", {h}, QType::BF16);
    if (!t.tie_word_embeddings && b.contains("text/output_head")) {
        out.output_head = b.linear("text/output_head", {v, h});
    }

    out.layers.resize(t.num_hidden_layers);
    for (std::uint32_t i = 0; i < t.num_hidden_layers; ++i) {
        const std::string p = "text/layers/" + std::to_string(i) + "/";
        auto& lw            = out.layers[i];
        lw.operator_norm    = b.direct(p + "operator_norm", {h}, QType::BF16);
        lw.ffn_norm         = b.direct(p + "ffn_norm", {h}, QType::BF16);
        if (t.use_sandwich_norm) {
            lw.post_operator_norm = b.direct(p + "post_operator_norm", {h}, QType::BF16);
            lw.post_ffn_norm      = b.direct(p + "post_ffn_norm", {h}, QType::BF16);
        }
        lw.is_conv = (t.layer_types[i] == LayerKind::Conv);
        if (lw.is_conv) {
            lw.conv.in_proj  = b.linear(p + "conv/in_proj", {3 * h, h});
            lw.conv.conv     = b.direct(p + "conv/conv", {t.conv_l_cache, h}, QType::BF16);
            lw.conv.out_proj = b.linear(p + "conv/out_proj", {h, h});
        } else {
            const std::uint64_t qw = t.query_width();
            const std::uint64_t kw = t.kv_width();
            lw.attn.q_proj         = b.linear(p + "attention/q_proj", {qw, h});
            lw.attn.k_proj         = b.linear(p + "attention/k_proj", {kw, h});
            lw.attn.v_proj         = b.linear(p + "attention/v_proj", {kw, h});
            lw.attn.out_proj       = b.linear(p + "attention/out_proj", {h, qw});
            lw.attn.q_norm         = b.direct(p + "attention/q_norm", {t.head_dim}, QType::BF16);
            lw.attn.k_norm         = b.direct(p + "attention/k_norm", {t.head_dim}, QType::BF16);
            if (t.has_attn_gate) {
                lw.attn.gate_proj = b.direct(p + "attention/gate_proj", {t.num_attention_heads, h}, QType::BF16);
            }
        }

        lw.is_moe = t.layer_is_moe(i);
        if (lw.is_moe) {
            lw.moe.gate        = b.direct(p + "moe/gate", {t.num_experts, h}, QType::BF16);
            lw.moe.expert_bias = b.parameter(p + "moe/expert_bias", {t.num_experts});
            lw.moe.experts.resize(t.num_experts);
            const std::uint64_t ie = t.moe_intermediate_size;
            for (std::uint32_t e = 0; e < t.num_experts; ++e) {
                const std::string ep = p + "moe/experts/" + std::to_string(e) + "/";
                lw.moe.experts[e].w1 = b.linear(ep + "w1", {ie, h});
                lw.moe.experts[e].w2 = b.linear(ep + "w2", {h, ie});
                lw.moe.experts[e].w3 = b.linear(ep + "w3", {ie, h});
            }
        } else {
            const std::uint64_t inter = t.intermediate_size;
            lw.mlp.w1                 = b.linear(p + "mlp/w1", {inter, h});
            lw.mlp.w2                 = b.linear(p + "mlp/w2", {h, inter});
            lw.mlp.w3                 = b.linear(p + "mlp/w3", {inter, h});
        }
    }

    if (c.dflash2.has_value()) {
        const auto& d          = *c.dflash2;
        const std::uint64_t dh = d.hidden_size;
        const std::uint64_t qw = std::uint64_t(d.num_attention_heads) * d.head_dim;
        const std::uint64_t kw = std::uint64_t(d.num_key_value_heads) * d.head_dim;
        const std::uint64_t fc_k = dh * d.target_layer_ids.size();
        const std::uint64_t kproj_n = std::uint64_t(d.conv_kernel_size) * 2 * (dh / d.conv_group_size);

        DFlash2Weights dw;
        dw.fc          = b.linear("dflash2/fc", {dh, fc_k});
        dw.hidden_norm = b.direct("dflash2/hidden_norm", {dh}, QType::BF16);
        dw.norm        = b.direct("dflash2/norm", {dh}, QType::BF16);
        dw.selector_hidden_proj = b.direct("dflash2/candidate_selector/hidden_projection", {d.selector_rank, dh}, QType::BF16);
        dw.selector_pred_codebook = b.direct("dflash2/candidate_selector/predecessor_codebook", {d.vocab_size, d.selector_rank}, QType::BF16);
        dw.selector_succ_codebook = b.direct("dflash2/candidate_selector/successor_codebook", {d.vocab_size, d.selector_rank}, QType::BF16);

        dw.layers.resize(d.num_hidden_layers);
        for (std::uint32_t i = 0; i < d.num_hidden_layers; ++i) {
            const std::string p = "dflash2/layers/" + std::to_string(i) + "/";
            auto& dl            = dw.layers[i];
            dl.input_layernorm          = b.direct(p + "input_layernorm", {dh}, QType::BF16);
            dl.post_attention_layernorm = b.direct(p + "post_attention_layernorm", {dh}, QType::BF16);
            dl.attn_conv_base_kernel    = b.direct(p + "attention_conv/base_kernel", {d.conv_kernel_size, 2, dh}, QType::BF16);
            dl.attn_conv_kernel_proj    = b.direct(p + "attention_conv/kernel_projection", {kproj_n, dh}, QType::BF16);
            dl.mlp_conv_base_kernel     = b.direct(p + "mlp_conv/base_kernel", {d.conv_kernel_size, 2, dh}, QType::BF16);
            dl.mlp_conv_kernel_proj     = b.direct(p + "mlp_conv/kernel_projection", {kproj_n, dh}, QType::BF16);
            dl.q_proj   = b.linear(p + "attention/q_proj", {qw, dh});
            dl.k_proj   = b.linear(p + "attention/k_proj", {kw, dh});
            dl.v_proj   = b.linear(p + "attention/v_proj", {kw, dh});
            dl.out_proj = b.linear(p + "attention/out_proj", {dh, qw});
            dl.q_norm   = b.direct(p + "attention/q_norm", {d.head_dim}, QType::BF16);
            dl.k_norm   = b.direct(p + "attention/k_norm", {d.head_dim}, QType::BF16);
            dl.w1       = b.linear(p + "mlp/w1", {d.intermediate_size, dh});
            dl.w2       = b.linear(p + "mlp/w2", {dh, d.intermediate_size});
            dl.w3       = b.linear(p + "mlp/w3", {d.intermediate_size, dh});
        }
        out.dflash2 = std::move(dw);
    }
    return out;
}

FrontendResources bind_resources(artifact::Binder& binder, const Config& config) {
    const auto resource = [&](std::string_view role) -> std::string_view {
        const auto bytes = binder.host_object(binder.resource("text", role));
        return std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    FrontendResources out;
    out.tokenizer_json         = resource("tokenizer.json");
    out.tokenizer_config_json  = resource("tokenizer_config.json");
    out.chat_template_jinja    = resource("chat_template.jinja");
    out.generation_config_json = resource("generation_config.json");
    parse_resources(out, config);
    return out;
}

} // namespace

struct LoadPlan::Impl {
    Config config;
    LoadOptions options;
    TextWeights weights;
    FrontendResources resources;
    std::vector<PendingWeight> pending;
    artifact::MaterializationPlan materialization;
    InstanceInfo info;
};

LoadPlan::LoadPlan(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
LoadPlan::~LoadPlan()                              = default;
LoadPlan::LoadPlan(LoadPlan&&) noexcept            = default;
LoadPlan& LoadPlan::operator=(LoadPlan&&) noexcept = default;

const Config& LoadPlan::config() const { return impl_->config; }
const LoadOptions& LoadPlan::options() const { return impl_->options; }
std::size_t LoadPlan::parameter_count() const { return impl_->pending.size(); }
std::uint64_t LoadPlan::device_bytes() const { return impl_->materialization.device_capacity_bytes; }
const FrontendResources& LoadPlan::resources() const { return impl_->resources; }

LoadPlan plan_load(const artifact::Reader& reader, LoadOptions options) {
    auto out     = std::make_unique<LoadPlan::Impl>();
    out->options = options;
    const auto& dir = reader.directory();
    const nlohmann::json* dflash2_cfg = nullptr;
    if (dir.components.contains("dflash2")) {
        dflash2_cfg = &dir.components.at("dflash2").config;
    }
    out->config = parse_config(dir.component("text").config, dflash2_cfg);
    artifact::Binder binder(reader);
    Bindings bindings(binder);
    out->weights   = bind_text(bindings, out->config);
    out->pending   = std::move(bindings.weights);
    out->resources = bind_resources(binder, out->config);
    out->materialization = std::move(binder).finish();
    out->info.name = dir.metadata.value("name", std::string(architecture_name(Architecture::Lfm)));
    out->info.metadata_json   = dir.metadata.dump();
    out->info.provenance_json = dir.provenance.dump();
    out->info.artifact_id     = reader.artifact_id();
    return LoadPlan(std::move(out));
}

Model::Model(Config config, LoadOptions options, TextWeights weights, FrontendResources resources,
             std::vector<BoundWeight> bound, InstanceInfo info, artifact::MaterializedArtifact backing)
    : backing_(std::move(backing)), config_(std::move(config)), options_(options),
      weights_(std::move(weights)), resources_(std::move(resources)), bound_(std::move(bound)),
      info_(std::move(info)) {}
Model::~Model() = default;

std::unique_ptr<Model> materialize_model(LoadPlan&& plan, DeviceContext& device,
                                         const StartupObserver* observer) {
    if (!plan.impl_) { throw ArtifactError("load plan was already consumed"); }
    auto data                      = std::move(plan.impl_);
    const artifact::Reader& reader = *data->materialization.source;
    auto backing = artifact::materialize(reader, std::move(data->materialization), device, observer);
    std::vector<BoundWeight> bound;
    bound.reserve(data->pending.size());
    for (std::size_t i = 0; i < data->pending.size(); ++i) {
        auto& item = data->pending[i];
        BoundWeight weight;
        weight.name = item.reference.name;
        weight.view = artifact::bind_view(item.reference, backing);
        bound.push_back(std::move(weight));
    }
    return std::unique_ptr<Model>(new Model(std::move(data->config), std::move(data->options),
                                            std::move(data->weights), std::move(data->resources),
                                            std::move(bound), std::move(data->info),
                                            std::move(backing)));
}

std::unique_ptr<Model> load_model(const std::filesystem::path& path, LoadOptions options,
                                  DeviceContext& device, const StartupObserver* observer) {
    artifact::Reader reader(path);
    return materialize_model(plan_load(reader, options), device, observer);
}

} // namespace infernix::models::lfm
