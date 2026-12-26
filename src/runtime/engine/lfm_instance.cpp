#include "runtime/engine/lfm_instance.h"

#include "core/device.h"
#include "core/startup.h"
#include "models/lfm/load.h"
#include "runtime/engine/diagnostics.h"
#include "runtime/engine/engine_plan.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace infernix::runtime {
namespace {

models::lfm::execution::KvCacheFormat resolve_kv_format(const EngineOptions& options) {
    const char* env = std::getenv("INFERNIX_LFM_KV_FORMAT");
    if (env != nullptr && std::strcmp(env, "bf16") == 0) {
        return models::lfm::execution::KvCacheFormat::BF16;
    }
    if (env != nullptr && std::strcmp(env, "q4") == 0) {
        return models::lfm::execution::KvCacheFormat::Q4;
    }
    if (env != nullptr && std::strcmp(env, "fp8") == 0) {
        return models::lfm::execution::KvCacheFormat::FP8;
    }
    if (options.kv_cache == KvCacheStorage::BFloat16) {
        return models::lfm::execution::KvCacheFormat::BF16;
    }
    return models::lfm::execution::KvCacheFormat::FP8;
}

} // namespace

bool artifact_is_lfm(const artifact::Reader& reader) { return models::lfm::is_lfm(reader); }

EngineOptions normalize_lfm_options(EngineOptions options) {
    if (options.prefill_chunk == 0) { options.prefill_chunk = 2048; }
    if (options.max_concurrency == 0) { options.max_concurrency = 1; }
    options.context_cache.host_capacity_bytes = 0U;
    options.context_cache.hybrid.device_snapshot_slots = options.context_cache.enabled ? 32U : 0U;
    return options;
}

LfmInstance::LfmInstance(std::unique_ptr<models::lfm::Model> source, DeviceContext& device,
                         const EngineOptions& options)
    : model(std::move(source)), parameters(*model, device.stream),
      frontend(model->resources(), models::lfm::FrontendOptions{.max_context = options.max_context}),
      capacity(options.max_context) {}

LfmInstance::~LfmInstance() = default;

ConstructedLfm construct_lfm(const EngineOptions& requested, DeviceContext& device, EnginePlan* planned) {
    const auto start = std::chrono::steady_clock::now();
    const artifact::Reader reader(requested.artifact_path);
    if (!models::lfm::is_lfm(reader)) {
        throw std::invalid_argument("artifact is not a Liquid AI LFM model");
    }
    EngineOptions options = normalize_lfm_options(requested);
    models::LoadOptions load_options = models::load_options(options, models::Architecture::Lfm);
    auto plan = models::lfm::plan_load(reader, load_options);

    const std::uint32_t concurrency = std::max<std::uint32_t>(
        1, std::min<std::uint32_t>(options.max_concurrency,
                                   static_cast<std::uint32_t>(models::lfm::kMaximumConcurrency)));

    const char* no_df = std::getenv("INFERNIX_LFM_NO_DFLASH2");
    const bool allow_df = (no_df == nullptr || no_df[0] != '1');
    if (options.speculative.backend_auto || (plan.config().dflash2.has_value() && allow_df &&
                                             options.speculative.backend == SpeculativeBackend::None)) {
        options.speculative.backend_auto = false;
        options.speculative.backend =
            (plan.config().dflash2.has_value() && allow_df) ? SpeculativeBackend::DFlash2 : SpeculativeBackend::None;
    }

    models::lfm::ProgramOptions program_options;
    program_options.max_context           = options.max_context;
    program_options.max_concurrency       = concurrency;
    program_options.prefill_chunk         = options.prefill_chunk;
    program_options.causal_scoring        = (options.purpose == EnginePurpose::CausalScoring);
    program_options.use_cuda_graph        = options.use_cuda_graph;
    program_options.context_cache_enabled = options.context_cache.enabled && !program_options.causal_scoring;
    program_options.use_dflash2 =
        plan.config().dflash2.has_value() && allow_df &&
        options.speculative.backend == SpeculativeBackend::DFlash2 && !program_options.causal_scoring;
    program_options.ngram_draft_tokens =
        options.speculative.ngram_draft_tokens_auto ? 0U : std::min<std::uint32_t>(options.speculative.ngram_draft_tokens, 15U);
    program_options.ngram_min_match = std::clamp<std::uint32_t>(options.speculative.ngram_min_match, 4U, 32U);
    const char* kv_env = std::getenv("INFERNIX_LFM_KV_FORMAT");
    program_options.kv_fmt = (program_options.causal_scoring && kv_env == nullptr)
                                 ? models::lfm::execution::KvCacheFormat::BF16
                                 : resolve_kv_format(options);

    const models::lfm::ProgramDevicePlan device_plan =
        models::lfm::Program::plan_device(program_options, plan.config());

    if (planned != nullptr) {
        const VramSnapshot vram = open_vram_budget_source(device.device, options.vram_past_budget)->query();
        const HostMemorySnapshot host = host_memory_snapshot();
        plan_readings(*planned, device.props.name, vram, host, options);
        planned->architecture              = std::string(models::architecture_name(models::Architecture::Lfm));
        planned->max_context               = options.max_context;
        planned->vram.weights_bytes        = plan.device_bytes();
        planned->vram.state_bytes          = device_plan.state;
        planned->vram.workspace_bytes      = device_plan.workspace + device_plan.io;
        planned->vram.minimum_reservation_bytes = device_plan.fixed_bytes();
        planned->vram.planned_bytes        = plan.device_bytes() + device_plan.fixed_bytes();
        planned->vram.left_bytes           = planned->vram.planned_bytes <= vram.device_free
                                                 ? vram.device_free - planned->vram.planned_bytes
                                                 : 0;
        return {nullptr, LoadSummary{}, ModelMetadata{}, options};
    }

    auto model = models::lfm::materialize_model(std::move(plan), device, &options.startup_observer);
    auto instance = std::make_unique<LfmInstance>(std::move(model), device, options);
    instance->program = std::make_unique<models::lfm::Program>(instance->parameters, device, program_options);

    KvCapacityResolution& resolution             = instance->kv_capacity_resolution;
    resolution.mode                              = KvCapacityMode::Explicit;
    resolution.main_page_groups                  = 1;
    resolution.maximum_main_page_groups          = 1;
    resolution.resolved_tokens                   = instance->capacity * concurrency;
    resolution.minimum_runtime_reservation_bytes = device_plan.fixed_bytes();
    resolution.runtime_reservation_bytes         = device_plan.fixed_bytes();

    const auto& stats = instance->model->storage_stats();
    const auto& text  = instance->model->config().text;
    LoadSummary summary;
    summary.architecture         = std::string(models::architecture_name(models::Architecture::Lfm));
    summary.model_name           = instance->model->info().name;
    summary.load_seconds         = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    summary.upload_seconds       = stats.upload_seconds;
    summary.artifact_bytes_read  = stats.read_bytes;
    summary.host_to_device_bytes = stats.h2d_bytes;
    summary.peak_staging_bytes   = stats.peak_staging_bytes;
    summary.device_object_count  = stats.device_object_count;
    summary.host_object_count    = stats.host_object_count;
    summary.weight_formats       = {"lfm"};

    ModelMetadata metadata;
    metadata.model_id       = instance->model->info().name;
    metadata.vocab_size     = text.vocab_size;
    metadata.embedding_size = text.hidden_size;
    metadata.native_context = text.max_position_embeddings;
    metadata.weights_id     = text.model_type;
    metadata.weight_bytes   = stats.h2d_bytes;

    return {std::move(instance), std::move(summary), std::move(metadata), options};
}

} // namespace infernix::runtime
