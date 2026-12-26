#pragma once

#include "artifact/reader.h"
#include "infernix/types.h"
#include "models/lfm/execution/parameters.h"
#include "models/lfm/frontend/frontend.h"
#include "models/lfm/model.h"
#include "models/lfm/program/program.h"
#include "runtime/engine/kv_capacity.h"

#include <memory>

namespace infernix {
struct DeviceContext;
}

namespace infernix::runtime {

struct LfmInstance {
    using ModelContract = models::lfm::RuntimeTypes;

    std::unique_ptr<models::lfm::Model> model;
    const models::lfm::execution::Parameters parameters;
    models::lfm::Frontend frontend;
    KvCapacityResolution kv_capacity_resolution;
    const std::uint32_t capacity;
    std::unique_ptr<models::lfm::Program> program;

    LfmInstance(std::unique_ptr<models::lfm::Model> model, DeviceContext& device, const EngineOptions& options);
    ~LfmInstance();
    LfmInstance(const LfmInstance&)            = delete;
    LfmInstance& operator=(const LfmInstance&) = delete;
};

struct ConstructedLfm {
    std::unique_ptr<LfmInstance> instance;
    LoadSummary load;
    ModelMetadata model_metadata;
    EngineOptions options;
};

[[nodiscard]] bool artifact_is_lfm(const artifact::Reader& reader);

[[nodiscard]] EngineOptions normalize_lfm_options(EngineOptions options);

[[nodiscard]] ConstructedLfm construct_lfm(const EngineOptions& options, DeviceContext& device,
                                           EnginePlan* plan = nullptr);

} // namespace infernix::runtime
