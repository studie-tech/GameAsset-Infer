#pragma once

#include "artifact/framing.h"
#include "artifact/materializer.h"
#include "models/lfm/config.h"
#include "models/lfm/frontend/resources.h"
#include "models/lfm/weights.h"

#include <memory>
#include <span>
#include <string>
#include <vector>

namespace infernix {
struct DeviceContext;
struct StartupObserver;
namespace artifact { class Reader; }
} // namespace infernix

namespace infernix::models::lfm {

struct InstanceInfo {
    std::string name;
    std::string metadata_json;
    std::string provenance_json;
    artifact::ArtifactId artifact_id{};
};

class LoadPlan;

class Model {
public:
    ~Model();
    Model(const Model&)            = delete;
    Model& operator=(const Model&) = delete;
    Model(Model&&)                 = delete;
    Model& operator=(Model&&)      = delete;

    [[nodiscard]] const Config& config() const noexcept { return config_; }
    [[nodiscard]] const LoadOptions& options() const noexcept { return options_; }
    [[nodiscard]] const TextWeights& weights() const noexcept { return weights_; }
    [[nodiscard]] const FrontendResources& resources() const noexcept { return resources_; }
    [[nodiscard]] const BoundWeight& weight(WeightId id) const { return bound_.at(id.index); }
    [[nodiscard]] std::span<const BoundWeight> weight_data() const noexcept { return bound_; }
    [[nodiscard]] const InstanceInfo& info() const noexcept { return info_; }
    [[nodiscard]] const artifact::MaterializationStats& storage_stats() const noexcept {
        return backing_.stats();
    }

private:
    friend std::unique_ptr<Model> materialize_model(LoadPlan&&, DeviceContext&, const StartupObserver*);
    Model(Config config, LoadOptions options, TextWeights weights, FrontendResources resources,
          std::vector<BoundWeight> bound, InstanceInfo info, artifact::MaterializedArtifact backing);

    artifact::MaterializedArtifact backing_;
    Config config_;
    LoadOptions options_;
    TextWeights weights_;
    FrontendResources resources_;
    std::vector<BoundWeight> bound_;
    InstanceInfo info_;
};

} // namespace infernix::models::lfm
