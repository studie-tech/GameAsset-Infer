#pragma once

#include "models/lfm/config.h"
#include "models/lfm/model.h"

#include <cstdint>
#include <filesystem>
#include <memory>

namespace infernix {
struct DeviceContext;
struct StartupObserver;
namespace artifact { class Reader; }
} // namespace infernix

namespace infernix::models::lfm {

[[nodiscard]] bool is_lfm(const artifact::Reader& reader);

class LoadPlan {
public:
    ~LoadPlan();
    LoadPlan(LoadPlan&&) noexcept;
    LoadPlan& operator=(LoadPlan&&) noexcept;
    LoadPlan(const LoadPlan&)            = delete;
    LoadPlan& operator=(const LoadPlan&) = delete;

    [[nodiscard]] const Config& config() const;
    [[nodiscard]] const LoadOptions& options() const;
    [[nodiscard]] std::size_t parameter_count() const;
    [[nodiscard]] std::uint64_t device_bytes() const;
    [[nodiscard]] const FrontendResources& resources() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit LoadPlan(std::unique_ptr<Impl> impl);
    friend LoadPlan plan_load(const artifact::Reader&, LoadOptions);
    friend std::unique_ptr<Model> materialize_model(LoadPlan&&, DeviceContext&, const StartupObserver*);
};

[[nodiscard]] LoadPlan plan_load(const artifact::Reader& reader, LoadOptions options = {});

[[nodiscard]] std::unique_ptr<Model> materialize_model(LoadPlan&& plan, DeviceContext& device,
                                                       const StartupObserver* observer = nullptr);

[[nodiscard]] std::unique_ptr<Model> load_model(const std::filesystem::path& path, LoadOptions options,
                                                DeviceContext& device,
                                                const StartupObserver* observer = nullptr);

} // namespace infernix::models::lfm
