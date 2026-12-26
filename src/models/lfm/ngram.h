#pragma once

#include "infernix/types.h"

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace infernix::models::lfm {

class NgramArchive {
public:
    struct Limits {
        std::size_t session_bytes = 0;
        std::size_t total_bytes   = 0;
    };
    struct Request {};

    explicit NgramArchive(Limits) { throw std::logic_error("LFM has no persistent n-gram archive"); }
    [[nodiscard]] bool publish(std::unique_ptr<Request>&&, const std::vector<TokenId>&, std::uint32_t) { return false; }
    [[nodiscard]] NgramArchiveStats stats(const std::string&) const { return {}; }
    [[nodiscard]] std::size_t bytes() const noexcept { return 0; }
};

} // namespace infernix::models::lfm
