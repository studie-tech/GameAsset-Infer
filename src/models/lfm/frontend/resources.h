#pragma once

#include "models/lfm/config.h"
#include "text/tokenizer.h"

#include <cstdint>
#include <memory>
#include <string_view>

namespace infernix::models::lfm {

struct ControlTokens {
    int bos = -1;
    int eos = -1;
    int pad = -1;
    int im_start = -1;
    int im_end = -1;
    int think_open = -1;
    int think_close = -1;
};

struct FrontendResources {
    std::string_view tokenizer_json;
    std::string_view tokenizer_config_json;
    std::string_view chat_template_jinja;
    std::string_view generation_config_json;
    std::shared_ptr<const text::Tokenizer> tokenizer;
    std::uint32_t public_token_count = 0;
    ControlTokens controls;
};

void parse_resources(FrontendResources& resources, const Config& config);

} // namespace infernix::models::lfm
