#include "models/lfm/frontend/resources.h"

#include "artifact/schema.h"

#include <stdexcept>
#include <string>

namespace infernix::models::lfm {
namespace {

int find_opt(const text::Tokenizer& tokenizer, std::string_view content, int fallback) {
    const text::AddedToken* tok = tokenizer.find_added_token(content);
    if (tok != nullptr && tok->id >= 0) { return tok->id; }
    return fallback;
}

} // namespace

void parse_resources(FrontendResources& resources, const Config& config) {
    resources.tokenizer = std::make_shared<const text::Tokenizer>(
        text::TokenizerResources{.tokenizer_json         = resources.tokenizer_json,
                                 .tokenizer_config_json  = resources.tokenizer_config_json,
                                 .generation_config_json = resources.generation_config_json,
                                 .pipeline               = text::TokenizerPipeline::Lfm});
    const auto count = resources.tokenizer->vocab_size();
    if (!count || count > config.text.vocab_size) {
        throw artifact::ArtifactError("LFM tokenizer vocab exceeds embedding rows");
    }
    resources.public_token_count = static_cast<std::uint32_t>(count);

    ControlTokens& ids = resources.controls;
    ids.bos         = find_opt(*resources.tokenizer, "<|startoftext|>", config.text.bos_token_id);
    ids.eos         = find_opt(*resources.tokenizer, "<|im_end|>", config.text.eos_token_id);
    ids.pad         = find_opt(*resources.tokenizer, "<|pad|>", config.text.pad_token_id);
    ids.im_start    = find_opt(*resources.tokenizer, "<|im_start|>", -1);
    ids.im_end      = find_opt(*resources.tokenizer, "<|im_end|>", ids.eos);
    ids.think_open  = find_opt(*resources.tokenizer, "<think>", -1);
    ids.think_close = find_opt(*resources.tokenizer, "</think>", -1);
}

} // namespace infernix::models::lfm
