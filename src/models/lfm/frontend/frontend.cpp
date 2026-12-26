#include "models/lfm/frontend/frontend.h"

#include "text/jinja.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace infernix::models::lfm {

struct Frontend::Impl {
    FrontendResources resources;
    FrontendOptions options;
    std::vector<TokenId> default_stop_ids;
    std::unique_ptr<text::JinjaTemplate> chat_template;
};

PromptSummary PreparedPrompt::summary() const {
    PromptSummary out;
    if (data_) {
        out.prompt_tokens       = static_cast<std::uint32_t>(data_->token_ids.size());
        out.opens_reasoning     = data_->opens_reasoning;
        out.starts_in_reasoning = data_->opens_reasoning;
    }
    return out;
}

PromptPreparationStats PreparedPrompt::preparation_stats() const noexcept {
    PromptPreparationStats out;
    if (data_) {
        out.seconds          = data_->tokenize_seconds;
        out.tokenize_seconds = data_->tokenize_seconds;
    }
    return out;
}

namespace {

std::string_view role_str(ChatRole r) {
    switch (r) {
    case ChatRole::System: return "system";
    case ChatRole::Developer: return "developer";
    case ChatRole::User: return "user";
    case ChatRole::Assistant: return "assistant";
    case ChatRole::Tool: return "tool";
    }
    return "user";
}

std::string render_chat_prompt(const PromptInput& input, const text::JinjaTemplate* chat_template) {
    if (!input.messages.empty()) {
        if (chat_template != nullptr) {
            nlohmann::ordered_json msgs = nlohmann::ordered_json::array();
            for (const auto& msg : input.messages) {
                std::string text;
                for (const auto& part : msg.parts) {
                    if (part.kind == MessagePartKind::Text) { text.append(part.text); }
                }
                nlohmann::ordered_json j;
                j["role"]    = std::string(role_str(msg.role));
                j["content"] = text;
                msgs.push_back(std::move(j));
            }
            nlohmann::ordered_json ctx = nlohmann::ordered_json::object();
            ctx["messages"]            = std::move(msgs);
            ctx["add_generation_prompt"] =
                (input.options.continuation != PromptContinuationMode::ContinueFinalAssistant);
            ctx["continue_final_message"] =
                (input.options.continuation == PromptContinuationMode::ContinueFinalAssistant);
            ctx["bos_token"] = "<|startoftext|>";
            ctx["eos_token"] = "<|im_end|>";
            if (input.options.enable_thinking.has_value()) {
                ctx["enable_thinking"] = *input.options.enable_thinking;
            }
            try {
                return chat_template->render(ctx).text;
            } catch (const std::exception&) {
                // Fall back to canonical LFM ChatML below if template expects extra vars
            }
        }
        std::string out = "<|startoftext|>";
        for (const auto& msg : input.messages) {
            out += "<|im_start|>";
            out += role_str(msg.role);
            out += "\n";
            for (const auto& part : msg.parts) {
                if (part.kind == MessagePartKind::Text) { out.append(part.text); }
            }
            out += "<|im_end|>\n";
        }
        if (input.options.continuation != PromptContinuationMode::ContinueFinalAssistant) {
            out += "<|im_start|>assistant\n";
        }
        return out;
    }
    return {};
}

} // namespace

Frontend::Frontend(const FrontendResources& resources, FrontendOptions options) {
    if (!resources.tokenizer) {
        throw std::invalid_argument("lfm frontend: tokenizer resource is missing");
    }
    auto impl = std::make_shared<Impl>();
    impl->resources = resources;
    impl->options   = options;
    if (!resources.chat_template_jinja.empty()) {
        try {
            impl->chat_template = std::make_unique<text::JinjaTemplate>(
                std::string(resources.chat_template_jinja), "chat_template.jinja");
        } catch (const std::exception&) {}
    }
    impl->default_stop_ids = resources.tokenizer->default_stop_token_ids();
    if (resources.controls.eos >= 0 &&
        std::find(impl->default_stop_ids.begin(), impl->default_stop_ids.end(), resources.controls.eos) ==
            impl->default_stop_ids.end()) {
        impl->default_stop_ids.push_back(resources.controls.eos);
    }
    stop_policy_.include_model_defaults = true;
    stop_policy_.token_ids              = impl->default_stop_ids;
    impl_                               = std::move(impl);

    sampling_defaults_.thinking     = SamplingPreset{.temperature = 0.1F, .top_k = 20, .top_p = 0.95F, .min_p = 0.0F};
    sampling_defaults_.non_thinking = sampling_defaults_.thinking;
}

PreparedPrompt Frontend::prepare(PromptInput input, const PreparationControl&) const {
    const auto start = std::chrono::steady_clock::now();
    const std::string rendered = render_chat_prompt(input, impl_->chat_template.get());
    std::vector<TokenId> ids =
        impl_->resources.tokenizer->encode(rendered, {.parse_added_tokens = true});
    if (impl_->resources.controls.bos >= 0 &&
        (ids.empty() || ids.front() != impl_->resources.controls.bos)) {
        ids.insert(ids.begin(), impl_->resources.controls.bos);
    }
    auto data              = std::make_unique<PreparedPromptData>();
    data->token_ids        = std::move(ids);
    data->reusable         = true;
    data->opens_reasoning  = false;
    data->tokenize_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return PreparedPrompt(std::move(data));
}

std::uint32_t Frontend::count_tokens(PromptInput input, const PreparationControl& control) const {
    return static_cast<std::uint32_t>(prepare(std::move(input), control).token_ids().size());
}

PreparedPrompt Frontend::prepare_tokens(std::vector<TokenId> token_ids, bool allow_prefix_identity) const {
    auto data       = std::make_unique<PreparedPromptData>();
    data->token_ids = std::move(token_ids);
    data->reusable  = allow_prefix_identity;
    return PreparedPrompt(std::move(data));
}

std::vector<TokenId> Frontend::tokenize_text(std::string_view text) const {
    return impl_->resources.tokenizer->encode(text, {.parse_added_tokens = false});
}

std::string Frontend::detokenize(std::span<const TokenId> token_ids) const {
    return impl_->resources.tokenizer->decode(token_ids, {});
}

std::string Frontend::detokenize_bytes(std::span<const TokenId> token_ids) const {
    return impl_->resources.tokenizer->decode(token_ids, {.skip_special_tokens = false});
}

ChatTokens Frontend::tokenize_chat(PromptInput input) const {
    PreparedPrompt p = prepare(std::move(input));
    ChatTokens out;
    out.ids.assign(p.token_ids().begin(), p.token_ids().end());
    out.generated.assign(out.ids.size(), false);
    return out;
}

OutputSession Frontend::make_output_session(const PreparedPrompt& prompt, const StopPolicy& caller_stop,
                                            const OutputOptions& output,
                                            const ThinkingControlOptions& thinking,
                                            const std::optional<OutputConstraint>&,
                                            const ToolChoice&) const {
    if (!prompt) { throw std::invalid_argument("lfm frontend: output session needs a prepared prompt"); }
    OutputSession::Settings settings;
    settings.tokenizer       = impl_->resources.tokenizer;
    settings.controls        = impl_->resources.controls;
    settings.output          = output;
    settings.thinking        = thinking;
    settings.opens_reasoning = prompt.summary().opens_reasoning;
    settings.policy          = caller_stop;
    if (caller_stop.include_model_defaults) {
        for (const TokenId tok : stop_policy_.token_ids) {
            if (std::find(settings.policy.token_ids.begin(), settings.policy.token_ids.end(), tok) ==
                settings.policy.token_ids.end()) {
                settings.policy.token_ids.push_back(tok);
            }
        }
    }
    return OutputSession(std::move(settings));
}

} // namespace infernix::models::lfm
