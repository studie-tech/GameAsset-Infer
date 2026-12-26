#include "models/lfm/frontend/output_session.h"

#include "runtime/contract/execution.h"

#include <algorithm>
#include <stdexcept>

namespace infernix::models::lfm {

void PublishedOutput::append(OutputChannel channel, std::string_view text) {
    if (text.empty()) { return; }
    if (!values_.empty() && values_.back().channel == channel) {
        values_.back().text.append(text);
    } else {
        values_.push_back(OutputDelta{channel, std::string(text)});
    }
}

namespace {

std::size_t utf8_complete(std::string_view text) {
    if (text.empty()) { return 0; }
    std::size_t back = 0;
    while (back < 3 && back < text.size() &&
           (static_cast<unsigned char>(text[text.size() - 1 - back]) & 0xC0) == 0x80) {
        ++back;
    }
    if (back >= text.size()) { return 0; }
    const unsigned char lead = static_cast<unsigned char>(text[text.size() - 1 - back]);
    std::size_t need         = 1;
    if ((lead & 0x80) == 0) {
        need = 1;
    } else if ((lead & 0xE0) == 0xC0) {
        need = 2;
    } else if ((lead & 0xF0) == 0xE0) {
        need = 3;
    } else if ((lead & 0xF8) == 0xF0) {
        need = 4;
    }
    const std::size_t have = back + 1;
    return have >= need ? text.size() : text.size() - have;
}

} // namespace

class OutputSession::Impl {
public:
    struct State {
        bool in_reasoning            = false;
        bool terminal                = false;
        std::uint32_t reasoning_toks = 0;
        std::string content;
        std::size_t content_emitted = 0;
        std::string reasoning;
        std::size_t reasoning_emitted = 0;
        std::optional<std::string> matched_stop;
    };

    explicit Impl(Settings settings) : s(std::move(settings)) {
        committed.in_reasoning = s.opens_reasoning && !s.output.raw;
        max_stop_len           = 0;
        for (const auto& str : s.policy.strings) { max_stop_len = std::max(max_stop_len, str.text.size()); }
    }

    bool is_stop_token(TokenId id) const noexcept {
        return std::find(s.policy.token_ids.begin(), s.policy.token_ids.end(), id) != s.policy.token_ids.end();
    }

    void flush_channel(State& st, PublishedOutput& out, OutputChannel ch, std::size_t upto) {
        auto& buf     = (ch == OutputChannel::Reasoning) ? st.reasoning : st.content;
        auto& emitted = (ch == OutputChannel::Reasoning) ? st.reasoning_emitted : st.content_emitted;
        if (upto > buf.size()) { upto = buf.size(); }
        if (upto > emitted) {
            out.append(ch, std::string_view(buf).substr(emitted, upto - emitted));
            emitted = upto;
        }
    }

    Settings s;
    std::size_t max_stop_len = 0;
    State committed;
    State preview;
    PublishedOutput preview_output;
    bool preview_ready = false;
};

OutputSession::OutputSession() noexcept = default;
OutputSession::OutputSession(Settings settings) : impl_(std::make_unique<Impl>(std::move(settings))) {}
OutputSession::~OutputSession()                                = default;
OutputSession::OutputSession(OutputSession&&) noexcept         = default;
OutputSession& OutputSession::operator=(OutputSession&&) noexcept = default;

runtime::OutputDecision OutputSession::preview_model(std::span<const TokenId> tokens,
                                                     std::uint32_t total_budget_remaining,
                                                     FinishReason limit_reason) {
    if (!impl_) { throw std::logic_error("lfm output session is empty"); }
    Impl& m = *impl_;
    if (m.committed.terminal) { throw std::logic_error("lfm output session is already terminal"); }
    if (m.preview_ready) { throw std::logic_error("lfm output session already has a preview"); }

    m.preview = m.committed;
    m.preview_output.clear();
    Impl::State& st = m.preview;

    std::uint32_t accepted = 0;
    FinishReason finish    = FinishReason::None;

    const std::size_t limit = std::min<std::size_t>(tokens.size(), total_budget_remaining);
    for (std::size_t i = 0; i < limit; ++i) {
        const TokenId tok = tokens[i];
        ++accepted;

        if (m.is_stop_token(tok)) {
            if (m.s.policy.publish_stop_token) {
                const std::string piece = m.s.tokenizer->decode_bytes(std::span<const TokenId>(&tok, 1),
                                                                      {.skip_special_tokens = false});
                st.content.append(piece);
            }
            finish      = FinishReason::StopToken;
            st.terminal = true;
            break;
        }

        if (!m.s.output.raw && m.s.controls.think_open >= 0 && tok == m.s.controls.think_open) {
            st.in_reasoning = true;
            continue;
        }
        if (!m.s.output.raw && m.s.controls.think_close >= 0 && tok == m.s.controls.think_close) {
            st.in_reasoning = false;
            continue;
        }

        const std::string piece = m.s.tokenizer->decode_bytes(
            std::span<const TokenId>(&tok, 1),
            {.skip_special_tokens = !(m.s.output.raw || m.s.output.preserve_special_tokens)});
        if (st.in_reasoning) {
            ++st.reasoning_toks;
            st.reasoning.append(piece);
        } else {
            st.content.append(piece);
        }

        if (!m.s.policy.strings.empty() && !st.in_reasoning) {
            std::size_t best_pos = std::string::npos;
            std::string best_str;
            bool best_include = false;
            const std::size_t search_from =
                st.content_emitted > m.max_stop_len ? st.content_emitted - m.max_stop_len : 0;
            for (const auto& sstr : m.s.policy.strings) {
                if (sstr.text.empty()) { continue; }
                const std::size_t pos = st.content.find(sstr.text, search_from);
                if (pos != std::string::npos && pos < best_pos) {
                    best_pos     = pos;
                    best_str     = sstr.text;
                    best_include = sstr.include_in_output;
                }
            }
            if (best_pos != std::string::npos) {
                st.matched_stop = best_str;
                if (!best_include) { st.content.resize(best_pos); }
                else { st.content.resize(best_pos + best_str.size()); }
                finish      = FinishReason::StopString;
                st.terminal = true;
                break;
            }
        }
    }

    if (finish == FinishReason::None && accepted == total_budget_remaining) {
        finish      = limit_reason;
        st.terminal = true;
    }

    if (st.terminal) {
        m.flush_channel(st, m.preview_output, OutputChannel::Reasoning, utf8_complete(st.reasoning));
        m.flush_channel(st, m.preview_output, OutputChannel::Content, utf8_complete(st.content));
    } else {
        m.flush_channel(st, m.preview_output, OutputChannel::Reasoning, utf8_complete(st.reasoning));
        std::size_t safe_content = utf8_complete(st.content);
        if (m.max_stop_len > 1 && safe_content > m.max_stop_len - 1) {
            safe_content = utf8_complete(std::string_view(st.content).substr(0, safe_content - (m.max_stop_len - 1)));
        } else if (m.max_stop_len > 1) {
            safe_content = st.content_emitted;
        }
        m.flush_channel(st, m.preview_output, OutputChannel::Content, safe_content);
    }

    m.preview_ready = true;
    return runtime::OutputDecision{.accepted_tokens = accepted, .finish_reason = finish};
}

std::uint32_t OutputSession::model_token_budget_remaining(std::uint32_t total_budget_remaining) const noexcept {
    return total_budget_remaining;
}

runtime::OutputDecision OutputSession::preview_control(std::span<const TokenId>, std::uint32_t) {
    return {};
}

void OutputSession::validate_generation_capacity(std::uint32_t) const {}

runtime::OutputDecision OutputSession::preview_terminal(FinishReason reason) {
    if (!impl_) { throw std::logic_error("lfm output session is empty"); }
    Impl& m = *impl_;
    if (m.committed.terminal) { throw std::logic_error("lfm output session is already terminal"); }
    if (m.preview_ready) { throw std::logic_error("lfm output session already has a preview"); }
    m.preview = m.committed;
    m.preview_output.clear();
    m.flush_channel(m.preview, m.preview_output, OutputChannel::Reasoning, utf8_complete(m.preview.reasoning));
    m.flush_channel(m.preview, m.preview_output, OutputChannel::Content, utf8_complete(m.preview.content));
    m.preview.terminal = true;
    m.preview_ready    = true;
    return runtime::OutputDecision{.accepted_tokens = 0, .finish_reason = reason};
}

PublishedOutput OutputSession::commit_preview() {
    if (!impl_ || !impl_->preview_ready) {
        throw std::logic_error("lfm output session: commit_preview without preview");
    }
    Impl& m = *impl_;
    std::swap(m.committed, m.preview);
    m.preview_ready = false;
    PublishedOutput out = std::move(m.preview_output);
    m.preview_output.clear();
    return out;
}

void OutputSession::discard_preview() {
    if (!impl_) { return; }
    impl_->preview_ready = false;
    impl_->preview_output.clear();
}

std::uint32_t OutputSession::reasoning_tokens() const noexcept {
    return impl_ ? impl_->committed.reasoning_toks : 0U;
}

ThinkingBudgetStats OutputSession::thinking_stats() const noexcept {
    ThinkingBudgetStats stats;
    if (impl_) {
        stats.configured_budget     = impl_->s.thinking.budget;
        stats.model_thinking_tokens = impl_->committed.reasoning_toks;
    }
    return stats;
}

std::optional<std::string> OutputSession::matched_stop_string() const {
    return impl_ ? impl_->committed.matched_stop : std::nullopt;
}

} // namespace infernix::models::lfm
