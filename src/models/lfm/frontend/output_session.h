#pragma once

#include "infernix/types.h"
#include "models/lfm/frontend/resources.h"
#include "runtime/contract/request.h"
#include "text/tokenizer.h"

#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace infernix::models::lfm {

class PublishedOutput {
public:
    using iterator       = std::vector<OutputDelta>::iterator;
    using const_iterator = std::vector<OutputDelta>::const_iterator;

    [[nodiscard]] bool empty() const noexcept { return values_.empty(); }
    [[nodiscard]] std::size_t size() const noexcept { return values_.size(); }
    [[nodiscard]] iterator begin() noexcept { return values_.begin(); }
    [[nodiscard]] const_iterator begin() const noexcept { return values_.begin(); }
    [[nodiscard]] iterator end() noexcept { return values_.end(); }
    [[nodiscard]] const_iterator end() const noexcept { return values_.end(); }
    [[nodiscard]] OutputDelta& back() noexcept { return values_.back(); }
    [[nodiscard]] const OutputDelta& back() const noexcept { return values_.back(); }
    [[nodiscard]] std::vector<ToolCallDelta>& tool_calls() noexcept { return tool_calls_; }
    [[nodiscard]] const std::vector<ToolCallDelta>& tool_calls() const noexcept { return tool_calls_; }
    void clear() noexcept {
        values_.clear();
        tool_calls_.clear();
    }
    void append(OutputChannel channel, std::string_view text);

private:
    std::vector<OutputDelta> values_;
    std::vector<ToolCallDelta> tool_calls_;
};

class OutputSession {
public:
    struct Settings {
        std::shared_ptr<const text::Tokenizer> tokenizer;
        ControlTokens controls;
        StopPolicy policy;
        OutputOptions output;
        ThinkingControlOptions thinking;
        bool opens_reasoning = false;
    };

    OutputSession() noexcept;
    explicit OutputSession(Settings settings);
    ~OutputSession();
    OutputSession(OutputSession&&) noexcept;
    OutputSession& operator=(OutputSession&&) noexcept;
    OutputSession(const OutputSession&)            = delete;
    OutputSession& operator=(const OutputSession&) = delete;

    [[nodiscard]] runtime::OutputDecision preview_model(std::span<const TokenId> tokens,
                                                        std::uint32_t total_budget_remaining,
                                                        FinishReason limit_reason);
    [[nodiscard]] std::uint32_t model_token_budget_remaining(std::uint32_t total_budget_remaining) const noexcept;
    [[nodiscard]] std::span<const TokenId> pending_control_tokens() const noexcept { return {}; }
    [[nodiscard]] runtime::OutputDecision preview_control(std::span<const TokenId> tokens,
                                                          std::uint32_t total_budget_remaining);
    void validate_generation_capacity(std::uint32_t effective_output_tokens) const;
    [[nodiscard]] runtime::OutputDecision preview_terminal(FinishReason reason);
    [[nodiscard]] PublishedOutput commit_preview();
    void discard_preview();

    [[nodiscard]] bool constrained() const noexcept { return false; }
    [[nodiscard]] runtime::ReasoningBan reasoning_ban() const noexcept { return {}; }
    void observe_constraint(bool, double = 0.0) noexcept {}
    void constraint_uploaded(std::size_t) noexcept {}
    [[nodiscard]] std::optional<ConstraintObservation> constraint_observation() const { return std::nullopt; }
    [[nodiscard]] std::uint64_t grammar_masks(std::span<const TokenId>, std::span<std::uint32_t>) { return 0; }
    [[nodiscard]] bool constraint_pending() const noexcept { return false; }
    [[nodiscard]] std::exception_ptr constraint_failure() const noexcept { return {}; }

    [[nodiscard]] std::vector<GeneratedToolCall> take_tool_calls() noexcept { return {}; }
    [[nodiscard]] bool has_tool_calls() const noexcept { return false; }
    [[nodiscard]] ToolCallParseDiagnostics tool_call_parse_diagnostics() const noexcept { return {}; }
    [[nodiscard]] std::uint32_t reasoning_tokens() const noexcept;
    [[nodiscard]] ThinkingBudgetStats thinking_stats() const noexcept;
    [[nodiscard]] std::optional<std::string> matched_stop_string() const;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace infernix::models::lfm
