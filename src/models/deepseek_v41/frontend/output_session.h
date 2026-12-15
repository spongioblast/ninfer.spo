#pragma once

#include "models/deepseek_v41/frontend/tokenizer.h"
#include "models/deepseek_v41/frontend/tool_parser.h"
#include "ninfer/types.h"
#include "text/grammar.h"
#include "runtime/contract/request.h"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::models::deepseek_v41 {

class PublishedOutput {
public:
    using iterator       = std::array<OutputDelta, 2>::iterator;
    using const_iterator = std::array<OutputDelta, 2>::const_iterator;

    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] iterator begin() noexcept { return values_.begin(); }
    [[nodiscard]] const_iterator begin() const noexcept { return values_.begin(); }
    [[nodiscard]] iterator end() noexcept {
        return values_.begin() + static_cast<std::ptrdiff_t>(size_);
    }
    [[nodiscard]] const_iterator end() const noexcept {
        return values_.begin() + static_cast<std::ptrdiff_t>(size_);
    }

    void push_back(OutputDelta value) {
        values_.at(size_) = std::move(value);
        ++size_;
    }

private:
    std::array<OutputDelta, 2> values_{};
    std::size_t size_ = 0;
};

// Splits `` from the reply, and reads DSML calls by token id. Streamed calls publish name and
// argument deltas as tokens arrive. A tool-call limit stops on the tokens inside the call and
// on the tokens outside it. A thinking budget asks for the `` token once reasoning fills it.
class OutputSession {
public:
    OutputSession() noexcept = default;
    OutputSession(OutputSession&&) noexcept;
    OutputSession& operator=(OutputSession&&) noexcept;
    OutputSession(const OutputSession&)            = delete;
    OutputSession& operator=(const OutputSession&) = delete;

    [[nodiscard]] runtime::OutputDecision preview_model(std::span<const TokenId> tokens,
                                                        std::uint32_t total_budget_remaining,
                                                        FinishReason limit_reason);
    [[nodiscard]] std::uint32_t
    model_token_budget_remaining(std::uint32_t total_budget_remaining) const noexcept;
    [[nodiscard]] std::span<const TokenId> pending_control_tokens() const noexcept;
    [[nodiscard]] runtime::OutputDecision preview_control(std::span<const TokenId> tokens,
                                                          std::uint32_t total_budget_remaining);
    void validate_generation_capacity(std::uint32_t effective_output_tokens) const;
    [[nodiscard]] runtime::OutputDecision preview_terminal(FinishReason reason);
    [[nodiscard]] PublishedOutput commit_preview();
    [[nodiscard]] bool constrained() const noexcept;
    void observe_constraint(bool timings, double prepare_seconds) noexcept;
    [[nodiscard]] std::optional<ConstraintObservation> constraint_observation() const;
    [[nodiscard]] std::uint32_t grammar_masks(std::span<const TokenId> drafts,
                                              std::span<std::uint32_t> words);
    void constraint_uploaded(std::size_t bytes) noexcept;
    void discard_preview() noexcept;
    [[nodiscard]] std::vector<GeneratedToolCall> take_tool_calls();
    [[nodiscard]] ToolCallParseDiagnostics tool_call_parse_diagnostics() const;
    [[nodiscard]] std::uint32_t reasoning_tokens() const noexcept { return reasoning_tokens_; }
    [[nodiscard]] ThinkingBudgetStats thinking_stats() const noexcept;
    [[nodiscard]] std::optional<std::string> matched_stop_string() const;

private:
    struct Setup {
        std::shared_ptr<const Tokenizer> tokenizer;
        MarkerIds markers;
        std::vector<TokenId> stop_ids;
        std::vector<StopString> stop_strings;
        bool publish_stop          = false;
        bool preserve_special      = false;
        bool stream_calls          = false;
        bool parse_tools           = true;
        bool starts_in_reasoning   = false;
        std::optional<std::string> forced_name;
        std::optional<ToolCallTokenLimit> tool_limit;
        std::optional<std::uint32_t> thinking_budget;
        std::unique_ptr<text::GrammarSession> grammar;
    };

    explicit OutputSession(Setup setup);

    struct Snap {
        DsmlParser parser{false, true, false};
        std::string content;
        std::string reasoning;
        std::vector<ToolCallDelta> deltas;
        std::uint32_t reasoning_tokens = 0;
        std::uint32_t call_tokens      = 0;
        std::uint32_t other_tokens     = 0;
        std::uint32_t model_thinking   = 0;
        std::uint32_t injected         = 0;
        bool control_pending           = false;
        bool thinking_applied          = false;
        bool split_done                = false;
        std::optional<std::size_t> matched_stop;
    };

    [[nodiscard]] OutputPiece piece_for(TokenId token) const;
    void absorb(Snap& snap, const ParserUpdate& update);
    [[nodiscard]] bool is_stop(TokenId token) const noexcept;
    [[nodiscard]] bool match_stop(Snap& snap) const;
    [[nodiscard]] std::size_t stop_hold(std::string_view text, OutputChannel channel) const;
    [[nodiscard]] static std::string take_text(std::string& pending, std::size_t hold, bool final);
    void begin_preview();
    void accept_grammar(TokenId token);
    void abort_preview() noexcept;
    [[nodiscard]] runtime::OutputDecision finish_preview(std::uint32_t accepted, FinishReason reason,
                                                         runtime::ContinuationAction action);

    Setup setup_;
    Snap committed_;
    Snap staged_;
    std::optional<std::uint32_t> staged_split_;
    std::vector<TokenId> control_ids_;
    bool preview_ready_   = false;
    bool unwind_preview_  = false;
    bool staged_terminal_ = false;
    std::uint32_t reasoning_tokens_ = 0;

    friend class Frontend;
};

} // namespace ninfer::models::deepseek_v41
