#include "models/deepseek_v41/frontend/output_session.h"

#include <algorithm>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::models::deepseek_v41 {
namespace {

std::size_t utf8_width(unsigned char lead) {
    if (lead < 0x80U) { return 1; }
    if ((lead & 0xE0U) == 0xC0U) { return 2; }
    if ((lead & 0xF0U) == 0xE0U) { return 3; }
    if ((lead & 0xF8U) == 0xF0U) { return 4; }
    return 1;
}

} // namespace

OutputSession::OutputSession(Setup setup)
    : setup_(std::move(setup)),
      committed_{DsmlParser(setup_.starts_in_reasoning, setup_.parse_tools, setup_.stream_calls)},
      control_ids_{setup_.markers.think_end} {
    for (const StopString& stop : setup_.stop_strings) {
        if (stop.text.empty()) {
            throw std::invalid_argument("deepseek stop strings must be non-empty");
        }
    }
    if (setup_.tool_limit && (setup_.tool_limit->inside == 0 || setup_.tool_limit->outside == 0)) {
        throw std::invalid_argument("deepseek tool call limits must be positive");
    }
    if (setup_.forced_name) { committed_.parser.begin_forced(*setup_.forced_name); }
}

OutputSession::OutputSession(OutputSession&&) noexcept            = default;
OutputSession& OutputSession::operator=(OutputSession&&) noexcept = default;

OutputPiece OutputSession::piece_for(TokenId token) const {
    OutputPiece piece;
    piece.dsml      = token == setup_.markers.dsml;
    piece.think_end = token == setup_.markers.think_end;
    const bool hidden = setup_.tokenizer->is_special(token) && !setup_.preserve_special &&
                        !piece.dsml && !piece.think_end;
    if (!hidden) { piece.bytes = std::string(setup_.tokenizer->token_bytes(token)); }
    return piece;
}

void OutputSession::absorb(Snap& snap, const ParserUpdate& update) {
    snap.content += update.content;
    snap.reasoning += update.reasoning;
    snap.deltas.insert(snap.deltas.end(), update.deltas.begin(), update.deltas.end());
}

bool OutputSession::is_stop(TokenId token) const noexcept {
    return std::find(setup_.stop_ids.begin(), setup_.stop_ids.end(), token) != setup_.stop_ids.end();
}

bool OutputSession::match_stop(Snap& snap) const {
    for (std::size_t index = 0; index < setup_.stop_strings.size(); ++index) {
        const StopString& stop = setup_.stop_strings[index];
        std::string& text = stop.channel == OutputChannel::Content ? snap.content : snap.reasoning;
        const auto at = text.find(stop.text);
        if (at == std::string::npos) { continue; }
        const std::size_t end = at + (stop.include_in_output ? stop.text.size() : 0);
        text.resize(end);
        snap.matched_stop = index;
        return true;
    }
    return false;
}

std::size_t OutputSession::stop_hold(std::string_view text, OutputChannel channel) const {
    std::size_t hold = 0;
    for (const StopString& stop : setup_.stop_strings) {
        if (stop.channel != channel || stop.text.size() < 2) { continue; }
        const std::size_t limit = std::min(text.size(), stop.text.size() - 1);
        for (std::size_t length = limit; length > 0; --length) {
            if (text.ends_with(stop.text.substr(0, length))) {
                hold = std::max(hold, length);
                break;
            }
        }
    }
    return hold;
}

std::string OutputSession::take_text(std::string& pending, std::size_t hold, bool final) {
    if (hold > pending.size()) { hold = pending.size(); }
    const std::size_t body = pending.size() - hold;
    std::size_t ready      = 0;
    while (ready < body) {
        const auto width = utf8_width(static_cast<unsigned char>(pending[ready]));
        if (ready + width > body) {
            if (!final) { break; }
        }
        ready += width == 0 ? 1 : width;
    }
    std::string out = pending.substr(0, ready);
    pending.erase(0, ready);
    return out;
}

void OutputSession::begin_preview() {
    if (preview_ready_) { throw std::logic_error("deepseek output preview is already staged"); }
    unwind_preview_ = true;
    staged_         = committed_;
    staged_.deltas.clear();
    staged_split_.reset();
    preview_ready_   = true;
    staged_terminal_ = false;
}

void OutputSession::accept_grammar(TokenId token) {
    if (setup_.grammar) { setup_.grammar->accept(token); }
}

void OutputSession::abort_preview() noexcept {
    if (!unwind_preview_) { return; }
    unwind_preview_ = false;
    if (setup_.grammar) { setup_.grammar->discard(); }
    preview_ready_ = false;
}

runtime::OutputDecision OutputSession::finish_preview(std::uint32_t accepted, FinishReason reason,
                                                      runtime::ContinuationAction action) {
    unwind_preview_ = false;
    runtime::OutputDecision decision;
    decision.accepted_tokens = accepted;
    decision.finish_reason   = reason;
    decision.continuation    = action;
    decision.prefix_execution_split_after = staged_split_;
    staged_terminal_                      = reason != FinishReason::None;
    return decision;
}

runtime::OutputDecision OutputSession::preview_model(std::span<const TokenId> tokens,
                                                     std::uint32_t total_budget_remaining,
                                                     FinishReason limit_reason) {
    if (tokens.empty() || total_budget_remaining == 0) {
        throw std::logic_error("deepseek output preview expects tokens inside the budget");
    }
    begin_preview();
    std::uint32_t accepted = 0;
    try {
    for (const TokenId token : tokens) {
        if (accepted == total_budget_remaining) { break; }
        if (setup_.thinking_budget && staged_.parser.in_reasoning() && !staged_.thinking_applied &&
            staged_.model_thinking >= *setup_.thinking_budget) {
            staged_.control_pending = true;
            return finish_preview(accepted, FinishReason::None,
                                  runtime::ContinuationAction::ApplyTargetControl);
        }
        const bool reasoning_before = staged_.parser.in_reasoning();
        const bool inside_before    = staged_.parser.inside_tool();
        if (is_stop(token)) {
            if (setup_.publish_stop) {
                staged_.content += setup_.tokenizer->token_bytes(token);
            }
            absorb(staged_, staged_.parser.finish());
            accept_grammar(token);
            ++accepted;
            return finish_preview(accepted, FinishReason::StopToken,
                                  runtime::ContinuationAction::Decode);
        }
        const OutputPiece piece = piece_for(token);
        absorb(staged_, staged_.parser.feed(piece));
        accept_grammar(token);
        ++accepted;
        if (reasoning_before) {
            ++staged_.reasoning_tokens;
            ++staged_.model_thinking;
        }
        if (piece.think_end && reasoning_before && !staged_.split_done) {
            staged_.split_done = true;
            staged_split_      = accepted;
        }
        if (match_stop(staged_)) {
            return finish_preview(accepted, FinishReason::StopString,
                                  runtime::ContinuationAction::Decode);
        }
        if (setup_.tool_limit) {
            const bool inside = inside_before || staged_.parser.inside_tool();
            ++(inside ? staged_.call_tokens : staged_.other_tokens);
            if (staged_.call_tokens == setup_.tool_limit->inside ||
                staged_.other_tokens == setup_.tool_limit->outside) {
                absorb(staged_, staged_.parser.finish());
                return finish_preview(accepted, FinishReason::OutputLimit,
                                      runtime::ContinuationAction::Decode);
            }
        }
        if (setup_.thinking_budget && staged_.parser.in_reasoning() &&
            staged_.model_thinking == *setup_.thinking_budget) {
            staged_.control_pending = true;
            return finish_preview(accepted, FinishReason::None,
                                  runtime::ContinuationAction::ApplyTargetControl);
        }
    }
    if (accepted == total_budget_remaining) {
        absorb(staged_, staged_.parser.finish());
        return finish_preview(accepted, limit_reason, runtime::ContinuationAction::Decode);
    }
    return finish_preview(accepted, FinishReason::None, runtime::ContinuationAction::Decode);
    } catch (...) {
        abort_preview();
        throw;
    }
}

std::uint32_t
OutputSession::model_token_budget_remaining(std::uint32_t total_budget_remaining) const noexcept {
    if (!setup_.thinking_budget || !committed_.parser.in_reasoning() || committed_.thinking_applied ||
        committed_.control_pending) {
        if (committed_.control_pending) { return 0; }
        return total_budget_remaining;
    }
    if (committed_.model_thinking >= *setup_.thinking_budget) { return 0; }
    return std::min(total_budget_remaining, *setup_.thinking_budget - committed_.model_thinking);
}

std::span<const TokenId> OutputSession::pending_control_tokens() const noexcept {
    if (!committed_.control_pending) { return {}; }
    return control_ids_;
}

runtime::OutputDecision OutputSession::preview_control(std::span<const TokenId> tokens,
                                                       std::uint32_t total_budget_remaining) {
    if (!committed_.control_pending) {
        throw std::logic_error("deepseek has no pending thinking control");
    }
    if (tokens.size() != control_ids_.size() || tokens.empty() || tokens[0] != control_ids_[0]) {
        throw std::invalid_argument("thinking control preview requires the think-end token");
    }
    if (tokens.size() > total_budget_remaining) {
        throw std::invalid_argument("thinking control span exceeds the remaining output budget");
    }
    begin_preview();
    try {
    const bool reasoning_before = staged_.parser.in_reasoning();
    absorb(staged_, staged_.parser.feed(piece_for(tokens[0])));
    accept_grammar(tokens[0]);
    if (reasoning_before && !staged_.split_done) {
        staged_.split_done = true;
        staged_split_      = 1;
    }
    staged_.control_pending = false;
    staged_.thinking_applied = true;
    staged_.injected         = static_cast<std::uint32_t>(tokens.size());
    return finish_preview(static_cast<std::uint32_t>(tokens.size()), FinishReason::None,
                          runtime::ContinuationAction::Decode);
    } catch (...) {
        abort_preview();
        throw;
    }
}

void OutputSession::validate_generation_capacity(std::uint32_t effective_output_tokens) const {
    if (!setup_.thinking_budget || !setup_.starts_in_reasoning) { return; }
    if (effective_output_tokens == 0) {
        throw RequestError(RequestErrorKind::ThinkingBudgetCapacityInsufficient,
                           "thinking budget needs room for the closing think token");
    }
}

runtime::OutputDecision OutputSession::preview_terminal(FinishReason reason) {
    begin_preview();
    absorb(staged_, staged_.parser.finish());
    return finish_preview(0, reason, runtime::ContinuationAction::Decode);
}

PublishedOutput OutputSession::commit_preview() {
    if (!preview_ready_) { throw std::logic_error("deepseek output preview is empty"); }
    const bool final = staged_terminal_;
    std::string reasoning = take_text(staged_.reasoning, stop_hold(staged_.reasoning, OutputChannel::Reasoning),
                                      final);
    std::string content = take_text(staged_.content, stop_hold(staged_.content, OutputChannel::Content), final);
    PublishedOutput published;
    if (!reasoning.empty()) {
        OutputDelta delta;
        delta.channel = OutputChannel::Reasoning;
        delta.text    = std::move(reasoning);
        published.push_back(std::move(delta));
    }
    if (!content.empty() || !staged_.deltas.empty()) {
        OutputDelta delta;
        delta.channel    = OutputChannel::Content;
        delta.text       = std::move(content);
        delta.tool_calls = std::move(staged_.deltas);
        published.push_back(std::move(delta));
    }
    reasoning_tokens_ = staged_.reasoning_tokens;
    committed_        = std::move(staged_);
    committed_.deltas.clear();
    preview_ready_ = false;
    if (setup_.grammar) { setup_.grammar->confirm(); }
    return published;
}

bool OutputSession::constrained() const noexcept { return setup_.grammar != nullptr; }

void OutputSession::observe_constraint(bool timings, double prepare_seconds) noexcept {
    if (setup_.grammar) { setup_.grammar->observe(timings, prepare_seconds); }
}

std::optional<ConstraintObservation> OutputSession::constraint_observation() const {
    if (!setup_.grammar) { return std::nullopt; }
    return setup_.grammar->observation();
}

std::uint32_t OutputSession::grammar_masks(std::span<const TokenId> drafts, std::span<std::uint32_t> words) {
    if (!setup_.grammar) { throw std::logic_error("grammar masks require a constrained session"); }
    // The program masks the model vocabulary, which is wider than the tokenizer's; ids past the
    // tokenizer stay forbidden.
    const std::size_t positions = drafts.size() + 1;
    const std::size_t grammar   = setup_.grammar->mask_words();
    if (words.size() % positions != 0 || words.size() / positions < grammar) {
        throw std::logic_error("deepseek grammar mask is narrower than the tokenizer");
    }
    const std::size_t stride = words.size() / positions;
    if (stride == grammar) { return setup_.grammar->masks(drafts, words); }
    std::vector<std::uint32_t> packed(positions * grammar);
    const std::uint32_t dead = setup_.grammar->masks(drafts, packed);
    for (std::size_t position = 0; position < positions; ++position) {
        auto row = words.subspan(position * stride, stride);
        std::copy_n(packed.begin() + static_cast<std::ptrdiff_t>(position * grammar), grammar, row.begin());
        std::fill(row.begin() + static_cast<std::ptrdiff_t>(grammar), row.end(), 0U);
    }
    return dead;
}

void OutputSession::constraint_uploaded(std::size_t bytes) noexcept {
    if (setup_.grammar) { setup_.grammar->uploaded(bytes); }
}

void OutputSession::discard_preview() noexcept {
    if (setup_.grammar && preview_ready_) { setup_.grammar->discard(); }
    preview_ready_  = false;
    unwind_preview_ = false;
}

std::vector<GeneratedToolCall> OutputSession::take_tool_calls() {
    return committed_.parser.take_calls();
}

ToolCallParseDiagnostics OutputSession::tool_call_parse_diagnostics() const {
    return committed_.parser.diagnostics();
}

ThinkingBudgetStats OutputSession::thinking_stats() const noexcept {
    ThinkingBudgetStats stats;
    stats.configured_budget     = setup_.thinking_budget;
    stats.model_thinking_tokens = committed_.model_thinking;
    stats.injected_tokens       = committed_.injected;
    stats.applied               = committed_.thinking_applied;
    return stats;
}

std::optional<std::string> OutputSession::matched_stop_string() const {
    if (!committed_.matched_stop) { return std::nullopt; }
    return setup_.stop_strings.at(*committed_.matched_stop).text;
}

} // namespace ninfer::models::deepseek_v41
