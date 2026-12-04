#pragma once

#include "models/gemma4/frontend/output_session.h"
#include "models/gemma4/frontend/prompt.h"
#include "ninfer/types/capabilities.h"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::gemma4 {

class Frontend {
public:
    // Prompts longer than max_context tokens (after image expansion) are rejected.
    Frontend(std::string tokenizer_json, std::string chat_template, std::uint32_t max_context);
    Frontend(Frontend&&) noexcept;
    Frontend& operator=(Frontend&&) noexcept;
    ~Frontend();
    Frontend(const Frontend&) = delete;
    Frontend& operator=(const Frontend&) = delete;

    [[nodiscard]] PreparedPrompt prepare(PromptInput input, const PreparationControl& control) const;
    [[nodiscard]] std::uint32_t count_tokens(PromptInput input,
                                             const PreparationControl& control) const;
    [[nodiscard]] PreparedPrompt prepare_tokens(std::vector<TokenId> token_ids,
                                                bool allow_prefix_identity) const;
    [[nodiscard]] std::vector<TokenId> tokenize_text(std::string_view text) const;
    // The chat template output for input, before tokenization.
    [[nodiscard]] std::string render(const PromptInput& input) const;
    [[nodiscard]] MediaCacheSummary media_cache_summary() const noexcept { return {}; }
    [[nodiscard]] ModelSamplingDefaults sampling_defaults() const noexcept;
    // keep_awake_burst and the tool-call token limit. Streamed tool calls and rewrite tail are not read.
    [[nodiscard]] static constexpr ModelCapabilities capabilities() noexcept {
        return {.family = "gemma4", .keep_awake = true, .tool_call_max_tokens = true};
    }
    [[nodiscard]] OutputSession make_output_session(const PreparedPrompt& prompt,
                                                    const StopPolicy& caller_stop,
                                                    const OutputOptions& output,
                                                    const ThinkingControlOptions& thinking,
                                                    const std::optional<OutputConstraint>& constraint,
                                                    const ToolChoice& tool_choice) const;
    // A required tool choice ends the prompt with `<|tool_call>call:` plus the name when it
    // allows one tool; the output session then starts inside that call.
    static void apply_tool_choice(PreparedPrompt& prompt, const ToolChoice& tool_choice);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::models::gemma4
