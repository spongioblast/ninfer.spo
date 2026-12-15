#pragma once

#include "models/deepseek_v41/frontend/images.h"
#include "models/deepseek_v41/frontend/output_session.h"
#include "models/deepseek_v41/frontend/prompt.h"
#include "ninfer/types/capabilities.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::deepseek_v41 {

// Artifact text the converter must supply. Rendering does not read a chat template: the prompt
// encoder is the C++ port of encoding.py. Special token ids come from the tokenizer spellings.
struct FrontendResources {
    std::string tokenizer_json;
    std::string generation_config_json;
    std::string config_json;
    std::uint32_t max_context = 1'048'576;
};

class PreparedPrompt {
public:
    PreparedPrompt() noexcept = default;
    PreparedPrompt(PreparedPrompt&&) noexcept = default;
    PreparedPrompt& operator=(PreparedPrompt&&) noexcept = default;
    PreparedPrompt(const PreparedPrompt&)            = delete;
    PreparedPrompt& operator=(const PreparedPrompt&) = delete;

    [[nodiscard]] PromptSummary summary() const noexcept { return summary_; }
    [[nodiscard]] PromptPreparationStats preparation_stats() const noexcept { return stats_; }
    [[nodiscard]] explicit operator bool() const noexcept { return !tokens_.empty(); }
    [[nodiscard]] const std::vector<TokenId>& tokens() const noexcept { return tokens_; }
    // Parallel to tokens(). Text is -1. Image spans use the official kinds (Start 0, Image 1,
    // NewLine 2, End 3).
    [[nodiscard]] const std::vector<std::int32_t>& token_types() const noexcept { return token_types_; }
    // One entry per image, in prompt order. `token_index` is the first token of that span.
    [[nodiscard]] const std::vector<ImagePlaceholder>& images() const noexcept { return images_; }
    [[nodiscard]] const std::vector<VisionImage>& vision_images() const noexcept { return vision_images_; }
    // Token frontier where a later turn may rewrite the assistant tail. Empty when the rendered
    // byte is not a token boundary.
    [[nodiscard]] const std::optional<std::uint32_t>& rewrite_frontier() const noexcept {
        return rewrite_frontier_;
    }
    [[nodiscard]] const std::vector<std::uint32_t>& rewrite_execution_frontiers() const noexcept {
        return execution_frontiers_;
    }

private:
    std::vector<TokenId> tokens_;
    std::vector<std::int32_t> token_types_;
    PromptSummary summary_;
    PromptPreparationStats stats_;
    std::vector<ImagePlaceholder> images_;
    std::vector<VisionImage> vision_images_;
    std::optional<std::uint32_t> rewrite_frontier_;
    std::vector<std::uint32_t> execution_frontiers_;
    std::optional<std::string> forced_name_;
    bool forced_region_ = false;
    bool parse_tools_   = true;
    std::vector<std::string> tool_jsons_;

    friend class Frontend;
};

class Frontend {
public:
    explicit Frontend(FrontendResources resources);
    Frontend(Frontend&&) noexcept;
    Frontend& operator=(Frontend&&) noexcept;
    ~Frontend();
    Frontend(const Frontend&)            = delete;
    Frontend& operator=(const Frontend&) = delete;

    [[nodiscard]] PreparedPrompt prepare(PromptInput input, const PreparationControl& control) const;
    [[nodiscard]] std::uint32_t count_tokens(PromptInput input,
                                             const PreparationControl& control) const;
    [[nodiscard]] PreparedPrompt prepare_tokens(std::vector<TokenId> token_ids,
                                                bool allow_prefix_identity) const;
    [[nodiscard]] std::vector<TokenId> tokenize_text(std::string_view text) const;
    [[nodiscard]] std::string render(const PromptInput& input) const;
    [[nodiscard]] MediaCacheSummary media_cache_summary() const;
    [[nodiscard]] const ModelSamplingDefaults& sampling_defaults() const noexcept;
    [[nodiscard]] const StopPolicy& default_stop_policy() const noexcept;
    // Streaming DSML calls, separate tool-call token limits, and a rewrite tail.
    [[nodiscard]] static constexpr ModelCapabilities capabilities() noexcept {
        return {.family               = "deepseek_v41",
                .keep_awake           = true,
                .stream_tool_calls    = true,
                .tool_call_max_tokens = true,
                .rewrite_tail         = true,
                .vision               = false,
                .reasoning_effort     = true};
    }
    [[nodiscard]] OutputSession
    make_output_session(const PreparedPrompt& prompt, const StopPolicy& caller_stop,
                        const OutputOptions& output, const ThinkingControlOptions& thinking,
                        const std::optional<OutputConstraint>& constraint,
                        const ToolChoice& tool_choice) const;
    // Appends the DSML opener for a required tool choice and records where generation resumes.
    void apply_tool_choice(PreparedPrompt& prompt, const ToolChoice& tool_choice) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::models::deepseek_v41
