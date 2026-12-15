#pragma once

#include "ninfer/types.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::product {

[[nodiscard]] inline SpeculativeBackend parse_speculative_backend(std::string_view value) {
    // dspark is the DeepSeek draft head. It shares the MTP counters and the same options.
    if (value == "mtp" || value == "dspark") { return SpeculativeBackend::Mtp; }
    if (value == "dflash") { return SpeculativeBackend::DFlash; }
    if (value == "dflash2") { return SpeculativeBackend::DFlash2; }
    throw std::invalid_argument("invalid speculative backend: " + std::string(value));
}

[[nodiscard]] inline const char* speculative_backend_name(SpeculativeBackend backend) noexcept {
    switch (backend) {
    case SpeculativeBackend::None:
        return "none";
    case SpeculativeBackend::Mtp:
        return "mtp";
    case SpeculativeBackend::DFlash:
        return "dflash";
    case SpeculativeBackend::DFlash2:
        return "dflash2";
    }
    return "unknown";
}

// `--draft-tokens auto|N`. `auto` selects the per-round MTP draft count.
inline void parse_draft_tokens(std::string_view value, SpeculativeOptions& options) {
    if (value == "auto") {
        options.draft_tokens          = 0;
        options.adaptive_draft_tokens = true;
        return;
    }
    std::size_t used = 0;
    unsigned long parsed = 0;
    // stoul skips leading space and takes a sign; the flag takes digits only.
    if (value.empty() || value.front() < '0' || value.front() > '9') {
        throw std::invalid_argument("invalid --draft-tokens value: " + std::string(value));
    }
    try {
        parsed = std::stoul(std::string(value), &used);
    } catch (const std::exception&) {
        throw std::invalid_argument("invalid --draft-tokens value: " + std::string(value));
    }
    if (used != value.size() || parsed == 0 || parsed > 15) {
        throw std::invalid_argument("invalid --draft-tokens value: " + std::string(value));
    }
    options.draft_tokens          = static_cast<std::uint32_t>(parsed);
    options.adaptive_draft_tokens = false;
}

// `--draft-confidence TH`: confidence-sized MTP windows for a lone lane; 0 disables them.
// A/B against the statistics window: +3.8% pooled decode, no workload slower.
inline constexpr float kDefaultDraftConfidence = 0.25F;

inline void parse_draft_confidence(std::string_view value, SpeculativeOptions& options) {
    std::size_t used = 0;
    float parsed     = 0.0F;
    if (value.empty() || ((value.front() < '0' || value.front() > '9') && value.front() != '.')) {
        throw std::invalid_argument("invalid --draft-confidence value: " + std::string(value));
    }
    try {
        parsed = std::stof(std::string(value), &used);
    } catch (const std::exception&) {
        throw std::invalid_argument("invalid --draft-confidence value: " + std::string(value));
    }
    if (used != value.size() || parsed < 0.0F || parsed >= 1.0F) {
        throw std::invalid_argument("--draft-confidence must be 0 or in (0,1)");
    }
    options.draft_confidence = parsed;
}

// --draft-window N must be at least the default adaptive cap.
inline constexpr std::uint32_t kDraftWindowMinimum = kDefaultAdaptiveMtpDraftWindow;
inline constexpr std::uint32_t kDraftWindowMaximum            = 15;

// `--draft-window N`: widest adaptive MTP window a lone round may verify.
inline void parse_draft_window(std::string_view value, SpeculativeOptions& options) {
    std::size_t used     = 0;
    unsigned long parsed = 0;
    if (value.empty() || value.front() < '0' || value.front() > '9') {
        throw std::invalid_argument("invalid --draft-window value: " + std::string(value));
    }
    try {
        parsed = std::stoul(std::string(value), &used);
    } catch (const std::exception&) {
        throw std::invalid_argument("invalid --draft-window value: " + std::string(value));
    }
    if (used != value.size() || parsed < kDraftWindowMinimum || parsed > kDraftWindowMaximum) {
        throw std::invalid_argument("--draft-window must be in [7,15]");
    }
    options.draft_window = static_cast<std::uint32_t>(parsed);
}

// The largest draft count a configuration can use in one round.
[[nodiscard]] inline std::uint32_t maximum_draft_tokens(const SpeculativeOptions& options) {
    if (!options.adaptive_draft_tokens) { return options.draft_tokens; }
    return options.draft_window != 0 ? options.draft_window : kDefaultAdaptiveMtpDraftWindow;
}

// MTP without an explicit draft count uses the adaptive draft count.
inline void apply_speculative_cli_defaults(SpeculativeOptions& options) {
    if (options.backend == SpeculativeBackend::Mtp && options.draft_tokens == 0) {
        options.adaptive_draft_tokens = true;
    }
    if (options.draft_confidence < 0.0F && options.backend == SpeculativeBackend::Mtp &&
        options.adaptive_draft_tokens) {
        options.draft_confidence = kDefaultDraftConfidence;
    }
}

inline void validate_speculative_cli_options(const SpeculativeOptions& options) {
    if (options.draft_confidence > 0.0F && options.backend != SpeculativeBackend::Mtp) {
        throw std::invalid_argument("--draft-confidence requires --spec mtp|dspark");
    }
    if (options.draft_window != 0 &&
        (options.backend != SpeculativeBackend::Mtp || !options.adaptive_draft_tokens ||
         options.draft_confidence <= 0.0F || options.draft_window < kDraftWindowMinimum ||
         options.draft_window > kDraftWindowMaximum)) {
        throw std::invalid_argument(
            "--draft-window requires --spec mtp --draft-tokens auto with --draft-confidence above 0, and N in 7..15");
    }
    switch (options.backend) {
    case SpeculativeBackend::None:
        if (options.draft_tokens != 0 || options.adaptive_draft_tokens ||
            options.proposal_head != ProposalHead::Full) {
            throw std::invalid_argument(
                "--draft-tokens and --lm-head-draft require --spec mtp|dflash|dflash2");
        }
        return;
    case SpeculativeBackend::Mtp:
        if (options.adaptive_draft_tokens ? options.draft_tokens != 0
                                          : options.draft_tokens == 0 || options.draft_tokens > 15) {
            throw std::invalid_argument("--spec mtp requires --draft-tokens auto or 1..15");
        }
        return;
    case SpeculativeBackend::DFlash:
        if (options.adaptive_draft_tokens || options.draft_tokens == 0 ||
            options.draft_tokens > 15) {
            throw std::invalid_argument("--spec dflash requires --draft-tokens in [1,15]");
        }
        return;
    case SpeculativeBackend::DFlash2:
        if (options.adaptive_draft_tokens || options.draft_tokens == 0 ||
            options.draft_tokens > 15) {
            throw std::invalid_argument("--spec dflash2 requires --draft-tokens in [1,15]");
        }
        return;
    }
    throw std::invalid_argument("invalid speculative backend");
}

} // namespace ninfer::product
