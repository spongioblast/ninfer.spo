#pragma once

// Spellings of DeepSeek-V4.1 special tokens. U+FF5C is EF BD 9C and U+2581 is E2 96 81.
// A hex escape consumes every following hex digit, so each byte is its own literal.

#include <string_view>

namespace ninfer::models::deepseek_v41 {

inline constexpr std::string_view kBos =
    "<" "\xef" "\xbd" "\x9c" "begin" "\xe2" "\x96" "\x81" "of" "\xe2" "\x96" "\x81"
    "sentence" "\xef" "\xbd" "\x9c" ">";
inline constexpr std::string_view kEos =
    "<" "\xef" "\xbd" "\x9c" "end" "\xe2" "\x96" "\x81" "of" "\xe2" "\x96" "\x81"
    "sentence" "\xef" "\xbd" "\x9c" ">";
inline constexpr std::string_view kPad =
    "<" "\xef" "\xbd" "\x9c" "\xe2" "\x96" "\x81" "pad" "\xe2" "\x96" "\x81" "\xef" "\xbd" "\x9c" ">";
inline constexpr std::string_view kSystem = "<" "\xef" "\xbd" "\x9c" "System" "\xef" "\xbd" "\x9c" ">";
inline constexpr std::string_view kUser = "<" "\xef" "\xbd" "\x9c" "User" "\xef" "\xbd" "\x9c" ">";
inline constexpr std::string_view kAssistant =
    "<" "\xef" "\xbd" "\x9c" "Assistant" "\xef" "\xbd" "\x9c" ">";
inline constexpr std::string_view kLatestReminder =
    "<" "\xef" "\xbd" "\x9c" "latest_reminder" "\xef" "\xbd" "\x9c" ">";
inline constexpr std::string_view kThinkStart = "<think>";
inline constexpr std::string_view kThinkEnd = "</think>";
inline constexpr std::string_view kDsml = "\xef" "\xbd" "\x9c" "DSML" "\xef" "\xbd" "\x9c";
inline constexpr std::string_view kImage =
    "<" "\xef" "\xbd" "\x9c" "deepseek_image" "\xef" "\xbd" "\x9c" ">";
inline constexpr std::string_view kAction = "<" "\xef" "\xbd" "\x9c" "action" "\xef" "\xbd" "\x9c" ">";
inline constexpr std::string_view kQuery = "<" "\xef" "\xbd" "\x9c" "query" "\xef" "\xbd" "\x9c" ">";
inline constexpr std::string_view kAuthority =
    "<" "\xef" "\xbd" "\x9c" "authority" "\xef" "\xbd" "\x9c" ">";
inline constexpr std::string_view kDomain = "<" "\xef" "\xbd" "\x9c" "domain" "\xef" "\xbd" "\x9c" ">";
inline constexpr std::string_view kTitle = "<" "\xef" "\xbd" "\x9c" "title" "\xef" "\xbd" "\x9c" ">";
inline constexpr std::string_view kReadUrl =
    "<" "\xef" "\xbd" "\x9c" "read_url" "\xef" "\xbd" "\x9c" ">";

inline constexpr std::string_view kReasoningEffortPrefix = "Reasoning Effort: ";
inline constexpr std::string_view kReasoningEffortSuffix =
    " (range 1-100, the higher the value, the more thorough the reasoning)\n\n";

} // namespace ninfer::models::deepseek_v41
