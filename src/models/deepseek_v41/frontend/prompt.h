#pragma once

#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::deepseek_v41 {

// One image placeholder in prompt order. `token_index` is the first token of the expanded span.
struct ImagePlaceholder {
    std::uint32_t token_index = 0;
    std::string locator;
};

// Text from the DeepSeek-V4.1 prompt encoder. The body matches encoding.py. OpenAI effort names
// and the thinking switches from chat_template.jinja are accepted and drawn with that body.
// Where both accept an input and the effort line would differ, encoding.py wins.
struct RenderedPrompt {
    std::string text;
    std::vector<ImagePlaceholder> images;
    std::optional<std::size_t> rewrite_byte;
    std::vector<std::size_t> execution_bytes;
    bool starts_in_reasoning = false;
};

[[nodiscard]] RenderedPrompt render_prompt(const PromptInput& input);

// One official encoding case (object or bare message list). `default_thinking_mode` is used
// when the case does not set thinking_mode, matching test_encoding.py ("chat").
[[nodiscard]] RenderedPrompt render_official_case(std::string_view case_json,
                                                   std::string_view default_thinking_mode);

// One element of the ninfer chat-case list (thinking bool, optional preserve_thinking).
[[nodiscard]] RenderedPrompt render_chat_case(std::string_view case_json);

// One chat_template.jinja case: messages, optional tools, and the template's thinking and effort
// fields. `add_generation_prompt` defaults to false, matching the template.
[[nodiscard]] RenderedPrompt render_template_case(std::string_view case_json);

} // namespace ninfer::models::deepseek_v41
