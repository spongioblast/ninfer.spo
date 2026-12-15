#pragma once

#include "models/deepseek_v41/frontend/prompt.h"

#include <nlohmann/json.hpp>

#include <vector>

namespace ninfer::models::deepseek_v41::detail {

struct Settings {
    bool thinking              = true;
    bool drop_thinking         = true;
    bool add_bos               = true;
    bool add_generation_prompt = true;
    int effort                 = 75;
};

using Json = nlohmann::ordered_json;

[[nodiscard]] RenderedPrompt render_messages(std::vector<Json> messages, Settings settings);
void attach_tools(std::vector<Json>& messages, const Json& tools);
[[nodiscard]] std::vector<Json> message_list(Json messages);
[[nodiscard]] int effort_budget(const Json& value);

} // namespace ninfer::models::deepseek_v41::detail
