#include "models/deepseek_v41/frontend/prompt_internal.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace ninfer::models::deepseek_v41 {
namespace {

using detail::Json;
using detail::Settings;

[[noreturn]] void conflict(const char* field) {
    throw std::invalid_argument(std::string("chat_template_kwargs conflicts with ") + field);
}

int effort_from_name(ReasoningEffort effort) {
    switch (effort) {
    case ReasoningEffort::Low:
    case ReasoningEffort::Minimal:
        return 50;
    case ReasoningEffort::Max:
        return 100;
    case ReasoningEffort::None:
    case ReasoningEffort::Medium:
    case ReasoningEffort::High:
    case ReasoningEffort::XHigh:
        return 75;
    }
    return 75;
}

bool effort_is_none(const Json& value) { return value.is_string() && value.get<std::string>() == "none"; }

void require_bool(const Json& value, const char* field) {
    if (!value.is_boolean()) { throw std::invalid_argument(std::string(field) + " must be a boolean"); }
}

void require_mode(const Json& value) {
    if (!value.is_string()) { throw std::invalid_argument("invalid thinking_mode"); }
    const auto mode = value.get<std::string>();
    if (mode != "thinking" && mode != "chat") { throw std::invalid_argument("invalid thinking_mode"); }
}

Json kwargs_object(std::string_view text) {
    if (text.empty()) { return Json::object(); }
    Json extra = Json::parse(text);
    if (!extra.is_object()) { throw std::invalid_argument("chat_template_kwargs must be an object"); }
    return extra;
}

void reject_reserved(const Json& extra) {
    for (const char* key : {"messages", "tools", "add_generation_prompt", "continue_final_message",
                            "bos_token", "eos_token"}) {
        if (extra.contains(key)) {
            throw std::invalid_argument(std::string("chat_template_kwargs cannot set ") + key);
        }
    }
}

// Template priority: thinking_mode, then thinking, then enable_thinking, else "none" is chat.
// Effort names follow the template map. An explicit thinking switch keeps thinking on for "none".
Settings resolve_settings(const Json& fields, const PromptOptions* typed, bool generation) {
    Settings settings;
    settings.add_generation_prompt = generation;
    if (!generation && fields.contains("add_generation_prompt") && !fields["add_generation_prompt"].is_null()) {
        require_bool(fields["add_generation_prompt"], "add_generation_prompt");
        settings.add_generation_prompt = fields["add_generation_prompt"].get<bool>();
    }

    const bool has_mode = fields.contains("thinking_mode") && !fields["thinking_mode"].is_null();
    const bool has_thinking = fields.contains("thinking") && !fields["thinking"].is_null();
    const bool has_enable = fields.contains("enable_thinking") && !fields["enable_thinking"].is_null();
    if (has_mode) { require_mode(fields["thinking_mode"]); }
    if (has_thinking) { require_bool(fields["thinking"], "thinking"); }
    if (has_enable) { require_bool(fields["enable_thinking"], "enable_thinking"); }

    std::optional<bool> enable;
    if (typed && typed->enable_thinking) { enable = *typed->enable_thinking; }
    if (has_enable) {
        const bool value = fields["enable_thinking"].get<bool>();
        if (enable && *enable != value) { conflict("enable_thinking"); }
        enable = value;
    }
    if (has_mode && enable && (*enable != (fields["thinking_mode"] == "thinking"))) {
        conflict("enable_thinking");
    }
    if (has_thinking && enable && (*enable != fields["thinking"].get<bool>())) { conflict("thinking"); }

    if (has_mode) {
        settings.thinking = fields["thinking_mode"] == "thinking";
    } else if (has_thinking) {
        settings.thinking = fields["thinking"].get<bool>();
    } else if (enable) {
        settings.thinking = *enable;
    } else if (typed && typed->reasoning_effort == ReasoningEffort::None) {
        settings.thinking = false;
    } else if (fields.contains("reasoning_effort") && effort_is_none(fields["reasoning_effort"])) {
        settings.thinking = false;
    }

    const bool has_effort = fields.contains("reasoning_effort") && !fields["reasoning_effort"].is_null();
    if (typed && typed->reasoning_effort && has_effort) {
        const int typed_budget = effort_from_name(*typed->reasoning_effort);
        const int kwargs_budget = detail::effort_budget(fields["reasoning_effort"]);
        const bool typed_none   = *typed->reasoning_effort == ReasoningEffort::None;
        if (typed_budget != kwargs_budget || typed_none != effort_is_none(fields["reasoning_effort"])) {
            conflict("reasoning_effort");
        }
        settings.effort = typed_budget;
    } else if (typed && typed->reasoning_effort) {
        settings.effort = effort_from_name(*typed->reasoning_effort);
    } else if (has_effort) {
        settings.effort = detail::effort_budget(fields["reasoning_effort"]);
    }

    std::optional<bool> drop;
    if (fields.contains("drop_thinking") && !fields["drop_thinking"].is_null()) {
        require_bool(fields["drop_thinking"], "drop_thinking");
        drop = fields["drop_thinking"].get<bool>();
    }
    if (typed && typed->preserve_thinking) {
        const bool from_preserve = !*typed->preserve_thinking;
        if (drop && *drop != from_preserve) { conflict("preserve_thinking"); }
        drop = from_preserve;
    }
    if (fields.contains("preserve_thinking") && !fields["preserve_thinking"].is_null()) {
        require_bool(fields["preserve_thinking"], "preserve_thinking");
        const bool from_preserve = !fields["preserve_thinking"].get<bool>();
        if (drop && *drop != from_preserve) { conflict("preserve_thinking"); }
        drop = from_preserve;
    }
    if (drop) { settings.drop_thinking = *drop; }
    return settings;
}

void attach_template_tools(std::vector<Json>& messages, const Json& tools) {
    if (!tools.is_array() || tools.empty()) { return; }
    if (!messages.empty() && messages.front().value("role", std::string{}) == "system") {
        if (!messages.front().contains("tools") || messages.front()["tools"].is_null()) {
            messages.front()["tools"] = tools;
        }
        return;
    }
    Json system         = Json::object();
    system["role"]      = "system";
    system["content"]   = "";
    system["tools"]     = tools;
    messages.insert(messages.begin(), std::move(system));
}

Json chat_message_json(const ChatMessage& message) {
    Json item = Json::object();
    switch (message.role) {
    case ChatRole::System:
    case ChatRole::Developer:
        item["role"] = "system";
        break;
    case ChatRole::User:
        item["role"] = "user";
        break;
    case ChatRole::Assistant:
        item["role"] = "assistant";
        break;
    case ChatRole::Tool:
        item["role"] = "tool";
        item["tool_call_id"] = message.tool_call_id;
        break;
    }
    const bool several =
        message.parts.size() > 1 ||
        std::any_of(message.parts.begin(), message.parts.end(), [](const MessagePart& part) {
            return part.kind == MessagePartKind::Media;
        });
    if (several) {
        Json blocks = Json::array();
        for (const MessagePart& part : message.parts) {
            if (part.kind == MessagePartKind::Media) {
                const std::string url = part.media.source_name.empty() ? "image" : part.media.source_name;
                blocks.push_back(Json{{"type", "image_url"}, {"image_url", Json{{"url", url}}}});
            } else {
                blocks.push_back(Json{{"type", "text"}, {"text", part.text}});
            }
        }
        item["content"] = std::move(blocks);
    } else if (message.parts.size() == 1 && message.parts[0].kind == MessagePartKind::Text) {
        item["content"] = message.parts[0].text;
    } else {
        item["content"] = "";
    }
    if (!message.reasoning_content.empty()) { item["reasoning_content"] = message.reasoning_content; }
    if (!message.tool_calls.empty()) {
        Json calls = Json::array();
        for (const ToolCall& call : message.tool_calls) {
            Json function          = Json::object();
            function["name"]       = call.name;
            function["arguments"]  = call.arguments_json;
            Json wrapped           = Json::object();
            wrapped["type"]        = "function";
            wrapped["id"]          = call.id;
            wrapped["function"]    = std::move(function);
            calls.push_back(std::move(wrapped));
        }
        item["tool_calls"] = std::move(calls);
    }
    return item;
}

} // namespace

RenderedPrompt render_prompt(const PromptInput& input) {
    Json extra = kwargs_object(input.options.chat_template_kwargs_json);
    reject_reserved(extra);
    Settings settings = resolve_settings(extra, &input.options, true);
    std::vector<Json> messages;
    messages.reserve(input.messages.size());
    for (const ChatMessage& message : input.messages) { messages.push_back(chat_message_json(message)); }
    if (input.options.continuation == PromptContinuationMode::ContinueFinalAssistant && !messages.empty() &&
        messages.back().value("role", std::string{}) == "assistant") {
        messages.back()["wo_eos"] = true;
    }
    if (!input.options.tool_jsons.empty()) {
        Json tools = Json::array();
        for (const std::string& tool : input.options.tool_jsons) { tools.push_back(Json::parse(tool)); }
        attach_template_tools(messages, tools);
    }
    return detail::render_messages(std::move(messages), settings);
}

RenderedPrompt render_template_case(std::string_view case_json) {
    Json root = Json::parse(case_json);
    if (!root.is_object()) { throw std::invalid_argument("template case must be an object"); }
    auto messages = detail::message_list(root.at("messages"));
    if (root.contains("tools")) { attach_template_tools(messages, root["tools"]); }
    return detail::render_messages(std::move(messages), resolve_settings(root, nullptr, false));
}

} // namespace ninfer::models::deepseek_v41
