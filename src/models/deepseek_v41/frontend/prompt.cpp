#include "models/deepseek_v41/frontend/prompt.h"
#include "models/deepseek_v41/frontend/prompt_internal.h"

#include "models/deepseek_v41/frontend/tokens.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::deepseek_v41 {
namespace {

using Json = nlohmann::ordered_json;

using Settings = detail::Settings;

std::string dump_json(const Json& value) {
    if (value.is_array()) {
        std::string out = "[";
        bool first      = true;
        for (const auto& item : value) {
            if (!first) { out += ", "; }
            first = false;
            out += dump_json(item);
        }
        return out + "]";
    }
    if (value.is_object()) {
        std::string out = "{";
        bool first      = true;
        for (auto it = value.begin(); it != value.end(); ++it) {
            if (!first) { out += ", "; }
            first = false;
            out += Json(it.key()).dump();
            out += ": ";
            out += dump_json(it.value());
        }
        return out + "}";
    }
    return value.dump();
}

std::string text_field(const Json& message, const char* key) {
    if (!message.contains(key) || message.at(key).is_null()) { return {}; }
    if (message.at(key).is_string()) { return message.at(key).get<std::string>(); }
    return {};
}

[[noreturn]] void bad_effort(const std::string& shown) {
    throw std::invalid_argument("invalid reasoning effort: " + shown);
}

int effort_budget_value(const Json& value) {
    if (value.is_number_integer()) {
        const int budget = value.get<int>();
        if (budget < 1 || budget > 100) { bad_effort(std::to_string(budget)); }
        return budget;
    }
    if (!value.is_string()) { bad_effort(value.dump()); }
    const auto name = value.get<std::string>();
    if (name == "minimal" || name == "low") { return 50; }
    if (name == "none" || name == "medium" || name == "high" || name == "xhigh") { return 75; }
    if (name == "max") { return 100; }
    bad_effort(name);
}

std::optional<std::string> namespace_name(const Json& value) {
    if (value.is_null()) { return std::nullopt; }
    if (value.is_string()) { return value.get<std::string>(); }
    if (value.is_object() && value.contains("name") && value["name"].is_string()) {
        return value["name"].get<std::string>();
    }
    return std::nullopt;
}

std::pair<std::optional<std::string>, std::string>
split_name(std::string name, std::optional<std::string> space) {
    const auto mark = name.find("::");
    if (mark != std::string::npos) {
        const std::string prefix = name.substr(0, mark);
        name                      = name.substr(mark + 2);
        if (space && *space != prefix) {
            throw std::invalid_argument("conflicting tool namespaces");
        }
        space = prefix;
    }
    if (name.find("::") != std::string::npos) {
        throw std::invalid_argument("tool name must not contain '::'");
    }
    if (space && space->find("::") != std::string::npos) {
        throw std::invalid_argument("tool namespace must not contain '::'");
    }
    return {std::move(space), std::move(name)};
}

std::string qualified_name(const Json& tool) {
    std::optional<std::string> space;
    if (tool.contains("namespace")) { space = namespace_name(tool["namespace"]); }
    const auto name = tool.at("name").get<std::string>();
    const auto [resolved, bare] = split_name(name, space);
    if (!resolved) { return bare; }
    return *resolved + "::" + bare;
}

Json function_for_schema(Json tool) {
    Json function = tool.at("function");
    if (tool.contains("namespace") && !tool["namespace"].is_null()) {
        function["namespace"] = tool["namespace"];
    }
    function["name"] = qualified_name(function);
    Json space       = nullptr;
    if (function.contains("namespace")) {
        space = function["namespace"];
        function.erase("namespace");
    }
    if (space.is_object() && space.contains("description") && space["description"].is_string()) {
        const auto extra = space["description"].get<std::string>();
        const auto body  = function.contains("description") && function["description"].is_string()
                               ? function["description"].get<std::string>()
                               : std::string{};
        function["description"] = extra + "\n" + body;
    }
    return function;
}

std::string render_tools(const Json& tools) {
    std::string schemas;
    for (std::size_t index = 0; index < tools.size(); ++index) {
        if (index != 0) { schemas.push_back('\n'); }
        schemas += dump_json(function_for_schema(tools[index]));
    }
    const std::string dsml(kDsml);
    std::string out = "## Tools\n\nYou have access to a set of tools to help answer the user's "
                      "question. You can invoke tools by writing a \"<";
    out += dsml;
    out += " calls>\" block like the following:\n\n<";
    out += dsml;
    out += " calls>\n<";
    out += dsml;
    out += " invoke name=\"$TOOL_NAME\">\n<";
    out += dsml;
    out += " parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</";
    out += dsml;
    out += " parameter>\n...\n</";
    out += dsml;
    out += " invoke>\n<";
    out += dsml;
    out += " invoke name=\"$TOOL_NAME2\">\n...\n</";
    out += dsml;
    out += " invoke>\n</";
    out += dsml;
    out += " calls>\n\nString parameters should be specified as is and set `string=\"true\"`. For "
           "all other types (numbers, booleans, arrays, objects), pass the value in JSON format "
           "and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by ";
    out += kThinkStart;
    out += "), you MUST output your complete reasoning inside ";
    out += kThinkStart;
    out += "...";
    out += kThinkEnd;
    out += " BEFORE any tool calls or final response.\n\nOtherwise, output directly after ";
    out += kThinkEnd;
    out += " with tool calls or final response.\n\n### Available Tool Schemas\n\n";
    out += schemas;
    out += "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to "
           "invoke tool calls.\n";
    return out;
}

Json parse_arguments(Json arguments) {
    if (arguments.is_object()) { return arguments; }
    for (int attempt = 0; attempt < 2 && arguments.is_string(); ++attempt) {
        try {
            arguments = Json::parse(arguments.get<std::string>());
        } catch (const Json::exception&) { break; }
    }
    if (arguments.is_object()) { return arguments; }
    Json wrapped  = Json::object();
    wrapped["arguments"] = arguments;
    return wrapped;
}

std::string encode_parameters(const Json& call) {
    Json arguments = call.at("arguments");
    arguments      = parse_arguments(std::move(arguments));
    std::string body;
    bool first = true;
    for (auto it = arguments.begin(); it != arguments.end(); ++it) {
        if (!first) { body.push_back('\n'); }
        first = false;
        body += '<';
        body += kDsml;
        body += " parameter name=\"";
        body += it.key();
        body += "\" string=\"";
        body += it.value().is_string() ? "true" : "false";
        body += "\">";
        body += it.value().is_string() ? it.value().get<std::string>() : dump_json(it.value());
        body += "</";
        body += kDsml;
        body += " parameter>";
    }
    return body;
}

std::string encode_calls(const Json& calls) {
    std::string invokes;
    for (std::size_t index = 0; index < calls.size(); ++index) {
        if (index != 0) { invokes.push_back('\n'); }
        const Json& call = calls[index];
        Json named       = call.contains("function") ? call["function"] : call;
        if (call.contains("namespace") && !named.contains("namespace")) {
            named["namespace"] = call["namespace"];
        }
        invokes += '<';
        invokes += kDsml;
        invokes += " invoke name=\"";
        invokes += qualified_name(named);
        invokes += "\">\n";
        invokes += encode_parameters(named);
        invokes += "\n</";
        invokes += kDsml;
        invokes += " invoke>";
    }
    std::string block = "\n\n<";
    block += kDsml;
    block += " calls>\n";
    block += invokes;
    block += "\n</";
    block += kDsml;
    block += " calls>";
    return block;
}

bool is_image_block(const Json& block) {
    if (!block.is_object() || !block.contains("type")) { return false; }
    const auto type = block["type"].get<std::string>();
    return type == "image" || type == "image_url";
}

std::string image_locator(const Json& block) {
    if (block.value("type", std::string{}) == "image_url") {
        const Json& url = block.at("image_url");
        if (url.is_string()) { return url.get<std::string>(); }
        return url.value("url", std::string{});
    }
    for (const char* key : {"source", "url", "data"}) {
        if (block.contains(key) && !block[key].is_null()) {
            if (block[key].is_string()) { return block[key].get<std::string>(); }
            return block[key].dump();
        }
    }
    throw std::invalid_argument("image block does not contain a valid source");
}

std::string task_token(std::string_view task) {
    if (task == "action") { return std::string(kAction); }
    if (task == "query") { return std::string(kQuery); }
    if (task == "authority") { return std::string(kAuthority); }
    if (task == "domain") { return std::string(kDomain); }
    if (task == "title") { return std::string(kTitle); }
    if (task == "read_url") { return std::string(kReadUrl); }
    throw std::invalid_argument("invalid task");
}

void adopt_thinking_alias(Json& message) {
    if (!message.contains("thinking") || message["thinking"].is_null()) { return; }
    if (!message["thinking"].is_string()) {
        throw std::invalid_argument("thinking must be a string");
    }
    const bool missing = !message.contains("reasoning_content") || message["reasoning_content"].is_null();
    if (missing) { message["reasoning_content"] = message["thinking"]; }
    message.erase("thinking");
}

void reject_placeholder(const Json& message) {
    const auto content = text_field(message, "content");
    if (content.find(kImage) != std::string::npos) {
        throw std::invalid_argument("message content contains the image placeholder");
    }
    const auto reasoning = text_field(message, "reasoning_content");
    if (reasoning.find(kImage) != std::string::npos) {
        throw std::invalid_argument("reasoning_content contains the image placeholder");
    }
}

Json parse_image_tags(const std::string& text) {
    const std::string open = "<image>";
    const std::string close = "</image>";
    if (text.find(open) == std::string::npos) { return text; }
    Json blocks = Json::array();
    std::size_t cursor = 0;
    while (cursor < text.size()) {
        const auto start = text.find(open, cursor);
        if (start == std::string::npos) {
            blocks.push_back(Json{{"type", "text"}, {"text", text.substr(cursor)}});
            break;
        }
        if (start > cursor) {
            blocks.push_back(Json{{"type", "text"}, {"text", text.substr(cursor, start - cursor)}});
        }
        const auto path_at = start + open.size();
        const auto end     = text.find(close, path_at);
        if (end == std::string::npos) { throw std::invalid_argument("malformed image tag"); }
        const auto path = text.substr(path_at, end - path_at);
        if (path.empty()) { throw std::invalid_argument("image path must not be empty"); }
        blocks.push_back(Json{{"type", "image_url"}, {"image_url", Json{{"url", path}}}});
        cursor = end + close.size();
    }
    const auto stripped = [&] {
        std::string left = text;
        for (;;) {
            const auto at = left.find(open);
            if (at == std::string::npos) { break; }
            const auto end = left.find(close, at);
            if (end == std::string::npos) { break; }
            left.erase(at, end + close.size() - at);
        }
        return left;
    }();
    if (stripped.find("<image>") != std::string::npos || stripped.find("</image>") != std::string::npos) {
        throw std::invalid_argument("malformed image tag");
    }
    return blocks;
}

std::pair<Json, std::vector<ImagePlaceholder>> convert_blocks(Json blocks) {
    Json next = Json::array();
    std::vector<ImagePlaceholder> images;
    for (auto& block : blocks) {
        if (!block.is_object()) {
            next.push_back(std::move(block));
            continue;
        }
        if (is_image_block(block)) {
            ImagePlaceholder image;
            image.locator = image_locator(block);
            if (image.locator.empty()) {
                throw std::invalid_argument("image block does not contain a valid source");
            }
            images.push_back(std::move(image));
            next.push_back(Json{{"type", "text"}, {"text", std::string(kImage)}});
            continue;
        }
        if (block.value("type", std::string{}) == "tool_result" && block.contains("content") &&
            block["content"].is_array()) {
            auto [nested, nested_images] = convert_blocks(block["content"]);
            block["content"]             = std::move(nested);
            next.push_back(std::move(block));
            images.insert(images.end(), nested_images.begin(), nested_images.end());
            continue;
        }
        if (block.value("type", std::string{}) == "text") {
            const auto text = block.value("text", std::string{});
            if (text.find(kImage) != std::string::npos) {
                throw std::invalid_argument("text block contains the image placeholder");
            }
        }
        next.push_back(std::move(block));
    }
    return {std::move(next), std::move(images)};
}

struct Prepared {
    std::vector<Json> messages;
    std::vector<ImagePlaceholder> images;
};

Prepared prepare_messages(std::vector<Json> messages) {
    std::vector<Json> merged;
    for (auto& message : messages) {
        adopt_thinking_alias(message);
        reject_placeholder(message);
        const auto role = message.value("role", std::string{});
        if (role == "tool") {
            Json content = message.contains("content") ? message["content"] : Json("");
            if (message.contains("content_blocks") && !message["content"].is_string()) {
                content = message["content_blocks"];
            }
            Json block = Json::object();
            block["type"]        = "tool_result";
            block["tool_use_id"] = message.value("tool_call_id", std::string{});
            block["content"]     = std::move(content);
            if (!merged.empty() && merged.back().value("role", std::string{}) == "user" &&
                merged.back().contains("content_blocks")) {
                merged.back()["content_blocks"].push_back(std::move(block));
            } else {
                Json user = Json::object();
                user["role"]           = "user";
                user["content_blocks"] = Json::array({std::move(block)});
                merged.push_back(std::move(user));
            }
            continue;
        }
        if (role == "user") {
            Json blocks = nullptr;
            if (message.contains("content_blocks")) {
                blocks = message["content_blocks"];
            } else if (message.contains("content") && message["content"].is_array()) {
                blocks = message["content"];
            } else if (message.contains("content") && message["content"].is_string()) {
                const auto parsed = parse_image_tags(message["content"].get<std::string>());
                if (parsed.is_array()) { blocks = parsed; }
            }
            if (!blocks.is_array()) {
                blocks = Json::array({Json{{"type", "text"},
                                           {"text", text_field(message, "content")}}});
            }
            if (!merged.empty() && merged.back().value("role", std::string{}) == "user" &&
                merged.back().contains("content_blocks") && !merged.back().contains("task")) {
                for (auto& block : blocks) { merged.back()["content_blocks"].push_back(block); }
            } else {
                message["content_blocks"] = std::move(blocks);
                merged.push_back(std::move(message));
            }
            continue;
        }
        merged.push_back(std::move(message));
    }

    std::vector<std::string> order;
    for (auto& message : merged) {
        const auto role = message.value("role", std::string{});
        if (role == "assistant" && message.contains("tool_calls") && message["tool_calls"].is_array()) {
            order.clear();
            for (const auto& call : message["tool_calls"]) {
                std::string id = call.value("id", std::string{});
                if (id.empty() && call.contains("function") && call["function"].is_object()) {
                    id = call["function"].value("id", std::string{});
                }
                if (!id.empty()) { order.push_back(id); }
            }
        } else if (role == "user" && message.contains("content_blocks")) {
            int results = 0;
            for (const auto& block : message["content_blocks"]) {
                if (block.value("type", std::string{}) == "tool_result") { ++results; }
            }
            if (results > 1 && !order.empty()) {
                std::vector<Json> tool_blocks;
                for (const auto& block : message["content_blocks"]) {
                    if (block.value("type", std::string{}) == "tool_result") {
                        tool_blocks.push_back(block);
                    }
                }
                std::sort(tool_blocks.begin(), tool_blocks.end(), [&](const Json& left, const Json& right) {
                    const auto rank = [&](const Json& block) {
                        const auto id = block.value("tool_use_id", std::string{});
                        const auto at = std::find(order.begin(), order.end(), id);
                        return at == order.end() ? 0 : static_cast<int>(at - order.begin());
                    };
                    return rank(left) < rank(right);
                });
                Json rebuilt = Json::array();
                std::size_t tool_at = 0;
                for (const auto& block : message["content_blocks"]) {
                    if (block.value("type", std::string{}) == "tool_result") {
                        rebuilt.push_back(tool_blocks[tool_at++]);
                    } else {
                        rebuilt.push_back(block);
                    }
                }
                message["content_blocks"] = std::move(rebuilt);
            }
        }
    }

    Prepared prepared;
    for (auto& message : merged) {
        adopt_thinking_alias(message);
        reject_placeholder(message);
        if (message.contains("content") && message["content"].is_array() &&
            !message.contains("content_blocks")) {
            message["content_blocks"] = message["content"];
            message.erase("content");
        }
        if (message.contains("content_blocks")) {
            auto [blocks, images] = convert_blocks(message["content_blocks"]);
            message["content_blocks"] = std::move(blocks);
            prepared.images.insert(prepared.images.end(), images.begin(), images.end());
            if (!message.contains("content") || !message["content"].is_string()) {
                std::string joined;
                bool any = false;
                for (const auto& block : message["content_blocks"]) {
                    if (!block.is_object() || block.value("type", std::string{}) != "text") {
                        continue;
                    }
                    if (any) { joined += "\n\n"; }
                    any = true;
                    joined += block.value("text", std::string{});
                }
                message["content"] = std::move(joined);
            }
        }
        prepared.messages.push_back(std::move(message));
    }
    return prepared;
}

int last_user_index(const std::vector<Json>& messages) {
    for (int index = static_cast<int>(messages.size()) - 1; index >= 0; --index) {
        const auto role = messages[static_cast<std::size_t>(index)].value("role", std::string{});
        if (role != "user" && !(role == "system" && index > 0)) { continue; }
        const Json& message = messages[static_cast<std::size_t>(index)];
        if (message.contains("content_blocks") && message["content_blocks"].is_array() &&
            !message["content_blocks"].empty()) {
            bool visible = false;
            for (const auto& block : message["content_blocks"]) {
                const auto type = block.value("type", std::string{});
                if (type == "text" || type == "image" || type == "image_url") { visible = true; }
            }
            if (!visible) { continue; }
        }
        return index;
    }
    return -1;
}

std::string block_text(const Json& blocks) {
    std::string joined;
    bool any = false;
    for (const auto& block : blocks) {
        std::string part;
        const auto type = block.value("type", std::string{});
        if (type == "text") {
            part = block.value("text", std::string{});
        } else if (type == "tool_result") {
            if (block.contains("content") && block["content"].is_array()) {
                std::string inner;
                bool inner_any = false;
                for (const auto& nested : block["content"]) {
                    if (inner_any) { inner += "\n\n"; }
                    inner_any = true;
                    if (nested.value("type", std::string{}) == "text") {
                        inner += nested.value("text", std::string{});
                    } else {
                        inner += "[Unsupported ";
                        inner += nested.value("type", std::string{});
                        inner += "]";
                    }
                }
                part = "<tool_result>" + inner + "</tool_result>";
            } else {
                part = "<tool_result>" + text_field(block, "content") + "</tool_result>";
                if (block.contains("content") && !block["content"].is_string() &&
                    !block["content"].is_null()) {
                    part = "<tool_result>" + block["content"].dump() + "</tool_result>";
                }
            }
        } else {
            part = "[Unsupported " + type + "]";
        }
        if (any) { joined += "\n\n"; }
        any = true;
        joined += part;
    }
    return joined;
}

std::vector<Json> drop_old_reasoning(const std::vector<Json>& messages) {
    const int last = last_user_index(messages);
    std::vector<Json> kept;
    for (int index = 0; index < static_cast<int>(messages.size()); ++index) {
        const auto role = messages[static_cast<std::size_t>(index)].value("role", std::string{});
        const bool keep_role = role == "user" || role == "system" || role == "tool" ||
                               role == "latest_reminder" || role == "direct_search_results";
        if (keep_role || index >= last) {
            kept.push_back(messages[static_cast<std::size_t>(index)]);
        } else if (role == "assistant") {
            Json copy = messages[static_cast<std::size_t>(index)];
            copy.erase("reasoning_content");
            copy.erase("thinking");
            kept.push_back(std::move(copy));
        }
    }
    return kept;
}

struct Built {
    std::string text;
    std::optional<std::size_t> rewrite_byte;
    std::vector<std::size_t> execution_bytes;
};

void note_execution(Built& built) {
    if (built.execution_bytes.empty() || built.execution_bytes.back() != built.text.size()) {
        built.execution_bytes.push_back(built.text.size());
    }
}

Built render_all(const std::vector<Json>& source, const Settings& settings) {
    const bool tools = std::any_of(source.begin(), source.end(), [](const Json& message) {
        return message.contains("tools") && !message["tools"].is_null();
    });
    const bool drop = settings.drop_thinking && !tools;
    std::vector<Json> messages = source;
    if (settings.thinking && drop) { messages = drop_old_reasoning(messages); }
    const int last = last_user_index(messages);
    Built built;
    if (settings.add_bos) { built.text.append(kBos); }
    note_execution(built);
    for (int index = 0; index < static_cast<int>(messages.size()); ++index) {
        const Json& message = messages[static_cast<std::size_t>(index)];
        const auto role     = message.value("role", std::string{});
        const bool effort_here = index == 0 && settings.thinking;
        if (index == 0 && (effort_here || role == "system")) { built.text.append(kSystem); }
        if (effort_here) {
            built.text.append(kReasoningEffortPrefix);
            built.text += std::to_string(settings.effort);
            built.text.append(kReasoningEffortSuffix);
        }
        if (role == "system") {
            if (index > 0) { built.text.append(kSystem); }
            built.text += text_field(message, "content");
            if (message.contains("tools") && message["tools"].is_array()) {
                built.text += "\n\n";
                built.text += render_tools(message["tools"]);
            }
            if (message.contains("response_format") && !message["response_format"].is_null()) {
                built.text += "\n\n## Response Format:\n\nYou MUST strictly adhere to the following "
                              "schema to reply:\n";
                built.text += dump_json(message["response_format"]);
            }
        } else if (role == "user") {
            built.text.append(kUser);
            if (message.contains("content_blocks") && message["content_blocks"].is_array()) {
                built.text += block_text(message["content_blocks"]);
            } else {
                built.text += text_field(message, "content");
            }
        } else if (role == "latest_reminder") {
            built.text.append(kLatestReminder);
            built.text += text_field(message, "content");
        } else if (role == "tool") {
            throw std::invalid_argument("tool messages must be merged before rendering");
        } else if (role == "assistant") {
            const bool previous_task =
                index > 0 && messages[static_cast<std::size_t>(index - 1)].contains("task") &&
                !messages[static_cast<std::size_t>(index - 1)]["task"].is_null();
            std::string reasoning;
            if (settings.thinking && !previous_task && (!drop || index > last)) {
                reasoning = text_field(message, "reasoning_content");
                reasoning.append(kThinkEnd);
            }
            if (drop && settings.thinking && index > last && !built.rewrite_byte) {
                built.rewrite_byte = built.text.size();
            }
            built.text += reasoning;
            built.text += text_field(message, "content");
            if (message.contains("tool_calls") && message["tool_calls"].is_array() &&
                !message["tool_calls"].empty()) {
                built.text += encode_calls(message["tool_calls"]);
            }
            if (!message.value("wo_eos", false)) { built.text.append(kEos); }
        } else {
            throw std::invalid_argument("unknown role");
        }

        const bool next_is_assistant =
            index + 1 < static_cast<int>(messages.size()) &&
            (messages[static_cast<std::size_t>(index + 1)].value("role", std::string{}) ==
                 "assistant" ||
             messages[static_cast<std::size_t>(index + 1)].value("role", std::string{}) ==
                 "latest_reminder");
        if (index + 1 < static_cast<int>(messages.size()) && !next_is_assistant) {
            note_execution(built);
            continue;
        }
        if (message.contains("task") && !message["task"].is_null()) {
            const auto task = message["task"].get<std::string>();
            if (task != "action") {
                built.text += task_token(task);
            } else {
                built.text.append(kAssistant);
                built.text.append(settings.thinking ? kThinkStart : kThinkEnd);
                built.text += task_token(task);
            }
        } else if ((role == "user" || (role == "system" && index > 0)) &&
                   (index + 1 < static_cast<int>(messages.size()) || settings.add_generation_prompt)) {
            built.rewrite_byte = built.text.size();
            note_execution(built);
            built.text.append(kAssistant);
            note_execution(built);
            const bool open_think =
                (!drop && settings.thinking) || (drop && settings.thinking && index >= last);
            built.text.append(open_think ? kThinkStart : kThinkEnd);
            note_execution(built);
        }
        note_execution(built);
    }
    return built;
}

Settings settings_from_case(const Json& item, std::string_view default_mode, bool ninfer_shape) {
    Settings settings;
    if (ninfer_shape) {
        settings.thinking = item.value("thinking", true);
        if (item.contains("preserve_thinking") && !item["preserve_thinking"].is_null()) {
            settings.drop_thinking = !item["preserve_thinking"].get<bool>();
        }
    } else if (item.contains("thinking_mode") && item["thinking_mode"].is_string()) {
        const auto mode = item["thinking_mode"].get<std::string>();
        if (mode != "thinking" && mode != "chat") {
            throw std::invalid_argument("invalid thinking_mode");
        }
        settings.thinking = mode == "thinking";
    } else {
        settings.thinking = default_mode != "chat";
    }
    if (item.contains("reasoning_effort") && !item["reasoning_effort"].is_null()) {
        settings.effort = effort_budget_value(item["reasoning_effort"]);
    }
    return settings;
}

std::vector<Json> take_messages(Json messages) {
    if (!messages.is_array()) { throw std::invalid_argument("messages must be an array"); }
    std::vector<Json> out;
    out.reserve(messages.size());
    for (auto& message : messages) { out.push_back(std::move(message)); }
    return out;
}

void attach_tools_to_first(std::vector<Json>& messages, const Json& tools) {
    if (!tools.is_array() || tools.empty()) { return; }
    if (messages.empty()) { throw std::invalid_argument("tools require a message"); }
    messages.front()["tools"] = tools;
}

RenderedPrompt finish(Prepared prepared, Built built) {
    RenderedPrompt rendered;
    rendered.text               = std::move(built.text);
    rendered.images             = std::move(prepared.images);
    rendered.rewrite_byte       = built.rewrite_byte;
    rendered.execution_bytes    = std::move(built.execution_bytes);
    rendered.starts_in_reasoning =
        rendered.text.size() >= kThinkStart.size() &&
        rendered.text.compare(rendered.text.size() - kThinkStart.size(), kThinkStart.size(),
                              kThinkStart) == 0;
    return rendered;
}

RenderedPrompt render_message_list(std::vector<Json> messages, Settings settings) {
    auto prepared = prepare_messages(std::move(messages));
    auto built    = render_all(prepared.messages, settings);
    return finish(std::move(prepared), std::move(built));
}

} // namespace

namespace detail {
RenderedPrompt render_messages(std::vector<Json> messages, Settings settings) {
    return render_message_list(std::move(messages), settings);
}

void attach_tools(std::vector<Json>& messages, const Json& tools) {
    attach_tools_to_first(messages, tools);
}

std::vector<Json> message_list(Json messages) { return take_messages(std::move(messages)); }

int effort_budget(const Json& value) { return effort_budget_value(value); }
} // namespace detail

RenderedPrompt render_official_case(std::string_view case_json, std::string_view default_thinking_mode) {
    Json root = Json::parse(case_json);
    if (root.is_array() && !root.empty() && root[0].is_object() && root[0].contains("role")) {
        root = Json{{"messages", std::move(root)}};
    }
    if (!root.is_object()) { throw std::invalid_argument("encoding case must be an object"); }
    auto messages = take_messages(root.at("messages"));
    if (root.contains("tools")) { attach_tools_to_first(messages, root["tools"]); }
    Settings settings = settings_from_case(root, default_thinking_mode, false);
    if (root.contains("context") && root["context"].is_array() && !root["context"].empty()) {
        auto context = take_messages(root["context"]);
        context.insert(context.end(), std::make_move_iterator(messages.begin()),
                       std::make_move_iterator(messages.end()));
        messages = std::move(context);
        settings.add_bos = false;
    }
    return render_message_list(std::move(messages), settings);
}

RenderedPrompt render_chat_case(std::string_view case_json) {
    Json root = Json::parse(case_json);
    auto messages = take_messages(root.at("messages"));
    if (root.contains("tools")) { attach_tools_to_first(messages, root["tools"]); }
    return render_message_list(std::move(messages), settings_from_case(root, "thinking", true));
}

} // namespace ninfer::models::deepseek_v41
