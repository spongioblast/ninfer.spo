#include "serve/anthropic_messages.h"
#include "serve/anthropic_messages_request_internal.h"
#include "serve/openai_common.h"
#include "serve/request_validation.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

namespace ninfer::serve {
namespace {

[[noreturn]] void invalid_tool_history(std::string message) {
    bad_request(std::move(message), "messages", "invalid_tool_history");
}

ninfer::product::media_acquire::Source parse_image_source(const Json& block) {
    if (!block.contains("source") || !block.at("source").is_object()) {
        bad_request("image block must contain a source object", "messages");
    }
    const Json& source     = block.at("source");
    const std::string type = require_string(source, "type", "messages", "image source");
    ninfer::product::media_acquire::Source result;
    if (type == "base64") {
        result.media_type = require_string(source, "media_type", "messages", "base64 image source");
        const std::string data = require_string(source, "data", "messages", "base64 image source");
        if (data.empty()) { bad_request("base64 image data must not be empty", "messages"); }
        result.kind  = ninfer::product::media_acquire::SourceKind::Data;
        result.value = "data:" + result.media_type + ";base64," + data;
        return result;
    }
    if (type == "url") {
        result.value = require_string(source, "url", "messages", "URL image source");
        if (!result.value.starts_with("http://") && !result.value.starts_with("https://")) {
            bad_request("image URL must use HTTP(S)", "messages");
        }
        result.kind = ninfer::product::media_acquire::SourceKind::Url;
        return result;
    }
    if (type == "file") {
        bad_request("image file sources require an Anthropic Files API, which NInfer does not "
                    "provide",
                    "messages", "files_not_supported");
    }
    bad_request("unsupported image source type: " + type, "messages");
}

ContentPart parse_image(const Json& block) {
    ContentPart result;
    result.kind     = ContentKind::Image;
    result.type_raw = "image";
    result.source   = parse_image_source(block);
    if (const auto ttl = cache_boundary(block, "messages")) {
        result.cache_boundary_after = explicit_cache_boundary(*ttl);
    }
    if (!block.contains("transformations") || block.at("transformations").is_null()) {
        return result;
    }
    const Json& transformations = block.at("transformations");
    if (!transformations.is_object()) {
        bad_request("image transformations must be an object", "messages");
    }
    if (!transformations.contains("oversized_image") ||
        transformations.at("oversized_image").is_null()) {
        return result;
    }
    if (!transformations.at("oversized_image").is_string()) {
        bad_request("transformations.oversized_image must be 'downsize' or 'error'", "messages");
    }
    const std::string policy = transformations.at("oversized_image").get<std::string>();
    if (policy == "downsize") { return result; }
    if (policy == "error") {
        result.image_resize_policy = ninfer::ImageResizePolicy::RejectOversized;
        return result;
    }
    bad_request("transformations.oversized_image must be 'downsize' or 'error'", "messages");
}

ContentPart text_part(std::string value,
                      std::optional<CacheBoundary::Ttl> boundary = std::nullopt) {
    ContentPart part;
    part.kind     = ContentKind::Text;
    part.type_raw = "text";
    part.text     = std::move(value);
    if (boundary) { part.cache_boundary_after = explicit_cache_boundary(*boundary); }
    return part;
}

bool is_server_tool_block(std::string_view type) {
    return type == "server_tool_use" || type == "mcp_tool_use" || type == "mcp_tool_result" ||
           type == "container_upload" || type == "tool_reference" ||
           (type.ends_with("_tool_result") && type != "tool_result");
}

void append_turn(ChatTurn& target, ChatTurn turn) {
    if (target.cache_boundary_after && !target.content.empty()) {
        target.content.back().cache_boundary_after = target.cache_boundary_after;
        target.cache_boundary_after.reset();
    }
    target.content.insert(target.content.end(), std::make_move_iterator(turn.content.begin()),
                          std::make_move_iterator(turn.content.end()));
    target.tool_calls.insert(target.tool_calls.end(),
                             std::make_move_iterator(turn.tool_calls.begin()),
                             std::make_move_iterator(turn.tool_calls.end()));
    target.reasoning_content += turn.reasoning_content;
    target.cache_boundary_after = turn.cache_boundary_after;
}

void merge_turn(GenerationRequest& request, ChatTurn turn) {
    if (request.messages.empty() ||
        (turn.role != ChatRole::User && turn.role != ChatRole::Assistant) ||
        request.messages.back().role != turn.role) {
        request.messages.push_back(std::move(turn));
        return;
    }
    append_turn(request.messages.back(), std::move(turn));
}

struct ParsedToolResult {
    std::string tool_use_id;
    std::vector<ContentPart> content;
    bool is_error = false;
    std::optional<CacheBoundary::Ttl> cache_boundary_after;
};

using ParsedUserBlock = std::variant<ContentPart, ParsedToolResult>;

struct ParsedMessage {
    ChatRole role = ChatRole::User;
    ChatTurn turn;
    std::vector<ParsedUserBlock> user_blocks;
};

std::string require_tool_history_id(const Json& object, const char* key,
                                    std::string_view block_name) {
    if (!object.contains(key) || !object.at(key).is_string() ||
        object.at(key).get_ref<const std::string&>().empty()) {
        invalid_tool_history(std::string(block_name) + " " + key + " must be a non-empty string");
    }
    return object.at(key).get<std::string>();
}

std::vector<ContentPart> parse_tool_result_content(const Json& block) {
    if (!block.contains("content") || block.at("content").is_null()) { return {text_part({})}; }
    const Json& content = block.at("content");
    if (content.is_string()) { return {text_part(content.get<std::string>())}; }
    if (!content.is_array()) {
        bad_request("tool_result content must be a string or array", "messages");
    }
    std::vector<ContentPart> result;
    for (const Json& part : content) {
        const std::string type = require_block_type(part, "messages");
        if (type == "text") {
            result.push_back(text_part(require_string(part, "text", "messages", "text block"),
                                       cache_boundary(part, "messages")));
        } else if (type == "image") {
            result.push_back(parse_image(part));
        } else {
            bad_request("unsupported tool_result content block: " + type, "messages",
                        "content_block_not_supported");
        }
    }
    if (result.empty()) { result.push_back(text_part({})); }
    return result;
}

ToolCall parse_tool_use(const Json& block) {
    ToolCall call;
    call.id   = require_tool_history_id(block, "id", "tool_use block");
    call.name = require_tool_name(block, "messages");
    if (!block.contains("input") || !block.at("input").is_object()) {
        bad_request("tool_use blocks must contain an input object", "messages");
    }
    call.arguments_json = block.at("input").dump();
    return call;
}

ParsedToolResult parse_tool_result(const Json& block) {
    ParsedToolResult result;
    result.tool_use_id = require_tool_history_id(block, "tool_use_id", "tool_result block");
    result.content     = parse_tool_result_content(block);
    if (block.contains("is_error") && !block.at("is_error").is_null()) {
        if (!block.at("is_error").is_boolean()) {
            bad_request("tool_result.is_error must be a boolean", "messages");
        }
        result.is_error = block.at("is_error").get<bool>();
    }
    result.cache_boundary_after = cache_boundary(block, "messages");
    return result;
}

std::vector<ParsedUserBlock> parse_user_blocks(const Json& content) {
    std::vector<ParsedUserBlock> result;
    result.reserve(content.size());
    for (const Json& block : content) {
        const std::string type = require_block_type(block, "messages");
        if (type == "text") {
            result.emplace_back(text_part(require_string(block, "text", "messages", "text block"),
                                          cache_boundary(block, "messages")));
        } else if (type == "image") {
            result.emplace_back(parse_image(block));
        } else if (type == "tool_result") {
            result.emplace_back(parse_tool_result(block));
        } else if (type == "document") {
            bad_request("document blocks require document and citation semantics that NInfer does "
                        "not provide",
                        "messages", "documents_not_supported");
        } else if (type == "search_result") {
            bad_request("search_result blocks require source and citation semantics that NInfer "
                        "does not provide",
                        "messages", "search_results_not_supported");
        } else if (is_server_tool_block(type)) {
            bad_request("server tool result blocks require an executor that NInfer does not "
                        "provide",
                        "messages", "server_tools_not_supported");
        } else {
            bad_request("unsupported user content block: " + type, "messages",
                        "content_block_not_supported");
        }
    }
    return result;
}

ChatTurn parse_assistant_blocks(const Json& content) {
    ChatTurn assistant;
    assistant.role = ChatRole::Assistant;
    for (std::size_t index = 0; index < content.size(); ++index) {
        const Json& block      = content[index];
        const std::string type = require_block_type(block, "messages");
        if (type == "text") {
            assistant.content.push_back(
                text_part(require_string(block, "text", "messages", "text block"),
                          cache_boundary(block, "messages")));
        } else if (type == "thinking") {
            if (cache_boundary(block, "messages")) {
                bad_request("cache_control is not valid on thinking blocks", "messages",
                            "invalid_cache_control");
            }
            const std::string thinking =
                require_string(block, "thinking", "messages", "thinking block");
            // NInfer has no encrypted reasoning state to restore. The wire signature is therefore
            // intentionally outside the lowered request; only visible Thinking reaches the model.
            assistant.reasoning_content += thinking;
        } else if (type == "redacted_thinking") {
            if (cache_boundary(block, "messages")) {
                bad_request("cache_control is not valid on redacted_thinking blocks", "messages",
                            "invalid_cache_control");
            }
            // Claude-encrypted reasoning is intentionally opaque to the local model.
        } else if (type == "tool_use") {
            assistant.tool_calls.push_back(parse_tool_use(block));
            if (const auto ttl = cache_boundary(block, "messages")) {
                if (index + 1U == content.size()) {
                    assistant.cache_boundary_after = explicit_cache_boundary(*ttl);
                }
                // A valid non-terminal tool_use breakpoint cannot be represented by the Qwen
                // flattened assistant turn. It is advisory, so execution continues without it.
            }
        } else if (is_server_tool_block(type)) {
            bad_request("server tool content blocks require an executor that NInfer does not "
                        "provide",
                        "messages", "server_tools_not_supported");
        } else {
            bad_request("unsupported assistant content block: " + type, "messages",
                        "content_block_not_supported");
        }
    }
    return assistant;
}

ChatTurn parse_system_value(const Json& value, const char* param, std::size_t first_block = 0) {
    ChatTurn system;
    system.role = ChatRole::System;
    if (value.is_string()) {
        if (first_block != 0) { throw std::logic_error("string system value has a block offset"); }
        system.content.push_back(text_part(value.get<std::string>()));
        return system;
    }
    if (!value.is_array()) {
        bad_request("system content must be a string or an array of text blocks", param);
    }
    if (first_block > value.size()) { throw std::logic_error("system block offset is invalid"); }
    for (std::size_t index = first_block; index < value.size(); ++index) {
        const Json& block = value[index];
        if (require_block_type(block, param) != "text") {
            bad_request("only text system blocks are supported", param,
                        "content_block_not_supported");
        }
        system.content.push_back(
            text_part(require_string(block, "text", param, "system text block"),
                      cache_boundary(block, param)));
    }
    return system;
}

std::vector<ParsedMessage> normalize_same_role_messages(std::vector<ParsedMessage> messages) {
    std::vector<ParsedMessage> normalized;
    normalized.reserve(messages.size());
    for (ParsedMessage& message : messages) {
        if (normalized.empty() || message.role == ChatRole::System ||
            normalized.back().role != message.role) {
            normalized.push_back(std::move(message));
            continue;
        }
        ParsedMessage& target = normalized.back();
        if (message.role == ChatRole::User) {
            target.user_blocks.insert(target.user_blocks.end(),
                                      std::make_move_iterator(message.user_blocks.begin()),
                                      std::make_move_iterator(message.user_blocks.end()));
        } else {
            append_turn(target.turn, std::move(message.turn));
        }
    }
    return normalized;
}

std::size_t validate_user_result_prefix(const ParsedMessage& message) {
    bool saw_user_content    = false;
    std::size_t result_count = 0;
    std::unordered_set<std::string> result_ids;
    for (const ParsedUserBlock& block : message.user_blocks) {
        if (std::holds_alternative<ContentPart>(block)) {
            saw_user_content = true;
            continue;
        }
        const ParsedToolResult& result = std::get<ParsedToolResult>(block);
        if (saw_user_content) {
            invalid_tool_history(
                "tool_result blocks must precede all text and image blocks in a user message");
        }
        if (!result_ids.insert(result.tool_use_id).second) {
            invalid_tool_history("duplicate tool_result for tool_use id '" + result.tool_use_id +
                                 "'");
        }
        ++result_count;
    }
    return result_count;
}

void validate_assistant_tool_ids(const ParsedMessage& message) {
    std::unordered_set<std::string> ids;
    for (const ToolCall& call : message.turn.tool_calls) {
        if (!ids.insert(call.id).second) {
            invalid_tool_history("duplicate tool_use id '" + call.id +
                                 "' in one assistant message");
        }
    }
}

void normalize_tool_history(std::vector<ParsedMessage>& messages) {
    std::vector<std::size_t> result_counts(messages.size(), 0);
    std::vector<bool> paired_result_turn(messages.size(), false);
    for (std::size_t index = 0; index < messages.size(); ++index) {
        if (messages[index].role == ChatRole::User) {
            result_counts[index] = validate_user_result_prefix(messages[index]);
        } else if (messages[index].role == ChatRole::Assistant) {
            validate_assistant_tool_ids(messages[index]);
        }
    }

    for (std::size_t index = 0; index < messages.size(); ++index) {
        ParsedMessage& assistant = messages[index];
        if (assistant.role != ChatRole::Assistant || assistant.turn.tool_calls.empty()) {
            continue;
        }
        if (index + 1U >= messages.size() || messages[index + 1U].role != ChatRole::User) {
            invalid_tool_history("tool_result for visible tool_use id '" +
                                 assistant.turn.tool_calls.front().id +
                                 "' must immediately follow its assistant message");
        }

        ParsedMessage& user            = messages[index + 1U];
        const std::size_t result_count = result_counts[index + 1U];
        std::unordered_map<std::string, std::size_t> result_by_id;
        result_by_id.reserve(result_count);
        for (std::size_t result_index = 0; result_index < result_count; ++result_index) {
            const ParsedToolResult& result =
                std::get<ParsedToolResult>(user.user_blocks[result_index]);
            result_by_id.emplace(result.tool_use_id, result_index);
        }

        std::unordered_set<std::string> call_ids;
        call_ids.reserve(assistant.turn.tool_calls.size());
        for (const ToolCall& call : assistant.turn.tool_calls) { call_ids.insert(call.id); }
        for (std::size_t result_index = 0; result_index < result_count; ++result_index) {
            const ParsedToolResult& result =
                std::get<ParsedToolResult>(user.user_blocks[result_index]);
            if (!call_ids.contains(result.tool_use_id)) {
                invalid_tool_history("unknown tool_result id '" + result.tool_use_id +
                                     "' after visible assistant tool_use");
            }
        }
        for (const ToolCall& call : assistant.turn.tool_calls) {
            if (!result_by_id.contains(call.id)) {
                invalid_tool_history("missing tool_result for visible tool_use id '" + call.id +
                                     "'");
            }
        }

        std::vector<ParsedUserBlock> ordered;
        ordered.reserve(user.user_blocks.size());
        for (const ToolCall& call : assistant.turn.tool_calls) {
            ordered.push_back(std::move(user.user_blocks[result_by_id.at(call.id)]));
        }
        for (std::size_t block_index = result_count; block_index < user.user_blocks.size();
             ++block_index) {
            ordered.push_back(std::move(user.user_blocks[block_index]));
        }
        user.user_blocks               = std::move(ordered);
        paired_result_turn[index + 1U] = true;
    }

    for (std::size_t index = 0; index < messages.size(); ++index) {
        if (result_counts[index] == 0 || paired_result_turn[index]) { continue; }
        if (index == 0 && messages[index].role == ChatRole::User) { continue; }
        const ParsedToolResult& result =
            std::get<ParsedToolResult>(messages[index].user_blocks.front());
        invalid_tool_history("tool_result id '" + result.tool_use_id +
                             "' does not immediately follow a visible assistant tool_use");
    }
}

void lower_messages(std::vector<ParsedMessage> messages, GenerationRequest& request) {
    for (ParsedMessage& message : messages) {
        if (message.role != ChatRole::User) {
            merge_turn(request, std::move(message.turn));
            continue;
        }

        ChatTurn user;
        user.role = ChatRole::User;
        for (ParsedUserBlock& block : message.user_blocks) {
            if (std::holds_alternative<ContentPart>(block)) {
                user.content.push_back(std::move(std::get<ContentPart>(block)));
                continue;
            }
            ParsedToolResult& result = std::get<ParsedToolResult>(block);
            ChatTurn tool;
            tool.role                 = ChatRole::Tool;
            tool.tool_call_id         = std::move(result.tool_use_id);
            tool.content              = std::move(result.content);
            tool.tool_result_is_error = result.is_error;
            if (result.cache_boundary_after) {
                tool.cache_boundary_after = explicit_cache_boundary(*result.cache_boundary_after);
            }
            request.messages.push_back(std::move(tool));
        }
        if (!user.content.empty() || message.user_blocks.empty()) {
            merge_turn(request, std::move(user));
        }
    }
}

} // namespace

void parse_system(const Json& body, GenerationRequest& request) {
    if (!body.contains("system") || body.at("system").is_null()) { return; }
    const Json& value                             = body.at("system");
    constexpr std::string_view kAttributionPrefix = "x-anthropic-billing-header:";
    std::size_t first_block                       = 0;
    if (value.is_array() && !value.empty()) {
        const Json& first = value.front();
        if (first.is_object() && first.contains("type") && first.at("type").is_string() &&
            first.at("type").get_ref<const std::string&>() == "text" && first.contains("text") &&
            first.at("text").is_string() &&
            first.at("text").get_ref<const std::string&>().starts_with(kAttributionPrefix)) {
            first_block = 1;
        }
    }
    ChatTurn system = parse_system_value(value, "system", first_block);
    if (!system.content.empty()) { request.messages.push_back(std::move(system)); }
}

void parse_messages(const Json& body, GenerationRequest& request) {
    if (!body.contains("messages")) { bad_request("missing required field: messages", "messages"); }
    const Json& messages = body.at("messages");
    if (!messages.is_array() || messages.empty()) {
        bad_request("messages must be a non-empty array", "messages");
    }

    std::vector<ChatRole> roles;
    roles.reserve(messages.size());
    for (std::size_t index = 0; index < messages.size(); ++index) {
        const Json& item = messages[index];
        if (!item.is_object() || !item.contains("role") || !item.at("role").is_string()) {
            bad_request("each message must be an object with a string role", "messages");
        }
        const std::string role = item.at("role").get<std::string>();
        if (role == "user") {
            roles.push_back(ChatRole::User);
        } else if (role == "assistant") {
            roles.push_back(ChatRole::Assistant);
        } else if (role == "system") {
            roles.push_back(ChatRole::System);
        } else {
            bad_request("message role must be 'user', 'assistant', or 'system'", "messages",
                        "unsupported_role");
        }
        if (!item.contains("content") || item.at("content").is_null()) {
            bad_request("each message must contain content", "messages");
        }
    }

    for (std::size_t index = 0; index < roles.size();) {
        if (roles[index] != ChatRole::System) {
            ++index;
            continue;
        }
        const std::size_t begin = index;
        while (index < roles.size() && roles[index] == ChatRole::System) { ++index; }
        if (begin == 0 || roles[begin - 1U] != ChatRole::User ||
            (index < roles.size() && roles[index] != ChatRole::Assistant)) {
            bad_request("system messages must follow a user message and be final or precede an "
                        "assistant message",
                        "messages", "invalid_message_order");
        }
    }

    std::vector<ParsedMessage> parsed;
    parsed.reserve(messages.size());
    for (std::size_t index = 0; index < messages.size(); ++index) {
        const Json& content = messages[index].at("content");
        const ChatRole role = roles[index];
        ParsedMessage message;
        message.role      = role;
        message.turn.role = role;
        if (role == ChatRole::System) {
            message.turn = parse_system_value(content, "messages");
            parsed.push_back(std::move(message));
            continue;
        }
        if (content.is_string()) {
            if (role == ChatRole::Assistant) {
                message.turn.content.push_back(text_part(content.get<std::string>()));
            } else {
                message.user_blocks.emplace_back(text_part(content.get<std::string>()));
            }
            parsed.push_back(std::move(message));
            continue;
        }
        if (!content.is_array()) {
            bad_request("message content must be a string or an array", "messages");
        }
        if (role == ChatRole::Assistant) {
            message.turn = parse_assistant_blocks(content);
        } else {
            message.user_blocks = parse_user_blocks(content);
        }
        parsed.push_back(std::move(message));
    }

    parsed = normalize_same_role_messages(std::move(parsed));
    normalize_tool_history(parsed);
    lower_messages(std::move(parsed), request);

    if (!request.messages.empty() && request.messages.back().role == ChatRole::Assistant) {
        const ChatTurn& final = request.messages.back();
        if (final.content.empty() || !final.reasoning_content.empty() ||
            !final.tool_calls.empty() ||
            std::any_of(final.content.begin(), final.content.end(),
                        [](const ContentPart& part) { return part.kind != ContentKind::Text; })) {
            bad_request("a final assistant prefill must contain only text", "messages",
                        "assistant_prefill_not_supported");
        }
        request.continuation = ninfer::PromptContinuationMode::ContinueFinalAssistant;
    }
}

} // namespace ninfer::serve
