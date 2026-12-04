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

enum class ToolSelectionKind {
    Auto,
    None,
    Any,
    Named,
};

struct ToolSelection {
    ToolSelectionKind kind = ToolSelectionKind::Auto;
    std::string name;
    bool disable_parallel = false;
};

ToolSelection parse_tool_choice(const Json& body) {
    ToolSelection result;
    if (!body.contains("tool_choice") || body.at("tool_choice").is_null()) { return result; }
    const Json& choice = body.at("tool_choice");
    if (!choice.is_object() || !choice.contains("type") || !choice.at("type").is_string()) {
        bad_request("tool_choice must be an object with a string type", "tool_choice");
    }
    const std::string type = choice.at("type").get<std::string>();
    if (type == "auto") {
        result.kind = ToolSelectionKind::Auto;
    } else if (type == "none") {
        result.kind = ToolSelectionKind::None;
    } else if (type == "any") {
        result.kind = ToolSelectionKind::Any;
    } else if (type == "tool") {
        result.kind = ToolSelectionKind::Named;
        result.name = require_tool_name(choice, "tool_choice");
    } else {
        bad_request("unsupported tool_choice type: " + type, "tool_choice");
    }
    result.disable_parallel = optional_bool(choice, "disable_parallel_tool_use", false);
    return result;
}

enum class ToolSource {
    UserDefined,
    AnthropicProvided,
    Toolset,
};

struct ParsedTool {
    ToolDefinition definition;
    ToolSource source = ToolSource::UserDefined;
    std::string source_type;
    bool defer_loading = false;
    std::optional<std::vector<std::string>> allowed_callers;
};

std::vector<ParsedTool> parse_tool_definitions(const Json& body) {
    std::vector<ParsedTool> result;
    if (!body.contains("tools") || body.at("tools").is_null()) { return result; }
    if (!body.at("tools").is_array()) { bad_request("tools must be an array", "tools"); }
    std::unordered_set<std::string> names;
    std::size_t source_index = 0;
    for (const Json& item : body.at("tools")) {
        if (!item.is_object()) { bad_request("tools entries must be objects", "tools"); }
        ParsedTool parsed;
        parsed.definition.schema_param =
            "tools/" + std::to_string(source_index++) + "/input_schema";
        if (item.contains("type") && !item.at("type").is_null()) {
            if (!item.at("type").is_string()) {
                bad_request("tool type must be a string or null", "tools");
            }
            parsed.source_type = item.at("type").get<std::string>();
            if (parsed.source_type == "custom") {
                parsed.source = ToolSource::UserDefined;
            } else if (parsed.source_type == "toolset") {
                parsed.source = ToolSource::Toolset;
            } else {
                parsed.source = ToolSource::AnthropicProvided;
            }
        }

        if (parsed.source == ToolSource::UserDefined) {
            parsed.definition.name = require_tool_name(item, "tools");
            if (!names.insert(parsed.definition.name).second) {
                bad_request("duplicate tool name: " + parsed.definition.name, "tools");
            }
            if (item.contains("description") && !item.at("description").is_null()) {
                if (!item.at("description").is_string()) {
                    bad_request("tool description must be a string", "tools");
                }
                parsed.definition.description = item.at("description").get<std::string>();
            }
            if (!item.contains("input_schema") || !item.at("input_schema").is_object()) {
                bad_request("tool input_schema must be a JSON object", "tools");
            }
            parsed.definition.input_schema_json = item.at("input_schema").dump();
            if (item.contains("input_examples") && !item.at("input_examples").is_null()) {
                if (!item.at("input_examples").is_array()) {
                    bad_request("tool input_examples must be an array", "tools");
                }
                parsed.definition.input_examples_json = item.at("input_examples").dump();
            }
            if (const auto ttl = cache_boundary(item, "tools")) {
                parsed.definition.cache_boundary_after = explicit_cache_boundary(*ttl);
            }
        } else if (item.contains("name") && item.at("name").is_string()) {
            parsed.definition.name = item.at("name").get<std::string>();
        }

        if (item.contains("strict") && !item.at("strict").is_null()) {
            if (!item.at("strict").is_boolean()) {
                bad_request("tool strict must be a boolean", "tools");
            }
            parsed.definition.strict = item.at("strict").get<bool>();
        }
        if (item.contains("defer_loading") && !item.at("defer_loading").is_null()) {
            if (!item.at("defer_loading").is_boolean()) {
                bad_request("tool defer_loading must be a boolean", "tools");
            }
            parsed.defer_loading = item.at("defer_loading").get<bool>();
        }
        if (item.contains("eager_input_streaming") && !item.at("eager_input_streaming").is_null() &&
            !item.at("eager_input_streaming").is_boolean()) {
            bad_request("tool eager_input_streaming must be a boolean", "tools");
        }
        if (item.contains("allowed_callers") && !item.at("allowed_callers").is_null()) {
            if (!item.at("allowed_callers").is_array()) {
                bad_request("tool allowed_callers must be an array", "tools");
            }
            parsed.allowed_callers.emplace();
            for (const Json& caller : item.at("allowed_callers")) {
                if (!caller.is_string()) {
                    bad_request("tool allowed_callers entries must be strings", "tools");
                }
                parsed.allowed_callers->push_back(caller.get<std::string>());
            }
        }
        result.push_back(std::move(parsed));
    }
    return result;
}

} // namespace

void lower_tools(const Json& body, GenerationRequest& request) {
    const ToolSelection selection       = parse_tool_choice(body);
    std::vector<ParsedTool> definitions = parse_tool_definitions(body);
    const auto named                    = [&](const ParsedTool& tool) {
        return tool.definition.name == selection.name;
    };

    if (selection.kind == ToolSelectionKind::Named) {
        if (std::none_of(definitions.begin(), definitions.end(), named)) {
            bad_request("tool_choice references unknown tool: " + selection.name, "tool_choice");
        }
        request.tool_choice.allowed_names = std::vector<std::string>{selection.name};
    }
    if (selection.kind == ToolSelectionKind::Any) {
        if (definitions.empty()) { bad_request("tool_choice requires tools", "tool_choice"); }
    }

    request.tool_choice.mode     = selection.kind == ToolSelectionKind::None ? ToolChoiceMode::None
                                   : selection.kind == ToolSelectionKind::Auto
                                       ? ToolChoiceMode::Auto
                                       : ToolChoiceMode::Required;
    request.tool_choice.parallel = !selection.disable_parallel;
    if (selection.kind == ToolSelectionKind::None) {
        for (ParsedTool& tool : definitions) {
            if (tool.source == ToolSource::UserDefined) {
                request.tools.push_back(std::move(tool.definition));
            }
        }
        return;
    }

    for (ParsedTool& tool : definitions) {
        if (tool.source == ToolSource::Toolset) {
            bad_request("Anthropic toolsets require a tool loader that NInfer does not provide",
                        "tools", "toolsets_not_supported");
        }
        if (tool.source == ToolSource::AnthropicProvided) {
            bad_request("Anthropic-provided tool type '" + tool.source_type +
                            "' requires its predefined prompt schema or server executor, which "
                            "NInfer does not provide",
                        "tools", "anthropic_tools_not_supported");
        }
        if (tool.defer_loading) {
            bad_request("defer_loading=true requires a deferred tool loader that NInfer does not "
                        "provide",
                        "tools", "deferred_tools_not_supported");
        }
        if (tool.allowed_callers &&
            std::find(tool.allowed_callers->begin(), tool.allowed_callers->end(), "direct") ==
                tool.allowed_callers->end()) {
            bad_request("tool allowed_callers excludes direct model calls, and NInfer provides no "
                        "alternate caller",
                        "tools", "tool_caller_not_supported");
        }
        request.tools.push_back(std::move(tool.definition));
    }
}

} // namespace ninfer::serve
