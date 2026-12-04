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

void parse_thinking(const Json& body, GenerationRequest& request, ParsePurpose purpose,
                    int effective_max_tokens) {
    if (!body.contains("thinking") || body.at("thinking").is_null()) { return; }
    const Json& thinking = body.at("thinking");
    if (!thinking.is_object() || !thinking.contains("type") || !thinking.at("type").is_string()) {
        bad_request("thinking must be an object with a string type", "thinking");
    }
    const std::string type = thinking.at("type").get<std::string>();
    if (type == "disabled") {
        request.enable_thinking = false;
    } else if (type == "adaptive") {
        request.enable_thinking = true;
    } else if (type == "enabled") {
        request.enable_thinking         = true;
        const std::optional<int> budget = optional_int(thinking, "budget_tokens");
        if (!budget || *budget < 1024) {
            bad_request("thinking.budget_tokens must be an integer of at least 1024", "thinking");
        }
        if (purpose == ParsePurpose::Messages && *budget >= effective_max_tokens) {
            bad_request("thinking.budget_tokens must be less than max_tokens", "thinking");
        }
        request.thinking_budget = static_cast<std::uint32_t>(*budget);
    } else {
        bad_request("thinking.type must be 'disabled', 'adaptive', or 'enabled'", "thinking");
    }

    if (thinking.contains("display") && !thinking.at("display").is_null()) {
        if (!thinking.at("display").is_string()) {
            bad_request("thinking.display must be 'summarized' or 'omitted'", "thinking");
        }
        const std::string display = thinking.at("display").get<std::string>();
        if (display != "summarized" && display != "omitted") {
            bad_request("thinking.display must be 'summarized' or 'omitted'", "thinking");
        }
        if (type == "disabled") {
            bad_request("thinking.display is valid only when thinking is adaptive or enabled",
                        "thinking");
        }
        if (purpose == ParsePurpose::Messages && display == "omitted") {
            bad_request("thinking.display='omitted' requires encrypted hidden-reasoning restore "
                        "semantics that NInfer does not provide",
                        "thinking", "thinking_display_not_supported");
        }
    }
}

void parse_effort(const Json& body, GenerationRequest& request, ParsePurpose purpose) {
    if (!body.contains("output_config") || body.at("output_config").is_null()) { return; }
    const Json& config = body.at("output_config");
    if (!config.is_object()) { bad_request("output_config must be an object", "output_config"); }
    if (purpose == ParsePurpose::Messages && config.contains("format") &&
        !config.at("format").is_null()) {
        parse_json_output_format(config["format"], request, "output_config.format",
                                 JsonFormatProtocol::Anthropic);
    }
    if (!config.contains("effort") || config.at("effort").is_null()) { return; }
    if (!config.at("effort").is_string()) {
        bad_request("output_config.effort must be a string", "output_config.effort");
    }
    const std::string value = config.at("effort").get<std::string>();
    const auto effort       = parse_requested_reasoning_effort(value);
    if (!effort) {
        bad_request("output_config.effort is not a recognized effort value",
                    "output_config.effort");
    }
    request.reasoning_effort = *effort;
}

void parse_generation_fields(const Json& body, GenerationRequest& request) {
    if (body.contains("stop_sequences") && !body.at("stop_sequences").is_null()) {
        if (!body.at("stop_sequences").is_array()) {
            bad_request("stop_sequences must be an array of strings", "stop_sequences");
        }
        for (const Json& value : body.at("stop_sequences")) {
            if (!value.is_string() || value.get<std::string>().empty()) {
                bad_request("stop_sequences entries must be non-empty strings", "stop_sequences");
            }
            request.stop_strings.push_back(value.get<std::string>());
        }
    }

    request.sampling.temperature = optional_number(body, "temperature");
    request.sampling.top_p       = optional_number(body, "top_p");
    request.sampling.top_k       = optional_int(body, "top_k");
    if (request.sampling.temperature &&
        (*request.sampling.temperature < 0.0 || *request.sampling.temperature > 1.0)) {
        bad_request("temperature must be in [0,1]", "temperature");
    }
    if (request.sampling.top_p &&
        (*request.sampling.top_p < 0.0 || *request.sampling.top_p > 1.0)) {
        bad_request("top_p must be in [0,1]", "top_p");
    }
    if (request.sampling.top_k && (*request.sampling.top_k < 0 || *request.sampling.top_k > 20)) {
        bad_request("top_k must be in [0,20]", "top_k");
    }
}

std::string parse_model(const Json& body) {
    if (!body.contains("model") || !body.at("model").is_string() ||
        body.at("model").get<std::string>().empty()) {
        bad_request("missing required field: model", "model");
    }
    return body.at("model").get<std::string>();
}

void apply_anthropic_prompt_cache_policy(const Json& body, GenerationRequest& request) {
    std::vector<std::optional<CacheBoundary>*> explicit_boundaries;
    for (ToolDefinition& tool : request.tools) {
        if (tool.cache_boundary_after) {
            explicit_boundaries.push_back(&tool.cache_boundary_after);
        }
    }
    for (ChatTurn& turn : request.messages) {
        for (ContentPart& part : turn.content) {
            if (part.cache_boundary_after) {
                explicit_boundaries.push_back(&part.cache_boundary_after);
            }
        }
        if (turn.cache_boundary_after) {
            explicit_boundaries.push_back(&turn.cache_boundary_after);
        }
    }
    if (explicit_boundaries.size() > kMaximumExplicitPromptCacheMarkers) {
        bad_request("at most four block-level cache_control breakpoints are supported per request",
                    "cache_control", "too_many_cache_breakpoints");
    }

    const std::optional<CacheBoundary::Ttl> automatic_ttl = cache_boundary(body, "cache_control");
    if (!automatic_ttl) { return; }
    request.allow_engine_automatic_shared_prefixes = false;

    std::optional<CacheBoundary>* automatic_target = nullptr;
    for (auto turn = request.messages.rbegin(); turn != request.messages.rend(); ++turn) {
        if (!turn->tool_calls.empty()) {
            automatic_target = &turn->cache_boundary_after;
            break;
        }
        if (!turn->content.empty()) {
            automatic_target = &turn->content.back().cache_boundary_after;
            break;
        }
    }
    if (automatic_target == nullptr && !request.tools.empty()) {
        automatic_target = &request.tools.back().cache_boundary_after;
    }
    if (automatic_target == nullptr) { return; }

    if (*automatic_target) {
        if (automatic_target->value().ttl != *automatic_ttl) {
            bad_request("request-level cache_control and the final block-level cache_control "
                        "target the same boundary with different ttl values",
                        "cache_control", "conflicting_cache_ttl");
        }
        automatic_target->value().evidence |= ninfer::SharedCandidateEvidence::RequestedAutomatic;
        return;
    }
    if (explicit_boundaries.size() == kMaximumExplicitPromptCacheMarkers) {
        bad_request("request-level cache_control needs a fifth distinct cache write after four "
                    "block-level breakpoints",
                    "cache_control", "too_many_cache_breakpoints");
    }
    *automatic_target =
        CacheBoundary{.kind     = ninfer::PromptCacheMarkerKind::SharedStablePrefix,
                      .evidence = ninfer::SharedCandidateEvidence::RequestedAutomatic,
                      .ttl      = *automatic_ttl};
}

void parse_common_prompt(const Json& body, GenerationRequest& request, ParsePurpose purpose,
                         int effective_max_tokens) {
    lower_tools(body, request);
    parse_system(body, request);
    parse_messages(body, request);
    parse_thinking(body, request, purpose, effective_max_tokens);
    parse_effort(body, request, purpose);
    apply_anthropic_prompt_cache_policy(body, request);
    if (body.contains("container") && !body.at("container").is_null()) {
        bad_request("container requires an external execution environment that NInfer does not "
                    "provide",
                    "container", "container_not_supported");
    }
    if (body.contains("chat_template_kwargs") && !body.at("chat_template_kwargs").is_null()) {
        if (!body.at("chat_template_kwargs").is_object())
            bad_request("chat_template_kwargs must be an object", "chat_template_kwargs");
        request.chat_template_kwargs_json = body.at("chat_template_kwargs").dump();
    }
    if (body.contains("preserve_thinking") && !body.at("preserve_thinking").is_null()) {
        if (!body.at("preserve_thinking").is_boolean()) {
            bad_request("preserve_thinking must be a boolean", "preserve_thinking");
        }
        request.preserve_thinking = body.at("preserve_thinking").get<bool>();
    }
}

} // namespace

AnthropicMessagesRequest parse_anthropic_messages_request(const Json& body,
                                                          const RequestLimits& limits) {
    require_object(body);
    AnthropicMessagesRequest result;
    result.model                           = parse_model(body);
    result.generation.tool_name_max_length = kMaxToolNameLength;
    result.stream                          = optional_bool(body, "stream", false);

    const std::optional<int> max_tokens = optional_int(body, "max_tokens");
    if (max_tokens) {
        result.output_tokens_explicit = true;
        if (*max_tokens == 0) {
            bad_request("max_tokens=0 requires a completed cache prewarm lifecycle that NInfer "
                        "does not provide",
                        "max_tokens", "cache_prewarm_not_supported");
        }
        if (*max_tokens < 0) { bad_request("max_tokens must be positive", "max_tokens"); }
        result.generation.max_tokens = *max_tokens;
    } else {
        result.generation.max_tokens = limits.default_max_tokens;
    }

    parse_common_prompt(body, result.generation, ParsePurpose::Messages,
                        result.generation.max_tokens);
    parse_generation_fields(body, result.generation);
    parse_structured_outputs(body, result.generation);
    parse_activation_fields(body, result.generation);
    return result;
}

AnthropicCountTokensRequest parse_anthropic_count_tokens_request(const Json& body) {
    require_object(body);
    AnthropicCountTokensRequest result;
    result.model                           = parse_model(body);
    result.generation.tool_name_max_length = kMaxToolNameLength;
    parse_common_prompt(body, result.generation, ParsePurpose::CountTokens,
                        std::numeric_limits<int>::max());
    return result;
}

} // namespace ninfer::serve
