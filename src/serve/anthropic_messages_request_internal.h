#pragma once

// Shared by the Anthropic Messages request parsers. Not a public header.

#include "serve/anthropic_messages.h"
#include "serve/request_validation.h"

#include <optional>
#include <string>
#include <utility>

namespace ninfer::serve {

using Json = RequestJson;

constexpr std::size_t kMaxToolNameLength = 128;

enum class ParsePurpose {
    Messages,
    CountTokens,
};

inline const Json& require_object(const Json& body) {
    if (!body.is_object()) { bad_request("request body must be a JSON object"); }
    return body;
}

inline std::string require_string(const Json& object, const char* key, const char* param,
                           const char* description) {
    if (!object.contains(key) || !object.at(key).is_string()) {
        bad_request(std::string(description) + " must contain a string '" + key + "'", param);
    }
    return object.at(key).get<std::string>();
}

inline std::string require_block_type(const Json& block, const char* param) {
    if (!block.is_object() || !block.contains("type") || !block.at("type").is_string()) {
        bad_request("content blocks must be objects with a string 'type'", param);
    }
    return block.at("type").get<std::string>();
}

inline std::optional<CacheBoundary::Ttl> cache_boundary(const Json& value, const char* param) {
    if (!value.is_object() || !value.contains("cache_control") ||
        value.at("cache_control").is_null()) {
        return std::nullopt;
    }
    const Json& control = value.at("cache_control");
    if (!control.is_object()) {
        bad_request("cache_control must be an object", param, "invalid_cache_control");
    }
    if (!control.contains("type") || !control.at("type").is_string() ||
        control.at("type").get<std::string>() != "ephemeral") {
        bad_request("cache_control.type must be 'ephemeral'", param, "invalid_cache_control");
    }
    if (!control.contains("ttl") || control.at("ttl").is_null()) {
        return CacheBoundary::Ttl::FiveMinutes;
    }
    if (!control.at("ttl").is_string()) {
        bad_request("cache_control.ttl must be '5m' or '1h'", param, "invalid_cache_control");
    }
    const std::string ttl = control.at("ttl").get<std::string>();
    if (ttl == "5m") { return CacheBoundary::Ttl::FiveMinutes; }
    if (ttl == "1h") { return CacheBoundary::Ttl::OneHour; }
    bad_request("cache_control.ttl must be '5m' or '1h'", param, "invalid_cache_control");
}

inline CacheBoundary explicit_cache_boundary(CacheBoundary::Ttl ttl) {
    return CacheBoundary{.kind     = ninfer::PromptCacheMarkerKind::SharedStablePrefix,
                         .evidence = ninfer::SharedCandidateEvidence::ExplicitBoundary,
                         .ttl      = ttl};
}

inline std::string require_tool_name(const Json& object, const char* param) {
    if (!object.contains("name") || !object.at("name").is_string()) {
        bad_request("tool name must be a string", param);
    }
    std::string name = object.at("name").get<std::string>();
    if (!valid_tool_name(name, kMaxToolNameLength)) {
        bad_request("tool name must match [A-Za-z0-9_-]{1,128}", param);
    }
    return name;
}

void parse_system(const Json& body, GenerationRequest& request);
void parse_messages(const Json& body, GenerationRequest& request);
void lower_tools(const Json& body, GenerationRequest& request);

} // namespace ninfer::serve
