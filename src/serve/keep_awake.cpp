#include "serve/keep_awake.h"

#include "serve/request_validation.h"

#include <optional>
#include <string>

namespace ninfer::serve {
namespace {

int bounded(const RequestJson& body, const char* key, int fallback, int low, int high) {
    const std::optional<int> value = optional_int(body, key);
    if (!value) { return fallback; }
    if (*value < low || *value > high) {
        bad_request(std::string(key) + " must be from " + std::to_string(low) + " to " +
                        std::to_string(high),
                    key);
    }
    return *value;
}

} // namespace

ninfer::KeepAwake parse_keep_awake(const RequestJson& body) {
    if (!body.is_object()) { bad_request("the body must be a JSON object"); }
    if (!body.contains("for_ms")) { bad_request("for_ms is required", "for_ms"); }
    ninfer::KeepAwake request;
    request.duration = std::chrono::milliseconds(
        bounded(body, "for_ms", 0, 0, kKeepAwakeMaxForMs));
    request.every = std::chrono::milliseconds(
        bounded(body, "every_ms", 500, kKeepAwakeMinEveryMs, kKeepAwakeMaxEveryMs));
    request.burst =
        std::chrono::milliseconds(bounded(body, "burst_ms", 30, 1, kKeepAwakeMaxBurstMs));
    return request;
}

nlohmann::json keep_awake_json(const ninfer::KeepAwakeState& state) {
    return {{"supported", state.supported},
            {"remaining_ms", state.remaining.count()},
            {"bursts", state.bursts}};
}

} // namespace ninfer::serve
