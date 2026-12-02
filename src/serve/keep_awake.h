#pragma once

// POST /v1/keep_awake (an extension): {"for_ms": 15000, "every_ms": 500, "burst_ms": 30}.
// for_ms 0 ends the keep-awake in force. The answer is the state afterwards.

#include "serve/request_json.h"

#include <ninfer/types.h>

#include <nlohmann/json.hpp>

namespace ninfer::serve {

inline constexpr int kKeepAwakeMaxForMs   = 600'000;
inline constexpr int kKeepAwakeMinEveryMs = 10;
inline constexpr int kKeepAwakeMaxEveryMs = 60'000;
inline constexpr int kKeepAwakeMaxBurstMs = 1'000;

[[nodiscard]] ninfer::KeepAwake parse_keep_awake(const RequestJson& body);
[[nodiscard]] nlohmann::json keep_awake_json(const ninfer::KeepAwakeState& state);

} // namespace ninfer::serve
