#pragma once

#include <string_view>

namespace ninfer {

// Which serve flags a loaded model family actually implements. The server warns and ignores a
// startup flag the family does not report. `family` is the short name used in that warning.
struct ModelCapabilities {
    std::string_view family;
    bool keep_awake            = false;
    bool stream_tool_calls     = false;
    bool tool_call_max_tokens  = false;
    bool rewrite_tail          = false;
    bool vision                = false;
    bool reasoning_effort      = false;
};

} // namespace ninfer
