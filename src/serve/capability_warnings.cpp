#include "serve/capability_warnings.h"

#include <string>
#include <string_view>
#include <vector>

namespace ninfer::serve {

std::vector<std::string>
unsupported_model_flag_warnings(const ServeOptions& options,
                                const ninfer::ModelCapabilities& capabilities,
                                bool tool_call_max_tokens) {
    const ServeOptions defaults;
    const std::string_view family =
        capabilities.family.empty() ? std::string_view{"this model"} : capabilities.family;
    std::vector<std::string> warnings;
    const auto add = [&](bool requested, bool supported, std::string_view flag) {
        if (!requested || supported) { return; }
        warnings.push_back("warning: " + std::string(flag) + " has no effect for " +
                           std::string(family) + "; ignored");
    };
    add(options.stream_tool_calls != defaults.stream_tool_calls, capabilities.stream_tool_calls,
        "--stream-tool-calls");
    add(options.keep_awake_after_ms != defaults.keep_awake_after_ms, capabilities.keep_awake,
        "--keep-awake-after-ms");
    add(options.keep_awake_every_ms != defaults.keep_awake_every_ms, capabilities.keep_awake,
        "--keep-awake-every-ms");
    add(options.keep_awake_burst_ms != defaults.keep_awake_burst_ms, capabilities.keep_awake,
        "--keep-awake-burst-ms");
    add(options.context_cache.rewrite_tail_frontiers !=
            defaults.context_cache.rewrite_tail_frontiers,
        capabilities.rewrite_tail, "--rewrite-tail");
    add(tool_call_max_tokens, capabilities.tool_call_max_tokens, "tool_call_max_tokens");
    return warnings;
}

} // namespace ninfer::serve
