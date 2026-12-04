#pragma once

#include "ninfer/types/capabilities.h"
#include "serve/serve_options.h"

#include <string>
#include <vector>

namespace ninfer::serve {

// Startup flags in `options` that `capabilities` does not implement. One string per flag,
// in flag order. `tool_call_max_tokens` is a request field, not a startup flag; pass true
// only when a request set it. Warnings do not reject the process.
[[nodiscard]] std::vector<std::string>
unsupported_model_flag_warnings(const ServeOptions& options,
                                const ninfer::ModelCapabilities& capabilities,
                                bool tool_call_max_tokens = false);

} // namespace ninfer::serve
