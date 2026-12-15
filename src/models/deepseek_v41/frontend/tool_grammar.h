#pragma once

#include "ninfer/types.h"
#include "text/grammar.h"

#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::deepseek_v41 {

// The DSML opener a required tool choice appends to the prompt. The grammar starts with the
// same bytes, so generation continues at the parameters.
[[nodiscard]] std::string tool_prefill(const std::optional<std::string>& forced_name);

// JSON schema / JSON object, or a DSML tool grammar, after reasoning closes. Empty when the
// request does not constrain output. Tool parameter values use string="true" raw text for a
// string schema and string="false" JSON for every other schema.
[[nodiscard]] std::unique_ptr<text::GrammarSession>
compile_output_grammar(text::GrammarCompiler& compiler, const std::vector<std::string>& tool_jsons,
                       const std::optional<OutputConstraint>& constraint, const ToolChoice& choice,
                       std::string_view reasoning_close, std::string_view continuation);

} // namespace ninfer::models::deepseek_v41
