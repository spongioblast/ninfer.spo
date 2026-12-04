#include "serve/capability_warnings.h"

#include <iostream>
#include <string>
#include <vector>

namespace {

using ninfer::ModelCapabilities;
using ninfer::serve::ServeOptions;
using ninfer::serve::unsupported_model_flag_warnings;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

const ModelCapabilities kQwen{.family = "qwen3_5"};
const ModelCapabilities kGemma{
    .family = "gemma4", .keep_awake = true, .tool_call_max_tokens = true};
const ModelCapabilities kFlash{.family            = "qwen3_8_flash_next",
                               .keep_awake        = true,
                               .stream_tool_calls = true,
                               .rewrite_tail      = true};

} // namespace

int main() {
    int failures = 0;
    const ServeOptions defaults;
    failures += check(unsupported_model_flag_warnings(defaults, kQwen).empty(),
                      "default options warned for qwen3_5");
    failures += check(unsupported_model_flag_warnings(defaults, kGemma).empty(),
                      "default options warned for gemma4");
    failures += check(unsupported_model_flag_warnings(defaults, kFlash).empty(),
                      "default options warned for flash-next");

    ServeOptions rewrite;
    rewrite.context_cache.rewrite_tail_frontiers = 12;
    const std::vector<std::string> gemma_rewrite =
        unsupported_model_flag_warnings(rewrite, kGemma);
    failures += check(gemma_rewrite.size() == 1 &&
                          gemma_rewrite[0] ==
                              "warning: --rewrite-tail has no effect for gemma4; ignored",
                      "gemma4 rewrite-tail warning mismatch");
    failures += check(unsupported_model_flag_warnings(rewrite, kFlash).empty(),
                      "flash-next warned for a rewrite tail it implements");

    ServeOptions awake;
    awake.keep_awake_after_ms = 60000;
    awake.keep_awake_every_ms = 250;
    awake.keep_awake_burst_ms = 40;
    awake.stream_tool_calls   = true;
    awake.context_cache.rewrite_tail_frontiers = 12;
    const std::vector<std::string> qwen =
        unsupported_model_flag_warnings(awake, kQwen, true);
    const std::vector<std::string> expected = {
        "warning: --stream-tool-calls has no effect for qwen3_5; ignored",
        "warning: --keep-awake-after-ms has no effect for qwen3_5; ignored",
        "warning: --keep-awake-every-ms has no effect for qwen3_5; ignored",
        "warning: --keep-awake-burst-ms has no effect for qwen3_5; ignored",
        "warning: --rewrite-tail has no effect for qwen3_5; ignored",
        "warning: tool_call_max_tokens has no effect for qwen3_5; ignored",
    };
    failures += check(qwen == expected, "qwen3_5 did not warn once per unsupported flag");

    const std::vector<std::string> gemma = unsupported_model_flag_warnings(awake, kGemma, true);
    const std::vector<std::string> gemma_expected = {
        "warning: --stream-tool-calls has no effect for gemma4; ignored",
        "warning: --rewrite-tail has no effect for gemma4; ignored",
    };
    failures += check(gemma == gemma_expected,
                      "gemma4 warned for keep-awake or tool_call_max_tokens");

    const std::vector<std::string> flash = unsupported_model_flag_warnings(awake, kFlash, true);
    failures += check(flash.size() == 1 &&
                          flash[0] ==
                              "warning: tool_call_max_tokens has no effect for qwen3_8_flash_next; ignored",
                      "flash-next warned for a flag it implements");
    failures += check(unsupported_model_flag_warnings(awake, kFlash).empty(),
                      "startup flags warned for flash-next without a request field");

    ServeOptions every;
    every.keep_awake_every_ms = 250;
    const std::vector<std::string> every_only = unsupported_model_flag_warnings(every, kQwen);
    failures += check(every_only.size() == 1 &&
                          every_only[0] ==
                              "warning: --keep-awake-every-ms has no effect for qwen3_5; ignored",
                      "a non-default keep-awake interval was silent");
    failures += check(unsupported_model_flag_warnings(every, kGemma).empty(),
                      "gemma4 warned for a keep-awake interval");
    return failures == 0 ? 0 : 1;
}
