#include "models/registry.h"

#include <stdexcept>
#include <string>

namespace ninfer::models {

Architecture resolve_architecture(std::string_view architecture, std::string_view model_type) {
    if (architecture == "Qwen3_5ForCausalLM" && model_type == "qwen3_5_text") {
        return Architecture::Qwen3_5;
    }
    if (architecture == "Qwen3_5MoeForCausalLM" && model_type == "qwen3_5_moe_text") {
        return Architecture::Qwen3_5Moe;
    }
    if (architecture == "Qwen3_8FlashNextForCausalLM" && model_type == "qwen3_8_flash_next_text") {
        return Architecture::Qwen3_8FlashNext;
    }
    if (architecture == "Gemma4ForCausalLM" && model_type == "gemma4_text") {
        return Architecture::Gemma4;
    }
    if (architecture == "DeepseekV41ForCausalLM" && model_type == "deepseek_v41") {
        return Architecture::DeepSeekV41;
    }
    throw std::invalid_argument("unsupported architecture/config pair " +
                                std::string(architecture) + "/" + std::string(model_type));
}

std::string_view architecture_name(Architecture architecture) noexcept {
    switch (architecture) {
    case Architecture::Qwen3_5:
        return "Qwen3_5ForCausalLM";
    case Architecture::Qwen3_5Moe:
        return "Qwen3_5MoeForCausalLM";
    case Architecture::Qwen3_8FlashNext:
        return "Qwen3_8FlashNextForCausalLM";
    case Architecture::Gemma4:
        return "Gemma4ForCausalLM";
    case Architecture::DeepSeekV41:
        return "DeepseekV41ForCausalLM";
    }
    return {};
}

} // namespace ninfer::models
