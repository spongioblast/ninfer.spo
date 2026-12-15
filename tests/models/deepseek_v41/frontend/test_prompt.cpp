#include "models/deepseek_v41/frontend/frontend.h"
#include "models/deepseek_v41/frontend/prompt.h"
#include "models/deepseek_v41/frontend/tokenizer.h"

#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

namespace {

namespace fs = std::filesystem;
using Json   = nlohmann::json;
using ninfer::models::deepseek_v41::Frontend;
using ninfer::models::deepseek_v41::FrontendResources;
using ninfer::models::deepseek_v41::Tokenizer;

std::string read_file(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) { throw std::runtime_error("cannot read " + path.string()); }
    return std::string(std::istreambuf_iterator<char>(input), {});
}

fs::path fixture_dir() { return fs::path(NINFER_SOURCE_DIR) / "tests/models/deepseek_v41/frontend"; }

int mismatch(const std::string& name, const std::string& actual, const std::string& expected) {
    std::size_t index = 0;
    while (index < actual.size() && index < expected.size() && actual[index] == expected[index]) {
        ++index;
    }
    std::cerr << name << " diverges at byte " << index << " actual " << actual.size()
              << " expected " << expected.size() << '\n';
    const auto slice = [](const std::string& text, std::size_t at) {
        const auto begin = at > 80 ? at - 80 : 0;
        return text.substr(begin, 160);
    };
    std::cerr << "actual: " << slice(actual, index) << "\nexpected: " << slice(expected, index)
              << '\n';
    return 1;
}

} // namespace

int main() {
    const Tokenizer tokenizer(read_file(fs::path(NINFER_DEEPSEEK_OFFICIAL) / "tokenizer.json"));
    const Json official = Json::parse(read_file(fixture_dir() / "official_cases.json"));
    for (const auto& item : official) {
        const auto name = item.at("name").get<std::string>();
        const auto rendered =
            ninfer::models::deepseek_v41::render_official_case(item.at("case_json").get<std::string>(),
                                                               "chat");
        const auto& expected = item.at("expected").get<std::string>();
        if (rendered.text != expected) { return mismatch(name, rendered.text, expected); }
        const auto ids = tokenizer.encode(rendered.text);
        if (ids.size() != item.at("ids").size()) { return mismatch(name + " ids", {}, expected); }
        for (std::size_t index = 0; index < ids.size(); ++index) {
            if (ids[index] != item.at("ids")[index].get<ninfer::TokenId>()) {
                return mismatch(name + " id " + std::to_string(index), {}, expected);
            }
        }
        if (rendered.images.size() != item.at("images").size()) {
            return mismatch(name + " images", {}, expected);
        }
        for (std::size_t index = 0; index < rendered.images.size(); ++index) {
            if (rendered.images[index].locator != item.at("images")[index].get<std::string>()) {
                return mismatch(name + " locator", rendered.images[index].locator,
                                item.at("images")[index].get<std::string>());
            }
        }
    }

    const Json chat = Json::parse(read_file(fixture_dir() / "chat_cases.json"));
    for (const auto& item : chat) {
        const auto name = item.at("name").get<std::string>();
        const auto rendered =
            ninfer::models::deepseek_v41::render_chat_case(item.at("case_json").get<std::string>());
        const auto& expected = item.at("expected").get<std::string>();
        if (rendered.text != expected) { return mismatch(name, rendered.text, expected); }
        const auto ids = tokenizer.encode(rendered.text);
        if (ids.size() != item.at("ids").size()) { return mismatch(name + " ids", {}, expected); }
    }

    const Json templated = Json::parse(read_file(fixture_dir() / "template_cases.json"));
    for (const auto& item : templated) {
        const auto name = item.at("name").get<std::string>();
        const auto rendered = ninfer::models::deepseek_v41::render_template_case(
            item.at("case_json").get<std::string>());
        const auto& expected = item.at("expected").get<std::string>();
        if (rendered.text != expected) { return mismatch(name, rendered.text, expected); }
        const auto ids = tokenizer.encode(rendered.text);
        if (static_cast<int>(ids.size()) != item.at("ids").size()) {
            return mismatch(name + " ids", {}, expected);
        }
    }

    FrontendResources resources;
    resources.tokenizer_json = read_file(fs::path(NINFER_DEEPSEEK_OFFICIAL) / "tokenizer.json");
    resources.config_json    = read_file(fs::path(NINFER_DEEPSEEK_OFFICIAL) / "config.json");
    resources.generation_config_json = R"({"temperature": 1.0, "top_p": 1.0, "eos_token_id": 1})";
    Frontend frontend(std::move(resources));
    const auto& sampling = frontend.sampling_defaults();
    if (sampling.thinking.temperature != 1.0F || sampling.non_thinking.top_p != 1.0F ||
        sampling.thinking.top_k != 0) {
        std::cerr << "sampling defaults\n";
        return 1;
    }
    if (frontend.default_stop_policy().token_ids != std::vector<ninfer::TokenId>{1}) {
        std::cerr << "stop ids\n";
        return 1;
    }
    const auto caps = Frontend::capabilities();
    if (!caps.stream_tool_calls || !caps.tool_call_max_tokens || !caps.rewrite_tail ||
        caps.family != "deepseek_v41") {
        std::cerr << "capabilities\n";
        return 1;
    }
    std::cout << "official " << official.size() << " chat " << chat.size() << " template "
              << templated.size() << '\n';
    return 0;
}
