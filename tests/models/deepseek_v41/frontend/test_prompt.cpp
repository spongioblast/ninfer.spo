#include "models/deepseek_v41/frontend/frontend.h"
#include "models/deepseek_v41/frontend/prompt.h"
#include "models/deepseek_v41/frontend/tokenizer.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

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

// Frontiers read off the full encoding must equal encoding each prefix, every `stride`-th byte.
bool frontiers_match(const std::string& name, const Tokenizer& tokenizer,
                     const ninfer::models::deepseek_v41::RenderedPrompt& rendered,
                     const std::vector<ninfer::TokenId>& ids, std::size_t stride = 1) {
    std::vector<std::size_t> bytes = rendered.execution_bytes;
    if (rendered.rewrite_byte) { bytes.push_back(*rendered.rewrite_byte); }
    bytes.push_back(rendered.text.size() / 2);
    const auto fast = tokenizer.prefix_lengths(rendered.text, ids, bytes);
    for (std::size_t index = 0; index < bytes.size(); index += stride) {
        std::optional<std::uint32_t> slow;
        const std::size_t byte = bytes[index];
        if (byte >= rendered.text.size() || (static_cast<unsigned char>(rendered.text[byte]) & 0xC0U) != 0x80U) {
            const auto prefix = tokenizer.encode(std::string_view(rendered.text).substr(0, byte));
            if (prefix.size() <= ids.size() && std::equal(prefix.begin(), prefix.end(), ids.begin())) {
                slow = static_cast<std::uint32_t>(prefix.size());
            }
        }
        if (fast[index] != slow) {
            std::cerr << name << " frontier at byte " << bytes[index] << " fast "
                      << (fast[index] ? std::to_string(*fast[index]) : "none") << " slow "
                      << (slow ? std::to_string(*slow) : "none") << '\n';
            return false;
        }
    }
    return true;
}

std::string filler(std::uint32_t seed, std::size_t chars) {
    static const char* words[] = {"def ", "return ", "x < y", " && ", "for (int i = 0; i < n; ++i) {", "}\n",
                                  "\"path\": \"src/main.cpp\"", "  ", "\n\n", "Tool output: ok", "größe ",
                                  "\xe6\x95\xb0\xe6\x8d\xae ", "self.audio[i:j]", "# note\n", "<div>", "</div>", "\t", "0x1F "};
    std::string out;
    while (out.size() < chars) {
        seed = seed * 1664525U + 1013904223U;
        out += words[(seed >> 16) % (sizeof(words) / sizeof(words[0]))];
    }
    return out;
}

// A long agent chat (about 400 messages, 200k+ tokens) shaped like a tool round fixture.
std::string long_agent_case(const Json& chat) {
    Json base;
    for (const auto& item : chat) {
        if (item.at("name").get<std::string>().starts_with("tool_round")) {
            base = Json::parse(item.at("case_json").get<std::string>());
            break;
        }
    }
    Json call;
    Json result;
    for (const auto& message : base.at("messages")) {
        if (message.value("role", "") == "assistant" && message.contains("tool_calls") && call.is_null()) { call = message; }
        if (message.value("role", "") == "tool" && result.is_null()) { result = message; }
    }
    Json messages = Json::array();
    messages.push_back(base.at("messages").at(0));
    messages.push_back({{"role", "user"}, {"content", filler(1, 4000)}});
    for (std::uint32_t round = 0; round < 200; ++round) {
        Json step = call;
        step["content"]           = filler(round * 2 + 2, 600);
        step["reasoning_content"] = filler(round * 2 + 3, 400);
        messages.push_back(step);
        Json out       = result;
        out["content"] = filler(round * 2 + 4, 3200);
        messages.push_back(out);
    }
    base["messages"] = messages;
    base.erase("expected");
    return base.dump();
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
        if (!frontiers_match(name, tokenizer, rendered, ids)) { return 1; }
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
        if (!frontiers_match(name, tokenizer, rendered, ids)) { return 1; }
    }

    {
        const auto started  = std::chrono::steady_clock::now();
        const auto rendered = ninfer::models::deepseek_v41::render_chat_case(long_agent_case(chat));
        const auto rendered_at = std::chrono::steady_clock::now();
        const auto ids         = tokenizer.encode(rendered.text);
        const auto encoded_at  = std::chrono::steady_clock::now();
        std::vector<std::size_t> bytes = rendered.execution_bytes;
        const auto frontiers  = tokenizer.prefix_lengths(rendered.text, ids, bytes);
        const auto finished   = std::chrono::steady_clock::now();
        const auto ms = [](auto from, auto to) { return std::chrono::duration<double, std::milli>(to - from).count(); };
        const auto found = std::count_if(frontiers.begin(), frontiers.end(), [](const auto& f) { return f.has_value(); });
        std::cout << "long agent chat " << ids.size() << " tokens, " << bytes.size() << " execution bytes ("
                  << found << " frontiers): render " << ms(started, rendered_at) << " ms, encode "
                  << ms(rendered_at, encoded_at) << " ms, frontiers " << ms(encoded_at, finished) << " ms\n";
        if (ids.size() < 200000 || found < 400 || !frontiers_match("long agent chat", tokenizer, rendered, ids, 25)) {
            std::cerr << "long agent chat frontiers\n";
            return 1;
        }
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
        if (!frontiers_match(name, tokenizer, rendered, ids)) { return 1; }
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
