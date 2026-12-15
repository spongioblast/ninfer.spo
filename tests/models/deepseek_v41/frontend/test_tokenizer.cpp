#include "models/deepseek_v41/frontend/tokenizer.h"

#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

namespace fs = std::filesystem;
using Json   = nlohmann::json;

std::string read_file(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) { throw std::runtime_error("cannot read " + path.string()); }
    return std::string(std::istreambuf_iterator<char>(input), {});
}

fs::path fixture_dir() { return fs::path(NINFER_SOURCE_DIR) / "tests/models/deepseek_v41/frontend"; }

int fail(const std::string& message) {
    std::cerr << message << '\n';
    return 1;
}

} // namespace

int main() {
    try {
    const auto tokenizer_path = fs::path(NINFER_DEEPSEEK_OFFICIAL) / "tokenizer.json";
    const ninfer::models::deepseek_v41::Tokenizer tokenizer(read_file(tokenizer_path));
    const auto markers = ninfer::models::deepseek_v41::MarkerIds::resolve(tokenizer);
    if (markers.bos != 0 || markers.eos != 1 || markers.pad != 2) {
        return fail("bos/eos/pad ids are not 0/1/2");
    }

    const Json encoded = Json::parse(read_file(fixture_dir() / "tokenizer_cases.json"));
    for (const auto& item : encoded) {
        const auto text = item.at("text").get<std::string>();
        const auto ids  = tokenizer.encode(text);
        const auto& expected = item.at("ids");
        if (ids.size() != expected.size()) {
            return fail("encode length " + item.at("text").dump());
        }
        for (std::size_t index = 0; index < ids.size(); ++index) {
            if (ids[index] != expected[index].get<ninfer::TokenId>()) {
                return fail("encode id " + std::to_string(index) + " of " + text);
            }
        }
        if (tokenizer.decode(ids) != item.at("decoded").get<std::string>()) {
            return fail("decode " + text);
        }
        ninfer::models::deepseek_v41::Tokenizer::StreamDecoder stream(tokenizer);
        std::string streamed;
        for (const auto id : ids) { streamed += stream.push(id); }
        streamed += stream.finish();
        if (streamed != item.at("decoded").get<std::string>()) { return fail("stream " + text); }
    }

    const Json words = Json::parse(read_file(fixture_dir() / "pretokenizer_cases.json"));
    for (const auto& item : words) {
        const auto text = item.at("text").get<std::string>();
        const auto ends = tokenizer.pretoken_ends(text);
        const auto& expected = item.at("word_ends");
        if (ends.size() != expected.size()) { return fail("word count " + text); }
        for (std::size_t index = 0; index < ends.size(); ++index) {
            if (ends[index] != expected[index].get<std::size_t>()) {
                return fail("word end " + std::to_string(index) + " of " + text);
            }
        }
    }
    std::cout << "tokenizer cases " << encoded.size() << " words " << words.size() << '\n';
    return 0;
    } catch (const std::exception& error) {
        std::cerr << "exception: " << error.what() << '\n';
        return 1;
    }
}
