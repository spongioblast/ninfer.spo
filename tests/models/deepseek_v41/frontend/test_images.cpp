#include "core/sha256.h"
#include "models/deepseek_v41/frontend/frontend.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace fs = std::filesystem;
using Json   = nlohmann::json;
using ninfer::ChatMessage;
using ninfer::ChatRole;
using ninfer::ImageResizePolicy;
using ninfer::MediaKind;
using ninfer::MessagePart;
using ninfer::MessagePartKind;
using ninfer::OwnedMedia;
using ninfer::PreparationControl;
using ninfer::PromptInput;
using ninfer::RequestError;
using ninfer::RequestErrorKind;
using ninfer::TokenId;
using ninfer::models::deepseek_v41::Frontend;
using ninfer::models::deepseek_v41::FrontendResources;

std::string read_file(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) { throw std::runtime_error("cannot read " + path.string()); }
    return std::string(std::istreambuf_iterator<char>(input), {});
}

int decode_digit(char symbol) {
    if (symbol >= 'A' && symbol <= 'Z') { return symbol - 'A'; }
    if (symbol >= 'a' && symbol <= 'z') { return symbol - 'a' + 26; }
    if (symbol >= '0' && symbol <= '9') { return symbol - '0' + 52; }
    if (symbol == '+') { return 62; }
    if (symbol == '/') { return 63; }
    return -1;
}

std::vector<std::uint8_t> decode_base64(std::string_view text) {
    std::vector<std::uint8_t> out;
    int buffer = 0;
    int bits   = 0;
    for (const char symbol : text) {
        if (symbol == '=' || symbol == '\n' || symbol == '\r') { continue; }
        const int digit = decode_digit(symbol);
        if (digit < 0) { throw std::runtime_error("bad base64"); }
        buffer = (buffer << 6) | digit;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<std::uint8_t>((buffer >> bits) & 0xff));
        }
    }
    return out;
}

PromptInput prompt_with(const std::vector<std::vector<std::uint8_t>>& images, ImageResizePolicy policy) {
    PromptInput input;
    ChatMessage message;
    message.role = ChatRole::User;
    MessagePart lead;
    lead.kind = MessagePartKind::Text;
    lead.text = "left ";
    message.parts.push_back(std::move(lead));
    for (std::size_t index = 0; index < images.size(); ++index) {
        if (index > 0) {
            MessagePart gap;
            gap.kind = MessagePartKind::Text;
            gap.text = " mid ";
            message.parts.push_back(std::move(gap));
        }
        MessagePart media;
        media.kind                = MessagePartKind::Media;
        media.media.kind          = MediaKind::Image;
        media.media.bytes         = images[index];
        media.media.media_type    = "image/png";
        media.media.source_name   = "image";
        media.media.image_resize_policy = policy;
        message.parts.push_back(std::move(media));
    }
    MessagePart tail;
    tail.kind = MessagePartKind::Text;
    tail.text = " right";
    message.parts.push_back(std::move(tail));
    input.messages.push_back(std::move(message));
    return input;
}

PromptInput text_only() {
    PromptInput input;
    ChatMessage message;
    message.role = ChatRole::User;
    MessagePart part;
    part.kind = MessagePartKind::Text;
    part.text = "Hello";
    message.parts.push_back(std::move(part));
    input.messages.push_back(std::move(message));
    return input;
}

int fail(const std::string& name, const std::string& detail) {
    std::cerr << name << ": " << detail << '\n';
    return 1;
}

Frontend make_frontend(const std::string& tokenizer, std::string config) {
    FrontendResources resources;
    resources.tokenizer_json = tokenizer;
    resources.config_json    = std::move(config);
    return Frontend(std::move(resources));
}

int check_case(Frontend& frontend, const Json& item) {
    const auto name = item.at("name").get<std::string>();
    const TokenId image_id = item.at("image_token_id").get<TokenId>();
    std::vector<std::vector<std::uint8_t>> images;
    for (const auto& image : item.at("images")) {
        images.push_back(decode_base64(image.at("png_base64").get<std::string>()));
    }
    PromptInput input = prompt_with(images, ImageResizePolicy::Downsize);
    const auto raw    = frontend.tokenize_text(frontend.render(input));
    const auto prepared = frontend.prepare(std::move(input), PreparationControl{});
    if (prepared.vision_images().size() != images.size()) {
        return fail(name, "vision image count");
    }
    if (prepared.tokens().size() != prepared.token_types().size()) {
        return fail(name, "token type length");
    }
    if (prepared.summary().prompt_tokens != prepared.tokens().size()) {
        return fail(name, "summary count");
    }
    std::vector<TokenId> expected;
    std::vector<std::int32_t> expected_types;
    std::size_t image_index = 0;
    for (const TokenId token : raw) {
        if (token != image_id) {
            expected.push_back(token);
            expected_types.push_back(-1);
            continue;
        }
        if (image_index >= item.at("images").size()) { return fail(name, "extra image token"); }
        const auto& spec = item.at("images")[image_index];
        const auto count = spec.at("n_tokens").get<std::size_t>();
        expected.insert(expected.end(), count, image_id);
        for (const auto& kind : spec.at("types")) {
            expected_types.push_back(kind.get<std::int32_t>());
        }
        ++image_index;
    }
    if (image_index != images.size()) { return fail(name, "missing image token"); }
    if (prepared.tokens() != expected || prepared.token_types() != expected_types) {
        return fail(name, "token layout");
    }
    const auto counted = frontend.count_tokens(prompt_with(images, ImageResizePolicy::Downsize),
                                               PreparationControl{});
    if (counted != prepared.tokens().size()) { return fail(name, "count_tokens"); }
    for (std::size_t index = 0; index < images.size(); ++index) {
        const auto& spec  = item.at("images")[index];
        const auto& image = prepared.vision_images()[index];
        if (image.n_tokens != spec.at("n_tokens").get<std::uint32_t>() ||
            image.n_vit_h != spec.at("n_vit_h").get<int>() ||
            image.n_vit_w != spec.at("n_vit_w").get<int>()) {
            return fail(name, "grid");
        }
        if (prepared.images()[index].token_index != image.span_start) {
            return fail(name, "span start");
        }
        if (ninfer::sha256_hex(image.content_hash) != spec.at("sha256").get<std::string>()) {
            return fail(name, "hash");
        }
        if (!image.payload || image.payload->width != spec.at("width").get<int>() ||
            image.payload->height != spec.at("height").get<int>() ||
            image.payload->rgb.size() !=
                static_cast<std::size_t>(image.payload->width) * image.payload->height * 3 ||
            image.payload->prepared.patches.empty() ||
            image.payload->prepared.types.size() != image.n_tokens) {
            return fail(name, "payload");
        }
        for (std::uint32_t offset = 0; offset < image.n_tokens; ++offset) {
            if (prepared.tokens()[image.span_start + offset] != image_id) {
                return fail(name, "image token id");
            }
        }
    }
    return 0;
}

} // namespace

int main() {
    try {
        const fs::path official = fs::path(NINFER_DEEPSEEK_OFFICIAL);
        const auto tokenizer    = read_file(official / "tokenizer.json");
        const auto config_text  = read_file(official / "config.json");
        const Json cases =
            Json::parse(read_file(fs::path(NINFER_SOURCE_DIR) /
                                  "tests/models/deepseek_v41/frontend/image_cases.json"));
        Frontend frontend = make_frontend(tokenizer, config_text);
        const auto text_raw = frontend.tokenize_text(frontend.render(text_only()));
        const auto text     = frontend.prepare(text_only(), PreparationControl{});
        if (text.tokens() != text_raw || text.vision_images().size() != 0 || text.summary().has_media) {
            return fail("text", "tokens changed");
        }
        for (const std::int32_t kind : text.token_types()) {
            if (kind != -1) { return fail("text", "type"); }
        }
        if (frontend.count_tokens(text_only(), PreparationControl{}) != text_raw.size()) {
            return fail("text", "count");
        }
        const auto bare = frontend.prepare_tokens(text_raw, true);
        if (bare.token_types().size() != text_raw.size()) { return fail("text", "prepare_tokens"); }

        int checked = 0;
        for (const auto& item : cases) {
            if (item.at("max_image_tokens").get<int>() != 1024) { continue; }
            if (check_case(frontend, item) != 0) { return 1; }
            ++checked;
        }
        const auto& pair = cases.at(4);
        std::vector<std::vector<std::uint8_t>> repeated;
        const auto first_png = decode_base64(pair.at("images").at(0).at("png_base64").get<std::string>());
        repeated.push_back(first_png);
        repeated.push_back(first_png);
        const auto before = frontend.media_cache_summary().hits;
        const auto again  = frontend.prepare(prompt_with(repeated, ImageResizePolicy::Downsize),
                                            PreparationControl{});
        if (again.vision_images().size() != 2 ||
            again.vision_images()[0].content_hash != again.vision_images()[1].content_hash ||
            again.vision_images()[0].payload != again.vision_images()[1].payload) {
            return fail("repeat", "hash");
        }
        if (again.preparation_stats().media_cache_hits + again.preparation_stats().media_cache_misses != 2) {
            return fail("repeat", "cache accounting");
        }
        if (frontend.media_cache_summary().hits < before + 1) { return fail("repeat", "cache hit"); }

        Json tight = Json::parse(config_text);
        tight["vision_config"]["max_image_tokens"] = 64;
        Frontend budget = make_frontend(tokenizer, tight.dump());
        for (const auto& item : cases) {
            if (item.at("max_image_tokens").get<int>() != 64) { continue; }
            if (check_case(budget, item) != 0) { return 1; }
            const auto png = decode_base64(item.at("images").at(0).at("png_base64").get<std::string>());
            const auto natural = frontend.prepare(prompt_with({png}, ImageResizePolicy::Downsize),
                                                  PreparationControl{});
            const auto shrunk = budget.prepare(prompt_with({png}, ImageResizePolicy::Downsize),
                                               PreparationControl{});
            if (shrunk.vision_images().at(0).n_tokens >= natural.vision_images().at(0).n_tokens ||
                shrunk.vision_images().at(0).n_tokens > 64) {
                return fail("budget", "did not shrink");
            }
            ++checked;
        }
        bool rejected = false;
        try {
            const auto png = decode_base64(cases.at(5).at("images").at(0).at("png_base64").get<std::string>());
            const auto oversized =
                budget.prepare(prompt_with({png}, ImageResizePolicy::RejectOversized), PreparationControl{});
            (void)oversized;
        } catch (const RequestError& error) {
            rejected = error.kind() == RequestErrorKind::MediaBudgetExceeded;
        }
        if (!rejected) { return fail("reject", "oversized image was accepted"); }

        Json blind_config = Json::parse(config_text);
        blind_config["vision_n_layers"] = 0;
        Frontend blind = make_frontend(tokenizer, blind_config.dump());
        bool blocked = false;
        try {
            const auto png = decode_base64(cases.at(0).at("images").at(0).at("png_base64").get<std::string>());
            const auto accepted =
                blind.prepare(prompt_with({png}, ImageResizePolicy::Downsize), PreparationControl{});
            (void)accepted;
        } catch (const RequestError& error) {
            blocked = error.kind() == RequestErrorKind::InvalidMedia;
        }
        if (!blocked) { return fail("blind", "vision-disabled model accepted an image"); }
        std::cout << "images " << checked << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
