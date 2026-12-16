#include "models/deepseek_v41/frontend/tokenizer.h"

#include "models/deepseek_v41/frontend/tokens.h"
#include "text/unicode.h"

#include <utf8proc/utf8proc.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer::models::deepseek_v41 {
namespace {

using Json    = nlohmann::json;
namespace uni = ninfer::text::unicode_internal;

constexpr int kNoId = -1;

struct Codepoint {
    std::int32_t value = 0;
    std::size_t length = 0;
};

Codepoint read_codepoint(std::string_view text, std::size_t offset) {
    if (offset >= text.size()) { return {}; }
    utf8proc_int32_t value = 0;
    const auto length =
        utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t*>(text.data() + offset),
                         static_cast<utf8proc_ssize_t>(text.size() - offset), &value);
    if (length <= 0) { throw std::invalid_argument("tokenizer text is not UTF-8"); }
    return {value, static_cast<std::size_t>(length)};
}

bool is_newline(std::int32_t value) noexcept { return value == '\n' || value == '\r'; }

bool is_ascii_mark(std::int32_t value) noexcept {
    return value >= 0x21 && value <= 0x7E &&
           !((value >= '0' && value <= '9') || (value >= 'A' && value <= 'Z') ||
             (value >= 'a' && value <= 'z'));
}

bool is_ascii_letter(std::int32_t value) noexcept {
    return (value >= 'A' && value <= 'Z') || (value >= 'a' && value <= 'z');
}

bool is_punct_or_symbol(std::int32_t value) noexcept {
    if (value >= 0 && value < 0x80) { return is_ascii_mark(value); }
    const auto category = utf8proc_category(value);
    return category >= UTF8PROC_CATEGORY_PC && category <= UTF8PROC_CATEGORY_SO;
}

bool is_cjk_run(std::int32_t value) noexcept {
    return (value >= 0x4E00 && value <= 0x9FA5) || (value >= 0x3040 && value <= 0x30FF);
}

bool is_letter_or_mark(std::int32_t value) noexcept {
    return uni::is_letter(value) || uni::is_mark(value);
}

std::uint64_t pair_key(int left, int right) noexcept {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(left)) << 32U) |
           static_cast<std::uint32_t>(right);
}

std::array<std::string, 256> byte_spellings() {
    std::array<std::string, 256> spellings;
    std::uint32_t extra = 256;
    for (int byte = 0; byte < 256; ++byte) {
        const bool visible = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
                             (byte >= 174 && byte <= 255);
        const auto code = visible ? static_cast<std::uint32_t>(byte) : extra++;
        spellings[static_cast<std::size_t>(byte)] = uni::codepoint_to_utf8(static_cast<std::int32_t>(code));
    }
    return spellings;
}

std::unordered_map<std::uint32_t, unsigned char> byte_lookup() {
    std::unordered_map<std::uint32_t, unsigned char> map;
    const auto spellings = byte_spellings();
    for (int byte = 0; byte < 256; ++byte) {
        const Codepoint code = read_codepoint(spellings[static_cast<std::size_t>(byte)], 0);
        map.emplace(static_cast<std::uint32_t>(code.value), static_cast<unsigned char>(byte));
    }
    return map;
}

std::string decode_byte_token(std::string_view spelling) {
    static const auto lookup = byte_lookup();
    std::string bytes;
    for (std::size_t offset = 0; offset < spelling.size();) {
        const Codepoint code = read_codepoint(spelling, offset);
        const auto found     = lookup.find(static_cast<std::uint32_t>(code.value));
        if (found == lookup.end()) { return {}; }
        bytes.push_back(static_cast<char>(found->second));
        offset += code.length;
    }
    return bytes;
}

std::string cjk_split_pattern() {
    const auto point = [](std::int32_t code) { return uni::codepoint_to_utf8(code); };
    return "[" + point(0x4E00) + "-" + point(0x9FA5) + point(0x3040) + "-" + point(0x309F) +
           point(0x30A0) + "-" + point(0x30FF) + "]+";
}

// The stored pattern contains the CR and LF characters, not the two-character escapes.
constexpr std::string_view kThirdSplit =
    R"rx([!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^)rx"
    "\r\n"
    R"rx(\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[)rx"
    "\r\n"
    R"rx(]*|\s*[)rx"
    "\r\n"
    R"rx(]+|\s+(?!\S)|\s+)rx";

void require(bool ok, const char* what) {
    if (!ok) { throw std::invalid_argument(std::string("tokenizer.json ") + what); }
}

// End of one isolated digit group or one CJK / non-CJK run. Digits are at most three.
std::size_t isolated_piece_end(std::string_view text, std::size_t begin) {
    const Codepoint first = read_codepoint(text, begin);
    if (uni::is_number(first.value)) {
        std::size_t end = begin;
        for (int count = 0; count < 3 && end < text.size(); ++count) {
            const Codepoint code = read_codepoint(text, end);
            if (!uni::is_number(code.value)) { break; }
            end += code.length;
        }
        return end;
    }
    const bool han  = is_cjk_run(first.value);
    std::size_t end = begin;
    while (end < text.size()) {
        const Codepoint code = read_codepoint(text, end);
        if (uni::is_number(code.value) || is_cjk_run(code.value) != han) { break; }
        end += code.length;
    }
    return end;
}

std::size_t letters_end(std::string_view text, std::size_t from, std::size_t limit) {
    std::size_t end = from;
    while (end < limit && is_letter_or_mark(read_codepoint(text, end).value)) {
        end += read_codepoint(text, end).length;
    }
    return end;
}

// Whitespace alternatives, in the order a backtracking engine tries them.
std::size_t whitespace_end(std::string_view text, std::size_t at, std::size_t limit) {
    if (!uni::is_whitespace(read_codepoint(text, at).value)) {
        return std::string_view::npos;
    }
    std::size_t end = at;
    std::size_t last_start = at;
    std::size_t newline_end = std::string_view::npos;
    int count = 0;
    while (end < limit) {
        const Codepoint code = read_codepoint(text, end);
        if (!uni::is_whitespace(code.value)) { break; }
        last_start = end;
        end += code.length;
        ++count;
        if (is_newline(code.value)) { newline_end = end; }
    }
    if (newline_end != std::string_view::npos) { return newline_end; }
    if (end == limit) { return end; }
    return count >= 2 ? last_start : end;
}

// One match of the third split at `at`, or npos when no alternative matches.
std::size_t word_match(std::string_view text, std::size_t at, std::size_t limit) {
    const Codepoint first = read_codepoint(text, at);
    const std::size_t after = at + first.length;
    const std::int32_t next = after < limit ? read_codepoint(text, after).value : -1;
    if (is_ascii_mark(first.value) && next >= 0 && is_ascii_letter(next)) {
        std::size_t end = after;
        while (end < limit && is_ascii_letter(read_codepoint(text, end).value)) {
            end += read_codepoint(text, end).length;
        }
        return end;
    }
    if (!is_newline(first.value) && !uni::is_letter(first.value) &&
        !is_punct_or_symbol(first.value) && next >= 0 && is_letter_or_mark(next)) {
        return letters_end(text, after, limit);
    }
    if (is_letter_or_mark(first.value)) { return letters_end(text, at, limit); }
    std::size_t marks = first.value == ' ' && next >= 0 && is_punct_or_symbol(next) ? after : at;
    if (marks < limit && is_punct_or_symbol(read_codepoint(text, marks).value)) {
        while (marks < limit && is_punct_or_symbol(read_codepoint(text, marks).value)) {
            marks += read_codepoint(text, marks).length;
        }
        while (marks < limit && is_newline(read_codepoint(text, marks).value)) {
            marks += read_codepoint(text, marks).length;
        }
        return marks;
    }
    return whitespace_end(text, at, limit);
}

std::vector<std::size_t> words_of(std::string_view text) {
    std::vector<std::size_t> ends;
    std::size_t cursor = 0;
    while (cursor < text.size()) {
        const std::size_t piece = isolated_piece_end(text, cursor);
        if (uni::is_number(read_codepoint(text, cursor).value)) {
            ends.push_back(piece);
            cursor = piece;
            continue;
        }
        std::size_t at = cursor;
        while (at < piece) {
            const std::size_t matched = word_match(text, at, piece);
            if (matched != std::string_view::npos && matched > at) {
                ends.push_back(matched);
                at = matched;
                continue;
            }
            std::size_t gap = at + read_codepoint(text, at).length;
            while (gap < piece && word_match(text, gap, piece) == std::string_view::npos) {
                gap += read_codepoint(text, gap).length;
            }
            ends.push_back(gap);
            at = gap;
        }
        cursor = piece;
    }
    return ends;
}

std::size_t utf8_complete_prefix(std::string_view text) {
    std::size_t index = 0;
    while (index < text.size()) {
        const auto lead = static_cast<unsigned char>(text[index]);
        std::size_t need = 1;
        if (lead < 0x80U) {
            need = 1;
        } else if ((lead & 0xE0U) == 0xC0U && lead >= 0xC2U) {
            need = 2;
        } else if ((lead & 0xF0U) == 0xE0U) {
            need = 3;
        } else if ((lead & 0xF8U) == 0xF0U && lead <= 0xF4U) {
            need = 4;
        } else {
            ++index;
            continue;
        }
        if (index + need > text.size()) { return index; }
        bool ok = true;
        for (std::size_t extra = 1; extra < need; ++extra) {
            if ((static_cast<unsigned char>(text[index + extra]) & 0xC0U) != 0x80U) { ok = false; }
        }
        if (!ok) {
            ++index;
            continue;
        }
        index += need;
    }
    return index;
}

struct AddedToken {
    std::string text;
    TokenId id = kNoId;
    bool special = false;
};

struct MergeRule {
    int rank   = 0;
    int result = kNoId;
};

} // namespace

struct Tokenizer::Impl {
    std::vector<std::string> bytes;
    std::vector<char> valid;
    std::vector<char> special;
    std::vector<char> added;
    std::unordered_map<std::string, TokenId> spellings;
    std::unordered_map<std::uint64_t, MergeRule> merges;
    std::array<TokenId, 256> byte_ids{};
    std::vector<AddedToken> added_tokens;
    std::array<std::vector<std::size_t>, 256> added_by_first;

    explicit Impl(std::string_view tokenizer_json) {
        byte_ids.fill(kNoId);
        Json root;
        try {
            root = Json::parse(tokenizer_json);
        } catch (const Json::exception& error) {
            throw std::invalid_argument(std::string("tokenizer.json: ") + error.what());
        }
        require(root.is_object() && root.contains("model") && root["model"].is_object(), "model");
        const Json& model = root["model"];
        require(model.value("type", std::string{}) == "BPE", "model.type");
        require(model.contains("vocab") && model["vocab"].is_object(), "model.vocab");
        require(model.contains("merges") && model["merges"].is_array(), "model.merges");
        validate_pretokenizer(root);

        int max_id = 0;
        for (const auto& item : model["vocab"].items()) {
            require(item.value().is_number_integer(), "model.vocab id");
            max_id = std::max(max_id, item.value().get<int>());
        }
        if (root.contains("added_tokens") && root["added_tokens"].is_array()) {
            for (const Json& item : root["added_tokens"]) {
                require(item.is_object() && item.contains("id"), "added_tokens");
                max_id = std::max(max_id, item.at("id").get<int>());
            }
        }
        bytes.assign(static_cast<std::size_t>(max_id) + 1U, {});
        valid.assign(bytes.size(), 0);
        special.assign(bytes.size(), 0);
        added.assign(bytes.size(), 0);

        for (const auto& item : model["vocab"].items()) {
            const int id = item.value().get<int>();
            require(id >= 0, "model.vocab id");
            std::string decoded = decode_byte_token(item.key());
            if (decoded.empty() && !item.key().empty()) { decoded = item.key(); }
            bytes[static_cast<std::size_t>(id)] = std::move(decoded);
            valid[static_cast<std::size_t>(id)] = 1;
            spellings.emplace(item.key(), id);
        }
        const auto spellings_of_bytes = byte_spellings();
        for (int byte = 0; byte < 256; ++byte) {
            const auto found = spellings.find(spellings_of_bytes[static_cast<std::size_t>(byte)]);
            require(found != spellings.end(), "byte-level alphabet");
            byte_ids[static_cast<std::size_t>(byte)] = found->second;
        }
        int rank = 0;
        for (const Json& merge : model["merges"]) {
            require(merge.is_string(), "model.merges");
            const std::string pair = merge.get<std::string>();
            const auto space       = pair.find(' ');
            require(space != std::string::npos && space + 1 < pair.size(), "model.merges pair");
            const std::string left  = pair.substr(0, space);
            const std::string right = pair.substr(space + 1);
            const auto left_id      = spellings.find(left);
            const auto right_id     = spellings.find(right);
            const auto both         = spellings.find(left + right);
            require(left_id != spellings.end() && right_id != spellings.end() &&
                        both != spellings.end(),
                    "model.merges symbol");
            const auto key = pair_key(left_id->second, right_id->second);
            require(merges.emplace(key, MergeRule{rank, both->second}).second, "duplicate merge");
            ++rank;
        }
        if (root.contains("added_tokens")) { load_added(root["added_tokens"]); }
    }

    void validate_pretokenizer(const Json& root) const {
        require(root.contains("pre_tokenizer") && root["pre_tokenizer"].is_object(), "pre_tokenizer");
        const Json& pre = root["pre_tokenizer"];
        require(pre.value("type", std::string{}) == "Sequence", "pre_tokenizer.type");
        require(pre.contains("pretokenizers") && pre["pretokenizers"].is_array() &&
                    pre["pretokenizers"].size() == 4,
                "pre_tokenizer.pretokenizers");
        const auto& parts = pre["pretokenizers"];
        const auto isolated = [](const Json& split, std::string_view pattern) {
            return split.is_object() && split.value("type", std::string{}) == "Split" &&
                   split.value("behavior", std::string{}) == "Isolated" &&
                   split.value("invert", false) == false && split.contains("pattern") &&
                   split["pattern"].is_object() &&
                   split["pattern"].value("Regex", std::string{}) == pattern;
        };
        require(isolated(parts[0], "\\p{N}{1,3}"), "pre_tokenizer digit split");
        require(isolated(parts[1], cjk_split_pattern()), "pre_tokenizer script split");
        require(isolated(parts[2], kThirdSplit), "pre_tokenizer word split");
        require(parts[3].is_object() && parts[3].value("type", std::string{}) == "ByteLevel" &&
                    parts[3].value("add_prefix_space", true) == false &&
                    parts[3].value("use_regex", true) == false,
                "pre_tokenizer.ByteLevel");
    }

    void load_added(const Json& list) {
        require(list.is_array(), "added_tokens");
        for (const Json& item : list) {
            require(item.is_object() && item.contains("id") && item.contains("content") &&
                        item["content"].is_string(),
                    "added_tokens item");
            AddedToken token;
            token.id      = item.at("id").get<TokenId>();
            token.text    = item.at("content").get<std::string>();
            token.special = item.value("special", false);
            require(token.id >= 0 && static_cast<std::size_t>(token.id) < bytes.size(),
                    "added_tokens id");
            require(!token.text.empty(), "added_tokens content");
            bytes[static_cast<std::size_t>(token.id)]   = token.text;
            valid[static_cast<std::size_t>(token.id)]   = 1;
            special[static_cast<std::size_t>(token.id)] = token.special ? 1 : 0;
            added[static_cast<std::size_t>(token.id)]   = 1;
            spellings[token.text]                       = token.id;
            added_tokens.push_back(std::move(token));
        }
        std::vector<std::size_t> order(added_tokens.size());
        for (std::size_t index = 0; index < order.size(); ++index) { order[index] = index; }
        std::sort(order.begin(), order.end(), [&](std::size_t left, std::size_t right) {
            const auto& a = added_tokens[left];
            const auto& b = added_tokens[right];
            if (a.text.size() != b.text.size()) { return a.text.size() > b.text.size(); }
            return a.id < b.id;
        });
        for (std::size_t index : order) {
            const auto lead = static_cast<unsigned char>(added_tokens[index].text[0]);
            added_by_first[lead].push_back(index);
        }
    }

    [[nodiscard]] std::size_t match_added(std::string_view text, std::size_t offset) const {
        if (offset >= text.size()) { return 0; }
        const auto lead = static_cast<unsigned char>(text[offset]);
        for (std::size_t index : added_by_first[lead]) {
            const AddedToken& token = added_tokens[index];
            if (offset + token.text.size() > text.size()) { continue; }
            if (std::memcmp(text.data() + offset, token.text.data(), token.text.size()) == 0) {
                return token.text.size();
            }
        }
        return 0;
    }

    [[nodiscard]] TokenId added_id_at(std::string_view text, std::size_t offset,
                                      std::size_t length) const {
        const auto found = spellings.find(std::string(text.substr(offset, length)));
        require(found != spellings.end(), "added token id");
        return found->second;
    }

    [[nodiscard]] std::vector<TokenId> merge_word(std::string_view word) const {
        std::vector<int> ids;
        ids.reserve(word.size());
        for (unsigned char byte : word) {
            const TokenId id = byte_ids[byte];
            require(id >= 0, "byte token");
            ids.push_back(id);
        }
        if (ids.size() < 2) { return ids; }
        struct Link {
            int id   = kNoId;
            int next = kNoId;
        };
        std::vector<Link> links(ids.size());
        for (std::size_t index = 0; index < ids.size(); ++index) {
            links[index].id   = ids[index];
            links[index].next = index + 1 == ids.size() ? kNoId : static_cast<int>(index + 1);
        }
        while (true) {
            int best_rank = std::numeric_limits<int>::max();
            int best      = kNoId;
            int result    = kNoId;
            for (int index = 0; index >= 0; index = links[static_cast<std::size_t>(index)].next) {
                const int right = links[static_cast<std::size_t>(index)].next;
                if (right < 0) { break; }
                const auto rule = merges.find(pair_key(links[static_cast<std::size_t>(index)].id,
                                                       links[static_cast<std::size_t>(right)].id));
                if (rule != merges.end() && rule->second.rank < best_rank) {
                    best_rank = rule->second.rank;
                    best      = index;
                    result    = rule->second.result;
                }
            }
            if (best < 0) { break; }
            const int right = links[static_cast<std::size_t>(best)].next;
            links[static_cast<std::size_t>(best)].id   = result;
            links[static_cast<std::size_t>(best)].next = links[static_cast<std::size_t>(right)].next;
        }
        std::vector<TokenId> merged;
        for (int index = 0; index >= 0; index = links[static_cast<std::size_t>(index)].next) {
            merged.push_back(links[static_cast<std::size_t>(index)].id);
        }
        return merged;
    }

    [[nodiscard]] std::vector<TokenId> encode_gap(std::string_view text) const {
        std::vector<TokenId> ids;
        std::size_t previous = 0;
        for (std::size_t end : words_of(text)) {
            const auto word = merge_word(text.substr(previous, end - previous));
            ids.insert(ids.end(), word.begin(), word.end());
            previous = end;
        }
        return ids;
    }
};

Tokenizer::Tokenizer(std::string_view tokenizer_json) : impl_(std::make_unique<Impl>(tokenizer_json)) {}

Tokenizer::~Tokenizer() = default;
Tokenizer::Tokenizer(Tokenizer&&) noexcept = default;
Tokenizer& Tokenizer::operator=(Tokenizer&&) noexcept = default;

std::vector<TokenId> Tokenizer::encode(std::string_view text, bool added) const {
    std::vector<TokenId> ids;
    std::size_t cursor = 0;
    while (cursor < text.size()) {
        if (added) {
            const std::size_t length = impl_->match_added(text, cursor);
            if (length != 0) {
                ids.push_back(impl_->added_id_at(text, cursor, length));
                cursor += length;
                continue;
            }
        }
        std::size_t gap = cursor + 1;
        if (added) {
            while (gap < text.size() && impl_->match_added(text, gap) == 0) { ++gap; }
        } else {
            gap = text.size();
        }
        // An added token may start on a later byte of a multibyte character. Walk by bytes:
        // the match itself is byte-exact, and ordinary text between matches is still UTF-8.
        const auto piece = impl_->encode_gap(text.substr(cursor, gap - cursor));
        ids.insert(ids.end(), piece.begin(), piece.end());
        cursor = gap;
    }
    return ids;
}

std::string Tokenizer::decode(std::span<const TokenId> ids, bool skip_special) const {
    std::string text;
    for (TokenId id : ids) {
        if (skip_special && is_special(id)) { continue; }
        text.append(token_bytes(id));
    }
    return text;
}

std::vector<std::size_t> Tokenizer::pretoken_ends(std::string_view text) const {
    return words_of(text);
}

std::vector<std::optional<std::uint32_t>>
Tokenizer::prefix_lengths(std::string_view text, std::span<const TokenId> ids,
                          std::span<const std::size_t> bytes) const {
    std::vector<std::size_t> ends;
    ends.reserve(ids.size());
    std::size_t at = 0;
    for (const TokenId id : ids) {
        at += token_bytes(id).size();
        ends.push_back(at);
    }
    std::vector<std::optional<std::uint32_t>> out;
    out.reserve(bytes.size());
    for (const std::size_t byte : bytes) {
        const bool inside_char =
            byte < text.size() && (static_cast<unsigned char>(text[byte]) & 0xC0U) == 0x80U;
        if (byte > text.size() || inside_char) {
            out.emplace_back();
            continue;
        }
        if (byte == 0) {
            out.emplace_back(0U);
            continue;
        }
        const auto end = std::lower_bound(ends.begin(), ends.end(), byte);
        if (end == ends.end() || *end != byte) {
            out.emplace_back();
            continue;
        }
        const auto count = static_cast<std::size_t>(end - ends.begin()) + 1;
        if (count == ids.size() || is_added(ids[count - 1]) || is_added(ids[count])) {
            out.emplace_back(static_cast<std::uint32_t>(count));
            continue;
        }
        const auto prefix = encode(text.substr(0, byte));
        const bool same = prefix.size() <= ids.size() && std::equal(prefix.begin(), prefix.end(), ids.begin());
        out.push_back(same ? std::optional<std::uint32_t>(static_cast<std::uint32_t>(prefix.size())) : std::nullopt);
    }
    return out;
}

std::string_view Tokenizer::token_bytes(TokenId id) const {
    if (id < 0 || static_cast<std::size_t>(id) >= impl_->bytes.size() ||
        !impl_->valid[static_cast<std::size_t>(id)]) {
        throw std::invalid_argument("token id is outside the vocabulary");
    }
    return impl_->bytes[static_cast<std::size_t>(id)];
}

bool Tokenizer::is_special(TokenId id) const noexcept {
    return id >= 0 && static_cast<std::size_t>(id) < impl_->special.size() &&
           impl_->special[static_cast<std::size_t>(id)] != 0;
}

bool Tokenizer::is_added(TokenId id) const noexcept {
    return id >= 0 && static_cast<std::size_t>(id) < impl_->added.size() &&
           impl_->added[static_cast<std::size_t>(id)] != 0;
}

int Tokenizer::vocab_size() const noexcept { return static_cast<int>(impl_->bytes.size()); }

std::vector<std::string> Tokenizer::vocabulary() const {
    std::vector<std::string> vocab(impl_->bytes.size());
    for (std::size_t index = 0; index < vocab.size(); ++index) {
        if (impl_->valid[index]) { vocab[index] = impl_->bytes[index]; }
    }
    return vocab;
}

std::optional<TokenId> Tokenizer::token_id(std::string_view spelling) const {
    const auto found = impl_->spellings.find(std::string(spelling));
    if (found == impl_->spellings.end()) { return std::nullopt; }
    return found->second;
}

Tokenizer::StreamDecoder::StreamDecoder(const Tokenizer& tokenizer) : tokenizer_(&tokenizer) {}

std::string Tokenizer::StreamDecoder::push(TokenId id) {
    held_.append(tokenizer_->token_bytes(id));
    const std::size_t complete = utf8_complete_prefix(held_);
    std::string out            = held_.substr(0, complete);
    held_.erase(0, complete);
    return out;
}

std::string Tokenizer::StreamDecoder::finish() {
    std::string out = std::move(held_);
    held_.clear();
    return out;
}

MarkerIds MarkerIds::resolve(const Tokenizer& tokenizer) {
    const auto need = [&](std::string_view spelling, const char* name) {
        const auto id = tokenizer.token_id(spelling);
        if (!id) { throw std::invalid_argument(std::string("missing special token ") + name); }
        return *id;
    };
    MarkerIds ids;
    ids.bos         = need(kBos, "bos");
    ids.eos         = need(kEos, "eos");
    ids.pad         = need(kPad, "pad");
    ids.think_start = need(kThinkStart, "think start");
    ids.think_end   = need(kThinkEnd, "think end");
    ids.dsml        = need(kDsml, "dsml");
    ids.image       = need(kImage, "image");
    ids.user        = need(kUser, "user");
    ids.assistant   = need(kAssistant, "assistant");
    ids.system      = need(kSystem, "system");
    return ids;
}

} // namespace ninfer::models::deepseek_v41
