#pragma once

#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::deepseek_v41 {

// Byte-level BPE read from a Hugging Face tokenizer.json. Added tokens are taken out before the
// pre-tokenizer. Encode and decode follow the tokenizers library, including a partial UTF-8 tail.
class Tokenizer {
public:
    explicit Tokenizer(std::string_view tokenizer_json);
    ~Tokenizer();
    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;
    Tokenizer(Tokenizer&&) noexcept;
    Tokenizer& operator=(Tokenizer&&) noexcept;

    // `added` matches the added-token vocabulary. Turning it off encodes those spellings as
    // ordinary BPE so a test can spell a marker without emitting its token id.
    [[nodiscard]] std::vector<TokenId> encode(std::string_view text, bool added = true) const;
    [[nodiscard]] std::string decode(std::span<const TokenId> ids, bool skip_special = false) const;
    // Exclusive ends of the pre-tokenizer words of `text` (added tokens are not split out).
    [[nodiscard]] std::vector<std::size_t> pretoken_ends(std::string_view text) const;
    // For each byte, the length of encode(text[0, byte)) when it is a prefix of `ids`
    // (= encode(text)), else nullopt (also inside a UTF-8 character). Read off `ids` where an added token borders the byte,
    // since encode splits there anyway; any other byte re-encodes its prefix.
    [[nodiscard]] std::vector<std::optional<std::uint32_t>>
    prefix_lengths(std::string_view text, std::span<const TokenId> ids,
                   std::span<const std::size_t> bytes) const;

    [[nodiscard]] std::string_view token_bytes(TokenId id) const;
    [[nodiscard]] bool is_special(TokenId id) const noexcept;
    [[nodiscard]] bool is_added(TokenId id) const noexcept;
    [[nodiscard]] int vocab_size() const noexcept;
    // One string per id. Invalid ids are empty, which the grammar treats as forbidden.
    [[nodiscard]] std::vector<std::string> vocabulary() const;
    [[nodiscard]] std::optional<TokenId> token_id(std::string_view spelling) const;

    class StreamDecoder {
    public:
        explicit StreamDecoder(const Tokenizer& tokenizer);
        [[nodiscard]] std::string push(TokenId id);
        [[nodiscard]] std::string finish();

    private:
        const Tokenizer* tokenizer_ = nullptr;
        std::string held_;
    };

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct MarkerIds {
    TokenId bos            = -1;
    TokenId eos            = -1;
    TokenId pad            = -1;
    TokenId think_start    = -1;
    TokenId think_end      = -1;
    TokenId dsml           = -1;
    TokenId image          = -1;
    TokenId user           = -1;
    TokenId assistant      = -1;
    TokenId system         = -1;

    [[nodiscard]] static MarkerIds resolve(const Tokenizer& tokenizer);
};

} // namespace ninfer::models::deepseek_v41
