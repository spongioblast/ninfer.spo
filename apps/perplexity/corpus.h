#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace ninfer::perplexity {

// A stream is text to tokenize, or token ids scored as they are.
struct CorpusStream {
    std::string id;
    std::string domain;
    std::filesystem::path path;
    std::string text;
    std::vector<std::int32_t> token_ids;
};

struct CorpusSelection {
    std::string corpus_id;
    std::string mode;
    std::filesystem::path source;
    std::vector<CorpusStream> streams;
};

[[nodiscard]] CorpusSelection load_corpus(const std::filesystem::path& manifest, bool quick);
[[nodiscard]] CorpusSelection load_custom_text(const std::filesystem::path& path);
// Raw little-endian int32 token ids, one stream; a directory gives one stream per `.i32` file,
// in file-name order.
[[nodiscard]] CorpusSelection load_token_ids(const std::filesystem::path& path);

} // namespace ninfer::perplexity
