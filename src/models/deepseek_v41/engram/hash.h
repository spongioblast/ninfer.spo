#pragma once

// Host Engram hash and row gather. No Unicode normalizer: the loader fills
// EngramHashTables from the artifact. Converter tensors (row-major, layer axis in
// engram_layer_ids order):
//   engram.token_map    int32 [vocab]
//   engram.pad_id       int32 scalar, already compressed (token_map[raw pad id])
//   engram.multipliers  int64 [n_engram_layers, max_ngram]
//   engram.primes       int64 [n_engram_layers, max_ngram-1, n_heads]
//   engram.offsets      int64 [n_engram_layers, (max_ngram-1)*n_heads]
// pad_id, n_layers, max_ngram and n_heads are fields the loader copies beside the pointers.
// Hash ids match torch remainder (Python modulo) and are int32; real tables fit.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace ninfer::models::deepseek_v41 {

struct EngramHashTables {
    int32_t vocab      = 0;
    int32_t pad_id     = 0;
    int32_t n_layers   = 0;
    int32_t max_ngram  = 0;
    int32_t n_heads    = 0;
    const int32_t* token_map    = nullptr;
    const int64_t* multipliers  = nullptr;
    const int64_t* primes       = nullptr;
    const int64_t* offsets      = nullptr;

    [[nodiscard]] int n_cols() const { return (max_ngram - 1) * n_heads; }
};

// One sequence. consume(start_pos) appends or rewinds so a chunked prefill matches
// one call over the same tokens. token_mask null means every token is live; 0 marks
// an image token (compressed id becomes the dead marker and blocks later lookbacks).
// hash_ids is int32 [n, n_layers, n_cols].
class EngramHashState {
public:
    explicit EngramHashState(EngramHashTables tables);

    void reset();
    // Drops history past `pos`. The next consume at `pos` appends. `pos` must be in range.
    void rewind(int pos);
    void consume(const int32_t* token_ids, int n, int start_pos, const std::uint8_t* token_mask,
                 int32_t* hash_ids);

    [[nodiscard]] int length() const { return static_cast<int>(history_.size()); }
    [[nodiscard]] const EngramHashTables& tables() const { return tables_; }

private:
    EngramHashTables tables_;
    std::vector<int64_t> history_;
};

// Row source for the fp8 engram table. RAM is implemented; a disk-backed source
// can override read_row without changing the gatherer.
class EngramRowSource {
public:
    virtual ~EngramRowSource() = default;
    [[nodiscard]] virtual int row_bytes() const = 0;
    [[nodiscard]] virtual int layer_count() const = 0;
    [[nodiscard]] virtual int64_t row_count(int layer) const = 0;
    virtual void read_row(int layer, int64_t row, void* dst) const = 0;
};

struct EngramRamLayer {
    const void* data = nullptr;
    int64_t rows     = 0;
    int64_t stride   = 0;
};

class EngramRamTable final : public EngramRowSource {
public:
    EngramRamTable(int row_bytes, std::vector<EngramRamLayer> layers);

    [[nodiscard]] int row_bytes() const override;
    [[nodiscard]] int layer_count() const override;
    [[nodiscard]] int64_t row_count(int layer) const override;
    void read_row(int layer, int64_t row, void* dst) const override;

private:
    int row_bytes_;
    std::vector<EngramRamLayer> layers_;
};

// One layer inside a single unbuffered file. `offset` is the file offset of row 0.
struct EngramDiskPart {
    std::filesystem::path file;
    std::uint64_t file_offset = 0;
    std::uint64_t bytes       = 0;
};

// Rows are tightly packed at `stride` bytes (the on-disk row, at least row_bytes).
struct EngramDiskLayer {
    std::filesystem::path file;
    std::uint64_t offset = 0;
    std::int64_t rows    = 0;
    std::int64_t stride  = 0;
    std::vector<EngramDiskPart> parts;
};

// NVMe-backed rows with an in-RAM LRU of `cache_mib` mebibytes. Reads are 4 KiB aligned
// through UnbufferedFile. prefetch() issues them in parallel; read_row serves the cache.
class EngramDiskTable final : public EngramRowSource {
public:
    EngramDiskTable(int row_bytes, std::vector<EngramDiskLayer> layers, int cache_mib);
    ~EngramDiskTable() override;
    EngramDiskTable(EngramDiskTable&&) noexcept;
    EngramDiskTable& operator=(EngramDiskTable&&) noexcept;
    static std::unique_ptr<EngramDiskTable> open(const std::filesystem::path& artifact,
                                                 const std::vector<int>& layer_ids, int cache_mib);

    [[nodiscard]] int row_bytes() const override;
    [[nodiscard]] int layer_count() const override;
    [[nodiscard]] int64_t row_count(int layer) const override;
    void read_row(int layer, int64_t row, void* dst) const override;
    void prefetch(int layer, const std::int32_t* ids, int count) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Packs hash_ids[n, n_cols] into dst as n*n_cols tight rows of row_bytes.
// `threads` <= 0 uses the hardware concurrency. dst is caller storage (pin it
// before the H2D). Throws if an id is outside the layer.
void gather_engram_rows(const EngramRowSource& table, int layer, const int32_t* hash_ids, int n,
                        int n_cols, void* dst, int threads);

} // namespace ninfer::models::deepseek_v41
