#include "models/deepseek_v41/engram/hash.h"

#include <stdexcept>

namespace ninfer::models::deepseek_v41 {
namespace {

constexpr int kMaxNgram = 8;

int64_t mul_wrap(int64_t a, int64_t b) {
    return static_cast<int64_t>(static_cast<uint64_t>(a) * static_cast<uint64_t>(b));
}

int64_t python_mod(int64_t a, int64_t b) {
    const int64_t r = a % b;
    return r < 0 ? r + b : r;
}

void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}

} // namespace

EngramHashState::EngramHashState(EngramHashTables tables) : tables_(tables) {
    require(tables_.vocab > 0 && tables_.n_layers > 0, "engram hash: empty tables");
    require(tables_.max_ngram >= 2 && tables_.max_ngram <= kMaxNgram, "engram hash: bad max_ngram");
    require(tables_.n_heads > 0 && tables_.n_heads <= 64, "engram hash: bad n_heads");
    require(tables_.token_map && tables_.multipliers && tables_.primes && tables_.offsets,
            "engram hash: null table");
    require(tables_.pad_id >= 0, "engram hash: negative pad id");
}

void EngramHashState::reset() { history_.clear(); }

void EngramHashState::rewind(int pos) {
    require(pos >= 0 && pos <= static_cast<int>(history_.size()), "engram hash: rewind is out of range");
    history_.resize(static_cast<std::size_t>(pos));
}

void EngramHashState::consume(const int32_t* token_ids, int n, int start_pos,
                              const std::uint8_t* token_mask, int32_t* hash_ids) {
    require(n >= 0 && start_pos >= 0, "engram hash: negative extent");
    require(start_pos <= static_cast<int>(history_.size()), "engram hash: history gap");
    if (n == 0) return;
    require(token_ids && hash_ids, "engram hash: null buffer");
    if (start_pos < static_cast<int>(history_.size())) history_.resize(static_cast<std::size_t>(start_pos));

    const int layers = tables_.n_layers;
    const int grams  = tables_.max_ngram;
    const int heads  = tables_.n_heads;
    const int cols   = tables_.n_cols();
    const int64_t dead = -1;

    for (int t = 0; t < n; ++t) {
        const int32_t id = token_ids[t];
        require(id >= 0 && id < tables_.vocab, "engram hash: token id out of range");
        int64_t mapped = tables_.token_map[id];
        if (token_mask != nullptr && token_mask[t] == 0) mapped = dead;
        history_.push_back(mapped);
    }

    for (int t = 0; t < n; ++t) {
        const int64_t pos = static_cast<int64_t>(start_pos) + t;
        bool blocked      = false;
        int64_t gram[kMaxNgram];
        for (int shift = 0; shift < grams; ++shift) {
            if (pos < shift) blocked = true;
            else if (history_[static_cast<std::size_t>(pos - shift)] == dead) blocked = true;
            gram[shift] = blocked ? tables_.pad_id : history_[static_cast<std::size_t>(pos - shift)];
        }
        for (int layer = 0; layer < layers; ++layer) {
            const int64_t* mult = tables_.multipliers + static_cast<std::size_t>(layer) * grams;
            int64_t rolling     = mul_wrap(gram[0], mult[0]);
            int32_t* dest =
                hash_ids + (static_cast<std::size_t>(t) * layers + layer) * cols;
            for (int i = 1; i < grams; ++i) {
                rolling ^= mul_wrap(gram[i], mult[i]);
                const int ngram = i - 1;
                const int64_t* prime = tables_.primes +
                                       (static_cast<std::size_t>(layer) * (grams - 1) + ngram) * heads;
                const int64_t* off = tables_.offsets + static_cast<std::size_t>(layer) * cols;
                for (int h = 0; h < heads; ++h) {
                    require(prime[h] > 0, "engram hash: non-positive prime");
                    const int64_t bucket = python_mod(rolling, prime[h]);
                    const int col        = ngram * heads + h;
                    const int64_t id     = bucket + off[col];
                    require(id >= 0 && id <= 0x7fffffffLL, "engram hash: id does not fit int32");
                    dest[col] = static_cast<int32_t>(id);
                }
            }
        }
    }
}

} // namespace ninfer::models::deepseek_v41
