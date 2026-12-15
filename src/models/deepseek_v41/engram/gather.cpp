#include "models/deepseek_v41/engram/hash.h"

#include <cstring>
#include <stdexcept>
#include <thread>

namespace ninfer::models::deepseek_v41 {
namespace {

void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}

} // namespace

EngramRamTable::EngramRamTable(int row_bytes, std::vector<EngramRamLayer> layers)
    : row_bytes_(row_bytes), layers_(std::move(layers)) {
    require(row_bytes_ > 0 && !layers_.empty(), "engram ram table: empty");
    for (const EngramRamLayer& layer : layers_) {
        require(layer.data != nullptr && layer.rows >= 0 && layer.stride >= row_bytes_,
                "engram ram table: bad layer");
    }
}

int EngramRamTable::row_bytes() const { return row_bytes_; }

int EngramRamTable::layer_count() const { return static_cast<int>(layers_.size()); }

int64_t EngramRamTable::row_count(int layer) const {
    require(layer >= 0 && layer < layer_count(), "engram ram table: layer");
    return layers_[static_cast<std::size_t>(layer)].rows;
}

void EngramRamTable::read_row(int layer, int64_t row, void* dst) const {
    require(layer >= 0 && layer < layer_count(), "engram ram table: layer");
    const EngramRamLayer& source = layers_[static_cast<std::size_t>(layer)];
    if (row < 0 || row >= source.rows) throw std::out_of_range("engram row");
    const auto* base = static_cast<const std::byte*>(source.data);
    std::memcpy(dst, base + row * source.stride, static_cast<std::size_t>(row_bytes_));
}

void gather_engram_rows(const EngramRowSource& table, int layer, const int32_t* hash_ids, int n,
                        int n_cols, void* dst, int threads) {
    require(n >= 0 && n_cols > 0, "engram gather: bad shape");
    if (n == 0) return;
    require(hash_ids && dst, "engram gather: null buffer");
    require(layer >= 0 && layer < table.layer_count(), "engram gather: layer");
    const int64_t rows = table.row_count(layer);
    const int bytes    = table.row_bytes();
    const int total    = n * n_cols;
    for (int i = 0; i < total; ++i) {
        const int32_t id = hash_ids[i];
        if (id < 0 || static_cast<int64_t>(id) >= rows) throw std::out_of_range("engram hash id");
    }
    int workers = threads;
    if (workers <= 0) {
        workers = static_cast<int>(std::thread::hardware_concurrency());
        if (workers <= 0) workers = 1;
    }
    if (workers > total) workers = total;
    if (workers == 1) {
        auto* out = static_cast<std::byte*>(dst);
        for (int i = 0; i < total; ++i) {
            table.read_row(layer, hash_ids[i], out + static_cast<std::size_t>(i) * bytes);
        }
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(static_cast<std::size_t>(workers));
    for (int w = 0; w < workers; ++w) {
        const int begin = static_cast<int>((static_cast<long long>(w) * total) / workers);
        const int end   = static_cast<int>((static_cast<long long>(w + 1) * total) / workers);
        pool.emplace_back([&, begin, end]() {
            auto* out = static_cast<std::byte*>(dst);
            for (int i = begin; i < end; ++i) {
                table.read_row(layer, hash_ids[i], out + static_cast<std::size_t>(i) * bytes);
            }
        });
    }
    for (std::thread& worker : pool) worker.join();
}

} // namespace ninfer::models::deepseek_v41
