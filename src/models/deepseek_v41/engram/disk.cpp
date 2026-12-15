#include "models/deepseek_v41/engram/hash.h"

#include "artifact/reader.h"
#include "core/overlapped_io.h"

#include <algorithm>
#include <cstring>
#include <iterator>
#include <list>
#include <mutex>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace ninfer::models::deepseek_v41 {
namespace {

void fail(const std::string& message) { throw std::invalid_argument("engram disk: " + message); }

struct Key {
    int layer      = 0;
    std::int64_t row = 0;
    bool operator==(const Key& other) const { return layer == other.layer && row == other.row; }
};

struct KeyHash {
    std::size_t operator()(const Key& key) const noexcept {
        return std::hash<std::uint64_t>{}((static_cast<std::uint64_t>(key.layer) << 48) ^
                                          static_cast<std::uint64_t>(key.row));
    }
};

struct Aligned {
    void* data = nullptr;
    std::size_t bytes = 0;
    explicit Aligned(std::size_t need) {
        bytes = (need + 4095u) & ~std::size_t{4095};
        data = ::operator new(bytes, std::align_val_t{4096});
        std::memset(data, 0, bytes);
    }
    ~Aligned() {
        if (data != nullptr) { ::operator delete(data, std::align_val_t{4096}); }
    }
    Aligned(const Aligned&)            = delete;
    Aligned& operator=(const Aligned&) = delete;
};

} // namespace

struct EngramDiskTable::Impl {
    int row_bytes = 0;
    std::size_t cap = 0;
    struct Segment {
        int file                  = 0;
        std::uint64_t logical_off = 0;
        std::uint64_t file_off    = 0;
        std::uint64_t bytes       = 0;
    };
    struct Layer {
        std::vector<Segment> segments;
        std::int64_t rows   = 0;
        std::int64_t stride = 0;
    };
    std::vector<std::unique_ptr<ninfer::UnbufferedFile>> files;
    std::vector<Layer> layers;
    mutable std::mutex mu;
    using List = std::list<std::pair<Key, std::vector<std::byte>>>;
    mutable List order;
    mutable std::unordered_map<Key, List::iterator, KeyHash> index;
    mutable std::size_t held = 0;

    const std::vector<std::byte>* find(int layer, std::int64_t row) const {
        const auto it = index.find(Key{layer, row});
        if (it == index.end()) { return nullptr; }
        order.splice(order.end(), order, it->second);
        return &it->second->second;
    }

    void store(int layer, std::int64_t row, const void* src) const {
        if (cap < static_cast<std::size_t>(row_bytes)) { return; }
        Key key{layer, row};
        if (index.contains(key)) { return; }
        while (held + static_cast<std::size_t>(row_bytes) > cap && !order.empty()) {
            index.erase(order.front().first);
            held -= order.front().second.size();
            order.pop_front();
        }
        std::vector<std::byte> bytes(static_cast<std::size_t>(row_bytes));
        std::memcpy(bytes.data(), src, bytes.size());
        order.emplace_back(key, std::move(bytes));
        index.emplace(key, std::prev(order.end()));
        held += static_cast<std::size_t>(row_bytes);
    }

    struct Piece {
        int file                  = 0;
        std::uint64_t file_off    = 0;
        std::size_t dst_off       = 0;
        std::size_t len           = 0;
    };

    void map_row(const Layer& source, std::int64_t row, std::vector<Piece>& out) const {
        std::uint64_t logical = static_cast<std::uint64_t>(row) * static_cast<std::uint64_t>(source.stride);
        std::size_t need = static_cast<std::size_t>(row_bytes);
        std::size_t dst_off = 0;
        for (const Segment& seg : source.segments) {
            if (need == 0) { break; }
            if (logical >= seg.logical_off + seg.bytes) { continue; }
            if (logical < seg.logical_off) { fail("segment gap"); }
            const std::uint64_t inside = logical - seg.logical_off;
            const std::size_t take = static_cast<std::size_t>(
                std::min<std::uint64_t>(need, seg.bytes - inside));
            out.push_back(Piece{seg.file, seg.file_off + inside, dst_off, take});
            logical += take;
            dst_off += take;
            need -= take;
        }
        if (need != 0) { fail("row exceeds backing segments"); }
    }

    void read_uncached(int layer, std::int64_t row, void* dst) const {
        const Layer& source = layers.at(static_cast<std::size_t>(layer));
        std::vector<Piece> pieces;
        pieces.reserve(2);
        map_row(source, row, pieces);
        for (const Piece& piece : pieces) {
            const std::uint64_t aligned = piece.file_off & ~std::uint64_t{4095};
            const std::size_t skip = static_cast<std::size_t>(piece.file_off - aligned);
            Aligned buf(skip + piece.len);
            const ninfer::UnbufferedRead read{aligned, buf.bytes, buf.data};
            files.at(static_cast<std::size_t>(piece.file))
                ->read(std::span<const ninfer::UnbufferedRead>(&read, 1), 1);
            std::memcpy(static_cast<unsigned char*>(dst) + piece.dst_off,
                        static_cast<unsigned char*>(buf.data) + skip, piece.len);
        }
    }
};

EngramDiskTable::~EngramDiskTable() = default;
EngramDiskTable::EngramDiskTable(EngramDiskTable&&) noexcept = default;
EngramDiskTable& EngramDiskTable::operator=(EngramDiskTable&&) noexcept = default;

EngramDiskTable::EngramDiskTable(int row_bytes, std::vector<EngramDiskLayer> layers, int cache_mib)
    : impl_(std::make_unique<Impl>()) {
    if (row_bytes <= 0 || layers.empty()) { fail("empty table"); }
    if (cache_mib < 0) { fail("cache size"); }
    impl_->row_bytes = row_bytes;
    impl_->cap = static_cast<std::size_t>(cache_mib) << 20;
    std::unordered_map<std::string, int> opened;
    auto open_file = [&](const std::filesystem::path& path) {
        const std::string key = path.string();
        auto it = opened.find(key);
        if (it != opened.end()) { return it->second; }
        const int id = static_cast<int>(impl_->files.size());
        impl_->files.push_back(std::make_unique<UnbufferedFile>(path));
        opened.emplace(key, id);
        return id;
    };
    impl_->layers.reserve(layers.size());
    for (const EngramDiskLayer& layer : layers) {
        if (layer.rows < 0 || layer.stride < row_bytes) { fail("bad layer"); }
        Impl::Layer stored;
        stored.rows = layer.rows;
        stored.stride = layer.stride;
        if (layer.parts.empty()) {
            if (layer.file.empty()) { fail("bad layer"); }
            const std::uint64_t total =
                static_cast<std::uint64_t>(layer.rows) * static_cast<std::uint64_t>(layer.stride);
            stored.segments.push_back(Impl::Segment{open_file(layer.file), 0, layer.offset, total});
        } else {
            std::uint64_t cursor = 0;
            for (const EngramDiskPart& part : layer.parts) {
                if (part.file.empty() || part.bytes == 0) { fail("bad layer part"); }
                stored.segments.push_back(
                    Impl::Segment{open_file(part.file), cursor, part.file_offset, part.bytes});
                cursor += part.bytes;
            }
        }
        impl_->layers.push_back(std::move(stored));
    }
}

std::unique_ptr<EngramDiskTable> EngramDiskTable::open(const std::filesystem::path& artifact,
                                                       const std::vector<int>& layer_ids, int cache_mib) {
    artifact::Reader reader(artifact);
    std::vector<EngramDiskLayer> layers;
    int row_bytes = 0;
    const std::filesystem::path root =
        std::filesystem::is_directory(artifact) ? artifact : artifact.parent_path();
    for (int id : layer_ids) {
        const std::string name = "layers." + std::to_string(id) + ".engram.embed.weight";
        const artifact::ObjectHandle handle = reader.find(name);
        const ninfer::WeightGeometry& geometry = reader.geometry(handle);
        if (geometry.format != ninfer::QType::FP8_ENGRAM || geometry.shape.empty()) { fail(name + " is not an Engram table"); }
        if (row_bytes == 0) { row_bytes = static_cast<int>(geometry.code_bytes_per_row); }
        if (row_bytes <= 0 || static_cast<int>(geometry.code_bytes_per_row) != row_bytes) { fail(name + " row width"); }
        const artifact::TensorObject& tensor = reader.directory().tensor(handle);
        const std::vector<artifact::ReadSegment> parts = reader.segments(tensor.offset, tensor.bytes);
        if (parts.empty()) { fail(name + " has no backing file"); }
        EngramDiskLayer layer;
        layer.rows = static_cast<std::int64_t>(geometry.shape[0]);
        layer.stride = row_bytes;
        layer.parts.reserve(parts.size());
        for (const artifact::ReadSegment& seg : parts) {
            const artifact::FileRecord& record = reader.directory().files.at(seg.file_index);
            std::filesystem::path path = artifact;
            if (record.path.has_value()) {
                const std::filesystem::path rel(*record.path);
                path = rel.is_absolute() ? rel : root / rel;
            }
            layer.parts.push_back(EngramDiskPart{std::move(path), seg.file_offset, seg.bytes});
        }
        layer.file = layer.parts.front().file;
        layer.offset = layer.parts.front().file_offset;
        layers.push_back(std::move(layer));
    }
    return std::make_unique<EngramDiskTable>(row_bytes, std::move(layers), cache_mib);
}

int EngramDiskTable::row_bytes() const { return impl_->row_bytes; }

int EngramDiskTable::layer_count() const { return static_cast<int>(impl_->layers.size()); }

std::int64_t EngramDiskTable::row_count(int layer) const {
    if (layer < 0 || layer >= layer_count()) { fail("layer"); }
    return impl_->layers[static_cast<std::size_t>(layer)].rows;
}

void EngramDiskTable::read_row(int layer, std::int64_t row, void* dst) const {
    if (layer < 0 || layer >= layer_count() || dst == nullptr) { fail("read"); }
    if (row < 0 || row >= row_count(layer)) { throw std::out_of_range("engram row"); }
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (const std::vector<std::byte>* hit = impl_->find(layer, row)) {
        std::memcpy(dst, hit->data(), hit->size());
        return;
    }
    impl_->read_uncached(layer, row, dst);
    impl_->store(layer, row, dst);
}

void EngramDiskTable::prefetch(int layer, const std::int32_t* ids, int count) const {
    if (count <= 0 || ids == nullptr) { return; }
    if (layer < 0 || layer >= layer_count()) { fail("layer"); }
    std::lock_guard<std::mutex> lock(impl_->mu);
    std::vector<std::int64_t> missing;
    std::unordered_set<std::int64_t> seen;
    for (int i = 0; i < count; ++i) {
        const std::int64_t row = ids[i];
        if (row < 0 || row >= row_count(layer)) { throw std::out_of_range("engram hash id"); }
        if (impl_->find(layer, row) != nullptr || !seen.insert(row).second) { continue; }
        missing.push_back(row);
    }
    if (missing.empty()) { return; }
    const Impl::Layer& source = impl_->layers[static_cast<std::size_t>(layer)];
    struct Pending {
        std::size_t row_idx = 0;
        std::size_t dst_off = 0;
        std::size_t len     = 0;
        std::size_t skip    = 0;
        std::unique_ptr<Aligned> buf;
    };
    std::vector<std::vector<Pending>> by_file(impl_->files.size());
    std::vector<std::vector<ninfer::UnbufferedRead>> reads_by_file(impl_->files.size());
    std::vector<Impl::Piece> pieces;
    pieces.reserve(2);
    for (std::size_t i = 0; i < missing.size(); ++i) {
        pieces.clear();
        impl_->map_row(source, missing[i], pieces);
        for (const Impl::Piece& piece : pieces) {
            const std::uint64_t aligned = piece.file_off & ~std::uint64_t{4095};
            const std::size_t skip = static_cast<std::size_t>(piece.file_off - aligned);
            auto buf = std::make_unique<Aligned>(skip + piece.len);
            const std::size_t f = static_cast<std::size_t>(piece.file);
            reads_by_file[f].push_back(UnbufferedRead{aligned, buf->bytes, buf->data});
            by_file[f].push_back(Pending{i, piece.dst_off, piece.len, skip, std::move(buf)});
        }
    }
    std::vector<std::vector<std::byte>> assembled(missing.size(),
                                                  std::vector<std::byte>(static_cast<std::size_t>(impl_->row_bytes)));
    for (std::size_t f = 0; f < impl_->files.size(); ++f) {
        if (reads_by_file[f].empty()) { continue; }
        impl_->files[f]->read(reads_by_file[f], 32);
        for (const Pending& item : by_file[f]) {
            std::memcpy(assembled[item.row_idx].data() + item.dst_off,
                        static_cast<unsigned char*>(item.buf->data) + item.skip, item.len);
        }
    }
    for (std::size_t i = 0; i < missing.size(); ++i) {
        impl_->store(layer, missing[i], assembled[i].data());
    }
}

} // namespace ninfer::models::deepseek_v41
