#include "models/deepseek_v41/engram/hash.h"

#include "artifact/reader.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <span>
#include <string>
#include <vector>

namespace {

int layer_id(const std::string& name) {
    const std::string prefix = "layers.";
    const std::string suffix = ".engram.embed.weight";
    if (name.rfind(prefix, 0) != 0 || name.size() <= prefix.size() + suffix.size()) { return -1; }
    if (name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0) { return -1; }
    return std::stoi(name.substr(prefix.size(), name.size() - prefix.size() - suffix.size()));
}

} // namespace

int main() {
    const char* root = std::getenv("NINFER_DS41_TINY");
    if (root == nullptr || root[0] == '\0') {
        std::cout << "NINFER_DS41_TINY is unset\n";
        return 77;
    }
    const std::filesystem::path artifact = std::filesystem::path(root) / "ninfer" / "deepseek_v41.engram.ninfer";
    if (!std::filesystem::exists(artifact)) {
        std::cout << "tiny engram artifact is missing\n";
        return 77;
    }
    ninfer::artifact::Reader reader(artifact);
    std::vector<int> ids;
    for (const auto& [name, handle] : reader.directory().object_index) {
        (void)handle;
        const int id = layer_id(name);
        if (id >= 0) { ids.push_back(id); }
    }
    if (ids.empty()) {
        std::cerr << "engram artifact has no tables\n";
        return 1;
    }
    std::sort(ids.begin(), ids.end());
    auto disk = ninfer::models::deepseek_v41::EngramDiskTable::open(artifact, ids, 1);
    std::vector<std::vector<std::byte>> storage;
    std::vector<ninfer::models::deepseek_v41::EngramRamLayer> layers;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const std::string name = "layers." + std::to_string(ids[i]) + ".engram.embed.weight";
        const auto handle = reader.find(name);
        const auto& tensor = reader.directory().tensor(handle);
        storage.emplace_back(static_cast<std::size_t>(tensor.bytes));
        reader.read_range(tensor.offset, tensor.bytes, std::span<std::byte>(storage.back()), 4, false);
        ninfer::models::deepseek_v41::EngramRamLayer layer;
        layer.data = storage.back().data();
        layer.rows = disk->row_count(static_cast<int>(i));
        layer.stride = disk->row_bytes();
        layers.push_back(layer);
    }
    ninfer::models::deepseek_v41::EngramRamTable ram(disk->row_bytes(), layers);
    std::vector<std::byte> a(static_cast<std::size_t>(disk->row_bytes()));
    std::vector<std::byte> b = a;
    std::uint64_t rows = 0;
    for (int layer = 0; layer < disk->layer_count(); ++layer) {
        std::vector<std::int32_t> warm;
        const std::int64_t count = disk->row_count(layer);
        for (std::int64_t row = 0; row < count; ++row) {
            ram.read_row(layer, row, a.data());
            disk->read_row(layer, row, b.data());
            if (std::memcmp(a.data(), b.data(), a.size()) != 0) {
                std::cerr << "disk row mismatch layer " << layer << " row " << row << "\n";
                return 1;
            }
            if (warm.size() < 8) { warm.push_back(static_cast<std::int32_t>(row)); }
            ++rows;
        }
        disk->prefetch(layer, warm.data(), static_cast<int>(warm.size()));
        for (std::int32_t row : warm) {
            disk->read_row(layer, row, b.data());
            ram.read_row(layer, row, a.data());
            if (std::memcmp(a.data(), b.data(), a.size()) != 0) {
                std::cerr << "cached row mismatch\n";
                return 1;
            }
        }
    }
    std::cout << "engram disk matches ram, rows " << rows << "\n";
    return 0;
}
