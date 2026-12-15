#include "models/deepseek_v41/execution/placement.h"

#include "models/deepseek_v41/execution/routing_stats.h"

#include "artifact/schema.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::models::deepseek_v41 {
namespace {

void fail(const std::string& message) { throw std::invalid_argument("placement: " + message); }

std::vector<double> from_stats(const RoutingStats& stats, int backbone, int blocks, int stride) {
    if (stats.experts != stride) { fail("expert stride does not match the model"); }
    if (stats.layers != backbone && stats.layers != blocks) { fail("layer count does not match the model"); }
    std::vector<double> score(static_cast<std::size_t>(blocks) * static_cast<std::size_t>(stride), 0.0);
    const int rows = std::min(stats.layers, blocks);
    for (int layer = 0; layer < rows; ++layer) {
        for (int expert = 0; expert < stride; ++expert) {
            const std::size_t at = static_cast<std::size_t>(layer) * static_cast<std::size_t>(stride) + expert;
            score[at] = static_cast<double>(stats.counts[at]);
        }
    }
    return score;
}

struct TensorBlob {
    std::string dtype;
    std::vector<std::int64_t> shape;
    std::vector<unsigned char> bytes;
};

// `data` is the safetensors payload (bytes after the JSON header). Offsets are into that payload.
TensorBlob read_tensor(const artifact::Json& header, const std::string& key, const std::string& data) {
    if (!header.contains(key) || !header.at(key).is_object()) { fail("missing " + key); }
    const artifact::Json& item = header.at(key);
    TensorBlob blob;
    blob.dtype = item.at("dtype").get<std::string>();
    for (const auto& dim : item.at("shape")) { blob.shape.push_back(dim.get<std::int64_t>()); }
    const auto& offsets = item.at("data_offsets");
    const auto begin = offsets.at(0).get<std::uint64_t>();
    const auto end = offsets.at(1).get<std::uint64_t>();
    if (end < begin || end > data.size()) { fail(key + " offsets are out of range"); }
    blob.bytes.assign(data.begin() + static_cast<std::ptrdiff_t>(begin),
                      data.begin() + static_cast<std::ptrdiff_t>(end));
    return blob;
}

std::vector<double> as_doubles(const TensorBlob& blob) {
    const std::size_t n = blob.bytes.size();
    std::vector<double> out;
    if (blob.dtype == "I64" || blob.dtype == "U64") {
        if (n % 8u != 0) { fail("int64 tensor is truncated"); }
        out.resize(n / 8u);
        for (std::size_t i = 0; i < out.size(); ++i) {
            std::int64_t value = 0;
            std::memcpy(&value, blob.bytes.data() + i * 8u, 8u);
            out[i] = static_cast<double>(value);
        }
        return out;
    }
    if (blob.dtype == "I32" || blob.dtype == "U32") {
        if (n % 4u != 0) { fail("int32 tensor is truncated"); }
        out.resize(n / 4u);
        for (std::size_t i = 0; i < out.size(); ++i) {
            std::int32_t value = 0;
            std::memcpy(&value, blob.bytes.data() + i * 4u, 4u);
            out[i] = static_cast<double>(value);
        }
        return out;
    }
    if (blob.dtype == "F32") {
        if (n % 4u != 0) { fail("float tensor is truncated"); }
        out.resize(n / 4u);
        for (std::size_t i = 0; i < out.size(); ++i) {
            float value = 0.f;
            std::memcpy(&value, blob.bytes.data() + i * 4u, 4u);
            out[i] = static_cast<double>(value);
        }
        return out;
    }
    if (blob.dtype == "F64") {
        if (n % 8u != 0) { fail("double tensor is truncated"); }
        out.resize(n / 8u);
        std::memcpy(out.data(), blob.bytes.data(), n);
        return out;
    }
    fail("unsupported knapsack dtype " + blob.dtype);
    return out;
}

std::vector<double> from_safetensors(const std::string& path, int backbone, int blocks, int stride) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { fail("cannot open " + path); }
    std::uint64_t header_bytes = 0;
    in.read(reinterpret_cast<char*>(&header_bytes), 8);
    if (!in || header_bytes > (64ull << 20)) { fail("safetensors header is not usable"); }
    std::string header(static_cast<std::size_t>(header_bytes), '\0');
    in.read(header.data(), static_cast<std::streamsize>(header_bytes));
    const std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const artifact::Json json = artifact::parse_json(header, path);
    const TensorBlob order = read_tensor(json, "knapsack.priority_order", data);
    const std::vector<double> rank = as_doubles(order);
    std::vector<double> weight(static_cast<std::size_t>(backbone), 1.0);
    if (json.contains("knapsack.layer_weights")) {
        const std::vector<double> raw = as_doubles(read_tensor(json, "knapsack.layer_weights", data));
        if (static_cast<int>(raw.size()) != backbone && static_cast<int>(raw.size()) != blocks) {
            fail("layer_weights rank");
        }
        for (std::size_t i = 0; i < weight.size() && i < raw.size(); ++i) { weight[i] = raw[i]; }
    }
    const std::size_t expect = static_cast<std::size_t>(backbone) * static_cast<std::size_t>(stride);
    const std::size_t wide = static_cast<std::size_t>(blocks) * static_cast<std::size_t>(stride);
    if (rank.size() != expect && rank.size() != wide) { fail("priority_order rank"); }
    // priority_order[layer, i] is the expert id placed at position i (0 is hottest).
    std::vector<double> score(wide, 0.0);
    const int rows = rank.size() == wide ? blocks : backbone;
    for (int layer = 0; layer < rows && layer < backbone; ++layer) {
        for (int place = 0; place < stride; ++place) {
            const std::size_t at = static_cast<std::size_t>(layer) * static_cast<std::size_t>(stride) + place;
            const int expert = static_cast<int>(rank[at]);
            if (expert < 0 || expert >= stride) { fail("priority_order expert id"); }
            const std::size_t slot = static_cast<std::size_t>(layer) * static_cast<std::size_t>(stride) + expert;
            score[slot] = (static_cast<double>(stride - place)) * weight[static_cast<std::size_t>(layer)];
        }
    }
    return score;
}

} // namespace

std::vector<double> load_placement_scores(const std::string& path, int backbone_layers, int blocks, int stride) {
    if (backbone_layers <= 0 || blocks < backbone_layers || stride <= 0) { fail("bad placement shape"); }
    std::ifstream probe(path, std::ios::binary);
    if (!probe) { fail("cannot open " + path); }
    char magic[8] = {};
    probe.read(magic, 8);
    if (std::memcmp(magic, "DS41RTS1", 8) == 0) {
        return from_stats(RoutingStats::load(path), backbone_layers, blocks, stride);
    }
    return from_safetensors(path, backbone_layers, blocks, stride);
}

} // namespace ninfer::models::deepseek_v41
