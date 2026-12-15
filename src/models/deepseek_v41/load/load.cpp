#include "models/deepseek_v41/load/load.h"
#include "models/deepseek_v41/load/vision_state.h"

#include "models/deepseek_v41/execution/elem.h"
#include "models/deepseek_v41/kernels/attention/attention.h"

#include "artifact/reader.h"
#include "artifact/schema.h"
#include "core/device.h"
#include "core/nvml_memory.h"
#include "core/weight_view.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ninfer::models::deepseek_v41 {
namespace {

void fail(const std::string& message) { throw std::runtime_error("deepseek_v41 load: " + message); }

struct Store {
    artifact::Reader reader;
    std::unordered_map<std::string, artifact::ObjectHandle> index;
    std::unique_ptr<artifact::MaterializedArtifact> resident;
    std::unordered_set<std::string> deferred;
    std::uint64_t expert_bytes = 0;

    explicit Store(const std::filesystem::path& path) : reader(path) {}

    bool has(const std::string& name) const { return reader.directory().object_index.contains(name); }

    void want(const std::string& name) {
        if (!has(name)) { fail("missing tensor " + name); }
        index.emplace(name, reader.find(name));
    }

    bool want_if(const std::string& name) {
        if (!has(name)) { return false; }
        want(name);
        return true;
    }

    const WeightParent& parent(const std::string& name) const {
        const auto found = index.find(name);
        if (found == index.end()) { fail("tensor was not uploaded: " + name); }
        return resident->device_parent(found->second);
    }
};

const void* bytes_of(const Store& store, const std::string& name, QType format) {
    const WeightParent& parent = store.parent(name);
    if (parent.geometry.format != format || parent.data == nullptr) {
        fail(name + " has an unexpected encoding");
    }
    return parent.data;
}

const void* bf16_of(const Store& store, const std::string& name) {
    return bytes_of(store, name, QType::BF16);
}

const float* f32_of(const Store& store, const std::string& name) {
    return static_cast<const float*>(bytes_of(store, name, QType::FP32));
}

MxView mx_of(const Store& store, const std::string& name) {
    const WeightParent& parent = store.parent(name);
    if (parent.geometry.format != QType::MXFP8 || parent.geometry.shape.size() != 2) {
        fail(name + " is not an MXFP8 matrix");
    }
    MxView view;
    view.codes = reinterpret_cast<const std::uint8_t*>(parent.data);
    view.scales = view.codes + parent.geometry.scale_offset;
    view.rows = static_cast<int>(parent.geometry.shape[0]);
    view.cols = static_cast<int>(parent.geometry.shape[1]);
    return view;
}

BankRef bank_streamed(const Store& store, const std::string& name) {
    const auto found = store.index.find(name);
    if (found == store.index.end()) { fail("tensor was not indexed: " + name); }
    const WeightGeometry& geometry = store.reader.geometry(found->second);
    if (geometry.format != QType::MXFP4 || geometry.shape.size() != 3) {
        fail(name + " is not an MXFP4 expert bank");
    }
    const artifact::TensorObject& tensor = store.reader.directory().tensor(found->second);
    BankRef bank;
    bank.streamed = true;
    bank.file_offset = tensor.offset;
    bank.stride = geometry.expert_stride;
    bank.scale_off = geometry.scale_offset;
    bank.count = static_cast<int>(geometry.shape[0]);
    bank.rows = static_cast<int>(geometry.shape[1]);
    bank.cols = static_cast<int>(geometry.shape[2]);
    return bank;
}

BankRef bank_of(const Store& store, const std::string& name) {
    if (store.deferred.contains(name)) { return bank_streamed(store, name); }
    const WeightParent& parent = store.parent(name);
    if (parent.geometry.format != QType::MXFP4 || parent.geometry.shape.size() != 3) {
        fail(name + " is not an MXFP4 expert bank");
    }
    BankRef bank;
    bank.base = reinterpret_cast<const std::uint8_t*>(parent.data);
    bank.stride = parent.geometry.expert_stride;
    bank.scale_off = parent.geometry.scale_offset;
    bank.count = static_cast<int>(parent.geometry.shape[0]);
    bank.rows = static_cast<int>(parent.geometry.shape[1]);
    bank.cols = static_cast<int>(parent.geometry.shape[2]);
    return bank;
}

std::vector<std::int32_t> read_i32(const artifact::Reader& reader, artifact::ObjectHandle handle) {
    const auto bytes = reader.read_object(handle);
    if (bytes.size() % 4u != 0) { fail("int32 tensor is not a whole number of words"); }
    std::vector<std::int32_t> out(bytes.size() / 4u);
    std::memcpy(out.data(), bytes.data(), bytes.size());
    return out;
}

std::vector<std::int64_t> widen(const std::vector<std::int32_t>& values) {
    std::vector<std::int64_t> out(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) { out[i] = values[i]; }
    return out;
}

void read_multipliers(const artifact::Json& meta, int layers, int ngram, std::vector<std::int64_t>& out) {
    out.clear();
    if (meta.contains("engram_multipliers_str")) {
        const auto& rows = meta.at("engram_multipliers_str");
        for (const auto& row : rows) {
            for (const auto& cell : row) {
                out.push_back(std::strtoll(cell.get<std::string>().c_str(), nullptr, 10));
            }
        }
    } else if (meta.contains("engram_multipliers")) {
        for (const auto& row : meta.at("engram_multipliers")) {
            for (const auto& cell : row) { out.push_back(cell.get<std::int64_t>()); }
        }
    } else {
        fail("metadata has no engram multipliers");
    }
    if (static_cast<int>(out.size()) != layers * ngram) { fail("engram multiplier rank"); }
}

std::string gib(std::uint64_t bytes) {
    std::ostringstream text;
    text.setf(std::ios::fixed);
    text.precision(2);
    text << (static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0));
    return text.str();
}

void bind_layer(Store& store, LayerWeights& layer, const Config& cfg, const std::string& prefix, int index) {
    layer.layer = index;
    layer.ratio = cfg.ratio_of(index);
    layer.kv_source = cfg.is_kv_source(index);
    layer.index_source = cfg.is_index_source(index);
    layer.candidate_source = index == cfg.candidate_source;
    layer.use_candidates = cfg.candidate_source >= 0 && index > cfg.candidate_source && layer.index_source;
    layer.engram = cfg.engram_index(index);
    layer.attn_norm = bf16_of(store, prefix + ".attn_norm.weight");
    layer.ffn_norm = bf16_of(store, prefix + ".ffn_norm.weight");
    layer.sink = f32_of(store, prefix + ".attn.attn_sink");
    layer.q_norm = bf16_of(store, prefix + ".attn.q_norm.weight");
    layer.kv_norm = bf16_of(store, prefix + ".attn.kv_norm.weight");
    layer.wq_a = mx_of(store, prefix + ".attn.wq_a.weight");
    layer.wq_b = mx_of(store, prefix + ".attn.wq_b.weight");
    layer.wkv = mx_of(store, prefix + ".attn.wkv.weight");
    layer.wo_a = mx_of(store, prefix + ".attn.wo_a.weight");
    layer.wo_b = mx_of(store, prefix + ".attn.wo_b.weight");
    layer.gate_w = bf16_of(store, prefix + ".ffn.gate.weight");
    layer.gate_bias = f32_of(store, prefix + ".ffn.gate.bias");
    if (store.has(prefix + ".ffn.gate.bias_vl")) {
        layer.gate_bias_vl = f32_of(store, prefix + ".ffn.gate.bias_vl");
    }
    layer.hc_attn_fn = f32_of(store, prefix + ".hc_attn_fn");
    layer.hc_attn_base = f32_of(store, prefix + ".hc_attn_base");
    layer.hc_attn_scale = f32_of(store, prefix + ".hc_attn_scale");
    layer.hc_ffn_fn = f32_of(store, prefix + ".hc_ffn_fn");
    layer.hc_ffn_base = f32_of(store, prefix + ".hc_ffn_base");
    layer.hc_ffn_scale = f32_of(store, prefix + ".hc_ffn_scale");
    layer.shared_w1 = mx_of(store, prefix + ".ffn.shared_experts.w1.weight");
    layer.shared_w2 = mx_of(store, prefix + ".ffn.shared_experts.w2.weight");
    layer.shared_w3 = mx_of(store, prefix + ".ffn.shared_experts.w3.weight");
    layer.routed_w1 = bank_of(store, prefix + ".ffn.experts.w1.weight");
    layer.routed_w2 = bank_of(store, prefix + ".ffn.experts.w2.weight");
    layer.routed_w3 = bank_of(store, prefix + ".ffn.experts.w3.weight");
    if (layer.kv_source) {
        layer.comp_norm = bf16_of(store, prefix + ".attn.compressor.norm.weight");
        layer.comp_wkv = bf16_of(store, prefix + ".attn.compressor.wkv.weight");
        if (layer.ratio > 1) {
            layer.comp_wgate = bf16_of(store, prefix + ".attn.compressor.wgate.weight");
        }
    }
    if (layer.index_source) {
        layer.index_wq_b = mx_of(store, prefix + ".attn.indexer.wq_b.weight");
        layer.index_weights = bf16_of(store, prefix + ".attn.indexer.weights_proj.weight");
        if (layer.kv_source) {
            layer.index_wk = bf16_of(store, prefix + ".attn.indexer.wk.weight");
            layer.index_k_norm = bf16_of(store, prefix + ".attn.indexer.k_norm.weight");
        }
    }
    if (layer.engram >= 0) {
        layer.engram_wkv = mx_of(store, prefix + ".engram.wkv.weight");
        layer.engram_q = bf16_of(store, prefix + ".engram.q_weight");
        layer.engram_k = bf16_of(store, prefix + ".engram.k_weight");
    }
}

void request_layer(Store& store, const Config& cfg, const std::string& prefix, int index) {
    const char* fixed[] = {".attn_norm.weight", ".ffn_norm.weight", ".attn.attn_sink",
                           ".attn.q_norm.weight", ".attn.kv_norm.weight", ".attn.wq_a.weight",
                           ".attn.wq_b.weight", ".attn.wkv.weight", ".attn.wo_a.weight",
                           ".attn.wo_b.weight", ".ffn.gate.weight", ".ffn.gate.bias",
                           ".hc_attn_fn", ".hc_attn_base", ".hc_attn_scale", ".hc_ffn_fn",
                           ".hc_ffn_base", ".hc_ffn_scale", ".ffn.shared_experts.w1.weight",
                           ".ffn.shared_experts.w2.weight", ".ffn.shared_experts.w3.weight",
                           ".ffn.experts.w1.weight", ".ffn.experts.w2.weight", ".ffn.experts.w3.weight"};
    for (const char* tail : fixed) { store.want(prefix + tail); }
    store.want_if(prefix + ".ffn.gate.bias_vl");
    if (cfg.is_kv_source(index)) {
        store.want(prefix + ".attn.compressor.norm.weight");
        store.want(prefix + ".attn.compressor.wkv.weight");
        if (cfg.ratio_of(index) > 1) { store.want(prefix + ".attn.compressor.wgate.weight"); }
    }
    if (cfg.is_index_source(index)) {
        store.want(prefix + ".attn.indexer.wq_b.weight");
        store.want(prefix + ".attn.indexer.weights_proj.weight");
        if (cfg.is_kv_source(index)) {
            store.want(prefix + ".attn.indexer.wk.weight");
            store.want(prefix + ".attn.indexer.k_norm.weight");
        }
    }
    if (cfg.engram_index(index) >= 0) {
        store.want(prefix + ".engram.wkv.weight");
        store.want(prefix + ".engram.q_weight");
        store.want(prefix + ".engram.k_weight");
    }
}

int meta_int(const artifact::Json& meta, const char* key, int fallback) {
    if (meta.contains(key) && meta.at(key).is_number()) { return meta.at(key).get<int>(); }
    if (meta.contains("vision_config") && meta.at("vision_config").contains(key) &&
        meta.at("vision_config").at(key).is_number()) {
        return meta.at("vision_config").at(key).get<int>();
    }
    return fallback;
}

int vision_layer_count(const Store& store, const artifact::Json& meta) {
    if (meta.contains("vision_n_layers") && meta.at("vision_n_layers").is_number()) {
        return meta.at("vision_n_layers").get<int>();
    }
    if (!store.has("vision.norm.weight")) { return 0; }
    int count = 0;
    while (store.has("vision.blocks." + std::to_string(count) + ".norm1.weight")) { ++count; }
    return count;
}

void request_vision(Store& store, int layers) {
    if (layers <= 0) { return; }
    const char* names[] = {"vision.patch_embed.proj.weight", "vision.patch_embed.proj.bias", "vision.norm.weight",
                           "image_start", "image_end", "image_newline", "aligner.w1.weight", "aligner.w1.bias",
                           "aligner.w2.weight", "aligner.w2.bias"};
    for (const char* name : names) { store.want(name); }
    for (int layer = 0; layer < layers; ++layer) {
        const std::string prefix = "vision.blocks." + std::to_string(layer);
        const char* tails[] = {".norm1.weight", ".norm2.weight", ".attn.wqkv.weight", ".attn.wqkv.bias",
                               ".attn.wo.weight", ".attn.wo.bias", ".mlp.w1.weight", ".mlp.w2.weight"};
        for (const char* tail : tails) { store.want(prefix + tail); }
    }
}

void check_drafter_dtype(QType format, const std::string& dtype, const std::string& name) {
    if (dtype == "BF16" || dtype == "bfloat16") {
        if (format != QType::BF16) { fail(name + " drafter dtype"); }
        return;
    }
    if (dtype == "F32" || dtype == "float32") {
        if (format != QType::FP32) { fail(name + " drafter dtype"); }
        return;
    }
    if (dtype == "U8" || dtype == "I8") {
        if (format != QType::MXFP4 && format != QType::MXFP8 && format != QType::BF16) {
            fail(name + " drafter dtype");
        }
        return;
    }
    if (dtype == "F8_E4M3" || dtype == "F8_E4M3FN") {
        if (format != QType::MXFP8 && format != QType::FP8_E4M3FN && format != QType::FP8_E4M3FN_ROW_BF16) {
            fail(name + " drafter dtype");
        }
        return;
    }
    fail(name + " drafter dtype " + dtype);
}

void upload(Store& store, DeviceContext& device) {
    artifact::MaterializationPlan plan;
    plan.source = &store.reader;
    plan.object_count = store.reader.directory().objects.size();
    std::uint64_t cursor = 0;
    for (const auto& [name, handle] : store.index) {
        (void)name;
        const WeightGeometry& geometry = store.reader.geometry(handle);
        const std::uint64_t aligned = artifact::align_up(cursor, geometry.alignment, "drafter weight");
        plan.device_objects.push_back({handle, aligned, geometry.bytes, geometry.alignment});
        cursor = artifact::checked_add(aligned, geometry.bytes, "drafter weight");
    }
    plan.device_capacity_bytes = cursor;
    store.resident = std::make_unique<artifact::MaterializedArtifact>(
        artifact::materialize(store.reader, std::move(plan), device, nullptr));
}

void overlay_ninfer(Store& main, const std::filesystem::path& path, DeviceContext& device) {
    Store extra(path);
    for (const auto& [name, handle] : main.index) {
        if (name.rfind("mtp.", 0) != 0) { continue; }
        if (!extra.has(name)) { fail("drafter missing " + name); }
        const WeightGeometry& have = main.reader.geometry(handle);
        const WeightGeometry& next = extra.reader.geometry(extra.reader.find(name));
        if (have.format != next.format || have.shape != next.shape || have.bytes != next.bytes) {
            fail("drafter shape mismatch " + name);
        }
        extra.want(name);
    }
    upload(extra, device);
    for (const auto& [name, handle] : extra.index) {
        const WeightParent& src = extra.resident->device_parent(handle);
        void* dst = const_cast<std::byte*>(main.parent(name).data);
        CUDA_CHECK(cudaMemcpy(dst, src.data, src.geometry.bytes, cudaMemcpyDeviceToDevice));
    }
}

void overlay_safetensors(Store& main, const std::filesystem::path& path, std::unordered_set<std::string>& replaced) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { fail("cannot open drafter " + path.string()); }
    std::uint64_t header_bytes = 0;
    in.read(reinterpret_cast<char*>(&header_bytes), 8);
    if (!in || header_bytes > (256ull << 20)) { fail("drafter safetensors header"); }
    std::string header(static_cast<std::size_t>(header_bytes), '\0');
    in.read(header.data(), static_cast<std::streamsize>(header_bytes));
    const std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const artifact::Json json = artifact::parse_json(header, path.string());
    for (auto it = json.begin(); it != json.end(); ++it) {
        if (it.key() == "__metadata__" || it.key().rfind("mtp.", 0) != 0) { continue; }
        if (!main.index.contains(it.key())) { fail("drafter tensor is not in the model: " + it.key()); }
        const auto begin = it.value().at("data_offsets").at(0).get<std::uint64_t>();
        const auto end = it.value().at("data_offsets").at(1).get<std::uint64_t>();
        const WeightGeometry& geometry = main.reader.geometry(main.index.at(it.key()));
        if (end < begin || end - begin != geometry.bytes || end > data.size()) {
            fail("drafter size mismatch " + it.key());
        }
        check_drafter_dtype(geometry.format, it.value().at("dtype").get<std::string>(), it.key());
        void* dst = const_cast<std::byte*>(main.parent(it.key()).data);
        CUDA_CHECK(cudaMemcpy(dst, data.data() + begin, geometry.bytes, cudaMemcpyHostToDevice));
        replaced.insert(it.key());
    }
}

void bind_vision(Store& store, LoadedModel& model, const artifact::Json& meta, int layers) {
    if (layers <= 0) { return; }
    model.vision = std::make_unique<VisionState>();
    VisionState& vision = *model.vision;
    vision.present = true;
    vision.layers.resize(static_cast<std::size_t>(layers));
    const WeightGeometry& norm = store.reader.geometry(store.index.at("vision.norm.weight"));
    const int dim = static_cast<int>(norm.shape.at(0));
    int heads = meta_int(meta, "num_attention_heads", 0);
    if (heads <= 0 || dim % heads != 0) { heads = dim % 64 == 0 ? dim / 64 : dim / 16; }
    const WeightGeometry& w1 = store.reader.geometry(store.index.at("vision.blocks.0.mlp.w1.weight"));
    const WeightGeometry& patch = store.reader.geometry(store.index.at("vision.patch_embed.proj.weight"));
    int patch_size = 14;
    if (patch.shape.size() >= 2) {
        const int flat = static_cast<int>(patch.shape[1]);
        for (int side = 1; side < 64; ++side) {
            if (3 * side * side == flat) { patch_size = side; }
        }
    }
    vision.config.layers = layers;
    vision.config.dim = dim;
    vision.config.heads = heads;
    vision.config.inter = static_cast<int>(w1.shape.at(0) / 2);
    vision.config.patch = patch_size;
    vision.config.downsample = meta_int(meta, "vision_downsample_ratio", meta_int(meta, "downsample_ratio", 2));
    vision.config.text_dim = model.config.hidden;
    for (int layer = 0; layer < layers; ++layer) {
        const std::string prefix = "vision.blocks." + std::to_string(layer);
        vision::LayerWeights& item = vision.layers[static_cast<std::size_t>(layer)];
        item.norm1 = bf16_of(store, prefix + ".norm1.weight");
        item.norm2 = bf16_of(store, prefix + ".norm2.weight");
        item.wqkv = bf16_of(store, prefix + ".attn.wqkv.weight");
        item.wqkv_bias = bf16_of(store, prefix + ".attn.wqkv.bias");
        item.wo = bf16_of(store, prefix + ".attn.wo.weight");
        item.wo_bias = bf16_of(store, prefix + ".attn.wo.bias");
        item.w1 = bf16_of(store, prefix + ".mlp.w1.weight");
        item.w2 = bf16_of(store, prefix + ".mlp.w2.weight");
    }
    vision.weights.layers = vision.layers.data();
    vision.weights.n_layers = layers;
    vision.weights.patch = bf16_of(store, "vision.patch_embed.proj.weight");
    vision.weights.patch_bias = bf16_of(store, "vision.patch_embed.proj.bias");
    vision.weights.final_norm = bf16_of(store, "vision.norm.weight");
    vision.weights.aligner_w1 = bf16_of(store, "aligner.w1.weight");
    vision.weights.aligner_b1 = bf16_of(store, "aligner.w1.bias");
    vision.weights.aligner_w2 = bf16_of(store, "aligner.w2.weight");
    vision.weights.aligner_b2 = bf16_of(store, "aligner.w2.bias");
    vision.weights.image_start = bf16_of(store, "image_start");
    vision.weights.image_end = bf16_of(store, "image_end");
    vision.weights.image_newline = bf16_of(store, "image_newline");
    vision.weights.config = vision.config;
}

void overlay_drafter(Store& main, const std::string& path, DeviceContext& device) {
    if (path.empty()) { return; }
    const std::filesystem::path root(path);
    if (!std::filesystem::is_directory(root) && root.extension() != ".safetensors") {
        overlay_ninfer(main, root, device);
        return;
    }
    std::vector<std::filesystem::path> files;
    if (std::filesystem::is_directory(root)) {
        for (const auto& entry : std::filesystem::directory_iterator(root)) {
            if (entry.path().extension() == ".safetensors") { files.push_back(entry.path()); }
        }
    } else {
        files.push_back(root);
    }
    if (files.empty()) { fail("drafter directory has no safetensors"); }
    std::unordered_set<std::string> replaced;
    for (const std::filesystem::path& file : files) { overlay_safetensors(main, file, replaced); }
    for (const auto& [name, handle] : main.index) {
        (void)handle;
        if (name.rfind("mtp.", 0) == 0 && !replaced.contains(name)) { fail("drafter missing " + name); }
    }
}

} // namespace

LoadedModel::LoadedModel() = default;
LoadedModel::~LoadedModel() = default;
LoadedModel::LoadedModel(LoadedModel&&) noexcept = default;
LoadedModel& LoadedModel::operator=(LoadedModel&&) noexcept = default;

EngramHashTables LoadedModel::hash_view() const {
    EngramHashTables tables;
    tables.vocab = config.vocab;
    tables.pad_id = compressed_pad;
    tables.n_layers = static_cast<std::int32_t>(config.engram_layers.size());
    tables.max_ngram = config.engram_ngram;
    tables.n_heads = config.engram_heads;
    tables.token_map = token_map.data();
    tables.multipliers = multipliers.data();
    tables.primes = primes.data();
    tables.offsets = offsets.data();
    return tables;
}

const float* LoadedModel::rope_for(int layer) const {
    const DeviceBuffer& table = config.yarn_rope(layer) ? rope_yarn : rope_plain;
    return static_cast<const float*>(table.p);
}

void LoadedModel::ensure_rope(int rows, cudaStream_t stream) {
    if (rows <= rope_rows) { return; }
    const std::size_t floats = kernels::rope_table_floats(rows, config.rope_dim);
    std::vector<float> host(floats);
    kernels::RopeTableSpec spec;
    spec.rope_dim = config.rope_dim;
    spec.seq_len = rows;
    spec.base = config.rope_theta;
    kernels::build_rope_table(spec, host.data());
    rope_plain = DeviceBuffer(floats * sizeof(float));
    rope_plain.copy_from_host(host.data(), floats * sizeof(float));
    spec.base = config.compress_rope_theta;
    spec.original_seq_len = config.original_seq_len;
    spec.factor = config.rope_factor;
    spec.beta_fast = config.beta_fast;
    spec.beta_slow = config.beta_slow;
    kernels::build_rope_table(spec, host.data());
    rope_yarn = DeviceBuffer(floats * sizeof(float));
    rope_yarn.copy_from_host(host.data(), floats * sizeof(float));
    rope_rows = rows;
    (void)stream;
}

LoadedModel load_model(const std::string& artifact_path, DeviceContext& device) {
    return load_model(artifact_path, device, LoadOptions{});
}

LoadedModel load_model(const std::string& artifact_path, DeviceContext& device, const LoadOptions& options) {
    device.bind_to_current_thread();
    Store store(artifact_path);
    LoadedModel model;
    model.artifact_path = artifact_path;
    model.config = config_from_metadata(store.reader.directory().metadata);
    const Config& cfg = model.config;
    if (cfg.engram_layers.empty()) { fail("the checkpoint has no Engram layers"); }
    const artifact::Json& meta = store.reader.directory().metadata;
    const int vision_layers = vision_layer_count(store, meta);
    const bool host_embed = options.embed_on_host && cfg.hidden >= 4096;

    store.want("embed.weight");
    store.want("head.weight");
    store.want("norm.weight");
    for (const char* name : {"engram.token_map", "engram.primes", "engram.offsets"}) {
        if (!store.has(name)) { fail(std::string("missing ") + name); }
    }
    for (int layer = 0; layer < cfg.layers; ++layer) {
        request_layer(store, cfg, "layers." + std::to_string(layer), layer);
    }
    for (int stage = 0; stage < cfg.mtp; ++stage) {
        const int index = cfg.layers + stage;
        const std::string prefix = "mtp." + std::to_string(stage);
        request_layer(store, cfg, prefix, index);
        if (stage == 0) {
            store.want(prefix + ".main_proj.weight");
            store.want(prefix + ".main_norm.weight");
        }
        if (stage == cfg.mtp - 1) {
            store.want(prefix + ".norm.weight");
            store.want(prefix + ".markov_head.embed.weight");
            store.want(prefix + ".markov_head.head.weight");
            store.want(prefix + ".confidence_head.proj.weight");
        }
    }
    request_vision(store, vision_layers);

    const bool keep_mtp_experts = !options.drafter_path.empty();
    auto is_expert = [](const std::string& name) {
        return name.find(".ffn.experts.") != std::string::npos;
    };
    artifact::MaterializationPlan plan;
    std::uint64_t cursor = 0;
    auto fill_plan = [&](bool defer) {
        plan = artifact::MaterializationPlan{};
        plan.source = &store.reader;
        plan.object_count = store.reader.directory().objects.size();
        store.deferred.clear();
        store.expert_bytes = 0;
        cursor = 0;
        for (const auto& [name, handle] : store.index) {
            const WeightGeometry& geometry = store.reader.geometry(handle);
            const bool expert = is_expert(name);
            if (expert) { store.expert_bytes += geometry.bytes; }
            const bool mtp = name.rfind("mtp.", 0) == 0;
            if (defer && expert && !(keep_mtp_experts && mtp)) {
                store.deferred.insert(name);
                continue;
            }
            if (host_embed && name == "embed.weight") {
                artifact::HostPlacement host;
                host.object = handle;
                host.data = store.reader.read_object(handle);
                plan.host_objects.push_back(std::move(host));
                continue;
            }
            const std::uint64_t aligned = artifact::align_up(cursor, geometry.alignment, "device weight");
            plan.device_objects.push_back({handle, aligned, geometry.bytes, geometry.alignment});
            cursor = artifact::checked_add(aligned, geometry.bytes, "device weight");
        }
        plan.device_capacity_bytes = cursor;
    };

    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    if (const auto nvml = nvml_device_memory(device.device)) {
        free_bytes = std::min(free_bytes, static_cast<std::size_t>(nvml->free_bytes));
    }
    const std::uint64_t headroom = 256ull << 20;
    bool defer = options.defer_experts;
    fill_plan(defer);
    if (!defer && cursor + headroom > free_bytes) {
        defer = true;
        fill_plan(true);
    }
    if (cursor + headroom > free_bytes) {
        fail("DeepSeek-V4.1 routed experts do not fit in free VRAM (need " + gib(cursor) +
             " GiB, experts " + gib(store.expert_bytes) + " GiB, free " + gib(free_bytes) + " GiB)");
    }

    store.resident = std::make_unique<artifact::MaterializedArtifact>(
        artifact::materialize(store.reader, std::move(plan), device, nullptr));
    overlay_drafter(store, options.drafter_path, device);

    if (host_embed) {
        const WeightParent& parent = store.resident->host_parent(store.index.at("embed.weight"));
        if (parent.geometry.format != QType::BF16 || parent.data == nullptr) { fail("embed.weight is not host BF16"); }
        model.embed_host = true;
        model.weights.embed = parent.data;
    } else {
        model.weights.embed = bf16_of(store, "embed.weight");
    }
    model.weights.head = bf16_of(store, "head.weight");
    model.weights.final_norm = bf16_of(store, "norm.weight");
    model.weights.layers.resize(static_cast<std::size_t>(cfg.blocks()));
    for (int layer = 0; layer < cfg.layers; ++layer) {
        bind_layer(store, model.weights.layers[static_cast<std::size_t>(layer)], cfg,
                   "layers." + std::to_string(layer), layer);
    }
    for (int stage = 0; stage < cfg.mtp; ++stage) {
        const int index = cfg.layers + stage;
        const std::string prefix = "mtp." + std::to_string(stage);
        LayerWeights& layer = model.weights.layers[static_cast<std::size_t>(index)];
        bind_layer(store, layer, cfg, prefix, index);
        if (stage == 0) {
            layer.main_proj = mx_of(store, prefix + ".main_proj.weight");
            layer.main_norm = bf16_of(store, prefix + ".main_norm.weight");
        }
        if (stage == cfg.mtp - 1) {
            layer.draft_norm = bf16_of(store, prefix + ".norm.weight");
            layer.markov_embed = bf16_of(store, prefix + ".markov_head.embed.weight");
            layer.markov_head = bf16_of(store, prefix + ".markov_head.head.weight");
            const WeightParent& proj = store.parent(prefix + ".confidence_head.proj.weight");
            const int count = cfg.hidden + cfg.markov;
            if (proj.geometry.format == QType::FP32) {
                layer.confidence = reinterpret_cast<const float*>(proj.data);
            } else if (proj.geometry.format == QType::BF16) {
                model.confidence_fp32 = DeviceBuffer(static_cast<std::size_t>(count) * sizeof(float));
                exec::promote_bf16(proj.data, static_cast<float*>(model.confidence_fp32.p), count,
                                   device.stream);
                layer.confidence = static_cast<const float*>(model.confidence_fp32.p);
            } else {
                fail("confidence projection is neither BF16 nor FP32");
            }
        }
    }

    bind_vision(store, model, meta, vision_layers);

    model.compressed_pad = meta.at("engram_compressed_pad_id").get<int>();
    model.token_map = read_i32(store.reader, store.reader.find("engram.token_map"));
    model.primes = widen(read_i32(store.reader, store.reader.find("engram.primes")));
    model.offsets = widen(read_i32(store.reader, store.reader.find("engram.offsets")));
    read_multipliers(meta, static_cast<int>(cfg.engram_layers.size()), cfg.engram_ngram, model.multipliers);
    if (static_cast<int>(model.token_map.size()) != cfg.vocab) { fail("token map rank"); }
    const int prime_count = static_cast<int>(cfg.engram_layers.size()) * (cfg.engram_ngram - 1) * cfg.engram_heads;
    if (static_cast<int>(model.primes.size()) != prime_count ||
        static_cast<int>(model.offsets.size()) != prime_count) {
        fail("engram prime or offset rank");
    }

    const std::filesystem::path side = cfg.engram_artifact.empty()
                                           ? std::filesystem::path(artifact_path).replace_extension(".engram.ninfer")
                                           : std::filesystem::path(artifact_path).parent_path() / cfg.engram_artifact;
    if (options.engram == EngramResidency::Disk) {
        model.engram_rows = EngramDiskTable::open(side, cfg.engram_layers, options.engram_cache_mib);
        model.engram_gather_threads = 32;
    } else {
        artifact::Reader engram_reader(side);
        std::vector<EngramRamLayer> rows;
        int row_bytes = 0;
        for (std::size_t i = 0; i < cfg.engram_layers.size(); ++i) {
            const std::string name = "layers." + std::to_string(cfg.engram_layers[i]) + ".engram.embed.weight";
            const artifact::ObjectHandle handle = engram_reader.find(name);
            const WeightGeometry& geometry = engram_reader.geometry(handle);
            if (geometry.format != QType::FP8_ENGRAM) { fail(name + " is not an Engram table"); }
            if (row_bytes == 0) { row_bytes = static_cast<int>(geometry.code_bytes_per_row); }
            const auto& tensor = engram_reader.directory().tensor(handle);
            const int nodes = std::max(ninfer::numa_node_count(), 1);
            NumaBuffer buffer(static_cast<std::size_t>(tensor.bytes),
                              static_cast<int>(i % static_cast<std::size_t>(nodes)), true);
            engram_reader.read_range(tensor.offset, tensor.bytes,
                                     std::span<std::byte>(buffer.data(), buffer.size()), 8, false);
            EngramRamLayer layer;
            layer.data = buffer.data();
            layer.rows = static_cast<std::int64_t>(geometry.shape[0]);
            layer.stride = row_bytes;
            rows.push_back(layer);
            model.engram_storage.push_back(std::move(buffer));
            rows.back().data = model.engram_storage.back().data();
        }
        model.engram_rows = std::make_unique<EngramRamTable>(row_bytes, std::move(rows));
    }

    struct NormItem {
        const void** slot = nullptr;
        int count         = 0;
    };
    std::vector<NormItem> norms;
    int norm_floats = 0;
    auto take_norm = [&](const void*& slot, int count) {
        if (slot == nullptr || count <= 0) { return; }
        norms.push_back(NormItem{&slot, count});
        norm_floats += count;
    };
    for (LayerWeights& layer : model.weights.layers) {
        take_norm(layer.kv_norm, cfg.head_dim);
        take_norm(layer.comp_norm, cfg.head_dim);
        take_norm(layer.index_k_norm, cfg.index_dim);
    }
    if (norm_floats > 0) {
        model.norm_fp32 = DeviceBuffer(static_cast<std::size_t>(norm_floats) * sizeof(float));
        auto* dst = static_cast<float*>(model.norm_fp32.p);
        int cursor = 0;
        for (const NormItem& item : norms) {
            exec::promote_bf16(*item.slot, dst + cursor, item.count, device.stream);
            *item.slot = dst + cursor;
            cursor += item.count;
        }
    }

    model.artifact = std::move(store.resident);
    device.synchronize();
    return model;
}

} // namespace ninfer::models::deepseek_v41
