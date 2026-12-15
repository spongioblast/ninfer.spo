#include "models/deepseek_v41/execution/forward.h"
#include "models/deepseek_v41/execution/embed_host.h"

#include "models/deepseek_v41/execution/attention_step.h"
#include "models/deepseek_v41/execution/elem.h"
#include "models/deepseek_v41/kernels/core/launch.h"

#include "core/device.h"
#include "core/nvtx.h"

#include <cuda_bf16.h>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::models::deepseek_v41 {
namespace {

void require(bool ok, const char* message) {
    if (!ok) { throw std::invalid_argument(message); }
}

constexpr int kInlineEngramRows = 4096;

std::string dump_dir;
int dump_step = 0;
RouteObserver route_fn = nullptr;
void* route_user = nullptr;

// Dumps keep the leading token rows only, so a long prefill chunk stays a few MB per tensor.
std::size_t dump_n(int n) { return static_cast<std::size_t>(n < 64 ? n : 64); }

void dump_bytes(const char* name, const void* src, std::size_t bytes, bool bf16, cudaStream_t stream) {
    if (dump_dir.empty() || src == nullptr || bytes == 0) { return; }
    std::vector<unsigned char> host(bytes);
    CUDA_CHECK(cudaMemcpyAsync(host.data(), src, bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> out(bf16 ? bytes / 2u : bytes / 4u);
    if (bf16) {
        for (std::size_t i = 0; i < out.size(); ++i) {
            out[i] = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(host.data())[i]);
        }
    } else {
        std::memcpy(out.data(), host.data(), bytes);
    }
    const auto path = std::filesystem::path(dump_dir) / (std::to_string(dump_step) + "_" + name + ".f32");
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size() * 4u));
}

int target_slot(const Config& cfg, int layer) {
    for (int i = 0; i < static_cast<int>(cfg.targets.size()); ++i) {
        if (cfg.targets[static_cast<std::size_t>(i)] == layer) { return i; }
    }
    return -1;
}

__global__ void cast_fp32_bf16(const float* x, __nv_bfloat16* y, int n) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) { y[i] = __float2bfloat16(x[i]); }
}

void cast_moe(const float* x, void* y, int n, cudaStream_t stream) {
    if (n <= 0) { return; }
    cast_fp32_bf16<<<(n + 255) / 256, 256, 0, stream>>>(x, static_cast<__nv_bfloat16*>(y), n);
    CUDA_CHECK(cudaGetLastError());
}

void moe(LoadedModel& model, SequenceState& state, const LayerWeights& layer, const void* x, void* y,
         const std::uint8_t* image, int n, cudaStream_t stream) {
    const Config& cfg = model.config;
    Memory& mem = state.memory;
    const int experts = cfg.expert_count(layer.layer);
    const int k = cfg.expert_topk(layer.layer);
    kernels::router(x, layer.gate_w, layer.gate_bias, layer.gate_bias_vl, image, cfg.gate_temp,
                    cfg.route_scale, cfg.norm_topk && k > 1, mem.expert_ids, mem.routes, mem.scratch, n,
                    cfg.hidden, experts, k, stream);
    if (route_fn != nullptr) { route_fn(layer.layer, mem.expert_ids, n, k, stream, route_user); }
    dump_bytes(("l" + std::to_string(layer.layer) + "_route").c_str(), mem.expert_ids,
               dump_n(n) * static_cast<std::size_t>(k) * 4u, false, stream);
    CUDA_CHECK(cudaMemsetAsync(mem.moe, 0, static_cast<std::size_t>(n) * cfg.hidden * sizeof(float), stream));
    require(model.experts != nullptr, "expert backend is not loaded");
    model.experts->prepare(layer.layer, mem.expert_ids, mem.routes, n, k, stream);
    model.experts->accumulate(layer.layer, x, mem.expert_ids, mem.routes, mem.moe, n, k, stream);
    if (!model.experts->runs_shared()) {
        exec::shared_expert(x, n, layer.shared_w1, layer.shared_w3, layer.shared_w2, cfg.swiglu_limit, mem.moe,
                            mem.scratch, stream);
    }
    cast_moe(mem.moe, y, n * cfg.hidden, stream);
}

void* sublayer(LoadedModel& model, SequenceState& state, const LayerWeights& layer, void* hidden,
               float* pre_in, float* pre_out, bool ffn, const void* main_x, int main_n, int n,
               int start_pos, bool dspark, const std::uint8_t* image, AttnCarry* carry,
               cudaStream_t stream) {
    const Config& cfg = model.config;
    Memory& mem = state.memory;
    const float* fn = ffn ? layer.hc_ffn_fn : layer.hc_attn_fn;
    const float* base = ffn ? layer.hc_ffn_base : layer.hc_attn_base;
    const float* scale = ffn ? layer.hc_ffn_scale : layer.hc_attn_scale;
    const void* norm = ffn ? layer.ffn_norm : layer.attn_norm;
    kernels::hc_mixes(hidden, fn, scale, base, cfg.rms_eps, cfg.hc_eps, cfg.sinkhorn_iters, pre_out,
                      mem.post, mem.comb, n, cfg.hc, cfg.hidden, stream);
    kernels::hc_pre_rmsnorm(hidden, pre_in, norm, cfg.rms_eps, mem.x, n, cfg.hc, cfg.hidden, stream);
    if (!dspark && !ffn) {
        dump_bytes(("l" + std::to_string(layer.layer) + "_attn_x").c_str(), mem.x,
                   dump_n(n) * cfg.hidden * 2u, true, stream);
    }
    if (ffn) {
        nvtx::ScopedRange moe_range(nvtx::Name::Ds41Moe, nvtx::Category::Moe, static_cast<std::uint64_t>(n));
        moe(model, state, layer, mem.x, mem.y, image, n, stream);
        if (!dspark) {
            dump_bytes(("l" + std::to_string(layer.layer) + "_ffn_y").c_str(), mem.y,
                       dump_n(n) * cfg.hidden * 2u, true, stream);
        }
    } else if (dspark) {
        attention_dspark(model, state, layer.layer, mem.x, main_x, mem.y, n, main_n, start_pos, false, stream);
    } else {
        nvtx::ScopedRange attention_range(nvtx::Name::Ds41Attention, nvtx::Category::Attention,
                                          static_cast<std::uint64_t>(n));
        attention_main(model, state, layer.layer, mem.x, mem.y, n, start_pos, *carry, stream);
        if (!dspark) {
            dump_bytes(("l" + std::to_string(layer.layer) + "_attn_y").c_str(), mem.y,
                       dump_n(n) * cfg.hidden * 2u, true, stream);
        }
    }
    void* next = hidden == mem.h0 ? mem.h1 : mem.h0;
    if (dspark) { next = hidden == mem.draft_h0 ? mem.draft_h1 : mem.draft_h0; }
    kernels::hc_post(mem.y, hidden, mem.post, mem.comb, next, n, cfg.hc, cfg.hidden, stream);
    return next;
}

void engram_layer(const LoadedModel& model, SequenceState& state, const LayerWeights& layer, void*& hidden,
                  const std::uint8_t* live, int n, cudaStream_t stream) {
    const Config& cfg = model.config;
    Memory& mem = state.memory;
    const int cols = cfg.engram_cols();
    const int row_bytes = model.engram_rows->row_bytes();
    auto* packed = static_cast<unsigned char*>(mem.engram_packed) +
                   static_cast<std::size_t>(layer.engram) * n * cols * row_bytes;
    kernels::engram_dequant(packed, mem.engram_bf, n, cols, cfg.engram_dim, row_bytes, stream);
    exec::linear_mxfp8(mem.engram_bf, n, layer.engram_wkv, 1, mem.engram_kv, ops::mx::OutDType::BF16,
                       mem.scratch, stream);
    void* next = hidden == mem.h0 ? mem.h1 : mem.h0;
    kernels::engram_gate(hidden, mem.engram_kv, layer.engram_q, layer.engram_k, live, cfg.rms_eps, 1e-6f,
                         next, n, cfg.hc, cfg.hidden, stream);
    hidden = next;
}

void remember_tokens(SequenceState& state, const ChunkRequest& request) {
    if (request.start_pos > static_cast<int>(state.tokens.size())) {
        throw std::invalid_argument("token chunk leaves a gap in the sequence");
    }
    if (request.start_pos < static_cast<int>(state.tokens.size())) {
        state.tokens.resize(static_cast<std::size_t>(request.start_pos));
        state.image.resize(static_cast<std::size_t>(request.start_pos));
    }
    state.tokens.insert(state.tokens.end(), request.token_ids, request.token_ids + request.n);
    if (request.image_mask == nullptr) {
        state.image.insert(state.image.end(), static_cast<std::size_t>(request.n), 0);
    } else {
        state.image.insert(state.image.end(), request.image_mask, request.image_mask + request.n);
    }
    state.set_length(request.start_pos + request.n);
}

} // namespace

void run_dspark_stage(LoadedModel& model, SequenceState& state, int layer_index, void*& hidden,
                      float*& pre_mix, const void* main_x, int main_n, int start_pos, bool seed,
                      cudaStream_t stream) {
    const LayerWeights& layer = model.weights.layers[static_cast<std::size_t>(layer_index)];
    if (seed) {
        attention_dspark(model, state, layer_index, nullptr, main_x, nullptr, 0, main_n, start_pos, true,
                         stream);
        return;
    }
    float* produced = pre_mix == state.memory.pre0 ? state.memory.pre1 : state.memory.pre0;
    const int n = model.config.block_size;
    hidden = sublayer(model, state, layer, hidden, pre_mix, produced, false, main_x, main_n, n, start_pos,
                      true, nullptr, nullptr, stream);
    pre_mix = produced;
    produced = pre_mix == state.memory.pre0 ? state.memory.pre1 : state.memory.pre0;
    hidden = sublayer(model, state, layer, hidden, pre_mix, produced, true, nullptr, 0, n, start_pos, true,
                      nullptr, nullptr, stream);
    pre_mix = produced;
}

void forward_chunk(LoadedModel& model, SequenceState& state, const ChunkRequest& request,
                   float* logits_host, ChunkResult* device_out, cudaStream_t stream) {
    const Config& cfg = model.config;
    const int n = request.n;
    require(n > 0 && n <= state.max_batch() && request.start_pos >= 0 && request.start_pos + n <= state.max_seq(),
            "token chunk is outside the sequence allocation");
    require(request.token_ids != nullptr, "token chunk has no ids");
    nvtx::ScopedRange chunk_range(nvtx::Name::Ds41Chunk, n > 64 ? nvtx::Category::Prefill : nvtx::Category::Decode,
                                  static_cast<std::uint64_t>(n));
    begin_chunk_undo(state, request.start_pos, n);
    if (model.experts != nullptr) {
        nvtx::ScopedRange step_range(nvtx::Name::Ds41OnStep, nvtx::Category::Moe);
        model.experts->on_step(n, stream);
    }
    Memory& mem = state.memory;
    CUDA_CHECK(cudaMemcpyAsync(mem.ids, request.token_ids, static_cast<std::size_t>(n) * 4u,
                               cudaMemcpyHostToDevice, stream));
    const std::uint8_t* image = nullptr;
    std::vector<std::uint8_t> live_host;
    const std::uint8_t* live_device = nullptr;
    if (request.image_mask != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(mem.image, request.image_mask, static_cast<std::size_t>(n),
                                   cudaMemcpyHostToDevice, stream));
        image = mem.image;
        live_host.resize(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) { live_host[static_cast<std::size_t>(i)] = request.image_mask[i] ? 0 : 1; }
        CUDA_CHECK(cudaMemcpyAsync(mem.live, live_host.data(), static_cast<std::size_t>(n),
                                   cudaMemcpyHostToDevice, stream));
        live_device = mem.live;
    }

    place_token_embed(model, request.token_ids, mem.ids, mem.h0, n, cfg.hc, stream);
    apply_image_spans(model, mem.h0, n, cfg.hc, cfg.hidden, request.image_spans, request.image_span_count, stream);
    dump_bytes("embed", mem.h0, dump_n(n) * cfg.hc * cfg.hidden * 2u, true, stream);
    kernels::identity_pre_mix(mem.pre0, n, cfg.hc, stream);

    std::optional<nvtx::ScopedRange> gather_range(std::in_place, nvtx::Name::Ds41EngramGather,
                                                  nvtx::Category::Runtime, static_cast<std::uint64_t>(n));
    const int layers = static_cast<int>(cfg.engram_layers.size());
    const int cols = cfg.engram_cols();
    const int row_bytes = model.engram_rows->row_bytes();
    std::vector<std::int32_t> hashes(static_cast<std::size_t>(n) * layers * cols);
    state.hash.consume(request.token_ids, n, request.start_pos,
                       live_host.empty() ? nullptr : live_host.data(), hashes.data());
    std::vector<std::int32_t> compact(static_cast<std::size_t>(n) * cols);
    auto* pinned = static_cast<unsigned char*>(state.engram_host.data());
    const std::size_t layer_bytes = static_cast<std::size_t>(n) * cols * row_bytes;
    require(layer_bytes * static_cast<std::size_t>(layers) <= state.engram_host.size(),
            "engram gather buffer is short");
    for (int layer = 0; layer < layers; ++layer) {
        for (int token = 0; token < n; ++token) {
            const std::size_t from = (static_cast<std::size_t>(token) * layers + layer) * cols;
            std::memcpy(compact.data() + static_cast<std::size_t>(token) * cols, hashes.data() + from,
                        static_cast<std::size_t>(cols) * 4u);
        }
        auto* disk = dynamic_cast<EngramDiskTable*>(model.engram_rows.get());
        if (disk != nullptr) { disk->prefetch(layer, compact.data(), n * cols); }
        int workers = model.engram_gather_threads;
        if (workers > 32) { workers = 32; }
        // RAM rows are a few hundred bytes each; below this many, starting threads costs more
        // than the copies.
        if (disk == nullptr && n * cols <= kInlineEngramRows) { workers = 1; }
        gather_engram_rows(*model.engram_rows, layer, compact.data(), n, cols, pinned + layer * layer_bytes,
                           workers);
    }
    CUDA_CHECK(cudaMemcpyAsync(mem.engram_packed, pinned, layer_bytes * static_cast<std::size_t>(layers),
                               cudaMemcpyHostToDevice, stream));
    gather_range.reset();
    remember_tokens(state, request);

    void* hidden = mem.h0;
    float* pre = mem.pre0;
    AttnCarry carry;
    for (int layer_index = 0; layer_index < cfg.layers; ++layer_index) {
        nvtx::ScopedRange layer_range(nvtx::Name::Ds41Layer, nvtx::Category::Runtime,
                                      static_cast<std::uint64_t>(layer_index));
        const LayerWeights& layer = model.weights.layers[static_cast<std::size_t>(layer_index)];
        if (layer.engram >= 0) {
            if (layer_index == 1) {
                dump_bytes("l1_pre", hidden, dump_n(n) * cfg.hc * cfg.hidden * 2u, true, stream);
            }
            engram_layer(model, state, layer, hidden, live_device, n, stream);
            if (layer_index == 1) {
                dump_bytes("l1_engram", hidden, dump_n(n) * cfg.hc * cfg.hidden * 2u, true, stream);
            }
        }
        const int slot = target_slot(cfg, layer_index);
        if (slot >= 0) {
            kernels::hc_mean(hidden, mem.mean, n, cfg.hc, cfg.hidden, stream);
            exec::scatter_hidden(mem.mean, state.main_hidden, n, request.start_pos, slot,
                                 static_cast<int>(cfg.targets.size()), cfg.hidden, stream);
        }
        float* produced = pre == mem.pre0 ? mem.pre1 : mem.pre0;
        hidden = sublayer(model, state, layer, hidden, pre, produced, false, nullptr, 0, n, request.start_pos,
                          false, image, &carry, stream);
        pre = produced;
        produced = pre == mem.pre0 ? mem.pre1 : mem.pre0;
        hidden = sublayer(model, state, layer, hidden, pre, produced, true, nullptr, 0, n, request.start_pos,
                          false, image, &carry, stream);
        pre = produced;
        if (layer_index < cfg.layers) {
            dump_bytes(("l" + std::to_string(layer_index) + "_out").c_str(), hidden,
                       dump_n(n) * cfg.hc * cfg.hidden * 2u, true, stream);
        }
    }

    kernels::hc_pre(hidden, pre, mem.hidden, n, cfg.hc, cfg.hidden, stream);
    kernels::rmsnorm(mem.hidden, model.weights.final_norm, cfg.rms_eps, mem.x, n, cfg.hidden, stream);
    dump_bytes("final", mem.x, dump_n(n) * cfg.hidden * 2u, true, stream);
    const int logit_rows = request.all_logits ? n : 1;
    const auto* features = static_cast<const unsigned char*>(mem.x);
    if (!request.all_logits) { features += static_cast<std::size_t>(n - 1) * cfg.hidden * 2u; }
    kernels::head(features, model.weights.head, mem.logits, logit_rows, cfg.hidden, cfg.vocab, stream);
    if (device_out != nullptr) {
        device_out->logit_rows = logit_rows;
        device_out->logits = mem.logits;
        device_out->main_hidden = static_cast<unsigned char*>(state.main_hidden) +
                                  static_cast<std::size_t>(request.start_pos) * cfg.targets.size() * cfg.hidden * 2u;
    }
    if (logits_host != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(logits_host, mem.logits,
                                   static_cast<std::size_t>(logit_rows) * cfg.vocab * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    if (!dump_dir.empty()) { ++dump_step; }
}

void set_activation_dump(const std::string& directory) {
    dump_dir = directory;
    dump_step = 0;
    if (!directory.empty()) { std::filesystem::create_directories(directory); }
}

void set_route_observer(RouteObserver fn, void* user) {
    route_fn = fn;
    route_user = user;
}

} // namespace ninfer::models::deepseek_v41
