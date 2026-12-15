#include "models/deepseek_v41/execution/hybrid.h"
#include "models/deepseek_v41/execution/placement.h"

#include "models/deepseek_v41/config.h"
#include "models/deepseek_v41/execution/cold_slab.h"
#include "models/deepseek_v41/execution/elem.h"
#include "models/deepseek_v41/execution/hybrid_impl.cuh"
#include "models/deepseek_v41/execution/state.h"

#include "artifact/reader.h"
#include "core/device.h"
#include "core/numa_alloc.h"
#include "core/process_tuning.h"
#include "ops/linear/mx/mx_moe_decode.cuh"
#include "ops/linear/mx/mx_moe_prefill.cuh"
#include "ops/linear/mx/mx_ops.h"
#include "ops/linear/mxfp4_cpu/mxfp4_cpu.h"

#include <cuda_bf16.h>

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace ninfer::models::deepseek_v41 {
namespace {

constexpr int kHandshakeTokens = 8;

bool bank_live(const BankRef& bank, int expert) {
    return expert < bank.count && bank.stride > 0 && (bank.base != nullptr || bank.streamed);
}

} // namespace

void HybridExperts::Impl::run_cpu(const Hand& hand) {
    const int n = hand.tokens;
    const int hidden_n = hand.hidden;
    std::fill_n(y_host, static_cast<std::size_t>(n) * hidden_n, 0.f);
    last_experts = 0;
    last_submit_ns = 0;
    if (hand.n_cold <= 0) { return; }
    const auto t0 = std::chrono::steady_clock::now();
    const bool fused_shape = hidden_n == ops::mx::kExpertHidden && inter == ops::mx::kExpertIntermediate;
    std::vector<int> which;
    std::vector<std::vector<int>> tokens;
    std::vector<std::vector<float>> routes;
    for (int i = 0; i < hand.n_cold; ++i) {
        int slot = -1;
        for (int j = 0; j < static_cast<int>(which.size()); ++j) {
            if (which[static_cast<std::size_t>(j)] == hand.expert[i]) { slot = j; }
        }
        if (slot < 0) {
            slot = static_cast<int>(which.size());
            which.push_back(hand.expert[i]);
            tokens.emplace_back();
            routes.emplace_back();
        }
        tokens[static_cast<std::size_t>(slot)].push_back(hand.token[i]);
        routes[static_cast<std::size_t>(slot)].push_back(hand.route[i]);
    }
    last_experts = static_cast<int>(which.size());
    if (fused_shape && pool) {
        std::vector<ops::mxcpu::ExpertJob> jobs(which.size());
        for (std::size_t j = 0; j < which.size(); ++j) {
            jobs[j].weights      = cold_weights(hand.layer, at(hand.layer, which[j]));
            jobs[j].tokens       = tokens[j].data();
            jobs[j].route_weight = routes[j].data();
            jobs[j].m            = static_cast<int>(tokens[j].size());
        }
        pool->submit(jobs.data(), static_cast<int>(jobs.size()), x_host, n, y_host);
        last_submit_ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
        pool->wait();
        sample_pool();
        return;
    }
    std::vector<std::uint16_t> gathered(static_cast<std::size_t>(kHandshakeTokens) * hidden_n);
    for (std::size_t j = 0; j < which.size(); ++j) {
        const Held& expert = at(hand.layer, which[j]);
        const int m = static_cast<int>(tokens[j].size());
        for (int row = 0; row < m; ++row) {
            const int token = tokens[j][static_cast<std::size_t>(row)];
            std::memcpy(gathered.data() + static_cast<std::size_t>(row) * hidden_n,
                        x_host + static_cast<std::size_t>(token) * hidden_n, hidden_n * sizeof(std::uint16_t));
        }
        std::vector<float> local(static_cast<std::size_t>(m) * hidden_n, 0.f);
        const std::vector<std::uint8_t> slab = join_cold(hand.layer, expert);
        const std::uint8_t* w1 = slab.data();
        const std::uint8_t* w3 = w1 + expert.stride1;
        const std::uint8_t* w2 = w3 + expert.stride3;
        cpu_ffn(gathered.data(), routes[j].data(), m, hidden_n, inter, w1, w1 + expert.scale1, w3, w3 + expert.scale3,
                w2, w2 + expert.scale2, local.data());
        for (int row = 0; row < m; ++row) {
            const int token = tokens[j][static_cast<std::size_t>(row)];
            float* dst = y_host + static_cast<std::size_t>(token) * hidden_n;
            const float* src = local.data() + static_cast<std::size_t>(row) * hidden_n;
            for (int lane = 0; lane < hidden_n; ++lane) { dst[lane] += src[lane]; }
        }
    }
}

void HybridExperts::Impl::worker_main() {
    if (pin_worker) { pin_current_thread(reserved); }
    std::uint32_t seen = 0;
    unsigned idle = 0;
    int last_layer = -1;
    auto last_done = std::chrono::steady_clock::now();
    while (run.load(std::memory_order_acquire)) {
        const std::uint32_t now = *reinterpret_cast<volatile std::uint32_t*>(&hand_host->seq);
        if (now == seen) {
            if ((++idle & 63u) == 0u) { _mm_pause(); }
            continue;
        }
        idle = 0;
        std::atomic_thread_fence(std::memory_order_acquire);
        const auto t0 = std::chrono::steady_clock::now();
        const int layer = hand_host->layer;
        const int pairs = hand_host->n_cold;
        try {
            run_cpu(*hand_host);
        } catch (const std::exception& error) {
            std::fprintf(stderr, "hybrid experts: %s\n", error.what());
        }
        const auto t1 = std::chrono::steady_clock::now();
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
        cpu_ns.store(static_cast<std::uint64_t>(ns), std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        *reinterpret_cast<volatile std::uint32_t*>(&hand_host->done) = now;
        seen = now;
        {
            const std::lock_guard<std::mutex> lock(prof_lock);
            ++prof.decode_layers;
            prof.cold_experts += static_cast<std::uint64_t>(last_experts);
            prof.cold_pairs += static_cast<std::uint64_t>(std::max(pairs, 0));
            prof.cpu_ns += static_cast<std::uint64_t>(ns);
            prof.submit_ns += last_submit_ns;
            prof.pool_busy_max_ns += last_pool.busy_max;
            prof.pool_busy_mean_ns += last_pool.busy_mean;
            prof.pool_barrier_max_ns += last_pool.barrier_max;
            prof.pool_start_max_ns += last_pool.start_max;
            prof.pool_finish_max_ns += last_pool.finish_max;
            if (layer > last_layer) {
                prof.gap_ns += static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(t0 - last_done).count());
            }
        }
        last_layer = layer;
        last_done = t1;
    }
}

void HybridExperts::Impl::one_expert(int layer, int expert, const std::uint8_t* w1, const std::uint8_t* s1,
                                    const std::uint8_t* w3, const std::uint8_t* s3, const std::uint8_t* w2,
                                    const std::uint8_t* s2, const void* x, const std::int32_t* ids, const float* route,
                                    float* y, int n, int k, cudaStream_t stream) {
    auto* base = static_cast<unsigned char*>(scratch);
    std::size_t used = 0;
    auto take = [&](std::size_t bytes) {
        used = align256(used);
        void* p = base + used;
        used += bytes;
        require(used <= scratch_bytes, "hybrid scratch is short");
        return p;
    };
    const int rows_n = std::max(n, 32);
    const Held& slot = this->at(layer, expert);
    const int inter_n = static_cast<int>(layers[static_cast<std::size_t>(layer)].routed_w1.rows);
    const int hidden_n = static_cast<int>(layers[static_cast<std::size_t>(layer)].routed_w2.rows);
    auto* token_route = static_cast<float*>(take(static_cast<std::size_t>(n) * sizeof(float)));
    auto* gate = take(static_cast<std::size_t>(rows_n) * inter_n * 2u);
    auto* up = take(static_cast<std::size_t>(rows_n) * inter_n * 2u);
    auto* h = take(static_cast<std::size_t>(rows_n) * inter_n * 2u);
    auto* out = take(static_cast<std::size_t>(rows_n) * hidden_n * 2u);
    auto* gemm = take(std::max(exec::mx_workspace_bytes(rows_n, hidden_n, inter_n, 1),
                               exec::mx_workspace_bytes(rows_n, inter_n, hidden_n, 1)));
    exec::route_for_expert(ids, route, expert, token_route, n, k, stream);
    exec::linear_mxfp4(x, n, w1, s1, inter_n, hidden_n, gate, ops::mx::OutDType::BF16, gemm, stream);
    exec::linear_mxfp4(x, n, w3, s3, inter_n, hidden_n, up, ops::mx::OutDType::BF16, gemm, stream);
    exec::swiglu_route(gate, up, token_route, swiglu, h, n, inter_n, stream);
    exec::linear_mxfp4(h, n, w2, s2, hidden_n, inter_n, out, ops::mx::OutDType::BF16, gemm, stream);
    exec::accumulate_bf16(out, y, n * hidden_n, stream);
    (void)slot;
}

void HybridExperts::Impl::run_hot_gpu(int layer, const void* x, const std::int32_t* ids, const float* route, float* y,
                                     int n, int k, cudaStream_t stream) {
    const int hot_n = layer_hot[static_cast<std::size_t>(layer)];
    if (hot_n <= 0) { return; }
    const bool shape = hidden == ops::mx::kExpertHidden && inter == ops::mx::kExpertIntermediate;
    if (shape && n <= kHandshakeTokens && n * k <= kPairs && hot_n <= ops::mx::kMoeDecodeMaxSlots &&
        slab_w1 != nullptr) {
        const int pairs = n * k;
        const std::size_t base = static_cast<std::size_t>(layer) * stride;
        map_hot_routed<<<(pairs + 127) / 128, 128, 0, stream>>>(
            ids, route, n, k, hot_slots_dev + base, stride, pair_token, pair_slot, pair_route);
        CUDA_CHECK(cudaGetLastError());
        ops::mx::MoeDecodeArgs args;
        args.x_bf16 = x;
        args.tokens = n;
        args.pair_token = pair_token;
        args.pair_slot = pair_slot;
        args.pair_route = pair_route;
        args.pairs = pairs;
        args.w1 = slab_w1 + base;
        args.w3 = slab_w3 + base;
        args.w2 = slab_w2 + base;
        args.slots = hot_n;
        args.y = y;
        args.workspace = scratch;
        args.stream = stream;
        ops::mx::launch_moe_decode(args);
        return;
    }
    for (int e = 0; e < config.expert_count(layer); ++e) {
        const Held& expert = at(layer, e);
        if (!expert.hot || !expert.present) { continue; }
        one_expert(layer, e, expert.dev_w1, expert.dev_w1 + expert.scale1, expert.dev_w3, expert.dev_w3 + expert.scale3,
                   expert.dev_w2, expert.dev_w2 + expert.scale2, x, ids, route, y, n, k, stream);
    }
}

void HybridExperts::Impl::launch_handshake(int layer, const void* x, const std::int32_t* ids, const float* route,
                                          int n, int k, cudaStream_t stream) {
    const std::uint32_t ticket = ++epoch;
    publish_cold<<<1, 128, 0, stream>>>(hand_dev, x_dev, y_dev, hot_dev, ids, route, x, n, k, layer, stride,
                                       hidden, ticket);
    CUDA_CHECK(cudaGetLastError());
}

void HybridExperts::Impl::wait_handshake(cudaStream_t stream) {
    wait_done<<<1, 1, 0, stream>>>(reinterpret_cast<volatile std::uint32_t*>(&hand_dev->done), epoch);
    CUDA_CHECK(cudaGetLastError());
}

HybridExperts::HybridExperts(const Config& config, const std::vector<LayerWeights>& layers, HybridOptions options)
    : impl_(std::make_unique<Impl>()) {
    Impl& self = *impl_;
    self.config = config;
    self.layers = layers;
    self.blocks = config.blocks();
    self.stride = std::max(config.experts, config.mtp_experts);
    self.hidden = config.hidden;
    self.inter = config.intermediate;
    self.stage_above = options.stage_above;
    self.max_tokens = std::max(options.max_seq, 1);
    int top = std::max(config.experts_per_tok, config.mtp_topk);
    if (top < 8) { top = 8; }
    self.prefill_cap = self.max_tokens * top;
    self.adapt = options.adapt;
    self.decode_swaps = std::max(options.decode_swaps, 0);
    self.swap_slru = options.swap_policy == "slru";
    self.lift_max = std::max(options.prefill_lift, 0);
    self.swiglu = config.swiglu_limit;
    require(self.blocks > 0 && self.stride > 0 && self.hidden > 0 && self.inter > 0, "hybrid experts need a shape");
    require(static_cast<int>(layers.size()) >= self.blocks, "hybrid experts are missing a layer");
    const std::size_t map_n = static_cast<std::size_t>(self.blocks) * self.stride;
    self.held.resize(map_n);
    self.hot_host.assign(map_n, 0);
    self.counts.assign(map_n, 0.f);
    self.pending.assign(map_n, 0.f);
    self.hist_host.assign(map_n, 0);
    self.layer_hot.assign(static_cast<std::size_t>(self.blocks), 0);
    self.layer_seen.assign(static_cast<std::size_t>(self.blocks), 0);
    self.stage_w1.assign(static_cast<std::size_t>(self.stride), nullptr);
    self.stage_w2.assign(static_cast<std::size_t>(self.stride), nullptr);
    self.stage_w3.assign(static_cast<std::size_t>(self.stride), nullptr);

    if (!options.forced.empty()) {
        require(options.forced.size() == map_n, "forced residency has the wrong length");
        self.hot_host = options.forced;
    } else {
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        const std::size_t kv = static_cast<std::size_t>(self.blocks) * (config.window + kMaxVerify) * config.head_dim * 2u +
                               static_cast<std::size_t>(std::max(options.max_seq, 1)) * config.hidden * 48u;
        const std::size_t workspace = 64ull << 20;
        const std::size_t reserve = kv + workspace + options.safety_bytes;
        std::vector<double> place;
        if (!options.placement_path.empty()) {
            place = load_placement_scores(options.placement_path, config.layers, self.blocks, self.stride);
        }
        std::size_t mtp_bytes = 0;
        for (int layer = config.layers; layer < self.blocks; ++layer) {
            const BankRef& w1 = layers[static_cast<std::size_t>(layer)].routed_w1;
            const BankRef& w2 = layers[static_cast<std::size_t>(layer)].routed_w2;
            const BankRef& w3 = layers[static_cast<std::size_t>(layer)].routed_w3;
            const std::size_t mirror = static_cast<std::size_t>(w1.stride + w2.stride + w3.stride);
            for (int e = 0; e < config.expert_count(layer); ++e) {
                if (!bank_live(w1, e) || !bank_live(w2, e) || !bank_live(w3, e)) { continue; }
                self.hot_host[static_cast<std::size_t>(layer) * self.stride + e] = 1;
                mtp_bytes += mirror;
            }
        }
        const std::size_t budget = free_bytes > reserve + mtp_bytes ? free_bytes - reserve - mtp_bytes : 0;
        std::size_t slab = 0;
        for (int layer = 0; layer < config.layers; ++layer) {
            const BankRef& w1 = layers[static_cast<std::size_t>(layer)].routed_w1;
            const BankRef& w2 = layers[static_cast<std::size_t>(layer)].routed_w2;
            const BankRef& w3 = layers[static_cast<std::size_t>(layer)].routed_w3;
            if (w1.stride > 0) {
                slab = static_cast<std::size_t>(w1.stride) + w2.stride + w3.stride;
                break;
            }
        }
        if (slab == 0) { slab = 1; }
        const int slots = static_cast<int>(std::min<std::size_t>(budget / slab, map_n));
        std::vector<std::pair<double, std::size_t>> order;
        order.reserve(map_n);
        for (std::size_t i = 0; i < map_n; ++i) {
            if (self.hot_host[i] != 0) { continue; }
            double count = 0;
            if (!place.empty() && i < place.size()) {
                count = place[i];
            } else if (options.stats != nullptr && options.stats->experts == self.stride &&
                       i < options.stats->counts.size()) {
                count = static_cast<double>(options.stats->counts[i]);
            }
            order.push_back({count, i});
        }
        std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) { return a.first > b.first; }
            return a.second < b.second;
        });
        for (int i = 0; i < slots && i < static_cast<int>(order.size()); ++i) {
            self.hot_host[order[static_cast<std::size_t>(i)].second] = 1;
        }
    }

    std::size_t host_bytes = 0;
    std::size_t node_bytes[2] = {};
    std::size_t bounce_need = 0;
    bool any_hot = false;
    bool any_fused_cold = false;
    bool any_streamed = false;
    bool streamed_hot = false;
    const int numa_nodes = std::max(ninfer::numa_node_count(), 1);
    self.splits.resize(static_cast<std::size_t>(self.blocks));
    for (int layer = 0; layer < self.blocks; ++layer) {
        const BankRef& w1 = layers[static_cast<std::size_t>(layer)].routed_w1;
        const BankRef& w2 = layers[static_cast<std::size_t>(layer)].routed_w2;
        const BankRef& w3 = layers[static_cast<std::size_t>(layer)].routed_w3;
        const bool shape = w2.rows == ops::mx::kExpertHidden && w1.rows == ops::mx::kExpertIntermediate &&
                           w1.scale_off == static_cast<std::uint64_t>(ops::mx::kMxfp4ScaleBytes);
        if (layer == 0) { self.fused = shape; }
        auto& split = self.splits[static_cast<std::size_t>(layer)];
        split[kW1] = split_of(w1);
        split[kW3] = split_of(w3);
        split[kW2] = split_of(w2);
        std::uint64_t low_bytes = 0;
        std::uint64_t high_bytes = 0;
        for (const MatrixSplit& matrix : split) {
            low_bytes += align_page(matrix.low_bytes());
            high_bytes += align_page(matrix.high_bytes());
        }
        int hot_n = 0;
        for (int e = 0; e < config.expert_count(layer); ++e) {
            Held& expert = self.at(layer, e);
            expert.hot = self.hot_host[static_cast<std::size_t>(layer) * self.stride + e] != 0;
            expert.stride1 = w1.stride;
            expert.stride2 = w2.stride;
            expert.stride3 = w3.stride;
            expert.scale1 = w1.scale_off;
            expert.scale2 = w2.scale_off;
            expert.scale3 = w3.scale_off;
            expert.present = bank_live(w1, e) && bank_live(w2, e) && bank_live(w3, e);
            if (!expert.present) {
                expert.hot = false;
                self.hot_host[static_cast<std::size_t>(layer) * self.stride + e] = 0;
                continue;
            }
            const std::size_t mirror = static_cast<std::size_t>(w1.stride + w2.stride + w3.stride);
            bounce_need = std::max(bounce_need, mirror);
            if (w1.streamed || w2.streamed || w3.streamed) { any_streamed = true; }
            if (!expert.hot) {
                host_bytes += static_cast<std::size_t>(low_bytes + high_bytes);
                node_bytes[0] += static_cast<std::size_t>(low_bytes);
                node_bytes[1] += static_cast<std::size_t>(high_bytes);
            } else {
                ++hot_n;
                any_hot = true;
                if (w1.streamed) { streamed_hot = true; }
            }
            if (!expert.hot && shape) { any_fused_cold = true; }
            if (expert.hot) { self.counts[static_cast<std::size_t>(layer) * self.stride + e] = 1.f; }
        }
        self.layer_hot[static_cast<std::size_t>(layer)] = hot_n;
        self.slot_count = std::max(self.slot_count, hot_n);
    }
    if (host_bytes > 0 && any_hot && bounce_need > 0) {
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&self.bounce), bounce_need, cudaHostAllocPortable));
    }
    if (node_bytes[0] > 0) { self.numa.emplace_back(node_bytes[0], 0, true); }
    if (node_bytes[1] > 0) { self.numa.emplace_back(node_bytes[1], numa_nodes > 1 ? 1 : 0, true); }
    std::uint8_t* cold_base[2] = {};
    int numa_i = 0;
    if (node_bytes[0] > 0) { cold_base[0] = reinterpret_cast<std::uint8_t*>(self.numa[numa_i++].data()); }
    if (node_bytes[1] > 0) { cold_base[1] = reinterpret_cast<std::uint8_t*>(self.numa[numa_i].data()); }
    if (host_bytes > 0 && any_hot && bounce_need > 0) {
        self.pin_homes();
        if (!self.registered.empty()) { CUDA_CHECK(cudaMalloc(&self.swap_dev, bounce_need)); }
        self.open_swap();
    }
    std::size_t cold_at[2] = {};
    std::unique_ptr<artifact::Reader> source;
    if (any_streamed) {
        require(!options.artifact_path.empty(), "deferred experts need an artifact path");
        source = std::make_unique<artifact::Reader>(options.artifact_path);
    }
    struct Pin {
        std::uint8_t* p = nullptr;
        ~Pin() {
            if (p != nullptr) { cudaFreeHost(p); }
        }
    } stage;
    if (streamed_hot) {
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&stage.p), kStageBytes, cudaHostAllocPortable));
    }
    auto own = [&](std::size_t bytes) -> std::uint8_t* {
        if (bytes == 0) { return nullptr; }
        void* block = nullptr;
        CUDA_CHECK(cudaMalloc(&block, bytes));
        self.gpu_owns.push_back(block);
        return static_cast<std::uint8_t*>(block);
    };
    const auto load_t0 = std::chrono::steady_clock::now();
    std::size_t gpu_bytes = 0;
    int total_hot = 0;
    int total_cold = 0;
    for (int layer = 0; layer < self.blocks; ++layer) {
        const BankRef& w1 = layers[static_cast<std::size_t>(layer)].routed_w1;
        const BankRef& w2 = layers[static_cast<std::size_t>(layer)].routed_w2;
        const BankRef& w3 = layers[static_cast<std::size_t>(layer)].routed_w3;
        const int hot_n = self.layer_hot[static_cast<std::size_t>(layer)];
        const std::size_t b1 = static_cast<std::size_t>(hot_n) * static_cast<std::size_t>(w1.stride);
        const std::size_t b3 = static_cast<std::size_t>(hot_n) * static_cast<std::size_t>(w3.stride);
        const std::size_t b2 = static_cast<std::size_t>(hot_n) * static_cast<std::size_t>(w2.stride);
        std::uint8_t* slab1 = own(b1);
        std::uint8_t* slab3 = own(b3);
        std::uint8_t* slab2 = own(b2);
        gpu_bytes += b1 + b3 + b2;
        int slot = 0;
        const int count = config.expert_count(layer);
        for (int e = 0; e < count; ++e) {
            Held& expert = self.at(layer, e);
            if (!expert.present) { continue; }
            if (!expert.hot) {
                const auto& split = self.splits[static_cast<std::size_t>(layer)];
                for (int matrix = 0; matrix < 3; ++matrix) {
                    expert.lo[matrix] = cold_base[0] + cold_at[0];
                    cold_at[0] += static_cast<std::size_t>(align_page(split[static_cast<std::size_t>(matrix)].low_bytes()));
                    expert.hi[matrix] = cold_base[1] + cold_at[1];
                    cold_at[1] += static_cast<std::size_t>(align_page(split[static_cast<std::size_t>(matrix)].high_bytes()));
                }
                ++total_cold;
            } else {
                expert.dev_w1 = slab1 + static_cast<std::size_t>(slot) * static_cast<std::size_t>(expert.stride1);
                expert.dev_w3 = slab3 + static_cast<std::size_t>(slot) * static_cast<std::size_t>(expert.stride3);
                expert.dev_w2 = slab2 + static_cast<std::size_t>(slot) * static_cast<std::size_t>(expert.stride2);
                expert.slot = slot++;
                ++total_hot;
            }
        }
        // Matrix-outer order keeps artifact reads strictly sequential on HDD and SSD.
        const auto& split = self.splits[static_cast<std::size_t>(layer)];
        for (int e = 0; e < count; ++e) {
            const Held& expert = self.at(layer, e);
            if (!expert.present) { continue; }
            if (expert.hot) {
                load_slab(source.get(), w1, e, expert.dev_w1, expert.stride1, true, stage.p);
            } else {
                load_cold(source.get(), w1, e, split[kW1], expert.lo[kW1], expert.hi[kW1]);
            }
        }
        for (int e = 0; e < count; ++e) {
            const Held& expert = self.at(layer, e);
            if (!expert.present) { continue; }
            if (expert.hot) {
                load_slab(source.get(), w3, e, expert.dev_w3, expert.stride3, true, stage.p);
            } else {
                load_cold(source.get(), w3, e, split[kW3], expert.lo[kW3], expert.hi[kW3]);
            }
        }
        for (int e = 0; e < count; ++e) {
            const Held& expert = self.at(layer, e);
            if (!expert.present) { continue; }
            if (expert.hot) {
                load_slab(source.get(), w2, e, expert.dev_w2, expert.stride2, true, stage.p);
            } else {
                load_cold(source.get(), w2, e, split[kW2], expert.lo[kW2], expert.hi[kW2]);
            }
        }
        if (any_streamed && ((layer + 1) % 6 == 0 || layer + 1 == self.blocks)) {
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - load_t0).count();
            std::fprintf(stderr, "hybrid experts: layer %d/%d loaded (hot=%d cold=%d %.1fs)\n", layer + 1, self.blocks,
                         total_hot, total_cold, sec);
            std::fflush(stderr);
        }
    }
    if (any_streamed) {
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - load_t0).count();
        std::fprintf(stderr, "hybrid experts: ready hot=%d (%.1f GiB VRAM) cold=%d (%.1f GiB RAM) in %.1fs\n",
                     total_hot, static_cast<double>(gpu_bytes) / double{1ull << 30}, total_cold,
                     static_cast<double>(host_bytes) / double{1ull << 30}, sec);
        std::fflush(stderr);
    }
    if (any_fused_cold) {
        self.asked_large = true;
        std::fprintf(stderr, "hybrid experts: cold MXFP4 split by row halves, low rows on NUMA node 0, high rows on node 1\n");
        for (const NumaBuffer& buffer : self.numa) {
            NumaPlacement placed;
            if (!numa_placement(buffer.data(), buffer.size(), std::size_t{2} << 20, placed)) { continue; }
            std::size_t sampled = placed.unknown;
            for (const std::size_t count : placed.counts) { sampled += count; }
            std::fprintf(stderr, "hybrid experts: cold RAM for node %d:", buffer.node());
            for (std::size_t node = 0; node < placed.counts.size(); ++node) {
                std::fprintf(stderr, " %.1f%% on node %zu", 100.0 * static_cast<double>(placed.counts[node]) /
                                                                 static_cast<double>(std::max<std::size_t>(sampled, 1)),
                             node);
            }
            std::fprintf(stderr, ", %zu of %zu pages unreported\n", placed.unknown, sampled);
        }
        self.pool_threads = options.cpu_threads_per_node;
        const std::vector<CpuSlot> cores = numa_node_cores(0);
        if (self.pool_threads == 0 && static_cast<int>(cores.size()) >= 4) {
            self.pool_threads = static_cast<int>(cores.size()) - 1;
        }
        if (self.pool_threads > 0 && self.pool_threads < static_cast<int>(cores.size())) {
            const std::vector<CpuSlot> taken = ops::mxcpu::node_worker_slots(0, self.pool_threads);
            for (const CpuSlot& slot : cores) {
                bool used = false;
                for (const CpuSlot& held : taken) {
                    if (held.group == slot.group && held.mask == slot.mask) { used = true; }
                }
                if (!used) {
                    self.reserved = slot;
                    self.pin_worker = true;
                    claim_worker_cores({slot});
                    break;
                }
            }
        }
        std::fprintf(stderr, "hybrid experts: %d cpu workers per node\n", self.pool_threads);
        const ops::mxcpu::ExpertPoolConfig pool_config{.threads_per_node = self.pool_threads,
                                                       .profile = options.profile_pool};
        self.pool = std::make_unique<ops::mxcpu::ExpertCpuPool>(pool_config);
        if (options.profile_pool) { self.pool_timer = std::make_unique<PoolTimer>(self.pool->worker_count()); }
    }

    if (!self.fused) {
        std::size_t stage_need = 0;
        for (int layer = 0; layer < self.blocks; ++layer) {
            std::size_t layer_bytes = 0;
            for (int e = 0; e < config.expert_count(layer); ++e) {
                const Held& expert = self.at(layer, e);
                if (expert.hot || !expert.present) { continue; }
                layer_bytes += static_cast<std::size_t>(expert.stride1 + expert.stride2 + expert.stride3);
            }
            stage_need = std::max(stage_need, layer_bytes);
        }
        require(stage_need <= (512ull << 20), "one layer of cold experts does not fit the stage scratch");
        self.stage_cap = std::max(stage_need, std::size_t{1});
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&self.stage_buf[0]), self.stage_cap));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&self.stage_buf[1]), self.stage_cap));
    }

    const std::size_t x_bytes = static_cast<std::size_t>(kHandshakeTokens) * self.hidden * sizeof(std::uint16_t);
    const std::size_t y_bytes = static_cast<std::size_t>(kHandshakeTokens) * self.hidden * sizeof(float);
    const std::size_t map_bytes = align256(sizeof(Hand)) + align256(x_bytes) + align256(y_bytes);
    CUDA_CHECK(cudaHostAlloc(&self.mapped, map_bytes, cudaHostAllocMapped | cudaHostAllocPortable));
    auto* bytes = static_cast<unsigned char*>(self.mapped);
    self.hand_host = reinterpret_cast<Hand*>(bytes);
    self.x_host = reinterpret_cast<std::uint16_t*>(bytes + align256(sizeof(Hand)));
    self.y_host = reinterpret_cast<float*>(bytes + align256(sizeof(Hand)) + align256(x_bytes));
    void* dev = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&dev, self.mapped, 0));
    auto* dev_bytes = static_cast<unsigned char*>(dev);
    self.hand_dev = reinterpret_cast<Hand*>(dev_bytes);
    self.x_dev = reinterpret_cast<std::uint16_t*>(dev_bytes + align256(sizeof(Hand)));
    self.y_dev = reinterpret_cast<float*>(dev_bytes + align256(sizeof(Hand)) + align256(x_bytes));
    std::memset(self.hand_host, 0, sizeof(Hand));

    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&self.hot_dev), map_n));
    CUDA_CHECK(cudaMemcpy(self.hot_dev, self.hot_host.data(), map_n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&self.hist_dev), map_n * sizeof(int)));
    CUDA_CHECK(cudaMemset(self.hist_dev, 0, map_n * sizeof(int)));
    CUDA_CHECK(cudaStreamCreate(&self.side));
    CUDA_CHECK(cudaEventCreateWithFlags(&self.ready, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&self.cold_done, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&self.pref_ready, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&self.stage_ready[0], cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&self.stage_ready[1], cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&self.stage_done[0], cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&self.stage_done[1], cudaEventDisableTiming));

    const int rows_n = std::max(self.max_tokens, 32);
    const std::size_t gemm = std::max(exec::mx_workspace_bytes(rows_n, self.hidden, self.inter, 1),
                                     exec::mx_workspace_bytes(rows_n, self.inter, self.hidden, 1));
    const std::size_t rows = align256(static_cast<std::size_t>(rows_n) * sizeof(float)) +
                             align256(static_cast<std::size_t>(rows_n) * self.inter * 2u) * 3u +
                             align256(static_cast<std::size_t>(rows_n) * self.hidden * 2u);
    std::size_t moe = 0;
    if (self.fused) {
        moe = ops::mx::moe_decode_workspace(kPairs, ops::mx::kMoeDecodeMaxSlots, 0);
        if (self.slot_count > 0 && self.prefill_cap > 0) {
            const std::size_t pre =
                ops::mx::moe_prefill_workspace(self.max_tokens, self.prefill_cap, self.slot_count);
            moe = std::max(moe, pre);
        }
    }
    const std::size_t shared = exec::shared_workspace_bytes(rows_n, self.hidden, self.inter);
    self.scratch_bytes = std::max(gemm + rows, std::max(moe, shared)) +
                         align256(static_cast<std::size_t>(kPairs) * 16u) + 4096u;
    CUDA_CHECK(cudaMalloc(&self.scratch, self.scratch_bytes));
    auto* scratch = static_cast<unsigned char*>(self.scratch);
    self.pair_token = reinterpret_cast<std::int32_t*>(scratch + moe);
    self.pair_slot = self.pair_token + kPairs;
    self.pair_route = reinterpret_cast<float*>(self.pair_slot + kPairs);
    const std::size_t table = static_cast<std::size_t>(self.blocks) * self.stride;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&self.hot_experts_dev), table * sizeof(int)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&self.hot_slots_dev), table * sizeof(int)));
    CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&self.hot_list_host), table * 2u * sizeof(int),
                             cudaHostAllocPortable));
    if (self.fused) {
        const std::size_t xn = static_cast<std::size_t>(self.max_tokens) * self.hidden;
        const std::size_t kn = static_cast<std::size_t>(self.prefill_cap);
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&self.pref_x), xn * sizeof(std::uint16_t),
                                 cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&self.pref_y), xn * sizeof(float),
                                 cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&self.pref_ids), kn * sizeof(std::int32_t),
                                 cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&self.pref_route), kn * sizeof(float),
                                 cudaHostAllocPortable));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&self.pref_y_dev), xn * sizeof(float)));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&self.pref_token), kn * sizeof(std::int32_t)));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&self.pref_slot), kn * sizeof(std::int32_t)));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&self.pref_weight), kn * sizeof(float)));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&self.pref_count), sizeof(int)));
        if (self.slot_count > 0) {
            const std::size_t bytes = table * sizeof(std::uint8_t*);
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&self.slab_w1), bytes));
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&self.slab_w3), bytes));
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&self.slab_w2), bytes));
        }
    }
    self.publish_slots(self.side);
    CUDA_CHECK(cudaStreamSynchronize(self.side));
    if (self.fused && self.slot_count > 0) {
        const int token = 0;
        const int slot = 0;
        const float route = 0.f;
        CUDA_CHECK(cudaMemcpy(self.pair_token, &token, sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(self.pair_slot, &slot, sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(self.pair_route, &route, sizeof(float), cudaMemcpyHostToDevice));
        int warm_layer = 0;
        for (int layer = 0; layer < self.blocks; ++layer) {
            if (self.layer_hot[static_cast<std::size_t>(layer)] == self.slot_count) {
                warm_layer = layer;
                break;
            }
        }
        const std::size_t warm_base = static_cast<std::size_t>(warm_layer) * self.stride;
        ops::mx::MoeDecodeArgs warm;
        warm.x_bf16 = self.x_dev;
        warm.tokens = 1;
        warm.pair_token = self.pair_token;
        warm.pair_slot = self.pair_slot;
        warm.pair_route = self.pair_route;
        warm.pairs = 1;
        warm.w1 = self.slab_w1 + warm_base;
        warm.w3 = self.slab_w3 + warm_base;
        warm.w2 = self.slab_w2 + warm_base;
        warm.slots = self.slot_count;
        warm.y = self.y_dev;
        warm.workspace = self.scratch;
        warm.stream = self.side;
        ops::mx::launch_moe_decode(warm);
        CUDA_CHECK(cudaStreamSynchronize(self.side));
    }
    self.opened = true;
    self.worker = std::thread([this] { impl_->worker_main(); });
}

HybridExperts::Impl::~Impl() {
    run.store(false, std::memory_order_release);
    if (worker.joinable()) { worker.join(); }
    release_swap();
    ops::mx::moe_decode_reset_slots();
    if (side != nullptr) { cudaStreamDestroy(side); }
    if (opened) {
        cudaEventDestroy(ready);
        cudaEventDestroy(cold_done);
        cudaEventDestroy(pref_ready);
        cudaEventDestroy(stage_ready[0]);
        cudaEventDestroy(stage_ready[1]);
        cudaEventDestroy(stage_done[0]);
        cudaEventDestroy(stage_done[1]);
    }
    if (pref_y_dev != nullptr) { cudaFree(pref_y_dev); }
    if (pref_token != nullptr) { cudaFree(pref_token); }
    if (pref_slot != nullptr) { cudaFree(pref_slot); }
    if (pref_weight != nullptr) { cudaFree(pref_weight); }
    if (pref_count != nullptr) { cudaFree(pref_count); }
    if (slab_w1 != nullptr) { cudaFree(slab_w1); }
    if (slab_w3 != nullptr) { cudaFree(slab_w3); }
    if (slab_w2 != nullptr) { cudaFree(slab_w2); }
    if (pref_x != nullptr) { cudaFreeHost(pref_x); }
    if (pref_y != nullptr) { cudaFreeHost(pref_y); }
    if (pref_ids != nullptr) { cudaFreeHost(pref_ids); }
    if (pref_route != nullptr) { cudaFreeHost(pref_route); }
    if (scratch != nullptr) { cudaFree(scratch); }
    if (hot_dev != nullptr) { cudaFree(hot_dev); }
    if (hist_dev != nullptr) { cudaFree(hist_dev); }
    if (hot_experts_dev != nullptr) { cudaFree(hot_experts_dev); }
    if (hot_slots_dev != nullptr) { cudaFree(hot_slots_dev); }
    if (hot_list_host != nullptr) { cudaFreeHost(hot_list_host); }
    if (stage_buf[0] != nullptr) { cudaFree(stage_buf[0]); }
    if (stage_buf[1] != nullptr) { cudaFree(stage_buf[1]); }
    for (void* block : gpu_owns) { cudaFree(block); }
    if (mapped != nullptr) { cudaFreeHost(mapped); }
    if (pinned != nullptr) { cudaFreeHost(pinned); }
    if (bounce != nullptr) { cudaFreeHost(bounce); }
    if (swap_dev != nullptr) { cudaFree(swap_dev); }
    if (lift_ready != nullptr) { cudaEventDestroy(lift_ready); }
    if (lift_free != nullptr) { cudaEventDestroy(lift_free); }
    if (lift_start != nullptr) { cudaEventDestroy(lift_start); }
    if (lift_end != nullptr) { cudaEventDestroy(lift_end); }
    if (lift_buf != nullptr) { cudaFree(lift_buf); }
    if (lift_tables != nullptr) { cudaFree(lift_tables); }
    if (lift_tables_host != nullptr) { cudaFreeHost(lift_tables_host); }
    if (lift_pairs != nullptr) { cudaFree(lift_pairs); }
    if (lift_pairs_host != nullptr) { cudaFreeHost(lift_pairs_host); }
    for (std::uint8_t* piece : registered) { cudaHostUnregister(piece); }
}

HybridExperts::~HybridExperts() = default;

void HybridExperts::prepare(int, const std::int32_t*, const float*, int, int, cudaStream_t) {}

void HybridExperts::on_step(int n, cudaStream_t stream) {
    impl_->step_n = n;
    impl_->staged_layer = -1;
    const auto t0 = std::chrono::steady_clock::now();
    impl_->commit_swaps(stream);
    {
        const std::lock_guard<std::mutex> lock(impl_->prof_lock);
        ++impl_->prof.steps;
        impl_->prof.step_ns += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
    }
    if (n > impl_->stage_above && !impl_->fused) {
        for (int l = 0; l < impl_->blocks; ++l) {
            if (impl_->config.expert_count(l) > 0) {
                impl_->issue_stage(l, l & 1, impl_->side);
                break;
            }
        }
    }
}

void HybridExperts::accumulate(int layer, const void* x_bf16, const std::int32_t* expert_ids, const float* route_weights,
                              float* y_fp32, int n, int k, cudaStream_t stream) {
    require(layer >= 0 && layer < impl_->blocks && n > 0 && n <= impl_->max_tokens, "hybrid accumulate shape");
    require(k > 0, "hybrid accumulate needs a positive top-k");
    if (n <= impl_->stage_above) { require(n * k <= kPairs, "hybrid decode has too many pairs"); }
    const LayerWeights& weights = impl_->layers[static_cast<std::size_t>(layer)];
    const bool stage = n > impl_->stage_above;
    if (stage && impl_->fused) {
        impl_->run_prefill(layer, x_bf16, expert_ids, route_weights, y_fp32, n, k, stream);
        count_ids<<<(n * k + 255) / 256, 256, 0, stream>>>(expert_ids, n, k, layer, impl_->stride, impl_->hist_dev);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const bool any_cold = impl_->layer_hot[static_cast<std::size_t>(layer)] <
                          [&] {
                              int present = 0;
                              for (int e = 0; e < impl_->config.expert_count(layer); ++e) {
                                  present += impl_->at(layer, e).present ? 1 : 0;
                              }
                              return present;
                          }();
    if (stage) {
        if (impl_->staged_layer != layer) { impl_->issue_stage(layer, layer & 1, impl_->side); }
        CUDA_CHECK(cudaStreamWaitEvent(stream, impl_->stage_ready[layer & 1], 0));
        impl_->run_staged(layer, x_bf16, expert_ids, route_weights, y_fp32, n, k, stream);
        CUDA_CHECK(cudaEventRecord(impl_->stage_done[layer & 1], stream));
        for (int next = layer + 1; next < impl_->blocks; ++next) {
            if (impl_->config.expert_count(next) > 0) {
                impl_->issue_stage(next, next & 1, impl_->side);
                break;
            }
        }
    } else if (any_cold) {
        impl_->launch_handshake(layer, x_bf16, expert_ids, route_weights, n, k, stream);
        impl_->run_hot_gpu(layer, x_bf16, expert_ids, route_weights, y_fp32, n, k, stream);
        if (weights.shared_w1.codes != nullptr) {
            exec::shared_expert(x_bf16, n, weights.shared_w1, weights.shared_w3, weights.shared_w2, impl_->swiglu,
                                y_fp32, impl_->scratch, stream);
        }
        impl_->wait_handshake(stream);
        add_rows<<<(n * impl_->hidden + 255) / 256, 256, 0, stream>>>(impl_->y_dev, y_fp32, n * impl_->hidden);
        CUDA_CHECK(cudaGetLastError());
        count_ids<<<(n * k + 255) / 256, 256, 0, stream>>>(expert_ids, n, k, layer, impl_->stride, impl_->hist_dev);
        return;
    } else {
        impl_->run_hot_gpu(layer, x_bf16, expert_ids, route_weights, y_fp32, n, k, stream);
    }
    if (weights.shared_w1.codes != nullptr) {
        exec::shared_expert(x_bf16, n, weights.shared_w1, weights.shared_w3, weights.shared_w2, impl_->swiglu, y_fp32,
                            impl_->scratch, stream);
    }
    count_ids<<<(n * k + 255) / 256, 256, 0, stream>>>(expert_ids, n, k, layer, impl_->stride, impl_->hist_dev);
    CUDA_CHECK(cudaGetLastError());
}

void HybridExperts::note_count(int layer, int expert, float extra) {
    require(layer >= 0 && layer < impl_->blocks && expert >= 0 && expert < impl_->stride, "note_count index");
    impl_->pending[static_cast<std::size_t>(layer) * impl_->stride + expert] += extra;
}

float HybridExperts::expected_cold_experts(int n) const {
    if (n <= 0) { return 0.f; }
    float worst = 0.f;
    for (int layer = 0; layer < impl_->blocks; ++layer) {
        float cold_mass = 0.f;
        float total = 0.f;
        int cold = 0;
        int seen = 0;
        const int experts = impl_->config.expert_count(layer);
        for (int e = 0; e < experts; ++e) {
            const Held& slot = impl_->held[static_cast<std::size_t>(layer) * impl_->stride + e];
            if (!slot.present) { continue; }
            const float count = impl_->counts[static_cast<std::size_t>(layer) * impl_->stride + e];
            total += count;
            if (!slot.hot) {
                ++cold;
                if (count > 0.f) {
                    cold_mass += count;
                    ++seen;
                }
            }
        }
        const bool observed = layer < static_cast<int>(impl_->layer_seen.size()) &&
                              impl_->layer_seen[static_cast<std::size_t>(layer)] != 0;
        const int pool = (observed && seen > 0) ? seen : cold;
        if (pool <= 0) { continue; }
        const float topk = static_cast<float>(impl_->config.expert_topk(layer));
        const float k_bar = (observed && total > 0.f) ? topk * cold_mass / total
                                                       : topk * static_cast<float>(pool) / static_cast<float>(experts);
        const float p = std::min(1.f, k_bar / static_cast<float>(pool));
        const float expected = static_cast<float>(pool) * (1.f - std::pow(1.f - p, static_cast<float>(n)));
        worst = std::max(worst, expected);
    }
    return worst;
}

int HybridExperts::hot_count() const {
    int n = 0;
    for (const Held& expert : impl_->held) { n += expert.hot ? 1 : 0; }
    return n;
}

int HybridExperts::cold_count() const {
    int n = 0;
    for (const Held& expert : impl_->held) { n += (!expert.hot && expert.present) ? 1 : 0; }
    return n;
}

int HybridExperts::swap_count() const { return impl_->swaps; }

std::uint64_t HybridExperts::last_cpu_ns() const { return impl_->cpu_ns.load(std::memory_order_relaxed); }

HybridProfile HybridExperts::take_profile() {
    const std::lock_guard<std::mutex> lock(impl_->prof_lock);
    const HybridProfile out = impl_->prof;
    impl_->prof = HybridProfile{};
    return out;
}

double HybridExperts::measure_h2d(std::size_t bytes, int repeats, double* gbps, cudaStream_t stream) {
    require(bytes > 0 && repeats > 0, "H2D measure needs a positive size");
    void* host = nullptr;
    void* dev = nullptr;
    CUDA_CHECK(cudaHostAlloc(&host, bytes, cudaHostAllocPortable));
    CUDA_CHECK(cudaMalloc(&dev, bytes));
    std::memset(host, 1, bytes > 4096 ? 4096 : bytes);
    CUDA_CHECK(cudaMemcpy(dev, host, bytes, cudaMemcpyHostToDevice));
    cudaEvent_t start{};
    cudaEvent_t stop{};
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start, stream));
    for (int i = 0; i < repeats; ++i) {
        CUDA_CHECK(cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, stream));
    }
    CUDA_CHECK(cudaEventRecord(stop, stream));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(dev);
    cudaFreeHost(host);
    const double seconds = static_cast<double>(ms) / 1e3;
    if (gbps != nullptr) { *gbps = (static_cast<double>(bytes) * repeats) / seconds / 1e9; }
    return seconds;
}

} // namespace ninfer::models::deepseek_v41
