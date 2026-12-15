#include "models/deepseek_v41/execution/hybrid.h"

#include "models/deepseek_v41/execution/elem.h"
#include "models/deepseek_v41/execution/hybrid_impl.cuh"

#include "core/device.h"
#include "core/nvtx.h"
#include "ops/linear/mx/mx_moe_prefill.cuh"
#include "ops/linear/mxfp4_cpu/mxfp4_cpu.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

namespace ninfer::models::deepseek_v41 {

ops::mxcpu::ExpertWeights HybridExperts::Impl::cold_weights(int layer, const Held& expert) const {
    const auto& split = splits[static_cast<std::size_t>(layer)];
    ops::mxcpu::ExpertWeights weights;
    weights.w1_codes     = expert.lo[kW1];
    weights.w1_scales    = expert.lo[kW1] + split[kW1].low_codes();
    weights.w1_codes_hi  = expert.hi[kW1];
    weights.w1_scales_hi = expert.hi[kW1] + split[kW1].high_codes();
    weights.w3_codes     = expert.lo[kW3];
    weights.w3_scales    = expert.lo[kW3] + split[kW3].low_codes();
    weights.w3_codes_hi  = expert.hi[kW3];
    weights.w3_scales_hi = expert.hi[kW3] + split[kW3].high_codes();
    weights.w2_codes     = expert.lo[kW2];
    weights.w2_scales    = expert.lo[kW2] + split[kW2].low_codes();
    weights.w2_codes_hi  = expert.hi[kW2];
    weights.w2_scales_hi = expert.hi[kW2] + split[kW2].high_codes();
    return weights;
}

// Contiguous artifact slabs (w1, w3, w2 at their strides) for the non-fused fallback.
std::vector<std::uint8_t> HybridExperts::Impl::join_cold(int layer, const Held& expert) const {
    const std::uint64_t strides[3] = {expert.stride1, expert.stride3, expert.stride2};
    std::vector<std::uint8_t> out(static_cast<std::size_t>(strides[0] + strides[1] + strides[2]), 0);
    std::uint64_t at = 0;
    for (int matrix = 0; matrix < 3; ++matrix) {
        std::uint8_t* slab = out.data() + at;
        splits[static_cast<std::size_t>(layer)][static_cast<std::size_t>(matrix)].pieces(
            expert.lo[matrix], expert.hi[matrix], [&](std::uint64_t offset, const std::uint8_t* half, std::uint64_t bytes) {
                std::memcpy(slab + offset, half, static_cast<std::size_t>(bytes));
            });
        at += strides[matrix];
    }
    return out;
}

void HybridExperts::Impl::upload_cold(int layer, const Held& expert, std::uint8_t* const dev[3], cudaStream_t copy) {
    for (int matrix = 0; matrix < 3; ++matrix) {
        std::uint8_t* slab = dev[matrix];
        splits[static_cast<std::size_t>(layer)][static_cast<std::size_t>(matrix)].pieces(
            expert.lo[matrix], expert.hi[matrix], [&](std::uint64_t offset, const std::uint8_t* half, std::uint64_t bytes) {
                CUDA_CHECK(cudaMemcpyAsync(slab + offset, half, static_cast<std::size_t>(bytes), cudaMemcpyHostToDevice,
                                           copy));
            });
    }
}

void HybridExperts::Impl::store_cold(int layer, Held& expert, const std::uint8_t* const slab[3]) {
    for (int matrix = 0; matrix < 3; ++matrix) {
        const std::uint8_t* source = slab[matrix];
        splits[static_cast<std::size_t>(layer)][static_cast<std::size_t>(matrix)].pieces(
            expert.lo[matrix], expert.hi[matrix], [&](std::uint64_t offset, std::uint8_t* half, std::uint64_t bytes) {
                std::memcpy(half, source + offset, static_cast<std::size_t>(bytes));
            });
    }
}

void HybridExperts::Impl::download_cold(int layer, Held& expert, const std::uint8_t* const dev[3],
                                        cudaStream_t copy) {
    for (int matrix = 0; matrix < 3; ++matrix) {
        const std::uint8_t* source = dev[matrix];
        splits[static_cast<std::size_t>(layer)][static_cast<std::size_t>(matrix)].pieces(
            expert.lo[matrix], expert.hi[matrix], [&](std::uint64_t offset, std::uint8_t* half, std::uint64_t bytes) {
                CUDA_CHECK(cudaMemcpyAsync(half, source + offset, static_cast<std::size_t>(bytes),
                                           cudaMemcpyDeviceToHost, copy));
            });
    }
}

// A copy whose host range crosses two registrations fails with cudaErrorInvalidValue, and one
// registration of a whole ~100 GiB node buffer fails, so pieces end on expert home boundaries
// (homes are laid out back to back with one size per node). All or nothing, so swap time does
// not depend on which expert moved.
void HybridExperts::Impl::pin_homes() {
    constexpr std::size_t kTarget = std::size_t{16} << 30;
    std::size_t home[2] = {};
    for (int layer = 0; layer < static_cast<int>(splits.size()); ++layer) {
        bool cold = false;
        for (int e = 0; e < config.expert_count(layer) && !cold; ++e) {
            cold = at(layer, e).present && !at(layer, e).hot;
        }
        if (!cold) { continue; }
        const auto& split = splits[static_cast<std::size_t>(layer)];
        std::size_t low = 0;
        std::size_t high = 0;
        for (const MatrixSplit& matrix : split) {
            low += static_cast<std::size_t>(align_page(matrix.low_bytes()));
            high += static_cast<std::size_t>(align_page(matrix.high_bytes()));
        }
        if (low == 0 && high == 0) { continue; }
        if ((home[0] != 0 && home[0] != low) || (home[1] != 0 && home[1] != high)) {
            std::fprintf(stderr, "hybrid experts: cold RAM stays pageable (expert homes differ in size)\n");
            return;
        }
        home[0] = low;
        home[1] = high;
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::size_t total = 0;
    for (std::size_t i = 0; i < numa.size(); ++i) {
        auto* base = reinterpret_cast<std::uint8_t*>(numa[i].data());
        const std::size_t unit = home[numa.size() == 2 ? i : 0] + (numa.size() == 2 ? 0 : home[1]);
        const std::size_t piece = unit == 0 ? numa[i].size() : std::max(kTarget / unit, std::size_t{1}) * unit;
        for (std::size_t at = 0; at < numa[i].size(); at += piece) {
            const std::size_t bytes = std::min(piece, numa[i].size() - at);
            const cudaError_t status = cudaHostRegister(base + at, bytes, cudaHostRegisterPortable);
            if (status != cudaSuccess) {
                cudaGetLastError();
                std::fprintf(stderr, "hybrid experts: cold RAM stays pageable (%s after %.1f GiB)\n",
                             cudaGetErrorString(status), static_cast<double>(total) / 1073741824.0);
                for (std::uint8_t* registered_piece : registered) { cudaHostUnregister(registered_piece); }
                registered.clear();
                return;
            }
            registered.push_back(base + at);
            total += bytes;
        }
    }
    std::fprintf(stderr, "hybrid experts: cold RAM registered for DMA (%.1f GiB, %.0f ms)\n",
                 static_cast<double>(total) / 1073741824.0,
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
}

void HybridExperts::Impl::run_staged(int layer, const void* x, const std::int32_t* ids, const float* route, float* y,
                                    int n, int k, cudaStream_t stream) {
    for (int e = 0; e < config.expert_count(layer); ++e) {
        const Held& expert = at(layer, e);
        if (!expert.present) { continue; }
        const std::uint8_t* w1 = expert.hot ? expert.dev_w1 : stage_w1[static_cast<std::size_t>(e)];
        const std::uint8_t* w3 = expert.hot ? expert.dev_w3 : stage_w3[static_cast<std::size_t>(e)];
        const std::uint8_t* w2 = expert.hot ? expert.dev_w2 : stage_w2[static_cast<std::size_t>(e)];
        if (w1 == nullptr) { continue; }
        const auto scale1 = expert.hot ? expert.scale1 : expert.scale1;
        one_expert(layer, e, w1, w1 + scale1, w3, w3 + expert.scale3, w2, w2 + expert.scale2, x, ids, route, y, n, k,
                   stream);
    }
}

void HybridExperts::Impl::issue_stage(int layer, int buffer, cudaStream_t stream) {
    CUDA_CHECK(cudaStreamWaitEvent(stream, stage_done[buffer], 0));
    std::size_t used = 0;
    std::fill(stage_w1.begin(), stage_w1.end(), nullptr);
    std::fill(stage_w2.begin(), stage_w2.end(), nullptr);
    std::fill(stage_w3.begin(), stage_w3.end(), nullptr);
    auto take = [&](std::uint64_t bytes) {
        require(used + bytes <= stage_cap, "prefill stage scratch is short");
        std::uint8_t* dst = stage_buf[buffer] + used;
        used += bytes;
        return dst;
    };
    for (int e = 0; e < config.expert_count(layer); ++e) {
        const Held& expert = at(layer, e);
        if (expert.hot || !expert.present) { continue; }
        std::uint8_t* dev[3] = {take(expert.stride1), take(expert.stride3), take(expert.stride2)};
        upload_cold(layer, expert, dev, stream);
        stage_w1[static_cast<std::size_t>(e)] = dev[kW1];
        stage_w3[static_cast<std::size_t>(e)] = dev[kW3];
        stage_w2[static_cast<std::size_t>(e)] = dev[kW2];
    }
    staged_layer = layer;
    CUDA_CHECK(cudaEventRecord(stage_ready[buffer], stream));
}

void HybridExperts::Impl::run_prefill(int layer, const void* x, const std::int32_t* ids, const float* route,
                                     float* y, int n, int k, cudaStream_t stream) {
    require(n * k <= prefill_cap, "hybrid prefill has too many pairs");
    std::uint64_t wait_ns = 0;
    const int hot_n = layer_hot[static_cast<std::size_t>(layer)];
    int present = 0;
    for (int e = 0; e < config.expert_count(layer); ++e) { present += at(layer, e).present ? 1 : 0; }
    const bool cold = hot_n < present;
    const LayerWeights& weights = layers[static_cast<std::size_t>(layer)];
    if (cold) {
        require(pool != nullptr, "fused cold prefill needs the cpu pool");
        const std::size_t x_bytes = static_cast<std::size_t>(n) * hidden * sizeof(std::uint16_t);
        const std::size_t id_bytes = static_cast<std::size_t>(n) * k * sizeof(std::int32_t);
        const std::size_t rt_bytes = static_cast<std::size_t>(n) * k * sizeof(float);
        CUDA_CHECK(cudaEventRecord(ready, stream));
        CUDA_CHECK(cudaStreamWaitEvent(side, ready, 0));
        CUDA_CHECK(cudaMemcpyAsync(pref_x, x, x_bytes, cudaMemcpyDeviceToHost, side));
        CUDA_CHECK(cudaMemcpyAsync(pref_ids, ids, id_bytes, cudaMemcpyDeviceToHost, side));
        CUDA_CHECK(cudaMemcpyAsync(pref_route, route, rt_bytes, cudaMemcpyDeviceToHost, side));
        CUDA_CHECK(cudaEventRecord(pref_ready, side));
    }
    if (hot_n > 0) {
        int pairs = 0;
        const int* slots = hot_slots_dev + static_cast<std::size_t>(layer) * stride;
        pack_hot_routed<<<1, 1024, 0, stream>>>(ids, route, n, k, slots, stride, pref_token, pref_slot,
                                            pref_weight, pref_count);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(&pairs, pref_count, sizeof(pairs), cudaMemcpyDeviceToHost, stream));
        const auto wait0 = std::chrono::steady_clock::now();
        {
            nvtx::ScopedRange hot_wait(nvtx::Name::Ds41HotWait, nvtx::Category::Moe, static_cast<std::uint64_t>(layer));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        wait_ns += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - wait0).count());
        if (pairs > 0) {
            ops::mx::MoePrefillArgs args;
            args.x_bf16 = x;
            args.tokens = n;
            args.pair_token = pref_token;
            args.pair_slot = pref_slot;
            args.pair_route = pref_weight;
            args.pairs = pairs;
            const std::size_t base = static_cast<std::size_t>(layer) * stride;
            args.w1 = slab_w1 + base;
            args.w3 = slab_w3 + base;
            args.w2 = slab_w2 + base;
            args.slots = hot_n;
            args.y = y;
            args.workspace = scratch;
            args.stream = stream;
            ops::mx::launch_moe_prefill(args);
        }
    }
    if (weights.shared_w1.codes != nullptr) {
        exec::shared_expert(x, n, weights.shared_w1, weights.shared_w3, weights.shared_w2, swiglu, y, scratch,
                            stream);
    }
    if (!cold) { return; }
    std::optional<nvtx::ScopedRange> pool_range(std::in_place, nvtx::Name::Ds41ColdPool, nvtx::Category::Moe,
                                                static_cast<std::uint64_t>(layer));
    const auto wait0 = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaEventSynchronize(pref_ready));
    const auto cpu0 = std::chrono::steady_clock::now();
    wait_ns += static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(cpu0 - wait0).count());
    std::vector<int> which;
    std::vector<std::vector<int>> tokens;
    std::vector<std::vector<float>> routes;
    std::vector<int> group_of(static_cast<std::size_t>(stride), -1);
    for (int i = 0; i < n * k; ++i) {
        const int expert = pref_ids[i];
        if (expert < 0 || expert >= stride) { continue; }
        const Held& slot = at(layer, expert);
        if (!slot.present || slot.hot) { continue; }
        int& found = group_of[static_cast<std::size_t>(expert)];
        if (found < 0) {
            found = static_cast<int>(which.size());
            which.push_back(expert);
            tokens.emplace_back();
            routes.emplace_back();
        }
        tokens[static_cast<std::size_t>(found)].push_back(i / k);
        routes[static_cast<std::size_t>(found)].push_back(pref_route[i]);
    }
    const std::vector<char> lift = pick_lift(layer, which, tokens);
    const auto lifted = static_cast<std::uint64_t>(std::count(lift.begin(), lift.end(), 1));
    std::vector<ops::mxcpu::ExpertJob> jobs;
    for (std::size_t j = 0; j < which.size(); ++j) {
        if (lift[j] != 0) { continue; }
        const Held& expert = at(layer, which[j]);
        const int rows = static_cast<int>(tokens[j].size());
        for (int off = 0; off < rows; off += ops::mxcpu::kExpertPrefillRows) {
            const int take = std::min(ops::mxcpu::kExpertPrefillRows, rows - off);
            ops::mxcpu::ExpertJob job;
            job.weights = cold_weights(layer, expert);
            job.tokens = tokens[j].data() + off;
            job.route_weight = routes[j].data() + off;
            job.m = take;
            jobs.push_back(job);
        }
    }
    std::uint64_t lift_wait_ns = 0;
    if (jobs.empty()) {
        std::fill_n(pref_y, static_cast<std::size_t>(n) * hidden, 0.f);
        if (lifted > 0) { issue_lift(layer, which, tokens, routes, lift, x, y, n, stream); }
    } else {
        const auto pool0 = std::chrono::steady_clock::now();
        pool->submit(jobs.data(), static_cast<int>(jobs.size()), pref_x, n, pref_y, true);
        if (lifted > 0) { issue_lift(layer, which, tokens, routes, lift, x, y, n, stream); }
        pool->wait();
        const double pool_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - pool0).count();
        sample_pool();
        lift_wait_ns = settle_lift(lifted > 0, pool_ns);
    }
    pool_range.reset();
    {
        const std::lock_guard<std::mutex> lock(prof_lock);
        prof.prefill_busy_max_ns += last_pool.busy_max;
        prof.prefill_busy_mean_ns += last_pool.busy_mean;
        prof.prefill_barrier_max_ns += last_pool.barrier_max;
        prof.prefill_start_max_ns += last_pool.start_max;
        prof.prefill_finish_max_ns += last_pool.finish_max;
        for (int edge = 0; edge < 6; ++edge) {
            prof.prefill_mark_min_ns[edge] += last_pool.mark_min[edge];
            prof.prefill_mark_max_ns[edge] += last_pool.mark_max[edge];
        }
        ++prof.prefill_layers;
        prof.prefill_jobs += jobs.size();
        prof.prefill_lifted += lifted;
        prof.prefill_lift_wait_ns += lift_wait_ns;
        prof.lift_cpu_scale = lift_cpu_scale;
        prof.lift_copy_scale = lift_copy_scale;
        prof.prefill_wait_ns += wait_ns;
        prof.prefill_cpu_ns += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - cpu0).count());
    }
    const std::size_t y_bytes = static_cast<std::size_t>(n) * hidden * sizeof(float);
    CUDA_CHECK(cudaMemcpyAsync(pref_y_dev, pref_y, y_bytes, cudaMemcpyHostToDevice, side));
    CUDA_CHECK(cudaEventRecord(cold_done, side));
    CUDA_CHECK(cudaStreamWaitEvent(stream, cold_done, 0));
    add_rows<<<(n * hidden + 255) / 256, 256, 0, stream>>>(pref_y_dev, y, n * hidden);
    CUDA_CHECK(cudaGetLastError());
}

void HybridExperts::Impl::publish_slots(cudaStream_t stream) {
    if (hot_list_host == nullptr || hot_experts_dev == nullptr) { return; }
    const std::size_t table = static_cast<std::size_t>(blocks) * stride;
    int* experts = hot_list_host;
    int* slots = hot_list_host + table;
    std::fill_n(experts, table, -1);
    std::fill_n(slots, table, -1);
    std::vector<std::uint8_t*> w1;
    std::vector<std::uint8_t*> w3;
    std::vector<std::uint8_t*> w2;
    if (slab_w1 != nullptr) {
        w1.assign(table, nullptr);
        w3.assign(table, nullptr);
        w2.assign(table, nullptr);
    }
    for (int layer = 0; layer < blocks; ++layer) {
        int cursor = 0;
        for (int e = 0; e < config.expert_count(layer); ++e) {
            const Held& expert = at(layer, e);
            if (!expert.hot) { continue; }
            require(expert.slot >= 0 && expert.slot < stride, "hot expert slot is outside the layer");
            const std::size_t base = static_cast<std::size_t>(layer) * stride;
            const std::size_t index = base + static_cast<std::size_t>(expert.slot);
            experts[index] = e;
            slots[base + static_cast<std::size_t>(e)] = expert.slot;
            if (slab_w1 != nullptr) {
                w1[index] = expert.dev_w1;
                w3[index] = expert.dev_w3;
                w2[index] = expert.dev_w2;
            }
            ++cursor;
        }
        layer_hot[static_cast<std::size_t>(layer)] = cursor;
    }
    CUDA_CHECK(cudaMemcpyAsync(hot_experts_dev, experts, table * sizeof(int), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(hot_slots_dev, slots, table * sizeof(int), cudaMemcpyHostToDevice, stream));
    if (slab_w1 != nullptr) {
        const std::size_t bytes = table * sizeof(std::uint8_t*);
        CUDA_CHECK(cudaMemcpyAsync(slab_w1, w1.data(), bytes, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(slab_w3, w3.data(), bytes, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(slab_w2, w2.data(), bytes, cudaMemcpyHostToDevice, stream));
    }
}

} // namespace ninfer::models::deepseek_v41
