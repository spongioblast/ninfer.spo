#include "models/deepseek_v41/execution/hybrid_impl.cuh"

#include "core/device.h"
#include "core/numa_alloc.h"

#include <mutex>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <utility>
#include <vector>

namespace ninfer::models::deepseek_v41 {
namespace {

constexpr float kDecay = 0.99f;
constexpr float kSwapRatio = 1.5f;
// Decayed route counts a swap must win by; a cold use costs the CPU about 1/40 of a swap.
constexpr float kSwapGain = 8.f;
constexpr int kSwapTokens = 32;
constexpr int kSwapsMin = 4;
constexpr int kSwapsMax = 64;
constexpr double kSlruProtected = 0.8;

void copy_to_home(const MatrixSplit& split, const std::uint8_t* dev, std::uint8_t* lo, std::uint8_t* hi,
                  cudaStream_t stream) {
    split.pieces(lo, hi, [&](std::uint64_t offset, std::uint8_t* half, std::uint64_t bytes) {
        if (bytes == 0 || half == nullptr || dev == nullptr) { return; }
        CUDA_CHECK(cudaMemcpyAsync(half, dev + offset, static_cast<std::size_t>(bytes), cudaMemcpyDeviceToHost,
                                   stream));
    });
}

} // namespace

void HybridExperts::Impl::open_swap() {
    if (decode_swaps <= 0 || registered.empty() || swap_dev == nullptr) { return; }
    std::uint64_t stride1 = 0;
    std::uint64_t stride3 = 0;
    std::uint64_t stride2 = 0;
    int sized = -1;
    for (int layer = 0; layer < blocks && sized < 0; ++layer) {
        for (int e = 0; e < config.expert_count(layer); ++e) {
            const Held& expert = at(layer, e);
            if (!expert.present || expert.stride1 == 0) { continue; }
            stride1 = expert.stride1;
            stride3 = expert.stride3;
            stride2 = expert.stride2;
            sized = layer;
            break;
        }
    }
    if (sized < 0) { return; }
    const MatrixSplit& w1 = splits[static_cast<std::size_t>(sized)][kW1];
    const MatrixSplit& w3 = splits[static_cast<std::size_t>(sized)][kW3];
    const MatrixSplit& w2 = splits[static_cast<std::size_t>(sized)][kW2];
    const std::uint64_t low[3] = {w1.low_bytes(), w3.low_bytes(), w2.low_bytes()};
    const std::uint64_t high[3] = {w1.high_bytes(), w3.high_bytes(), w2.high_bytes()};
    const std::size_t one = static_cast<std::size_t>(align256(stride1) + align256(stride3) + align256(stride2));
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    constexpr std::size_t kMargin = std::size_t{2} << 30;
    int budget = decode_swaps;
    if (one > 0 && free_bytes > kMargin) {
        budget = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(budget), (free_bytes - kMargin) / one));
    }
    if (budget <= 0) { return; }
    const int nodes = std::max(ninfer::numa_node_count(), 1);
    auto host_half = [&](std::uint64_t bytes, int node) -> std::uint8_t* {
        if (bytes == 0) { return nullptr; }
        void* pointer = ninfer::numa_alloc(static_cast<std::size_t>(bytes), node < nodes ? node : 0, false);
        if (pointer == nullptr) { return nullptr; }
        spare_alloc.push_back({pointer, static_cast<std::size_t>(bytes)});
        const cudaError_t status =
            cudaHostRegister(pointer, static_cast<std::size_t>(bytes), cudaHostRegisterPortable);
        if (status != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        spare_registered.push_back(static_cast<std::uint8_t*>(pointer));
        return static_cast<std::uint8_t*>(pointer);
    };
    spare_home.resize(static_cast<std::size_t>(budget));
    bool homes = true;
    for (int i = 0; i < budget && homes; ++i) {
        SwapHome& home = spare_home[static_cast<std::size_t>(i)];
        for (int matrix = 0; matrix < 3; ++matrix) {
            home.lo[matrix] = host_half(low[matrix], 0);
            home.hi[matrix] = host_half(high[matrix], nodes > 1 ? 1 : 0);
            if ((low[matrix] != 0 && home.lo[matrix] == nullptr) ||
                (high[matrix] != 0 && home.hi[matrix] == nullptr)) {
                homes = false;
            }
        }
    }
    landing_base = nullptr;
    const bool allocated = homes && cudaMalloc(&landing_base, one * static_cast<std::size_t>(budget)) == cudaSuccess;
    if (!allocated) {
        cudaGetLastError();
        landing_base = nullptr;
        release_swap();
        std::fprintf(stderr, "hybrid experts: decode swaps stay synchronous (%d would not fit)\n", decode_swaps);
        return;
    }
    landing.resize(static_cast<std::size_t>(budget));
    for (int i = 0; i < budget; ++i) {
        std::uint8_t* base = landing_base + one * static_cast<std::size_t>(i);
        landing[static_cast<std::size_t>(i)].dev[kW1] = base;
        landing[static_cast<std::size_t>(i)].dev[kW3] = base + align256(stride1);
        landing[static_cast<std::size_t>(i)].dev[kW2] = base + align256(stride1) + align256(stride3);
    }
    CUDA_CHECK(cudaEventCreateWithFlags(&swap_ready, cudaEventDisableTiming));
    slru_ts.assign(held.size(), 0.0);
    slru_prot.assign(held.size(), 0);
    slru_cap.resize(static_cast<std::size_t>(blocks));
    for (int layer = 0; layer < blocks; ++layer) {
        slru_cap[static_cast<std::size_t>(layer)] =
            static_cast<int>(std::lround(kSlruProtected * static_cast<double>(layer_hot[static_cast<std::size_t>(layer)])));
    }
    decode_swaps = budget;
    swap_async = true;
    std::fprintf(stderr, "hybrid experts: decode swaps copy during the step, budget %d, policy %s (%.2f GiB)\n",
                 budget, swap_slru ? "slru" : "counts",
                 static_cast<double>(one * static_cast<std::size_t>(budget)) / 1073741824.0);
}

void HybridExperts::Impl::release_swap() {
    swap_async = false;
    swap_queued = false;
    swap_queue.clear();
    if (swap_ready != nullptr) {
        cudaEventDestroy(swap_ready);
        swap_ready = nullptr;
    }
    if (landing_base != nullptr) {
        cudaFree(landing_base);
        landing_base = nullptr;
    }
    landing.clear();
    for (std::uint8_t* piece : spare_registered) { cudaHostUnregister(piece); }
    spare_registered.clear();
    for (const SpareAlloc& alloc : spare_alloc) { ninfer::numa_free(alloc.pointer, alloc.bytes); }
    spare_alloc.clear();
    spare_home.clear();
}

void HybridExperts::Impl::land_swaps(cudaStream_t stream) {
    if (!swap_queued) { return; }
    const auto wait0 = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaEventSynchronize(swap_ready));
    const auto waited = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - wait0).count());
    // Hot slots keep their device memory: the decode MoE caches TMA maps per slot pointer
    // (table_maps), so the promoted expert is copied into the resident's memory instead of
    // taking the landing buffer. The stream is idle here and the D2H of that memory is done.
    for (const SwapPick& pick : swap_queue) {
        Held& resident = at(pick.layer, pick.hot);
        Held& promoted = at(pick.layer, pick.cold);
        SwapHome& spare = spare_home[static_cast<std::size_t>(pick.slot)];
        const SwapLand& land = landing[static_cast<std::size_t>(pick.slot)];
        std::uint8_t* const slot_dev[3] = {resident.dev_w1, resident.dev_w3, resident.dev_w2};
        const std::uint64_t bytes[3] = {promoted.stride1, promoted.stride3, promoted.stride2};
        for (int matrix = 0; matrix < 3; ++matrix) {
            CUDA_CHECK(cudaMemcpyAsync(slot_dev[matrix], land.dev[matrix], static_cast<std::size_t>(bytes[matrix]),
                                       cudaMemcpyDeviceToDevice, stream));
            std::uint8_t* const old_lo = promoted.lo[matrix];
            std::uint8_t* const old_hi = promoted.hi[matrix];
            resident.lo[matrix] = spare.lo[matrix];
            resident.hi[matrix] = spare.hi[matrix];
            spare.lo[matrix] = old_lo;
            spare.hi[matrix] = old_hi;
            promoted.lo[matrix] = nullptr;
            promoted.hi[matrix] = nullptr;
        }
        promoted.dev_w1 = slot_dev[kW1];
        promoted.dev_w3 = slot_dev[kW3];
        promoted.dev_w2 = slot_dev[kW2];
        promoted.slot = resident.slot;
        promoted.hot = true;
        resident.dev_w1 = resident.dev_w2 = resident.dev_w3 = nullptr;
        resident.slot = -1;
        resident.hot = false;
        hot_host[static_cast<std::size_t>(pick.layer) * stride + pick.hot] = 0;
        hot_host[static_cast<std::size_t>(pick.layer) * stride + pick.cold] = 1;
        const std::size_t cold_i = static_cast<std::size_t>(pick.layer) * stride + pick.cold;
        slru_ts[cold_i] = static_cast<double>(slru_step) - 0.5;
        slru_prot[cold_i] = 0;
        ++swaps;
    }
    CUDA_CHECK(cudaMemcpy(hot_dev, hot_host.data(), hot_host.size(), cudaMemcpyHostToDevice));
    publish_slots(stream);
    const std::lock_guard<std::mutex> lock(prof_lock);
    prof.swap_wait_ns += waited;
    prof.swap_landed += swap_queue.size();
    prof.swaps += swap_queue.size();
    swap_queue.clear();
    swap_queued = false;
}

void HybridExperts::Impl::note_slru() {
    ++slru_step;
    const double step = static_cast<double>(slru_step);
    for (int layer = 0; layer < blocks; ++layer) {
        int wmax = 0;
        const int experts = config.expert_count(layer);
        for (int e = 0; e < experts; ++e) {
            const int count = hist_host[static_cast<std::size_t>(layer) * stride + e];
            const Held& expert = at(layer, e);
            if (expert.hot && count > wmax) { wmax = count; }
        }
        for (int e = 0; e < experts; ++e) {
            const std::size_t index = static_cast<std::size_t>(layer) * stride + e;
            const int count = hist_host[index];
            if (count <= 0 || !at(layer, e).hot) { continue; }
            const double weight = static_cast<double>(count);
slru_ts[index] = step + 0.5 * weight / (static_cast<double>(wmax) + 1.0);
slru_prot[index] = 1;
        }
        int over = 0;
        for (int e = 0; e < experts; ++e) {
            over += slru_prot[static_cast<std::size_t>(layer) * stride + e] ? 1 : 0;
        }
        over -= slru_cap[static_cast<std::size_t>(layer)];
        while (over > 0) {
            int victim = -1;
            double oldest = 0;
            for (int e = 0; e < experts; ++e) {
                const std::size_t index = static_cast<std::size_t>(layer) * stride + e;
                if (slru_prot[index] == 0) { continue; }
                if (victim < 0 || slru_ts[index] < oldest) {
                    victim = e;
                    oldest = slru_ts[index];
                }
            }
            if (victim < 0) { break; }
            const std::size_t index = static_cast<std::size_t>(layer) * stride + victim;
slru_prot[index] = 0;
slru_ts[index] = step;
            --over;
        }
    }
}

std::vector<HybridExperts::Impl::SwapPick> HybridExperts::Impl::pick_counts(int budget) {
    std::vector<SwapPick> candidates;
    std::vector<std::pair<float, int>> hot_order;
    std::vector<std::pair<float, int>> cold_order;
    for (int layer = 0; layer < blocks; ++layer) {
        hot_order.clear();
        cold_order.clear();
        for (int e = 0; e < config.expert_count(layer); ++e) {
            if (!at(layer, e).present) { continue; }
            const float count = counts[static_cast<std::size_t>(layer) * stride + e];
            (at(layer, e).hot ? hot_order : cold_order).emplace_back(count, e);
        }
        const std::size_t pairs = std::min({hot_order.size(), cold_order.size(), static_cast<std::size_t>(budget)});
        if (pairs == 0) { continue; }
        std::partial_sort(hot_order.begin(), hot_order.begin() + static_cast<std::ptrdiff_t>(pairs), hot_order.end());
        std::partial_sort(cold_order.begin(), cold_order.begin() + static_cast<std::ptrdiff_t>(pairs), cold_order.end(),
                          std::greater<>());
        for (std::size_t i = 0; i < pairs; ++i) {
            const float hot_count = hot_order[i].first;
            const float cold_count = cold_order[i].first;
            if (cold_count <= hot_count * kSwapRatio || cold_count - hot_count < kSwapGain) { break; }
            candidates.push_back({cold_count - hot_count, layer, hot_order[i].second, cold_order[i].second});
        }
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const SwapPick& a, const SwapPick& b) { return a.gain > b.gain; });
    if (static_cast<int>(candidates.size()) > budget) { candidates.resize(static_cast<std::size_t>(budget)); }
    return candidates;
}

std::vector<HybridExperts::Impl::SwapPick> HybridExperts::Impl::pick_slru(int budget) {
    struct Miss {
        int weight = 0;
        int layer  = 0;
        int cold   = -1;
    };
    std::vector<Miss> misses;
    for (int layer = 0; layer < blocks; ++layer) {
        for (int e = 0; e < config.expert_count(layer); ++e) {
            const Held& expert = at(layer, e);
            const int weight = hist_host[static_cast<std::size_t>(layer) * stride + e];
            if (!expert.present || expert.hot || weight <= 0 || expert.lo[kW1] == nullptr) { continue; }
            misses.push_back({weight, layer, e});
        }
    }
    std::sort(misses.begin(), misses.end(), [](const Miss& a, const Miss& b) {
        if (a.weight != b.weight) { return a.weight > b.weight; }
        return a.layer < b.layer || (a.layer == b.layer && a.cold < b.cold);
    });
    std::vector<char> taken(held.size(), 0);
    std::vector<SwapPick> picks;
    for (const Miss& miss : misses) {
        if (static_cast<int>(picks.size()) >= budget) { break; }
        int victim = -1;
        double key = 0;
        for (int e = 0; e < config.expert_count(miss.layer); ++e) {
            const std::size_t index = static_cast<std::size_t>(miss.layer) * stride + e;
            const Held& expert = at(miss.layer, e);
            if (!expert.hot || expert.dev_w1 == nullptr || taken[index] != 0) { continue; }
            const double rank = (slru_prot[index] ? 1.0e12 : 0.0) + slru_ts[index];
            if (victim < 0 || rank < key) {
                victim = e;
                key = rank;
            }
        }
        if (victim < 0) { continue; }
        taken[static_cast<std::size_t>(miss.layer) * stride + victim] = 1;
        picks.push_back({static_cast<float>(miss.weight), miss.layer, victim, miss.cold});
    }
    return picks;
}

void HybridExperts::Impl::commit_swaps(cudaStream_t stream) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (hist_dev != nullptr) {
        CUDA_CHECK(cudaMemcpy(hist_host.data(), hist_dev, hist_host.size() * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemset(hist_dev, 0, hist_host.size() * sizeof(int)));
        for (int layer = 0; layer < blocks; ++layer) {
            for (int e = 0; e < config.expert_count(layer); ++e) {
                if (hist_host[static_cast<std::size_t>(layer) * stride + e] != 0) {
                    layer_seen[static_cast<std::size_t>(layer)] = 1;
                }
            }
        }
    }
    if (swap_slru && slru_ts.size() == held.size()) { note_slru(); }
    for (float& count : counts) { count *= kDecay; }
    for (std::size_t i = 0; i < counts.size(); ++i) { counts[i] += static_cast<float>(hist_host[i]) + pending[i]; }
    std::fill(pending.begin(), pending.end(), 0.f);
    // A swap holds the step for ~0.9 ms from registered homes but ~3.3 ms from pageable ones, so
    // decode steps swap only from registered homes; a prefill chunk gets a budget that stays a few
    // percent of its own time. Decode copies start here and land at the next step.
    const int decode_budget = swap_dev != nullptr ? decode_swaps : 0;
    const bool decode = step_n <= stage_above;
    const int budget = decode ? decode_budget : std::clamp(step_n / kSwapTokens, kSwapsMin, kSwapsMax);
    land_swaps(stream);
    if (!adapt || budget == 0) { return; }
    const bool slru = decode && swap_slru && slru_ts.size() == held.size();
    const std::vector<SwapPick> picks = slru ? pick_slru(budget) : pick_counts(budget);
    if (picks.empty()) { return; }
    const auto swap0 = std::chrono::steady_clock::now();
    if (decode && swap_async) {
        const int slots = static_cast<int>(std::min(picks.size(), landing.size()));
        for (int i = 0; i < slots; ++i) {
            const SwapPick& pick = picks[static_cast<std::size_t>(i)];
            Held& resident = at(pick.layer, pick.hot);
            Held& promoted = at(pick.layer, pick.cold);
            if (resident.dev_w1 == nullptr || promoted.lo[kW1] == nullptr) { continue; }
            SwapLand& land = landing[static_cast<std::size_t>(i)];
            std::uint8_t* const dev[3] = {land.dev[kW1], land.dev[kW3], land.dev[kW2]};
            upload_cold(pick.layer, promoted, dev, side);
            const std::uint8_t* const source[3] = {resident.dev_w1, resident.dev_w3, resident.dev_w2};
            for (int matrix = 0; matrix < 3; ++matrix) {
                copy_to_home(splits[static_cast<std::size_t>(pick.layer)][static_cast<std::size_t>(matrix)],
                             source[matrix], spare_home[static_cast<std::size_t>(i)].lo[matrix],
                             spare_home[static_cast<std::size_t>(i)].hi[matrix], side);
            }
            swap_queue.push_back({0.f, pick.layer, pick.hot, pick.cold, i});
        }
        if (!swap_queue.empty()) {
            CUDA_CHECK(cudaEventRecord(swap_ready, side));
            swap_queued = true;
        }
    } else {
        for (const SwapPick& pick : picks) {
            Held& resident = at(pick.layer, pick.hot);
            Held& promoted = at(pick.layer, pick.cold);
            require(bounce != nullptr && promoted.lo[kW1] != nullptr && resident.dev_w1 != nullptr,
                    "swap is missing a host or device buffer");
            std::uint8_t* const base = swap_dev != nullptr ? swap_dev : bounce;
            std::uint8_t* slab[3] = {base, base + resident.stride1, base + resident.stride1 + resident.stride3};
            std::uint8_t* const dev[3] = {resident.dev_w1, resident.dev_w3, resident.dev_w2};
            const cudaMemcpyKind out = swap_dev != nullptr ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost;
            CUDA_CHECK(cudaMemcpyAsync(slab[kW1], resident.dev_w1, resident.stride1, out, side));
            CUDA_CHECK(cudaMemcpyAsync(slab[kW3], resident.dev_w3, resident.stride3, out, side));
            CUDA_CHECK(cudaMemcpyAsync(slab[kW2], resident.dev_w2, resident.stride2, out, side));
            upload_cold(pick.layer, promoted, dev, side);
            const std::uint8_t* const evicted[3] = {slab[kW1], slab[kW3], slab[kW2]};
            if (swap_dev != nullptr) {
                download_cold(pick.layer, promoted, evicted, side);
            } else {
                CUDA_CHECK(cudaStreamSynchronize(side));
                store_cold(pick.layer, promoted, evicted);
            }
            for (int matrix = 0; matrix < 3; ++matrix) {
                resident.lo[matrix] = promoted.lo[matrix];
                resident.hi[matrix] = promoted.hi[matrix];
                promoted.lo[matrix] = nullptr;
                promoted.hi[matrix] = nullptr;
            }
            promoted.dev_w1 = resident.dev_w1;
            promoted.dev_w2 = resident.dev_w2;
            promoted.dev_w3 = resident.dev_w3;
            promoted.slot = resident.slot;
            promoted.hot = true;
            resident.dev_w1 = resident.dev_w2 = resident.dev_w3 = nullptr;
            resident.slot = -1;
            resident.hot = false;
            hot_host[static_cast<std::size_t>(pick.layer) * stride + pick.hot] = 0;
            hot_host[static_cast<std::size_t>(pick.layer) * stride + pick.cold] = 1;
            ++swaps;
        }
        if (swap_dev != nullptr) { CUDA_CHECK(cudaStreamSynchronize(side)); }
        CUDA_CHECK(cudaMemcpy(hot_dev, hot_host.data(), hot_host.size(), cudaMemcpyHostToDevice));
        publish_slots(stream);
        const std::lock_guard<std::mutex> lock(prof_lock);
        prof.swaps += picks.size();
    }
    const std::lock_guard<std::mutex> lock(prof_lock);
    prof.swap_ns += static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - swap0).count());
}

} // namespace ninfer::models::deepseek_v41
