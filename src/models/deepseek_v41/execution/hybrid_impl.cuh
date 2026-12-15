#pragma once

#include "models/deepseek_v41/execution/hybrid.h"

#include "models/deepseek_v41/config.h"
#include "models/deepseek_v41/execution/cold_slab.h"
#include "models/deepseek_v41/execution/hybrid_kernels.cuh"

#include "core/numa_alloc.h"
#include "ops/linear/mxfp4_cpu/mxfp4_cpu.h"

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace ninfer::models::deepseek_v41::hybrid_detail {

inline std::size_t align256(std::size_t n) { return (n + 255u) & ~std::size_t{255}; }

inline void require(bool ok, const char* message) {
    if (!ok) { throw std::invalid_argument(message); }
}

inline constexpr int kW1 = 0;
inline constexpr int kW3 = 1;
inline constexpr int kW2 = 2;

struct Held {
    bool hot     = false;
    bool present = false;
    int slot     = -1;
    std::uint8_t* dev_w1 = nullptr;
    std::uint8_t* dev_w2 = nullptr;
    std::uint8_t* dev_w3 = nullptr;
    // Cold copy in RAM, matrices in kW1, kW3, kW2 order. `lo` holds rows [0, rows/2) of a
    // matrix (NUMA node 0), `hi` the remaining rows (node 1). See MatrixSplit.
    std::uint8_t* lo[3] = {};
    std::uint8_t* hi[3] = {};
    std::uint64_t stride1 = 0;
    std::uint64_t stride2 = 0;
    std::uint64_t stride3 = 0;
    std::uint64_t scale1  = 0;
    std::uint64_t scale2  = 0;
    std::uint64_t scale3  = 0;
};

} // namespace ninfer::models::deepseek_v41::hybrid_detail

namespace ninfer::models::deepseek_v41 {

using namespace hybrid_detail;

struct HybridExperts::Impl {
    Config config;
    std::vector<LayerWeights> layers;
    int blocks = 0;
    int stride = 0;
    int hidden = 0;
    int inter  = 0;
    int stage_above = 8;
    int decode_swaps = 0;
    bool swap_slru   = false;
    bool swap_async  = false;
    struct SwapPick {
        float gain = 0.f;
        int layer  = 0;
        int hot    = -1;
        int cold   = -1;
        int slot   = 0;
    };
    struct SwapHome {
        std::uint8_t* lo[3] = {};
        std::uint8_t* hi[3] = {};
    };
    struct SwapLand {
        std::uint8_t* dev[3] = {};
    };
    struct SpareAlloc {
        void* pointer = nullptr;
        std::size_t bytes = 0;
    };
    std::vector<SwapPick> swap_queue;
    std::vector<SwapHome> spare_home;
    std::vector<SwapLand> landing;
    std::vector<SpareAlloc> spare_alloc;
    std::vector<std::uint8_t*> spare_registered;
    std::uint8_t* landing_base = nullptr;
    cudaEvent_t swap_ready{};
    bool swap_queued = false;
    std::vector<double> slru_ts;
    std::vector<char> slru_prot;
    std::vector<int> slru_cap;
    std::uint64_t slru_step = 0;
    int max_tokens  = 0;
    int prefill_cap = 0;
    bool adapt = true;
    bool fused = false;
    float swiglu = 10.f;
    int step_n = 1;
    int swaps = 0;
    int slot_count = 0;
    std::uint32_t epoch = 0;
    std::atomic<std::uint64_t> cpu_ns{0};
    std::atomic<bool> run{true};
    std::mutex prof_lock;
    HybridProfile prof;
    int last_experts = 0;
    std::uint64_t last_submit_ns = 0;

    std::vector<Held> held;
    std::vector<std::array<MatrixSplit, 3>> splits;
    std::vector<std::uint8_t> hot_host;
    std::vector<float> counts;
    std::vector<float> pending;
    std::uint8_t* hot_dev = nullptr;
    int* hist_dev = nullptr;
    std::vector<int> hist_host;

    std::uint8_t* pinned = nullptr;
    std::size_t pinned_bytes = 0;
    std::uint8_t* bounce = nullptr;
    std::vector<void*> gpu_owns;
    std::vector<NumaBuffer> numa;
    std::vector<std::uint8_t*> registered;
    std::uint8_t* swap_dev = nullptr;
    bool asked_large = false;

    Hand* hand_host = nullptr;
    Hand* hand_dev  = nullptr;
    std::uint16_t* x_host = nullptr;
    std::uint16_t* x_dev  = nullptr;
    float* y_host = nullptr;
    float* y_dev  = nullptr;
    void* mapped = nullptr;

    cudaStream_t side = nullptr;
    cudaEvent_t ready{};
    cudaEvent_t cold_done{};
    cudaEvent_t pref_ready{};
    cudaEvent_t stage_ready[2]{};
    cudaEvent_t stage_done[2]{};
    int staged_layer = -1;
    std::uint16_t* pref_x = nullptr;
    float* pref_y         = nullptr;
    std::int32_t* pref_ids = nullptr;
    float* pref_route      = nullptr;
    float* pref_y_dev      = nullptr;
    std::int32_t* pref_token = nullptr;
    std::int32_t* pref_slot  = nullptr;
    float* pref_weight       = nullptr;
    int* pref_count          = nullptr;
    std::uint8_t** slab_w1   = nullptr;
    std::uint8_t** slab_w3   = nullptr;
    std::uint8_t** slab_w2   = nullptr;
    std::uint8_t* stage_buf[2] = {nullptr, nullptr};
    std::size_t stage_cap = 0;
    std::vector<std::uint8_t*> stage_w1;
    std::vector<std::uint8_t*> stage_w2;
    std::vector<std::uint8_t*> stage_w3;
    int lift_max = 0;
    bool lift_open = false;
    std::uint8_t* lift_buf = nullptr;
    // Device and pinned host: w1, w3, w2 slab pointers, lift_max each.
    std::uint8_t** lift_tables      = nullptr;
    std::uint8_t** lift_tables_host = nullptr;
    // Device and pinned host: token, slot (int32), and route (float) pairs, prefill_cap each.
    std::int32_t* lift_pairs      = nullptr;
    std::int32_t* lift_pairs_host = nullptr;
    cudaEvent_t lift_ready{};
    cudaEvent_t lift_free{};
    // Timed: before the copies (side stream) and after the GPU prefill of the lifted experts.
    cudaEvent_t lift_start{};
    cudaEvent_t lift_end{};
    // pick_lift's estimates for the last layer and the measured/estimated ratios they get scaled by.
    double lift_cpu_est   = 0.0;
    double lift_copy_est  = 0.0;
    double lift_cpu_scale  = 1.0;
    double lift_copy_scale = 1.0;

    void* scratch = nullptr;
    std::size_t scratch_bytes = 0;
    std::int32_t* pair_token = nullptr;
    std::int32_t* pair_slot  = nullptr;
    float* pair_route = nullptr;
    int* hot_experts_dev = nullptr;
    int* hot_slots_dev   = nullptr;
    int* hot_list_host   = nullptr;
    std::vector<int> hot_experts;
    std::vector<int> hot_slots;
    std::vector<int> layer_hot;
    std::vector<char> layer_seen;

    std::unique_ptr<ops::mxcpu::ExpertCpuPool> pool;
    std::thread worker;
    bool opened = false;
    bool pin_worker = false;
    CpuSlot reserved{};
    int pool_threads = 0;
    std::unique_ptr<PoolTimer> pool_timer;
    PoolTimes last_pool{};

    ~Impl();
    void sample_pool() { last_pool = pool_timer ? pool_timer->sample(*pool) : PoolTimes{}; }
    Held& at(int layer, int expert) { return held[static_cast<std::size_t>(layer) * stride + expert]; }
    const BankRef& bank_of(int layer, int matrix) const {
        const LayerWeights& weights = layers[static_cast<std::size_t>(layer)];
        return matrix == kW1 ? weights.routed_w1 : matrix == kW3 ? weights.routed_w3 : weights.routed_w2;
    }
    ops::mxcpu::ExpertWeights cold_weights(int layer, const Held& expert) const;
    std::vector<std::uint8_t> join_cold(int layer, const Held& expert) const;
    void upload_cold(int layer, const Held& expert, std::uint8_t* const dev[3], cudaStream_t copy);
    void store_cold(int layer, Held& expert, const std::uint8_t* const slab[3]);
    void download_cold(int layer, Held& expert, const std::uint8_t* const dev[3], cudaStream_t copy);
    void pin_homes();

    void worker_main();
    void run_cpu(const Hand& hand);
    void run_hot_gpu(int layer, const void* x, const std::int32_t* ids, const float* route, float* y, int n,
                     int k, cudaStream_t stream);
    void run_staged(int layer, const void* x, const std::int32_t* ids, const float* route, float* y, int n, int k,
                    cudaStream_t stream);
    void one_expert(int layer, int expert, const std::uint8_t* w1, const std::uint8_t* s1, const std::uint8_t* w3,
                    const std::uint8_t* s3, const std::uint8_t* w2, const std::uint8_t* s2, const void* x,
                    const std::int32_t* ids, const float* route, float* y, int n, int k, cudaStream_t stream);
    void issue_stage(int layer, int buffer, cudaStream_t stream);
    void run_prefill(int layer, const void* x, const std::int32_t* ids, const float* route, float* y, int n,
                     int k, cudaStream_t stream);
    bool open_lift();
    std::vector<char> pick_lift(int layer, const std::vector<int>& which,
                                const std::vector<std::vector<int>>& tokens);
    void issue_lift(int layer, const std::vector<int>& which, const std::vector<std::vector<int>>& tokens,
                    const std::vector<std::vector<float>>& routes, const std::vector<char>& lift, const void* x,
                    float* y, int n, cudaStream_t stream);
    // After the pool finished: waits for the lifted experts and updates the two scales.
    // Returns the host wait in ns.
    std::uint64_t settle_lift(bool lifted, double pool_ns);
    void commit_swaps(cudaStream_t stream);
    void open_swap();
    void release_swap();
    void land_swaps(cudaStream_t stream);
    void note_slru();
    std::vector<SwapPick> pick_counts(int budget);
    std::vector<SwapPick> pick_slru(int budget);
    void publish_slots(cudaStream_t stream);
    void launch_handshake(int layer, const void* x, const std::int32_t* ids, const float* route, int n, int k,
                          cudaStream_t stream);
    void wait_handshake(cudaStream_t stream);
};

} // namespace ninfer::models::deepseek_v41
