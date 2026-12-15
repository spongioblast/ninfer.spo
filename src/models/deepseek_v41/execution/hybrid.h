#pragma once

#include "models/deepseek_v41/execution/experts.h"
#include "models/deepseek_v41/execution/routing_stats.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ninfer::models::deepseek_v41 {

struct Config;

// Expected distinct cold experts for a verify of `n` tokens, the max over layers.
// The engine uses it to pick the draft length. Per layer, from the decayed route counts:
//   m     = cold experts whose decayed count is positive
//           (if the layer has not been seen yet, m is the cold-set size)
//   k_bar = topk * (cold mass) / (total mass)
//           (unseen layer: topk * m / experts)
//   p     = min(1, k_bar / m)
//   E     = m * (1 - (1 - p) ^ n)
// Each of the m recently used cold experts is treated as drawn independently with
// probability p on every token. The estimate is slightly high versus without-replacement
// top-k, which is the direction the engine wants when the CPU tier is the limiter.
//
// Residency: one map, expert -> GPU slot or CPU. The initial hot set is `forced` when
// that vector is non-empty (1 = GPU). Otherwise it is a greedy global pick of the routing
// stats under a VRAM budget: free bytes at load, minus a KV estimate for `max_seq`,
// minus the MoE workspace, minus `safety_bytes`. Hot experts are not mirrored in host
// RAM. Cold experts keep one copy in RAM with every matrix split at row rows/2: the low
// rows on NUMA node 0, the high rows on node 1, so each node's workers stream local memory.
// Online swaps follow flash_next: counts decay by 0.99 each step, and a cold expert
// replaces the weakest hot expert in its layer when its count exceeds 1.5x that hot
// expert. At most four layers swap per step, strongest ratio first. The copy runs on a
// side stream into the evicted slot. The map changes only in on_step, before the layer loop.
struct HybridOptions {
    int max_seq = 128;
    // Length blocks * stride, stride = max(experts, mtp_experts). 1 = GPU, 0 = CPU.
    std::vector<std::uint8_t> forced;
    const RoutingStats* stats = nullptr;
    int stage_above           = 8;
    // Left free for the KV cache and the MoE workspace. A set `expert_vram_mib` replaces this.
    std::size_t safety_bytes  = 6ull << 30;
    bool adapt                = true;
    // Swaps per decode step (n <= stage_above); prefill chunks size their own budget.
    int decode_swaps          = 2;
    // "counts" is the decayed-count rule. "slru" is segmented LRU: protect the recent
    // 80% of each layer and insert the previous step's misses, heaviest first.
    std::string swap_policy = "counts";
    // Most cold experts per fused prefill layer copied to the GPU and run there while the CPU
    // pool runs the rest, heaviest first, while the copy is shorter than the CPU side. Needs
    // registered cold RAM; capped by free VRAM at the first prefill.
    int prefill_lift          = 64;
    // 0 keeps one physical core per NUMA node free (31+31 on this Xeon) when the node has
    // at least four cores. The handshake thread is pinned to one of those reserved cores.
    int cpu_threads_per_node = 0;
    // DS41RTS1 routing_stats.bin or a Hyperflare knapsack.safetensors. Empty uses `stats`.
    std::string placement_path;
    // Artifact to stream when a routed bank's `base` is null (`LoadOptions::defer_experts`).
    std::string artifact_path;
    // Times every pool worker (an lfence per work item) for the `pool_*` profile fields.
    bool profile_pool = false;
};

// Totals since the last HybridExperts::take_profile. The decode cold side is timed on the
// handshake thread; `gap_ns` is the time between one layer's CPU result and the next layer's
// request inside one forward, which is the GPU attention, routing, and handshake latency.
struct HybridProfile {
    std::uint64_t decode_layers   = 0;
    std::uint64_t cold_experts    = 0;
    std::uint64_t cold_pairs      = 0;
    std::uint64_t cpu_ns          = 0;
    std::uint64_t submit_ns       = 0;
    std::uint64_t gap_ns          = 0;
    std::uint64_t prefill_layers  = 0;
    std::uint64_t prefill_jobs    = 0;
    std::uint64_t prefill_lifted  = 0;
    // Host wait for the lifted experts after the pool finished, and the lift balance's
    // measured/estimated scales after the last layer.
    std::uint64_t prefill_lift_wait_ns = 0;
    double lift_cpu_scale  = 0.0;
    double lift_copy_scale = 0.0;
    std::uint64_t prefill_cpu_ns  = 0;
    std::uint64_t prefill_wait_ns = 0;
    std::uint64_t steps           = 0;
    std::uint64_t step_ns         = 0;
    std::uint64_t swaps           = 0;
    std::uint64_t swap_ns         = 0;
    // Host wait for decode copies that were queued on the previous step, and how many landed.
    std::uint64_t swap_wait_ns = 0;
    std::uint64_t swap_landed  = 0;
    // With `profile_pool`, summed over layers: the busiest worker's GEMM time, the mean
    // worker's GEMM time, the longest barrier wait of any worker, and the latest worker start
    // and finish after the publish.
    std::uint64_t pool_busy_max_ns     = 0;
    std::uint64_t pool_busy_mean_ns    = 0;
    std::uint64_t pool_barrier_max_ns  = 0;
    std::uint64_t pool_start_max_ns    = 0;
    std::uint64_t pool_finish_max_ns   = 0;
    std::uint64_t prefill_busy_max_ns  = 0;
    std::uint64_t prefill_busy_mean_ns = 0;
    std::uint64_t prefill_barrier_max_ns = 0;
    std::uint64_t prefill_start_max_ns   = 0;
    std::uint64_t prefill_finish_max_ns  = 0;
    // Summed PoolTimes::mark_min / mark_max of prefill layers (stage edges after the publish).
    std::uint64_t prefill_mark_min_ns[6] = {};
    std::uint64_t prefill_mark_max_ns[6] = {};
};

// Hot experts and the shared expert stay on the GPU. Cold experts are computed by the
// CPU pool (or the public MXFP4 CPU GEMM when the shape is not the fused 5120/2304
// expert). Decode (n <= stage_above) adds the CPU result through a mapped seq/done
// handshake and does not host-sync inside accumulate. Fused prefill (n > stage_above,
// hidden 5120) runs cold experts in place through ExpertCpuPool::submit, sliced at 512
// rows so m >= 16 takes the AMX-BF16 path, overlapped with the grouped GPU prefill of
// the hot experts and the shared expert. Only the [n, 5120] activations cross PCIe.
// Other shapes still stage cold weights for n > stage_above.
class HybridExperts final : public ExpertBackend {
public:
    HybridExperts(const Config& config, const std::vector<LayerWeights>& layers, HybridOptions options);
    ~HybridExperts() override;

    void prepare(int layer, const std::int32_t* expert_ids, const float* route_weights, int n, int k,
                 cudaStream_t stream) override;
    void accumulate(int layer, const void* x_bf16, const std::int32_t* expert_ids, const float* route_weights,
                    float* y_fp32, int n, int k, cudaStream_t stream) override;
    void on_step(int n, cudaStream_t stream) override;
    [[nodiscard]] bool runs_shared() const override { return true; }

    // Host-side route mass. Applied on the next on_step, after the 0.99 decay.
    void note_count(int layer, int expert, float extra);

    [[nodiscard]] float expected_cold_experts(int n) const;
    [[nodiscard]] int hot_count() const;
    [[nodiscard]] int cold_count() const;
    [[nodiscard]] int swap_count() const;
    [[nodiscard]] std::uint64_t last_cpu_ns() const;
    [[nodiscard]] HybridProfile take_profile();

    // Pinned host -> device copy. `gbps` receives the measured rate. Returns seconds.
    [[nodiscard]] static double measure_h2d(std::size_t bytes, int repeats, double* gbps, cudaStream_t stream);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::models::deepseek_v41
