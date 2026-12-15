#pragma once

#include "core/cpu_isa.h"
#include "core/numa_alloc.h"

#include <chrono>
#include <cstdint>
#include <memory>
#include <vector>

namespace ninfer::ops::mxcpu {

inline constexpr int kExpertHidden  = 5120;
inline constexpr int kExpertInter   = 2304;
inline constexpr int kExpertMaxRows = 8;

// One BF16 row -> E4M3 codes and one UE8M0 scale per 32 elements. `k` is a multiple of 32.
void act_quant_e4m3(const std::uint16_t* x_bf16, int k, std::uint8_t* codes, std::uint8_t* scales);
// Same bytes as act_quant_e4m3, AVX-512 when the kernel tier allows it.
void act_quant_e4m3_fast(const std::uint16_t* x_bf16, int k, std::uint8_t* codes, std::uint8_t* scales);

// y[row * y_stride + (n - n0)] for row in [0, m) and n in [n0, n1).
// Activation codes are [m, k] E4M3 with scales [m, k/32]. Weight codes are addressed as row n at
// n * (k/2), scales at n * (k/32). m is 1..8 (larger m is split into chunks of 8). FP32 dots.
void mxfp4_gemm(const std::uint8_t* act_codes, const std::uint8_t* act_scales,
                const std::uint8_t* weight_codes, const std::uint8_t* weight_scales, int m, int k,
                int n0, int n1, float* y, int y_stride);

struct ExpertWeights {
    const std::uint8_t* w1_codes  = nullptr;
    const std::uint8_t* w1_scales = nullptr;
    const std::uint8_t* w3_codes  = nullptr;
    const std::uint8_t* w3_scales = nullptr;
    const std::uint8_t* w2_codes  = nullptr;
    const std::uint8_t* w2_scales = nullptr;
    // Optional host layout from repack_expert_for_cpu. The artifact pointers above stay valid;
    // AVX-512 uses this copy, and every other tier keeps reading the artifact.
    // When `cpu_packed_hi` is set, the two pointers are the low and high row halves (node 0 and
    // node 1). The pool then runs every job on both nodes.
    const std::uint8_t* cpu_packed    = nullptr;
    const std::uint8_t* cpu_packed_hi = nullptr;
    // Optional split artifact layout. When `w1_codes_hi` is set, the six artifact pointers above
    // hold rows [0, rows/2) of each matrix and these hold rows [rows/2, rows), that row first.
    // With two NUMA nodes the pool reads the low halves on node 0 and the high halves on node 1.
    const std::uint8_t* w1_codes_hi  = nullptr;
    const std::uint8_t* w1_scales_hi = nullptr;
    const std::uint8_t* w3_codes_hi  = nullptr;
    const std::uint8_t* w3_scales_hi = nullptr;
    const std::uint8_t* w2_codes_hi  = nullptr;
    const std::uint8_t* w2_scales_hi = nullptr;
};

// Bytes written by repack_expert_for_cpu. Same 4 bits per weight as the artifact, plus the
// scale bytes, regrouped into 8-row K-blocks.
[[nodiscard]] std::size_t repacked_expert_bytes() noexcept;

// Groups of 8 output rows, each K-block of 32 weights stored as 8 contiguous 16-byte nibble
// groups with the matching scale bytes in a side array. `dst` must hold repacked_expert_bytes().
void repack_expert_for_cpu(const ExpertWeights& weights, std::uint8_t* dst) noexcept;

// Bytes of one NUMA half (low or high rows of w1, w3, and w2).
[[nodiscard]] std::size_t repacked_expert_half_bytes() noexcept;

// Low rows of each matrix go to `node0`, high rows to `node1`. Each buffer needs
// repacked_expert_half_bytes().
void repack_expert_for_cpu(const ExpertWeights& weights, std::uint8_t* node0,
                           std::uint8_t* node1) noexcept;

// Routed expert for m rows (1..8). Adds float(BF16(w2 output)) into y[m, kExpertHidden].
void expert_ffn(const std::uint16_t* x_bf16, const float* route_weight,
                const ExpertWeights& weights, int m, float* y);

// One selected expert inside a layer batch. `tokens` and `route_weight` have length m.
// m is 1..512. m <= 8 is the decode path W4c already uses. m >= 16 is the prefill path:
// AMX-BF16 when the CPU has it, otherwise the AVX-512 / AVX2 / scalar kernels.
// The pointed-to bytes must stay live until ExpertCpuPool::wait returns.
inline constexpr int kExpertPrefillRows = 512;

struct ExpertJob {
    ExpertWeights weights;
    int numa_node             = 0;
    const int* tokens         = nullptr;
    const float* route_weight = nullptr;
    int m                     = 0;
};

// Persistent per-NUMA workers. threads_per_node == 0 uses every physical core of each node.
// Counts above the physical core count are clamped: the sibling hyperthread is not pinned.
// Workers spin for `idle_spin`, then sleep on an atomic wait. A hot decode keeps them spinning
// across layers because the idle window is not reached.

struct ExpertPoolConfig {
    int threads_per_node                = 0;
    int nodes                           = 0;
    std::chrono::microseconds idle_spin = std::chrono::milliseconds(2);
    // rdtsc / steady_clock around the barrier. Off for timed runs: an lfence per ticket
    // drains the pipeline.
    bool profile = false;
    // phase_down column split. False steals 16-column blocks. True divides them evenly
    // and skips the atomic. Stealing won the one-layer measurement, so it is the default.
    bool static_down = false;
    // Prefill splits each job into row tiles that workers claim, so one large expert does not
    // run on a single core while the rest wait. False claims whole jobs.
    bool tile_prefill = true;
};

struct WorkerSample {
    int node                  = 0;
    std::uint64_t busy_tsc    = 0;
    std::uint64_t barrier_tsc = 0;
    int up_groups             = 0;
    int down_groups           = 0;
    // With `profile`: TSC when the worker saw the batch and when it finished, minus the TSC of
    // the publish (filled by copy_worker_samples).
    std::uint64_t start_tsc  = 0;
    std::uint64_t finish_tsc = 0;
    // The wait that ended at start_tsc: the longest TSC gap between two checks of the spin loop
    // (a large one means the OS ran something else on this core) and whether the worker parked.
    std::uint64_t spin_gap_tsc = 0;
    bool parked                = false;
    // With `profile`, TSC after the publish at each stage edge: quant done, quant released,
    // up done, up released, down done, reduce released. 0 where the worker skipped the stage.
    std::uint64_t mark_tsc[6] = {};
};

// Slots the pool pins for one node. threads_per_node == 0 is every physical core.
[[nodiscard]] std::vector<ninfer::CpuSlot> node_worker_slots(int numa_node, int threads_per_node);

class ExpertCpuPool {
public:
    explicit ExpertCpuPool(int threads_per_node                = 0,
                           std::chrono::microseconds idle_spin = std::chrono::milliseconds(2));
    explicit ExpertCpuPool(ExpertPoolConfig config);
    ~ExpertCpuPool();

    ExpertCpuPool(const ExpertCpuPool&)            = delete;
    ExpertCpuPool& operator=(const ExpertCpuPool&) = delete;

    // One MoE layer. Returns as soon as the workers have been kicked. Call wait before the next
    // submit; a second submit first finishes the outstanding batch. y[token, kExpertHidden] += out,
    // or = out with `overwrite` (y is then not read; with no jobs it is left untouched).
    void submit(const ExpertJob* jobs, int job_count, const std::uint16_t* x_bf16, int token_count,
                float* y, bool overwrite = false);
    void wait();

    [[nodiscard]] int worker_count() const noexcept;
    [[nodiscard]] std::uint64_t last_wakeup_ns() const noexcept;
    int copy_worker_samples(WorkerSample* out, int capacity) const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Caps the tier mxfp4_gemm / expert_ffn / the pool will enter. Higher than the CPU still runs the
// best supported tier. The default cap is AVX-512: on this Xeon the AMX tile path was slower than
// the AVX-512 kernel for m = 2..8. set_kernel_tier_ceiling(Amx) still selects AMX for m >= 2.
void set_kernel_tier_ceiling(ninfer::CpuKernelTier tier) noexcept;
[[nodiscard]] ninfer::CpuKernelTier kernel_tier() noexcept;

} // namespace ninfer::ops::mxcpu
