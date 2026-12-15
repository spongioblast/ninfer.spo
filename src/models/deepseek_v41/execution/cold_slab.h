#pragma once

#include "models/deepseek_v41/load/weights.h"
#include "ops/linear/mxfp4_cpu/mxfp4_cpu.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer::artifact {
class Reader;
}

namespace ninfer::models::deepseek_v41 {

// Pinned host buffer that load_slab stages a device-bound expert matrix through.
inline constexpr std::size_t kStageBytes = 64ull << 20;

// One matrix of a cold expert, split at row rows/2 so each NUMA node streams only local
// memory. A half is its rows' codes followed by their scales. The artifact slab is all codes,
// then all scales at `scale_off`.
struct MatrixSplit {
    std::uint64_t row_codes  = 0;
    std::uint64_t row_scales = 0;
    std::uint64_t scale_off  = 0;
    int rows                 = 0;
    int low                  = 0;

    [[nodiscard]] std::uint64_t low_codes() const { return static_cast<std::uint64_t>(low) * row_codes; }
    [[nodiscard]] std::uint64_t high_codes() const { return static_cast<std::uint64_t>(rows - low) * row_codes; }
    [[nodiscard]] std::uint64_t low_bytes() const {
        return static_cast<std::uint64_t>(low) * (row_codes + row_scales);
    }
    [[nodiscard]] std::uint64_t high_bytes() const {
        return static_cast<std::uint64_t>(rows - low) * (row_codes + row_scales);
    }
    // copy(slab_offset, half_pointer, bytes) once per piece, in slab order.
    template <class Copy>
    void pieces(std::uint8_t* lo, std::uint8_t* hi, Copy&& copy) const {
        const std::uint64_t low_s = static_cast<std::uint64_t>(low) * row_scales;
        copy(std::uint64_t{0}, lo, low_codes());
        copy(scale_off, lo + low_codes(), low_s);
        copy(low_codes(), hi, high_codes());
        copy(scale_off + low_s, hi + high_codes(), static_cast<std::uint64_t>(rows - low) * row_scales);
    }
};

[[nodiscard]] MatrixSplit split_of(const BankRef& bank);

[[nodiscard]] inline std::uint64_t align_page(std::uint64_t n) { return (n + 4095u) & ~std::uint64_t{4095}; }

// Copies expert `expert`'s whole slab to `dst` (device memory when `device_dst`, through
// `stage`), from the resident bank or from the artifact.
void load_slab(artifact::Reader* source, const BankRef& bank, int expert, std::uint8_t* dst, std::uint64_t bytes,
               bool device_dst, std::uint8_t* stage);

// Copies expert `expert`'s matrix into its low and high row halves.
void load_cold(artifact::Reader* source, const BankRef& bank, int expert, const MatrixSplit& split, std::uint8_t* lo,
               std::uint8_t* hi);

// Reference CPU SwiGLU expert on whole artifact slabs: y[m, hidden] += route * FFN(x).
void cpu_ffn(const std::uint16_t* x, const float* route, int m, int hidden, int inter, const std::uint8_t* w1,
             const std::uint8_t* s1, const std::uint8_t* w3, const std::uint8_t* s3, const std::uint8_t* w2,
             const std::uint8_t* s2, float* y);

// Worker times of one pool batch, in ns.
struct PoolTimes {
    std::uint64_t busy_max    = 0;
    std::uint64_t busy_mean   = 0;
    std::uint64_t barrier_max = 0;
    // Latest worker start and latest finish after the publish.
    std::uint64_t start_max  = 0;
    std::uint64_t finish_max = 0;
    // Earliest and latest worker at each WorkerSample::mark_tsc edge, ignoring workers that
    // skipped it.
    std::uint64_t mark_min[6] = {};
    std::uint64_t mark_max[6] = {};
};

// Reads the worker samples of a pool built with `ExpertPoolConfig::profile`.
class PoolTimer {
public:
    // Calibrates the TSC against steady_clock, which takes 20 ms.
    explicit PoolTimer(int workers);
    // Times of the batch the pool finished last. The first batches whose last worker started
    // more than 20 ms late also print that worker to stderr.
    [[nodiscard]] PoolTimes sample(const ops::mxcpu::ExpertCpuPool& pool);

private:
    std::vector<ops::mxcpu::WorkerSample> samples_;
    double tsc_per_ns_ = 1.0;
    int late_reports_  = 0;
};

} // namespace ninfer::models::deepseek_v41
