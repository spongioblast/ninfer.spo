#include "models/deepseek_v41/execution/cold_slab.h"

#include "artifact/reader.h"
#include "core/device.h"
#include "ops/linear/mxfp4_cpu/mxfp4_cpu.h"

#include <cuda_runtime.h>

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer::models::deepseek_v41 {

PoolTimer::PoolTimer(int workers) : samples_(static_cast<std::size_t>(std::max(workers, 1))) {
    const auto wall0 = std::chrono::steady_clock::now();
    _mm_lfence();
    const std::uint64_t tick0 = __rdtsc();
    while (std::chrono::steady_clock::now() - wall0 < std::chrono::milliseconds(20)) {}
    _mm_lfence();
    const std::uint64_t tick1 = __rdtsc();
    const auto wall_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - wall0).count();
    tsc_per_ns_ = static_cast<double>(tick1 - tick0) / static_cast<double>(std::max<long long>(wall_ns, 1));
}

PoolTimes PoolTimer::sample(const ops::mxcpu::ExpertCpuPool& pool) {
    const int count = pool.copy_worker_samples(samples_.data(), static_cast<int>(samples_.size()));
    PoolTimes times;
    if (count <= 0) { return times; }
    std::uint64_t busy_sum = 0;
    int latest = 0;
    for (int i = 0; i < count; ++i) {
        const ops::mxcpu::WorkerSample& s = samples_[static_cast<std::size_t>(i)];
        times.busy_max = std::max(times.busy_max, s.busy_tsc);
        times.barrier_max = std::max(times.barrier_max, s.barrier_tsc);
        if (s.start_tsc > times.start_max) { latest = i; }
        times.start_max = std::max(times.start_max, s.start_tsc);
        times.finish_max = std::max(times.finish_max, s.finish_tsc);
        busy_sum += s.busy_tsc;
        for (int edge = 0; edge < 6; ++edge) {
            const std::uint64_t at = s.mark_tsc[edge];
            if (at == 0) { continue; }
            times.mark_max[edge] = std::max(times.mark_max[edge], at);
            times.mark_min[edge] = times.mark_min[edge] == 0 ? at : std::min(times.mark_min[edge], at);
        }
    }
    times.busy_mean = busy_sum / static_cast<std::uint64_t>(count);
    const auto ns = [this](std::uint64_t ticks) {
        return static_cast<std::uint64_t>(static_cast<double>(ticks) / tsc_per_ns_);
    };
    if (ns(times.start_max) > 20'000'000 && late_reports_ < 24) {
        ++late_reports_;
        int late[2] = {0, 0};
        for (int i = 0; i < count; ++i) {
            const ops::mxcpu::WorkerSample& s = samples_[static_cast<std::size_t>(i)];
            if (ns(s.start_tsc) > 5'000'000) { ++late[s.node == 0 ? 0 : 1]; }
        }
        const ops::mxcpu::WorkerSample& s = samples_[static_cast<std::size_t>(latest)];
        std::fprintf(stderr,
                     "ds41 pool: worker %d (node %d) started %.1f ms late, longest spin gap %.1f ms, parked %d; "
                     "workers over 5 ms late: node 0 %d, node 1 %d\n",
                     latest, s.node, static_cast<double>(ns(s.start_tsc)) / 1e6,
                     static_cast<double>(ns(s.spin_gap_tsc)) / 1e6, s.parked ? 1 : 0, late[0], late[1]);
    }
    times.busy_max = ns(times.busy_max);
    times.busy_mean = ns(times.busy_mean);
    times.barrier_max = ns(times.barrier_max);
    times.start_max = ns(times.start_max);
    times.finish_max = ns(times.finish_max);
    for (int edge = 0; edge < 6; ++edge) {
        times.mark_min[edge] = ns(times.mark_min[edge]);
        times.mark_max[edge] = ns(times.mark_max[edge]);
    }
    return times;
}

namespace {

void require(bool ok, const char* message) {
    if (!ok) { throw std::invalid_argument(message); }
}

std::uint16_t f32_to_bf16(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t lsb = (bits >> 16) & 1u;
    return static_cast<std::uint16_t>((bits + 0x7fffu + lsb) >> 16);
}

float bf16_to_f32(std::uint16_t bits) {
    const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16;
    float value = 0.f;
    std::memcpy(&value, &wide, sizeof(value));
    return value;
}

} // namespace

MatrixSplit split_of(const BankRef& bank) {
    MatrixSplit split;
    split.rows       = bank.rows;
    split.low        = bank.rows / 2;
    split.row_codes  = static_cast<std::uint64_t>(bank.cols) / 2u;
    split.row_scales = static_cast<std::uint64_t>(bank.cols) / 32u;
    split.scale_off  = bank.scale_off;
    if (bank.stride == 0) { return split; }
    require(bank.rows >= 2 && bank.cols % 32 == 0, "cold expert matrix cannot be split by rows");
    require(bank.scale_off >= static_cast<std::uint64_t>(bank.rows) * split.row_codes &&
                bank.scale_off + static_cast<std::uint64_t>(bank.rows) * split.row_scales <= bank.stride,
            "cold expert slab is not codes then scales");
    return split;
}

void load_slab(artifact::Reader* source, const BankRef& bank, int expert, std::uint8_t* dst, std::uint64_t bytes,
               bool device_dst, std::uint8_t* stage) {
    if (bytes == 0 || dst == nullptr) { return; }
    if (bank.base != nullptr) {
        CUDA_CHECK(cudaMemcpy(dst, bank.slab(expert), static_cast<std::size_t>(bytes),
                              device_dst ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost));
        return;
    }
    require(source != nullptr && bank.streamed, "deferred expert has no artifact");
    const std::uint64_t offset = bank.file_offset + static_cast<std::uint64_t>(expert) * bank.stride;
    auto* raw = device_dst ? stage : dst;
    require(raw != nullptr && (!device_dst || bytes <= kStageBytes), "expert slab exceeds the staging buffer");
    source->read_range(offset, bytes,
                       std::span<std::byte>(reinterpret_cast<std::byte*>(raw), static_cast<std::size_t>(bytes)), 1,
                       false);
    if (device_dst) {
        CUDA_CHECK(cudaMemcpy(dst, stage, static_cast<std::size_t>(bytes), cudaMemcpyHostToDevice));
    }
}

// The four pieces follow the slab in file order, so HDD reads stay sequential.
void load_cold(artifact::Reader* source, const BankRef& bank, int expert, const MatrixSplit& split, std::uint8_t* lo,
               std::uint8_t* hi) {
    if (bank.stride == 0 || lo == nullptr || hi == nullptr) { return; }
    split.pieces(lo, hi, [&](std::uint64_t offset, std::uint8_t* half, std::uint64_t bytes) {
        if (bytes == 0) { return; }
        if (bank.base != nullptr) {
            CUDA_CHECK(cudaMemcpy(half, bank.slab(expert) + offset, static_cast<std::size_t>(bytes),
                                  cudaMemcpyDeviceToHost));
            return;
        }
        require(source != nullptr && bank.streamed, "deferred expert has no artifact");
        source->read_range(bank.file_offset + static_cast<std::uint64_t>(expert) * bank.stride + offset, bytes,
                           std::span<std::byte>(reinterpret_cast<std::byte*>(half), static_cast<std::size_t>(bytes)),
                           1, false);
    });
}

void cpu_ffn(const std::uint16_t* x, const float* route, int m, int hidden, int inter, const std::uint8_t* w1,
             const std::uint8_t* s1, const std::uint8_t* w3, const std::uint8_t* s3, const std::uint8_t* w2,
             const std::uint8_t* s2, float* y) {
    for (int base = 0; base < m; base += ops::mxcpu::kExpertMaxRows) {
        const int rows = std::min(ops::mxcpu::kExpertMaxRows, m - base);
        std::vector<std::uint8_t> aq(static_cast<std::size_t>(rows) * hidden);
        std::vector<std::uint8_t> as(static_cast<std::size_t>(rows) * (hidden / 32));
        for (int row = 0; row < rows; ++row) {
            ops::mxcpu::act_quant_e4m3(x + static_cast<std::size_t>(base + row) * hidden, hidden,
                                      aq.data() + static_cast<std::size_t>(row) * hidden,
                                      as.data() + static_cast<std::size_t>(row) * (hidden / 32));
        }
        std::vector<float> gate(static_cast<std::size_t>(rows) * inter);
        std::vector<float> up(gate.size());
        ops::mxcpu::mxfp4_gemm(aq.data(), as.data(), w1, s1, rows, hidden, 0, inter, gate.data(), inter);
        ops::mxcpu::mxfp4_gemm(aq.data(), as.data(), w3, s3, rows, hidden, 0, inter, up.data(), inter);
        std::vector<std::uint16_t> hidden_bf(gate.size());
        for (int row = 0; row < rows; ++row) {
            const float scale = route[base + row];
            for (int lane = 0; lane < inter; ++lane) {
                const std::size_t at = static_cast<std::size_t>(row) * inter + lane;
                float g = bf16_to_f32(f32_to_bf16(gate[at]));
                float u = bf16_to_f32(f32_to_bf16(up[at]));
                u = std::min(std::max(u, -10.f), 10.f);
                g = std::min(g, 10.f);
                const float silu = g / (1.f + std::exp(-g));
                hidden_bf[at] = f32_to_bf16(silu * u * scale);
            }
        }
        std::vector<std::uint8_t> hq(static_cast<std::size_t>(rows) * inter);
        std::vector<std::uint8_t> hs(static_cast<std::size_t>(rows) * (inter / 32));
        for (int row = 0; row < rows; ++row) {
            ops::mxcpu::act_quant_e4m3(hidden_bf.data() + static_cast<std::size_t>(row) * inter, inter,
                                      hq.data() + static_cast<std::size_t>(row) * inter,
                                      hs.data() + static_cast<std::size_t>(row) * (inter / 32));
        }
        std::vector<float> projected(static_cast<std::size_t>(rows) * hidden);
        ops::mxcpu::mxfp4_gemm(hq.data(), hs.data(), w2, s2, rows, inter, 0, hidden, projected.data(), hidden);
        for (int row = 0; row < rows; ++row) {
            float* dst = y + static_cast<std::size_t>(base + row) * hidden;
            const float* src = projected.data() + static_cast<std::size_t>(row) * hidden;
            for (int lane = 0; lane < hidden; ++lane) { dst[lane] += bf16_to_f32(f32_to_bf16(src[lane])); }
        }
    }
}

} // namespace ninfer::models::deepseek_v41
