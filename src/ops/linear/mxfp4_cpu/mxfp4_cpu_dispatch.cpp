#include "ops/linear/mxfp4_cpu/mxfp4_cpu.h"

#include "ops/linear/mxfp4_cpu/mxfp4_cpu_detail.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <vector>

namespace ninfer::ops::mxcpu {
namespace {

std::atomic<int> g_ceiling{static_cast<int>(ninfer::CpuKernelTier::Avx512)};

void gemm_chunk(const std::uint8_t* act_q, const std::uint8_t* act_scales,
                const std::uint8_t* codes, const std::uint8_t* weight_scales, int m, int k, int n0,
                int n1, float* y, int y_stride) {
    auto tier = kernel_tier();
    if (tier == ninfer::CpuKernelTier::Amx && m >= 2) {
        if (detail::gemm_amx(act_q, act_scales, codes, weight_scales, m, k, n0, n1, y, y_stride)) {
            return;
        }
        tier = ninfer::CpuKernelTier::Avx512;
    }
    if (tier == ninfer::CpuKernelTier::Avx512 || tier == ninfer::CpuKernelTier::Amx) {
        detail::gemm_avx512(act_q, act_scales, codes, weight_scales, m, k, n0, n1, y, y_stride);
        return;
    }
    if (tier == ninfer::CpuKernelTier::Avx2) {
        detail::gemm_avx2(act_q, act_scales, codes, weight_scales, m, k, n0, n1, y, y_stride);
        return;
    }
    detail::gemm_scalar(act_q, act_scales, codes, weight_scales, m, k, n0, n1, y, y_stride);
}

} // namespace

std::size_t detail::repacked_matrix_bytes(int rows, int k) noexcept {
    return static_cast<std::size_t>(rows / 8) * static_cast<std::size_t>(k / 32) * (128 + 8);
}

void detail::repack_matrix(const std::uint8_t* codes, const std::uint8_t* scales, int rows, int k,
                           std::uint8_t* dst) noexcept {
    const int blocks     = k >> 5;
    const int groups     = rows >> 3;
    const int row_bytes  = k >> 1;
    std::uint8_t* packed = dst;
    std::uint8_t* sw     = dst + static_cast<std::size_t>(groups) * blocks * 128;
    for (int group = 0; group < groups; ++group) {
        for (int block = 0; block < blocks; ++block) {
            for (int lane = 0; lane < 8; ++lane) {
                const int row = group * 8 + lane;
                std::memcpy(packed, codes + static_cast<std::size_t>(row) * row_bytes + block * 16,
                            16);
                packed += 16;
                *sw++ = scales[static_cast<std::size_t>(row) * blocks + block];
            }
        }
    }
}

std::size_t repacked_expert_bytes() noexcept {
    return detail::repacked_matrix_bytes(kExpertInter, kExpertHidden) * 2 +
           detail::repacked_matrix_bytes(kExpertHidden, kExpertInter);
}

void repack_expert_for_cpu(const ExpertWeights& weights, std::uint8_t* dst) noexcept {
    std::uint8_t* cursor = dst;
    auto pack = [&](const std::uint8_t* codes, const std::uint8_t* scales, int rows, int k) {
        detail::repack_matrix(codes, scales, rows, k, cursor);
        cursor += detail::repacked_matrix_bytes(rows, k);
    };
    pack(weights.w1_codes, weights.w1_scales, kExpertInter, kExpertHidden);
    pack(weights.w3_codes, weights.w3_scales, kExpertInter, kExpertHidden);
    pack(weights.w2_codes, weights.w2_scales, kExpertHidden, kExpertInter);
}

std::size_t repacked_expert_half_bytes() noexcept {
    return detail::repacked_matrix_bytes(kExpertInter / 2, kExpertHidden) * 2 +
           detail::repacked_matrix_bytes(kExpertHidden / 2, kExpertInter);
}

void repack_expert_for_cpu(const ExpertWeights& weights, std::uint8_t* node0,
                           std::uint8_t* node1) noexcept {
    auto pack_half = [&](const std::uint8_t* codes, const std::uint8_t* scales, int rows, int k) {
        const int mid           = rows / 2;
        const int row_bytes     = k / 2;
        const int scale_stride  = k / 32;
        const std::size_t bytes = detail::repacked_matrix_bytes(mid, k);
        detail::repack_matrix(codes, scales, mid, k, node0);
        detail::repack_matrix(codes + static_cast<std::size_t>(mid) * row_bytes,
                              scales + static_cast<std::size_t>(mid) * scale_stride, rows - mid, k,
                              node1);
        node0 += bytes;
        node1 += bytes;
    };
    pack_half(weights.w1_codes, weights.w1_scales, kExpertInter, kExpertHidden);
    pack_half(weights.w3_codes, weights.w3_scales, kExpertInter, kExpertHidden);
    pack_half(weights.w2_codes, weights.w2_scales, kExpertHidden, kExpertInter);
}

void set_kernel_tier_ceiling(ninfer::CpuKernelTier tier) noexcept {
    g_ceiling.store(static_cast<int>(tier), std::memory_order_relaxed);
}

ninfer::CpuKernelTier kernel_tier() noexcept {
    const auto best = ninfer::best_cpu_kernel_tier();
    const auto cap  = static_cast<ninfer::CpuKernelTier>(g_ceiling.load(std::memory_order_relaxed));
    return best < cap ? best : cap;
}

void act_quant_e4m3_fast(const std::uint16_t* x_bf16, int k, std::uint8_t* codes, std::uint8_t* scales) {
    const auto tier = kernel_tier();
    if (tier == ninfer::CpuKernelTier::Avx512 || tier == ninfer::CpuKernelTier::Amx) {
        detail::act_quant_e4m3_avx512(x_bf16, k, codes, scales);
        return;
    }
    act_quant_e4m3(x_bf16, k, codes, scales);
}

void mxfp4_gemm(const std::uint8_t* act_codes, const std::uint8_t* act_scales,
                const std::uint8_t* weight_codes, const std::uint8_t* weight_scales, int m, int k,
                int n0, int n1, float* y, int y_stride) {
    if (m <= 0 || k <= 0 || n0 >= n1) { return; }
    const int act_scale_stride = k >> 5;
    for (int row = 0; row < m; row += kExpertMaxRows) {
        const int rows = std::min(kExpertMaxRows, m - row);
        gemm_chunk(act_codes + static_cast<std::size_t>(row) * k,
                   act_scales + static_cast<std::size_t>(row) * act_scale_stride, weight_codes,
                   weight_scales, rows, k, n0, n1, y + static_cast<std::size_t>(row) * y_stride,
                   y_stride);
    }
}

void expert_ffn(const std::uint16_t* x_bf16, const float* route_weight,
                const ExpertWeights& weights, int m, float* y) {
    if (m <= 0) { return; }
    const bool packed =
        weights.cpu_packed != nullptr && kernel_tier() == ninfer::CpuKernelTier::Avx512;
    const std::size_t up_bytes    = detail::repacked_matrix_bytes(kExpertInter, kExpertHidden);
    const std::uint8_t* packed_w1 = weights.cpu_packed;
    const std::uint8_t* packed_w3 = packed ? packed_w1 + up_bytes : nullptr;
    const std::uint8_t* packed_w2 = packed ? packed_w3 + up_bytes : nullptr;
    for (int base = 0; base < m; base += kExpertMaxRows) {
        const int rows = std::min(kExpertMaxRows, m - base);
        std::vector<std::uint8_t> act(static_cast<std::size_t>(rows) * kExpertHidden);
        std::vector<std::uint8_t> act_scales(static_cast<std::size_t>(rows) * (kExpertHidden / 32));
        std::vector<float> gate(static_cast<std::size_t>(rows) * kExpertInter);
        std::vector<float> up(static_cast<std::size_t>(rows) * kExpertInter);
        std::vector<std::uint16_t> hidden(static_cast<std::size_t>(rows) * kExpertInter);
        std::vector<std::uint8_t> hidden_q(static_cast<std::size_t>(rows) * kExpertInter);
        std::vector<std::uint8_t> hidden_s(static_cast<std::size_t>(rows) * (kExpertInter / 32));
        std::vector<float> projected(static_cast<std::size_t>(rows) * kExpertHidden);
        for (int row = 0; row < rows; ++row) {
            act_quant_e4m3(
                x_bf16 + static_cast<std::size_t>(base + row) * kExpertHidden, kExpertHidden,
                act.data() + static_cast<std::size_t>(row) * kExpertHidden,
                act_scales.data() + static_cast<std::size_t>(row) * (kExpertHidden / 32));
        }
        if (packed) {
            detail::gemm_repacked(act.data(), act_scales.data(), packed_w1, rows, kExpertHidden,
                                  kExpertInter, 0, kExpertInter, gate.data(), kExpertInter);
            detail::gemm_repacked(act.data(), act_scales.data(), packed_w3, rows, kExpertHidden,
                                  kExpertInter, 0, kExpertInter, up.data(), kExpertInter);
        } else {
            mxfp4_gemm(act.data(), act_scales.data(), weights.w1_codes, weights.w1_scales, rows,
                       kExpertHidden, 0, kExpertInter, gate.data(), kExpertInter);
            mxfp4_gemm(act.data(), act_scales.data(), weights.w3_codes, weights.w3_scales, rows,
                       kExpertHidden, 0, kExpertInter, up.data(), kExpertInter);
        }
        for (int row = 0; row < rows; ++row) {
            const float route = route_weight[base + row];
            for (int lane = 0; lane < kExpertInter; ++lane) {
                const std::size_t index = static_cast<std::size_t>(row) * kExpertInter + lane;
                float g                 = detail::bf16_to_f32(detail::f32_to_bf16(gate[index]));
                float u                 = detail::bf16_to_f32(detail::f32_to_bf16(up[index]));
                if (u > 10.f) {
                    u = 10.f;
                } else if (u < -10.f) {
                    u = -10.f;
                }
                if (g > 10.f) { g = 10.f; }
                const float silu = g / (1.f + std::exp(-g));
                hidden[index]    = detail::f32_to_bf16(route * silu * u);
            }
            act_quant_e4m3(hidden.data() + static_cast<std::size_t>(row) * kExpertInter,
                           kExpertInter,
                           hidden_q.data() + static_cast<std::size_t>(row) * kExpertInter,
                           hidden_s.data() + static_cast<std::size_t>(row) * (kExpertInter / 32));
        }
        if (packed) {
            detail::gemm_repacked(hidden_q.data(), hidden_s.data(), packed_w2, rows, kExpertInter,
                                  kExpertHidden, 0, kExpertHidden, projected.data(), kExpertHidden);
        } else {
            mxfp4_gemm(hidden_q.data(), hidden_s.data(), weights.w2_codes, weights.w2_scales, rows,
                       kExpertInter, 0, kExpertHidden, projected.data(), kExpertHidden);
        }
        for (int row = 0; row < rows; ++row) {
            float* dst       = y + static_cast<std::size_t>(base + row) * kExpertHidden;
            const float* src = projected.data() + static_cast<std::size_t>(row) * kExpertHidden;
            for (int lane = 0; lane < kExpertHidden; ++lane) {
                dst[lane] += detail::bf16_to_f32(detail::f32_to_bf16(src[lane]));
            }
        }
    }
}

} // namespace ninfer::ops::mxcpu
