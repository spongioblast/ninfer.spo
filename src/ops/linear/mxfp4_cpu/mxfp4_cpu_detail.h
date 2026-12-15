#pragma once

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace ninfer::ops::mxcpu::detail {

// Over-allocates so the returned pointer is 64-byte aligned without aligned-new.
struct AlignedFloats {
    std::vector<std::byte> storage;
    float* data          = nullptr;
    std::size_t capacity = 0;

    float* ensure(std::size_t count) {
        if (count <= capacity && data != nullptr) { return data; }
        storage.resize(count * sizeof(float) + 64);
        const auto address = reinterpret_cast<std::uintptr_t>(storage.data());
        data               = reinterpret_cast<float*>((address + 63u) & ~std::uintptr_t{63});
        capacity           = count;
        return data;
    }
};

struct AlignedBf16 {
    std::vector<std::byte> storage;
    std::uint16_t* data  = nullptr;
    std::size_t capacity = 0;

    std::uint16_t* ensure(std::size_t count) {
        if (count <= capacity && data != nullptr) { return data; }
        storage.resize(count * sizeof(std::uint16_t) + 64);
        const auto address = reinterpret_cast<std::uintptr_t>(storage.data());
        data     = reinterpret_cast<std::uint16_t*>((address + 63u) & ~std::uintptr_t{63});
        capacity = count;
        return data;
    }
};

inline float bf16_to_f32(std::uint16_t bits) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

inline std::uint16_t f32_to_bf16(float value) noexcept {
    const auto bits              = std::bit_cast<std::uint32_t>(value);
    const std::uint32_t abs_bits = bits & 0x7fffffffu;
    if (abs_bits > 0x7f800000u) { return static_cast<std::uint16_t>((bits >> 16) | 0x0040u); }
    const std::uint32_t lsb = (bits >> 16) & 1u;
    return static_cast<std::uint16_t>((bits + 0x7fffu + lsb) >> 16);
}

inline float e2m1_to_f32(int nibble) noexcept {
    static constexpr float kValues[16] = {0.f,  0.5f,  1.f,  1.5f,  2.f,  3.f,  4.f,  6.f,
                                          -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
    return kValues[nibble & 15];
}

inline float ue8m0_to_f32(std::uint8_t scale) noexcept {
    if (scale == 0) { return std::ldexp(1.f, -127); }
    return std::bit_cast<float>(static_cast<std::uint32_t>(scale) << 23);
}

inline float e4m3_to_f32(std::uint8_t code) noexcept {
    const int sign = code >> 7;
    const int exp  = (code >> 3) & 0xf;
    const int man  = code & 7;
    float magnitude;
    if (exp == 0) {
        magnitude = std::ldexp(static_cast<float>(man), -9);
    } else if (exp == 0xf && man == 7) {
        magnitude = std::numeric_limits<float>::quiet_NaN();
    } else {
        magnitude = std::ldexp(1.f + static_cast<float>(man) * 0.125f, exp - 7);
    }
    return sign ? -magnitude : magnitude;
}

// Round-to-nearest-even E4M3FN. Finite values saturate at +-448; NaN stays NaN.
inline std::uint8_t f32_to_e4m3(float value) noexcept {
    const auto bits              = std::bit_cast<std::uint32_t>(value);
    const std::uint32_t sign     = (bits >> 24) & 0x80u;
    const std::uint32_t abs_bits = bits & 0x7fffffffu;
    if (abs_bits > 0x7f800000u) { return static_cast<std::uint8_t>(sign | 0x7fu); }
    if (abs_bits >= 0x43e00000u) { return static_cast<std::uint8_t>(sign | 0x7eu); }
    const int exp           = static_cast<int>((abs_bits >> 23) & 0xffu);
    const std::uint32_t man = abs_bits & 0x7fffffu;
    if (exp == 0) { return static_cast<std::uint8_t>(sign); }
    if (exp >= 121) {
        int field           = exp - 120;
        int mantissa        = static_cast<int>((man >> 20) & 7u);
        const auto leftover = man & 0xfffffu;
        if (leftover > 0x80000u || (leftover == 0x80000u && (mantissa & 1))) {
            ++mantissa;
            if (mantissa == 8) {
                mantissa = 0;
                ++field;
            }
        }
        if (field > 15 || (field == 15 && mantissa > 6)) {
            return static_cast<std::uint8_t>(sign | 0x7eu);
        }
        return static_cast<std::uint8_t>(sign | (field << 3) | mantissa);
    }
    const int shift                 = 14 - (exp - 127);
    const std::uint32_t significand = (1u << 23) | man;
    std::uint32_t units             = 0;
    if (shift < 32) {
        const std::uint32_t mask = (1u << shift) - 1u;
        const std::uint32_t rest = significand & mask;
        const std::uint32_t half = 1u << (shift - 1);
        units                    = significand >> shift;
        if (rest > half || (rest == half && (units & 1u))) { ++units; }
    }
    if (units >= 8) { return static_cast<std::uint8_t>(sign | 0x08u); }
    return static_cast<std::uint8_t>(sign | units);
}

void expand_e4m3(const std::uint8_t* codes, int k, float* dst);

void act_quant_e4m3_avx512(const std::uint16_t* x_bf16, int k, std::uint8_t* codes, std::uint8_t* scales);

void gemm_scalar(const std::uint8_t* act_q, const std::uint8_t* act_scales,
                 const std::uint8_t* codes, const std::uint8_t* weight_scales, int m, int k, int n0,
                 int n1, float* y, int y_stride);

void gemm_avx2(const std::uint8_t* act_q, const std::uint8_t* act_scales, const std::uint8_t* codes,
               const std::uint8_t* weight_scales, int m, int k, int n0, int n1, float* y,
               int y_stride);

void gemm_avx512(const std::uint8_t* act_q, const std::uint8_t* act_scales,
                 const std::uint8_t* codes, const std::uint8_t* weight_scales, int m, int k, int n0,
                 int n1, float* y, int y_stride);

// `packed` is one matrix from repack_expert_for_cpu: `rows` output rows, K = `k`.
void gemm_repacked(const std::uint8_t* act_q, const std::uint8_t* act_scales,
                   const std::uint8_t* packed, int m, int k, int rows, int n0, int n1, float* y,
                   int y_stride);

// Split the activation once, then score any number of 8-row spans on this thread.
void begin_repacked(const std::uint8_t* act_q, const std::uint8_t* act_scales, int m, int k,
                    int max_rows);
void gemm_repacked_span(const std::uint8_t* packed, int rows, int n0, int n1, float* y,
                        int y_stride);

// Shared, read-only activation. `folded` is m * k floats (even half, then odd half, per row)
// and `scales` is m * (k/32) floats. Workers must not write these.
void prepare_folded(const std::uint8_t* act_q, const std::uint8_t* act_scales, int m, int k,
                    float* folded, float* scales);
void gemm_repacked_prepared(const float* folded, const float* scales, int m, int k,
                            const std::uint8_t* packed, int rows, int n0, int n1, float* y,
                            int y_stride);
void gemm_folded_artifact(const float* folded, const float* scales, int m, int k,
                          const std::uint8_t* codes, const std::uint8_t* weight_scales, int n0,
                          int n1, float* y, int y_stride);

// Measurement switch. The default is the FP32 lane accumulate. Workers only load the flag.
void set_repacked_bf16(bool enabled) noexcept;

void repack_matrix(const std::uint8_t* codes, const std::uint8_t* scales, int rows, int k,
                   std::uint8_t* dst) noexcept;

[[nodiscard]] std::size_t repacked_matrix_bytes(int rows, int k) noexcept;

// False when AMX cannot run; the caller uses AVX-512.
// 32 E4M3 codes times `scale`, rounded to BF16 (AMX tier; needs AVX-512).
void decode_e4m3_block(const std::uint8_t* codes, float scale, std::uint16_t* destination);

bool gemm_amx(const std::uint8_t* act_q, const std::uint8_t* act_scales, const std::uint8_t* codes,
              const std::uint8_t* weight_scales, int m, int k, int n0, int n1, float* y,
              int y_stride);

} // namespace ninfer::ops::mxcpu::detail
