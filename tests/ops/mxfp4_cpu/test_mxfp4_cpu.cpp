#include "core/cpu_isa.h"
#include "core/numa_alloc.h"
#include "ops/linear/mxfp4_cpu/mxfp4_cpu.h"
#include "ops/linear/mxfp4_cpu/mxfp4_cpu_detail.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

int g_failures = 0;

void fail(const char* message) {
    std::fprintf(stderr, "FAIL %s\n", message);
    ++g_failures;
}

float bf16_to_f32(std::uint16_t bits) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

std::uint16_t f32_to_bf16(float value) {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<std::uint16_t>((bits >> 16) | 0x0040u);
    }
    const std::uint32_t lsb = (bits >> 16) & 1u;
    return static_cast<std::uint16_t>((bits + 0x7fffu + lsb) >> 16);
}

float e4m3_mag(int code) {
    const int exp = (code >> 3) & 0xf;
    const int man = code & 7;
    if (exp == 0) { return std::ldexp(static_cast<float>(man), -9); }
    if (exp == 0xf && man == 7) { return std::numeric_limits<float>::quiet_NaN(); }
    return std::ldexp(1.f + static_cast<float>(man) * 0.125f, exp - 7);
}

std::uint8_t brute_e4m3(float value) {
    if (std::isnan(value)) { return (std::signbit(value) ? 0xffu : 0x7fu); }
    if (value > 448.f) { value = 448.f; }
    if (value < -448.f) { value = -448.f; }
    const auto bits         = std::bit_cast<std::uint32_t>(value);
    const std::uint8_t sign = static_cast<std::uint8_t>((bits >> 24) & 0x80u);
    const float magnitude   = std::fabs(value);
    int best                = 0;
    float best_gap          = magnitude;
    bool best_even          = true;
    for (int code = 1; code < 0x7f; ++code) {
        const float gap = std::fabs(magnitude - e4m3_mag(code));
        const bool even = (code & 1) == 0;
        if (gap < best_gap || (gap == best_gap && even && !best_even)) {
            best      = code;
            best_gap  = gap;
            best_even = even;
        }
    }
    return static_cast<std::uint8_t>(sign | best);
}

void reference_act(const std::uint16_t* x, int k, std::uint8_t* codes, std::uint8_t* scales) {
    constexpr float kInv = 1.0f / 448.0f;
    for (int block = 0; block < k / 32; ++block) {
        float amax = 0.f;
        for (int lane = 0; lane < 32; ++lane) {
            amax = std::max(amax, std::fabs(bf16_to_f32(x[block * 32 + lane])));
        }
        amax               = std::max(amax, 1e-4f);
        const float scaled = amax * kInv;
        const auto bits    = std::bit_cast<std::uint32_t>(scaled);
        const int power = static_cast<int>((bits >> 23) & 0xffu) - 127 + ((bits & 0x7fffffu) != 0);
        scales[block]   = static_cast<std::uint8_t>(power + 127);
        for (int lane = 0; lane < 32; ++lane) {
            float value = std::ldexp(bf16_to_f32(x[block * 32 + lane]), -power);
            if (value > 448.f) {
                value = 448.f;
            } else if (value < -448.f) {
                value = -448.f;
            }
            codes[block * 32 + lane] = brute_e4m3(value);
        }
    }
}

float e2m1(int nibble) {
    static const float kValues[16] = {0.f, 0.5f,  1.f,  1.5f,  2.f,  3.f,  4.f,  6.f,
                                      0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
    return kValues[nibble & 15];
}

float ue8m0(std::uint8_t scale) {
    if (scale == 0) { return std::ldexp(1.f, -127); }
    return std::bit_cast<float>(static_cast<std::uint32_t>(scale) << 23);
}

double ue8m0_double(std::uint8_t scale) {
    if (scale == 0) { return std::ldexp(1.0, -127); }
    return std::ldexp(1.0, static_cast<int>(scale) - 127);
}

const double* e4m3_table() {
    static double table[256];
    static const bool ready = [] {
        for (int code = 0; code < 256; ++code) {
            const float magnitude = e4m3_mag(code & 0x7f);
            table[code] =
                (code & 0x80) ? -static_cast<double>(magnitude) : static_cast<double>(magnitude);
        }
        return true;
    }();
    (void)ready;
    return table;
}

// y_ref in double, plus sum |a * w * sa * sw| for the absolute error bound.
void reference_bound(const std::uint8_t* act, const std::uint8_t* act_scales,
                     const std::uint8_t* codes, const std::uint8_t* weight_scales, int m, int k,
                     int n, std::vector<double>& value, std::vector<double>& abs_sum) {
    value.assign(static_cast<std::size_t>(m) * n, 0.0);
    abs_sum.assign(static_cast<std::size_t>(m) * n, 0.0);
    const double* quant = e4m3_table();
    const int blocks    = k >> 5;
    double weight[16];
    for (int nibble = 0; nibble < 16; ++nibble) { weight[nibble] = e2m1(nibble); }
    for (int col = 0; col < n; ++col) {
        const std::uint8_t* packed = codes + static_cast<std::size_t>(col) * (k >> 1);
        const std::uint8_t* sw     = weight_scales + static_cast<std::size_t>(col) * blocks;
        for (int row = 0; row < m; ++row) {
            double acc                     = 0.0;
            double terms                   = 0.0;
            const std::uint8_t* activation = act + static_cast<std::size_t>(row) * k;
            const std::uint8_t* as         = act_scales + static_cast<std::size_t>(row) * blocks;
            for (int block = 0; block < blocks; ++block) {
                const double scale        = ue8m0_double(as[block]) * ue8m0_double(sw[block]);
                const std::uint8_t* bytes = packed + block * 16;
                const std::uint8_t* aq    = activation + block * 32;
                for (int pair = 0; pair < 16; ++pair) {
                    const double even = quant[aq[pair * 2]] * weight[bytes[pair] & 15] * scale;
                    const double odd  = quant[aq[pair * 2 + 1]] * weight[bytes[pair] >> 4] * scale;
                    acc += even + odd;
                    terms += std::fabs(even) + std::fabs(odd);
                }
            }
            value[static_cast<std::size_t>(row) * n + col]   = acc;
            abs_sum[static_cast<std::size_t>(row) * n + col] = terms;
        }
    }
}

bool within_bound(float got, double ref, double terms) {
    return std::fabs(static_cast<double>(got) - ref) <= 1e-5 * terms + 1e-30;
}

std::uint32_t mix(std::uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

bool near(float got, float ref) {
    const float gap   = std::fabs(got - ref);
    const float scale = std::max(std::fabs(ref), 1e-6f);
    return gap <= 1e-5f * scale;
}

int bf16_distance(float a, float b) {
    const int left         = static_cast<int>(std::bit_cast<std::uint32_t>(a) >> 16);
    const int right        = static_cast<int>(std::bit_cast<std::uint32_t>(b) >> 16);
    const int left_signed  = (left & 0x8000) ? -(left & 0x7fff) : (left & 0x7fff);
    const int right_signed = (right & 0x8000) ? -(right & 0x7fff) : (right & 0x7fff);
    return std::abs(left_signed - right_signed);
}

void check_act_row(const std::uint16_t* row, int k, const char* name) {
    std::vector<std::uint8_t> got_q(static_cast<std::size_t>(k)),
        ref_q(static_cast<std::size_t>(k));
    std::vector<std::uint8_t> got_s(static_cast<std::size_t>(k / 32)), ref_s(got_s.size());
    ninfer::ops::mxcpu::act_quant_e4m3(row, k, got_q.data(), got_s.data());
    reference_act(row, k, ref_q.data(), ref_s.data());
    if (got_q != ref_q || got_s != ref_s) { fail(name); }
    std::fill(got_q.begin(), got_q.end(), std::uint8_t{0xcc});
    std::fill(got_s.begin(), got_s.end(), std::uint8_t{0xcc});
    ninfer::ops::mxcpu::act_quant_e4m3_fast(row, k, got_q.data(), got_s.data());
    if (got_q != ref_q || got_s != ref_s) { fail(name); }
}

// The AMX activation decode must equal e4m3_to_f32(code) * scale rounded to BF16, NaN included.
void test_e4m3_decode() {
    if (!ninfer::cpu_isa().amx_bf16) { return; }
    std::uint8_t codes[256];
    for (int code = 0; code < 256; ++code) { codes[code] = static_cast<std::uint8_t>(code); }
    for (int scale_bits : {0, 1, 20, 117, 127, 137, 230, 254}) {
        const float scale = ninfer::ops::mxcpu::detail::ue8m0_to_f32(static_cast<std::uint8_t>(scale_bits));
        std::uint16_t got[256];
        for (int block = 0; block < 8; ++block) {
            ninfer::ops::mxcpu::detail::decode_e4m3_block(codes + block * 32, scale, got + block * 32);
        }
        for (int code = 0; code < 256; ++code) {
            const float value = ninfer::ops::mxcpu::detail::e4m3_to_f32(static_cast<std::uint8_t>(code)) * scale;
            const bool both_nan = std::isnan(value) && (got[code] & 0x7fff) > 0x7f80;
            if (!both_nan && got[code] != f32_to_bf16(value)) {
                std::fprintf(stderr, "FAIL e4m3 decode code 0x%02x scale %d: 0x%04x vs 0x%04x\n", code,
                             scale_bits, got[code], f32_to_bf16(value));
                ++g_failures;
                return;
            }
        }
    }
}

void test_act_quant() {
    constexpr int k = 64;
    std::vector<std::uint16_t> row(k, 0);
    check_act_row(row.data(), k, "act zeros");
    for (int lane = 0; lane < k; ++lane) { row[static_cast<std::size_t>(lane)] = 0x8000; }
    check_act_row(row.data(), k, "act negative zero");
    for (int lane = 0; lane < 32; ++lane) { row[static_cast<std::size_t>(lane)] = 0x0001; }
    for (int lane = 32; lane < 64; ++lane) { row[static_cast<std::size_t>(lane)] = 0x807f; }
    check_act_row(row.data(), k, "act subnormals");
    const float edges[] = {1e-4f, 1e-3f,  0.5f, 1.f,  1.5f,  448.f,         -448.f,      224.f,
                           449.f, -0.25f, 7.f,  12.f, 100.f, 1.75f * 256.f, 3.5f * 128.f};
    for (float edge : edges) {
        std::fill(row.begin(), row.end(), f32_to_bf16(edge * 0.25f));
        row[0]  = f32_to_bf16(edge);
        row[17] = f32_to_bf16(-edge);
        row[40] = f32_to_bf16(edge * 0.5f);
        check_act_row(row.data(), k, "act edge");
    }
    for (int group = 0; group < 65536; group += 32) {
        for (int lane = 0; lane < 32; ++lane) {
            auto finite = [](unsigned bits) { return (bits & 0x7f80u) == 0x7f80u ? 0u : bits; };
            row[static_cast<std::size_t>(lane)] =
                static_cast<std::uint16_t>(finite(static_cast<unsigned>(group + lane)));
            row[static_cast<std::size_t>(32 + lane)] =
                static_cast<std::uint16_t>(finite(0xffffu - static_cast<unsigned>(group + lane)));
        }
        check_act_row(row.data(), k, "act bf16 sweep");
        if (g_failures > 8) { return; }
    }
}

struct Matrix {
    int rows = 0;
    int k    = 0;
    std::vector<std::uint8_t> codes;
    std::vector<std::uint8_t> scales;
};

Matrix make_matrix(int rows, int k, std::uint32_t seed) {
    Matrix matrix;
    matrix.rows = rows;
    matrix.k    = k;
    matrix.codes.resize(static_cast<std::size_t>(rows) * (k / 2));
    matrix.scales.resize(static_cast<std::size_t>(rows) * (k / 32));
    for (std::uint8_t& byte : matrix.codes) { byte = static_cast<std::uint8_t>(mix(seed) & 0xffu); }
    for (std::uint8_t& byte : matrix.scales) {
        byte = static_cast<std::uint8_t>(120 + (mix(seed) % 15));
    }
    return matrix;
}

void test_gemm_case(const Matrix& matrix, const std::vector<std::uint8_t>& act,
                    const std::vector<std::uint8_t>& act_scales, int m, const char* name) {
    const int n = matrix.rows;
    std::vector<double> reference;
    std::vector<double> terms;
    reference_bound(act.data(), act_scales.data(), matrix.codes.data(), matrix.scales.data(), m,
                    matrix.k, n, reference, terms);
    const bool tiny                     = static_cast<std::int64_t>(n) * matrix.k <= 64 * 256;
    const ninfer::CpuKernelTier best    = ninfer::best_cpu_kernel_tier();
    const ninfer::CpuKernelTier tiers[] = {
        ninfer::CpuKernelTier::Scalar, ninfer::CpuKernelTier::Avx2, ninfer::CpuKernelTier::Avx512,
        ninfer::CpuKernelTier::Amx};
    for (ninfer::CpuKernelTier tier : tiers) {
        if (tier != ninfer::CpuKernelTier::Scalar && best < tier) { continue; }
        if (tier == ninfer::CpuKernelTier::Amx && m < 2) { continue; }
        ninfer::ops::mxcpu::set_kernel_tier_ceiling(tier);
        std::vector<float> got(reference.size(), 42.f);
        ninfer::ops::mxcpu::mxfp4_gemm(act.data(), act_scales.data(), matrix.codes.data(),
                                       matrix.scales.data(), m, matrix.k, 0, n, got.data(), n);
        for (std::size_t index = 0; index < got.size(); ++index) {
            if (!within_bound(got[index], reference[index], terms[index])) {
                const double gap = std::fabs(static_cast<double>(got[index]) - reference[index]);
                std::fprintf(stderr, "FAIL %s tier %s m=%d gap %g bound %g\n", name,
                             ninfer::cpu_kernel_tier_name(tier), m, gap,
                             1e-5 * terms[index] + 1e-30);
                ++g_failures;
                break;
            }
        }
        if (tier == ninfer::CpuKernelTier::Scalar && tiny && g_failures < 12) {
            const int mid = n / 2;
            std::vector<float> left(static_cast<std::size_t>(m) * mid);
            std::vector<float> right(static_cast<std::size_t>(m) * (n - mid));
            ninfer::ops::mxcpu::mxfp4_gemm(act.data(), act_scales.data(), matrix.codes.data(),
                                           matrix.scales.data(), m, matrix.k, 0, mid, left.data(),
                                           mid);
            ninfer::ops::mxcpu::mxfp4_gemm(act.data(), act_scales.data(), matrix.codes.data(),
                                           matrix.scales.data(), m, matrix.k, mid, n, right.data(),
                                           n - mid);
            for (int row = 0; row < m && g_failures < 12; ++row) {
                if (std::memcmp(left.data() + static_cast<std::size_t>(row) * mid,
                                got.data() + static_cast<std::size_t>(row) * n,
                                static_cast<std::size_t>(mid) * sizeof(float)) != 0 ||
                    std::memcmp(right.data() + static_cast<std::size_t>(row) * (n - mid),
                                got.data() + static_cast<std::size_t>(row) * n + mid,
                                static_cast<std::size_t>(n - mid) * sizeof(float)) != 0) {
                    fail("gemm row split");
                    break;
                }
            }
        }
    }
    ninfer::ops::mxcpu::set_kernel_tier_ceiling(ninfer::CpuKernelTier::Amx);
}

void test_gemm() {
    const int shapes[][2] = {{64, 128}, {2304, 5120}, {5120, 2304}};
    for (const auto& shape : shapes) {
        Matrix matrix = make_matrix(shape[0], shape[1], 0x41f00d00u + shape[0]);
        for (int m = 1; m <= 8; ++m) {
            if (shape[0] < 200 && m > 3) { continue; }
            std::vector<std::uint16_t> x(static_cast<std::size_t>(m) * shape[1]);
            std::uint32_t seed = 0x51f00000u + static_cast<std::uint32_t>(m * 17 + shape[1]);
            for (std::uint16_t& lane : x) {
                const float value = (static_cast<int>(mix(seed) % 2000) - 1000) / 400.f;
                lane              = f32_to_bf16(value);
            }
            std::vector<std::uint8_t> act(x.size()),
                scales(static_cast<std::size_t>(m) * (shape[1] / 32));
            for (int row = 0; row < m; ++row) {
                ninfer::ops::mxcpu::act_quant_e4m3(
                    x.data() + static_cast<std::size_t>(row) * shape[1], shape[1],
                    act.data() + static_cast<std::size_t>(row) * shape[1],
                    scales.data() + static_cast<std::size_t>(row) * (shape[1] / 32));
            }
            char label[64];
            std::snprintf(label, sizeof(label), "gemm %dx%d", shape[0], shape[1]);
            test_gemm_case(matrix, act, scales, m, label);
            if (g_failures > 12) { return; }
        }
    }
}

ninfer::ops::mxcpu::ExpertWeights view_expert(std::byte* base) {
    constexpr int kHidden        = ninfer::ops::mxcpu::kExpertHidden;
    constexpr int kInter         = ninfer::ops::mxcpu::kExpertInter;
    const std::size_t up_codes   = static_cast<std::size_t>(kInter) * (kHidden / 2);
    const std::size_t up_scales  = static_cast<std::size_t>(kInter) * (kHidden / 32);
    const std::size_t down_codes = static_cast<std::size_t>(kHidden) * (kInter / 2);
    auto* bytes                  = reinterpret_cast<std::uint8_t*>(base);
    ninfer::ops::mxcpu::ExpertWeights weights;
    weights.w1_codes  = bytes;
    weights.w1_scales = bytes + up_codes;
    bytes += up_codes + up_scales;
    weights.w3_codes  = bytes;
    weights.w3_scales = bytes + up_codes;
    bytes += up_codes + up_scales;
    weights.w2_codes  = bytes;
    weights.w2_scales = bytes + down_codes;
    return weights;
}

constexpr std::size_t expert_bytes() {
    constexpr int kHidden  = ninfer::ops::mxcpu::kExpertHidden;
    constexpr int kInter   = ninfer::ops::mxcpu::kExpertInter;
    const std::size_t up   = static_cast<std::size_t>(kInter) * (kHidden / 2 + kHidden / 32);
    const std::size_t down = static_cast<std::size_t>(kHidden) * (kInter / 2 + kInter / 32);
    return up * 2 + down;
}

void fill_expert(std::byte* base, std::uint32_t seed) {
    auto* bytes = reinterpret_cast<std::uint8_t*>(base);
    for (std::size_t index = 0; index < expert_bytes(); ++index) {
        bytes[index] = static_cast<std::uint8_t>(mix(seed) & 0xffu);
    }
    auto weights = view_expert(base);
    const int up_scales =
        ninfer::ops::mxcpu::kExpertInter * (ninfer::ops::mxcpu::kExpertHidden / 32);
    const int down_scales =
        ninfer::ops::mxcpu::kExpertHidden * (ninfer::ops::mxcpu::kExpertInter / 32);
    for (int index = 0; index < up_scales; ++index) {
        const_cast<std::uint8_t*>(weights.w1_scales)[index] =
            static_cast<std::uint8_t>(122 + (index & 7));
        const_cast<std::uint8_t*>(weights.w3_scales)[index] =
            static_cast<std::uint8_t>(124 + (index & 3));
    }
    for (int index = 0; index < down_scales; ++index) {
        const_cast<std::uint8_t*>(weights.w2_scales)[index] =
            static_cast<std::uint8_t>(123 + (index & 5));
    }
}

void test_packed_gemm() {
    if (ninfer::best_cpu_kernel_tier() < ninfer::CpuKernelTier::Avx512) { return; }
    ninfer::ops::mxcpu::set_kernel_tier_ceiling(ninfer::CpuKernelTier::Avx512);
    const Matrix matrix = make_matrix(64, 128, 0x0c0ffeeu);
    std::vector<std::uint8_t> packed(ninfer::ops::mxcpu::detail::repacked_matrix_bytes(64, 128));
    ninfer::ops::mxcpu::detail::repack_matrix(matrix.codes.data(), matrix.scales.data(), 64, 128,
                                              packed.data());
    for (int m : {1, 2, 6, 8}) {
        std::vector<std::uint8_t> act(static_cast<std::size_t>(m) * 128);
        std::vector<std::uint8_t> scales(static_cast<std::size_t>(m) * 4);
        std::uint32_t seed = 0x51f00000u + static_cast<std::uint32_t>(m);
        for (std::uint8_t& byte : act) { byte = static_cast<std::uint8_t>(mix(seed) & 0x7eu); }
        for (std::uint8_t& byte : scales) {
            byte = static_cast<std::uint8_t>(120 + (mix(seed) % 10));
        }
        std::vector<double> reference;
        std::vector<double> terms;
        reference_bound(act.data(), scales.data(), matrix.codes.data(), matrix.scales.data(), m,
                        128, 64, reference, terms);
        std::vector<float> got(reference.size(), 42.f);
        ninfer::ops::mxcpu::detail::gemm_repacked(act.data(), scales.data(), packed.data(), m, 128,
                                                  64, 0, 64, got.data(), 64);
        for (std::size_t index = 0; index < got.size(); ++index) {
            if (!within_bound(got[index], reference[index], terms[index])) {
                std::fprintf(stderr, "FAIL packed gemm m=%d gap %g\n", m,
                             std::fabs(static_cast<double>(got[index]) - reference[index]));
                ++g_failures;
                break;
            }
        }
        std::vector<float> slice(static_cast<std::size_t>(m) * 32, 42.f);
        ninfer::ops::mxcpu::detail::gemm_repacked(act.data(), scales.data(), packed.data(), m, 128,
                                                  64, 16, 48, slice.data(), 32);
        for (int row = 0; row < m && g_failures < 12; ++row) {
            for (int col = 0; col < 32; ++col) {
                const std::size_t index = static_cast<std::size_t>(row) * 64 + (16 + col);
                if (!within_bound(slice[static_cast<std::size_t>(row) * 32 + col], reference[index],
                                  terms[index])) {
                    fail("packed gemm slice");
                    break;
                }
            }
        }
    }
    ninfer::ops::mxcpu::set_kernel_tier_ceiling(ninfer::CpuKernelTier::Amx);
}

void test_expert() {
    constexpr int kHidden = ninfer::ops::mxcpu::kExpertHidden;
    std::vector<std::byte> storage(expert_bytes());
    fill_expert(storage.data(), 0x0e440001u);
    const auto weights = view_expert(storage.data());
    std::vector<std::uint8_t> packed_bytes(ninfer::ops::mxcpu::repacked_expert_bytes());
    ninfer::ops::mxcpu::repack_expert_for_cpu(weights, packed_bytes.data());
    auto packed_weights              = weights;
    packed_weights.cpu_packed        = packed_bytes.data();
    const ninfer::CpuKernelTier best = ninfer::best_cpu_kernel_tier();
    for (int m : {1, 2, 4, 8}) {
        std::vector<std::uint16_t> x(static_cast<std::size_t>(m) * kHidden);
        std::vector<float> route(static_cast<std::size_t>(m));
        std::uint32_t seed = 0x0e440000u + static_cast<std::uint32_t>(m);
        for (std::uint16_t& lane : x) {
            lane = f32_to_bf16((static_cast<int>(mix(seed) % 400) - 200) / 80.f);
        }
        for (int row = 0; row < m; ++row) {
            route[static_cast<std::size_t>(row)] = 0.15f * (row + 1);
        }
        ninfer::ops::mxcpu::set_kernel_tier_ceiling(ninfer::CpuKernelTier::Scalar);
        std::vector<float> reference(static_cast<std::size_t>(m) * kHidden, 0.f);
        ninfer::ops::mxcpu::expert_ffn(x.data(), route.data(), weights, m, reference.data());
        const ninfer::CpuKernelTier tiers[] = {
            ninfer::CpuKernelTier::Avx2, ninfer::CpuKernelTier::Avx512, ninfer::CpuKernelTier::Amx};
        for (ninfer::CpuKernelTier tier : tiers) {
            if (best < tier) { continue; }
            if (tier == ninfer::CpuKernelTier::Amx && m < 2) { continue; }
            ninfer::ops::mxcpu::set_kernel_tier_ceiling(tier);
            std::vector<float> got(reference.size(), 0.f);
            ninfer::ops::mxcpu::expert_ffn(x.data(), route.data(), weights, m, got.data());
            int mismatched = 0;
            int worst      = 0;
            for (std::size_t index = 0; index < got.size(); ++index) {
                const int distance = bf16_distance(got[index], reference[index]);
                worst              = std::max(worst, distance);
                if (distance != 0) { ++mismatched; }
            }
            const int limit = static_cast<int>(got.size() / 100);
            if (worst > 8 || mismatched > limit) {
                std::fprintf(stderr, "FAIL expert m=%d tier %s worst %d mismatch %d/%zu\n", m,
                             ninfer::cpu_kernel_tier_name(tier), worst, mismatched, got.size());
                ++g_failures;
            }
        }
        if (best >= ninfer::CpuKernelTier::Avx512) {
            ninfer::ops::mxcpu::set_kernel_tier_ceiling(ninfer::CpuKernelTier::Avx512);
            std::vector<float> got(reference.size(), 0.f);
            ninfer::ops::mxcpu::expert_ffn(x.data(), route.data(), packed_weights, m, got.data());
            int mismatched = 0;
            int worst      = 0;
            for (std::size_t index = 0; index < got.size(); ++index) {
                const int distance = bf16_distance(got[index], reference[index]);
                worst              = std::max(worst, distance);
                if (distance != 0) { ++mismatched; }
            }
            const int limit = static_cast<int>(got.size() / 100);
            if (worst > 8 || mismatched > limit) {
                std::fprintf(stderr, "FAIL packed expert m=%d worst %d mismatch %d/%zu\n", m, worst,
                             mismatched, got.size());
                ++g_failures;
            }
        }
    }
    ninfer::ops::mxcpu::set_kernel_tier_ceiling(ninfer::CpuKernelTier::Amx);
}

void test_pool() {
    constexpr int kHidden = ninfer::ops::mxcpu::kExpertHidden;
    const int nodes       = std::max(ninfer::numa_node_count(), 1);
    const int experts     = nodes >= 2 ? 4 : 2;
    std::vector<ninfer::NumaBuffer> buffers;
    std::vector<ninfer::ops::mxcpu::ExpertWeights> weights(static_cast<std::size_t>(experts));
    buffers.reserve(static_cast<std::size_t>(experts));
    for (int index = 0; index < experts; ++index) {
        const int node = nodes >= 2 ? index & 1 : 0;
        buffers.emplace_back(expert_bytes(), node, false);
        fill_expert(buffers.back().data(), 0x0b001000u + static_cast<std::uint32_t>(index * 97));
        weights[static_cast<std::size_t>(index)] = view_expert(buffers.back().data());
    }
    constexpr int kTokens = 4;
    std::vector<std::uint16_t> x(static_cast<std::size_t>(kTokens) * kHidden);
    std::uint32_t seed = 0x71a50001u;
    for (std::uint16_t& lane : x) {
        lane = f32_to_bf16((static_cast<int>(mix(seed) % 300) - 150) / 100.f);
    }
    const int token_sets[4][2] = {{0, 2}, {1, 3}, {0, 1}, {2, 3}};
    float routes[4][2]         = {{0.2f, 0.4f}, {0.3f, 0.1f}, {0.5f, 0.25f}, {0.15f, 0.35f}};
    std::vector<ninfer::ops::mxcpu::ExpertJob> jobs(static_cast<std::size_t>(experts));
    for (int index = 0; index < experts; ++index) {
        jobs[static_cast<std::size_t>(index)] = ninfer::ops::mxcpu::ExpertJob{
            weights[static_cast<std::size_t>(index)], nodes >= 2 ? index & 1 : 0, token_sets[index],
            routes[index], 2};
    }
    auto accumulate = [&](std::vector<float>& y) {
        for (int index = 0; index < experts; ++index) {
            std::vector<std::uint16_t> packed(static_cast<std::size_t>(2) * kHidden);
            for (int row = 0; row < 2; ++row) {
                const int token = token_sets[index][row];
                std::memcpy(packed.data() + static_cast<std::size_t>(row) * kHidden,
                            x.data() + static_cast<std::size_t>(token) * kHidden,
                            kHidden * sizeof(std::uint16_t));
            }
            std::vector<float> local(static_cast<std::size_t>(2) * kHidden, 0.f);
            ninfer::ops::mxcpu::expert_ffn(packed.data(), routes[index],
                                           weights[static_cast<std::size_t>(index)], 2,
                                           local.data());
            for (int row = 0; row < 2; ++row) {
                float* destination =
                    y.data() + static_cast<std::size_t>(token_sets[index][row]) * kHidden;
                const float* source = local.data() + static_cast<std::size_t>(row) * kHidden;
                for (int lane = 0; lane < kHidden; ++lane) { destination[lane] += source[lane]; }
            }
        }
    };
    ninfer::ops::mxcpu::set_kernel_tier_ceiling(ninfer::best_cpu_kernel_tier());
    std::vector<float> reference(static_cast<std::size_t>(kTokens) * kHidden, 0.f);
    accumulate(reference);
    ninfer::ops::mxcpu::ExpertCpuPool pool(2, std::chrono::milliseconds(1));
    if (pool.worker_count() < 1) { fail("pool workers"); }
    std::vector<float> first;
    for (int round = 0; round < 3; ++round) {
        std::vector<float> got(reference.size(), 0.f);
        pool.submit(jobs.data(), experts, x.data(), kTokens, got.data());
        pool.wait();
        if (round == 0) {
            for (std::size_t index = 0; index < got.size(); ++index) {
                if (!near(got[index], reference[index])) {
                    std::fprintf(stderr, "FAIL pool rel %g\n",
                                 std::fabs(got[index] - reference[index]) /
                                     std::max(std::fabs(reference[index]), 1e-6f));
                    ++g_failures;
                    break;
                }
            }
            first = got;
        } else if (got != first) {
            fail("pool repeat");
            break;
        }
    }
    if (ninfer::best_cpu_kernel_tier() >= ninfer::CpuKernelTier::Avx512) {
        ninfer::ops::mxcpu::set_kernel_tier_ceiling(ninfer::CpuKernelTier::Avx512);
        std::vector<std::vector<std::uint8_t>> packed(static_cast<std::size_t>(experts));
        for (int index = 0; index < experts; ++index) {
            packed[static_cast<std::size_t>(index)].resize(
                ninfer::ops::mxcpu::repacked_expert_bytes());
            ninfer::ops::mxcpu::repack_expert_for_cpu(
                weights[static_cast<std::size_t>(index)],
                packed[static_cast<std::size_t>(index)].data());
            weights[static_cast<std::size_t>(index)].cpu_packed =
                packed[static_cast<std::size_t>(index)].data();
            jobs[static_cast<std::size_t>(index)].weights =
                weights[static_cast<std::size_t>(index)];
        }
        std::vector<float> packed_reference(reference.size(), 0.f);
        accumulate(packed_reference);
        std::vector<float> packed_got(reference.size(), 0.f);
        pool.submit(jobs.data(), experts, x.data(), kTokens, packed_got.data());
        pool.wait();
        for (std::size_t index = 0; index < packed_got.size(); ++index) {
            if (!near(packed_got[index], packed_reference[index])) {
                fail("packed pool");
                break;
            }
        }
    }
    std::vector<float> untouched(static_cast<std::size_t>(kHidden), 3.f);
    pool.submit(nullptr, 0, x.data(), 1, untouched.data());
    pool.wait();
    if (untouched[0] != 3.f) { fail("empty batch"); }
    pool.wait();
}

void test_prefill() {
    constexpr int kHidden = ninfer::ops::mxcpu::kExpertHidden;
    std::vector<std::byte> storage(expert_bytes());
    fill_expert(storage.data(), 0x0f110001u);
    const auto weights = view_expert(storage.data());
    const bool amx     = ninfer::cpu_isa().amx_bf16 && ninfer::enable_amx();
    ninfer::ops::mxcpu::ExpertCpuPool pool(2, std::chrono::milliseconds(1));
    ninfer::ops::mxcpu::ExpertPoolConfig whole_jobs;
    whole_jobs.threads_per_node = 2;
    whole_jobs.idle_spin        = std::chrono::milliseconds(1);
    whole_jobs.tile_prefill     = false;
    ninfer::ops::mxcpu::ExpertCpuPool untiled(whole_jobs);
    for (int m : {16, 32, 64, 128}) {
        std::vector<std::uint16_t> x(static_cast<std::size_t>(m) * kHidden);
        std::vector<float> route(static_cast<std::size_t>(m));
        std::vector<int> tokens(static_cast<std::size_t>(m));
        std::uint32_t seed = 0x0f110000u + static_cast<std::uint32_t>(m);
        for (std::uint16_t& lane : x) {
            lane = f32_to_bf16((static_cast<int>(mix(seed) % 400) - 200) / 80.f);
        }
        for (int row = 0; row < m; ++row) {
            route[static_cast<std::size_t>(row)]  = 0.05f * (row + 1);
            tokens[static_cast<std::size_t>(row)] = row;
        }
        ninfer::ops::mxcpu::set_kernel_tier_ceiling(ninfer::CpuKernelTier::Avx512);
        std::vector<float> reference(static_cast<std::size_t>(m) * kHidden, 0.f);
        ninfer::ops::mxcpu::expert_ffn(x.data(), route.data(), weights, m, reference.data());
        std::vector<float> got(reference.size(), 0.f);
        ninfer::ops::mxcpu::ExpertJob job{weights, 0, tokens.data(), route.data(), m};
        pool.submit(&job, 1, x.data(), m, got.data());
        pool.wait();
        std::vector<float> whole_job(reference.size(), 0.f);
        untiled.submit(&job, 1, x.data(), m, whole_job.data());
        untiled.wait();
        if (whole_job != got) {
            std::fprintf(stderr, "FAIL prefill m=%d: tiled and whole-job prefill differ\n", m);
            ++g_failures;
        }
        int mismatched = 0;
        int worst      = 0;
        bool exact     = true;
        for (std::size_t index = 0; index < got.size(); ++index) {
            const float gap = std::fabs(got[index] - reference[index]);
            // A bf16 residual where both sides are under 1e-3 is noise around zero:
            // its distance from an exact 0 is the whole magnitude.
            if (std::fabs(got[index]) < 1e-3f && std::fabs(reference[index]) < 1e-3f) { continue; }
            const int distance = bf16_distance(got[index], reference[index]);
            worst              = std::max(worst, distance);
            if (distance != 0) { ++mismatched; }
            if (gap > 1e-5f * std::max(std::fabs(reference[index]), 1e-6f)) { exact = false; }
        }
        const int limit = std::max(1, static_cast<int>(got.size() / 100));
        const bool pass = amx ? (worst <= 8 && mismatched <= limit) : exact;
        if (!pass) {
            std::fprintf(stderr, "FAIL prefill m=%d amx %d worst %d mismatch %d/%zu\n", m,
                         amx ? 1 : 0, worst, mismatched, got.size());
            ++g_failures;
        }
    }
    ninfer::ops::mxcpu::set_kernel_tier_ceiling(ninfer::CpuKernelTier::Avx512);
}

// Copies rows [0, rows/2) of each matrix into `low` and the rest into `high` (codes, then
// scales) and points the split fields at them.
ninfer::ops::mxcpu::ExpertWeights split_expert(const ninfer::ops::mxcpu::ExpertWeights& whole,
                                               std::vector<std::uint8_t>& low,
                                               std::vector<std::uint8_t>& high) {
    constexpr int kHidden = ninfer::ops::mxcpu::kExpertHidden;
    constexpr int kInter  = ninfer::ops::mxcpu::kExpertInter;
    struct Part {
        const std::uint8_t* codes;
        const std::uint8_t* scales;
        int rows;
        int cols;
    };
    const Part parts[3] = {{whole.w1_codes, whole.w1_scales, kInter, kHidden},
                           {whole.w3_codes, whole.w3_scales, kInter, kHidden},
                           {whole.w2_codes, whole.w2_scales, kHidden, kInter}};
    low.assign(expert_bytes() / 2, 0);
    high.assign(expert_bytes() / 2, 0);
    const std::uint8_t* lo_ptr[3][2] = {};
    const std::uint8_t* hi_ptr[3][2] = {};
    std::size_t lo_at = 0;
    std::size_t hi_at = 0;
    for (int index = 0; index < 3; ++index) {
        const Part& part      = parts[index];
        const std::size_t rc  = static_cast<std::size_t>(part.cols) / 2;
        const std::size_t rs  = static_cast<std::size_t>(part.cols) / 32;
        const std::size_t top = static_cast<std::size_t>(part.rows) / 2;
        const std::size_t bottom = static_cast<std::size_t>(part.rows) - top;
        lo_ptr[index][0] = low.data() + lo_at;
        std::memcpy(low.data() + lo_at, part.codes, top * rc);
        lo_ptr[index][1] = low.data() + lo_at + top * rc;
        std::memcpy(low.data() + lo_at + top * rc, part.scales, top * rs);
        lo_at += top * (rc + rs);
        hi_ptr[index][0] = high.data() + hi_at;
        std::memcpy(high.data() + hi_at, part.codes + top * rc, bottom * rc);
        hi_ptr[index][1] = high.data() + hi_at + bottom * rc;
        std::memcpy(high.data() + hi_at + bottom * rc, part.scales + top * rs, bottom * rs);
        hi_at += bottom * (rc + rs);
    }
    ninfer::ops::mxcpu::ExpertWeights split;
    split.w1_codes     = lo_ptr[0][0];
    split.w1_scales    = lo_ptr[0][1];
    split.w3_codes     = lo_ptr[1][0];
    split.w3_scales    = lo_ptr[1][1];
    split.w2_codes     = lo_ptr[2][0];
    split.w2_scales    = lo_ptr[2][1];
    split.w1_codes_hi  = hi_ptr[0][0];
    split.w1_scales_hi = hi_ptr[0][1];
    split.w3_codes_hi  = hi_ptr[1][0];
    split.w3_scales_hi = hi_ptr[1][1];
    split.w2_codes_hi  = hi_ptr[2][0];
    split.w2_scales_hi = hi_ptr[2][1];
    return split;
}

// A split expert must give the same bits as the whole one, in decode and in prefill.
void test_split_pool() {
    constexpr int kHidden  = ninfer::ops::mxcpu::kExpertHidden;
    constexpr int kExperts = 3;
    constexpr int kTokens  = 24;
    std::vector<std::vector<std::byte>> storage(kExperts);
    std::vector<std::vector<std::uint8_t>> low(kExperts);
    std::vector<std::vector<std::uint8_t>> high(kExperts);
    std::vector<ninfer::ops::mxcpu::ExpertWeights> whole(kExperts);
    std::vector<ninfer::ops::mxcpu::ExpertWeights> split(kExperts);
    for (int index = 0; index < kExperts; ++index) {
        storage[static_cast<std::size_t>(index)].resize(expert_bytes());
        fill_expert(storage[static_cast<std::size_t>(index)].data(),
                    0x5b117000u + static_cast<std::uint32_t>(index * 131));
        whole[static_cast<std::size_t>(index)] = view_expert(storage[static_cast<std::size_t>(index)].data());
        split[static_cast<std::size_t>(index)] = split_expert(
            whole[static_cast<std::size_t>(index)], low[static_cast<std::size_t>(index)],
            high[static_cast<std::size_t>(index)]);
    }
    std::vector<std::uint16_t> x(static_cast<std::size_t>(kTokens) * kHidden);
    std::uint32_t seed = 0x5b11a001u;
    for (std::uint16_t& lane : x) {
        lane = f32_to_bf16((static_cast<int>(mix(seed) % 300) - 150) / 100.f);
    }
    std::vector<int> tokens(kTokens);
    std::vector<float> route(kTokens);
    for (int row = 0; row < kTokens; ++row) {
        tokens[static_cast<std::size_t>(row)] = row;
        route[static_cast<std::size_t>(row)]  = 0.02f * (row + 1);
    }
    ninfer::ops::mxcpu::set_kernel_tier_ceiling(ninfer::best_cpu_kernel_tier());
    ninfer::ops::mxcpu::ExpertCpuPool pool(2, std::chrono::milliseconds(1));
    // m = 2 and 3 take the decode path; 16 and 24 take prefill.
    for (int m : {2, 3, 16, 24}) {
        auto run = [&](const std::vector<ninfer::ops::mxcpu::ExpertWeights>& weights) {
            std::vector<ninfer::ops::mxcpu::ExpertJob> jobs(kExperts);
            for (int index = 0; index < kExperts; ++index) {
                const int first = (index * 5) % (kTokens - m + 1);
                jobs[static_cast<std::size_t>(index)] = ninfer::ops::mxcpu::ExpertJob{
                    weights[static_cast<std::size_t>(index)], 0, tokens.data() + first,
                    route.data() + first, m};
            }
            std::vector<float> y(static_cast<std::size_t>(kTokens) * kHidden, 0.f);
            pool.submit(jobs.data(), kExperts, x.data(), kTokens, y.data());
            pool.wait();
            return y;
        };
        const std::vector<float> expected = run(whole);
        const std::vector<float> got      = run(split);
        if (got != expected) {
            std::fprintf(stderr, "FAIL split pool m=%d\n", m);
            ++g_failures;
        }
    }
    ninfer::ops::mxcpu::set_kernel_tier_ceiling(ninfer::CpuKernelTier::Avx512);
}

} // namespace

int main() {
    std::fprintf(stderr, "cpu tier %s\n",
                 ninfer::cpu_kernel_tier_name(ninfer::best_cpu_kernel_tier()));
    test_e4m3_decode();
    test_act_quant();
    test_gemm();
    test_packed_gemm();
    test_expert();
    test_pool();
    test_prefill();
    test_split_pool();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::fprintf(stderr, "ok\n");
    return 0;
}
