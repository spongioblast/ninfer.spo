#include "ops/linear/mx/mx_ops.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

int fail_count = 0;

void expect(bool ok, const std::string& label) {
    if (ok) {
        std::cout << "PASS " << label << '\n';
        return;
    }
    std::cout << "FAIL " << label << '\n';
    ++fail_count;
}

struct DeviceMem {
    void* p = nullptr;

    explicit DeviceMem(std::size_t bytes) {
        if (bytes == 0) return;
        if (cudaMalloc(&p, bytes) != cudaSuccess) p = nullptr;
    }

    ~DeviceMem() {
        if (p) cudaFree(p);
    }

    DeviceMem(DeviceMem&& other) noexcept : p(other.p) { other.p = nullptr; }

    DeviceMem& operator=(DeviceMem&& other) noexcept {
        if (this != &other) {
            if (p) cudaFree(p);
            p       = other.p;
            other.p = nullptr;
        }
        return *this;
    }

    DeviceMem(const DeviceMem&)            = delete;
    DeviceMem& operator=(const DeviceMem&) = delete;

    template <class T>
    T* as() {
        return static_cast<T*>(p);
    }
};

float bf16_to_f(std::uint16_t h) {
    const std::uint32_t bits = static_cast<std::uint32_t>(h) << 16;
    float value;
    std::memcpy(&value, &bits, 4);
    return value;
}

std::uint16_t f_to_bf16(float value) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, 4);
    if ((bits & 0x7fffffffu) > 0x7f800000u)
        return static_cast<std::uint16_t>((bits >> 16) | 0x0040u);
    const std::uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return static_cast<std::uint16_t>(bits >> 16);
}

float ue8_to_f(unsigned byte) {
    const std::uint32_t bits = (byte & 0xffu) << 23;
    float value;
    std::memcpy(&value, &bits, 4);
    return value;
}

float e2m1_to_f(unsigned nibble) {
    static const float kMag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const float mag            = kMag[nibble & 7u];
    return (nibble & 8u) ? -mag : mag;
}

float e4m3_to_f(std::uint8_t code) {
    const int sign = code >> 7;
    const int exp  = (code >> 3) & 0xf;
    const int man  = code & 7;
    float mag      = 0.f;
    if (exp == 0)
        mag = std::ldexp(static_cast<float>(man), -9);
    else if (exp == 15 && man == 7)
        mag = std::nanf("");
    else
        mag = std::ldexp(1.f + static_cast<float>(man) / 8.f, exp - 7);
    return sign ? -mag : mag;
}

std::uint8_t f64_to_e4m3(double value) {
    std::uint64_t bits;
    std::memcpy(&bits, &value, 8);
    constexpr std::uint64_t kHalfUlp     = 1ull << (53 - 4 - 1);
    constexpr std::uint64_t kMinDenormO2 = 0x3F50000000000000ull;
    constexpr std::uint64_t kOverflow    = 0x407D000000000000ull;
    constexpr std::uint64_t kMinNorm     = 0x3F90000000000000ull;
    constexpr std::uint64_t kInf         = 0x7FF0000000000000ull;
    const unsigned sign                  = static_cast<unsigned>((bits >> 63) << 7);
    unsigned char exp       = static_cast<unsigned char>((((bits >> 52) & 0x7ffu) - 1023u + 7u));
    unsigned char mantissa  = static_cast<unsigned char>((bits >> (53 - 4)) & 7u);
    const std::uint64_t abs = bits & 0x7fffffffffffffffull;
    unsigned char result    = 0;
    if (abs <= kMinDenormO2)
        result = 0;
    else if (abs > kInf)
        result = 0x7f;
    else if (abs > kOverflow)
        result = 0x7e;
    else if (abs >= kMinNorm) {
        result                    = static_cast<unsigned char>((exp << 3) | mantissa);
        const std::uint64_t round = bits & ((kHalfUlp << 1) - 1ull);
        if (round > kHalfUlp || (round == kHalfUlp && (mantissa & 1u)))
            result = static_cast<unsigned char>(result + 1);
    } else {
        const unsigned char shift = static_cast<unsigned char>(1u - exp);
        mantissa |= static_cast<unsigned char>(1u << 3);
        result                    = static_cast<unsigned char>(mantissa >> shift);
        const std::uint64_t round = (bits | (1ull << 52)) & ((kHalfUlp << (shift + 1ull)) - 1ull);
        if (round > (kHalfUlp << shift) || (round == (kHalfUlp << shift) && (result & 1u))) {
            result = static_cast<unsigned char>(result + 1);
        }
    }
    return static_cast<std::uint8_t>(result | sign);
}

std::uint8_t f32_to_e4m3(float value) {
    if (!std::isfinite(value)) {
        std::uint32_t bits;
        std::memcpy(&bits, &value, 4);
        if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7f;
    }
    const float clamped = std::min(std::max(value, -448.f), 448.f);
    return f64_to_e4m3(static_cast<double>(clamped));
}

void quant_row(const std::uint16_t* row, int k, std::uint8_t* q, std::uint8_t* s) {
    const float inv448 = 1.0f / 448.0f;
    for (int block = 0; block < k / 32; ++block) {
        float amax = 0.f;
        for (int j = 0; j < 32; ++j)
            amax = std::max(amax, std::fabs(bf16_to_f(row[block * 32 + j])));
        amax          = std::max(amax, 1.0e-4f);
        const float t = amax * inv448;
        std::uint32_t bits;
        std::memcpy(&bits, &t, 4);
        const unsigned exp           = (bits >> 23) & 0xffu;
        const unsigned man           = bits & 0x7fffffu;
        const unsigned ue            = exp + (man != 0u);
        s[block]                     = static_cast<std::uint8_t>(ue);
        const std::uint32_t inv_bits = static_cast<std::uint32_t>(254u - ue) << 23;
        float inv_s;
        std::memcpy(&inv_s, &inv_bits, 4);
        for (int j = 0; j < 32; ++j) {
            const float scaled = bf16_to_f(row[block * 32 + j]) * inv_s;
            q[block * 32 + j]  = f32_to_e4m3(scaled);
        }
    }
}

int bf16_ulps(std::uint16_t a, std::uint16_t b) {
    if ((a & 0x7fffu) == 0 && (b & 0x7fffu) == 0) return 0;
    if ((a >> 15) != (b >> 15)) return 32;
    return std::abs(static_cast<int>(a & 0x7fffu) - static_cast<int>(b & 0x7fffu));
}

struct DotRef {
    double y  = 0.0;
    double l1 = 0.0;
};

// y is the FP64 dot. l1 is sum |a_i * w_i * sa_i * sw_i| over the same products.
DotRef ref_dot(const std::uint8_t* q, const std::uint8_t* s, int q_stride, int s_stride, int row,
               int k_off, int k, const std::uint8_t* codes, const std::uint8_t* scales, int n_index,
               bool fp4) {
    DotRef out;
    const int blocks = k / 32;
    for (int block = 0; block < blocks; ++block) {
        double partial = 0.0;
        double abs_sum = 0.0;
        for (int j = 0; j < 32; ++j) {
            const int kj   = k_off + block * 32 + j;
            const double a = e4m3_to_f(q[static_cast<std::size_t>(row) * q_stride + kj]);
            double w;
            if (fp4) {
                const std::size_t byte =
                    static_cast<std::size_t>(n_index) * (k / 2) + (block * 32 + j) / 2;
                const unsigned packed = codes[byte];
                const unsigned nib    = ((block * 32 + j) & 1) ? packed >> 4 : packed & 0xfu;
                w                     = e2m1_to_f(nib);
            } else {
                w = e4m3_to_f(codes[static_cast<std::size_t>(n_index) * k + block * 32 + j]);
            }
            const double prod = a * w;
            partial += prod;
            abs_sum += std::abs(prod);
        }
        const double sa =
            ue8_to_f(s[static_cast<std::size_t>(row) * s_stride + k_off / 32 + block]);
        double sw;
        if (fp4)
            sw = ue8_to_f(scales[static_cast<std::size_t>(n_index) * blocks + block]);
        else
            sw = ue8_to_f(scales[static_cast<std::size_t>(n_index / 32) * blocks + block]);
        const double scale = sa * sw;
        out.y += partial * scale;
        out.l1 += abs_sum * std::abs(scale);
    }
    return out;
}

int select_sm120() {
    int count          = 0;
    cudaError_t status = cudaGetDeviceCount(&count);
    if (status != cudaSuccess || count <= 0) {
        std::cout << "cudaGetDeviceCount status=" << static_cast<int>(status) << " "
                  << cudaGetErrorString(status) << " count=" << count << '\n';
        return -1;
    }
    for (int device = 0; device < count; ++device) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) continue;
        if (prop.major == 12) {
            cudaSetDevice(device);
            std::cout << "device " << device << " " << prop.name
                      << " sms=" << prop.multiProcessorCount << '\n';
            return device;
        }
    }
    return -1;
}

void test_act_quant() {
    constexpr int kM  = 5;
    constexpr int kK  = 256;
    constexpr int kLd = 264;
    std::mt19937 rng(0x5A17u);
    std::vector<std::uint16_t> x(static_cast<std::size_t>(kM) * kLd);
    std::uniform_real_distribution<float> dist(-80.f, 80.f);
    for (int row = 0; row < kM; ++row) {
        for (int col = 0; col < kK; ++col) {
            float value = dist(rng);
            if (row == 1) value = 0.f;
            if (row == 2 && col < 16) value = -400.f;
            if (row == 3) value = (col & 1) ? 1.0e-8f : -1.0e-6f;
            if (row == 4) value = (col < 32) ? 1000.f : -1000.f;
            x[static_cast<std::size_t>(row) * kLd + col] = f_to_bf16(value);
        }
    }
    std::vector<std::uint8_t> q(static_cast<std::size_t>(kM) * kK),
        s(static_cast<std::size_t>(kM) * (kK / 32));
    std::vector<std::uint8_t> eq = q, es = s;
    for (int row = 0; row < kM; ++row) {
        quant_row(x.data() + static_cast<std::size_t>(row) * kLd, kK,
                  eq.data() + static_cast<std::size_t>(row) * kK,
                  es.data() + static_cast<std::size_t>(row) * (kK / 32));
    }
    DeviceMem dx(x.size() * 2), dq(q.size()), ds(s.size());
    cudaMemcpy(dx.p, x.data(), x.size() * 2, cudaMemcpyHostToDevice);
    ninfer::ops::mx::act_quant_e4m3(dx.p, kLd, kM, kK, dq.as<std::uint8_t>(), ds.as<std::uint8_t>(),
                                    nullptr);
    cudaDeviceSynchronize();
    cudaMemcpy(q.data(), dq.p, q.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(s.data(), ds.p, s.size(), cudaMemcpyDeviceToHost);
    int mismatches = 0;
    for (std::size_t i = 0; i < q.size(); ++i)
        if (q[i] != eq[i]) ++mismatches;
    for (std::size_t i = 0; i < s.size(); ++i)
        if (s[i] != es[i]) ++mismatches;
    if (mismatches) {
        std::cout << "  act_quant mismatches=" << mismatches << " q0 got=" << int(q[0])
                  << " exp=" << int(eq[0]) << " s0 got=" << int(s[0]) << " exp=" << int(es[0])
                  << '\n';
    }
    expect(mismatches == 0, "act_quant exact");
}

struct LinearCase {
    const char* name;
    bool fp4;
    int m, n, k, groups;
};

void run_linear(const LinearCase& spec, std::uint32_t seed) {
    const int groups     = spec.groups;
    const int n_total    = spec.n * groups;
    const int k_total    = spec.k * groups;
    const std::size_t qn = static_cast<std::size_t>(spec.m) * k_total;
    const std::size_t sn = static_cast<std::size_t>(spec.m) * (k_total / 32);
    std::vector<std::uint16_t> x(qn);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> values(-6.f, 6.f);
    for (std::size_t i = 0; i < x.size(); ++i) {
        float value = values(rng);
        if ((i % 97u) == 0) value = 0.f;
        if ((i % 53u) == 0) value = -120.f;
        if ((i % 61u) == 0) value = 90.f;
        x[i] = f_to_bf16(value);
    }
    std::vector<std::uint8_t> q(qn), s(sn);
    for (int row = 0; row < spec.m; ++row) {
        quant_row(x.data() + static_cast<std::size_t>(row) * k_total, k_total,
                  q.data() + static_cast<std::size_t>(row) * k_total,
                  s.data() + static_cast<std::size_t>(row) * (k_total / 32));
    }
    std::size_t code_bytes;
    std::size_t scale_bytes;
    if (spec.fp4) {
        code_bytes  = static_cast<std::size_t>(n_total) * (spec.k / 2);
        scale_bytes = static_cast<std::size_t>(n_total) * (spec.k / 32);
    } else {
        code_bytes  = static_cast<std::size_t>(n_total) * spec.k;
        scale_bytes = static_cast<std::size_t>(n_total / 32) * (spec.k / 32);
    }
    std::vector<std::uint8_t> codes(code_bytes), scales(scale_bytes);
    std::uniform_int_distribution<int> bytes(0, 255);
    std::uniform_int_distribution<int> exp_dist(-20, 5);
    for (auto& byte : codes) {
        byte = static_cast<std::uint8_t>(bytes(rng));
        if (!spec.fp4 && (byte == 0x7f || byte == 0xff)) byte = 0x3c;
    }
    for (auto& byte : scales) byte = static_cast<std::uint8_t>(exp_dist(rng) + 127);

    DeviceMem dq(q.size()), ds(s.size()), dc(codes.size()), dsc(scales.size());
    cudaMemcpy(dq.p, q.data(), q.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(ds.p, s.data(), s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dc.p, codes.data(), codes.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dsc.p, scales.data(), scales.size(), cudaMemcpyHostToDevice);

    const std::int64_t outputs = static_cast<std::int64_t>(spec.m) * n_total;
    const bool full            = outputs * (spec.k / 32) <= 250000;
    std::vector<std::pair<int, int>> points;
    if (full) {
        for (int row = 0; row < spec.m; ++row)
            for (int col = 0; col < n_total; ++col) points.emplace_back(row, col);
    } else {
        std::uniform_int_distribution<int> row_dist(0, spec.m - 1);
        std::uniform_int_distribution<int> col_dist(0, n_total - 1);
        for (int i = 0; i < 24; ++i) points.emplace_back(row_dist(rng), col_dist(rng));
    }
    std::vector<double> ref(points.size()), l1(points.size());
    for (std::size_t i = 0; i < points.size(); ++i) {
        const int row   = points[i].first;
        const int col   = points[i].second;
        const int group = col / spec.n;
        const int local = col - group * spec.n;
        const DotRef dot =
            ref_dot(q.data(), s.data(), k_total, k_total / 32, row, group * spec.k, spec.k,
                    codes.data(), scales.data(), group * spec.n + local, spec.fp4);
        ref[i] = dot.y;
        l1[i]  = dot.l1;
    }

    auto check = [&](ninfer::ops::mx::OutDType dtype, const char* tag, void* workspace) {
        const bool bf16 = dtype == ninfer::ops::mx::OutDType::BF16;
        DeviceMem dout(static_cast<std::size_t>(outputs) * (bf16 ? 2 : 4));
        cudaMemset(dout.p, 0, static_cast<std::size_t>(outputs) * (bf16 ? 2 : 4));
        if (spec.fp4) {
            ninfer::ops::mx::mxfp4_linear(dq.as<std::uint8_t>(), ds.as<std::uint8_t>(), spec.m,
                                          spec.k, dc.as<std::uint8_t>(), dsc.as<std::uint8_t>(),
                                          spec.n, dout.p, n_total, dtype, workspace, nullptr);
        } else {
            ninfer::ops::mx::mxfp8_linear(
                dq.as<std::uint8_t>(), ds.as<std::uint8_t>(), spec.m, spec.k, dc.as<std::uint8_t>(),
                dsc.as<std::uint8_t>(), spec.n, groups, dout.p, n_total, dtype, workspace, nullptr);
        }
        cudaError_t sync = cudaDeviceSynchronize();
        if (sync != cudaSuccess) {
            expect(false, std::string(spec.name) + " " + tag + " cuda " + cudaGetErrorString(sync));
            return;
        }
        double max_rel = 0.0;
        int bad        = 0;
        int ulp_bad    = 0;
        if (bf16) {
            std::vector<std::uint16_t> got(static_cast<std::size_t>(outputs));
            cudaMemcpy(got.data(), dout.p, got.size() * 2, cudaMemcpyDeviceToHost);
            for (std::size_t i = 0; i < points.size(); ++i) {
                const int index             = points[i].first * n_total + points[i].second;
                const std::uint16_t rounded = f_to_bf16(static_cast<float>(ref[i]));
                const int ulps     = bf16_ulps(got[static_cast<std::size_t>(index)], rounded);
                const double got_f = bf16_to_f(got[static_cast<std::size_t>(index)]);
                const double denom = std::max(std::abs(ref[i]), 1.0e-6);
                max_rel            = std::max(max_rel, std::abs(got_f - ref[i]) / denom);
                if (ulps > 1) ++ulp_bad;
            }
        } else {
            std::vector<float> got(static_cast<std::size_t>(outputs));
            cudaMemcpy(got.data(), dout.p, got.size() * 4, cudaMemcpyDeviceToHost);
            for (std::size_t i = 0; i < points.size(); ++i) {
                const int index    = points[i].first * n_total + points[i].second;
                const double got_f = got[static_cast<std::size_t>(index)];
                const double denom = std::max(std::abs(ref[i]), 1.0e-6);
                max_rel            = std::max(max_rel, std::abs(got_f - ref[i]) / denom);
                if (std::abs(got_f - ref[i]) > 2.0e-6 * l1[i] + 1.0e-30) {
                    if (bad < 3) {
                        std::cout << "    bad row=" << points[i].first
                                  << " col=" << points[i].second << " got=" << got_f
                                  << " ref=" << ref[i] << '\n';
                    }
                    ++bad;
                }
            }
        }
        std::cout << "  " << spec.name << " m=" << spec.m << " " << tag << " max_rel=" << max_rel
                  << " bad=" << bad << " ulp=" << ulp_bad << " pts=" << points.size() << '\n';
        expect(bf16 ? ulp_bad == 0 : bad == 0,
               std::string(spec.name) + " m=" + std::to_string(spec.m) + " " + tag);
    };
    check(ninfer::ops::mx::OutDType::FP32, "fp32", nullptr);
    check(ninfer::ops::mx::OutDType::BF16, "bf16", nullptr);
    if (spec.m < 32) {
        const std::size_t ws_bytes =
            ninfer::ops::mx::mx_decode_workspace(spec.m, spec.k, spec.n, groups);
        if (ws_bytes > 0) {
            DeviceMem ws(ws_bytes);
            expect(ws.p != nullptr, std::string(spec.name) + " workspace alloc");
            if (ws.p) {
                cudaMemset(ws.p, 0, ws_bytes);
                check(ninfer::ops::mx::OutDType::FP32, "fp32-ws", ws.p);
                check(ninfer::ops::mx::OutDType::BF16, "bf16-ws", ws.p);
            }
        }
    }
}

float silu(float g) { return g / (1.f + std::exp(-g)); }

void test_moe() {
    constexpr int kT       = 3;
    constexpr int kSlots   = 2;
    constexpr int kPairs   = 4;
    const int token_h[4]   = {0, 1, 0, 2};
    const int slot_h[4]    = {0, 0, 1, 1};
    const float route_h[4] = {0.25f, 0.75f, 1.5f, 0.5f};
    std::mt19937 rng(0x41u);
    std::uniform_real_distribution<float> values(-3.f, 3.f);
    std::vector<std::uint16_t> x(static_cast<std::size_t>(kT) * 5120);
    for (auto& v : x) v = f_to_bf16(values(rng));
    auto make_slab = [&](int rows, int cols) {
        std::vector<std::uint8_t> slab(ninfer::ops::mx::kMxfp4SlabBytes);
        std::uniform_int_distribution<int> nib(0, 255);
        std::uniform_int_distribution<int> exp_dist(-12, 4);
        const std::size_t codes = static_cast<std::size_t>(rows) * (cols / 2);
        for (std::size_t i = 0; i < codes; ++i) slab[i] = static_cast<std::uint8_t>(nib(rng));
        const std::size_t scales = static_cast<std::size_t>(rows) * (cols / 32);
        for (std::size_t i = 0; i < scales; ++i)
            slab[ninfer::ops::mx::kMxfp4ScaleBytes + i] =
                static_cast<std::uint8_t>(exp_dist(rng) + 127);
        return slab;
    };
    std::vector<std::vector<std::uint8_t>> w1, w3, w2;
    for (int slot = 0; slot < kSlots; ++slot) {
        w1.push_back(make_slab(2304, 5120));
        w3.push_back(make_slab(2304, 5120));
        w2.push_back(make_slab(5120, 2304));
    }
    std::vector<DeviceMem> d1, d3, d2;
    std::vector<const std::uint8_t*> h1, h3, h2;
    for (int slot = 0; slot < kSlots; ++slot) {
        d1.emplace_back(w1[slot].size());
        d3.emplace_back(w3[slot].size());
        d2.emplace_back(w2[slot].size());
        cudaMemcpy(d1.back().p, w1[slot].data(), w1[slot].size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d3.back().p, w3[slot].data(), w3[slot].size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d2.back().p, w2[slot].data(), w2[slot].size(), cudaMemcpyHostToDevice);
        h1.push_back(d1.back().as<std::uint8_t>());
        h3.push_back(d3.back().as<std::uint8_t>());
        h2.push_back(d2.back().as<std::uint8_t>());
    }
    DeviceMem slabs1(h1.size() * sizeof(void*)), slabs3(h3.size() * sizeof(void*)),
        slabs2(h2.size() * sizeof(void*));
    cudaMemcpy(slabs1.p, h1.data(), h1.size() * sizeof(void*), cudaMemcpyHostToDevice);
    cudaMemcpy(slabs3.p, h3.data(), h3.size() * sizeof(void*), cudaMemcpyHostToDevice);
    cudaMemcpy(slabs2.p, h2.data(), h2.size() * sizeof(void*), cudaMemcpyHostToDevice);
    DeviceMem dx(x.size() * 2), dt(kPairs * 4), ds(kPairs * 4), dr(kPairs * 4), dy(kT * 5120 * 4);
    cudaMemcpy(dx.p, x.data(), x.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dt.p, token_h, sizeof(token_h), cudaMemcpyHostToDevice);
    cudaMemcpy(ds.p, slot_h, sizeof(slot_h), cudaMemcpyHostToDevice);
    cudaMemcpy(dr.p, route_h, sizeof(route_h), cudaMemcpyHostToDevice);
    cudaMemset(dy.p, 0, kT * 5120 * 4);
    const std::size_t ws_bytes = ninfer::ops::mx::mxfp4_moe_ffn_workspace(kT, kPairs, kSlots);
    DeviceMem ws(ws_bytes);
    ninfer::ops::mx::mxfp4_moe_ffn(
        dx.p, kT, dt.as<int>(), ds.as<int>(), dr.as<float>(), kPairs,
        slabs1.as<const std::uint8_t*>(), slabs3.as<const std::uint8_t*>(),
        slabs2.as<const std::uint8_t*>(), kSlots, dy.as<float>(), ws.p, nullptr);
    cudaError_t sync = cudaDeviceSynchronize();
    if (sync != cudaSuccess) {
        expect(false, std::string("moe cuda ") + cudaGetErrorString(sync));
        return;
    }
    std::vector<float> got(static_cast<std::size_t>(kT) * 5120);
    cudaMemcpy(got.data(), dy.p, got.size() * 4, cudaMemcpyDeviceToHost);

    auto quant_token = [&](int token, std::vector<std::uint8_t>& q, std::vector<std::uint8_t>& s) {
        q.assign(5120, 0);
        s.assign(5120 / 32, 0);
        quant_row(x.data() + static_cast<std::size_t>(token) * 5120, 5120, q.data(), s.data());
    };
    std::vector<double> y(got.size());
    for (int pair = 0; pair < kPairs; ++pair) {
        std::vector<std::uint8_t> q, s;
        quant_token(token_h[pair], q, s);
        const auto& a = w1[slot_h[pair]];
        const auto& b = w3[slot_h[pair]];
        const auto& c = w2[slot_h[pair]];
        std::vector<std::uint16_t> h(2304);
        for (int col = 0; col < 2304; ++col) {
            const double gate = ref_dot(q.data(), s.data(), 5120, 160, 0, 0, 5120, a.data(),
                                        a.data() + ninfer::ops::mx::kMxfp4ScaleBytes, col, true)
                                    .y;
            const double up = ref_dot(q.data(), s.data(), 5120, 160, 0, 0, 5120, b.data(),
                                      b.data() + ninfer::ops::mx::kMxfp4ScaleBytes, col, true)
                                  .y;
            float g                          = bf16_to_f(f_to_bf16(static_cast<float>(gate)));
            float u                          = bf16_to_f(f_to_bf16(static_cast<float>(up)));
            u                                = std::min(std::max(u, -10.f), 10.f);
            g                                = std::min(g, 10.f);
            h[static_cast<std::size_t>(col)] = f_to_bf16(silu(g) * u * route_h[pair]);
        }
        std::vector<std::uint8_t> hq(2304), hs(2304 / 32);
        quant_row(h.data(), 2304, hq.data(), hs.data());
        for (int col = 0; col < 64; ++col) {
            const double out = ref_dot(hq.data(), hs.data(), 2304, 72, 0, 0, 2304, c.data(),
                                       c.data() + ninfer::ops::mx::kMxfp4ScaleBytes, col, true)
                                   .y;
            y[static_cast<std::size_t>(token_h[pair]) * 5120 + col] +=
                bf16_to_f(f_to_bf16(static_cast<float>(out)));
        }
    }
    double max_rel = 0.0;
    int bad        = 0;
    for (int token = 0; token < kT; ++token) {
        for (int col = 0; col < 64; ++col) {
            const std::size_t index = static_cast<std::size_t>(token) * 5120 + col;
            const double denom      = std::max(std::abs(y[index]), 1.0e-5);
            max_rel                 = std::max(max_rel, std::abs(got[index] - y[index]) / denom);
            if (std::abs(got[index] - y[index]) > 2.0e-3 + 2.0e-3 * std::abs(y[index])) ++bad;
        }
    }
    std::cout << "  moe max_rel=" << max_rel << " bad=" << bad << '\n';
    expect(bad == 0, "mxfp4 moe repeated slots");
    expect(ws_bytes > 0, "moe workspace");
    expect(ninfer::ops::mx::mxfp4_linear_workspace(1, 5120, 2304) == 0, "linear workspace");
}

void test_shared() {
    constexpr int kT = 2;
    std::mt19937 rng(7u);
    std::uniform_real_distribution<float> values(-2.f, 2.f);
    std::uniform_int_distribution<int> bytes(0, 255);
    std::uniform_int_distribution<int> exp_dist(-8, 3);
    std::vector<std::uint16_t> x(static_cast<std::size_t>(kT) * 5120);
    for (auto& v : x) v = f_to_bf16(values(rng));
    auto make = [&](int rows, int cols) {
        std::vector<std::uint8_t> codes(static_cast<std::size_t>(rows) * cols);
        std::vector<std::uint8_t> scales(static_cast<std::size_t>(rows / 32) * (cols / 32));
        for (auto& b : codes) {
            b = static_cast<std::uint8_t>(bytes(rng));
            if (b == 0x7f || b == 0xff) b = 0x40;
        }
        for (auto& b : scales) b = static_cast<std::uint8_t>(exp_dist(rng) + 127);
        return std::pair{codes, scales};
    };
    auto w1 = make(2304, 5120);
    auto w3 = make(2304, 5120);
    auto w2 = make(5120, 2304);
    DeviceMem dx(x.size() * 2), c1(w1.first.size()), s1(w1.second.size()), c3(w3.first.size()),
        s3(w3.second.size()), c2(w2.first.size()), s2(w2.second.size()), dy(kT * 5120 * 4);
    cudaMemcpy(dx.p, x.data(), x.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(c1.p, w1.first.data(), w1.first.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(s1.p, w1.second.data(), w1.second.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(c3.p, w3.first.data(), w3.first.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(s3.p, w3.second.data(), w3.second.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(c2.p, w2.first.data(), w2.first.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(s2.p, w2.second.data(), w2.second.size(), cudaMemcpyHostToDevice);
    cudaMemset(dy.p, 0x7f, kT * 5120 * 4);
    std::vector<float> prior(static_cast<std::size_t>(kT) * 5120, 0.25f);
    cudaMemcpy(dy.p, prior.data(), prior.size() * 4, cudaMemcpyHostToDevice);
    const std::size_t ws_bytes = ninfer::ops::mx::mxfp8_shared_expert_ffn_workspace(kT);
    DeviceMem ws(ws_bytes);
    ninfer::ops::mx::mxfp8_shared_expert_ffn(dx.p, kT, c1.as<std::uint8_t>(), s1.as<std::uint8_t>(),
                                             c3.as<std::uint8_t>(), s3.as<std::uint8_t>(),
                                             c2.as<std::uint8_t>(), s2.as<std::uint8_t>(),
                                             dy.as<float>(), ws.p, nullptr);
    cudaError_t sync = cudaDeviceSynchronize();
    if (sync != cudaSuccess) {
        expect(false, std::string("shared cuda ") + cudaGetErrorString(sync));
        return;
    }
    std::vector<float> got(prior.size());
    cudaMemcpy(got.data(), dy.p, got.size() * 4, cudaMemcpyDeviceToHost);
    double max_rel = 0;
    int bad        = 0;
    for (int token = 0; token < kT; ++token) {
        std::vector<std::uint8_t> q(5120), s(160);
        quant_row(x.data() + static_cast<std::size_t>(token) * 5120, 5120, q.data(), s.data());
        std::vector<std::uint16_t> h(2304);
        for (int col = 0; col < 2304; ++col) {
            const double gate = ref_dot(q.data(), s.data(), 5120, 160, 0, 0, 5120, w1.first.data(),
                                        w1.second.data(), col, false)
                                    .y;
            const double up = ref_dot(q.data(), s.data(), 5120, 160, 0, 0, 5120, w3.first.data(),
                                      w3.second.data(), col, false)
                                  .y;
            float g                          = bf16_to_f(f_to_bf16(static_cast<float>(gate)));
            float u                          = bf16_to_f(f_to_bf16(static_cast<float>(up)));
            u                                = std::min(std::max(u, -10.f), 10.f);
            g                                = std::min(g, 10.f);
            h[static_cast<std::size_t>(col)] = f_to_bf16(silu(g) * u);
        }
        std::vector<std::uint8_t> hq(2304), hs(72);
        quant_row(h.data(), 2304, hq.data(), hs.data());
        for (int col = 0; col < 16; ++col) {
            const double out = ref_dot(hq.data(), hs.data(), 2304, 72, 0, 0, 2304, w2.first.data(),
                                       w2.second.data(), col, false)
                                   .y;
            const double expect_y   = 0.25 + bf16_to_f(f_to_bf16(static_cast<float>(out)));
            const std::size_t index = static_cast<std::size_t>(token) * 5120 + col;
            const double denom      = std::max(std::abs(expect_y), 1.0e-5);
            max_rel                 = std::max(max_rel, std::abs(got[index] - expect_y) / denom);
            if (std::abs(got[index] - expect_y) > 2.0e-3 + 2.0e-3 * std::abs(expect_y)) ++bad;
        }
    }
    std::cout << "  shared max_rel=" << max_rel << " bad=" << bad << '\n';
    expect(bad == 0 && ws_bytes > 0, "mxfp8 shared expert");
}

float elapsed_ms(void (*fn)(void*), void* ctx, int warm, int iters) {
    for (int i = 0; i < warm; ++i) fn(ctx);
    cudaDeviceSynchronize();
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    for (int i = 0; i < iters; ++i) fn(ctx);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return ms / static_cast<float>(iters);
}

struct PerfCtx {
    int m, k, n, groups;
    bool fp4;
    std::uint8_t *q, *s, *codes, *scales;
    void* out;
    void* workspace;
    int copies;
    int cursor;
    int stride;
    std::size_t codes_b;
    std::size_t scales_b;
    cudaStream_t stream;
};

void perf_launch(void* raw) {
    auto* ctx   = static_cast<PerfCtx*>(raw);
    const int i = ctx->cursor % ctx->copies;
    ctx->cursor += ctx->stride;
    auto* codes  = ctx->codes + static_cast<std::size_t>(i) * ctx->codes_b;
    auto* scales = ctx->scales + static_cast<std::size_t>(i) * ctx->scales_b;
    if (ctx->fp4) {
        ninfer::ops::mx::mxfp4_linear(ctx->q, ctx->s, ctx->m, ctx->k, codes, scales, ctx->n,
                                      ctx->out, ctx->n, ninfer::ops::mx::OutDType::BF16,
                                      ctx->workspace, ctx->stream);
    } else {
        ninfer::ops::mx::mxfp8_linear(ctx->q, ctx->s, ctx->m, ctx->k, codes, scales, ctx->n,
                                      ctx->groups, ctx->out,
                                      static_cast<std::int64_t>(ctx->groups) * ctx->n,
                                      ninfer::ops::mx::OutDType::BF16, ctx->workspace, ctx->stream);
    }
}

float elapsed_graph(PerfCtx& ctx, int launches) {
    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) return elapsed_ms(perf_launch, &ctx, 1, launches);
    ctx.stream = stream;
    ctx.cursor = 0;
    ctx.stride = 1;
    perf_launch(&ctx);
    cudaStreamSynchronize(stream);
    ctx.cursor        = 0;
    cudaGraph_t graph = nullptr;
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) != cudaSuccess ||
        ([&]() {
            for (int i = 0; i < launches; ++i) perf_launch(&ctx);
            return cudaStreamEndCapture(stream, &graph);
        })() != cudaSuccess) {
        cudaStreamDestroy(stream);
        ctx.stream = nullptr;
        ctx.cursor = 0;
        return elapsed_ms(perf_launch, &ctx, 1, launches);
    }
    cudaGraphExec_t exec = nullptr;
    if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) {
        cudaGraphDestroy(graph);
        cudaStreamDestroy(stream);
        ctx.stream = nullptr;
        return elapsed_ms(perf_launch, &ctx, 1, launches);
    }
    cudaGraphLaunch(exec, stream);
    cudaStreamSynchronize(stream);
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    constexpr int kReps = 3;
    cudaEventRecord(start, stream);
    for (int rep = 0; rep < kReps; ++rep) cudaGraphLaunch(exec, stream);
    cudaEventRecord(stop, stream);
    cudaEventSynchronize(stop);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    ctx.stream = nullptr;
    return ms / static_cast<float>(kReps * launches);
}

void report_linear_perf(const char* name, bool fp4, int m, int n, int k, int groups) {
    const int n_total = n * groups;
    const int k_total = k * groups;
    int dev = 0, l2 = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev);
    const std::size_t one_codes =
        fp4 ? static_cast<std::size_t>(n_total) * static_cast<std::size_t>(k / 2)
            : static_cast<std::size_t>(n_total) * static_cast<std::size_t>(k);
    const std::size_t one_scales =
        fp4 ? static_cast<std::size_t>(n_total) * static_cast<std::size_t>(k / 32)
            : static_cast<std::size_t>(n_total / 32) * static_cast<std::size_t>(k / 32);
    const std::size_t one  = one_codes + one_scales;
    const std::size_t need = std::max<std::size_t>(static_cast<std::size_t>(l2) * 4, one);
    int copies             = static_cast<int>((need + one - 1) / one);
    std::size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    const std::size_t budget = std::min<std::size_t>(
        static_cast<std::size_t>(2500) << 20, free_b > (static_cast<std::size_t>(512) << 20)
                                                  ? free_b - (static_cast<std::size_t>(512) << 20)
                                                  : free_b / 2);
    if (m < 32 && copies < 20 && static_cast<std::size_t>(20) * one <= budget) copies = 20;
    if (static_cast<std::size_t>(copies) * one > budget && one > 0) {
        copies = static_cast<int>(std::max<std::size_t>(budget / one, 1));
    }
    if (copies < 1) copies = 1;

    DeviceMem q(static_cast<std::size_t>(m) * k_total),
        s(static_cast<std::size_t>(m) * (k_total / 32));
    DeviceMem codes(static_cast<std::size_t>(copies) * one_codes),
        scales(static_cast<std::size_t>(copies) * one_scales),
        out(static_cast<std::size_t>(m) * n_total * 2);
    const std::size_t ws_bytes = ninfer::ops::mx::mx_decode_workspace(m, k, n, groups);
    DeviceMem ws(ws_bytes), sink(4);
    if (!q.p || !s.p || !codes.p || !scales.p || !out.p || (ws_bytes > 0 && !ws.p)) {
        std::cout << "PERF " << name << " m=" << m << " SKIP alloc copies=" << copies << '\n';
        return;
    }
    cudaMemset(q.p, 0x3c, static_cast<std::size_t>(m) * k_total);
    cudaMemset(s.p, 127, static_cast<std::size_t>(m) * (k_total / 32));
    cudaMemset(codes.p, 0x3c, static_cast<std::size_t>(copies) * one_codes);
    cudaMemset(scales.p, 127, static_cast<std::size_t>(copies) * one_scales);
    cudaMemset(sink.p, 0, 4);
    if (ws.p) cudaMemset(ws.p, 0, ws_bytes);

    PerfCtx ctx{m,
                k,
                n,
                groups,
                fp4,
                q.as<std::uint8_t>(),
                s.as<std::uint8_t>(),
                codes.as<std::uint8_t>(),
                scales.as<std::uint8_t>(),
                out.p,
                ws.p,
                copies,
                0,
                1,
                one_codes,
                one_scales,
                nullptr};
    const bool big  = m >= 256;
    ctx.stride      = big ? std::max(copies / 3, 1) : 1;
    const int warm  = big ? 1 : 1;
    const int iters = big ? 3 : std::max(copies, 20);
    ninfer::ops::mx::mx_stream_read(codes.p, static_cast<std::size_t>(copies) * one_codes,
                                    sink.as<unsigned>(), nullptr);
    cudaDeviceSynchronize();
    float loop_ms = 0.f;
    float ms      = 0.f;
    if (big) {
        ms      = elapsed_ms(perf_launch, &ctx, warm, iters);
        loop_ms = ms;
    } else {
        loop_ms    = elapsed_ms(perf_launch, &ctx, warm, iters);
        ctx.cursor = 0;
        ms         = elapsed_graph(ctx, iters);
    }
    const double weight  = static_cast<double>(one);
    const double tb      = weight / (static_cast<double>(ms) * 1.0e-3) / 1.0e12;
    const double loop_tb = weight / (static_cast<double>(loop_ms) * 1.0e-3) / 1.0e12;
    const double flops   = 2.0 * static_cast<double>(m) * n_total * k;
    const double tflops  = flops / (static_cast<double>(ms) * 1.0e-3) / 1.0e12;

    cudaMemset(sink.p, 0, 4);
    cudaDeviceSynchronize();
    cudaEvent_t rs, re;
    cudaEventCreate(&rs);
    cudaEventCreate(&re);
    cudaEventRecord(rs);
    ninfer::ops::mx::mx_stream_read(codes.p, static_cast<std::size_t>(copies) * one_codes,
                                    sink.as<unsigned>(), nullptr);
    cudaEventRecord(re);
    cudaEventSynchronize(re);
    float read_ms = 0.f;
    cudaEventElapsedTime(&read_ms, rs, re);
    cudaEventDestroy(rs);
    cudaEventDestroy(re);
    const double read_tb = (static_cast<double>(copies) * one_codes) /
                           (static_cast<double>(read_ms) * 1.0e-3) / 1.0e12;
    const double set_mb = static_cast<double>(copies) * static_cast<double>(one) / 1.0e6;
    std::cout << "PERF " << name << " m=" << m << " copies=" << copies << " setMB=" << set_mb
              << " wsB=" << ws_bytes << " graphN=" << (big ? 0 : iters) << " ms=" << ms
              << " TB/s=" << tb << " (" << (tb / 1.8 * 100.0) << "% of 1.8) loopTB/s=" << loop_tb
              << " readTB/s=" << read_tb << " TFLOP/s=" << tflops << '\n';
}

struct MoePerf {
    void* x;
    int* token;
    int* slot;
    float* route;
    const std::uint8_t** w1;
    const std::uint8_t** w3;
    const std::uint8_t** w2;
    float* y;
    void* ws;
};

void perf_moe(void* raw) {
    auto* ctx = static_cast<MoePerf*>(raw);
    cudaMemset(ctx->y, 0, 5120 * 4);
    ninfer::ops::mx::mxfp4_moe_ffn(ctx->x, 1, ctx->token, ctx->slot, ctx->route, 6, ctx->w1,
                                   ctx->w3, ctx->w2, 6, ctx->y, ctx->ws, nullptr);
}

void report_moe_perf() {
    std::vector<DeviceMem> slabs;
    std::vector<const std::uint8_t*> h1, h3, h2;
    for (int i = 0; i < 18; ++i) {
        slabs.emplace_back(ninfer::ops::mx::kMxfp4SlabBytes);
        cudaMemset(slabs.back().p, 0x30, ninfer::ops::mx::kMxfp4SlabBytes);
    }
    for (int i = 0; i < 6; ++i) {
        h1.push_back(slabs[i].as<std::uint8_t>());
        h3.push_back(slabs[6 + i].as<std::uint8_t>());
        h2.push_back(slabs[12 + i].as<std::uint8_t>());
    }
    DeviceMem x(5120 * 2), token(6 * 4), slot(6 * 4), route(6 * 4), y(5120 * 4);
    DeviceMem p1(6 * sizeof(void*)), p3(6 * sizeof(void*)), p2(6 * sizeof(void*));
    std::uint16_t one = f_to_bf16(0.5f);
    std::vector<std::uint16_t> hx(5120, one);
    int tokens[6]   = {0, 0, 0, 0, 0, 0};
    int slots[6]    = {0, 1, 2, 3, 4, 5};
    float routes[6] = {1, 1, 1, 1, 1, 1};
    cudaMemcpy(x.p, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(token.p, tokens, sizeof(tokens), cudaMemcpyHostToDevice);
    cudaMemcpy(slot.p, slots, sizeof(slots), cudaMemcpyHostToDevice);
    cudaMemcpy(route.p, routes, sizeof(routes), cudaMemcpyHostToDevice);
    cudaMemcpy(p1.p, h1.data(), h1.size() * sizeof(void*), cudaMemcpyHostToDevice);
    cudaMemcpy(p3.p, h3.data(), h3.size() * sizeof(void*), cudaMemcpyHostToDevice);
    cudaMemcpy(p2.p, h2.data(), h2.size() * sizeof(void*), cudaMemcpyHostToDevice);
    const std::size_t ws_bytes = ninfer::ops::mx::mxfp4_moe_ffn_workspace(1, 6, 6);
    DeviceMem ws(ws_bytes);
    MoePerf ctx{x.p,
                token.as<int>(),
                slot.as<int>(),
                route.as<float>(),
                p1.as<const std::uint8_t*>(),
                p3.as<const std::uint8_t*>(),
                p2.as<const std::uint8_t*>(),
                y.as<float>(),
                ws.p};
    const float ms     = elapsed_ms(perf_moe, &ctx, 1, 4);
    const double bytes = 6.0 * 3.0 * (5898240.0 + 368640.0);
    const double tb    = bytes / (static_cast<double>(ms) * 1.0e-3) / 1.0e12;
    std::cout << "PERF moe T=1 pairs=6 ms=" << ms << " TB/s=" << tb << " (" << (tb / 1.8 * 100.0)
              << "% of 1.8) bytes=" << bytes << '\n';
}

} // namespace

// GEMV (M < 32) against the M >= 32 tiled/prefill kernel on the tiny-model
// shapes, including grouped wo_a and extents that are multiples of 32 but not
// of 64 or 128. The workspace is filled with 0xff so a dirty K-split counter
// cannot pass.
void run_gemv_vs_tiled(const LinearCase& shape, std::uint32_t seed) {
    const int groups     = shape.groups;
    const int n_total    = shape.n * groups;
    const int k_total    = shape.k * groups;
    const int mref       = 32;
    const std::size_t qn = static_cast<std::size_t>(mref) * k_total;
    const std::size_t sn = static_cast<std::size_t>(mref) * (k_total / 32);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> values(-2.f, 2.f);
    std::vector<std::uint16_t> x(qn);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = f_to_bf16(values(rng));
    std::vector<std::uint8_t> q(qn), s(sn);
    for (int row = 0; row < mref; ++row) {
        quant_row(x.data() + static_cast<std::size_t>(row) * k_total, k_total,
                  q.data() + static_cast<std::size_t>(row) * k_total,
                  s.data() + static_cast<std::size_t>(row) * (k_total / 32));
    }
    std::size_t code_bytes, scale_bytes;
    if (shape.fp4) {
        code_bytes  = static_cast<std::size_t>(n_total) * (shape.k / 2);
        scale_bytes = static_cast<std::size_t>(n_total) * (shape.k / 32);
    } else {
        code_bytes  = static_cast<std::size_t>(n_total) * shape.k;
        scale_bytes = static_cast<std::size_t>(n_total / 32) * (shape.k / 32);
    }
    std::vector<std::uint8_t> codes(code_bytes), scales(scale_bytes);
    std::uniform_int_distribution<int> bytes(0, 255);
    std::uniform_int_distribution<int> exp_dist(-8, 2);
    for (auto& byte : codes) {
        byte = static_cast<std::uint8_t>(bytes(rng));
        if (!shape.fp4 && (byte == 0x7f || byte == 0xff)) byte = 0x3c;
    }
    for (auto& byte : scales) byte = static_cast<std::uint8_t>(exp_dist(rng) + 127);

    DeviceMem dq(q.size()), ds(s.size()), dc(codes.size()), dsc(scales.size());
    cudaMemcpy(dq.p, q.data(), q.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(ds.p, s.data(), s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dc.p, codes.data(), codes.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dsc.p, scales.data(), scales.size(), cudaMemcpyHostToDevice);

    DeviceMem y32_ref(static_cast<std::size_t>(mref) * n_total * 4);
    DeviceMem y16_ref(static_cast<std::size_t>(mref) * n_total * 2);
    DeviceMem y32(static_cast<std::size_t>(16) * n_total * 4);
    DeviceMem y16(static_cast<std::size_t>(16) * n_total * 2);
    const std::size_t ws_bytes = ninfer::ops::mx::mx_decode_workspace(16, shape.k, shape.n, groups);
    DeviceMem ws(ws_bytes);
    auto launch = [&](int m, void* out, ninfer::ops::mx::OutDType dt, void* workspace) {
        if (shape.fp4) {
            ninfer::ops::mx::mxfp4_linear(dq.as<std::uint8_t>(), ds.as<std::uint8_t>(), m, shape.k,
                                          dc.as<std::uint8_t>(), dsc.as<std::uint8_t>(), shape.n,
                                          out, n_total, dt, workspace, nullptr);
        } else {
            ninfer::ops::mx::mxfp8_linear(dq.as<std::uint8_t>(), ds.as<std::uint8_t>(), m, shape.k,
                                          dc.as<std::uint8_t>(), dsc.as<std::uint8_t>(), shape.n,
                                          groups, out, n_total, dt, workspace, nullptr);
        }
    };
    cudaMemset(y32_ref.p, 0, static_cast<std::size_t>(mref) * n_total * 4);
    cudaMemset(y16_ref.p, 0, static_cast<std::size_t>(mref) * n_total * 2);
    launch(mref, y32_ref.p, ninfer::ops::mx::OutDType::FP32, nullptr);
    launch(mref, y16_ref.p, ninfer::ops::mx::OutDType::BF16, nullptr);
    cudaError_t sync = cudaDeviceSynchronize();
    if (sync != cudaSuccess) {
        expect(false, std::string(shape.name) + " tiled cuda " + cudaGetErrorString(sync));
        return;
    }
    std::vector<float> ref32(static_cast<std::size_t>(mref) * n_total);
    std::vector<std::uint16_t> ref16(ref32.size());
    cudaMemcpy(ref32.data(), y32_ref.p, ref32.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(ref16.data(), y16_ref.p, ref16.size() * 2, cudaMemcpyDeviceToHost);

    const int ms[] = {1, 8, 16};
    for (int m : ms) {
        if (ws.p) cudaMemset(ws.p, 0xff, ws_bytes);
        cudaMemset(y32.p, 0, static_cast<std::size_t>(m) * n_total * 4);
        cudaMemset(y16.p, 0, static_cast<std::size_t>(m) * n_total * 2);
        launch(m, y32.p, ninfer::ops::mx::OutDType::FP32, ws.p);
        launch(m, y16.p, ninfer::ops::mx::OutDType::BF16, ws.p);
        sync = cudaDeviceSynchronize();
        if (sync != cudaSuccess) {
            expect(false, std::string(shape.name) + " gemv cuda " + cudaGetErrorString(sync));
            return;
        }
        std::vector<float> got32(static_cast<std::size_t>(m) * n_total);
        std::vector<std::uint16_t> got16(got32.size());
        cudaMemcpy(got32.data(), y32.p, got32.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(got16.data(), y16.p, got16.size() * 2, cudaMemcpyDeviceToHost);
        int ulp_bad        = 0;
        int fp_bad         = 0;
        const int col_step = (n_total > 512) ? (n_total / 32) : 1;
        for (int row = 0; row < m; ++row) {
            for (int col = 0; col < n_total; ++col) {
                const std::size_t i = static_cast<std::size_t>(row) * n_total + col;
                const int ulp       = bf16_ulps(got16[i], ref16[i]);
                if (ulp > 1) {
                    // A cancelled residual can sit many bf16 ulps apart while both
                    // fp32 results are inside the dot bound. That is split-K versus
                    // the long tiled sum, not a wrong tile.
                    const int group  = col / shape.n;
                    const int local  = col - group * shape.n;
                    const DotRef dot = ref_dot(q.data(), s.data(), k_total, k_total / 32, row,
                                               group * shape.k, shape.k, codes.data(),
                                               scales.data(), group * shape.n + local, shape.fp4);
                    const double lim = 2.0e-6 * dot.l1 + 1.0e-6;
                    if (std::abs(static_cast<double>(got32[i]) - dot.y) > lim) ++ulp_bad;
                }
                if ((col % col_step) != 0) continue;
                const double diff = std::abs(static_cast<double>(got32[i]) - ref32[i]);
                if (diff <= 1.0e-5) continue;
                const int group  = col / shape.n;
                const int local  = col - group * shape.n;
                const DotRef dot = ref_dot(q.data(), s.data(), k_total, k_total / 32, row,
                                           group * shape.k, shape.k, codes.data(), scales.data(),
                                           group * shape.n + local, shape.fp4);
                if (std::abs(static_cast<double>(got32[i]) - dot.y) > 2.0e-6 * dot.l1 + 1.0e-6)
                    ++fp_bad;
            }
        }
        std::cout << "  " << shape.name << " m=" << m << " vs tiled ulp_bad=" << ulp_bad
                  << " fp_bad=" << fp_bad << '\n';
        expect(ulp_bad == 0 && fp_bad == 0,
               std::string(shape.name) + " m=" + std::to_string(m) + " gemv==tiled");
    }
}

int main() {
    if (select_sm120() < 0) {
        std::cout << "SKIP no SM120 device\n";
        return 77;
    }
    test_act_quant();
    const LinearCase tiles[] = {
        {"tile-fp8", false, 1, 64, 128, 1},   {"tile-fp8", false, 4, 64, 128, 1},
        {"tile-fp8", false, 8, 64, 128, 1},   {"tile-fp8", false, 64, 64, 128, 1},
        {"tile-fp8", false, 256, 64, 128, 1}, {"tile-fp4", true, 1, 64, 128, 1},
        {"tile-fp4", true, 8, 64, 128, 1},    {"tile-fp4", true, 64, 64, 128, 1},
    };
    std::uint32_t seed = 0x5A17u;
    for (const auto& tile : tiles) run_linear(tile, seed++);

    const int ms[]            = {1, 4, 8, 64, 256};
    const LinearCase shapes[] = {
        {"fp4-2304x5120", true, 0, 2304, 5120, 1},  {"fp4-5120x2304", true, 0, 5120, 2304, 1},
        {"fp8-1280x5120", false, 0, 1280, 5120, 1}, {"fp8-32768x1280", false, 0, 32768, 1280, 1},
        {"fp8-512x5120", false, 0, 512, 5120, 1},   {"fp8-5120x8192", false, 0, 5120, 8192, 1},
        {"fp8-wo-a", false, 0, 1024, 4096, 8},      {"fp8-2304x5120", false, 0, 2304, 5120, 1},
        {"fp8-5120x2304", false, 0, 5120, 2304, 1},
    };
    for (auto shape : shapes) {
        for (int m : ms) {
            shape.m = m;
            run_linear(shape, seed++);
        }
    }
    const LinearCase tiny[] = {
        {"tiny-wq-a", false, 0, 64, 256, 1},       {"tiny-wq-b", false, 0, 512, 64, 1},
        {"tiny-wkv", false, 0, 128, 256, 1},       {"tiny-wo-a", false, 0, 64, 256, 2},
        {"tiny-wo-b", false, 0, 256, 128, 1},      {"tiny-index-wq-b", false, 0, 256, 64, 1},
        {"tiny-shared-w1", false, 0, 128, 256, 1}, {"tiny-shared-w2", false, 0, 256, 128, 1},
        {"tiny-main-proj", false, 0, 256, 768, 1}, {"tiny-engram-wkv", false, 0, 1280, 6144, 1},
        {"tiny-fp4-w1", true, 0, 128, 256, 1},     {"tiny-fp4-w2", true, 0, 256, 128, 1},
        {"tiny-odd-96", false, 0, 96, 96, 1},      {"tiny-odd-32x160", false, 0, 32, 160, 1},
        {"tiny-odd-160x96", false, 0, 160, 96, 1}, {"tiny-odd-grouped", false, 0, 96, 160, 2},
        {"tiny-odd-fp4", true, 0, 96, 160, 1},     {"tiny-odd-fp4-32", true, 0, 32, 64, 1},
    };
    for (const auto& shape : tiny) run_gemv_vs_tiled(shape, seed++);
    test_moe();
    test_shared();

    std::cout << "---- bandwidth / tensor-core ----\n";
    for (int m : {1, 4, 8}) {
        report_linear_perf("fp4-2304x5120", true, m, 2304, 5120, 1);
        report_linear_perf("fp4-5120x2304", true, m, 5120, 2304, 1);
        report_linear_perf("fp8-1280x5120", false, m, 1280, 5120, 1);
        report_linear_perf("fp8-32768x1280", false, m, 32768, 1280, 1);
        report_linear_perf("fp8-512x5120", false, m, 512, 5120, 1);
        report_linear_perf("fp8-5120x8192", false, m, 5120, 8192, 1);
        report_linear_perf("fp8-wo-a", false, m, 1024, 4096, 8);
        report_linear_perf("fp8-2304x5120", false, m, 2304, 5120, 1);
        report_linear_perf("fp8-5120x2304", false, m, 5120, 2304, 1);
    }
    for (int m : {64, 256, 2048}) {
        report_linear_perf("tc-fp4-2304x5120", true, m, 2304, 5120, 1);
        report_linear_perf("tc-fp4-5120x2304", true, m, 5120, 2304, 1);
    }
    report_moe_perf();
    std::cout << (fail_count ? "FAIL" : "OK") << " mx gpu failures=" << fail_count << '\n';
    return fail_count ? 1 : 0;
}
