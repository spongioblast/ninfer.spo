#include "ops/linear/mx/mx_moe_prefill.cuh"
#include "ops/linear/mx/mx_ops.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

namespace {

int g_fails = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::cout << "FAIL " << what << '\n';
        ++g_fails;
    }
}

__host__ __device__ std::uint8_t slab_byte(int slot, int which, std::size_t off) {
    std::uint32_t x = static_cast<std::uint32_t>(slot) * 0x9E3779B9u ^
                      static_cast<std::uint32_t>(which) * 0x85EBCA6Bu ^
                      static_cast<std::uint32_t>(off) * 0xC2B2AE35u;
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    std::uint8_t b = static_cast<std::uint8_t>(x);
    if (off >= 5898240u) b = static_cast<std::uint8_t>((b & 3u) + 124u);
    return b;
}

__global__ void fill_slab_kernel(std::uint8_t* dst, int slot, int which, std::size_t n) {
    const std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        dst[i] = slab_byte(slot, which, i);
    }
}

struct Mem {
    void* p = nullptr;
    explicit Mem(std::size_t bytes = 0) {
        if (bytes > 0) {
            if (cudaMalloc(&p, bytes) != cudaSuccess) p = nullptr;
        }
    }
    ~Mem() {
        if (p) cudaFree(p);
    }
    Mem(Mem&& other) noexcept : p(other.p) { other.p = nullptr; }
    Mem& operator=(Mem&& other) noexcept {
        if (this != &other) {
            if (p) cudaFree(p);
            p       = other.p;
            other.p = nullptr;
        }
        return *this;
    }
    Mem(const Mem&)       = delete;
    template <typename T>
    T* as() const {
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
    if ((bits & 0x7fffffffu) > 0x7f800000u) return static_cast<std::uint16_t>((bits >> 16) | 0x0040u);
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
    unsigned char exp      = static_cast<unsigned char>((((bits >> 52) & 0x7ffu) - 1023u + 7u));
    unsigned char mantissa = static_cast<unsigned char>((bits >> (53 - 4)) & 7u);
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
        if (round > (kHalfUlp << shift) || (round == (kHalfUlp << shift) && (result & 1u)))
            result = static_cast<unsigned char>(result + 1);
    }
    return static_cast<std::uint8_t>(result | sign);
}

std::uint8_t f32_to_e4m3(float value) {
    const float clamped = std::min(std::max(value, -448.f), 448.f);
    return f64_to_e4m3(static_cast<double>(clamped));
}

void quant_row(const std::uint16_t* row, int k, std::uint8_t* q, std::uint8_t* s) {
    const float inv448 = 1.0f / 448.0f;
    for (int block = 0; block < k / 32; ++block) {
        float amax = 0.f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(bf16_to_f(row[block * 32 + j])));
        amax = std::max(amax, 1.0e-4f);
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
        for (int j = 0; j < 32; ++j)
            q[block * 32 + j] = f32_to_e4m3(bf16_to_f(row[block * 32 + j]) * inv_s);
    }
}

const float* e4m3_lut() {
    static float table[256];
    static int ready = 0;
    if (!ready) {
        for (int i = 0; i < 256; ++i) table[i] = e4m3_to_f(static_cast<std::uint8_t>(i));
        ready = 1;
    }
    return table;
}

const float* e2m1_lut() {
    static float table[16];
    static int ready = 0;
    if (!ready) {
        for (int i = 0; i < 16; ++i) table[i] = e2m1_to_f(static_cast<unsigned>(i));
        ready = 1;
    }
    return table;
}

const float* ue8_lut() {
    static float table[256];
    static int ready = 0;
    if (!ready) {
        for (int i = 0; i < 256; ++i) table[i] = ue8_to_f(static_cast<unsigned>(i));
        ready = 1;
    }
    return table;
}

double dot_fp4(const float* a, const std::uint8_t* s, int k, int n_index, const std::uint8_t* slab) {
    const float* be            = e2m1_lut();
    const float* ue            = ue8_lut();
    const int blocks           = k / 32;
    const std::uint8_t* scales = slab + 5898240 + static_cast<std::size_t>(n_index) * blocks;
    const std::uint8_t* row    = slab + static_cast<std::size_t>(n_index) * (k / 2);
    double acc                 = 0.0;
    for (int block = 0; block < blocks; ++block) {
        double partial            = 0.0;
        const float* ab           = a + block * 32;
        const std::uint8_t* bytes = row + block * 16;
        for (int j = 0; j < 16; ++j) {
            const unsigned packed = bytes[j];
            partial += static_cast<double>(ab[2 * j]) * be[packed & 0xfu];
            partial += static_cast<double>(ab[2 * j + 1]) * be[packed >> 4];
        }
        acc += partial * static_cast<double>(ue[s[block]]) * static_cast<double>(ue[scales[block]]);
    }
    return acc;
}

float silu(float x) { return x / (1.f + std::exp(-x)); }

struct Routing {
    std::vector<int> token;
    std::vector<int> slot;
    std::vector<float> route;
};

Routing make_uniform(int tokens, int topk, int slots, std::uint32_t seed) {
    Routing out;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> weights(0.05f, 0.4f);
    for (int t = 0; t < tokens; ++t) {
        int cursor = static_cast<int>((static_cast<std::uint32_t>(t) * 13u + seed) %
                                      static_cast<std::uint32_t>(std::max(slots, 1)));
        for (int r = 0; r < topk; ++r) {
            out.token.push_back(t);
            out.slot.push_back(cursor % slots);
            out.route.push_back(weights(rng));
            cursor += 67;
        }
    }
    return out;
}

Routing make_zipf(int tokens, int topk, int slots) {
    Routing out;
    std::mt19937 rng(11u);
    std::uniform_real_distribution<float> unit(0.f, 1.f);
    std::uniform_real_distribution<float> weights(0.05f, 0.4f);
    std::vector<double> mass(static_cast<std::size_t>(slots));
    double sum = 0.0;
    for (int i = 0; i < slots; ++i) {
        mass[static_cast<std::size_t>(i)] = 1.0 / static_cast<double>(i + 1);
        sum += mass[static_cast<std::size_t>(i)];
    }
    for (int t = 0; t < tokens; ++t) {
        std::vector<int> chosen;
        while (static_cast<int>(chosen.size()) < topk) {
            double draw = unit(rng) * sum;
            int slot    = slots - 1;
            for (int i = 0; i < slots; ++i) {
                draw -= mass[static_cast<std::size_t>(i)];
                if (draw <= 0.0) {
                    slot = i;
                    break;
                }
            }
            if (std::find(chosen.begin(), chosen.end(), slot) != chosen.end()) continue;
            chosen.push_back(slot);
        }
        for (int slot : chosen) {
            out.token.push_back(t);
            out.slot.push_back(slot);
            out.route.push_back(weights(rng));
        }
    }
    return out;
}

struct Tables {
    std::vector<Mem> slabs;
    Mem w1;
    Mem w3;
    Mem w2;
    int physical = 0;
    bool ok      = false;
};

Tables make_tables(int logical, int physical) {
    Tables tables;
    tables.physical = physical;
    const std::size_t bytes = 6266880;
    tables.slabs.reserve(static_cast<std::size_t>(physical) * 3);
    std::vector<const std::uint8_t*> h1(static_cast<std::size_t>(logical));
    std::vector<const std::uint8_t*> h3(static_cast<std::size_t>(logical));
    std::vector<const std::uint8_t*> h2(static_cast<std::size_t>(logical));
    for (int slot = 0; slot < physical; ++slot) {
        for (int which = 0; which < 3; ++which) {
            tables.slabs.emplace_back(bytes);
            if (!tables.slabs.back().p) return tables;
            fill_slab_kernel<<<80, 256>>>(tables.slabs.back().as<std::uint8_t>(), slot, which, bytes);
        }
    }
    if (cudaDeviceSynchronize() != cudaSuccess) return tables;
    for (int slot = 0; slot < logical; ++slot) {
        const int src = slot % physical;
        h1[static_cast<std::size_t>(slot)] = tables.slabs[static_cast<std::size_t>(src) * 3].as<std::uint8_t>();
        h3[static_cast<std::size_t>(slot)] =
            tables.slabs[static_cast<std::size_t>(src) * 3 + 1].as<std::uint8_t>();
        h2[static_cast<std::size_t>(slot)] =
            tables.slabs[static_cast<std::size_t>(src) * 3 + 2].as<std::uint8_t>();
    }
    tables.w1 = Mem(sizeof(void*) * static_cast<std::size_t>(logical));
    tables.w3 = Mem(sizeof(void*) * static_cast<std::size_t>(logical));
    tables.w2 = Mem(sizeof(void*) * static_cast<std::size_t>(logical));
    if (!tables.w1.p || !tables.w3.p || !tables.w2.p) return tables;
    cudaMemcpy(tables.w1.p, h1.data(), h1.size() * sizeof(void*), cudaMemcpyHostToDevice);
    cudaMemcpy(tables.w3.p, h3.data(), h3.size() * sizeof(void*), cudaMemcpyHostToDevice);
    cudaMemcpy(tables.w2.p, h2.data(), h2.size() * sizeof(void*), cudaMemcpyHostToDevice);
    tables.ok = cudaGetLastError() == cudaSuccess;
    return tables;
}

void check_reference(const char* name, const Routing& routing, int tokens, int slots,
                     const std::uint16_t* x, const std::vector<float>& got, int physical) {
    constexpr int kH = 5120;
    constexpr int kI = 2304;
    std::vector<int> cols;
    for (int c = 0; c < 16; ++c) cols.push_back(c);
    cols.push_back(64);
    cols.push_back(kH - 2);
    cols.push_back(kH - 1);
    std::vector<char> want(static_cast<std::size_t>(tokens), 0);
    want[0] = 1;
    if (tokens > 1) want[1] = 1;
    if (tokens <= 16) std::fill(want.begin(), want.end(), 1);

    std::vector<std::uint8_t> q(kH), s(kH / 32), hq(kI), hs(kI / 32);
    std::vector<float> aq(kH), ah(kI);
    std::vector<std::uint16_t> h(kI);
    const float* ae = e4m3_lut();
    std::vector<std::vector<std::uint8_t>> slabs(static_cast<std::size_t>(physical) * 3);
    auto slab_at = [&](int slot, int which) -> const std::uint8_t* {
        const std::size_t index = static_cast<std::size_t>(slot) * 3 + which;
        if (slabs[index].empty()) {
            slabs[index].resize(6266880);
            for (std::size_t i = 0; i < slabs[index].size(); ++i)
                slabs[index][i] = slab_byte(slot, which, i);
        }
        return slabs[index].data();
    };
    double max_rel = 0.0;
    int bad         = 0;
    int checked     = 0;
    std::vector<double> y(static_cast<std::size_t>(tokens) * kH, 0.0);
    for (std::size_t pair = 0; pair < routing.token.size(); ++pair) {
        const int token = routing.token[pair];
        if (!want[static_cast<std::size_t>(token)]) continue;
        const int slot = routing.slot[pair] % physical;
        quant_row(x + static_cast<std::size_t>(token) * kH, kH, q.data(), s.data());
        for (int i = 0; i < kH; ++i) aq[static_cast<std::size_t>(i)] = ae[q[static_cast<std::size_t>(i)]];
        const std::uint8_t* w1 = slab_at(slot, 0);
        const std::uint8_t* w3 = slab_at(slot, 1);
        for (int col = 0; col < kI; ++col) {
            const double gate = dot_fp4(aq.data(), s.data(), kH, col, w1);
            const double up   = dot_fp4(aq.data(), s.data(), kH, col, w3);
            float g = bf16_to_f(f_to_bf16(static_cast<float>(gate)));
            float u = bf16_to_f(f_to_bf16(static_cast<float>(up)));
            u       = std::min(std::max(u, -10.f), 10.f);
            g       = std::min(g, 10.f);
            h[static_cast<std::size_t>(col)] = f_to_bf16(silu(g) * u * routing.route[pair]);
        }
        quant_row(h.data(), kI, hq.data(), hs.data());
        for (int i = 0; i < kI; ++i) ah[static_cast<std::size_t>(i)] = ae[hq[static_cast<std::size_t>(i)]];
        const std::uint8_t* w2 = slab_at(slot, 2);
        for (int col : cols) {
            const double out = dot_fp4(ah.data(), hs.data(), kI, col, w2);
            y[static_cast<std::size_t>(token) * kH + col] +=
                bf16_to_f(f_to_bf16(static_cast<float>(out)));
        }
    }
    for (int token = 0; token < tokens; ++token) {
        if (!want[static_cast<std::size_t>(token)]) continue;
        for (int col : cols) {
            const std::size_t index = static_cast<std::size_t>(token) * kH + col;
            const double ref        = y[index];
            const double err        = std::abs(static_cast<double>(got[index]) - ref);
            const double denom      = std::max(std::abs(ref), 1.0e-5);
            max_rel                 = std::max(max_rel, err / denom);
            if (err > 2.0e-3 + 2.0e-3 * std::abs(ref)) ++bad;
            ++checked;
        }
    }
    std::cout << "  " << name << " max_rel=" << max_rel << " bad=" << bad << " checked=" << checked
              << '\n';
    expect(bad == 0, name);
}

bool launch_public(const Routing& routing, int tokens, int slots, const Mem& x, const Tables& tables,
                   Mem& y, Mem& workspace) {
    const int pairs = static_cast<int>(routing.token.size());
    Mem d_token(sizeof(int) * routing.token.size());
    Mem d_slot(sizeof(int) * routing.slot.size());
    Mem d_route(sizeof(float) * routing.route.size());
    if (!d_token.p || !d_slot.p || !d_route.p || !y.p || !workspace.p) return false;
    cudaMemcpy(d_token.p, routing.token.data(), sizeof(int) * routing.token.size(),
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_slot.p, routing.slot.data(), sizeof(int) * routing.slot.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_route.p, routing.route.data(), sizeof(float) * routing.route.size(),
               cudaMemcpyHostToDevice);
    cudaMemset(y.p, 0, static_cast<std::size_t>(tokens) * 5120 * sizeof(float));
    ninfer::ops::mx::mxfp4_moe_ffn(x.p, tokens, d_token.as<int>(), d_slot.as<int>(), d_route.as<float>(),
                                   pairs, tables.w1.as<const std::uint8_t*>(),
                                   tables.w3.as<const std::uint8_t*>(), tables.w2.as<const std::uint8_t*>(),
                                   slots, y.as<float>(), workspace.p, nullptr);
    return cudaDeviceSynchronize() == cudaSuccess && cudaGetLastError() == cudaSuccess;
}

void run_case(const char* name, int tokens, int slots, int physical, const Routing& routing,
              bool second_pass) {
    constexpr int kH = 5120;
    std::mt19937 rng(19u);
    std::uniform_real_distribution<float> values(-0.75f, 0.75f);
    std::vector<std::uint16_t> hx(static_cast<std::size_t>(tokens) * kH);
    for (auto& v : hx) v = f_to_bf16(values(rng));
    Mem x(hx.size() * sizeof(std::uint16_t));
    cudaMemcpy(x.p, hx.data(), hx.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice);
    Tables tables = make_tables(slots, physical);
    expect(tables.ok, "slab alloc");
    if (!tables.ok) return;
    const int pairs = static_cast<int>(routing.token.size());
    const std::size_t ws = ninfer::ops::mx::mxfp4_moe_ffn_workspace(tokens, pairs, slots);
    expect(ws > 0, "prefill workspace");
    Mem workspace(ws);
    Mem y(static_cast<std::size_t>(tokens) * kH * sizeof(float));
    if (!launch_public(routing, tokens, slots, x, tables, y, workspace)) {
        expect(false, name);
        return;
    }
    std::vector<float> got(static_cast<std::size_t>(tokens) * kH);
    cudaMemcpy(got.data(), y.p, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
    check_reference(name, routing, tokens, slots, hx.data(), got, physical);
    if (!second_pass) return;
    Mem y2(static_cast<std::size_t>(tokens) * kH * sizeof(float));
    expect(launch_public(routing, tokens, slots, x, tables, y2, workspace), "second launch");
    std::vector<float> got2(got.size());
    cudaMemcpy(got2.data(), y2.p, got2.size() * sizeof(float), cudaMemcpyDeviceToHost);
    int differ = 0;
    for (std::size_t i = 0; i < got.size(); ++i)
        if (got[i] != got2[i]) ++differ;
    std::cout << "  " << name << " determinism mismatches=" << differ << '\n';
    expect(differ == 0, "deterministic combine");
}

int bf16_ulps(float a, float b) {
    const std::uint16_t ha = f_to_bf16(a);
    const std::uint16_t hb = f_to_bf16(b);
    if ((ha & 0x7fffu) == 0 && (hb & 0x7fffu) == 0) return 0;
    if ((ha >> 15) != (hb >> 15)) return 999;
    return std::abs(static_cast<int>(ha & 0x7fffu) - static_cast<int>(hb & 0x7fffu));
}

void compare_decode(int tokens, int slots) {
    constexpr int kH    = 5120;
    constexpr int kTopk = 2;
    const Routing routing = make_uniform(tokens, kTopk, slots, 3u);
    const int pairs       = static_cast<int>(routing.token.size());
    std::mt19937 rng(23u);
    std::uniform_real_distribution<float> values(-0.5f, 0.5f);
    std::vector<std::uint16_t> hx(static_cast<std::size_t>(tokens) * kH);
    for (auto& v : hx) v = f_to_bf16(values(rng));
    Mem x(hx.size() * sizeof(std::uint16_t));
    cudaMemcpy(x.p, hx.data(), hx.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice);
    Tables tables = make_tables(slots, slots);
    expect(tables.ok, "decode slabs");
    if (!tables.ok) return;
    Mem d_token(sizeof(int) * routing.token.size());
    Mem d_slot(sizeof(int) * routing.slot.size());
    Mem d_route(sizeof(float) * routing.route.size());
    cudaMemcpy(d_token.p, routing.token.data(), sizeof(int) * routing.token.size(),
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_slot.p, routing.slot.data(), sizeof(int) * routing.slot.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_route.p, routing.route.data(), sizeof(float) * routing.route.size(),
               cudaMemcpyHostToDevice);
    const std::size_t ws_d = ninfer::ops::mx::mxfp4_moe_ffn_workspace(tokens, pairs, slots);
    const std::size_t ws_p = ninfer::ops::mx::moe_prefill_workspace(tokens, pairs, slots);
    Mem work_d(ws_d);
    Mem work_p(ws_p);
    Mem y_d(static_cast<std::size_t>(tokens) * kH * sizeof(float));
    Mem y_p(static_cast<std::size_t>(tokens) * kH * sizeof(float));
    cudaMemset(y_d.p, 0, static_cast<std::size_t>(tokens) * kH * sizeof(float));
    cudaMemset(y_p.p, 0, static_cast<std::size_t>(tokens) * kH * sizeof(float));
    ninfer::ops::mx::mxfp4_moe_ffn(x.p, tokens, d_token.as<int>(), d_slot.as<int>(), d_route.as<float>(),
                                   pairs, tables.w1.as<const std::uint8_t*>(),
                                   tables.w3.as<const std::uint8_t*>(), tables.w2.as<const std::uint8_t*>(),
                                   slots, y_d.as<float>(), work_d.p, nullptr);
    ninfer::ops::mx::MoePrefillArgs prefill;
    prefill.x_bf16     = x.p;
    prefill.tokens     = tokens;
    prefill.pair_token = d_token.as<int>();
    prefill.pair_slot  = d_slot.as<int>();
    prefill.pair_route = d_route.as<float>();
    prefill.pairs      = pairs;
    prefill.w1         = tables.w1.as<const std::uint8_t*>();
    prefill.w3         = tables.w3.as<const std::uint8_t*>();
    prefill.w2         = tables.w2.as<const std::uint8_t*>();
    prefill.slots      = slots;
    prefill.y          = y_p.as<float>();
    prefill.workspace  = work_p.p;
    ninfer::ops::mx::launch_moe_prefill(prefill);
    expect(cudaDeviceSynchronize() == cudaSuccess, "decode compare sync");
    std::vector<float> a(static_cast<std::size_t>(tokens) * kH);
    std::vector<float> b = a;
    cudaMemcpy(a.data(), y_d.p, a.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(b.data(), y_p.p, b.size() * sizeof(float), cudaMemcpyDeviceToHost);
    int worst = 0;
    int over  = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const int ulp = bf16_ulps(a[i], b[i]);
        worst         = std::max(worst, ulp);
        if (ulp > 1) ++over;
    }
    std::cout << "  decode-vs-prefill worst_bf16_ulps=" << worst << " over=" << over << '\n';
    expect(worst <= 2 && over <= 2, "prefill stays within 2 bf16 ulps of decode");
}

float time_ms(const Routing& routing, int tokens, int slots, const Tables& tables, const Mem& x,
              Mem& y, Mem& workspace, int iters) {
    const int pairs = static_cast<int>(routing.token.size());
    Mem d_token(sizeof(int) * routing.token.size());
    Mem d_slot(sizeof(int) * routing.slot.size());
    Mem d_route(sizeof(float) * routing.route.size());
    cudaMemcpy(d_token.p, routing.token.data(), sizeof(int) * routing.token.size(),
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_slot.p, routing.slot.data(), sizeof(int) * routing.slot.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_route.p, routing.route.data(), sizeof(float) * routing.route.size(),
               cudaMemcpyHostToDevice);
    auto once = [&]() {
        cudaMemset(y.p, 0, static_cast<std::size_t>(tokens) * 5120 * sizeof(float));
        ninfer::ops::mx::mxfp4_moe_ffn(
            x.p, tokens, d_token.as<int>(), d_slot.as<int>(), d_route.as<float>(), pairs,
            tables.w1.as<const std::uint8_t*>(), tables.w3.as<const std::uint8_t*>(),
            tables.w2.as<const std::uint8_t*>(), slots, y.as<float>(), workspace.p, nullptr);
    };
    once();
    cudaDeviceSynchronize();
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    for (int i = 0; i < iters; ++i) once();
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return ms / static_cast<float>(iters);
}

void bench(int tokens, int logical, int physical, int copies) {
    constexpr int kTopk = 6;
    const double pairs  = static_cast<double>(tokens) * kTopk;
    const double flops  = 2.0 * pairs * (2.0 * 2304.0 * 5120.0 + 5120.0 * 2304.0);
    const double slab_mb = 6266880.0 * 3.0 * physical / 1.0e6;
    std::cout << "bench tokens=" << tokens << " logical_slots=" << logical
              << " distinct_experts=" << physical << " copies=" << copies
              << " one_copy_MB=" << slab_mb << '\n';
    Mem x(static_cast<std::size_t>(tokens) * 5120 * sizeof(std::uint16_t));
    cudaMemset(x.p, 0, static_cast<std::size_t>(tokens) * 5120 * sizeof(std::uint16_t));
    std::vector<Tables> sets;
    sets.reserve(static_cast<std::size_t>(copies));
    for (int c = 0; c < copies; ++c) {
        sets.push_back(make_tables(logical, physical));
        expect(sets.back().ok, "bench slabs");
        if (!sets.back().ok) return;
    }
    const Routing uniform = make_uniform(tokens, kTopk, logical, 5u);
    const Routing zipf    = make_zipf(tokens, kTopk, logical);
    const std::size_t ws  = ninfer::ops::mx::mxfp4_moe_ffn_workspace(
        tokens, static_cast<int>(uniform.token.size()), logical);
    Mem workspace(ws);
    Mem y(static_cast<std::size_t>(tokens) * 5120 * sizeof(float));
    if (!workspace.p || !y.p) {
        expect(false, "bench workspace");
        return;
    }
    const float uni = time_ms(uniform, tokens, logical, sets[0], x, y, workspace, 4);
    const float skew = time_ms(zipf, tokens, logical, sets[copies > 1 ? 1 : 0], x, y, workspace, 4);
    const double tflops_u = flops / (static_cast<double>(uni) * 1.0e-3) / 1.0e12;
    const double tflops_z = flops / (static_cast<double>(skew) * 1.0e-3) / 1.0e12;
    std::cout << "  uniform " << uni << " ms  " << tflops_u << " TFLOP/s\n";
    std::cout << "  zipf    " << skew << " ms  " << tflops_z << " TFLOP/s\n";
}

int select_sm120() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return -1;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return -1;
    if (prop.major != 12) {
        std::cout << "skip device " << prop.name << " sm=" << prop.major << prop.minor << '\n';
        return 77;
    }
    cudaSetDevice(0);
    std::cout << "device 0 " << prop.name << " sms=" << prop.multiProcessorCount << '\n';
    return 0;
}

} // namespace

int main() {
    std::cout.setf(std::ios::unitbuf);
    const int selected = select_sm120();
    if (selected != 0) return selected < 0 ? 77 : selected;

    Routing one = make_uniform(9, 6, 4, 1u);
    for (int& slot : one.slot) slot = 0;
    run_case("tokens=9 one-slot", 9, 4, 4, one, true);

    Routing scattered = make_uniform(9, 6, 16, 2u);
    run_case("tokens=9 empty-slots", 9, 16, 16, scattered, false);

    run_case("tokens=64", 64, 8, 8, make_uniform(64, 6, 8, 4u), true);
    run_case("tokens=512", 512, 8, 8, make_uniform(512, 6, 8, 6u), false);
    run_case("tokens=4096", 4096, 8, 8, make_uniform(4096, 6, 8, 8u), false);
    compare_decode(4, 3);

    // 384 full experts are 384 * 3 * 6.27 MB = 7.22 GB. 80 distinct experts are 1.50 GB.
    // Logical slots alias onto those slabs (about 4.8 slots per slab). A second copy does not fit
    // under 3 GB with the activation workspace, so the timed loop re-reads the same 1.50 GB set.
    bench(4096, 384, 80, 1);
    bench(512, 384, 80, 1);
    std::cout << (g_fails ? "FAILED " : "ok ") << g_fails << '\n';
    return g_fails ? 1 : 0;
}
