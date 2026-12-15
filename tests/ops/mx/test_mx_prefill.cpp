#include "ops/linear/mx/mx_ops.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

int fails = 0;

void expect(bool ok, const std::string& label) {
    std::cout << (ok ? "PASS " : "FAIL ") << label << '\n';
    if (!ok) ++fails;
}

float bits_to_f(std::uint32_t bits) {
    float value;
    std::memcpy(&value, &bits, 4);
    return value;
}

float bf16_to_f(std::uint16_t h) { return bits_to_f(static_cast<std::uint32_t>(h) << 16); }

std::uint16_t f_to_bf16(float value) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, 4);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return static_cast<std::uint16_t>((bits >> 16) | 0x40u);
    const std::uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return static_cast<std::uint16_t>(bits >> 16);
}

float ue8(unsigned byte) { return bits_to_f((byte & 0xffu) << 23); }

float e2m1(unsigned nibble) {
    static const float kMag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const float mag            = kMag[nibble & 7u];
    return (nibble & 8u) ? -mag : mag;
}

float e4m3(std::uint8_t code) {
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

std::uint8_t f64_e4m3(double value) {
    std::uint64_t bits;
    std::memcpy(&bits, &value, 8);
    constexpr std::uint64_t kHalf = 1ull << (53 - 4 - 1);
    constexpr std::uint64_t kDen  = 0x3F50000000000000ull;
    constexpr std::uint64_t kOver = 0x407D000000000000ull;
    constexpr std::uint64_t kNorm = 0x3F90000000000000ull;
    constexpr std::uint64_t kInf  = 0x7FF0000000000000ull;
    const unsigned sign           = static_cast<unsigned>((bits >> 63) << 7);
    unsigned char exp = static_cast<unsigned char>((((bits >> 52) & 0x7ffu) - 1023u + 7u));
    unsigned char man = static_cast<unsigned char>((bits >> (53 - 4)) & 7u);
    const std::uint64_t abs = bits & 0x7fffffffffffffffull;
    unsigned char out       = 0;
    if (abs <= kDen)
        out = 0;
    else if (abs > kInf)
        out = 0x7f;
    else if (abs > kOver)
        out = 0x7e;
    else if (abs >= kNorm) {
        out                       = static_cast<unsigned char>((exp << 3) | man);
        const std::uint64_t round = bits & ((kHalf << 1) - 1ull);
        if (round > kHalf || (round == kHalf && (man & 1u))) out = static_cast<unsigned char>(out + 1);
    } else {
        const unsigned char shift = static_cast<unsigned char>(1u - exp);
        man |= static_cast<unsigned char>(1u << 3);
        out                       = static_cast<unsigned char>(man >> shift);
        const std::uint64_t round = (bits | (1ull << 52)) & ((kHalf << (shift + 1ull)) - 1ull);
        if (round > (kHalf << shift) || (round == (kHalf << shift) && (out & 1u)))
            out = static_cast<unsigned char>(out + 1);
    }
    return static_cast<std::uint8_t>(out | sign);
}

void quant_row(const std::uint16_t* row, int k, std::uint8_t* q, std::uint8_t* s) {
    for (int block = 0; block < k / 32; ++block) {
        float amax = 1.0e-4f;
        for (int j = 0; j < 32; ++j)
            amax = std::max(amax, std::fabs(bf16_to_f(row[block * 32 + j])));
        const float t = amax * (1.0f / 448.0f);
        std::uint32_t bits;
        std::memcpy(&bits, &t, 4);
        const unsigned ue = ((bits >> 23) & 0xffu) + ((bits & 0x7fffffu) != 0u);
        s[block]          = static_cast<std::uint8_t>(ue);
        const float inv   = bits_to_f(static_cast<std::uint32_t>(254u - ue) << 23);
        for (int j = 0; j < 32; ++j) {
            const float scaled = std::min(std::max(bf16_to_f(row[block * 32 + j]) * inv, -448.f), 448.f);
            q[block * 32 + j]  = f64_e4m3(scaled);
        }
    }
}

struct Dot {
    double y;
    double l1;
};

Dot dot_ref(const std::uint8_t* q, const std::uint8_t* s, int q_stride, int s_stride, int row,
            int k_off, int k, const std::uint8_t* codes, const std::uint8_t* scales, int n_index,
            bool fp4) {
    Dot out{0.0, 0.0};
    const int blocks = k / 32;
    for (int block = 0; block < blocks; ++block) {
        double partial = 0.0;
        double abs_sum = 0.0;
        for (int j = 0; j < 32; ++j) {
            const double a = e4m3(q[static_cast<std::size_t>(row) * q_stride + k_off + block * 32 + j]);
            double w;
            if (fp4) {
                const std::size_t byte =
                    static_cast<std::size_t>(n_index) * (k / 2) + (block * 32 + j) / 2;
                const unsigned nib =
                    ((block * 32 + j) & 1) ? (codes[byte] >> 4) : (codes[byte] & 0xfu);
                w = e2m1(nib);
            } else {
                w = e4m3(codes[static_cast<std::size_t>(n_index) * k + block * 32 + j]);
            }
            const double prod = a * w;
            partial += prod;
            abs_sum += std::fabs(prod);
        }
        const double sa = ue8(s[static_cast<std::size_t>(row) * s_stride + k_off / 32 + block]);
        const double sw =
            fp4 ? ue8(scales[static_cast<std::size_t>(n_index) * blocks + block])
                : ue8(scales[static_cast<std::size_t>(n_index / 32) * blocks + block]);
        out.y += partial * sa * sw;
        out.l1 += abs_sum * std::fabs(sa * sw);
    }
    return out;
}

int bf16_ulps(std::uint16_t a, std::uint16_t b) {
    if ((a & 0x7fffu) == 0 && (b & 0x7fffu) == 0) return 0;
    if ((a >> 15) != (b >> 15)) return 32;
    return std::abs(static_cast<int>(a & 0x7fffu) - static_cast<int>(b & 0x7fffu));
}

struct Buf {
    void* p = nullptr;
    explicit Buf(std::size_t n) {
        if (n && cudaMalloc(&p, n) != cudaSuccess) p = nullptr;
    }
    ~Buf() {
        if (p) cudaFree(p);
    }
    template <class T>
    T* as() {
        return static_cast<T*>(p);
    }
};

int pick_device() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return -1;
    for (int device = 0; device < count; ++device) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) continue;
        if (prop.major == 12) {
            cudaSetDevice(device);
            std::cout << "device " << device << " " << prop.name << " sms=" << prop.multiProcessorCount
                      << '\n';
            return device;
        }
    }
    return -1;
}

void check_case(bool fp4, int m, int n, int k, int groups, std::uint32_t seed) {
    const int n_total = n * groups;
    const int k_total = k * groups;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> values(-4.f, 4.f);
    std::uniform_int_distribution<int> bytes(0, 255);
    std::uniform_int_distribution<int> exps(-6, 2);
    std::vector<std::uint16_t> x(static_cast<std::size_t>(m) * k_total);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = f_to_bf16(values(rng));
    std::vector<std::uint8_t> q(x.size()), s(static_cast<std::size_t>(m) * (k_total / 32));
    for (int row = 0; row < m; ++row)
        quant_row(x.data() + static_cast<std::size_t>(row) * k_total, k_total,
                  q.data() + static_cast<std::size_t>(row) * k_total,
                  s.data() + static_cast<std::size_t>(row) * (k_total / 32));
    const std::size_t code_bytes =
        fp4 ? static_cast<std::size_t>(n_total) * (k / 2) : static_cast<std::size_t>(n_total) * k;
    const std::size_t scale_bytes = fp4 ? static_cast<std::size_t>(n_total) * (k / 32)
                                        : static_cast<std::size_t>(n_total / 32) * (k / 32);
    std::vector<std::uint8_t> codes(code_bytes), scales(scale_bytes);
    for (auto& byte : codes) {
        byte = static_cast<std::uint8_t>(bytes(rng));
        if (!fp4 && (byte == 0x7f || byte == 0xff)) byte = 0x38;
    }
    for (auto& byte : scales) byte = static_cast<std::uint8_t>(exps(rng) + 127);
    Buf dq(q.size()), ds(s.size()), dc(codes.size()), dsc(scales.size());
    cudaMemcpy(dq.p, q.data(), q.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(ds.p, s.data(), s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dc.p, codes.data(), codes.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dsc.p, scales.data(), scales.size(), cudaMemcpyHostToDevice);

    const int samples = std::min(m * n_total, 48);
    std::vector<int> rows, cols;
    std::uniform_int_distribution<int> row_dist(0, m - 1);
    std::uniform_int_distribution<int> col_dist(0, n_total - 1);
    if (m * n_total <= 48) {
        for (int row = 0; row < m; ++row)
            for (int col = 0; col < n_total; ++col) {
                rows.push_back(row);
                cols.push_back(col);
            }
    } else {
        for (int i = 0; i < samples; ++i) {
            rows.push_back(row_dist(rng));
            cols.push_back(col_dist(rng));
        }
    }
    auto run = [&](ninfer::ops::mx::OutDType dtype, const char* tag) {
        const bool bf16 = dtype == ninfer::ops::mx::OutDType::BF16;
        Buf out(static_cast<std::size_t>(m) * n_total * (bf16 ? 2 : 4));
        cudaMemset(out.p, 0, static_cast<std::size_t>(m) * n_total * (bf16 ? 2 : 4));
        if (fp4) {
            ninfer::ops::mx::mxfp4_linear(dq.as<std::uint8_t>(), ds.as<std::uint8_t>(), m, k,
                                          dc.as<std::uint8_t>(), dsc.as<std::uint8_t>(), n, out.p,
                                          n_total, dtype, nullptr, nullptr);
        } else {
            ninfer::ops::mx::mxfp8_linear(dq.as<std::uint8_t>(), ds.as<std::uint8_t>(), m, k,
                                          dc.as<std::uint8_t>(), dsc.as<std::uint8_t>(), n, groups,
                                          out.p, n_total, dtype, nullptr, nullptr);
        }
        const cudaError_t sync = cudaDeviceSynchronize();
        if (sync != cudaSuccess) {
            expect(false, std::string(tag) + " cuda " + cudaGetErrorString(sync));
            return;
        }
        int bad = 0, flips = 0;
        if (bf16) {
            std::vector<std::uint16_t> got(static_cast<std::size_t>(m) * n_total);
            cudaMemcpy(got.data(), out.p, got.size() * 2, cudaMemcpyDeviceToHost);
            for (std::size_t i = 0; i < rows.size(); ++i) {
                const int row = rows[i], col = cols[i], group = col / n, local = col - group * n;
                const Dot ref =
                    dot_ref(q.data(), s.data(), k_total, k_total / 32, row, group * k, k,
                            codes.data(), scales.data(), group * n + local, fp4);
                const auto rounded = f_to_bf16(static_cast<float>(ref.y));
                const int ulp =
                    bf16_ulps(got[static_cast<std::size_t>(row) * n_total + col], rounded);
                if (ulp == 1) ++flips;
                if (ulp > 1) ++bad;
            }
        } else {
            std::vector<float> got(static_cast<std::size_t>(m) * n_total);
            cudaMemcpy(got.data(), out.p, got.size() * 4, cudaMemcpyDeviceToHost);
            for (std::size_t i = 0; i < rows.size(); ++i) {
                const int row = rows[i], col = cols[i], group = col / n, local = col - group * n;
                const Dot ref =
                    dot_ref(q.data(), s.data(), k_total, k_total / 32, row, group * k, k,
                            codes.data(), scales.data(), group * n + local, fp4);
                const float got_f = got[static_cast<std::size_t>(row) * n_total + col];
                if (std::fabs(static_cast<double>(got_f) - ref.y) > 2.0e-6 * ref.l1 + 1.0e-30) {
                    if (bad < 3)
                        std::cout << "  bad r=" << row << " c=" << col << " got=" << got_f
                                  << " ref=" << ref.y << " l1=" << ref.l1 << '\n';
                    ++bad;
                }
            }
        }
        std::cout << "  " << (fp4 ? "fp4" : "fp8") << " m=" << m << " n=" << n << " k=" << k
                  << " g=" << groups << " " << tag << " bad=" << bad << " flips=" << flips
                  << " pts=" << rows.size() << '\n';
        expect(bad == 0, std::string(fp4 ? "fp4 " : "fp8 ") + tag + " m=" + std::to_string(m));
    };
    run(ninfer::ops::mx::OutDType::FP32, "fp32");
    run(ninfer::ops::mx::OutDType::BF16, "bf16");
}

float elapsed_ms(void (*fn)(void*), void* ctx, int warm, int iters) {
    for (int i = 0; i < warm; ++i) fn(ctx);
    cudaDeviceSynchronize();
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a);
    for (int i = 0; i < iters; ++i) fn(ctx);
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms / static_cast<float>(iters);
}

struct Perf {
    int m, n, k, groups, copies, cursor;
    bool fp4;
    std::uint8_t *q, *s, *codes, *scales;
    void* out;
    std::size_t code_bytes, scale_bytes;
    cudaStream_t stream;
};

void perf_launch(void* raw) {
    auto* ctx = static_cast<Perf*>(raw);
    const int i = ctx->cursor % ctx->copies;
    ++ctx->cursor;
    auto* codes  = ctx->codes + static_cast<std::size_t>(i) * ctx->code_bytes;
    auto* scales = ctx->scales + static_cast<std::size_t>(i) * ctx->scale_bytes;
    if (ctx->fp4) {
        ninfer::ops::mx::mxfp4_linear(ctx->q, ctx->s, ctx->m, ctx->k, codes, scales, ctx->n, ctx->out,
                                      ctx->n, ninfer::ops::mx::OutDType::BF16, nullptr, ctx->stream);
    } else {
        ninfer::ops::mx::mxfp8_linear(ctx->q, ctx->s, ctx->m, ctx->k, codes, scales, ctx->n, ctx->groups,
                                      ctx->out, static_cast<std::int64_t>(ctx->groups) * ctx->n,
                                      ninfer::ops::mx::OutDType::BF16, nullptr, ctx->stream);
    }
}

float graph_ms(Perf& ctx, int launches) {
    cudaStream_t stream;
    if (cudaStreamCreate(&stream) != cudaSuccess) return elapsed_ms(perf_launch, &ctx, 1, launches);
    ctx.stream = stream;
    ctx.cursor = 0;
    cudaGraph_t graph;
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    for (int i = 0; i < launches; ++i) perf_launch(&ctx);
    if (cudaStreamEndCapture(stream, &graph) != cudaSuccess) {
        cudaStreamDestroy(stream);
        ctx.stream = nullptr;
        return elapsed_ms(perf_launch, &ctx, 1, launches);
    }
    cudaGraphExec_t exec;
    if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) {
        cudaGraphDestroy(graph);
        cudaStreamDestroy(stream);
        ctx.stream = nullptr;
        return elapsed_ms(perf_launch, &ctx, 1, launches);
    }
    cudaGraphLaunch(exec, stream);
    cudaStreamSynchronize(stream);
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a, stream);
    constexpr int kReps = 4;
    for (int rep = 0; rep < kReps; ++rep) cudaGraphLaunch(exec, stream);
    cudaEventRecord(b, stream);
    cudaEventSynchronize(b);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    ctx.stream = nullptr;
    return ms / static_cast<float>(kReps * launches);
}

void bench(bool fp4, int m, int n, int k) {
    std::size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    const std::size_t budget = std::min<std::size_t>(
        static_cast<std::size_t>(2200) << 20,
        free_b > (static_cast<std::size_t>(400) << 20) ? free_b - (static_cast<std::size_t>(400) << 20)
                                                       : free_b / 2);
    const std::size_t code_bytes =
        fp4 ? static_cast<std::size_t>(n) * (k / 2) : static_cast<std::size_t>(n) * k;
    const std::size_t scale_bytes =
        fp4 ? static_cast<std::size_t>(n) * (k / 32) : static_cast<std::size_t>(n / 32) * (k / 32);
    const std::size_t weight = code_bytes + scale_bytes;
    int copies = static_cast<int>((std::max<std::size_t>(weight * 8, static_cast<std::size_t>(512) << 20) +
                                   weight - 1) /
                                  weight);
    const std::size_t act = static_cast<std::size_t>(m) * k + static_cast<std::size_t>(m) * n * 2;
    while (copies > 1 && static_cast<std::size_t>(copies) * weight + act > budget) --copies;
    Buf q(static_cast<std::size_t>(m) * k), s(static_cast<std::size_t>(m) * (k / 32));
    Buf codes(static_cast<std::size_t>(copies) * code_bytes),
        scales(static_cast<std::size_t>(copies) * scale_bytes),
        out(static_cast<std::size_t>(m) * n * 2);
    if (!q.p || !codes.p || !out.p) {
        std::cout << "PERF skip alloc m=" << m << " n=" << n << '\n';
        return;
    }
    cudaMemset(q.p, 0x3c, static_cast<std::size_t>(m) * k);
    cudaMemset(s.p, 127, static_cast<std::size_t>(m) * (k / 32));
    cudaMemset(codes.p, 0x3c, static_cast<std::size_t>(copies) * code_bytes);
    cudaMemset(scales.p, 127, static_cast<std::size_t>(copies) * scale_bytes);
    Perf ctx{m, n, k, 1, copies, 0, fp4, q.as<std::uint8_t>(), s.as<std::uint8_t>(),
             codes.as<std::uint8_t>(), scales.as<std::uint8_t>(), out.p, code_bytes, scale_bytes,
             nullptr};
    const int launches = std::max(copies, 4);
    const float loop   = elapsed_ms(perf_launch, &ctx, 1, launches);
    ctx.cursor         = 0;
    const float graph  = graph_ms(ctx, launches);
    const double flops = 2.0 * m * static_cast<double>(n) * k;
    const double set_mb = static_cast<double>(copies) * static_cast<double>(weight) / 1.0e6;
    auto report = [&](const char* kind, float ms) {
        const double tflops = flops / (static_cast<double>(ms) * 1.0e-3) / 1.0e12;
        const double tb     = static_cast<double>(weight) / (static_cast<double>(ms) * 1.0e-3) / 1.0e12;
        std::cout << "PERF " << (fp4 ? "fp4" : "fp8") << " " << n << "x" << k << " m=" << m << " "
                  << kind << " copies=" << copies << " setMB=" << set_mb << " ms=" << ms
                  << " TFLOP/s=" << tflops << " TB/s=" << tb << '\n';
    };
    report("dram", loop);
    report("graph", graph);
}

} // namespace

int main() {
    if (pick_device() < 0) {
        std::cout << "SKIP no SM120\n";
        return 77;
    }
    check_case(false, 32, 128, 128, 1, 1);
    check_case(false, 64, 64, 128, 1, 2);
    check_case(false, 96, 160, 256, 1, 3);
    check_case(false, 128, 256, 512, 1, 4);
    check_case(false, 256, 512, 1024, 2, 5);
    check_case(true, 32, 128, 128, 1, 6);
    check_case(true, 64, 2304, 512, 1, 7);
    check_case(true, 128, 256, 256, 1, 8);
    check_case(false, 256, 5120, 8192, 1, 9);
    check_case(true, 256, 2304, 5120, 1, 10);

    std::cout << "---- prefill throughput ----\n";
    for (int m : {256, 1024, 2048, 8192}) {
        bench(false, m, 5120, 8192);
        bench(false, m, 32768, 1280);
        bench(true, m, 2304, 5120);
        bench(true, m, 5120, 2304);
    }
    std::cout << (fails ? "FAIL" : "OK") << " prefill failures=" << fails << '\n';
    return fails ? 1 : 0;
}
