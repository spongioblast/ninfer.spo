#include "models/deepseek_v41/kernels/core/launch.h"
#include "models/deepseek_v41/support/npy.h"

#include "core/device.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

namespace {

using ninfer::models::deepseek_v41::kernels::confidence;
using ninfer::models::deepseek_v41::kernels::embed;
using ninfer::models::deepseek_v41::kernels::embed_expand;
using ninfer::models::deepseek_v41::kernels::hc_mean;
using ninfer::models::deepseek_v41::kernels::hc_mixes;
using ninfer::models::deepseek_v41::kernels::hc_post;
using ninfer::models::deepseek_v41::kernels::hc_pre;
using ninfer::models::deepseek_v41::kernels::hc_pre_rmsnorm;
using ninfer::models::deepseek_v41::kernels::head;
using ninfer::models::deepseek_v41::kernels::identity_pre_mix;
using ninfer::models::deepseek_v41::kernels::rmsnorm;
using ninfer::models::deepseek_v41::kernels::router;
using ninfer::models::deepseek_v41::kernels::router_workspace_bytes;
using ninfer::test::npy::Array;

int g_fail = 0;

struct Dev {
    void* p = nullptr;
    explicit Dev(std::size_t bytes) {
        if (bytes == 0) return;
        CUDA_CHECK(cudaMalloc(&p, bytes));
    }
    ~Dev() {
        if (p) cudaFree(p);
    }
    Dev(const Dev&)            = delete;
    Dev& operator=(const Dev&) = delete;
};

void upload(void* dst, const void* src, std::size_t bytes) {
    CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
}

template <class T>
std::vector<T> download(const void* src, std::size_t count) {
    std::vector<T> host(count);
    CUDA_CHECK(cudaMemcpy(host.data(), src, count * sizeof(T), cudaMemcpyDeviceToHost));
    return host;
}

int ordered_bf16(std::uint16_t bits) {
    return (bits & 0x8000u) ? (0x8000 - static_cast<int>(bits)) : static_cast<int>(bits);
}

float bf16_to_f(std::uint16_t bits) {
    std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
    float value;
    std::memcpy(&value, &u, 4);
    return value;
}

int check_bf16(const std::string& name, const std::uint16_t* got, const std::uint16_t* ref,
               std::size_t n) {
    int ulp        = 0;
    float max_abs  = 0.f;
    for (std::size_t i = 0; i < n; ++i) {
        ulp     = std::max(ulp, std::abs(ordered_bf16(got[i]) - ordered_bf16(ref[i])));
        max_abs = std::max(max_abs, std::fabs(bf16_to_f(got[i]) - bf16_to_f(ref[i])));
    }
    std::cout << name << " bf16 max_ulp=" << ulp << " max_abs=" << max_abs << "\n";
    if (ulp > 1) {
        std::cout << "FAIL " << name << "\n";
        ++g_fail;
        return 1;
    }
    return 0;
}

int check_f32(const std::string& name, const float* got, const float* ref, std::size_t n,
              float atol, float rtol) {
    float max_abs = 0.f;
    float peak    = 0.f;
    for (std::size_t i = 0; i < n; ++i) {
        max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
        peak    = std::max(peak, std::fabs(ref[i]));
    }
    const float limit = std::max(atol, rtol * std::max(1.f, peak));
    std::cout << name << " fp32 max_abs=" << max_abs << " peak=" << peak << " limit=" << limit
              << "\n";
    if (max_abs > limit) {
        std::cout << "FAIL " << name << "\n";
        ++g_fail;
        return 1;
    }
    return 0;
}

Array need(const std::filesystem::path& path) { return ninfer::test::npy::load(path); }

void test_identity() {
    constexpr int n = 5;
    constexpr int hc = 4;
    Dev out(static_cast<std::size_t>(n * hc) * 4);
    identity_pre_mix(static_cast<float*>(out.p), n, hc, nullptr);
    const auto host = download<float>(out.p, n * hc);
    for (int i = 0; i < n * hc; ++i) {
        const float expect = (i % hc == 0) ? 1.f : 0.f;
        if (host[static_cast<std::size_t>(i)] != expect) {
            std::cout << "FAIL identity_pre_mix\n";
            ++g_fail;
            return;
        }
    }
    std::cout << "identity_pre_mix ok\n";
}

// Decode batches (n <= 64) take the cluster-split kernel, larger ones one block per token.
// Both use the same summation order: the first rows of a 65-token batch must give exactly
// the mixes of a 3-token batch (the tiny-model parity golden depends on these bits).
void test_hc_split(int dim) {
    constexpr int hc = 4, mix = 24, big = 65, small = 3;
    const int k = hc * dim;
    std::vector<std::uint16_t> x(static_cast<std::size_t>(big) * k);
    std::vector<float> fn(static_cast<std::size_t>(mix) * k), scale{0.7f, 0.9f, 1.1f}, base(mix);
    std::uint32_t seed = 12345u;
    auto uniform = [&] {
        seed = seed * 1664525u + 1013904223u;
        return static_cast<float>(seed >> 8) / 16777216.f - 0.5f;
    };
    for (auto& v : x) {
        const float f = 4.f * uniform();
        std::uint32_t u;
        std::memcpy(&u, &f, 4);
        v = static_cast<std::uint16_t>(u >> 16);
    }
    for (auto& v : fn) v = 0.05f * uniform();
    for (auto& v : base) v = uniform();
    Dev dx(x.size() * 2), dfn(fn.size() * 4), dscale(12), dbase(mix * 4);
    upload(dx.p, x.data(), x.size() * 2);
    upload(dfn.p, fn.data(), fn.size() * 4);
    upload(dscale.p, scale.data(), 12);
    upload(dbase.p, base.data(), mix * 4);
    auto run = [&](int n) {
        Dev pre(static_cast<std::size_t>(n) * hc * 4), post(static_cast<std::size_t>(n) * hc * 4);
        Dev comb(static_cast<std::size_t>(n) * hc * hc * 4);
        hc_mixes(dx.p, static_cast<float*>(dfn.p), static_cast<float*>(dscale.p), static_cast<float*>(dbase.p),
                 1e-20f, 1e-6f, 20, static_cast<float*>(pre.p), static_cast<float*>(post.p),
                 static_cast<float*>(comb.p), n, hc, dim, nullptr);
        std::vector<float> out = download<float>(pre.p, static_cast<std::size_t>(small) * hc);
        const auto po = download<float>(post.p, static_cast<std::size_t>(small) * hc);
        const auto co = download<float>(comb.p, static_cast<std::size_t>(small) * hc * hc);
        out.insert(out.end(), po.begin(), po.end());
        out.insert(out.end(), co.begin(), co.end());
        return out;
    };
    const auto one_block = run(big);
    const auto split     = run(small);
    check_f32("hc_split_" + std::to_string(dim), split.data(), one_block.data(), split.size(), 0.f, 0.f);
}

void test_rms(const std::filesystem::path& dir, int dim) {
    const auto x = need(dir / ("rms_" + std::to_string(dim) + "_x.npy"));
    const auto w = need(dir / ("rms_" + std::to_string(dim) + "_w.npy"));
    const auto y = need(dir / ("rms_" + std::to_string(dim) + "_y.npy"));
    const int n  = static_cast<int>(x.shape.at(0));
    Dev dx(x.bytes.size()), dw(w.bytes.size()), dy(y.bytes.size());
    upload(dx.p, x.bytes.data(), x.bytes.size());
    upload(dw.p, w.bytes.data(), w.bytes.size());
    rmsnorm(dx.p, dw.p, 1e-20f, dy.p, n, dim, nullptr);
    const auto got = download<std::uint16_t>(dy.p, y.numel());
    check_bf16("rms_" + std::to_string(dim), got.data(), y.bf16_bits(), y.numel());
}

void test_hc(const std::filesystem::path& dir, const std::string& prefix, float atol) {
    const auto x      = need(dir / (prefix + "_x.npy"));
    const auto fn     = need(dir / (prefix + "_fn.npy"));
    const auto scale  = need(dir / (prefix + "_scale.npy"));
    const auto base   = need(dir / (prefix + "_base.npy"));
    const auto pre    = need(dir / (prefix + "_pre.npy"));
    const auto post   = need(dir / (prefix + "_post.npy"));
    const auto comb   = need(dir / (prefix + "_comb.npy"));
    const auto sub    = need(dir / (prefix + "_sub.npy"));
    const auto pre_y  = need(dir / (prefix + "_pre_y.npy"));
    const auto post_y = need(dir / (prefix + "_post_y.npy"));
    const auto norm_w = need(dir / (prefix + "_norm_w.npy"));
    const auto fused  = need(dir / (prefix + "_fused.npy"));
    const auto mean   = need(dir / (prefix + "_mean.npy"));
    const int n       = static_cast<int>(x.shape.at(0));
    const int hc      = static_cast<int>(x.shape.at(1));
    const int dim     = static_cast<int>(x.shape.at(2));
    Dev dx(x.bytes.size()), dfn(fn.bytes.size()), dscale(scale.bytes.size()), dbase(base.bytes.size());
    Dev dpre(pre.bytes.size()), dpost(post.bytes.size()), dcomb(comb.bytes.size());
    upload(dx.p, x.bytes.data(), x.bytes.size());
    upload(dfn.p, fn.bytes.data(), fn.bytes.size());
    upload(dscale.p, scale.bytes.data(), scale.bytes.size());
    upload(dbase.p, base.bytes.data(), base.bytes.size());
    hc_mixes(dx.p, static_cast<float*>(dfn.p), static_cast<float*>(dscale.p),
             static_cast<float*>(dbase.p), 1e-20f, 1e-6f, 20, static_cast<float*>(dpre.p),
             static_cast<float*>(dpost.p), static_cast<float*>(dcomb.p), n, hc, dim, nullptr);
    auto got_pre  = download<float>(dpre.p, pre.numel());
    auto got_post = download<float>(dpost.p, post.numel());
    auto got_comb = download<float>(dcomb.p, comb.numel());
    check_f32(prefix + "_pre", got_pre.data(), pre.f32(), pre.numel(), atol, 1e-4f);
    check_f32(prefix + "_post", got_post.data(), post.f32(), post.numel(), atol, 1e-4f);
    check_f32(prefix + "_comb", got_comb.data(), comb.f32(), comb.numel(), atol, 1e-4f);

    upload(dpre.p, pre.bytes.data(), pre.bytes.size());
    upload(dpost.p, post.bytes.data(), post.bytes.size());
    upload(dcomb.p, comb.bytes.data(), comb.bytes.size());
    Dev dsub(sub.bytes.size()), dy(pre_y.bytes.size()), dpost_y(post_y.bytes.size());
    Dev dnorm(norm_w.bytes.size()), dfused(fused.bytes.size()), dmean(mean.bytes.size());
    upload(dsub.p, sub.bytes.data(), sub.bytes.size());
    upload(dnorm.p, norm_w.bytes.data(), norm_w.bytes.size());
    hc_pre(dx.p, static_cast<float*>(dpre.p), dy.p, n, hc, dim, nullptr);
    auto got_pre_y = download<std::uint16_t>(dy.p, pre_y.numel());
    check_bf16(prefix + "_pre_y", got_pre_y.data(), pre_y.bf16_bits(), pre_y.numel());
    hc_post(dsub.p, dx.p, static_cast<float*>(dpost.p), static_cast<float*>(dcomb.p), dpost_y.p, n,
            hc, dim, nullptr);
    auto got_post_y = download<std::uint16_t>(dpost_y.p, post_y.numel());
    check_bf16(prefix + "_post_y", got_post_y.data(), post_y.bf16_bits(), post_y.numel());
    hc_pre_rmsnorm(dx.p, static_cast<float*>(dpre.p), dnorm.p, 1e-20f, dfused.p, n, hc, dim,
                   nullptr);
    auto got_fused = download<std::uint16_t>(dfused.p, fused.numel());
    check_bf16(prefix + "_fused", got_fused.data(), fused.bf16_bits(), fused.numel());
    hc_mean(dx.p, dmean.p, n, hc, dim, nullptr);
    auto got_mean = download<std::uint16_t>(dmean.p, mean.numel());
    check_bf16(prefix + "_mean", got_mean.data(), mean.bf16_bits(), mean.numel());
}

void test_route(const std::filesystem::path& dir, const std::string& prefix, bool use_image) {
    const auto x      = need(dir / (prefix + "_x.npy"));
    const auto w      = need(dir / (prefix + "_w.npy"));
    const auto bias   = need(dir / (prefix + "_bias.npy"));
    const auto biasvl = need(dir / (prefix + "_bias_vl.npy"));
    const auto image  = need(dir / (prefix + "_image.npy"));
    const auto ids    = need(use_image ? dir / (prefix + "_ids.npy") : dir / "route_text_ids.npy");
    const auto weights =
        need(use_image ? dir / (prefix + "_weights.npy") : dir / "route_text_weights.npy");
    const auto scores = need(dir / (prefix + "_scores.npy"));
    const int n       = static_cast<int>(x.shape.at(0));
    const int dim     = static_cast<int>(x.shape.at(1));
    const int experts = static_cast<int>(w.shape.at(0));
    const int k       = static_cast<int>(ids.shape.at(1));
    Dev dx(x.bytes.size()), dw(w.bytes.size()), db(bias.bytes.size()), dbl(biasvl.bytes.size());
    Dev dm(image.bytes.size()), dids(ids.bytes.size()), dwt(weights.bytes.size());
    Dev work(router_workspace_bytes(n, experts));
    upload(dx.p, x.bytes.data(), x.bytes.size());
    upload(dw.p, w.bytes.data(), w.bytes.size());
    upload(db.p, bias.bytes.data(), bias.bytes.size());
    upload(dbl.p, biasvl.bytes.data(), biasvl.bytes.size());
    upload(dm.p, image.bytes.data(), image.bytes.size());
    router(dx.p, dw.p, static_cast<float*>(db.p),
           use_image ? static_cast<float*>(dbl.p) : nullptr,
           use_image ? static_cast<std::uint8_t*>(dm.p) : nullptr, 1.f, 1.5f, true,
           static_cast<int32_t*>(dids.p), static_cast<float*>(dwt.p), work.p, n, dim, experts, k,
           nullptr);
    const auto got_ids = download<int32_t>(dids.p, ids.numel());
    const auto got_w   = download<float>(dwt.p, weights.numel());
    int hard           = 0;
    int ties           = 0;
    for (int t = 0; t < n; ++t) {
        const bool image_token = use_image && image.u8()[static_cast<std::size_t>(t)] != 0;
        const float* b         = image_token ? biasvl.f32() : bias.f32();
        for (int i = 0; i < k; ++i) {
            const int got = got_ids[static_cast<std::size_t>(t * k + i)];
            const int ref = ids.i32()[static_cast<std::size_t>(t * k + i)];
            if (got == ref) continue;
            const float sg = scores.f32()[static_cast<std::size_t>(t * experts + got)] + b[got];
            const float sr = scores.f32()[static_cast<std::size_t>(t * experts + ref)] + b[ref];
            if (std::fabs(sg - sr) <= 1e-4f) ++ties;
            else ++hard;
        }
    }
    std::cout << prefix << (use_image ? "" : "_text") << " id_mismatches=" << hard
              << " tie_swaps=" << ties << "\n";
    if (hard) {
        std::cout << "FAIL " << prefix << " ids\n";
        ++g_fail;
    }
    if (hard == 0 && ties == 0) {
        check_f32(prefix + (use_image ? "_weights" : "_text_weights"), got_w.data(), weights.f32(),
                  weights.numel(), 2e-3f, 1e-3f);
    }
}

// True on the first bit mismatch. n >= 16 and aligned cudaMalloc bases take the tiled
// kernel; each token is then repeated with n == 1, which stays on the old kernel.
bool router_tiled_mismatch(int n, int dim, int n_experts, std::uint32_t seed) {
    constexpr int k = 6;
    auto uniform = [&] {
        seed = seed * 1664525u + 1013904223u;
        return static_cast<float>(seed >> 8) / 16777216.f;
    };
    auto gauss = [&] {
        float u = uniform();
        float v = uniform();
        if (u < 1.0e-6f) u = 1.0e-6f;
        return std::sqrt(-2.f * std::log(u)) * std::cos(6.28318530718f * v);
    };
    auto to_bf16 = [](float f) {
        std::uint32_t u;
        std::memcpy(&u, &f, 4);
        return static_cast<std::uint16_t>(u >> 16);
    };
    auto bits = [](float f) {
        std::uint32_t u;
        std::memcpy(&u, &f, 4);
        return u;
    };
    std::vector<std::uint16_t> x(static_cast<std::size_t>(n) * dim);
    std::vector<std::uint16_t> weight(static_cast<std::size_t>(n_experts) * dim);
    std::vector<float> bias(static_cast<std::size_t>(n_experts));
    auto fill_row = [&](std::uint16_t* row, int row_index) {
        float scale = 1.f;
        if (row_index % 5 == 0) scale = 4.f;
        else if (row_index % 5 == 1) scale = 0.125f;
        for (int col = 0; col < dim; ++col) {
            float mag = scale;
            if (row_index % 7 == 0) {
                const float mix[4] = {1.f, 8.f, 0.05f, 2.f};
                mag *= mix[col & 3];
            }
            row[col] = to_bf16(mag * gauss());
        }
    };
    for (int t = 0; t < n; ++t) fill_row(x.data() + static_cast<std::size_t>(t) * dim, t);
    for (int e = 0; e < n_experts; ++e) {
        fill_row(weight.data() + static_cast<std::size_t>(e) * dim, n_experts + e);
    }
    for (float& v : bias) v = gauss();

    Dev dx(x.size() * 2), dw(weight.size() * 2), db(bias.size() * 4);
    Dev dids(static_cast<std::size_t>(n) * k * 4), dwts(static_cast<std::size_t>(n) * k * 4);
    Dev work(router_workspace_bytes(n, n_experts));
    Dev dids1(static_cast<std::size_t>(k) * 4), dwts1(static_cast<std::size_t>(k) * 4);
    Dev work1(router_workspace_bytes(1, n_experts));
    upload(dx.p, x.data(), x.size() * 2);
    upload(dw.p, weight.data(), weight.size() * 2);
    upload(db.p, bias.data(), bias.size() * 4);
    const auto align_bits =
        (reinterpret_cast<std::uintptr_t>(dx.p) | reinterpret_cast<std::uintptr_t>(dw.p)) & 15u;
    if (align_bits != 0u) {
        std::cout << "FAIL router_tiled experts=" << n_experts << " allocation alignment\n";
        ++g_fail;
        return true;
    }

    auto* bias_d = static_cast<float*>(db.p);
    auto* ids    = static_cast<int32_t*>(dids.p);
    auto* wts    = static_cast<float*>(dwts.p);
    router(dx.p, dw.p, bias_d, nullptr, nullptr, 1.f, 1.5f, true, ids, wts, work.p, n, dim,
           n_experts, k, nullptr);
    const auto scores  = download<float>(work.p, static_cast<std::size_t>(n) * n_experts);
    const auto got_ids = download<int32_t>(dids.p, static_cast<std::size_t>(n) * k);
    const auto got_w   = download<float>(dwts.p, static_cast<std::size_t>(n) * k);

    auto* ids1 = static_cast<int32_t*>(dids1.p);
    auto* wts1 = static_cast<float*>(dwts1.p);
    const auto* base = static_cast<const std::uint8_t*>(dx.p);
    for (int t = 0; t < n; ++t) {
        const void* row =
            base + static_cast<std::size_t>(t) * static_cast<std::size_t>(dim) * 2u;
        router(row, dw.p, bias_d, nullptr, nullptr, 1.f, 1.5f, true, ids1, wts1, work1.p, 1, dim,
               n_experts, k, nullptr);
        const auto one_scores = download<float>(work1.p, static_cast<std::size_t>(n_experts));
        const auto one_ids    = download<int32_t>(dids1.p, k);
        const auto one_w      = download<float>(dwts1.p, k);
        for (int e = 0; e < n_experts; ++e) {
            const float tiled = scores[static_cast<std::size_t>(t) * n_experts + e];
            const float ref   = one_scores[static_cast<std::size_t>(e)];
            const auto tb = bits(tiled);
            const auto rb = bits(ref);
            if (tb != rb) {
                std::cout << "FAIL router_tiled experts=" << n_experts << " scores token=" << t
                          << " expert=" << e << " tiled=0x" << std::hex << tb << " ref=0x" << rb
                          << std::dec << "\n";
                ++g_fail;
                return true;
            }
        }
        for (int i = 0; i < k; ++i) {
            const auto tiled = got_ids[static_cast<std::size_t>(t) * k + i];
            const auto ref   = one_ids[static_cast<std::size_t>(i)];
            if (tiled != ref) {
                std::cout << "FAIL router_tiled experts=" << n_experts << " ids token=" << t
                          << " index=" << i << " tiled=" << tiled << " ref=" << ref << "\n";
                ++g_fail;
                return true;
            }
        }
        for (int i = 0; i < k; ++i) {
            const float tiled = got_w[static_cast<std::size_t>(t) * k + i];
            const float ref   = one_w[static_cast<std::size_t>(i)];
            const auto tb = bits(tiled);
            const auto rb = bits(ref);
            if (tb != rb) {
                std::cout << "FAIL router_tiled experts=" << n_experts << " weights token=" << t
                          << " index=" << i << " tiled=0x" << std::hex << tb << " ref=0x" << rb
                          << std::dec << "\n";
                ++g_fail;
                return true;
            }
        }
    }
    std::cout << "router_tiled n=" << n << " experts=" << n_experts << " bitwise ok\n";
    return false;
}

void test_router_tiled_exact() {
    static_assert(200 % 16 != 0, "partial token block");
    static_assert(5120 % 8 == 0, "no scalar tail");
    static_assert(384 % 8 == 0, "full expert tiles");
    static_assert(380 % 8 != 0, "partial expert tile");
    if (router_tiled_mismatch(200, 5120, 384, 0xD5EED41u)) return;
    if (router_tiled_mismatch(200, 5120, 380, 0x380E11u)) return;
}

void test_embed(const std::filesystem::path& dir, const std::string& prefix) {
    const auto ids   = need(dir / (prefix + "_ids.npy"));
    const auto table = need(dir / (prefix + "_table.npy"));
    const auto y     = need(dir / (prefix + "_y.npy"));
    const auto exp   = need(dir / (prefix + "_expand.npy"));
    const int n      = static_cast<int>(ids.shape.at(0));
    const int vocab  = static_cast<int>(table.shape.at(0));
    const int dim    = static_cast<int>(table.shape.at(1));
    const int hc     = static_cast<int>(exp.shape.at(1));
    Dev di(ids.bytes.size()), dt(table.bytes.size()), dy(y.bytes.size()), de(exp.bytes.size());
    upload(di.p, ids.bytes.data(), ids.bytes.size());
    upload(dt.p, table.bytes.data(), table.bytes.size());
    embed(static_cast<int32_t*>(di.p), dt.p, dy.p, n, vocab, dim, nullptr);
    auto got = download<std::uint16_t>(dy.p, y.numel());
    check_bf16(prefix + "_y", got.data(), y.bf16_bits(), y.numel());
    embed_expand(static_cast<int32_t*>(di.p), dt.p, de.p, n, vocab, dim, hc, nullptr);
    auto got_e = download<std::uint16_t>(de.p, exp.numel());
    check_bf16(prefix + "_expand", got_e.data(), exp.bf16_bits(), exp.numel());
}

void test_head_case(const std::filesystem::path& dir, const std::string& prefix, float atol) {
    const auto x = need(dir / (prefix + "_x.npy"));
    const auto w = need(dir / (prefix + "_w.npy"));
    const auto y = need(dir / (prefix + "_y.npy"));
    const int n  = static_cast<int>(x.shape.at(0));
    const int dim = static_cast<int>(x.shape.at(1));
    const int vocab = static_cast<int>(w.shape.at(0));
    Dev dx(x.bytes.size()), dw(w.bytes.size()), dy(y.bytes.size());
    upload(dx.p, x.bytes.data(), x.bytes.size());
    upload(dw.p, w.bytes.data(), w.bytes.size());
    head(dx.p, dw.p, static_cast<float*>(dy.p), n, dim, vocab, nullptr);
    auto got = download<float>(dy.p, y.numel());
    check_f32(prefix, got.data(), y.f32(), y.numel(), atol, 1e-3f);
}

void test_markov(const std::filesystem::path& dir, const std::string& prefix) {
    const auto ids   = need(dir / (prefix + "_ids.npy"));
    const auto table = need(dir / (prefix + "_table.npy"));
    const auto emb   = need(dir / (prefix + "_embed.npy"));
    const auto w     = need(dir / (prefix + "_w.npy"));
    const auto y     = need(dir / (prefix + "_y.npy"));
    const int n      = static_cast<int>(ids.shape.at(0));
    const int vocab  = static_cast<int>(table.shape.at(0));
    const int rank   = static_cast<int>(table.shape.at(1));
    Dev di(ids.bytes.size()), dt(table.bytes.size()), de(emb.bytes.size()), dw(w.bytes.size());
    Dev dy(y.bytes.size());
    upload(di.p, ids.bytes.data(), ids.bytes.size());
    upload(dt.p, table.bytes.data(), table.bytes.size());
    upload(dw.p, w.bytes.data(), w.bytes.size());
    embed(static_cast<int32_t*>(di.p), dt.p, de.p, n, vocab, rank, nullptr);
    auto got_e = download<std::uint16_t>(de.p, emb.numel());
    check_bf16(prefix + "_embed", got_e.data(), emb.bf16_bits(), emb.numel());
    head(de.p, dw.p, static_cast<float*>(dy.p), n, rank, vocab, nullptr);
    auto got = download<float>(dy.p, y.numel());
    check_f32(prefix + "_logits", got.data(), y.f32(), y.numel(), 2e-3f, 1e-3f);
}

void test_conf(const std::filesystem::path& dir, const std::string& prefix, float atol) {
    const auto h = need(dir / (prefix + "_h.npy"));
    const auto m = need(dir / (prefix + "_m.npy"));
    const auto w = need(dir / (prefix + "_w.npy"));
    const auto y = need(dir / (prefix + "_y.npy"));
    const int n  = static_cast<int>(h.shape.at(0));
    const int hd = static_cast<int>(h.shape.at(1));
    const int md = static_cast<int>(m.shape.at(1));
    Dev dh(h.bytes.size()), dm(m.bytes.size()), dw(w.bytes.size()), dy(y.bytes.size());
    upload(dh.p, h.bytes.data(), h.bytes.size());
    upload(dm.p, m.bytes.data(), m.bytes.size());
    upload(dw.p, w.bytes.data(), w.bytes.size());
    confidence(dh.p, dm.p, static_cast<float*>(dw.p), static_cast<float*>(dy.p), n, hd, md,
               nullptr);
    auto got = download<float>(dy.p, y.numel());
    check_f32(prefix, got.data(), y.f32(), y.numel(), atol, 1e-4f);
}

float bench(const char* name, int warmup, int iters, const std::function<void()>& launch) {
    for (int i = 0; i < warmup; ++i) launch();
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t start{}, stop{};
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) launch();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    std::cout << "perf " << name << ": " << (ms / static_cast<float>(iters)) << " ms\n";
    return ms / static_cast<float>(iters);
}

void perf() {
    constexpr int dim = 5120;
    constexpr int hc  = 4;
    constexpr int mix = 24;
    constexpr int k   = hc * dim;
    Dev x(static_cast<std::size_t>(k) * 2), fn(static_cast<std::size_t>(mix) * k * 4);
    Dev scale(3 * 4), base(mix * 4), pre(hc * 4), post(hc * 4), comb(hc * hc * 4);
    CUDA_CHECK(cudaMemset(x.p, 1, x.p ? k * 2 : 0));
    bench("hc_mixes n=1 dim=5120", 10, 50, [&] {
        hc_mixes(x.p, static_cast<float*>(fn.p), static_cast<float*>(scale.p),
                 static_cast<float*>(base.p), 1e-20f, 1e-6f, 20, static_cast<float*>(pre.p),
                 static_cast<float*>(post.p), static_cast<float*>(comb.p), 1, hc, dim, nullptr);
    });

    constexpr int experts = 384;
    constexpr int topk    = 6;
    Dev rx(static_cast<std::size_t>(dim) * 2), rw(static_cast<std::size_t>(experts) * dim * 2);
    Dev bias(experts * 4), ids(topk * 4), wts(topk * 4), work(router_workspace_bytes(1, experts));
    bench("router n=1 experts=384 k=6", 10, 50, [&] {
        router(rx.p, rw.p, static_cast<float*>(bias.p), nullptr, nullptr, 1.f, 1.5f, true,
               static_cast<int32_t*>(ids.p), static_cast<float*>(wts.p), work.p, 1, dim, experts,
               topk, nullptr);
    });

    constexpr int vocab = 129280;
    const std::size_t weight_bytes = static_cast<std::size_t>(vocab) * dim * 2;
    std::size_t free_bytes = 0, total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    std::cout << "vram free " << (free_bytes >> 20) << " MiB, head weight "
              << (weight_bytes >> 20) << " MiB\n";
    if (free_bytes < weight_bytes + (64u << 20)) {
        std::cout << "perf head skipped, not enough free VRAM\n";
        return;
    }
    Dev hx(static_cast<std::size_t>(dim) * 2), hw(weight_bytes), hy(static_cast<std::size_t>(vocab) * 4);
    bench("head n=1 vocab=129280 dim=5120", 5, 20, [&] {
        head(hx.p, hw.p, static_cast<float*>(hy.p), 1, dim, vocab, nullptr);
    });
}

} // namespace

int main() {
    try {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0) {
            std::cout << "SKIP no CUDA device\n";
            return 77;
        }
        test_identity();
        for (int dim : {256, 5120}) test_hc_split(dim);
        test_router_tiled_exact();
        const char* env = std::getenv("NINFER_DS41_FIXTURES");
        if (env == nullptr || env[0] == '\0' ||
            !std::filesystem::exists(std::filesystem::path(env) / "core" / "rms_256_y.npy")) {
            std::cout << "SKIP core fixtures (set NINFER_DS41_FIXTURES)\n";
            perf();
            return g_fail ? 1 : 77;
        }
        const std::filesystem::path dir = std::filesystem::path(env) / "core";
        for (int dim : {128, 256, 512, 1280, 5120}) test_rms(dir, dim);
        test_hc(dir, "hc_tiny", 5e-4f);
        test_hc(dir, "hc_g2", 5e-4f);
        test_hc(dir, "hc_real", 5e-3f);
        test_route(dir, "route_tiny", true);
        test_route(dir, "route_tiny", false);
        test_route(dir, "route_real", true);
        test_route(dir, "route_spark", true);
        test_embed(dir, "embed");
        test_embed(dir, "embed_wide");
        test_head_case(dir, "head", 2e-3f);
        test_head_case(dir, "head_wide", 8e-3f);
        test_markov(dir, "markov");
        test_markov(dir, "markov256");
        test_conf(dir, "conf", 2e-3f);
        test_conf(dir, "conf_wide", 8e-3f);
        perf();
        std::cout << (g_fail ? "FAILED\n" : "OK\n");
        return g_fail ? 1 : 0;
    } catch (const std::exception& ex) {
        std::cout << "FAIL exception " << ex.what() << "\n";
        return 1;
    }
}
