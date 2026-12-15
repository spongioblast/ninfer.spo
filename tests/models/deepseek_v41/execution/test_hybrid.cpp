#include "models/deepseek_v41/config.h"
#include "models/deepseek_v41/execution/forward.h"
#include "models/deepseek_v41/execution/hybrid.h"
#include "models/deepseek_v41/load/load.h"
#include "npy.h"

#include "core/device.h"
#include "ops/linear/mx/mx_ops.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

using ninfer::models::deepseek_v41::ChunkRequest;
using ninfer::models::deepseek_v41::HybridExperts;
using ninfer::models::deepseek_v41::HybridOptions;
using ninfer::models::deepseek_v41::LoadedModel;
using ninfer::models::deepseek_v41::RoutingStats;
using ninfer::models::deepseek_v41::SequenceState;
using ninfer::models::deepseek_v41::forward_chunk;
using ninfer::models::deepseek_v41::load_model;
using ninfer::models::deepseek_v41::rollback_to;
using ninfer::models::deepseek_v41::set_route_observer;

int argmax_of(const float* row, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i) {
        if (row[i] > row[best]) { best = i; }
    }
    return best;
}

float bf16_ulp(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const int exp = static_cast<int>((bits >> 23) & 0xffu);
    if (exp == 0 || exp == 255) { return 0.f; }
    return std::ldexp(1.f, exp - 127 - 7);
}

struct RowScore {
    float max_abs = 0.f;
    float max_ulp = 0.f;
    double cosine = 0;
    bool top1     = false;
};

RowScore compare_row(const float* got, const float* ref, int n) {
    RowScore score;
    double dot = 0, aa = 0, bb = 0;
    for (int i = 0; i < n; ++i) {
        const float d = std::fabs(got[i] - ref[i]);
        if (d > score.max_abs) { score.max_abs = d; }
        const float unit = std::max(bf16_ulp(got[i]), bf16_ulp(ref[i]));
        if (unit > 0.f) {
            const float ulp = d / unit;
            if (ulp > score.max_ulp) { score.max_ulp = ulp; }
        }
        dot += static_cast<double>(got[i]) * ref[i];
        aa += static_cast<double>(got[i]) * got[i];
        bb += static_cast<double>(ref[i]) * ref[i];
    }
    score.cosine = dot / std::sqrt(aa * bb + 1e-30);
    score.top1 = argmax_of(got, n) == argmax_of(ref, n);
    return score;
}

std::vector<float> chunk(LoadedModel& model, SequenceState& state, const std::int32_t* ids, int n, int start,
                         cudaStream_t stream) {
    ChunkRequest request;
    request.token_ids = ids;
    request.n = n;
    request.start_pos = start;
    std::vector<float> logits(static_cast<std::size_t>(model.config.vocab));
    forward_chunk(model, state, request, logits.data(), nullptr, stream);
    return logits;
}

struct Collect {
    RoutingStats* stats = nullptr;
    std::vector<std::int32_t> ids;
};

void on_route(int layer, const std::int32_t* expert_ids, int n, int k, cudaStream_t stream, void* user) {
    auto* collect = static_cast<Collect*>(user);
    collect->ids.resize(static_cast<std::size_t>(n) * k);
    cudaMemcpyAsync(collect->ids.data(), expert_ids, collect->ids.size() * sizeof(std::int32_t),
                    cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    for (int id : collect->ids) { collect->stats->add(layer, id); }
    collect->stats->tokens += n;
}

std::vector<std::uint8_t> residency(const LoadedModel& model, int hot_mode) {
    const int stride = std::max(model.config.experts, model.config.mtp_experts);
    std::vector<std::uint8_t> map(static_cast<std::size_t>(model.config.blocks()) * stride, 0);
    for (int layer = 0; layer < model.config.blocks(); ++layer) {
        const int experts = model.config.expert_count(layer);
        for (int e = 0; e < experts; ++e) {
            const bool hot = hot_mode == 0 || (hot_mode == 1 && (e % 2) == 0);
            map[static_cast<std::size_t>(layer) * stride + e] = hot ? 1 : 0;
        }
    }
    return map;
}

bool close(const RowScore& score) { return score.top1 && score.cosine >= 0.9999 && score.max_ulp <= 2.f; }

std::uint16_t to_bf16(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t lsb = (bits >> 16) & 1u;
    return static_cast<std::uint16_t>((bits + 0x7fffu + lsb) >> 16);
}

struct PrefillScore {
    double cosine = 0;
    double rel_rms = 0;
    float max_abs = 0.f;
    bool finite = true;
};

PrefillScore score_prefill(const std::vector<float>& got, const std::vector<float>& ref) {
    PrefillScore score;
    double dot = 0, aa = 0, bb = 0, dd = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) { score.finite = false; }
        const float d = std::fabs(got[i] - ref[i]);
        if (d > score.max_abs) { score.max_abs = d; }
        dot += static_cast<double>(got[i]) * ref[i];
        aa += static_cast<double>(got[i]) * got[i];
        bb += static_cast<double>(ref[i]) * ref[i];
        dd += static_cast<double>(d) * d;
    }
    score.cosine = dot / std::sqrt(aa * bb + 1e-30);
    score.rel_rms = std::sqrt(dd / (bb + 1e-30));
    return score;
}

bool prefill_ok(const PrefillScore& score) {
    return score.finite && score.cosine >= 0.9995 && score.rel_rms <= 0.05;
}

// n=64 routes every token to experts 0..5, so each cold expert has m=64 and takes AMX-BF16.
// n=520 routes every token to expert 0, so the cold job is split at 512 rows.
int prefill_parity() {
    using ninfer::models::deepseek_v41::Config;
    using ninfer::models::deepseek_v41::LayerWeights;
    constexpr int kLive = 6;
    const std::size_t slab = static_cast<std::size_t>(ninfer::ops::mx::kMxfp4SlabBytes);
    const int scale_at = ninfer::ops::mx::kMxfp4ScaleBytes;
    ninfer::DeviceContext device(0);
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    std::vector<void*> device_slabs(3);
    std::vector<std::uint8_t> host(slab);
    for (int matrix = 0; matrix < 3; ++matrix) {
        CUDA_CHECK(cudaMalloc(&device_slabs[static_cast<std::size_t>(matrix)], slab * kLive));
        auto* base = static_cast<std::uint8_t*>(device_slabs[static_cast<std::size_t>(matrix)]);
        for (int expert = 0; expert < kLive; ++expert) {
            for (std::size_t i = 0; i < host.size(); ++i) {
                if (i >= static_cast<std::size_t>(scale_at)) {
                    host[i] = 120;
                } else {
                    host[i] = static_cast<std::uint8_t>(1 + ((i / 32 + expert + matrix) % 6));
                }
            }
            CUDA_CHECK(cudaMemcpy(base + expert * slab, host.data(), slab, cudaMemcpyHostToDevice));
        }
    }
    Config config;
    config.vocab = 128;
    config.hidden = ninfer::ops::mx::kExpertHidden;
    config.intermediate = ninfer::ops::mx::kExpertIntermediate;
    config.layers = 1;
    config.experts = 384;
    config.experts_per_tok = 6;
    config.swiglu_limit = 10.f;
    LayerWeights layer;
    layer.layer = 0;
    layer.routed_w1.base = static_cast<std::uint8_t*>(device_slabs[0]);
    layer.routed_w3.base = static_cast<std::uint8_t*>(device_slabs[1]);
    layer.routed_w2.base = static_cast<std::uint8_t*>(device_slabs[2]);
    layer.routed_w1.count = layer.routed_w2.count = layer.routed_w3.count = kLive;
    layer.routed_w1.stride = layer.routed_w2.stride = layer.routed_w3.stride = slab;
    layer.routed_w1.scale_off = layer.routed_w2.scale_off = layer.routed_w3.scale_off = scale_at;
    layer.routed_w1.rows = config.intermediate;
    layer.routed_w1.cols = config.hidden;
    layer.routed_w3.rows = config.intermediate;
    layer.routed_w3.cols = config.hidden;
    layer.routed_w2.rows = config.hidden;
    layer.routed_w2.cols = config.intermediate;

    const int stride = config.experts;
    auto run = [&](int n, int k, int hot_through, int lift = 0, std::uint64_t* lifted = nullptr) {
        std::vector<std::uint8_t> forced(static_cast<std::size_t>(stride), 0);
        for (int e = 0; e < hot_through; ++e) { forced[static_cast<std::size_t>(e)] = 1; }
        HybridOptions options;
        options.max_seq = n;
        options.adapt = false;
        options.forced = forced;
        options.safety_bytes = 1ull << 30;
        options.prefill_lift = lift;
        auto experts = std::make_unique<HybridExperts>(config, std::vector<LayerWeights>{layer}, options);
        const int hidden = config.hidden;
        std::vector<std::uint16_t> x_host(static_cast<std::size_t>(n) * hidden);
        std::vector<std::int32_t> ids_host(static_cast<std::size_t>(n) * k);
        std::vector<float> route_host(static_cast<std::size_t>(n) * k, 1.f / static_cast<float>(k));
        for (int t = 0; t < n; ++t) {
            for (int col = 0; col < hidden; ++col) {
                const float value = ((col % 32) - 16) * 0.02f + (t % 7) * 0.001f;
                x_host[static_cast<std::size_t>(t) * hidden + col] = to_bf16(value);
            }
            for (int lane = 0; lane < k; ++lane) { ids_host[static_cast<std::size_t>(t) * k + lane] = lane; }
        }
        void* x = nullptr;
        std::int32_t* ids = nullptr;
        float* route = nullptr;
        float* y = nullptr;
        const std::size_t x_bytes = x_host.size() * sizeof(std::uint16_t);
        const std::size_t y_bytes = static_cast<std::size_t>(n) * hidden * sizeof(float);
        CUDA_CHECK(cudaMalloc(&x, x_bytes));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ids), ids_host.size() * sizeof(std::int32_t)));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&route), route_host.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&y), y_bytes));
        CUDA_CHECK(cudaMemcpy(x, x_host.data(), x_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ids, ids_host.data(), ids_host.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(route, route_host.data(), route_host.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(y, 0, y_bytes));
        experts->on_step(n, stream);
        experts->accumulate(0, x, ids, route, y, n, k, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> out(static_cast<std::size_t>(n) * hidden);
        CUDA_CHECK(cudaMemcpy(out.data(), y, y_bytes, cudaMemcpyDeviceToHost));
        if (lifted != nullptr) { *lifted = experts->take_profile().prefill_lifted; }
        cudaFree(x);
        cudaFree(ids);
        cudaFree(route);
        cudaFree(y);
        return out;
    };

    int failures = 0;
    const auto hot64 = run(64, 6, kLive);
    const auto half64 = run(64, 6, kLive / 2);
    const auto cold64 = run(64, 6, 0);
    const PrefillScore half = score_prefill(half64, hot64);
    const PrefillScore cold = score_prefill(cold64, hot64);
    std::cout << "prefill n=64 half-cold  cos " << half.cosine << "  max|" << half.max_abs << "|  rel "
              << half.rel_rms << "\n";
    std::cout << "prefill n=64 all-cold   cos " << cold.cosine << "  max|" << cold.max_abs << "|  rel "
              << cold.rel_rms << "\n";
    if (!prefill_ok(half) || !prefill_ok(cold)) { ++failures; }

    const auto hot520 = run(520, 1, 1);
    const auto cold520 = run(520, 1, 0);
    const PrefillScore split = score_prefill(cold520, hot520);
    std::cout << "prefill n=520 split     cos " << split.cosine << "  max|" << split.max_abs << "|  rel "
              << split.rel_rms << "\n";
    if (!prefill_ok(split)) { ++failures; }

    // Five cold experts of 1024 rows each: the balance lifts the three heaviest to the GPU.
    const auto hot1024 = run(1024, 6, kLive);
    std::uint64_t lifted = 0;
    const auto lift1024 = run(1024, 6, 1, 64, &lifted);
    const PrefillScore lift = score_prefill(lift1024, hot1024);
    std::cout << "prefill n=1024 lifted " << lifted << "  cos " << lift.cosine << "  max|" << lift.max_abs
              << "|  rel " << lift.rel_rms << "\n";
    if (lifted == 0 || !prefill_ok(lift)) { ++failures; }

    for (void* pointer : device_slabs) { cudaFree(pointer); }
    cudaStreamDestroy(stream);
    if (failures != 0) { std::cerr << "prefill parity FAILED\n"; }
    return failures == 0 ? 0 : 1;
}

} // namespace

int main() {
    const int prefill = prefill_parity();
    if (prefill != 0) { return prefill; }
    const char* root = std::getenv("NINFER_DS41_TINY");
    if (root == nullptr || root[0] == '\0') {
        std::cout << "NINFER_DS41_TINY is unset\n";
        return 77;
    }
    const std::filesystem::path base(root);
    const auto artifact = base / "ninfer" / "deepseek_v41.ninfer";
    const auto prompt_path = base / "golden" / "prompt_ids.npy";
    const auto len_path = base / "golden" / "prefill_len.npy";
    if (!std::filesystem::exists(artifact) || !std::filesystem::exists(prompt_path)) {
        std::cout << "tiny artifact is missing\n";
        return 77;
    }
    const auto prompt = ninfer::test::npy::load(prompt_path);
    const auto prefill_len = ninfer::test::npy::load(len_path);
    const int prefill_n = prefill_len.i32()[0];
    const std::int32_t* ids = prompt.i32();
    ninfer::DeviceContext device(0);
    LoadedModel gpu_model = load_model(artifact.string(), device);
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    RoutingStats stats;
    stats.layers = gpu_model.config.blocks();
    stats.experts = std::max(gpu_model.config.experts, gpu_model.config.mtp_experts);
    stats.prompts = 1;
    stats.counts.assign(static_cast<std::size_t>(stats.layers) * stats.experts, 0);
    Collect collect;
    collect.stats = &stats;
    set_route_observer(on_route, &collect);
    {
        SequenceState state(gpu_model, 128, stream);
        chunk(gpu_model, state, ids, prefill_n, 0, stream);
    }
    set_route_observer(nullptr, nullptr);
    const auto stats_path = base / "ninfer" / "deepseek_v41.routing_stats.bin";
    stats.save(stats_path.string());
    const RoutingStats loaded = RoutingStats::load(stats_path.string());
    std::int64_t total = 0;
    for (std::int64_t count : loaded.counts) { total += count; }
    const auto expect = static_cast<std::int64_t>(prefill_n) * gpu_model.config.experts_per_tok * gpu_model.config.layers;
    std::cout << "stats tokens " << loaded.tokens << "  routes " << total << "\n";
    if (total != expect) {
        std::cerr << "routing stats did not count the prefill\n";
        return 1;
    }

    int failures = 0;
    auto check = [&](const std::string& name, const RowScore& score) {
        std::cout << name << "  max|" << score.max_abs << "|  ulp " << score.max_ulp << "  cos " << score.cosine
                  << "  top1 " << (score.top1 ? "ok" : "DIFF") << "\n";
        if (!close(score)) { ++failures; }
    };

    for (int a = 0; a <= 6; ++a) {
        SequenceState fresh(gpu_model, 128, stream);
        chunk(gpu_model, fresh, ids, prefill_n, 0, stream);
        if (a > 0) { chunk(gpu_model, fresh, ids + prefill_n, a, prefill_n, stream); }
        const auto ref = chunk(gpu_model, fresh, ids + prefill_n + a, 1, prefill_n + a, stream);
        SequenceState replay(gpu_model, 128, stream);
        chunk(gpu_model, replay, ids, prefill_n, 0, stream);
        chunk(gpu_model, replay, ids + prefill_n, 6, prefill_n, stream);
        rollback_to(replay, prefill_n + a, stream);
        const auto got = chunk(gpu_model, replay, ids + prefill_n + a, 1, prefill_n + a, stream);
        check("rollback " + std::to_string(a), compare_row(got.data(), ref.data(), gpu_model.config.vocab));
    }

    const char* names[] = {"all-hot", "half-cold", "all-cold"};
    for (int mode = 0; mode < 3; ++mode) {
        LoadedModel hybrid_model = load_model(artifact.string(), device);
        HybridOptions options;
        options.max_seq = 128;
        options.adapt = false;
        options.forced = residency(hybrid_model, mode);
        options.stats = &loaded;
        hybrid_model.experts =
            std::make_unique<HybridExperts>(hybrid_model.config, hybrid_model.weights.layers, options);
        hybrid_model.expert_cap = 128;
        auto* hybrid = dynamic_cast<HybridExperts*>(hybrid_model.experts.get());
        std::cout << names[mode] << " hot " << hybrid->hot_count() << " cold " << hybrid->cold_count() << "  E[6] "
                  << hybrid->expected_cold_experts(6) << "\n";
        SequenceState gpu_state(gpu_model, 128, stream);
        SequenceState hy_state(hybrid_model, 128, stream);
        const auto gpu_prefill = chunk(gpu_model, gpu_state, ids, prefill_n, 0, stream);
        const auto hy_prefill = chunk(hybrid_model, hy_state, ids, prefill_n, 0, stream);
        check(std::string(names[mode]) + " prefill",
              compare_row(hy_prefill.data(), gpu_prefill.data(), gpu_model.config.vocab));

        SequenceState gpu_chunks(gpu_model, 128, stream);
        SequenceState hy_chunks(hybrid_model, 128, stream);
        for (int at = 0; at < prefill_n;) {
            const int n = std::min(7, prefill_n - at);
            const auto g = chunk(gpu_model, gpu_chunks, ids + at, n, at, stream);
            const auto h = chunk(hybrid_model, hy_chunks, ids + at, n, at, stream);
            if (at + n == prefill_n) {
                check(std::string(names[mode]) + " chunk7", compare_row(h.data(), g.data(), gpu_model.config.vocab));
            }
            at += n;
        }
        SequenceState gpu_wide(gpu_model, 128, stream);
        SequenceState hy_wide(hybrid_model, 128, stream);
        for (int at = 0; at < prefill_n;) {
            const int n = std::min(16, prefill_n - at);
            const auto g = chunk(gpu_model, gpu_wide, ids + at, n, at, stream);
            const auto h = chunk(hybrid_model, hy_wide, ids + at, n, at, stream);
            if (at + n == prefill_n) {
                check(std::string(names[mode]) + " chunk16", compare_row(h.data(), g.data(), gpu_model.config.vocab));
            }
            at += n;
        }

        chunk(gpu_model, gpu_state, ids + prefill_n, 6, prefill_n, stream);
        chunk(hybrid_model, hy_state, ids + prefill_n, 6, prefill_n, stream);
        rollback_to(gpu_state, prefill_n + 3, stream);
        rollback_to(hy_state, prefill_n + 3, stream);
        const auto g = chunk(gpu_model, gpu_state, ids + prefill_n + 3, 1, prefill_n + 3, stream);
        const auto h = chunk(hybrid_model, hy_state, ids + prefill_n + 3, 1, prefill_n + 3, stream);
        check(std::string(names[mode]) + " verify", compare_row(h.data(), g.data(), gpu_model.config.vocab));
    }

    {
        LoadedModel hybrid_model = load_model(artifact.string(), device);
        HybridOptions options;
        options.max_seq = 128;
        options.adapt = true;
        options.forced = residency(hybrid_model, 1);
        hybrid_model.experts =
            std::make_unique<HybridExperts>(hybrid_model.config, hybrid_model.weights.layers, options);
        hybrid_model.expert_cap = 128;
        auto* hybrid = dynamic_cast<HybridExperts*>(hybrid_model.experts.get());
        SequenceState gpu_state(gpu_model, 128, stream);
        SequenceState hy_state(hybrid_model, 128, stream);
        // A prefill-sized chunk gets the large swap budget; a decode step at most `decode_swaps`.
        const int tail = options.stage_above + 4;
        const int head = prefill_n - tail;
        if (head <= 0) { throw std::runtime_error("swap test prompt is too short"); }
        const auto head_g = chunk(gpu_model, gpu_state, ids, head, 0, stream);
        const auto head_h = chunk(hybrid_model, hy_state, ids, head, 0, stream);
        check("swap-head", compare_row(head_h.data(), head_g.data(), gpu_model.config.vocab));
        for (int e = 0; e < 4; ++e) { hybrid->note_count(0, e * 2 + 1, 1.0e6f); }
        const int before = hybrid->swap_count();
        const auto pre_g = chunk(gpu_model, gpu_state, ids + head, tail, head, stream);
        const auto pre_h = chunk(hybrid_model, hy_state, ids + head, tail, head, stream);
        check("swap-prefill", compare_row(pre_h.data(), pre_g.data(), gpu_model.config.vocab));
        const int at_boundary = hybrid->swap_count();
        for (int step = 0; step < 4; ++step) {
            hybrid->note_count(0, step * 2 + 1, 1.0e6f);
            const auto g = chunk(gpu_model, gpu_state, ids + prefill_n + step, 1, prefill_n + step, stream);
            const auto h = chunk(hybrid_model, hy_state, ids + prefill_n + step, 1, prefill_n + step, stream);
            check("swap " + std::to_string(step), compare_row(h.data(), g.data(), gpu_model.config.vocab));
        }
        std::cout << "swaps at boundary " << at_boundary - before << ", during decode "
                  << hybrid->swap_count() - at_boundary << "\n";
        if (at_boundary - before < 1 || hybrid->swap_count() - at_boundary > 4 * options.decode_swaps) {
            std::cerr << "expected a swap at the prefill boundary and at most decode_swaps per decode step\n";
            ++failures;
        }
    }

    {
        ninfer::models::deepseek_v41::LoadOptions opt;
        opt.defer_experts = true;
        LoadedModel deferred = load_model(artifact.string(), device, opt);
        const auto& bank = deferred.weights.layers[0].routed_w1;
        if (bank.base != nullptr || !bank.streamed || bank.count <= 0) {
            std::cerr << "defer_experts did not keep routed experts in the artifact\n";
            ++failures;
        } else {
            const char* defer_names[] = {"defer all-hot", "defer all-cold"};
            const int modes[] = {0, 2};
            for (int i = 0; i < 2; ++i) {
                HybridOptions options;
                options.max_seq = 128;
                options.adapt = false;
                options.forced = residency(deferred, modes[i]);
                options.artifact_path = artifact.string();
                deferred.experts =
                    std::make_unique<HybridExperts>(deferred.config, deferred.weights.layers, options);
                deferred.expert_cap = 128;
                SequenceState gpu_state(gpu_model, 128, stream);
                SequenceState hy_state(deferred, 128, stream);
                const auto gpu_prefill = chunk(gpu_model, gpu_state, ids, prefill_n, 0, stream);
                const auto hy_prefill = chunk(deferred, hy_state, ids, prefill_n, 0, stream);
                const auto pre = compare_row(hy_prefill.data(), gpu_prefill.data(), gpu_model.config.vocab);
                std::cout << defer_names[i] << " prefill  max|" << pre.max_abs << "|  ulp " << pre.max_ulp
                          << "  cos " << pre.cosine << "\n";
                if (pre.max_abs != 0.f || pre.max_ulp != 0.f || !pre.top1) { ++failures; }
                const auto g = chunk(gpu_model, gpu_state, ids + prefill_n, 1, prefill_n, stream);
                const auto h = chunk(deferred, hy_state, ids + prefill_n, 1, prefill_n, stream);
                const auto dec = compare_row(h.data(), g.data(), gpu_model.config.vocab);
                std::cout << defer_names[i] << " decode  max|" << dec.max_abs << "|  ulp " << dec.max_ulp
                          << "  cos " << dec.cosine << "\n";
                if (dec.max_abs != 0.f || dec.max_ulp != 0.f || !dec.top1) { ++failures; }
                deferred.experts.reset();
            }
        }
    }

    cudaStreamDestroy(stream);
    std::cout << (failures == 0 ? "hybrid ok\n" : "hybrid FAILED\n");
    return failures == 0 ? 0 : 1;
}
