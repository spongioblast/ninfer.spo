#include "models/deepseek_v41/config.h"
#include "models/deepseek_v41/execution/hybrid.h"

#include "core/device.h"
#include "ops/linear/mx/mx_ops.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

using ninfer::models::deepseek_v41::Config;
using ninfer::models::deepseek_v41::HybridExperts;
using ninfer::models::deepseek_v41::HybridOptions;
using ninfer::models::deepseek_v41::LayerWeights;

float ms_of(cudaEvent_t a, cudaEvent_t b) {
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    return ms;
}

bool image_listed(const char* name) {
    const std::string command = std::string("cmd /c tasklist /NH /FI \"IMAGENAME eq ") + name +
                                "\" | findstr /I " + name + " >nul";
    return std::system(command.c_str()) == 0;
}

void wait_until_quiet() {
    const char* names[] = {"cl.exe", "nvcc.exe", "cicc.exe", "ptxas.exe", "ninja.exe", "link.exe"};
    for (int attempt = 0; attempt < 24; ++attempt) {
        bool busy = false;
        std::string who;
        for (const char* name : names) {
            if (image_listed(name)) {
                busy = true;
                who += name;
                who += " ";
            }
        }
        const bool converter = std::system("cmd /c tasklist /NH /FI \"PID eq 36764\" | findstr 36764 >nul") == 0;
        if (converter) {
            busy = true;
            who += "pid36764 ";
        }
        if (!busy) {
            std::cout << "quiet: compilers idle, pid 36764 not running\n";
            return;
        }
        std::cout << "waiting for " << who << "\n";
        std::this_thread::sleep_for(std::chrono::seconds(5));
    }
    std::cout << "still busy after 2 min; timing anyway\n";
}

} // namespace

int main() {
    wait_until_quiet();
    ninfer::DeviceContext device(0);
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    double gbps = 0;
    const double h2d = HybridExperts::measure_h2d(64ull << 20, 8, &gbps, stream);
    std::cout << "H2D 64MB x8  " << (h2d * 1e3) << " ms  " << gbps << " GB/s\n";

    constexpr int kLive = 6;
    constexpr int kCold = 3;
    const std::size_t slab = static_cast<std::size_t>(ninfer::ops::mx::kMxfp4SlabBytes);
    std::vector<void*> device_slabs(3);
    std::mt19937 rng(7);
    std::vector<std::uint8_t> host(slab);
    for (void*& pointer : device_slabs) {
        CUDA_CHECK(cudaMalloc(&pointer, slab * kLive));
        for (int expert = 0; expert < kLive; ++expert) {
            for (std::size_t i = 0; i < host.size(); i += 4096) { host[i] = static_cast<std::uint8_t>(rng()); }
            CUDA_CHECK(cudaMemcpy(static_cast<std::uint8_t*>(pointer) + expert * slab, host.data(), slab,
                                 cudaMemcpyHostToDevice));
        }
    }
    auto slab_at = [&](int matrix) { return static_cast<std::uint8_t*>(device_slabs[static_cast<std::size_t>(matrix)]); };

    Config config;
    config.vocab = 128;
    config.hidden = ninfer::ops::mx::kExpertHidden;
    config.intermediate = ninfer::ops::mx::kExpertIntermediate;
    config.layers = 1;
    config.heads = 64;
    config.head_dim = 128;
    config.window = 128;
    config.experts = 384;
    config.experts_per_tok = 6;
    config.swiglu_limit = 10.f;
    config.hc = 4;
    LayerWeights layer;
    layer.layer = 0;
    layer.routed_w1.base = slab_at(0);
    layer.routed_w3.base = slab_at(1);
    layer.routed_w2.base = slab_at(2);
    layer.routed_w1.count = layer.routed_w2.count = layer.routed_w3.count = kLive;
    layer.routed_w1.stride = layer.routed_w2.stride = layer.routed_w3.stride = slab;
    layer.routed_w1.scale_off = layer.routed_w2.scale_off = layer.routed_w3.scale_off = ninfer::ops::mx::kMxfp4ScaleBytes;
    layer.routed_w1.rows = config.intermediate;
    layer.routed_w1.cols = config.hidden;
    layer.routed_w3.rows = config.intermediate;
    layer.routed_w3.cols = config.hidden;
    layer.routed_w2.rows = config.hidden;
    layer.routed_w2.cols = config.intermediate;

    const int stride = config.experts;
    std::vector<std::uint8_t> half(static_cast<std::size_t>(stride), 0);
    std::vector<std::uint8_t> hot(half);
    for (int e = 0; e < kCold; ++e) { half[static_cast<std::size_t>(e)] = 1; }
    for (int e = 0; e < kLive; ++e) { hot[static_cast<std::size_t>(e)] = 1; }

    auto make = [&](const std::vector<std::uint8_t>& forced) {
        HybridOptions options;
        options.max_seq = 8;
        options.adapt = false;
        options.forced = forced;
        options.safety_bytes = 1ull << 30;
        return std::make_unique<HybridExperts>(config, std::vector<LayerWeights>{layer}, options);
    };
    std::cout << "page mode: 2MB requested; a 4KB line above means the lock-pages privilege was off\n";

    const int n = 1;
    const int k = 6;
    std::int32_t ids_host[6] = {0, 1, 2, 3, 4, 5};
    float route_host[6] = {0.2f, 0.2f, 0.2f, 0.15f, 0.15f, 0.1f};
    std::int32_t* ids = nullptr;
    float* route = nullptr;
    void* x = nullptr;
    float* y = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ids), sizeof(ids_host)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&route), sizeof(route_host)));
    CUDA_CHECK(cudaMalloc(&x, static_cast<std::size_t>(n) * config.hidden * 2u));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&y), static_cast<std::size_t>(n) * config.hidden * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(ids, ids_host, sizeof(ids_host), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(route, route_host, sizeof(route_host), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(x, 0, static_cast<std::size_t>(n) * config.hidden * 2u));

    auto time_step = [&](HybridExperts& experts, int iters, double* cpu_us) {
        experts.on_step(n, stream);
        for (int warm = 0; warm < 8; ++warm) {
            CUDA_CHECK(cudaMemsetAsync(y, 0, static_cast<std::size_t>(n) * config.hidden * sizeof(float), stream));
            experts.accumulate(0, x, ids, route, y, n, k, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        cudaEvent_t start{};
        cudaEvent_t stop{};
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        double cpu = 0;
        float total = 0.f;
        for (int i = 0; i < iters; ++i) {
            CUDA_CHECK(cudaEventRecord(start, stream));
            CUDA_CHECK(cudaMemsetAsync(y, 0, static_cast<std::size_t>(n) * config.hidden * sizeof(float), stream));
            experts.accumulate(0, x, ids, route, y, n, k, stream);
            CUDA_CHECK(cudaEventRecord(stop, stream));
            CUDA_CHECK(cudaEventSynchronize(stop));
            total += ms_of(start, stop);
            if (cpu_us != nullptr) { cpu += static_cast<double>(experts.last_cpu_ns()) / 1e3; }
        }
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        if (cpu_us != nullptr) { *cpu_us = cpu / static_cast<double>(iters); }
        return total / static_cast<float>(iters);
    };

    float mixed_ms = 0.f;
    double cpu_us = 0;
    {
        auto mixed = make(half);
        std::cout << "mixed hot " << mixed->hot_count() << " cold " << mixed->cold_count() << "\n";
        mixed_ms = time_step(*mixed, 8, &cpu_us);
    }
    const float hot_ms = time_step(*make(hot), 8, nullptr);
    const double overhead_us = mixed_ms * 1e3 - std::max(hot_ms * 1e3, cpu_us);
    std::cout << "decode mixed " << mixed_ms << " ms   hot " << hot_ms << " ms   cpu " << cpu_us
              << " us   overhead " << overhead_us << " us\n";

    std::cout << "staging (measured H2D, 3 slabs per cold expert, " << gbps << " GB/s)\n";
    const double expert_bytes = 3.0 * static_cast<double>(slab);
    for (int chunk : {1, 8, 16, 32, 64}) {
        const int colds = std::min(48, chunk * kCold);
        const double seconds = (expert_bytes * colds) / (gbps * 1e9);
        std::cout << "  chunk " << chunk << "  cold " << colds << "  " << (seconds * 1e3) << " ms\n";
    }
    for (void* pointer : device_slabs) { cudaFree(pointer); }
    cudaFree(ids);
    cudaFree(route);
    cudaFree(x);
    cudaFree(y);
    cudaStreamDestroy(stream);
    return 0;
}
