#include "models/deepseek_v41/kernels/core/launch.h"
#include "models/deepseek_v41/support/npy.h"

#include "core/device.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

struct Dev {
    void* p = nullptr;
    explicit Dev(std::size_t bytes) {
        if (bytes) CUDA_CHECK(cudaMalloc(&p, bytes));
    }
    ~Dev() {
        if (p) cudaFree(p);
    }
    Dev(const Dev&)            = delete;
    Dev& operator=(const Dev&) = delete;
};

int ordered_bf16(std::uint16_t bits) {
    return (bits & 0x8000u) ? (0x8000 - static_cast<int>(bits)) : static_cast<int>(bits);
}

float bf16_to_f(std::uint16_t bits) {
    std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
    float value;
    std::memcpy(&value, &u, 4);
    return value;
}

void check_bf16(const std::string& name, const std::uint16_t* got, const std::uint16_t* ref,
                std::size_t n) {
    int ulp       = 0;
    float max_abs = 0.f;
    for (std::size_t i = 0; i < n; ++i) {
        ulp     = std::max(ulp, std::abs(ordered_bf16(got[i]) - ordered_bf16(ref[i])));
        max_abs = std::max(max_abs, std::fabs(bf16_to_f(got[i]) - bf16_to_f(ref[i])));
    }
    std::cout << name << " bf16 max_ulp=" << ulp << " max_abs=" << max_abs << "\n";
    if (ulp > 1) {
        std::cout << "FAIL " << name << "\n";
        ++g_fail;
    }
}

void test_dequant(const std::filesystem::path& dir, const std::string& prefix) {
    using ninfer::models::deepseek_v41::kernels::engram_dequant;
    const auto packed = ninfer::test::npy::load(dir / (prefix + "_packed.npy"));
    const auto y      = ninfer::test::npy::load(dir / (prefix + "_y.npy"));
    const int n       = static_cast<int>(y.shape.at(0));
    const int cols    = static_cast<int>(y.shape.at(1));
    const int dim     = static_cast<int>(y.shape.at(2));
    const int row_bytes = static_cast<int>(packed.shape.at(1));
    Dev dp(packed.bytes.size()), dy(y.bytes.size());
    CUDA_CHECK(cudaMemcpy(dp.p, packed.bytes.data(), packed.bytes.size(), cudaMemcpyHostToDevice));
    engram_dequant(dp.p, dy.p, n, cols, dim, row_bytes, nullptr);
    std::vector<std::uint16_t> got(static_cast<std::size_t>(y.numel()));
    CUDA_CHECK(cudaMemcpy(got.data(), dy.p, got.size() * 2, cudaMemcpyDeviceToHost));
    check_bf16(prefix, got.data(), y.bf16_bits(), got.size());
}

void test_gate(const std::filesystem::path& dir, const std::string& prefix) {
    using ninfer::models::deepseek_v41::kernels::engram_gate;
    const auto h    = ninfer::test::npy::load(dir / (prefix + "_h.npy"));
    const auto kv   = ninfer::test::npy::load(dir / (prefix + "_kv.npy"));
    const auto q    = ninfer::test::npy::load(dir / (prefix + "_q.npy"));
    const auto k    = ninfer::test::npy::load(dir / (prefix + "_k.npy"));
    const auto mask = ninfer::test::npy::load(dir / (prefix + "_mask.npy"));
    const auto y    = ninfer::test::npy::load(dir / (prefix + "_y.npy"));
    const int n     = static_cast<int>(h.shape.at(0));
    const int hc    = static_cast<int>(h.shape.at(1));
    const int dim   = static_cast<int>(h.shape.at(2));
    Dev dh(h.bytes.size()), dkv(kv.bytes.size()), dq(q.bytes.size()), dk(k.bytes.size());
    Dev dm(mask.bytes.size()), dy(y.bytes.size());
    CUDA_CHECK(cudaMemcpy(dh.p, h.bytes.data(), h.bytes.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dkv.p, kv.bytes.data(), kv.bytes.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dq.p, q.bytes.data(), q.bytes.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dk.p, k.bytes.data(), k.bytes.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dm.p, mask.bytes.data(), mask.bytes.size(), cudaMemcpyHostToDevice));
    engram_gate(dh.p, dkv.p, dq.p, dk.p, static_cast<std::uint8_t*>(dm.p), 1e-20f, 1e-6f, dy.p, n,
                hc, dim, nullptr);
    std::vector<std::uint16_t> got(static_cast<std::size_t>(y.numel()));
    CUDA_CHECK(cudaMemcpy(got.data(), dy.p, got.size() * 2, cudaMemcpyDeviceToHost));
    check_bf16(prefix, got.data(), y.bf16_bits(), got.size());
}

} // namespace

int main() {
    try {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0) {
            std::cout << "SKIP no CUDA device\n";
            return 77;
        }
        const char* env = std::getenv("NINFER_DS41_FIXTURES");
        if (env == nullptr || env[0] == '\0') {
            std::cout << "SKIP engram fixtures\n";
            return 77;
        }
        const std::filesystem::path dir = std::filesystem::path(env) / "engram";
        if (!std::filesystem::exists(dir / "dequant_y.npy")) {
            std::cout << "SKIP engram fixtures\n";
            return 77;
        }
        test_dequant(dir, "dequant");
        test_dequant(dir, "dequant64");
        test_gate(dir, "gate_tiny");
        test_gate(dir, "gate_real");
        std::cout << (g_fail ? "FAILED\n" : "OK\n");
        return g_fail ? 1 : 0;
    } catch (const std::exception& ex) {
        std::cout << "FAIL exception " << ex.what() << "\n";
        return 1;
    }
}
