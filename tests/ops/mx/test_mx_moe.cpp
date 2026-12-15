// DRAM-cycled decode MoE timings. Correctness of the same entry points is in test_mx_gpu.cpp.
#include "ops/linear/mx/mx_moe_decode.cuh"
#include "ops/linear/mx/mx_ops.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        cudaError_t _st = (expr);                                                                  \
        if (_st != cudaSuccess) {                                                                  \
            std::cerr << "cuda " << cudaGetErrorString(_st) << "\n";                               \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

struct Mem {
    void* p = nullptr;

    explicit Mem(std::size_t bytes) {
        if (bytes && cudaMalloc(&p, bytes) != cudaSuccess) p = nullptr;
    }

    Mem(const Mem&)            = delete;
    Mem& operator=(const Mem&) = delete;

    Mem(Mem&& other) noexcept : p(other.p) { other.p = nullptr; }

    Mem& operator=(Mem&& other) noexcept {
        if (this != &other) {
            if (p) cudaFree(p);
            p       = other.p;
            other.p = nullptr;
        }
        return *this;
    }

    ~Mem() {
        if (p) cudaFree(p);
    }

    template <typename T>
    T* as() {
        return static_cast<T*>(p);
    }
};

int sm_count() {
    int dev = 0, sms = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, dev);
    if (prop.major != 12) return 0;
    std::cout << "device " << prop.name << " sms=" << sms << "\n";
    return sms;
}

float replay_ms(cudaGraphExec_t exec, cudaStream_t stream, int warm, int iters) {
    for (int i = 0; i < warm; ++i) cudaGraphLaunch(exec, stream);
    cudaStreamSynchronize(stream);
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a, stream);
    for (int i = 0; i < iters; ++i) cudaGraphLaunch(exec, stream);
    cudaEventRecord(b, stream);
    cudaEventSynchronize(b);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms / static_cast<float>(iters);
}

void report(const char* name, float ms, double bytes, int copies) {
    const double tb     = bytes / (static_cast<double>(ms) * 1.0e-3) / 1.0e12;
    const double set_mb = bytes * static_cast<double>(copies) / 1.0e6;
    std::cout << "PERF " << name << " ms=" << ms << " TB/s=" << tb << " (" << (tb / 1.59 * 100.0)
              << "% of 1.59) bytes=" << bytes << " copies=" << copies << " setMB=" << set_mb
              << "\n";
}

int bench_routed(int tokens, int topk, int distinct, const char* name, bool with_shared = false,
                 int copies_override = 0) {
    const int pairs  = tokens * topk;
    const int slots  = distinct;
    const int copies = copies_override > 0 ? copies_override : (distinct <= 8 ? 5 : 2);
    constexpr std::size_t kUpCodes    = 2304ull * 5120;
    constexpr std::size_t kUpScales   = 72ull * 160;
    constexpr std::size_t kDownCodes  = 5120ull * 2304;
    constexpr std::size_t kDownScales = 160ull * 72;
    constexpr double kSharedBytes     = 3.0 * (11796480.0 + 11520.0);
    const std::size_t slab            = ninfer::ops::mx::kMxfp4SlabBytes;
    std::vector<Mem> storage;
    storage.reserve(static_cast<std::size_t>(copies * distinct * 3));
    std::vector<std::vector<const std::uint8_t*>> h1(copies), h3(copies), h2(copies);
    for (int c = 0; c < copies; ++c) {
        h1[c].resize(distinct);
        h3[c].resize(distinct);
        h2[c].resize(distinct);
        for (int s = 0; s < distinct; ++s) {
            storage.emplace_back(slab);
            storage.emplace_back(slab);
            storage.emplace_back(slab);
            auto* a = storage[storage.size() - 3].as<std::uint8_t>();
            auto* b = storage[storage.size() - 2].as<std::uint8_t>();
            auto* d = storage[storage.size() - 1].as<std::uint8_t>();
            if (!a || !b || !d) {
                std::cerr << "oom slabs\n";
                return 1;
            }
            cudaMemset(a, 0x30 + (s & 15), slab);
            cudaMemset(b, 0x44, slab);
            cudaMemset(d, 0x38, slab);
            h1[c][s] = a;
            h3[c][s] = b;
            h2[c][s] = d;
        }
    }

    struct Shared {
        std::uint8_t *w1, *s1, *w3, *s3, *w2, *s2;
    };

    std::vector<Shared> shared(static_cast<std::size_t>(with_shared ? copies : 0));
    if (with_shared) {
        for (int c = 0; c < copies; ++c) {
            storage.emplace_back(kUpCodes);
            storage.emplace_back(kUpScales);
            storage.emplace_back(kUpCodes);
            storage.emplace_back(kUpScales);
            storage.emplace_back(kDownCodes);
            storage.emplace_back(kDownScales);
            Shared item{storage[storage.size() - 6].as<std::uint8_t>(),
                        storage[storage.size() - 5].as<std::uint8_t>(),
                        storage[storage.size() - 4].as<std::uint8_t>(),
                        storage[storage.size() - 3].as<std::uint8_t>(),
                        storage[storage.size() - 2].as<std::uint8_t>(),
                        storage[storage.size() - 1].as<std::uint8_t>()};
            if (!item.w1 || !item.s1 || !item.w2) {
                std::cerr << "oom shared\n";
                return 1;
            }
            cudaMemset(item.w1, 0x3c, kUpCodes);
            cudaMemset(item.s1, 127, kUpScales);
            cudaMemset(item.w3, 0x3c, kUpCodes);
            cudaMemset(item.s3, 127, kUpScales);
            cudaMemset(item.w2, 0x3c, kDownCodes);
            cudaMemset(item.s2, 127, kDownScales);
            shared[static_cast<std::size_t>(c)] = item;
        }
    }
    if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) {
        std::cerr << "slabs " << cudaGetErrorString(err) << "\n";
        return 1;
    }
    std::vector<Mem> t1, t3, t2;
    for (int c = 0; c < copies; ++c) {
        t1.emplace_back(distinct * sizeof(void*));
        t3.emplace_back(distinct * sizeof(void*));
        t2.emplace_back(distinct * sizeof(void*));
        cudaMemcpy(t1.back().p, h1[c].data(), distinct * sizeof(void*), cudaMemcpyHostToDevice);
        cudaMemcpy(t3.back().p, h3[c].data(), distinct * sizeof(void*), cudaMemcpyHostToDevice);
        cudaMemcpy(t2.back().p, h2[c].data(), distinct * sizeof(void*), cudaMemcpyHostToDevice);
    }
    std::vector<int> token(pairs), slot(pairs);
    std::vector<float> route(pairs, 0.5f);
    for (int t = 0; t < tokens; ++t) {
        for (int k = 0; k < topk; ++k) {
            const int index = t * topk + k;
            token[index]    = t;
            slot[index]     = (t * topk + k) % distinct;
        }
    }
    Mem x(static_cast<std::size_t>(tokens) * 5120 * 2);
    Mem dt(pairs * 4), ds(pairs * 4), dr(pairs * 4), y(static_cast<std::size_t>(tokens) * 5120 * 4);
    std::vector<std::uint16_t> hx(static_cast<std::size_t>(tokens) * 5120, 0x3f00);
    CHECK(cudaMemcpy(x.p, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dt.p, token.data(), pairs * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(ds.p, slot.data(), pairs * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dr.p, route.data(), pairs * 4, cudaMemcpyHostToDevice));
    if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) {
        std::cerr << "setup " << cudaGetErrorString(err) << "\n";
        return 1;
    }
    const int y_floats = tokens * 5120;
    const std::size_t ws_bytes =
        ninfer::ops::mx::moe_decode_workspace(pairs, slots, with_shared ? tokens : 0);
    Mem ws(ws_bytes);
    if (!ws.p) {
        std::cerr << "oom workspace\n";
        return 1;
    }
    cudaStream_t stream = nullptr;
    CHECK(cudaStreamCreate(&stream));
    auto launch_one = [&](int c) {
        cudaMemsetAsync(y.p, 0, static_cast<std::size_t>(tokens) * 5120 * 4, stream);
        if (!with_shared) {
            ninfer::ops::mx::mxfp4_moe_ffn(
                x.p, tokens, dt.as<int>(), ds.as<int>(), dr.as<float>(), pairs,
                t1[c].as<const std::uint8_t*>(), t3[c].as<const std::uint8_t*>(),
                t2[c].as<const std::uint8_t*>(), slots, y.as<float>(), ws.p, stream);
            return;
        }
        ninfer::ops::mx::MoeDecodeArgs args;
        args.x_bf16      = x.p;
        args.tokens      = tokens;
        args.pair_token  = dt.as<int>();
        args.pair_slot   = ds.as<int>();
        args.pair_route  = dr.as<float>();
        args.pairs       = pairs;
        args.w1          = t1[c].as<const std::uint8_t*>();
        args.w3          = t3[c].as<const std::uint8_t*>();
        args.w2          = t2[c].as<const std::uint8_t*>();
        args.slots       = slots;
        args.shared_w1   = shared[static_cast<std::size_t>(c)].w1;
        args.shared_s1   = shared[static_cast<std::size_t>(c)].s1;
        args.shared_w3   = shared[static_cast<std::size_t>(c)].w3;
        args.shared_s3   = shared[static_cast<std::size_t>(c)].s3;
        args.shared_w2   = shared[static_cast<std::size_t>(c)].w2;
        args.shared_s2   = shared[static_cast<std::size_t>(c)].s2;
        args.shared_rows = tokens;
        args.y           = y.as<float>();
        args.workspace   = ws.p;
        args.stream      = stream;
        ninfer::ops::mx::launch_moe_decode(args);
    };
    auto run_exact = [&](bool tight, std::vector<std::uint32_t>& host) {
        ninfer::ops::mx::set_moe_decode_bulk_tight(tight);
        launch_one(0);
        CHECK(cudaStreamSynchronize(stream));
        host.resize(static_cast<std::size_t>(y_floats));
        CHECK(cudaMemcpy(host.data(), y.p, host.size() * sizeof(std::uint32_t), cudaMemcpyDeviceToHost));
        return 0;
    };
    std::vector<std::uint32_t> loose, tight_out;
    if (run_exact(false, loose) != 0) return 1;
    if (run_exact(true, tight_out) != 0) return 1;
    for (int i = 0; i < y_floats; ++i) {
        if (loose[static_cast<std::size_t>(i)] == tight_out[static_cast<std::size_t>(i)]) continue;
        std::cerr << name << " mismatch at " << i << " loose=0x" << std::hex
                  << loose[static_cast<std::size_t>(i)] << " tight=0x"
                  << tight_out[static_cast<std::size_t>(i)] << std::dec << "\n";
        return 1;
    }
    const double bytes = static_cast<double>(distinct) * 3.0 * static_cast<double>(slab) +
                         (with_shared ? kSharedBytes : 0.0);
    for (const bool tight : {false, true}) {
        const std::string label = std::string(name) + (tight ? " tight" : " loose");
        ninfer::ops::mx::set_moe_decode_bulk_tight(tight);
        for (int i = 0; i < copies; ++i) launch_one(i);
        CHECK(cudaStreamSynchronize(stream));
        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
        cudaEventRecord(ev0, stream);
        for (int rep = 0; rep < 2; ++rep)
            for (int c = 0; c < copies; ++c) launch_one(c);
        cudaEventRecord(ev1, stream);
        CHECK(cudaEventSynchronize(ev1));
        float dram_ms = 0.f;
        cudaEventElapsedTime(&dram_ms, ev0, ev1);
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        report((label + " dram").c_str(), dram_ms / static_cast<float>(2 * copies), bytes, copies);
        cudaGraph_t graph = nullptr;
        CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (int c = 0; c < copies; ++c) launch_one(c);
        CHECK(cudaStreamEndCapture(stream, &graph));
        cudaGraphExec_t exec = nullptr;
        CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        const float ms = replay_ms(exec, stream, 1, 4);
        report((label + " graph").c_str(), ms / static_cast<float>(copies), bytes, copies);
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
    }
    ninfer::ops::mx::set_moe_decode_bulk_tight(true);
    cudaStreamDestroy(stream);
    return 0;
}

} // namespace

int main() {
    if (sm_count() <= 0) {
        std::cout << "SKIP no SM120\n";
        return 77;
    }
    ninfer::ops::mx::set_moe_decode_bulk_tight(false);
    std::cout << "bulk T=1 up blocks/sm loose "
              << ninfer::ops::mx::moe_decode_bulk_blocks_per_sm(ninfer::ops::mx::kExpertHidden, 1, true)
              << "\n";
    ninfer::ops::mx::set_moe_decode_bulk_tight(true);
    std::cout << "bulk T=1 up blocks/sm tight "
              << ninfer::ops::mx::moe_decode_bulk_blocks_per_sm(ninfer::ops::mx::kExpertHidden, 1, true)
              << "\n";
    if (bench_routed(1, 6, 6, "decode T=1 top6") != 0) return 1;
    if (bench_routed(1, 6, 6, "decode T=1 top6+shared", true) != 0) return 1;
    if (bench_routed(1, 3, 3, "decode T=1 shared+3", true, 8) != 0) return 1;
    if (bench_routed(3, 6, 9, "decode T=3 top6") != 0) return 1;
    if (bench_routed(6, 6, 30, "decode T=6 top6 ~30") != 0) return 1;
    if (bench_routed(5, 3, 15, "decode dspark T=5 top3") != 0) return 1;
    std::cout << "OK moe bench\n";
    return 0;
}
