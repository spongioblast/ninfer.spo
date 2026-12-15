#include "models/deepseek_v41/execution/hybrid.h"

#include "models/deepseek_v41/execution/hybrid_impl.cuh"

#include "core/device.h"
#include "ops/linear/mx/mx_moe_prefill.cuh"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <numeric>
#include <vector>

namespace ninfer::models::deepseek_v41 {
namespace {

// Starting estimates, scaled per layer by measured/estimated: pool wall time per cold expert and
// per routed row (31+31 workers), registered cold RAM in six pieces per expert, and the grouped
// GPU launch after the copies. The pool slows with machine state and with the copies' DRAM reads.
constexpr double kPoolExpertNs = 100000.0;
constexpr double kPoolRowNs = 2750.0;
constexpr double kLiftBytesPerNs = 38.0;
constexpr double kLiftLaunchNs = 1.5e6;
constexpr double kScaleBlend = 0.25;
constexpr double kScaleMin = 0.25;
constexpr double kScaleMax = 8.0;
// Short prefills are mostly fixed pool cost and would skew the CPU scale.
constexpr double kCalibrateNs = 5.0e6;
constexpr int kLiftMinRows = 32;
// Left free after the lift buffer for allocations made after the first prefill.
constexpr std::size_t kLiftMargin = std::size_t{2} << 30;

void blend(double& scale, double measured, double estimated) {
    if (estimated <= 0.0 || measured <= 0.0) { return; }
    const double ratio = std::clamp(measured / estimated, kScaleMin, kScaleMax);
    scale += kScaleBlend * (ratio - scale);
}

std::size_t lifted_bytes(const Held& expert) {
    return align256(expert.stride1) + align256(expert.stride3) + align256(expert.stride2);
}

} // namespace

bool HybridExperts::Impl::open_lift() {
    if (lift_open) { return lift_buf != nullptr; }
    lift_open = true;
    if (lift_max <= 0 || registered.empty() || slot_count <= 0 || prefill_cap <= 0) { return false; }
    std::size_t expert_bytes = 0;
    for (const Held& expert : held) {
        if (expert.present) { expert_bytes = std::max(expert_bytes, lifted_bytes(expert)); }
    }
    if (expert_bytes == 0) { return false; }
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    const std::size_t room = free_bytes > kLiftMargin ? free_bytes - kLiftMargin : 0;
    lift_max = static_cast<int>(std::min<std::size_t>({static_cast<std::size_t>(lift_max),
                                                       static_cast<std::size_t>(slot_count), room / expert_bytes}));
    if (lift_max <= 0) {
        std::fprintf(stderr, "hybrid experts: prefill lift off (%.1f GiB VRAM free)\n",
                     static_cast<double>(free_bytes) / 1073741824.0);
        return false;
    }
    const std::size_t buf_bytes = static_cast<std::size_t>(lift_max) * expert_bytes;
    if (cudaMalloc(reinterpret_cast<void**>(&lift_buf), buf_bytes) != cudaSuccess) {
        cudaGetLastError();
        lift_buf = nullptr;
        std::fprintf(stderr, "hybrid experts: prefill lift off (no %.2f GiB of VRAM)\n",
                     static_cast<double>(buf_bytes) / 1073741824.0);
        return false;
    }
    const std::size_t table_bytes = static_cast<std::size_t>(lift_max) * 3u * sizeof(std::uint8_t*);
    const std::size_t pair_bytes = static_cast<std::size_t>(prefill_cap) * 3u * sizeof(std::int32_t);
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&lift_tables), table_bytes));
    CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&lift_tables_host), table_bytes, cudaHostAllocPortable));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&lift_pairs), pair_bytes));
    CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&lift_pairs_host), pair_bytes, cudaHostAllocPortable));
    CUDA_CHECK(cudaEventCreateWithFlags(&lift_ready, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&lift_free, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreate(&lift_start));
    CUDA_CHECK(cudaEventCreate(&lift_end));
    std::fprintf(stderr, "hybrid experts: prefill lifts up to %d cold experts per layer to the GPU (%.2f GiB)\n",
                 lift_max, static_cast<double>(buf_bytes) / 1073741824.0);
    return true;
}

// Heaviest first while the copies (and the launch after them) end before the CPU pool
// finishes the experts that stay cold.
std::vector<char> HybridExperts::Impl::pick_lift(int layer, const std::vector<int>& which,
                                                 const std::vector<std::vector<int>>& tokens) {
    std::vector<char> lift(which.size(), 0);
    lift_cpu_est = 0.0;
    lift_copy_est = 0.0;
    if (!open_lift()) { return lift; }
    std::vector<int> order(which.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return tokens[static_cast<std::size_t>(a)].size() > tokens[static_cast<std::size_t>(b)].size();
    });
    double cpu = 0.0;
    for (const auto& rows : tokens) { cpu += kPoolExpertNs + kPoolRowNs * static_cast<double>(rows.size()); }
    double copy = kLiftLaunchNs;
    int lifted = 0;
    for (const int j : order) {
        const auto rows = static_cast<double>(tokens[static_cast<std::size_t>(j)].size());
        if (lifted == lift_max || rows < kLiftMinRows) { break; }
        const double saved = kPoolExpertNs + kPoolRowNs * rows;
        const double cost = static_cast<double>(lifted_bytes(at(layer, which[static_cast<std::size_t>(j)]))) /
                            kLiftBytesPerNs;
        if (lift_copy_scale * (copy + cost) > lift_cpu_scale * (cpu - saved)) { break; }
        copy += cost;
        cpu -= saved;
        lift[static_cast<std::size_t>(j)] = 1;
        ++lifted;
    }
    lift_cpu_est = cpu;
    lift_copy_est = lifted > 0 ? copy : 0.0;
    return lift;
}

std::uint64_t HybridExperts::Impl::settle_lift(bool lifted, double pool_ns) {
    if (lift_buf == nullptr) { return 0; }
    if (lift_cpu_est >= kCalibrateNs) { blend(lift_cpu_scale, pool_ns, lift_cpu_est); }
    if (!lifted) { return 0; }
    const auto wait0 = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaEventSynchronize(lift_end));
    const auto wait_ns = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - wait0).count());
    float gpu_ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, lift_start, lift_end));
    blend(lift_copy_scale, static_cast<double>(gpu_ms) * 1.0e6, lift_copy_est);
    return wait_ns;
}

// Copies the lifted experts into the lift buffer on the side stream and adds their grouped
// GPU prefill into y on `stream`. The host tables are free again here: the host waited on
// this layer's pref_ready, recorded on the side stream after the previous layer's copies.
void HybridExperts::Impl::issue_lift(int layer, const std::vector<int>& which,
                                     const std::vector<std::vector<int>>& tokens,
                                     const std::vector<std::vector<float>>& routes, const std::vector<char>& lift,
                                     const void* x, float* y, int n, cudaStream_t stream) {
    const std::size_t cap = static_cast<std::size_t>(prefill_cap);
    std::int32_t* token_host = lift_pairs_host;
    std::int32_t* slot_host = lift_pairs_host + cap;
    auto* route_host = reinterpret_cast<float*>(lift_pairs_host + 2u * cap);
    CUDA_CHECK(cudaStreamWaitEvent(side, lift_free, 0));
    CUDA_CHECK(cudaEventRecord(lift_start, side));
    std::size_t used = 0;
    int slots = 0;
    int pairs = 0;
    for (std::size_t j = 0; j < which.size(); ++j) {
        if (lift[j] == 0) { continue; }
        const Held& expert = at(layer, which[j]);
        std::uint8_t* const w1 = lift_buf + used;
        std::uint8_t* const w3 = w1 + align256(expert.stride1);
        std::uint8_t* const w2 = w3 + align256(expert.stride3);
        used += lifted_bytes(expert);
        std::uint8_t* const dev[3] = {w1, w3, w2};
        upload_cold(layer, expert, dev, side);
        lift_tables_host[slots] = w1;
        lift_tables_host[lift_max + slots] = w3;
        lift_tables_host[2 * lift_max + slots] = w2;
        for (std::size_t r = 0; r < tokens[j].size(); ++r) {
            token_host[pairs] = tokens[j][r];
            slot_host[pairs] = slots;
            route_host[pairs] = routes[j][r];
            ++pairs;
        }
        ++slots;
    }
    const std::size_t pair_bytes = static_cast<std::size_t>(pairs) * sizeof(std::int32_t);
    CUDA_CHECK(cudaMemcpyAsync(lift_tables, lift_tables_host,
                               static_cast<std::size_t>(lift_max) * 3u * sizeof(std::uint8_t*),
                               cudaMemcpyHostToDevice, side));
    CUDA_CHECK(cudaMemcpyAsync(lift_pairs, token_host, pair_bytes, cudaMemcpyHostToDevice, side));
    CUDA_CHECK(cudaMemcpyAsync(lift_pairs + cap, slot_host, pair_bytes, cudaMemcpyHostToDevice, side));
    CUDA_CHECK(cudaMemcpyAsync(lift_pairs + 2u * cap, route_host, pair_bytes, cudaMemcpyHostToDevice, side));
    CUDA_CHECK(cudaEventRecord(lift_ready, side));
    CUDA_CHECK(cudaStreamWaitEvent(stream, lift_ready, 0));
    ops::mx::MoePrefillArgs args;
    args.x_bf16 = x;
    args.tokens = n;
    args.pair_token = lift_pairs;
    args.pair_slot = lift_pairs + cap;
    args.pair_route = reinterpret_cast<const float*>(lift_pairs + 2u * cap);
    args.pairs = pairs;
    args.w1 = lift_tables;
    args.w3 = lift_tables + lift_max;
    args.w2 = lift_tables + 2 * lift_max;
    args.slots = slots;
    args.y = y;
    args.workspace = scratch;
    args.stream = stream;
    ops::mx::launch_moe_prefill(args);
    CUDA_CHECK(cudaEventRecord(lift_end, stream));
    CUDA_CHECK(cudaEventRecord(lift_free, stream));
}

} // namespace ninfer::models::deepseek_v41
