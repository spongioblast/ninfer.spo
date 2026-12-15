#include "models/deepseek_v41/kernels/core/launch.h"

#include "core/device.h"
#include "models/deepseek_v41/kernels/core/device_util.cuh"

#include <cmath>
#include <stdexcept>

namespace ninfer::models::deepseek_v41::kernels {
namespace {

using detail::ld_bf16;
using detail::ld_bf16x8;
using detail::sqrt_softplus;
using detail::warp_sum;

constexpr int kMaxTopK = 32;

void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}

__device__ float dot_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, int dim, int lane) {
    float acc          = 0.f;
    const bool vector  = ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b)) & 15u) == 0;
    const int vec      = vector ? (dim & ~7) : 0;
    for (int k = lane * 8; k < vec; k += 256) {
        float av[8], bv[8];
        ld_bf16x8(a + k, av);
        ld_bf16x8(b + k, bv);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc = fmaf(av[i], bv[i], acc);
    }
    for (int k = vec + lane; k < dim; k += 32) acc = fmaf(ld_bf16(a + k), ld_bf16(b + k), acc);
    return warp_sum(acc);
}

__global__ void router_score_kernel(const __nv_bfloat16* __restrict__ x,
                                    const __nv_bfloat16* __restrict__ weight, float* __restrict__ scores,
                                    int dim, int n_experts, float inv_temp) {
    const int expert = static_cast<int>(blockIdx.x);
    const int token  = static_cast<int>(blockIdx.y);
    const int lane   = static_cast<int>(threadIdx.x);
    const float dot  = dot_bf16(x + static_cast<long long>(token) * dim,
                                weight + static_cast<long long>(expert) * dim, dim, lane);
    if (lane == 0) {
        const float logit = dot * inv_temp;
        scores[static_cast<long long>(token) * n_experts + expert] = sqrt_softplus(logit);
    }
}

constexpr int kTileTokens    = 4;
constexpr int kTileExperts   = 8;
constexpr int kWarpsPerBlock = 4;
constexpr int kBlockTokens   = kWarpsPerBlock * kTileTokens;

// One warp owns kTileTokens by kTileExperts outputs. The block's four warps cover
// kBlockTokens consecutive tokens and the same experts, so those weight rows hit L1.
// Host precondition: dim % 8 == 0 and x, weight 16-byte aligned. Row stride is then a
// multiple of 16, every row is aligned, vec == dim, and dot_bf16's scalar tail is empty.
__global__ void __launch_bounds__(kWarpsPerBlock * 32, 1)
router_score_tiled_kernel(const __nv_bfloat16* __restrict__ x,
                          const __nv_bfloat16* __restrict__ weight, float* __restrict__ scores,
                          int n, int dim, int n_experts, float inv_temp) {
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int warp    = static_cast<int>(threadIdx.x) >> 5;
    const int expert0 = static_cast<int>(blockIdx.x) * kTileExperts;
    const int token0  = static_cast<int>(blockIdx.y) * kBlockTokens + warp * kTileTokens;
    if (token0 >= n) return;

    // Partial tiles load a live row (still aligned) and skip the store.
    const __nv_bfloat16* xrow[kTileTokens];
#pragma unroll
    for (int t = 0; t < kTileTokens; ++t) {
        const int token = (token0 + t < n) ? (token0 + t) : token0;
        xrow[t]         = x + static_cast<long long>(token) * dim;
    }
    const __nv_bfloat16* wrow[kTileExperts];
#pragma unroll
    for (int e = 0; e < kTileExperts; ++e) {
        const int expert = (expert0 + e < n_experts) ? (expert0 + e) : expert0;
        wrow[e]          = weight + static_cast<long long>(expert) * dim;
    }

    float acc[kTileTokens][kTileExperts];
#pragma unroll
    for (int t = 0; t < kTileTokens; ++t) {
#pragma unroll
        for (int e = 0; e < kTileExperts; ++e) acc[t][e] = 0.f;
    }

#pragma unroll 1
    for (int k = lane * 8; k < dim; k += 256) {
        float xv[kTileTokens][8];
#pragma unroll
        for (int t = 0; t < kTileTokens; ++t) ld_bf16x8(xrow[t] + k, xv[t]);
#pragma unroll
        for (int e = 0; e < kTileExperts; ++e) {
            float wv[8];
            ld_bf16x8(wrow[e] + k, wv);
#pragma unroll
            for (int t = 0; t < kTileTokens; ++t) {
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[t][e] = fmaf(xv[t][i], wv[i], acc[t][e]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < kTileTokens; ++t) {
#pragma unroll
        for (int e = 0; e < kTileExperts; ++e) acc[t][e] = warp_sum(acc[t][e]);
    }
    if (lane != 0) return;
#pragma unroll
    for (int t = 0; t < kTileTokens; ++t) {
        const int token = token0 + t;
        if (token >= n) continue;
#pragma unroll
        for (int e = 0; e < kTileExperts; ++e) {
            const int expert = expert0 + e;
            if (expert >= n_experts) continue;
            const float logit = acc[t][e] * inv_temp;
            scores[static_cast<long long>(token) * n_experts + expert] = sqrt_softplus(logit);
        }
    }
}

struct Candidate {
    float biased;
    float raw;
    int index;
};

__device__ bool better(Candidate a, Candidate b) {
    if (a.biased != b.biased) return a.biased > b.biased;
    return a.index < b.index;
}

__device__ Candidate warp_best(Candidate c) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        const Candidate o{__shfl_xor_sync(0xffffffffu, c.biased, m), __shfl_xor_sync(0xffffffffu, c.raw, m),
                          __shfl_xor_sync(0xffffffffu, c.index, m)};
        if (better(o, c)) c = o;
    }
    return c;
}

// One warp per token. `better` is a strict order, so round r takes the best candidate ranked
// after round r-1's pick: the same ids, order, and weight sums as an insertion sort.
__global__ void router_topk_kernel(const float* __restrict__ scores, const float* __restrict__ bias,
                                   const float* __restrict__ bias_vl,
                                   const std::uint8_t* __restrict__ image_mask, float route_scale,
                                   int normalize, int32_t* __restrict__ ids, float* __restrict__ weights,
                                   int n_experts, int k) {
    __shared__ Candidate best[kMaxTopK];
    const int token  = static_cast<int>(blockIdx.x);
    const int lane   = static_cast<int>(threadIdx.x);
    const bool image = image_mask != nullptr && bias_vl != nullptr && image_mask[token] != 0;
    const float* b   = image ? bias_vl : bias;
    const float* row = scores + static_cast<long long>(token) * n_experts;
    Candidate prev{INFINITY, 0.f, -1};
    for (int r = 0; r < k; ++r) {
        Candidate mine{-INFINITY, 0.f, 0x7fffffff};
        for (int e = lane; e < n_experts; e += 32) {
            const Candidate cand{row[e] + b[e], row[e], e};
            if (better(prev, cand) && better(cand, mine)) mine = cand;
        }
        prev = warp_best(mine);
        if (lane == 0) best[r] = prev;
    }
    if (lane != 0) return;
    float sum = 0.f;
    for (int i = 0; i < k; ++i) sum += best[i].raw;
    const float scale =
        (normalize && k > 1) ? route_scale / (sum + 1e-20f) : route_scale;
    int32_t* id_row = ids + static_cast<long long>(token) * k;
    float* w_row    = weights + static_cast<long long>(token) * k;
    for (int i = 0; i < k; ++i) {
        id_row[i] = best[i].index;
        w_row[i]  = best[i].raw * scale;
    }
}

} // namespace

void router(const void* x, const void* weight, const float* bias, const float* bias_vl,
            const std::uint8_t* image_mask, float gate_temp, float route_scale, bool normalize,
            int32_t* expert_ids, float* route_weights, void* workspace, int n, int dim,
            int n_experts, int k, cudaStream_t stream) {
    require(n >= 0 && dim > 0 && n_experts > 0 && k > 0 && k <= kMaxTopK && k <= n_experts,
            "router: bad shape");
    require(gate_temp != 0.f, "router: gate_temp is zero");
    if (n == 0) return;
    require(x && weight && bias && expert_ids && route_weights && workspace, "router: null buffer");
    require(n <= 65535 && n_experts <= 65535, "router: grid dimension exceeds 65535");
    auto* scores         = static_cast<float*>(workspace);
    const auto* x_bf     = static_cast<const __nv_bfloat16*>(x);
    const auto* w_bf     = static_cast<const __nv_bfloat16*>(weight);
    const float inv_temp = 1.f / gate_temp;

    const bool vector_rows =
        dim % 8 == 0 &&
        ((reinterpret_cast<uintptr_t>(x_bf) | reinterpret_cast<uintptr_t>(w_bf)) & 15u) == 0;
    if (vector_rows && n >= kBlockTokens) {
        const int expert_tiles = (n_experts + kTileExperts - 1) / kTileExperts;
        const int token_blocks = (n + kBlockTokens - 1) / kBlockTokens;
        router_score_tiled_kernel<<<dim3(expert_tiles, token_blocks), kWarpsPerBlock * 32, 0,
                                    stream>>>(x_bf, w_bf, scores, n, dim, n_experts, inv_temp);
    } else {
        router_score_kernel<<<dim3(n_experts, n), 32, 0, stream>>>(
            x_bf, w_bf, scores, dim, n_experts, inv_temp);
    }
    router_topk_kernel<<<n, 32, 0, stream>>>(scores, bias, bias_vl, image_mask, route_scale,
                                             normalize ? 1 : 0, expert_ids, route_weights,
                                             n_experts, k);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::models::deepseek_v41::kernels
