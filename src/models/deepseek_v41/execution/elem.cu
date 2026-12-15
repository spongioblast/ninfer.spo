#include "models/deepseek_v41/execution/elem.h"

#include "core/device.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ninfer::models::deepseek_v41::exec {
namespace {

__global__ void gemm_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                            void* __restrict__ y, int m, int n, int k, int fp32_out) {
    const int col = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    if (row >= m || col >= n) { return; }
    const __nv_bfloat16* a = x + static_cast<long long>(row) * k;
    const __nv_bfloat16* b = w + static_cast<long long>(col) * k;
    float acc = 0.f;
    for (int i = static_cast<int>(threadIdx.x); i < k; i += static_cast<int>(blockDim.x)) {
        acc += __bfloat162float(a[i]) * __bfloat162float(b[i]);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }
    __shared__ float warp[32];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    if (lane == 0) { warp[warp_id] = acc; }
    __syncthreads();
    if (warp_id == 0) {
        acc = lane < (static_cast<int>(blockDim.x) >> 5) ? warp[lane] : 0.f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, offset);
        }
        if (lane == 0) {
            const long long at = static_cast<long long>(row) * n + col;
            if (fp32_out) { static_cast<float*>(y)[at] = acc; }
            else { static_cast<__nv_bfloat16*>(y)[at] = __float2bfloat16(acc); }
        }
    }
}

__global__ void swiglu_kernel(const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up,
                              const float* __restrict__ route, float limit, __nv_bfloat16* __restrict__ h,
                              int n, int inter) {
    const int token = static_cast<int>(blockIdx.y);
    const int col   = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (token >= n || col >= inter) { return; }
    const long long at = static_cast<long long>(token) * inter + col;
    float g = __bfloat162float(gate[at]);
    float u = __bfloat162float(up[at]);
    if (limit > 0.f) {
        u = fminf(fmaxf(u, -limit), limit);
        g = fminf(g, limit);
    }
    const float silu = g / (1.f + expf(-g));
    const float scale = route != nullptr ? route[token] : 1.f;
    h[at] = __float2bfloat16(silu * u * scale);
}

__global__ void acc_kernel(const __nv_bfloat16* __restrict__ src, float* __restrict__ y, int count) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < count) { y[i] += __bfloat162float(src[i]); }
}

__global__ void pairs_kernel(const int* __restrict__ ids, const float* __restrict__ weights,
                             int* __restrict__ token, int* __restrict__ slot, float* __restrict__ route,
                             int n, int k) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n * k) { return; }
    token[i] = i / k;
    slot[i]  = ids[i];
    route[i] = weights[i];
}

__global__ void expert_route_kernel(const int* __restrict__ ids, const float* __restrict__ weights,
                                    int expert, float* __restrict__ route, int n, int k) {
    const int token = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (token >= n) { return; }
    float value = 0.f;
    const int* row = ids + static_cast<long long>(token) * k;
    const float* w = weights + static_cast<long long>(token) * k;
    for (int j = 0; j < k; ++j) {
        if (row[j] == expert) { value = w[j]; }
    }
    route[token] = value;
}

__global__ void scatter_kernel(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                               int n, int start, int slot, int targets, int dim) {
    const int token = static_cast<int>(blockIdx.y);
    const int col   = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (token >= n || col >= dim) { return; }
    const long long from = static_cast<long long>(token) * dim + col;
    const long long to =
        (static_cast<long long>(start + token) * targets + slot) * dim + col;
    dst[to] = src[from];
}

__global__ void add_kernel(float* __restrict__ dst, const float* __restrict__ bias, int vocab) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < vocab) { dst[i] += bias[i]; }
}

__global__ void argmax_kernel(const float* __restrict__ logits, int vocab, int* __restrict__ id) {
    __shared__ float best[32];
    __shared__ int index[32];
    float local = -1e30f;
    int which   = 0;
    for (int i = static_cast<int>(threadIdx.x); i < vocab; i += static_cast<int>(blockDim.x)) {
        const float v = logits[i];
        if (v > local) {
            local = v;
            which = i;
        }
    }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_down_sync(0xffffffffu, local, offset);
        const int other_i = __shfl_down_sync(0xffffffffu, which, offset);
        if (other > local) {
            local = other;
            which = other_i;
        }
    }
    if (lane == 0) {
        best[warp]  = local;
        index[warp] = which;
    }
    __syncthreads();
    if (warp == 0) {
        const int warps = static_cast<int>(blockDim.x) >> 5;
        local = lane < warps ? best[lane] : -1e30f;
        which = lane < warps ? index[lane] : 0;
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other = __shfl_down_sync(0xffffffffu, local, offset);
            const int other_i = __shfl_down_sync(0xffffffffu, which, offset);
            if (other > local) {
                local = other;
                which = other_i;
            }
        }
        if (lane == 0) { *id = which; }
    }
}

} // namespace

__global__ void gemm_serial_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                       const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ y,
                                       int m, int n, int k) {
    const int col = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    if (row >= m || col >= n) { return; }
    const __nv_bfloat16* a = x + static_cast<long long>(row) * k;
    const __nv_bfloat16* b = w + static_cast<long long>(col) * k;
    float acc = 0.f;
    int i = 0;
    // 16-byte loads, four in flight per operand; the sum still runs in address order.
    if (((reinterpret_cast<std::uintptr_t>(a) | reinterpret_cast<std::uintptr_t>(b)) & 15u) == 0) {
        for (; i + 32 <= k; i += 32) {
            uint4 av[4], bv[4];
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                av[v] = reinterpret_cast<const uint4*>(a + i)[v];
                bv[v] = reinterpret_cast<const uint4*>(b + i)[v];
            }
            const auto* ah = reinterpret_cast<const __nv_bfloat16*>(av);
            const auto* bh = reinterpret_cast<const __nv_bfloat16*>(bv);
#pragma unroll
            for (int j = 0; j < 32; ++j) { acc += __bfloat162float(ah[j]) * __bfloat162float(bh[j]); }
        }
    }
    for (; i < k; ++i) { acc += __bfloat162float(a[i]) * __bfloat162float(b[i]); }
    y[static_cast<long long>(row) * n + col] = __float2bfloat16(acc);
}

void linear_bf16(const void* x, int m, const void* weight, int rows, int cols, void* out, bool fp32_out,
                 cudaStream_t stream) {
    if (m <= 0) { return; }
    if (!fp32_out) {
        // One output per thread, K reduced in address order. That rounds to the same bf16 as an
        // FP32 dot, which is what the official BF16 linear is after reduced-precision GEMM is off.
        gemm_serial_bf16_kernel<<<dim3(rows, m), 1, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(weight),
            static_cast<__nv_bfloat16*>(out), m, rows, cols);
    } else {
        gemm_kernel<<<dim3(rows, m), 128, 0, stream>>>(static_cast<const __nv_bfloat16*>(x),
                                                       static_cast<const __nv_bfloat16*>(weight), out, m,
                                                       rows, cols, 1);
    }
    if (cudaGetLastError() != cudaSuccess) { throw std::runtime_error("deepseek bf16 gemm launch failed"); }
}

void swiglu_route(const void* gate, const void* up, const float* route, float limit, void* h, int n,
                  int inter, cudaStream_t stream) {
    if (n <= 0) { return; }
    const dim3 block(128);
    const dim3 grid((inter + 127) / 128, n);
    swiglu_kernel<<<grid, block, 0, stream>>>(static_cast<const __nv_bfloat16*>(gate),
                                              static_cast<const __nv_bfloat16*>(up), route, limit,
                                              static_cast<__nv_bfloat16*>(h), n, inter);
}

void accumulate_bf16(const void* src, float* y, int count, cudaStream_t stream) {
    if (count <= 0) { return; }
    acc_kernel<<<(count + 255) / 256, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(src), y, count);
}

void expand_pairs(const std::int32_t* ids, const float* weights, std::int32_t* pair_token,
                  std::int32_t* pair_slot, float* pair_route, int n, int k, cudaStream_t stream) {
    const int count = n * k;
    if (count <= 0) { return; }
    pairs_kernel<<<(count + 255) / 256, 256, 0, stream>>>(ids, weights, pair_token, pair_slot, pair_route,
                                                         n, k);
}

void route_for_expert(const std::int32_t* ids, const float* weights, int expert, float* route, int n,
                      int k, cudaStream_t stream) {
    if (n <= 0) { return; }
    expert_route_kernel<<<(n + 255) / 256, 256, 0, stream>>>(ids, weights, expert, route, n, k);
}

void scatter_hidden(const void* src, void* dst, int n, int start, int slot, int targets, int dim,
                    cudaStream_t stream) {
    if (n <= 0) { return; }
    const dim3 grid((dim + 127) / 128, n);
    scatter_kernel<<<grid, 128, 0, stream>>>(static_cast<const __nv_bfloat16*>(src),
                                             static_cast<__nv_bfloat16*>(dst), n, start, slot, targets,
                                             dim);
}

void add_logits(float* dst, const float* bias, int vocab, cudaStream_t stream) {
    add_kernel<<<(vocab + 255) / 256, 256, 0, stream>>>(dst, bias, vocab);
}

void argmax_row(const float* logits, int vocab, std::int32_t* id, cudaStream_t stream) {
    argmax_kernel<<<1, 256, 0, stream>>>(logits, vocab, id);
}

__global__ void promote_kernel(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, int n) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) { dst[i] = __bfloat162float(src[i]); }
}

void promote_bf16(const void* src, float* dst, int count, cudaStream_t stream) {
    if (count <= 0) { return; }
    promote_kernel<<<(count + 255) / 256, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(src), dst,
                                                           count);
}

} // namespace ninfer::models::deepseek_v41::exec
