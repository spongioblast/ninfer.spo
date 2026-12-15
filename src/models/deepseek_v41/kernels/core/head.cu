#include "models/deepseek_v41/kernels/core/launch.h"

#include "core/device.h"
#include "models/deepseek_v41/kernels/core/device_util.cuh"

#include <stdexcept>

namespace ninfer::models::deepseek_v41::kernels {
namespace {

using detail::ld_bf16;
using detail::ld_bf16x8;
using detail::warp_sum;

void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}

template <int N>
__global__ void head_gemv_kernel(const __nv_bfloat16* __restrict__ x,
                                 const __nv_bfloat16* __restrict__ weight, float* __restrict__ logits,
                                 int dim, int vocab) {
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int warps = static_cast<int>(blockDim.x) >> 5;
    const int row   = static_cast<int>(blockIdx.x) * warps + warp;
    if (row >= vocab) return;
    const __nv_bfloat16* wrow = weight + static_cast<long long>(row) * dim;
    const bool vector =
        (reinterpret_cast<uintptr_t>(wrow) & 15u) == 0 && (reinterpret_cast<uintptr_t>(x) & 15u) == 0;
    const int vec = vector ? (dim & ~7) : 0;
    float acc[N];
#pragma unroll
    for (int t = 0; t < N; ++t) acc[t] = 0.f;
    for (int k = lane * 8; k < vec; k += 256) {
        float wv[8];
        ld_bf16x8(wrow + k, wv);
#pragma unroll
        for (int t = 0; t < N; ++t) {
            float xv[8];
            ld_bf16x8(x + static_cast<long long>(t) * dim + k, xv);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[t] = fmaf(xv[i], wv[i], acc[t]);
        }
    }
    for (int k = vec + lane; k < dim; k += 32) {
        const float wv = ld_bf16(wrow + k);
#pragma unroll
        for (int t = 0; t < N; ++t) {
            acc[t] = fmaf(ld_bf16(x + static_cast<long long>(t) * dim + k), wv, acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < N; ++t) {
        const float sum = warp_sum(acc[t]);
        if (lane == 0) logits[static_cast<long long>(t) * vocab + row] = sum;
    }
}

template <int N>
void launch_head(const __nv_bfloat16* x, const __nv_bfloat16* weight, float* logits, int dim,
                 int vocab, cudaStream_t stream) {
    constexpr int threads = 128;
    constexpr int warps   = threads / 32;
    const int blocks      = (vocab + warps - 1) / warps;
    head_gemv_kernel<N><<<blocks, threads, 0, stream>>>(x, weight, logits, dim, vocab);
}

__global__ void embed_kernel(const int32_t* __restrict__ ids, const __nv_bfloat16* __restrict__ table,
                             __nv_bfloat16* __restrict__ out, int dim, int copies) {
    const int token = static_cast<int>(blockIdx.x);
    const int id    = ids[token];
    const __nv_bfloat16* row = table + static_cast<long long>(id) * dim;
    for (int c = 0; c < copies; ++c) {
        __nv_bfloat16* dst = out + (static_cast<long long>(token) * copies + c) * dim;
        for (int k = static_cast<int>(threadIdx.x); k < dim; k += static_cast<int>(blockDim.x)) {
            dst[k] = row[k];
        }
    }
}

__global__ void confidence_kernel(const __nv_bfloat16* __restrict__ hidden,
                                  const __nv_bfloat16* __restrict__ markov, const float* __restrict__ weight,
                                  float* __restrict__ out, int hidden_dim, int markov_dim) {
    const int token = static_cast<int>(blockIdx.x);
    const int tid   = static_cast<int>(threadIdx.x);
    float acc       = 0.f;
    const __nv_bfloat16* h = hidden + static_cast<long long>(token) * hidden_dim;
    const __nv_bfloat16* m = markov + static_cast<long long>(token) * markov_dim;
    for (int k = tid; k < hidden_dim; k += 256) acc = fmaf(ld_bf16(h + k), weight[k], acc);
    for (int k = tid; k < markov_dim; k += 256) {
        acc = fmaf(ld_bf16(m + k), weight[hidden_dim + k], acc);
    }
    acc = detail::warp_sum(acc);
    __shared__ float warps[8];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) warps[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float sum = 0.f;
        for (int i = 0; i < 8; ++i) sum += warps[i];
        out[token] = sum;
    }
}

} // namespace

void embed(const int32_t* ids, const void* table, void* out, int n, int vocab, int dim,
           cudaStream_t stream) {
    require(n >= 0 && vocab > 0 && dim > 0, "embed: bad shape");
    if (n == 0) return;
    require(ids && table && out, "embed: null buffer");
    embed_kernel<<<n, 256, 0, stream>>>(ids, static_cast<const __nv_bfloat16*>(table),
                                        static_cast<__nv_bfloat16*>(out), dim, 1);
    CUDA_CHECK(cudaGetLastError());
    (void)vocab;
}

void embed_expand(const int32_t* ids, const void* table, void* out, int n, int vocab, int dim,
                  int hc, cudaStream_t stream) {
    require(n >= 0 && vocab > 0 && dim > 0 && hc > 0, "embed_expand: bad shape");
    if (n == 0) return;
    require(ids && table && out, "embed_expand: null buffer");
    embed_kernel<<<n, 256, 0, stream>>>(ids, static_cast<const __nv_bfloat16*>(table),
                                        static_cast<__nv_bfloat16*>(out), dim, hc);
    CUDA_CHECK(cudaGetLastError());
    (void)vocab;
}

void head(const void* x, const void* weight, float* logits, int n, int dim, int vocab,
          cudaStream_t stream) {
    require(n >= 0 && dim > 0 && vocab > 0, "head: bad shape");
    if (n == 0) return;
    require(x && weight && logits, "head: null buffer");
    const auto* xb = static_cast<const __nv_bfloat16*>(x);
    const auto* wb = static_cast<const __nv_bfloat16*>(weight);
    int done       = 0;
    while (done < n) {
        const int chunk = n - done > 6 ? 6 : n - done;
        const auto* xchunk = xb + static_cast<long long>(done) * dim;
        float* ychunk      = logits + static_cast<long long>(done) * vocab;
        switch (chunk) {
        case 1: launch_head<1>(xchunk, wb, ychunk, dim, vocab, stream); break;
        case 2: launch_head<2>(xchunk, wb, ychunk, dim, vocab, stream); break;
        case 3: launch_head<3>(xchunk, wb, ychunk, dim, vocab, stream); break;
        case 4: launch_head<4>(xchunk, wb, ychunk, dim, vocab, stream); break;
        case 5: launch_head<5>(xchunk, wb, ychunk, dim, vocab, stream); break;
        default: launch_head<6>(xchunk, wb, ychunk, dim, vocab, stream); break;
        }
        done += chunk;
    }
    CUDA_CHECK(cudaGetLastError());
}

void confidence(const void* hidden, const void* markov, const float* weight, float* out, int n,
                int hidden_dim, int markov_dim, cudaStream_t stream) {
    require(n >= 0 && hidden_dim > 0 && markov_dim >= 0, "confidence: bad shape");
    if (n == 0) return;
    require(hidden && weight && out && (markov_dim == 0 || markov), "confidence: null buffer");
    confidence_kernel<<<n, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(hidden),
                                            static_cast<const __nv_bfloat16*>(markov), weight, out,
                                            hidden_dim, markov_dim);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::models::deepseek_v41::kernels
