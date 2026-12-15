#include "models/deepseek_v41/kernels/core/launch.h"

#include "core/device.h"
#include "models/deepseek_v41/kernels/core/device_util.cuh"

#include <cmath>
#include <cuda_fp8.h>
#include <stdexcept>

namespace ninfer::models::deepseek_v41::kernels {
namespace {

using detail::block_sum;
using detail::ld_bf16;
using detail::sigmoid;
using detail::st_bf16;

constexpr int kThreads = 256;

void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}

__device__ float e4m3_to_f(unsigned char bits) {
    __nv_fp8_e4m3 value;
    value.__x = bits;
    return static_cast<float>(value);
}

__global__ void engram_dequant_kernel(const std::uint8_t* __restrict__ packed,
                                      __nv_bfloat16* __restrict__ out, int head_dim, int row_bytes) {
    const int row             = static_cast<int>(blockIdx.x);
    const std::uint8_t* codes = packed + static_cast<long long>(row) * row_bytes;
    const std::uint8_t* scale = codes + head_dim;
    __nv_bfloat16* dst        = out + static_cast<long long>(row) * head_dim;
    for (int k = static_cast<int>(threadIdx.x); k < head_dim; k += kThreads) {
        const float s = ldexpf(1.f, static_cast<int>(scale[k >> 5]) - 127);
        dst[k]        = st_bf16(e4m3_to_f(codes[k]) * s);
    }
}

__global__ void engram_gate_kernel(const __nv_bfloat16* __restrict__ h,
                                   const __nv_bfloat16* __restrict__ kv,
                                   const __nv_bfloat16* __restrict__ q_weight,
                                   const __nv_bfloat16* __restrict__ k_weight,
                                   const std::uint8_t* __restrict__ token_mask, float eps,
                                   float clamp_value, float inv_sqrt_dim, __nv_bfloat16* __restrict__ out,
                                   int hc, int dim) {
    const int token = static_cast<int>(blockIdx.x);
    const int tid   = static_cast<int>(threadIdx.x);
    extern __shared__ float smem[];
    const int stride                 = (hc + 1) * dim;
    const __nv_bfloat16* h_row       = h + static_cast<long long>(token) * hc * dim;
    const __nv_bfloat16* kv_row      = kv + static_cast<long long>(token) * stride;
    const bool live                  = token_mask == nullptr || token_mask[token] != 0;
    float sumsq_h[8]                 = {};
    float sumsq_k[8]                 = {};
    float dot[8]                     = {};
    for (int d = tid; d < dim; d += kThreads) {
        for (int c = 0; c < hc; ++c) {
            const float hv  = ld_bf16(h_row + static_cast<long long>(c) * dim + d);
            const float kvv = ld_bf16(kv_row + static_cast<long long>(c) * dim + d);
            const float qk  = ld_bf16(q_weight + static_cast<long long>(c) * dim + d) *
                             ld_bf16(k_weight + static_cast<long long>(c) * dim + d);
            sumsq_h[c] += hv * hv;
            sumsq_k[c] += kvv * kvv;
            dot[c] = fmaf(hv * qk, kvv, dot[c]);
        }
    }
    for (int c = 0; c < hc; ++c) {
        sumsq_h[c] = block_sum(sumsq_h[c], smem, tid, kThreads);
        sumsq_k[c] = block_sum(sumsq_k[c], smem, tid, kThreads);
        dot[c]     = block_sum(dot[c], smem, tid, kThreads);
    }
    float* gates = smem;
    if (tid == 0) {
        const float inv_dim = 1.f / static_cast<float>(dim);
        for (int c = 0; c < hc; ++c) {
            float g = 0.f;
            if (live) {
                const float rstd = rsqrtf(sumsq_h[c] * inv_dim + eps) * rsqrtf(sumsq_k[c] * inv_dim + eps);
                const float scored = dot[c] * rstd * inv_sqrt_dim;
                const float mag    = fmaxf(fabsf(scored), clamp_value);
                g                  = sigmoid(copysignf(sqrtf(mag), scored));
            }
            gates[c] = g;
        }
    }
    __syncthreads();
    __nv_bfloat16* dst = out + static_cast<long long>(token) * hc * dim;
    for (int d = tid; d < dim; d += kThreads) {
        const float value = ld_bf16(kv_row + static_cast<long long>(hc) * dim + d);
        for (int c = 0; c < hc; ++c) {
            const float hv = ld_bf16(h_row + static_cast<long long>(c) * dim + d);
            dst[static_cast<long long>(c) * dim + d] = st_bf16(hv + gates[c] * value);
        }
    }
}

} // namespace

void engram_dequant(const void* packed, void* out, int n, int n_cols, int head_dim, int row_bytes,
                    cudaStream_t stream) {
    require(n >= 0 && n_cols > 0 && head_dim > 0 && head_dim % 32 == 0, "engram_dequant: bad shape");
    require(row_bytes >= head_dim + head_dim / 32, "engram_dequant: row_bytes too small");
    if (n == 0) return;
    require(packed && out, "engram_dequant: null buffer");
    const int rows = n * n_cols;
    engram_dequant_kernel<<<rows, kThreads, 0, stream>>>(static_cast<const std::uint8_t*>(packed),
                                                         static_cast<__nv_bfloat16*>(out), head_dim,
                                                         row_bytes);
    CUDA_CHECK(cudaGetLastError());
}

void engram_gate(const void* h, const void* kv, const void* q_weight, const void* k_weight,
                 const std::uint8_t* token_mask, float eps, float clamp_value, void* out, int n,
                 int hc, int dim, cudaStream_t stream) {
    require(n >= 0 && hc >= 1 && hc <= 8 && dim > 0, "engram_gate: bad shape");
    if (n == 0) return;
    require(h && kv && q_weight && k_weight && out, "engram_gate: null buffer");
    const float inv_sqrt_dim = static_cast<float>(1.0 / std::sqrt(static_cast<double>(dim)));
    engram_gate_kernel<<<n, kThreads, kThreads * sizeof(float), stream>>>(
        static_cast<const __nv_bfloat16*>(h), static_cast<const __nv_bfloat16*>(kv),
        static_cast<const __nv_bfloat16*>(q_weight), static_cast<const __nv_bfloat16*>(k_weight),
        token_mask, eps, clamp_value, inv_sqrt_dim, static_cast<__nv_bfloat16*>(out), hc, dim);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::models::deepseek_v41::kernels
