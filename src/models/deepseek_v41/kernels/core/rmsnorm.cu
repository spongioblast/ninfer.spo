#include "models/deepseek_v41/kernels/core/launch.h"

#include "core/device.h"
#include "models/deepseek_v41/kernels/core/device_util.cuh"

#include <stdexcept>

namespace ninfer::models::deepseek_v41::kernels {
namespace {

using detail::bf16_to_f;
using detail::block_sum;
using detail::ld_bf16;
using detail::ld_bf16x8;
using detail::st_bf16;

void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}

__global__ void rmsnorm_kernel(const __nv_bfloat16* __restrict__ x,
                               const __nv_bfloat16* __restrict__ weight, float eps,
                               __nv_bfloat16* __restrict__ y, int dim) {
    const int token = static_cast<int>(blockIdx.x);
    const int tid   = static_cast<int>(threadIdx.x);
    const int nt    = static_cast<int>(blockDim.x);
    extern __shared__ float smem[];
    const __nv_bfloat16* row = x + static_cast<long long>(token) * dim;
    float sumsq              = 0.f;
    const bool vector        = (reinterpret_cast<uintptr_t>(row) & 15u) == 0;
    const int vec            = vector ? (dim & ~7) : 0;
    for (int k = tid * 8; k < vec; k += nt * 8) {
        float v[8];
        ld_bf16x8(row + k, v);
#pragma unroll
        for (int i = 0; i < 8; ++i) sumsq += v[i] * v[i];
    }
    for (int k = vec + tid; k < dim; k += nt) {
        const float v = ld_bf16(row + k);
        sumsq += v * v;
    }
    sumsq             = block_sum(sumsq, smem, tid, nt);
    const float rstd  = rsqrtf(sumsq / static_cast<float>(dim) + eps);
    __nv_bfloat16* out = y + static_cast<long long>(token) * dim;
    for (int k = tid * 8; k < vec; k += nt * 8) {
        float v[8];
        ld_bf16x8(row + k, v);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float w = ld_bf16(weight + k + i);
            out[k + i]    = st_bf16(w * v[i] * rstd);
        }
    }
    for (int k = vec + tid; k < dim; k += nt) {
        out[k] = st_bf16(ld_bf16(weight + k) * ld_bf16(row + k) * rstd);
    }
}

} // namespace

void rmsnorm(const void* x, const void* weight, float eps, void* y, int n, int dim,
             cudaStream_t stream) {
    require(n >= 0 && dim > 0, "rmsnorm: bad shape");
    if (n == 0) return;
    require(x && weight && y, "rmsnorm: null buffer");
    constexpr int threads = 256;
    rmsnorm_kernel<<<n, threads, threads * sizeof(float), stream>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(weight), eps,
        static_cast<__nv_bfloat16*>(y), dim);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::models::deepseek_v41::kernels
