#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::models::deepseek_v41::kernels::detail {

__device__ __forceinline__ float bf16_to_f(uint32_t bits) {
    return __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(bits)));
}

__device__ __forceinline__ float ld_bf16(const __nv_bfloat16* p) {
    return __bfloat162float(*p);
}

__device__ __forceinline__ __nv_bfloat16 st_bf16(float v) { return __float2bfloat16(v); }

// Eight bf16 values, 16-byte aligned.
__device__ __forceinline__ void ld_bf16x8(const __nv_bfloat16* p, float* o) {
    const uint4 u = *reinterpret_cast<const uint4*>(p);
    const unsigned w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        o[i * 2]     = bf16_to_f(w[i] & 0xffffu);
        o[i * 2 + 1] = bf16_to_f(w[i] >> 16);
    }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

__device__ __forceinline__ float sigmoid(float z) {
    if (z >= 0.f) {
        const float e = expf(-z);
        return 1.f / (1.f + e);
    }
    const float e = expf(z);
    return e / (1.f + e);
}

// PyTorch softplus, beta 1, threshold 20: x above 20 stays x.
__device__ __forceinline__ float softplus(float x) {
    if (x > 20.f) return x;
    if (x >= 0.f) return x + log1pf(expf(-x));
    return log1pf(expf(x));
}

__device__ __forceinline__ float sqrt_softplus(float x) { return sqrtf(softplus(x)); }

// Block-wide sum. `nthreads` is a power of two. Every thread must call this.
__device__ __forceinline__ float block_sum(float v, float* smem, int tid, int nthreads) {
    smem[tid] = v;
    __syncthreads();
    for (int offset = nthreads >> 1; offset > 0; offset >>= 1) {
        if (tid < offset) smem[tid] += smem[tid + offset];
        __syncthreads();
    }
    const float total = smem[0];
    __syncthreads();
    return total;
}

} // namespace ninfer::models::deepseek_v41::kernels::detail
