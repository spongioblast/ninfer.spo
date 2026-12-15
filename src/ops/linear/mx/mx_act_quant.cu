#include "ops/linear/mx/mx_ops.h"

#include "core/device.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::mx {
namespace {

constexpr float kInv448 = 1.0f / 448.0f;

__device__ __forceinline__ unsigned quant_byte(float x, float inv_scale) {
    const float scaled = fminf(fmaxf(x * inv_scale, -448.f), 448.f);
    return static_cast<unsigned>(__nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E4M3));
}

__global__ void act_quant_kernel(const __nv_bfloat16* __restrict__ x, std::int64_t ldx, int m,
                                 int k, std::uint8_t* __restrict__ q,
                                 std::uint8_t* __restrict__ s, bool wide_store) {
    const int blocks = k >> 5;
    const int work   = m * blocks;
    for (int job = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); job < work;
         job += static_cast<int>(blockDim.x * gridDim.x)) {
        const int row            = job / blocks;
        const int blk            = job - row * blocks;
        const __nv_bfloat16* src = x + static_cast<std::int64_t>(row) * ldx + (blk << 5);
        float values[32];
        float amax = 0.f;
#pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
            const uint4 packed     = *reinterpret_cast<const uint4*>(src + chunk * 8);
            const unsigned word[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float lo = __bfloat162float(__ushort_as_bfloat16(word[i] & 0xffffu));
                const float hi = __bfloat162float(__ushort_as_bfloat16(word[i] >> 16));
                values[chunk * 8 + i * 2]     = lo;
                values[chunk * 8 + i * 2 + 1] = hi;
                amax                          = fmaxf(amax, fabsf(lo));
                amax                          = fmaxf(amax, fabsf(hi));
            }
        }
        amax                                             = fmaxf(amax, 1.0e-4f);
        const float t                                    = amax * kInv448;
        const unsigned bits                              = __float_as_uint(t);
        const unsigned exp                               = (bits >> 23) & 0xffu;
        const unsigned man                               = bits & 0x7fffffu;
        const unsigned ue                                = exp + (man != 0u);
        s[static_cast<std::int64_t>(row) * blocks + blk] = static_cast<std::uint8_t>(ue);
        const float inv_s = __uint_as_float(static_cast<unsigned>(254u - ue) << 23);
        std::uint8_t* dst = q + (static_cast<std::int64_t>(row) * k + (blk << 5));
        if (wide_store) {
            unsigned word[8];
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                word[w] = quant_byte(values[w * 4], inv_s) | (quant_byte(values[w * 4 + 1], inv_s) << 8) |
                          (quant_byte(values[w * 4 + 2], inv_s) << 16) |
                          (quant_byte(values[w * 4 + 3], inv_s) << 24);
            }
            reinterpret_cast<uint4*>(dst)[0] = make_uint4(word[0], word[1], word[2], word[3]);
            reinterpret_cast<uint4*>(dst)[1] = make_uint4(word[4], word[5], word[6], word[7]);
        } else {
#pragma unroll
            for (int i = 0; i < 32; ++i)
                dst[i] = static_cast<std::uint8_t>(quant_byte(values[i], inv_s));
        }
    }
}

} // namespace

void act_quant_e4m3(const void* x_bf16, std::int64_t ldx, int m, int k, std::uint8_t* q_e4m3,
                    std::uint8_t* s_ue8m0, cudaStream_t stream) {
    if (m <= 0 || k <= 0) return;
    const int threads = 256;
    const int work    = m * (k >> 5);
    int sms           = 1;
    int device        = 0;
    if (cudaGetDevice(&device) == cudaSuccess) {
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    }
    const int blocks = std::max(1, std::min(work / threads + (work % threads != 0), sms * 8));
    act_quant_kernel<<<blocks, threads, 0, stream>>>(static_cast<const __nv_bfloat16*>(x_bf16), ldx,
                                                     m, k, q_e4m3, s_ue8m0,
                                                     (reinterpret_cast<std::uintptr_t>(q_e4m3) & 15u) == 0);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::mx
