#pragma once

#include "ops/common/warp.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace ninfer::models::deepseek_v41::kernels::detail {

__device__ __forceinline__ float to_f(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ __nv_bfloat16 to_bf(float v) { return __float2bfloat16(v); }

__device__ __forceinline__ float neg_inf() { return __int_as_float(0xff800000u); }
__device__ __forceinline__ float pos_inf() { return __int_as_float(0x7f800000u); }

__device__ __forceinline__ float round_e2m1(float x) {
    const float a = fabsf(x);
    float mag;
    if (a <= 0.25f) {
        mag = 0.f;
    } else if (a < 0.75f) {
        mag = 0.5f;
    } else if (a <= 1.25f) {
        mag = 1.f;
    } else if (a < 1.75f) {
        mag = 1.5f;
    } else if (a <= 2.5f) {
        mag = 2.f;
    } else if (a < 3.5f) {
        mag = 3.f;
    } else if (a <= 5.f) {
        mag = 4.f;
    } else {
        mag = 6.f;
    }
    return copysignf(mag, x);
}

__device__ __forceinline__ void ue8m0_scale(float amax, float inv_max, float& scale, float& inv) {
    const float t       = amax * inv_max;
    const unsigned bits = __float_as_uint(t);
    const unsigned exp  = (bits >> 23) & 0xffu;
    const unsigned man  = bits & 0x7fffffu;
    const unsigned ue   = exp + (man != 0u);
    scale               = __uint_as_float(ue << 23);
    inv                 = __uint_as_float(static_cast<unsigned>(254u - ue) << 23);
}

// Kind 0: E4M3 + UE8M0, group 32 (window act_quant). Kind 1: E2M1 + UE8M0, group 32.
// Kind 2: E2M1 + E4M3 scales, group 16 (compressed KV). All threads of the block participate.
template <int Group, int Kind>
__device__ void quant_dequant(__nv_bfloat16* row, int n, int tid, int threads) {
    const int groups   = n / Group;
    const int parallel = threads / Group;
    const int sub      = tid % Group;
    const int which    = tid / Group;
    for (int base = 0; base < groups; base += parallel) {
        const int g = base + which;
        float x     = 0.f;
        if (g < groups) { x = to_f(row[g * Group + sub]); }
        float amax = fabsf(x);
        if constexpr (Group == 32) {
            amax = ninfer::ops::warp_max<32>(amax);
        } else {
            amax = ninfer::ops::warp_max<16>(amax);
        }
        if (g >= groups) { continue; }
        float scale, inv;
        if constexpr (Kind == 0) {
            ue8m0_scale(fmaxf(amax, 1.0e-4f), 1.0f / 448.0f, scale, inv);
            float scaled = fminf(fmaxf(x * inv, -448.f), 448.f);
            __nv_fp8_e4m3 enc;
            enc.__x = static_cast<unsigned char>(
                __nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E4M3));
            row[g * Group + sub] = to_bf(static_cast<float>(enc) * scale);
        } else if constexpr (Kind == 1) {
            ue8m0_scale(fmaxf(amax, 6.f * 0x1p-126f), 1.0f / 6.0f, scale, inv);
            const float scaled = fminf(fmaxf(x * inv, -6.f), 6.f);
            row[g * Group + sub] = to_bf(round_e2m1(scaled) * scale);
        } else {
            const float raw = fmaxf(amax, 6.f * 0x1p-9f) / 6.f;
            __nv_fp8_e4m3 enc;
            enc.__x = static_cast<unsigned char>(
                __nv_cvt_float_to_fp8(raw, __NV_SATFINITE, __NV_E4M3));
            scale = static_cast<float>(enc);
            const float scaled = fminf(fmaxf(__fdiv_rn(x, scale), -6.f), 6.f);
            row[g * Group + sub] = to_bf(round_e2m1(scaled) * scale);
        }
    }
}

__device__ __forceinline__ void rope_pair(float x0, float x1, float c, float s, bool inverse,
                                          float& y0, float& y1) {
    if (inverse) {
        y0 = __fadd_rn(__fmul_rn(x0, c), __fmul_rn(x1, s));
        y1 = __fsub_rn(__fmul_rn(x1, c), __fmul_rn(x0, s));
    } else {
        y0 = __fsub_rn(__fmul_rn(x0, c), __fmul_rn(x1, s));
        y1 = __fadd_rn(__fmul_rn(x0, s), __fmul_rn(x1, c));
    }
}

__device__ __forceinline__ void rope_tail(__nv_bfloat16* row, int n, int rope_dim, int pos, const float* table,
                          bool inverse, int tid, int threads) {
    const int pairs = rope_dim >> 1;
    const int base  = n - rope_dim;
    const float* freq = table + (static_cast<long long>(pos) * pairs * 2);
    for (int p = tid; p < pairs; p += threads) {
        float y0, y1;
        const float x0 = to_f(row[base + 2 * p]);
        const float x1 = to_f(row[base + 2 * p + 1]);
        rope_pair(x0, x1, freq[2 * p], freq[2 * p + 1], inverse, y0, y1);
        row[base + 2 * p]     = to_bf(y0);
        row[base + 2 * p + 1] = to_bf(y1);
    }
}

// Every thread calls this. Returns the block-wide sum.
__device__ __forceinline__ float block_sum(float value) {
    value = ninfer::ops::warp_sum(value);
    __shared__ float warp_totals[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) { warp_totals[warp] = value; }
    __syncthreads();
    const int warps = blockDim.x >> 5;
    float total     = (threadIdx.x < warps) ? warp_totals[lane] : 0.f;
    if (warp == 0) { total = ninfer::ops::warp_sum(total); }
    if (threadIdx.x == 0) { warp_totals[0] = total; }
    __syncthreads();
    return warp_totals[0];
}

// x is BF16 bits viewed as float after promotion. Result is BF16 of weight * x * rsqrt.
__device__ __forceinline__ void rmsnorm_bf16(const __nv_bfloat16* in, const float* weight, __nv_bfloat16* out,
                             int n, float eps, int tid, float* scratch) {
    float sumsq = 0.f;
    for (int d = tid; d < n; d += blockDim.x) {
        const float x = to_f(in[d]);
        scratch[d]    = x;
        sumsq         = fmaf(x, x, sumsq);
    }
    const float mean = block_sum(sumsq) / static_cast<float>(n);
    const float inv  = __fdiv_rn(1.f, sqrtf(mean + eps));
    for (int d = tid; d < n; d += blockDim.x) {
        out[d] = to_bf((weight[d] * scratch[d]) * inv);
    }
}

__device__ __forceinline__ void rmsnorm_from_fp32(const float* in, const float* weight, __nv_bfloat16* out, int n,
                                  float eps, int tid) {
    float sumsq = 0.f;
    for (int d = tid; d < n; d += blockDim.x) {
        const float x = to_f(to_bf(in[d]));
        sumsq         = fmaf(x, x, sumsq);
    }
    const float mean = block_sum(sumsq) / static_cast<float>(n);
    const float inv  = __fdiv_rn(1.f, sqrtf(mean + eps));
    for (int d = tid; d < n; d += blockDim.x) {
        const float x = to_f(to_bf(in[d]));
        out[d]        = to_bf((weight[d] * x) * inv);
    }
}

__device__ __forceinline__ unsigned ordered_score(float x) {
    const unsigned u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// One round-to-nearest-even to bf16, widened back to fp32 (low 16 bits clear).
__device__ __forceinline__ float round_bf(float v) { return to_f(to_bf(v)); }

// weights_proj is bf16. The python scale multiplies in fp32 and rounds once.
__device__ __forceinline__ float index_weight(float proj, float weight_scale) {
    return round_bf(proj * weight_scale);
}

// Per-head fp32 dot -> bf16, relu, times the bf16 weight, rounded to bf16 again.
__device__ __forceinline__ float index_head_prod(float dot, float weight) {
    return round_bf(fmaxf(round_bf(dot), 0.f) * weight);
}

// 16-bit total order of a value that has already been rounded to bf16.
__device__ __forceinline__ unsigned bf16_order_key(float rounded) {
    return ordered_score(rounded) >> 16;
}

} // namespace ninfer::models::deepseek_v41::kernels::detail
