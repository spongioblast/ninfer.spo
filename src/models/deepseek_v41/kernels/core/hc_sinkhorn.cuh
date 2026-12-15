#pragma once

#include "models/deepseek_v41/kernels/core/device_util.cuh"

namespace ninfer::models::deepseek_v41::kernels::detail {

__device__ __forceinline__ void sinkhorn_columns(float* comb, int hc, float eps) {
    for (int j = 0; j < hc; ++j) {
        float sum = eps;
        for (int i = 0; i < hc; ++i) sum += comb[i * hc + j];
        for (int i = 0; i < hc; ++i) comb[i * hc + j] /= sum;
    }
}

__device__ __forceinline__ void sinkhorn_rows(float* comb, int hc, float eps) {
    for (int i = 0; i < hc; ++i) {
        float sum = eps;
        for (int j = 0; j < hc; ++j) sum += comb[i * hc + j];
        for (int j = 0; j < hc; ++j) comb[i * hc + j] /= sum;
    }
}

// comb is row-major [hc, hc]. softmax ran over j (the fast index). Column j is normalized
// over i, matching hc_split_sinkhorn: sum over dim -2, then the alternating passes.
__device__ __forceinline__ void sinkhorn(const float* mixes, const float* scale, const float* base,
                                         int hc, int iters, float eps, float* pre, float* post,
                                         float* comb) {
    for (int i = 0; i < hc; ++i) {
        pre[i]  = sigmoid(mixes[i] * scale[0] + base[i]) + eps;
        post[i] = 2.f * sigmoid(mixes[hc + i] * scale[1] + base[hc + i]);
    }
    const float* raw = mixes + 2 * hc;
    const float* b   = base + 2 * hc;
    for (int i = 0; i < hc; ++i) {
        float m = raw[i * hc] * scale[2] + b[i * hc];
        comb[i * hc] = m;
        for (int j = 1; j < hc; ++j) {
            const float z    = raw[i * hc + j] * scale[2] + b[i * hc + j];
            comb[i * hc + j] = z;
            m                = fmaxf(m, z);
        }
        float sum = 0.f;
        for (int j = 0; j < hc; ++j) {
            const float e    = expf(comb[i * hc + j] - m);
            comb[i * hc + j] = e;
            sum += e;
        }
        for (int j = 0; j < hc; ++j) comb[i * hc + j] = comb[i * hc + j] / sum + eps;
    }
    sinkhorn_columns(comb, hc, eps);
    for (int pass = 1; pass < iters; ++pass) {
        sinkhorn_rows(comb, hc, eps);
        sinkhorn_columns(comb, hc, eps);
    }
}

} // namespace ninfer::models::deepseek_v41::kernels::detail
