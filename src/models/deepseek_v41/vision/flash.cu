#include "models/deepseek_v41/vision/kernels.h"

#include "core/device.h"
#include "ops/common/math.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <stdexcept>

namespace ninfer::models::deepseek_v41::vision::gpu {
namespace {

// Non-causal bf16 flash attention. Gemma's vision kernel is head dim 72 and the prefill
// kernels are causal head dim 256, so neither covers this span. QK and P*V use tensor-core
// bf16 with fp32 accumulators; the online softmax stays fp32 and P is stored as bf16.

__device__ __forceinline__ float softmax_exp(float x) { return exp2f(x * 1.4426950408889634f); }

__device__ __forceinline__ float rescale(float previous, float next, float scale) {
    if (previous == -CUDART_INF_F) { return 0.f; }
    return softmax_exp((previous - next) * scale);
}

__global__ void rope_qkv_kernel(__nv_bfloat16* qkv, const float* cos, const float* sin, int tokens,
                                int dim, int heads) {
    const int token = static_cast<int>(blockIdx.x);
    if (token >= tokens) { return; }
    const int head_dim = dim / heads;
    const int half     = head_dim / 2;
    const int stride   = dim * 3;
    const float* ctab  = cos + static_cast<long long>(token) * half;
    const float* stab  = sin + static_cast<long long>(token) * half;
    __nv_bfloat16* base = qkv + static_cast<long long>(token) * stride;
    for (int idx = static_cast<int>(threadIdx.x); idx < heads * half; idx += static_cast<int>(blockDim.x)) {
        const int head = idx / half;
        const int i    = idx - head * half;
        const float c  = ctab[i];
        const float s  = stab[i];
        __nv_bfloat16* q = base + head * head_dim + i;
        __nv_bfloat16* k = base + dim + head * head_dim + i;
        const float qa = __bfloat162float(q[0]);
        const float qb = __bfloat162float(q[half]);
        const float ka = __bfloat162float(k[0]);
        const float kb = __bfloat162float(k[half]);
        q[0]    = __float2bfloat16(qa * c - qb * s);
        q[half] = __float2bfloat16(qb * c + qa * s);
        k[0]    = __float2bfloat16(ka * c - kb * s);
        k[half] = __float2bfloat16(kb * c + ka * s);
    }
}

template <int Rows, int D, int S>
__device__ void stage_rows(__nv_bfloat16* dst, const __nv_bfloat16* src, int stride, int base,
                           int token0, int tokens, int tid, int threads) {
    static_assert(S >= D && S % 8 == 0, "smem stride must cover the head and stay aligned");
    constexpr int kVecs = D / 8;
    for (int chunk = tid; chunk < Rows * kVecs; chunk += threads) {
        const int row     = chunk / kVecs;
        const int d       = (chunk - row * kVecs) * 8;
        const int token   = token0 + row;
        const bool inside = token < tokens;
        const __nv_bfloat16* from =
            src + static_cast<long long>(inside ? token : 0) * stride + base + d;
        ninfer::ops::cp_async_zfill<16, ninfer::ops::Cache::cg>(
            dst + static_cast<long long>(row) * S + d, from, inside ? 16 : 0);
    }
}

template <int D, int Bc, int S>
__device__ void qk_scores(float (&s)[Bc / 8][4], const unsigned (&qf)[D / 16][4],
                          const __nv_bfloat16* keys, int lane) {
    constexpr int kSteps = D / 16;
    constexpr int kTiles = Bc / 8;
    const int k_row      = (lane & 7) + (lane >> 4) * 8;
    const int k_col      = ((lane >> 3) & 1) * 8;
#pragma unroll
    for (int nt = 0; nt < kTiles; ++nt) { s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f; }
#pragma unroll
    for (int step = 0; step < kSteps; ++step) {
#pragma unroll
        for (int nt = 0; nt < kTiles; nt += 2) {
            unsigned b0, b1, b2, b3;
            ninfer::ops::ldmatrix_x4(
                b0, b1, b2, b3,
                ninfer::ops::smem_addr(keys + (nt * 8 + k_row) * S + k_col + step * 16));
            ninfer::ops::mma_bf16(s[nt][0], s[nt][1], s[nt][2], s[nt][3], qf[step][0], qf[step][1],
                                  qf[step][2], qf[step][3], b0, b1);
            ninfer::ops::mma_bf16(s[nt + 1][0], s[nt + 1][1], s[nt + 1][2], s[nt + 1][3],
                                  qf[step][0], qf[step][1], qf[step][2], qf[step][3], b2, b3);
        }
    }
}

template <bool Full, int D, int Bc, int S>
__device__ void apply_tile(float (&s)[Bc / 8][4], float (&acc)[D / 8][4], const __nv_bfloat16* vals,
                           int k0, int tokens, int lane, int lid, int v_row, int v_col, float scale,
                           float& max0, float& max1, float& sum0, float& sum1) {
    constexpr int kTiles    = Bc / 8;
    constexpr int kPvSteps  = Bc / 16;
    constexpr int kDimTiles = D / 8;
    float tile0             = -CUDART_INF_F;
    float tile1             = -CUDART_INF_F;
#pragma unroll
    for (int nt = 0; nt < kTiles; ++nt) {
        if constexpr (!Full) {
            const int key = k0 + nt * 8 + 2 * lid;
            if (key >= tokens) { s[nt][0] = s[nt][2] = -CUDART_INF_F; }
            if (key + 1 >= tokens) { s[nt][1] = s[nt][3] = -CUDART_INF_F; }
        }
        tile0 = fmaxf(tile0, fmaxf(s[nt][0], s[nt][1]));
        tile1 = fmaxf(tile1, fmaxf(s[nt][2], s[nt][3]));
    }
    tile0 = ninfer::ops::warp_max<4>(tile0);
    tile1 = ninfer::ops::warp_max<4>(tile1);
    const float new0   = fmaxf(max0, tile0);
    const float new1   = fmaxf(max1, tile1);
    const float alpha0 = rescale(max0, new0, scale);
    const float alpha1 = rescale(max1, new1, scale);

    float part0 = 0.f;
    float part1 = 0.f;
    unsigned pfrag[kPvSteps][4];
#pragma unroll
    for (int nt = 0; nt < kTiles; ++nt) {
        float p00, p01, p10, p11;
        if constexpr (Full) {
            p00 = softmax_exp((s[nt][0] - new0) * scale);
            p01 = softmax_exp((s[nt][1] - new0) * scale);
            p10 = softmax_exp((s[nt][2] - new1) * scale);
            p11 = softmax_exp((s[nt][3] - new1) * scale);
        } else {
            p00 = s[nt][0] == -CUDART_INF_F ? 0.f : softmax_exp((s[nt][0] - new0) * scale);
            p01 = s[nt][1] == -CUDART_INF_F ? 0.f : softmax_exp((s[nt][1] - new0) * scale);
            p10 = s[nt][2] == -CUDART_INF_F ? 0.f : softmax_exp((s[nt][2] - new1) * scale);
            p11 = s[nt][3] == -CUDART_INF_F ? 0.f : softmax_exp((s[nt][3] - new1) * scale);
        }
        part0 += p00 + p01;
        part1 += p10 + p11;
        const int pk        = nt >> 1;
        const int slot      = (nt & 1) * 2;
        pfrag[pk][slot]     = ninfer::ops::pack_bf16x2(p00, p01);
        pfrag[pk][slot + 1] = ninfer::ops::pack_bf16x2(p10, p11);
    }
    sum0 = sum0 * alpha0 + part0;
    sum1 = sum1 * alpha1 + part1;
#pragma unroll
    for (int n = 0; n < kDimTiles; ++n) {
        acc[n][0] *= alpha0;
        acc[n][1] *= alpha0;
        acc[n][2] *= alpha1;
        acc[n][3] *= alpha1;
    }
#pragma unroll
    for (int step = 0; step < kPvSteps; ++step) {
#pragma unroll
        for (int n = 0; n < kDimTiles; n += 2) {
            unsigned b0, b1, b2, b3;
            ninfer::ops::ldmatrix_x4_t(
                b0, b1, b2, b3,
                ninfer::ops::smem_addr(vals + (step * 16 + v_row) * S + n * 8 + v_col));
            ninfer::ops::mma_bf16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], pfrag[step][0],
                                  pfrag[step][1], pfrag[step][2], pfrag[step][3], b0, b1);
            ninfer::ops::mma_bf16(acc[n + 1][0], acc[n + 1][1], acc[n + 1][2], acc[n + 1][3],
                                  pfrag[step][0], pfrag[step][1], pfrag[step][2], pfrag[step][3], b2,
                                  b3);
        }
    }
    max0 = new0;
    max1 = new1;
}

template <int D, int Br, int Bc, int S>
__launch_bounds__(Br * 2) __global__ void flash_kernel(const __nv_bfloat16* __restrict__ qkv,
                                                       __nv_bfloat16* __restrict__ out, int tokens,
                                                       int dim, float scale) {
    constexpr int kThreads  = Br * 2;
    constexpr int kQkSteps  = D / 16;
    constexpr int kKeyTiles = Bc / 8;
    constexpr int kDimTiles = D / 8;
    static_assert(D == 16 || D == 64, "vision flash attention is built for head dim 16 and 64");
    static_assert(Bc == 64, "vision flash attention tiles 64 keys");
    static_assert(S >= D && S % 8 == 0, "smem stride must cover the head and stay aligned");

    __shared__ __align__(16) __nv_bfloat16 q_s[Br * S];
    __shared__ __align__(16) __nv_bfloat16 k_s[Bc * S];
    __shared__ __align__(16) __nv_bfloat16 v_s[Bc * S];

    const int q0   = static_cast<int>(blockIdx.x) * Br;
    const int head = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;
    if (q0 >= tokens) { return; }

    const int stride = dim * 3;
    const int q_base = head * D;
    const int k_base = dim + head * D;
    const int v_base = dim * 2 + head * D;
    const int v_row  = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int v_col  = (lane >> 4) * 8;

    stage_rows<Br, D, S>(q_s, qkv, stride, q_base, q0, tokens, tid, kThreads);
    ninfer::ops::cp_commit();
    ninfer::ops::cp_wait<0>();
    __syncthreads();

    unsigned qf[kQkSteps][4];
    {
        const int row = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
        const int col = (lane >> 4) * 8;
#pragma unroll
        for (int step = 0; step < kQkSteps; ++step) {
            ninfer::ops::ldmatrix_x4(qf[step][0], qf[step][1], qf[step][2], qf[step][3],
                                     ninfer::ops::smem_addr(q_s + row * S + col + step * 16));
        }
    }
    __syncthreads();

    float acc[kDimTiles][4];
#pragma unroll
    for (int n = 0; n < kDimTiles; ++n) { acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f; }
    float max0 = -CUDART_INF_F;
    float max1 = -CUDART_INF_F;
    float sum0 = 0.f;
    float sum1 = 0.f;

    const int tiles = (tokens + Bc - 1) / Bc;
    stage_rows<Bc, D, S>(k_s, qkv, stride, k_base, 0, tokens, tid, kThreads);
    ninfer::ops::cp_commit();

    for (int tile = 0; tile < tiles; ++tile) {
        const int k0 = tile * Bc;
        ninfer::ops::cp_wait<0>();
        __syncthreads();
        stage_rows<Bc, D, S>(v_s, qkv, stride, v_base, k0, tokens, tid, kThreads);
        ninfer::ops::cp_commit();
        float s[kKeyTiles][4];
        qk_scores<D, Bc, S>(s, qf, k_s, lane);
        ninfer::ops::cp_wait<0>();
        __syncthreads();
        if (tile + 1 < tiles) {
            stage_rows<Bc, D, S>(k_s, qkv, stride, k_base, k0 + Bc, tokens, tid, kThreads);
            ninfer::ops::cp_commit();
        }
        if (k0 + Bc <= tokens) {
            apply_tile<true, D, Bc, S>(s, acc, v_s, k0, tokens, lane, lid, v_row, v_col, scale, max0,
                                       max1, sum0, sum1);
        } else {
            apply_tile<false, D, Bc, S>(s, acc, v_s, k0, tokens, lane, lid, v_row, v_col, scale,
                                        max0, max1, sum0, sum1);
        }
        __syncthreads();
    }

    sum0             = ninfer::ops::warp_sum<4>(sum0);
    sum1             = ninfer::ops::warp_sum<4>(sum1);
    const float inv0 = sum0 > 0.f ? 1.f / sum0 : 0.f;
    const float inv1 = sum1 > 0.f ? 1.f / sum1 : 0.f;
    const int row0   = q0 + warp * 16 + gid;
    const int row1   = row0 + 8;
#pragma unroll
    for (int n = 0; n < kDimTiles; ++n) {
        const int d = n * 8 + 2 * lid;
        if (row0 < tokens) {
            const unsigned packed = ninfer::ops::pack_bf16x2(acc[n][0] * inv0, acc[n][1] * inv0);
            *reinterpret_cast<unsigned*>(out + static_cast<long long>(row0) * dim + head * D + d) =
                packed;
        }
        if (row1 < tokens) {
            const unsigned packed = ninfer::ops::pack_bf16x2(acc[n][2] * inv1, acc[n][3] * inv1);
            *reinterpret_cast<unsigned*>(out + static_cast<long long>(row1) * dim + head * D + d) =
                packed;
        }
    }
}

template <int D, int Br, int S>
void launch_flash(const __nv_bfloat16* qkv, __nv_bfloat16* attn, int tokens, int dim, int heads,
                  float scale, cudaStream_t stream) {
    constexpr int kThreads = Br * 2;
    const dim3 grid((tokens + Br - 1) / Br, heads);
    flash_kernel<D, Br, 64, S><<<grid, kThreads, 0, stream>>>(qkv, attn, tokens, dim, scale);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void flash_attend(void* qkv, void* attn, const float* cos, const float* sin, int tokens, int dim,
                  int heads, cudaStream_t stream) {
    if (qkv == nullptr || attn == nullptr || cos == nullptr || sin == nullptr) {
        throw std::invalid_argument("vision flash attention is missing a buffer");
    }
    if (tokens <= 0 || heads <= 0 || dim <= 0 || dim % heads != 0) {
        throw std::invalid_argument("vision flash attention shape is invalid");
    }
    const int head_dim = dim / heads;
    const float scale  = 1.f / sqrtf(static_cast<float>(head_dim));
    auto* qkv_bf       = static_cast<__nv_bfloat16*>(qkv);
    rope_qkv_kernel<<<tokens, 128, 0, stream>>>(qkv_bf, cos, sin, tokens, dim, heads);
    CUDA_CHECK(cudaGetLastError());
    auto* out = static_cast<__nv_bfloat16*>(attn);
    if (head_dim == 64) {
        // Stride 72 shifts each row off the 128-byte bank period of a 64-wide bf16 row.
        launch_flash<64, 128, 72>(qkv_bf, out, tokens, dim, heads, scale, stream);
    } else if (head_dim == 16) {
        launch_flash<16, 64, 24>(qkv_bf, out, tokens, dim, heads, scale, stream);
    } else {
        throw std::invalid_argument("vision flash attention supports head dim 16 and 64");
    }
}

} // namespace ninfer::models::deepseek_v41::vision::gpu
