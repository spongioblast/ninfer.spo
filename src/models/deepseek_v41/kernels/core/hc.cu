#include "models/deepseek_v41/kernels/core/launch.h"

#include "core/device.h"
#include "models/deepseek_v41/kernels/core/device_util.cuh"
#include "models/deepseek_v41/kernels/core/hc_sinkhorn.cuh"

#include <cooperative_groups.h>

#include <stdexcept>

namespace ninfer::models::deepseek_v41::kernels {
namespace {

using detail::block_sum;
using detail::ld_bf16;
using detail::sinkhorn;
using detail::st_bf16;

constexpr int kHcThreads = 256;
constexpr int kFastHc    = 4;
constexpr int kFastMix   = (2 + kFastHc) * kFastHc;
// Decode-sized batches: one cluster of kSplitBlocks blocks per token, each block a few of the
// 25 sums (24 mixes and the sum of squares). One block per token for all 25 reads the 2 MB
// fp32 hc_fn at single-SM speed (~210 us in decode).
constexpr int kSplitBlocks    = 8;
constexpr int kSplitMaxTokens = 64;
constexpr int kSplitSums      = kFastMix + 1;
constexpr int kSplitRows      = (kSplitSums + kSplitBlocks - 1) / kSplitBlocks;

void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}

int mix_count(int hc) { return (2 + hc) * hc; }

__device__ void reduce_mix(float* acc, int mix, float* smem, int tid) {
    for (int r = 0; r < mix; ++r) acc[r] = block_sum(acc[r], smem, tid, kHcThreads);
}

__global__ void hc_mixes_hc4_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ fn,
                                    const float* __restrict__ scale, const float* __restrict__ base,
                                    float norm_eps, float hc_eps, int iters, float* __restrict__ pre,
                                    float* __restrict__ post, float* __restrict__ comb, int dim) {
    constexpr int hc  = kFastHc;
    constexpr int mix = kFastMix;
    constexpr int K   = 0;
    (void)K;
    const int Kdim = hc * dim;
    const int tid  = static_cast<int>(threadIdx.x);
    const int token = static_cast<int>(blockIdx.x);
    extern __shared__ float smem[];
    const __nv_bfloat16* row = x + static_cast<long long>(token) * Kdim;
    float acc[mix];
#pragma unroll
    for (int r = 0; r < mix; ++r) acc[r] = 0.f;
    float sumsq = 0.f;
    for (int k = tid; k < Kdim; k += kHcThreads) {
        const float xv = ld_bf16(row + k);
        sumsq += xv * xv;
#pragma unroll
        for (int r = 0; r < mix; ++r) {
            acc[r] = fmaf(xv, fn[static_cast<long long>(r) * Kdim + k], acc[r]);
        }
    }
    sumsq = block_sum(sumsq, smem, tid, kHcThreads);
    reduce_mix(acc, mix, smem, tid);
    if (tid == 0) {
        const float rstd = rsqrtf(sumsq / static_cast<float>(Kdim) + norm_eps);
#pragma unroll
        for (int r = 0; r < mix; ++r) acc[r] *= rstd;
        float pre_l[hc], post_l[hc], comb_l[hc * hc];
        sinkhorn(acc, scale, base, hc, iters, hc_eps, pre_l, post_l, comb_l);
        float* pd = pre + static_cast<long long>(token) * hc;
        float* po = post + static_cast<long long>(token) * hc;
        float* co = comb + static_cast<long long>(token) * hc * hc;
#pragma unroll
        for (int i = 0; i < hc; ++i) {
            pd[i] = pre_l[i];
            po[i] = post_l[i];
        }
#pragma unroll
        for (int i = 0; i < hc * hc; ++i) co[i] = comb_l[i];
    }
}

// grid (kSplitBlocks, n). Same arithmetic as hc_mixes_hc4_kernel, bit for bit: thread t sums
// columns t, t+256, ... in order and block_sum reduces the 256 partials. Block `rank` computes
// sums rank, rank+8, ... (sum 24 is the sum of squares); rank 0 gathers them and runs sinkhorn.
__global__ void __cluster_dims__(kSplitBlocks, 1, 1) __launch_bounds__(kHcThreads)
    hc_mixes_hc4_split_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ fn,
                              const float* __restrict__ scale, const float* __restrict__ base,
                              float norm_eps, float hc_eps, int iters, float* __restrict__ pre,
                              float* __restrict__ post, float* __restrict__ comb, int dim) {
    namespace cg = cooperative_groups;
    constexpr int hc  = kFastHc;
    constexpr int mix = kFastMix;
    __shared__ float red[kHcThreads];
    __shared__ float mine[kSplitRows];
    __shared__ float total[kSplitSums];
    cg::cluster_group cluster = cg::this_cluster();
    const int rank  = static_cast<int>(cluster.block_rank());
    const int tid   = static_cast<int>(threadIdx.x);
    const int lane  = tid & 31;
    const int token = static_cast<int>(blockIdx.y);
    const int Kdim  = hc * dim;
    const __nv_bfloat16* row = x + static_cast<long long>(token) * Kdim;
    float acc[kSplitRows];
#pragma unroll
    for (int j = 0; j < kSplitRows; ++j) acc[j] = 0.f;
    for (int k = tid; k < Kdim; k += kHcThreads) {
        const float xv = ld_bf16(row + k);
#pragma unroll
        for (int j = 0; j < kSplitRows; ++j) {
            const int r = rank + j * kSplitBlocks;
            if (r < mix) {
                acc[j] = fmaf(xv, fn[static_cast<long long>(r) * Kdim + k], acc[j]);
            } else if (r == mix) {
                acc[j] += xv * xv;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < kSplitRows; ++j) {
        if (rank + j * kSplitBlocks >= kSplitSums) break;
        const float v = block_sum(acc[j], red, tid, kHcThreads);
        if (tid == 0) mine[j] = v;
    }
    cluster.sync();
    if (rank == 0 && tid < kSplitSums) {
        total[tid] = cluster.map_shared_rank(mine, tid % kSplitBlocks)[tid / kSplitBlocks];
    }
    cluster.sync();
    if (rank != 0 || tid >= 32) return;
    // detail::sinkhorn with one comb element per lane (lanes 16..31 mirror 0..15). Every sum
    // gathers its four terms by shuffle and adds them in the serial order, so the bits match.
    constexpr unsigned all = 0xffffffffu;
    const float rstd = rsqrtf(total[mix] / static_cast<float>(Kdim) + norm_eps);
    const int half = lane & 16;
    const int e    = lane & 15;
    const int i    = e >> 2;
    const int j    = e & 3;
    auto row_lane = [&](int q) { return half | (i * hc + q); };
    auto col_lane = [&](int q) { return half | (q * hc + j); };
    const float z = (total[2 * hc + e] * rstd) * scale[2] + base[2 * hc + e];
    float m = z;
#pragma unroll
    for (int q = 0; q < hc; ++q) m = fmaxf(m, __shfl_sync(all, z, row_lane(q)));
    const float ex = expf(z - m);
    float sum = 0.f;
#pragma unroll
    for (int q = 0; q < hc; ++q) sum += __shfl_sync(all, ex, row_lane(q));
    float c = ex / sum + hc_eps;
    auto columns = [&] {
        float s = hc_eps;
#pragma unroll
        for (int q = 0; q < hc; ++q) s += __shfl_sync(all, c, col_lane(q));
        c /= s;
    };
    auto rows = [&] {
        float s = hc_eps;
#pragma unroll
        for (int q = 0; q < hc; ++q) s += __shfl_sync(all, c, row_lane(q));
        c /= s;
    };
    columns();
    for (int pass = 1; pass < iters; ++pass) {
        rows();
        columns();
    }
    if (lane < hc * hc) comb[static_cast<long long>(token) * hc * hc + e] = c;
    if (lane < hc) {
        pre[static_cast<long long>(token) * hc + lane] =
            detail::sigmoid((total[lane] * rstd) * scale[0] + base[lane]) + hc_eps;
        post[static_cast<long long>(token) * hc + lane] =
            2.f * detail::sigmoid((total[hc + lane] * rstd) * scale[1] + base[hc + lane]);
    }
}

__global__ void hc_mixes_generic_kernel(const __nv_bfloat16* __restrict__ x,
                                        const float* __restrict__ fn, const float* __restrict__ scale,
                                        const float* __restrict__ base, float norm_eps, float hc_eps,
                                        int iters, float* __restrict__ pre, float* __restrict__ post,
                                        float* __restrict__ comb, int hc, int dim, int mix) {
    const int tid   = static_cast<int>(threadIdx.x);
    const int token = static_cast<int>(blockIdx.x);
    const int Kdim  = hc * dim;
    extern __shared__ float smem[];
    const __nv_bfloat16* row = x + static_cast<long long>(token) * Kdim;
    float sumsq              = 0.f;
    for (int k = tid; k < Kdim; k += kHcThreads) {
        const float xv = ld_bf16(row + k);
        sumsq += xv * xv;
    }
    sumsq            = block_sum(sumsq, smem, tid, kHcThreads);
    const float rstd = rsqrtf(sumsq / static_cast<float>(Kdim) + norm_eps);
    float* local     = smem;
    for (int r = 0; r < mix; ++r) {
        float dot = 0.f;
        const float* w = fn + static_cast<long long>(r) * Kdim;
        for (int k = tid; k < Kdim; k += kHcThreads) dot = fmaf(ld_bf16(row + k), w[k], dot);
        dot = block_sum(dot, smem + mix, tid, kHcThreads);
        if (tid == 0) local[r] = dot * rstd;
        __syncthreads();
    }
    if (tid == 0) {
        float pre_l[8], post_l[8], comb_l[64];
        sinkhorn(local, scale, base, hc, iters, hc_eps, pre_l, post_l, comb_l);
        float* pd = pre + static_cast<long long>(token) * hc;
        float* po = post + static_cast<long long>(token) * hc;
        float* co = comb + static_cast<long long>(token) * hc * hc;
        for (int i = 0; i < hc; ++i) {
            pd[i] = pre_l[i];
            po[i] = post_l[i];
        }
        for (int i = 0; i < hc * hc; ++i) co[i] = comb_l[i];
    }
}

__global__ void identity_pre_kernel(float* pre_mix, int n, int hc) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n * hc) pre_mix[i] = (i % hc == 0) ? 1.f : 0.f;
}

__device__ float weighted_copy(const __nv_bfloat16* x, const float* pre, int hc, int dim, int d) {
    float acc = 0.f;
    for (int c = 0; c < hc; ++c) {
        acc = fmaf(pre[c], ld_bf16(x + static_cast<long long>(c) * dim + d), acc);
    }
    return acc;
}

__global__ void hc_pre_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ pre,
                              __nv_bfloat16* __restrict__ y, int hc, int dim) {
    const int token = static_cast<int>(blockIdx.x);
    const int d     = static_cast<int>(threadIdx.x + blockIdx.y * blockDim.x);
    if (d >= dim) return;
    const __nv_bfloat16* row = x + static_cast<long long>(token) * hc * dim;
    const float* p           = pre + static_cast<long long>(token) * hc;
    y[static_cast<long long>(token) * dim + d] = st_bf16(weighted_copy(row, p, hc, dim, d));
}

__global__ void hc_pre_rmsnorm_kernel(const __nv_bfloat16* __restrict__ x,
                                      const float* __restrict__ pre,
                                      const __nv_bfloat16* __restrict__ weight, float eps,
                                      __nv_bfloat16* __restrict__ y, int hc, int dim) {
    const int token = static_cast<int>(blockIdx.x);
    const int tid   = static_cast<int>(threadIdx.x);
    extern __shared__ float smem[];
    __nv_bfloat16* rounded = reinterpret_cast<__nv_bfloat16*>(smem);
    float* red             = smem + (dim + 1) / 2;
    const __nv_bfloat16* row = x + static_cast<long long>(token) * hc * dim;
    const float* p           = pre + static_cast<long long>(token) * hc;
    float sumsq              = 0.f;
    for (int d = tid; d < dim; d += kHcThreads) {
        const float v = weighted_copy(row, p, hc, dim, d);
        rounded[d]     = st_bf16(v);
        const float back = ld_bf16(rounded + d);
        sumsq += back * back;
    }
    sumsq            = block_sum(sumsq, red, tid, kHcThreads);
    const float rstd = rsqrtf(sumsq / static_cast<float>(dim) + eps);
    __nv_bfloat16* out = y + static_cast<long long>(token) * dim;
    for (int d = tid; d < dim; d += kHcThreads) {
        out[d] = st_bf16(ld_bf16(weight + d) * ld_bf16(rounded + d) * rstd);
    }
}

__global__ void hc_post_kernel(const __nv_bfloat16* __restrict__ x,
                               const __nv_bfloat16* __restrict__ residual, const float* __restrict__ post,
                               const float* __restrict__ comb, __nv_bfloat16* __restrict__ y, int hc,
                               int dim) {
    const int token = static_cast<int>(blockIdx.x);
    const int d     = static_cast<int>(threadIdx.x + blockIdx.y * blockDim.x);
    if (d >= dim) return;
    const float xv = ld_bf16(x + static_cast<long long>(token) * dim + d);
    const __nv_bfloat16* res = residual + static_cast<long long>(token) * hc * dim;
    const float* po          = post + static_cast<long long>(token) * hc;
    const float* co          = comb + static_cast<long long>(token) * hc * hc;
    __nv_bfloat16* out       = y + static_cast<long long>(token) * hc * dim;
    for (int j = 0; j < hc; ++j) {
        float acc = po[j] * xv;
        for (int i = 0; i < hc; ++i) {
            acc = fmaf(co[i * hc + j], ld_bf16(res + static_cast<long long>(i) * dim + d), acc);
        }
        out[static_cast<long long>(j) * dim + d] = st_bf16(acc);
    }
}

__global__ void hc_mean_kernel(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ y,
                               int hc, int dim) {
    const int token = static_cast<int>(blockIdx.x);
    const int d     = static_cast<int>(threadIdx.x + blockIdx.y * blockDim.x);
    if (d >= dim) return;
    const __nv_bfloat16* row = x + static_cast<long long>(token) * hc * dim;
    float sum                = 0.f;
    for (int c = 0; c < hc; ++c) sum += ld_bf16(row + static_cast<long long>(c) * dim + d);
    y[static_cast<long long>(token) * dim + d] = st_bf16(sum / static_cast<float>(hc));
}

} // namespace

void identity_pre_mix(float* pre_mix, int n, int hc, cudaStream_t stream) {
    require(n >= 0 && hc > 0, "identity_pre_mix: bad shape");
    if (n == 0) return;
    require(pre_mix, "identity_pre_mix: null buffer");
    const int total   = n * hc;
    const int threads = 256;
    identity_pre_kernel<<<(total + threads - 1) / threads, threads, 0, stream>>>(pre_mix, n, hc);
    CUDA_CHECK(cudaGetLastError());
}

void hc_mixes(const void* x, const float* hc_fn, const float* hc_scale, const float* hc_base,
              float norm_eps, float hc_eps, int sinkhorn_iters, float* pre, float* post,
              float* comb, int n, int hc, int dim, cudaStream_t stream) {
    require(n >= 0 && hc >= 1 && hc <= 8 && dim > 0, "hc_mixes: bad shape");
    require(sinkhorn_iters >= 1, "hc_mixes: sinkhorn_iters < 1");
    if (n == 0) return;
    require(x && hc_fn && hc_scale && hc_base && pre && post && comb, "hc_mixes: null buffer");
    const int mix = mix_count(hc);
    if (hc == kFastHc && n <= kSplitMaxTokens) {
        hc_mixes_hc4_split_kernel<<<dim3(kSplitBlocks, n), kHcThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x), hc_fn, hc_scale, hc_base, norm_eps, hc_eps,
            sinkhorn_iters, pre, post, comb, dim);
    } else if (hc == kFastHc) {
        hc_mixes_hc4_kernel<<<n, kHcThreads, kHcThreads * sizeof(float), stream>>>(
            static_cast<const __nv_bfloat16*>(x), hc_fn, hc_scale, hc_base, norm_eps, hc_eps,
            sinkhorn_iters, pre, post, comb, dim);
    } else {
        const std::size_t bytes = (static_cast<std::size_t>(mix) + kHcThreads) * sizeof(float);
        hc_mixes_generic_kernel<<<n, kHcThreads, bytes, stream>>>(
            static_cast<const __nv_bfloat16*>(x), hc_fn, hc_scale, hc_base, norm_eps, hc_eps,
            sinkhorn_iters, pre, post, comb, hc, dim, mix);
    }
    CUDA_CHECK(cudaGetLastError());
}

void hc_pre(const void* x, const float* pre_mix, void* y, int n, int hc, int dim,
            cudaStream_t stream) {
    require(n >= 0 && hc > 0 && dim > 0, "hc_pre: bad shape");
    if (n == 0) return;
    require(x && pre_mix && y, "hc_pre: null buffer");
    constexpr int threads = 256;
    const int by          = (dim + threads - 1) / threads;
    hc_pre_kernel<<<dim3(n, by), threads, 0, stream>>>(static_cast<const __nv_bfloat16*>(x),
                                                       pre_mix, static_cast<__nv_bfloat16*>(y), hc,
                                                       dim);
    CUDA_CHECK(cudaGetLastError());
}

void hc_pre_rmsnorm(const void* x, const float* pre_mix, const void* norm_weight, float eps,
                    void* y, int n, int hc, int dim, cudaStream_t stream) {
    require(n >= 0 && hc > 0 && dim > 0 && dim <= 8192, "hc_pre_rmsnorm: bad shape");
    if (n == 0) return;
    require(x && pre_mix && norm_weight && y, "hc_pre_rmsnorm: null buffer");
    const std::size_t bytes =
        (static_cast<std::size_t>(dim) + 1) / 2 * sizeof(float) + kHcThreads * sizeof(float);
    hc_pre_rmsnorm_kernel<<<n, kHcThreads, bytes, stream>>>(
        static_cast<const __nv_bfloat16*>(x), pre_mix, static_cast<const __nv_bfloat16*>(norm_weight),
        eps, static_cast<__nv_bfloat16*>(y), hc, dim);
    CUDA_CHECK(cudaGetLastError());
}

void hc_post(const void* x, const void* residual, const float* post, const float* comb, void* y,
             int n, int hc, int dim, cudaStream_t stream) {
    require(n >= 0 && hc > 0 && dim > 0, "hc_post: bad shape");
    if (n == 0) return;
    require(x && residual && post && comb && y, "hc_post: null buffer");
    constexpr int threads = 256;
    const int by          = (dim + threads - 1) / threads;
    hc_post_kernel<<<dim3(n, by), threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(residual), post,
        comb, static_cast<__nv_bfloat16*>(y), hc, dim);
    CUDA_CHECK(cudaGetLastError());
}

void hc_mean(const void* x, void* y, int n, int hc, int dim, cudaStream_t stream) {
    require(n >= 0 && hc > 0 && dim > 0, "hc_mean: bad shape");
    if (n == 0) return;
    require(x && y, "hc_mean: null buffer");
    constexpr int threads = 256;
    const int by          = (dim + threads - 1) / threads;
    hc_mean_kernel<<<dim3(n, by), threads, 0, stream>>>(static_cast<const __nv_bfloat16*>(x),
                                                        static_cast<__nv_bfloat16*>(y), hc, dim);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::models::deepseek_v41::kernels
