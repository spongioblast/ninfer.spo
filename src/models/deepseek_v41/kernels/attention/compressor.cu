#include "models/deepseek_v41/kernels/attention/attention.h"

#include "core/device.h"
#include "models/deepseek_v41/kernels/attention/detail/numerics.cuh"

namespace ninfer::models::deepseek_v41::kernels {
namespace {

__global__ void clear_state_kernel(float* kv, float* score, int n) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) { return; }
    kv[i]    = 0.f;
    score[i] = detail::neg_inf();
}

__global__ void pool_ratio1_kernel(const __nv_bfloat16* __restrict__ wkv, const float* __restrict__ weight,
                                   float eps, int head_dim, __nv_bfloat16* __restrict__ latent) {
    extern __shared__ __align__(16) char raw[];
    auto* scratch     = reinterpret_cast<float*>(raw);
    const int token   = static_cast<int>(blockIdx.x);
    const int tid     = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* in = wkv + static_cast<long long>(token) * head_dim;
    detail::rmsnorm_bf16(in, weight, latent + static_cast<long long>(token) * head_dim, head_dim,
                         eps, tid, scratch);
}

__global__ void pool_groups_kernel(const float* __restrict__ kv_in, const float* __restrict__ score_in,
                                   const float* __restrict__ weight, float eps, int n, int head_dim,
                                   int ratio, int start_pos, float* __restrict__ kv_state,
                                   float* __restrict__ score_state, __nv_bfloat16* __restrict__ latent) {
    extern __shared__ __align__(16) char raw[];
    auto* pooled = reinterpret_cast<float*>(raw);
    const int tid = static_cast<int>(threadIdx.x);
    int out_i     = 0;
    for (int i = 0; i < n; ++i) {
        const int slot = (start_pos + i) % ratio;
        for (int d = tid; d < head_dim; d += blockDim.x) {
            kv_state[slot * head_dim + d]    = kv_in[static_cast<long long>(i) * head_dim + d];
            score_state[slot * head_dim + d] = score_in[static_cast<long long>(i) * head_dim + d];
        }
        __syncthreads();
        if ((start_pos + i) % ratio == ratio - 1) {
            for (int d = tid; d < head_dim; d += blockDim.x) {
                float m = detail::neg_inf();
                for (int s = 0; s < ratio; ++s) {
                    m = fmaxf(m, score_state[s * head_dim + d]);
                }
                float denom = 0.f;
                for (int s = 0; s < ratio; ++s) {
                    denom += expf(score_state[s * head_dim + d] - m);
                }
                float acc = 0.f;
                for (int s = 0; s < ratio; ++s) {
                    const float p = expf(score_state[s * head_dim + d] - m) / denom;
                    acc           = fmaf(p, kv_state[s * head_dim + d], acc);
                }
                pooled[d] = acc;
            }
            __syncthreads();
            detail::rmsnorm_from_fp32(pooled, weight,
                                      latent + static_cast<long long>(out_i) * head_dim, head_dim,
                                      eps, tid);
            __syncthreads();
            ++out_i;
        }
    }
}

__global__ void latent_cache_kernel(const __nv_bfloat16* __restrict__ latent, int count, int head_dim,
                                    int rope_dim, int group_base, int ratio, const float* __restrict__ rope,
                                    __nv_bfloat16* __restrict__ cache, int kind) {
    extern __shared__ __align__(16) char raw[];
    auto* row       = reinterpret_cast<__nv_bfloat16*>(raw);
    const int group = static_cast<int>(blockIdx.x);
    if (group >= count) { return; }
    const int tid = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* src = latent + static_cast<long long>(group) * head_dim;
    for (int d = tid; d < head_dim; d += blockDim.x) { row[d] = src[d]; }
    __syncthreads();
    const int pos = (group_base + group) * ratio;
    detail::rope_tail(row, head_dim, rope_dim, pos, rope, false, tid, blockDim.x);
    __syncthreads();
    if (kind == 0) {
        detail::quant_dequant<16, 2>(row, head_dim, tid, blockDim.x);
    } else {
        detail::quant_dequant<32, 1>(row, head_dim, tid, blockDim.x);
    }
    __syncthreads();
    __nv_bfloat16* dst = cache + static_cast<long long>(group_base + group) * head_dim;
    for (int d = tid; d < head_dim; d += blockDim.x) { dst[d] = row[d]; }
}

__global__ void index_key_kernel(const __nv_bfloat16* __restrict__ wk, const float* __restrict__ weight,
                                 float eps, int count, int index_dim, int rope_dim, int group_base,
                                 int ratio, const float* __restrict__ rope,
                                 __nv_bfloat16* __restrict__ cache) {
    extern __shared__ __align__(16) char raw[];
    auto* scratch = reinterpret_cast<float*>(raw);
    auto* row     = reinterpret_cast<__nv_bfloat16*>(scratch + index_dim);
    const int group = static_cast<int>(blockIdx.x);
    if (group >= count) { return; }
    const int tid = static_cast<int>(threadIdx.x);
    detail::rmsnorm_bf16(wk + static_cast<long long>(group) * index_dim, weight, row, index_dim, eps,
                         tid, scratch);
    __syncthreads();
    detail::rope_tail(row, index_dim, rope_dim, (group_base + group) * ratio, rope, false, tid,
                      blockDim.x);
    __syncthreads();
    detail::quant_dequant<32, 1>(row, index_dim, tid, blockDim.x);
    __syncthreads();
    __nv_bfloat16* dst = cache + static_cast<long long>(group_base + group) * index_dim;
    for (int d = tid; d < index_dim; d += blockDim.x) { dst[d] = row[d]; }
}

} // namespace

void clear_compressor_state(CompressState state, cudaStream_t stream) {
    const int n = state.ratio * state.head_dim;
    if (n <= 0) { return; }
    const int threads = 256;
    const int blocks  = (n + threads - 1) / threads;
    clear_state_kernel<<<blocks, threads, 0, stream>>>(state.kv, state.score, n);
    CUDA_CHECK(cudaGetLastError());
}

void compress_pool(const CompressPoolArgs& args, cudaStream_t stream) {
    if (args.n <= 0 || compress_completed(args.start_pos, args.n, args.ratio) < 0) { return; }
    if (args.ratio <= 1) {
        const std::size_t smem = static_cast<std::size_t>(args.head_dim) * sizeof(float);
        pool_ratio1_kernel<<<args.n, 128, smem, stream>>>(args.wkv_bf16, args.norm_weight, args.eps,
                                                          args.head_dim, args.latent);
    } else if (compress_completed(args.start_pos, args.n, args.ratio) == 0 && args.n > 0) {
        const std::size_t smem = static_cast<std::size_t>(args.head_dim) * sizeof(float);
        pool_groups_kernel<<<1, 128, smem, stream>>>(
            args.kv_f32, args.score_f32, args.norm_weight, args.eps, args.n, args.head_dim, args.ratio,
            args.start_pos, args.state.kv, args.state.score, args.latent);
    } else {
        const std::size_t smem = static_cast<std::size_t>(args.head_dim) * sizeof(float);
        pool_groups_kernel<<<1, 128, smem, stream>>>(
            args.kv_f32, args.score_f32, args.norm_weight, args.eps, args.n, args.head_dim, args.ratio,
            args.start_pos, args.state.kv, args.state.score, args.latent);
    }
    CUDA_CHECK(cudaGetLastError());
}

void compress_cache_append(const CompressCacheArgs& args, cudaStream_t stream) {
    if (args.count <= 0) { return; }
    const std::size_t smem = static_cast<std::size_t>(args.head_dim) * sizeof(__nv_bfloat16);
    latent_cache_kernel<<<args.count, 128, smem, stream>>>(
        args.latent, args.count, args.head_dim, args.rope_dim, args.group_base, args.ratio, args.rope,
        args.cache, 0);
    CUDA_CHECK(cudaGetLastError());
}

void index_key_append(const IndexKeyArgs& args, cudaStream_t stream) {
    if (args.count <= 0) { return; }
    const std::size_t smem = static_cast<std::size_t>(args.index_dim) *
                             (sizeof(float) + sizeof(__nv_bfloat16));
    index_key_kernel<<<args.count, 128, smem, stream>>>(
        args.wk_latent, args.norm_weight, args.eps, args.count, args.index_dim, args.rope_dim,
        args.group_base, args.ratio, args.rope, args.cache);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::models::deepseek_v41::kernels
