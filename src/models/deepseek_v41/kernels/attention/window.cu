#include "models/deepseek_v41/kernels/attention/attention.h"

#include "core/device.h"
#include "models/deepseek_v41/kernels/attention/detail/numerics.cuh"

namespace ninfer::models::deepseek_v41::kernels {
namespace {

__global__ void window_finalize_kernel(const __nv_bfloat16* __restrict__ wkv,
                                       const float* __restrict__ weight, float eps, int head_dim,
                                       int rope_dim, int start_pos, int n, int window,
                                       const float* __restrict__ rope, __nv_bfloat16* __restrict__ rows,
                                       __nv_bfloat16* __restrict__ ring, int commit) {
    const int token = static_cast<int>(blockIdx.x);
    if (token >= n) { return; }
    extern __shared__ __align__(16) char raw[];
    float* scratch          = reinterpret_cast<float*>(raw);
    __nv_bfloat16* row      = reinterpret_cast<__nv_bfloat16*>(scratch + head_dim);
    const int tid           = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* in = wkv + static_cast<long long>(token) * head_dim;
    detail::rmsnorm_bf16(in, weight, row, head_dim, eps, tid, scratch);
    __syncthreads();
    const int pos = start_pos + token;
    detail::rope_tail(row, head_dim, rope_dim, pos, rope, false, tid, blockDim.x);
    __syncthreads();
    detail::quant_dequant<32, 0>(row, head_dim, tid, blockDim.x);
    __syncthreads();
    __nv_bfloat16* dst = rows + static_cast<long long>(token) * head_dim;
    for (int d = tid; d < head_dim; d += blockDim.x) { dst[d] = row[d]; }
    if (commit && ring != nullptr && pos + window >= start_pos + n) {
        __nv_bfloat16* slot = ring + static_cast<long long>(pos % window) * head_dim;
        for (int d = tid; d < head_dim; d += blockDim.x) { slot[d] = row[d]; }
    }
}

__global__ void ring_commit_kernel(const __nv_bfloat16* __restrict__ rows, int start_pos, int n,
                                   __nv_bfloat16* __restrict__ ring, int window, int head_dim) {
    const int slot = static_cast<int>(blockIdx.x);
    if (slot >= window || n <= 0) { return; }
    const int last  = start_pos + n - 1;
    const int delta = (last % window - slot + window) % window;
    const int pos   = last - delta;
    if (pos < start_pos) { return; }
    const int tid = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* src = rows + static_cast<long long>(pos - start_pos) * head_dim;
    __nv_bfloat16* dst       = ring + static_cast<long long>(slot) * head_dim;
    for (int d = tid; d < head_dim; d += blockDim.x) { dst[d] = src[d]; }
}

} // namespace

void window_kv_finalize(const WindowFinalizeArgs& args, cudaStream_t stream) {
    if (args.n <= 0) { return; }
    const std::size_t smem =
        static_cast<std::size_t>(args.head_dim) * (sizeof(float) + sizeof(__nv_bfloat16));
    window_finalize_kernel<<<args.n, 128, smem, stream>>>(
        args.wkv, args.norm_weight, args.eps, args.head_dim, args.rope_dim, args.start_pos, args.n,
        args.window, args.rope, args.rows, args.ring, args.commit_ring ? 1 : 0);
    CUDA_CHECK(cudaGetLastError());
}

void window_ring_commit(const __nv_bfloat16* rows, int start_pos, int n, __nv_bfloat16* ring,
                        int window, int head_dim, cudaStream_t stream) {
    if (n <= 0 || window <= 0 || ring == nullptr) { return; }
    ring_commit_kernel<<<window, 128, 0, stream>>>(rows, start_pos, n, ring, window, head_dim);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::models::deepseek_v41::kernels
