#include "models/deepseek_v41/kernels/attention/attention.h"

#include "core/device.h"
#include "models/deepseek_v41/kernels/attention/detail/mma_tile.cuh"
#include "models/deepseek_v41/kernels/attention/detail/numerics.cuh"

namespace ninfer::models::deepseek_v41::kernels {
namespace {

__global__ void index_q_kernel(const __nv_bfloat16* __restrict__ q, int n, int heads, int dim,
                               int rope_dim, int start_pos, const float* __restrict__ rope,
                               __nv_bfloat16* __restrict__ out, int* __restrict__ hist) {
    extern __shared__ __align__(16) char qraw[];
    auto* row = reinterpret_cast<__nv_bfloat16*>(qraw);
    const int item = static_cast<int>(blockIdx.x);
    if (item >= n * heads) { return; }
    const int token = item / heads;
    const int head  = item - token * heads;
    const int lane  = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* src =
        q + (static_cast<long long>(token) * heads + head) * dim;
    for (int d = lane; d < dim; d += 32) { row[d] = src[d]; }
    __syncwarp();
    detail::rope_tail(row, dim, rope_dim, start_pos + token, rope, false, lane, 32);
    __syncwarp();
    detail::quant_dequant<32, 1>(row, dim, lane, 32);
    __syncwarp();
    __nv_bfloat16* dst = out + static_cast<long long>(item) * dim;
    for (int d = lane; d < dim; d += 32) { dst[d] = row[d]; }
    (void)hist;
}

template <int D>
__global__ void __launch_bounds__(128, 2)
    index_score_mma_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ weights,
                           float weight_scale, const __nv_bfloat16* __restrict__ keys, int n, int heads,
                           int width, int stride, int start_pos, int ratio,
                           const std::uint32_t* __restrict__ mask, int mask_words,
                           float* __restrict__ scores) {
    constexpr int kRows = 64;
    constexpr int kCols = 64;
    constexpr int kTiles = kCols / 8;
    extern __shared__ __align__(16) char raw[];
    auto* query = reinterpret_cast<__nv_bfloat16*>(raw);
    auto* key   = query + kRows * D;
    auto* acc   = reinterpret_cast<float*>(key + kCols * D);
    auto* scale = acc + kRows * kCols;

    const int q0 = static_cast<int>(blockIdx.y) * kRows;
    const int k0 = static_cast<int>(blockIdx.x) * kCols;
    if (q0 >= n || k0 >= width) { return; }
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int i = tid; i < kRows * kCols; i += blockDim.x) { acc[i] = 0.f; }
    __syncthreads();
    const int valid_k = width - k0 < kCols ? width - k0 : kCols;
    detail::stage_swizzled<D>(key, kCols, keys + static_cast<long long>(k0) * D, D, valid_k, tid,
                              blockDim.x);

    for (int head = 0; head < heads; ++head) {
        if (tid < kRows) {
            const int query_i = q0 + tid;
            float w           = 0.f;
            if (query_i < n) {
                const float proj = detail::to_f(weights[static_cast<long long>(query_i) * heads + head]);
                w                = detail::index_weight(proj, weight_scale);
            }
            scale[tid] = w;
        }
        __syncthreads();
        const int valid_q = n - q0 < kRows ? n - q0 : kRows;
        const __nv_bfloat16* q_head =
            q + (static_cast<long long>(q0) * heads + head) * D;
        detail::stage_swizzled<D>(query, kRows, q_head, static_cast<long long>(heads) * D, valid_q,
                                  tid, blockDim.x);
        float frag[kTiles][4] = {};
        detail::mma_a_bt<D, kTiles>(query, key, warp, lane, frag);
        int row0, row1, col0;
        detail::fragment_rows(warp, lane, row0, row1, col0);
#pragma unroll
        for (int nt = 0; nt < kTiles; ++nt) {
            const int col = nt * 8 + col0;
            acc[row0 * kCols + col] += detail::index_head_prod(frag[nt][0], scale[row0]);
            acc[row0 * kCols + col + 1] += detail::index_head_prod(frag[nt][1], scale[row0]);
            acc[row1 * kCols + col] += detail::index_head_prod(frag[nt][2], scale[row1]);
            acc[row1 * kCols + col + 1] += detail::index_head_prod(frag[nt][3], scale[row1]);
        }
        __syncthreads();
    }
    __syncthreads();

    for (int i = tid; i < kRows * kCols; i += blockDim.x) {
        const int row = i / kCols;
        const int col = i - row * kCols;
        const int query_i = q0 + row;
        const int key_i   = k0 + col;
        if (query_i >= n || key_i >= width) { continue; }
        float value = detail::round_bf(acc[i]);
        const int visible = (start_pos + query_i + 1) / ratio;
        if (key_i >= visible) {
            value = detail::neg_inf();
        } else if (mask != nullptr) {
            const unsigned word =
                mask[static_cast<long long>(query_i) * mask_words + (key_i >> 5)];
            if (((word >> (key_i & 31)) & 1u) == 0u) { value = detail::neg_inf(); }
        }
        scores[static_cast<long long>(query_i) * stride + key_i] = value;
    }
}

__global__ void index_score_scalar_kernel(const __nv_bfloat16* __restrict__ q,
                                          const __nv_bfloat16* __restrict__ weights,
                                          float weight_scale, const __nv_bfloat16* __restrict__ keys,
                                          int heads, int dim, int width, int stride, int start_pos,
                                          int ratio, const std::uint32_t* __restrict__ mask,
                                          int mask_words, float* __restrict__ scores) {
    const int query = static_cast<int>(blockIdx.x);
    const int key   = static_cast<int>(blockIdx.y * blockDim.x + threadIdx.x);
    if (key >= width) { return; }
    const int visible = (start_pos + query + 1) / ratio;
    float sum         = 0.f;
    if (key < visible) {
        for (int head = 0; head < heads; ++head) {
            const __nv_bfloat16* qv = q + (static_cast<long long>(query) * heads + head) * dim;
            const __nv_bfloat16* kv = keys + static_cast<long long>(key) * dim;
            float dot               = 0.f;
            for (int d = 0; d < dim; ++d) { dot = fmaf(detail::to_f(qv[d]), detail::to_f(kv[d]), dot); }
            const float proj = detail::to_f(weights[static_cast<long long>(query) * heads + head]);
            const float w    = detail::index_weight(proj, weight_scale);
            sum += detail::index_head_prod(dot, w);
        }
        sum = detail::round_bf(sum);
        if (mask != nullptr) {
            const unsigned word = mask[static_cast<long long>(query) * mask_words + (key >> 5)];
            if (((word >> (key & 31)) & 1u) == 0u) { sum = detail::neg_inf(); }
        }
    } else {
        sum = detail::neg_inf();
    }
    scores[static_cast<long long>(query) * stride + key] = sum;
}

// Heads are the MMA rows. Q is already roped and quantized. `indices` gathers keys.
template <int D>
__global__ void __launch_bounds__(128, 2)
    index_heads_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ weights,
                       float weight_scale, const __nv_bfloat16* __restrict__ keys, int heads,
                       int start_pos, int ratio, const int* __restrict__ indices,
                       const int* __restrict__ counts, int cap, int width, int stride,
                       float* __restrict__ scores, int* __restrict__ hist) {
    constexpr int kCols  = 64;
    constexpr int kTiles = kCols / 8;
    extern __shared__ __align__(16) char raw[];
    auto* query = reinterpret_cast<__nv_bfloat16*>(raw);
    auto* key   = query + 32 * D;
    auto* dots  = reinterpret_cast<float*>(key + kCols * D);
    const int query_i = static_cast<int>(blockIdx.y);
    const int count   = counts != nullptr ? counts[query_i] : width;
    const int k0      = static_cast<int>(blockIdx.x) * kCols;
    if (k0 >= count) { return; }
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int valid_k = count - k0 < kCols ? count - k0 : kCols;

    __shared__ float wscale[32];
    __shared__ int key_id[kCols];
    __shared__ const __nv_bfloat16* kptr[kCols];
    if (tid < heads) {
        const float proj = detail::to_f(weights[static_cast<long long>(query_i) * heads + tid]);
        wscale[tid]      = detail::index_weight(proj, weight_scale);
    }
    if (tid < kCols) {
        int id = k0 + tid;
        if (tid < valid_k && indices != nullptr) {
            id = indices[static_cast<long long>(query_i) * cap + id];
        }
        key_id[tid] = tid < valid_k ? id : -1;
        kptr[tid]   = key_id[tid] >= 0 ? keys + static_cast<long long>(key_id[tid]) * D : nullptr;
    }
    detail::stage_swizzled<D>(query, 32, q + static_cast<long long>(query_i) * heads * D, D, heads, tid,
                              static_cast<int>(blockDim.x));
    if (indices == nullptr) {
        detail::stage_swizzled<D>(key, kCols, keys + static_cast<long long>(k0) * D, D, valid_k, tid,
                                  static_cast<int>(blockDim.x));
    } else {
        __syncthreads();
        detail::gather_async<D>(key, kCols, kptr, tid, static_cast<int>(blockDim.x));
        ninfer::ops::cp_commit();
        ninfer::ops::cp_wait<0>();
        __syncthreads();
    }

    float frag[kTiles][4] = {};
    if (warp < 2) { detail::mma_a_bt<D, kTiles>(query, key, warp, lane, frag); }
    for (int i = tid; i < 32 * kCols; i += static_cast<int>(blockDim.x)) { dots[i] = 0.f; }
    __syncthreads();
    if (warp < 2) {
        int row0, row1, col0;
        detail::fragment_rows(warp, lane, row0, row1, col0);
#pragma unroll
        for (int nt = 0; nt < kTiles; ++nt) {
            const int col     = nt * 8 + col0;
            const int rows[2] = {row0, row1};
            const float got[2][2] = {{frag[nt][0], frag[nt][1]}, {frag[nt][2], frag[nt][3]}};
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int head = rows[r];
                if (head >= heads) { continue; }
                dots[head * kCols + col]     = detail::index_head_prod(got[r][0], wscale[head]);
                dots[head * kCols + col + 1] = detail::index_head_prod(got[r][1], wscale[head]);
            }
        }
    }
    __syncthreads();
    unsigned hkey = 0;
    int hlive     = 0;
    if (tid < valid_k) {
        const int id = key_id[tid];
        if (id >= 0) {
            float sum = 0.f;
            for (int head = 0; head < heads; ++head) { sum += dots[head * kCols + tid]; }
            sum = detail::round_bf(sum);
            const int visible = (start_pos + query_i + 1) / ratio;
            if (id >= visible) {
                scores[static_cast<long long>(query_i) * stride + id] = detail::neg_inf();
            } else {
                scores[static_cast<long long>(query_i) * stride + id] = sum;
                hkey  = detail::bf16_order_key(sum);
                hlive = 1;
            }
        }
    }
    // Exact 16-bit key: one bin per bf16 score. The histogram is zeroed on the host stream.
    if (hist != nullptr && hlive) { atomicAdd(hist + hkey, 1); }
}

template <int D>
void launch_heads(const IndexerArgs& args, const __nv_bfloat16* q, int width, int stride,
                  const int* indices, const int* counts, int cap, float* scores, int* hist,
                  cudaStream_t stream) {
    constexpr int kSmem = (32 * D + 64 * D) * static_cast<int>(sizeof(__nv_bfloat16)) +
                          32 * 64 * static_cast<int>(sizeof(float));
    auto* kernel = index_heads_kernel<D>;
    CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    const int span = indices != nullptr ? cap : width;
    const dim3 grid((span + 63) / 64, args.n);
    kernel<<<grid, 128, kSmem, stream>>>(q, args.weights, args.weight_scale, args.index_k, args.index_heads,
                                        args.start_pos, args.ratio, indices, counts, cap, width, stride,
                                        scores, hist);
    CUDA_CHECK(cudaGetLastError());
}

template <int D>
void launch_mma(const __nv_bfloat16* q, const __nv_bfloat16* weights, float weight_scale,
                const __nv_bfloat16* keys, int n, int heads, int width, int stride, int start_pos,
                int ratio, const std::uint32_t* mask, int mask_words, float* scores,
                cudaStream_t stream) {
    constexpr int kRows = 64;
    constexpr int kCols = 64;
    const int smem = (kRows + kCols) * D * static_cast<int>(sizeof(__nv_bfloat16)) +
                     (kRows * kCols + kRows) * static_cast<int>(sizeof(float));
    auto* kernel = index_score_mma_kernel<D>;
    static const cudaError_t attr =
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    CUDA_CHECK(attr);
    const dim3 grid((width + kCols - 1) / kCols, (n + kRows - 1) / kRows);
    kernel<<<grid, 128, smem, stream>>>(q, weights, weight_scale, keys, n, heads, width, stride,
                                        start_pos, ratio, mask, mask_words, scores);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void launch_indexer_scores(const IndexerArgs& args, int width, int stride, __nv_bfloat16* q_quant,
                           float* scores, const int* indices, const int* counts, int cap, int* hist,
                           cudaStream_t stream) {
    const bool masked = indices != nullptr;
    const bool heads_m = (args.index_dim == 64 || args.index_dim == 128) && args.index_heads <= 32 &&
                         (masked || args.n <= 8);
    const int q_smem = args.index_dim * static_cast<int>(sizeof(__nv_bfloat16));
    if (heads_m) {
        index_q_kernel<<<args.n * args.index_heads, 32, q_smem, stream>>>(
            args.q, args.n, args.index_heads, args.index_dim, args.rope_dim, args.start_pos, args.rope,
            q_quant, hist);
        CUDA_CHECK(cudaGetLastError());
        if (args.index_dim == 128) {
            launch_heads<128>(args, q_quant, width, stride, indices, counts, cap, scores, hist, stream);
        } else {
            launch_heads<64>(args, q_quant, width, stride, indices, counts, cap, scores, hist, stream);
        }
        return;
    }
    index_q_kernel<<<args.n * args.index_heads, 32, q_smem, stream>>>(
        args.q, args.n, args.index_heads, args.index_dim, args.rope_dim, args.start_pos, args.rope,
        q_quant, nullptr);
    CUDA_CHECK(cudaGetLastError());
    const std::uint32_t* mask = (args.use_candidates && !args.write_candidates) ? args.candidate_mask
                                                                                : nullptr;
    if (args.index_dim == 128) {
        launch_mma<128>(q_quant, args.weights, args.weight_scale, args.index_k, args.n,
                        args.index_heads, width, stride, args.start_pos, args.ratio, mask,
                        args.mask_words, scores, stream);
    } else if (args.index_dim == 64) {
        launch_mma<64>(q_quant, args.weights, args.weight_scale, args.index_k, args.n,
                       args.index_heads, width, stride, args.start_pos, args.ratio, mask,
                       args.mask_words, scores, stream);
    } else {
        index_score_scalar_kernel<<<dim3(args.n, (width + 127) / 128), 128, 0, stream>>>(
            q_quant, args.weights, args.weight_scale, args.index_k, args.index_heads, args.index_dim,
            width, stride, args.start_pos, args.ratio, mask, args.mask_words, scores);
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace ninfer::models::deepseek_v41::kernels
