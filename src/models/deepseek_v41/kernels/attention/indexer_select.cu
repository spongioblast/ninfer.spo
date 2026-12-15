#include "models/deepseek_v41/kernels/attention/attention.h"

#include "core/device.h"
#include "models/deepseek_v41/kernels/attention/detail/numerics.cuh"

#include <stdexcept>

namespace ninfer::models::deepseek_v41::kernels {

void launch_indexer_scores(const IndexerArgs& args, int width, int stride, __nv_bfloat16* q_quant,
                           float* scores, const int* indices, const int* counts, int cap, int* hist,
                           cudaStream_t stream);

__global__ void compact_mask_kernel(const std::uint32_t* __restrict__ mask, int words, int width,
                                    int cap, int* __restrict__ counts, int* __restrict__ indices) {
    const int query = static_cast<int>(blockIdx.x);
    const std::uint32_t* row = mask + static_cast<long long>(query) * words;
    __shared__ int exc[256];
    __shared__ int running;
    if (threadIdx.x == 0) { running = 0; }
    __syncthreads();
    const int threads = static_cast<int>(blockDim.x);
    for (int base = 0; base < words; base += threads) {
        const int w = base + static_cast<int>(threadIdx.x);
        unsigned bits = 0;
        int nbits     = 0;
        if (w < words) {
            bits = row[w];
            const int bit0 = w << 5;
            if (bit0 >= width) {
                bits = 0;
            } else if (bit0 + 32 > width) {
                bits &= (1u << (width - bit0)) - 1u;
            }
            nbits = __popc(bits);
        }
        exc[threadIdx.x] = nbits;
        __syncthreads();
        for (int offset = 1; offset < threads; offset <<= 1) {
            const int add = threadIdx.x >= offset ? exc[threadIdx.x - offset] : 0;
            __syncthreads();
            exc[threadIdx.x] += add;
            __syncthreads();
        }
        const int exclusive = exc[threadIdx.x] - nbits;
        const int total     = exc[threads - 1];
        if (w < words) {
            int out = running + exclusive;
            while (bits) {
                const int b = __ffs(bits) - 1;
                if (out < cap) {
                    indices[static_cast<long long>(query) * cap + out] = (w << 5) + b;
                }
                bits &= bits - 1;
                ++out;
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) { running += total; }
        __syncthreads();
    }
    if (threadIdx.x == 0) { counts[query] = running < cap ? running : cap; }
}

namespace {

constexpr int kMaxTake = 2048;

template <class Score>
__device__ void radix_threshold(Score score, int width, int k, unsigned& prefix, int& keep_equal) {
    constexpr int kWarps = 8;
    __shared__ int hist[kWarps][256];
    __shared__ unsigned prefix_s;
    __shared__ int need_s;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    if (tid == 0) {
        prefix_s = 0;
        need_s   = k;
    }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int bin = tid; bin < kWarps * 256; bin += static_cast<int>(blockDim.x)) {
            reinterpret_cast<int*>(hist)[bin] = 0;
        }
        __syncthreads();
        const unsigned match = shift == 24 ? 0u : ~((1u << (shift + 8)) - 1u);
        const unsigned cur   = prefix_s;
        if (warp < kWarps) {
            for (int i = tid; i < width; i += static_cast<int>(blockDim.x)) {
                const unsigned bits = detail::ordered_score(score(i));
                if ((bits & match) == cur) { atomicAdd(&hist[warp][(bits >> shift) & 255u], 1); }
            }
        }
        __syncthreads();
        if (tid < 256) {
            int sum = 0;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) { sum += hist[w][tid]; }
            hist[0][tid] = sum;
        }
        __syncthreads();
        if (tid == 0) {
            int above = 0;
            int digit = 0;
            const int need = need_s;
            for (int bin = 255; bin >= 0; --bin) {
                if (above + hist[0][bin] >= need) {
                    digit = bin;
                    break;
                }
                above += hist[0][bin];
            }
            prefix_s = cur | (static_cast<unsigned>(digit) << shift);
            need_s   = need - above;
            if (need_s < 0) { need_s = 0; }
        }
        __syncthreads();
    }
    prefix     = prefix_s;
    keep_equal = need_s;
}

// Append indices whose predicate is true, in increasing `i` order.
__device__ void compact_pred(int pred, int idx, int* out, int* filled, int capacity) {
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const unsigned ballot = __ballot_sync(0xffffffffu, pred);
    const int local       = __popc(ballot & ((1u << lane) - 1u));
    const int warp_total  = __popc(ballot);
    __shared__ int warp_off[32];
    __shared__ int base_s;
    if (lane == 0) { warp_off[warp] = warp_total; }
    __syncthreads();
    if (threadIdx.x == 0) {
        int sum = 0;
        const int warps = static_cast<int>(blockDim.x) >> 5;
        for (int w = 0; w < warps; ++w) {
            const int total = warp_off[w];
            warp_off[w]     = sum;
            sum += total;
        }
        base_s  = *filled;
        int next = base_s + sum;
        if (next > capacity) { next = capacity; }
        *filled = next;
    }
    __syncthreads();
    if (pred) {
        const int dest = base_s + warp_off[warp] + local;
        if (dest < capacity) { out[dest] = idx; }
    }
    __syncthreads();
}

template <class Score>
__device__ void take_indices(Score score, int width, int k, bool drop_masked, int* chosen) {
    __shared__ int filled;
    unsigned prefix = 0;
    int keep_equal  = 0;
    radix_threshold(score, width, k, prefix, keep_equal);
    if (threadIdx.x == 0) { filled = 0; }
    __syncthreads();
    for (int base = 0; base < width; base += static_cast<int>(blockDim.x)) {
        const int i = base + static_cast<int>(threadIdx.x);
        const bool hit = i < width && detail::ordered_score(score(i)) > prefix;
        compact_pred(hit ? 1 : 0, i, chosen, &filled, k);
    }
    const int above = filled;
    if (keep_equal > 0) {
        for (int base = 0; base < width && filled < above + keep_equal; base += static_cast<int>(blockDim.x)) {
            const int i = base + static_cast<int>(threadIdx.x);
            bool hit    = false;
            if (i < width && filled < k) {
                const float value = score(i);
                hit = detail::ordered_score(value) == prefix &&
                      (!drop_masked || value > detail::neg_inf());
            }
            compact_pred(hit ? 1 : 0, i, chosen, &filled, above + keep_equal);
        }
    }
    for (int i = static_cast<int>(threadIdx.x); i < k; i += static_cast<int>(blockDim.x)) {
        if (i >= filled) { chosen[i] = 0x7fffffff; }
    }
    __syncthreads();
    const int limit = filled < k ? filled : k;
    const bool pow2 = limit > 0 && (limit & (limit - 1)) == 0;
    if (pow2) {
        for (int size = 2; size <= limit; size <<= 1) {
            for (int stride = size >> 1; stride > 0; stride >>= 1) {
                for (int i = static_cast<int>(threadIdx.x); i < limit; i += static_cast<int>(blockDim.x)) {
                    const int j = i ^ stride;
                    if (j > i && j < limit) {
                        const bool up = (i & size) == 0;
                        if ((chosen[i] > chosen[j]) == up) {
                            const int tmp = chosen[i];
                            chosen[i]     = chosen[j];
                            chosen[j]     = tmp;
                        }
                    }
                }
                __syncthreads();
            }
        }
    } else {
        for (int pass = 0; pass < limit; ++pass) {
            for (int i = static_cast<int>(threadIdx.x); i + 1 < limit; i += static_cast<int>(blockDim.x)) {
                if ((i & 1) == (pass & 1) && chosen[i] > chosen[i + 1]) {
                    const int tmp = chosen[i];
                    chosen[i]     = chosen[i + 1];
                    chosen[i + 1] = tmp;
                }
            }
            __syncthreads();
        }
    }
}

struct RowScore {
    const float* row;
    __device__ float operator()(int i) const { return row[i]; }
};

struct BlockScore {
    const float* row;
    int block = 8, width = 0, last = -1;
    __device__ float operator()(int b) const {
        if (b == last) { return detail::pos_inf(); }
        float m = detail::neg_inf();
        const int begin = b * block;
        for (int j = 0; j < block; ++j) {
            const int s = begin + j;
            if (s >= width) { break; }
            m = fmaxf(m, row[s]);
        }
        return m;
    }
};

__global__ void topk_kernel(const float* __restrict__ scores, int width, int stride, int k,
                            int start_pos, int ratio, int offset, int* __restrict__ out) {
    __shared__ int chosen[kMaxTake];
    const int query = static_cast<int>(blockIdx.x);
    const float* row = scores + static_cast<long long>(query) * stride;
    if (k > kMaxTake) { return; }
    take_indices(RowScore{row}, width, k, false, chosen);
    const int visible = (start_pos + query + 1) / ratio;
    for (int i = static_cast<int>(threadIdx.x); i < k; i += blockDim.x) {
        const int idx = chosen[i];
        out[static_cast<long long>(query) * k + i] =
            (idx >= 0 && idx < visible) ? idx + offset : -1;
    }
}

__global__ void candidate_kernel(const float* __restrict__ scores, int width, int stride,
                                 int start_pos, int ratio, int block, int keep,
                                 std::uint32_t* __restrict__ mask, int words) {
    __shared__ int chosen[kMaxTake];
    const int query = static_cast<int>(blockIdx.x);
    const float* row = scores + static_cast<long long>(query) * stride;
    const int visible = (start_pos + query + 1) / ratio;
    const int last    = visible > 0 ? (visible - 1) / block : -1;
    const int blocks  = (width + block - 1) / block;
    const int take    = keep < blocks ? keep : blocks;
    if (take > kMaxTake) { return; }
    for (int w = static_cast<int>(threadIdx.x); w < words; w += blockDim.x) {
        mask[static_cast<long long>(query) * words + w] = 0;
    }
    __syncthreads();
    if (take <= 0) { return; }
    take_indices(BlockScore{row, block, width, last}, blocks, take, true, chosen);
    for (int i = static_cast<int>(threadIdx.x); i < take; i += blockDim.x) {
        const int b = chosen[i];
        if (b < 0 || b >= blocks) { continue; }
        const float value = BlockScore{row, block, width, last}(b);
        if (!(value > detail::neg_inf())) { continue; }
        for (int j = 0; j < block; ++j) {
            const int s = b * block + j;
            if (s >= width) { break; }
            atomicOr(mask + static_cast<long long>(query) * words + (s >> 5), 1u << (s & 31));
        }
    }
}

__device__ void bitonic_asc(int* vals, int n) {
    for (int size = 2; size <= n; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = static_cast<int>(threadIdx.x); i < n; i += static_cast<int>(blockDim.x)) {
                const int j = i ^ stride;
                if (j > i) {
                    const bool up = (i & size) == 0;
                    const int a = vals[i];
                    const int b = vals[j];
                    if ((a > b) == up) {
                        vals[i] = b;
                        vals[j] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
}

struct IdScore {
    const float* row;
    const int* ids;
    __device__ float operator()(int i) const {
        const int idx = ids[i];
        return idx == 0x7fffffff ? detail::neg_inf() : row[idx];
    }
};

__device__ void write_selected(const int* src, int nsrc, int k, int visible, int offset, int* out) {
    for (int i = static_cast<int>(threadIdx.x); i < k; i += static_cast<int>(blockDim.x)) {
        int value = -1;
        if (i < nsrc) {
            const int idx = src[i];
            if (idx >= 0 && idx < visible) { value = idx + offset; }
        }
        out[i] = value;
    }
}


// 16-bit select, parallel over 4096-key chunks. The last CTA of each kernel reduces
// or prefixes; it does not spin, and the other CTAs do not resume.

__global__ void bf16_hist_kernel(const float* __restrict__ scores, const int* __restrict__ ids,
                                 const int* __restrict__ counts, int width, int visible, int chunks,
                                 int k, int pass, int* __restrict__ hist) {
    constexpr int kChunk = 4096;
    __shared__ int bins[256];
    __shared__ int ticket;
    const int tid   = static_cast<int>(threadIdx.x);
    const int chunk = static_cast<int>(blockIdx.x);
    const int hb    = pass == 0 ? -1 : hist[65539];
    bins[tid]       = 0;
    __syncthreads();
    const int n    = ids != nullptr ? counts[0] : width;
    const int base = chunk * kChunk;
    for (int i = base + tid; i < base + kChunk && i < n; i += 256) {
        const int idx = ids != nullptr ? ids[i] : i;
        if (idx < 0 || idx >= visible) { continue; }
        const unsigned key = detail::bf16_order_key(scores[idx]);
        if (pass == 0) {
            atomicAdd(bins + (key >> 8), 1);
        } else if (static_cast<int>(key >> 8) == hb) {
            atomicAdd(bins + (key & 255u), 1);
        }
    }
    __syncthreads();
    const int dest = (pass == 0 ? 0 : 32768) + chunk * 256 + tid;
    hist[dest]     = bins[tid];
    __threadfence();
    __syncthreads();
    if (tid == 0) { ticket = atomicAdd(hist + (pass == 0 ? 65540 : 65541), 1); }
    __syncthreads();
    if (ticket != chunks - 1) { return; }
    int sum        = 0;
    const int src  = pass == 0 ? 0 : 32768;
    for (int c = 0; c < chunks; ++c) { sum += hist[src + c * 256 + tid]; }
    hist[(pass == 0 ? 0 : 256) + tid] = sum;
    __syncthreads();
    if (pass != 0 || tid != 0) { return; }
    int higher = 0;
    int byte   = 0;
    for (int b = 255; b >= 0; --b) {
        if (higher + hist[b] >= k || b == 0) {
            byte = b;
            break;
        }
        higher += hist[b];
    }
    hist[65539] = byte;
}

__global__ void bf16_threshold_kernel(int* __restrict__ hist, int k) {
    if (threadIdx.x != 0) { return; }
    const int hb = hist[65539];
    int higher   = 0;
    for (int b = 255; b > hb; --b) { higher += hist[b]; }
    int fine = 0;
    for (int low = 255; low >= 0; --low) {
        const int c = hist[256 + low];
        if (higher + c >= k || (hb == 0 && low == 0)) {
            fine = low;
            break;
        }
        higher += c;
    }
    const int thr = (hb << 8) | fine;
    int need      = k - higher;
    if (need < 0) { need = 0; }
    const int bin = hist[256 + fine];
    if (need > bin) { need = bin; }
    hist[65536] = thr;
    hist[65537] = higher;
    hist[65538] = need;
}

__global__ void bf16_count_kernel(const float* __restrict__ scores, const int* __restrict__ ids,
                                  const int* __restrict__ counts, int width, int visible, int parts,
                                  int* __restrict__ hist, int* __restrict__ pairs) {
    constexpr int kChunk = 4096;
    __shared__ int warp_a[8];
    __shared__ int warp_e[8];
    __shared__ int run_a;
    __shared__ int run_e;
    __shared__ int ticket;
    const int tid   = static_cast<int>(threadIdx.x);
    const int lane  = tid & 31;
    const int warp  = tid >> 5;
    const int chunk = static_cast<int>(blockIdx.x);
    const int n     = ids != nullptr ? counts[0] : width;
    const int thr   = hist[65536];
    if (tid == 0) {
        run_a = 0;
        run_e = 0;
    }
    __syncthreads();
    for (int base = chunk * kChunk; base < (chunk + 1) * kChunk; base += 256) {
        const int i   = base + tid;
        const int idx = (i < n) ? (ids != nullptr ? ids[i] : i) : -1;
        int above = 0;
        int equal = 0;
        if (idx >= 0 && idx < visible) {
            const unsigned key = detail::bf16_order_key(scores[idx]);
            above              = key > static_cast<unsigned>(thr) ? 1 : 0;
            equal              = key == static_cast<unsigned>(thr) ? 1 : 0;
        }
        int a_ex = above;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int got = __shfl_up_sync(0xffffffffu, a_ex, off);
            if (lane >= off) { a_ex += got; }
        }
        const int a_total = __shfl_sync(0xffffffffu, a_ex, 31);
        int e_ex          = equal;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int got = __shfl_up_sync(0xffffffffu, e_ex, off);
            if (lane >= off) { e_ex += got; }
        }
        const int e_total = __shfl_sync(0xffffffffu, e_ex, 31);
        if (lane == 0) {
            warp_a[warp] = a_total;
            warp_e[warp] = e_total;
        }
        __syncthreads();
        if (tid == 0) {
            int sa = 0;
            int se = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                sa += warp_a[w];
                se += warp_e[w];
            }
            run_a += sa;
            run_e += se;
        }
        __syncthreads();
    }
    if (tid == 0) {
        pairs[chunk * 2]     = run_a;
        pairs[chunk * 2 + 1] = run_e;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) { ticket = atomicAdd(hist + 65542, 1); }
    __syncthreads();
    if (ticket != parts - 1 || tid != 0) { return; }
    int sa = 0;
    int se = 0;
    for (int c = 0; c < parts; ++c) {
        const int ca     = pairs[c * 2];
        const int ce     = pairs[c * 2 + 1];
        pairs[c * 2]     = sa;
        pairs[c * 2 + 1] = se;
        sa += ca;
        se += ce;
    }
    hist[65544] = sa;
    hist[65545] = se;
}

__global__ void bf16_emit_kernel(const float* __restrict__ scores, const int* __restrict__ ids,
                                 const int* __restrict__ counts, int width, int k, int visible,
                                 int offset, int parts, int* __restrict__ hist, int* __restrict__ pairs,
                                 int* __restrict__ chosen, int* __restrict__ out) {
    constexpr int kChunk = 4096;
    constexpr int kCap   = 512;
    __shared__ int warp_a[8];
    __shared__ int warp_e[8];
    __shared__ int run_a;
    __shared__ int run_e;
    __shared__ int block_a;
    __shared__ int block_e;
    __shared__ int ticket;
    __shared__ int local_chosen[kCap];
    const int tid    = static_cast<int>(threadIdx.x);
    const int lane   = tid & 31;
    const int warp   = tid >> 5;
    const int chunk  = static_cast<int>(blockIdx.x);
    const int n      = ids != nullptr ? counts[0] : width;
    const int thr    = hist[65536];
    const int higher = hist[65537];
    const int need   = hist[65538];
    if (tid == 0) {
        run_a = pairs[chunk * 2];
        run_e = pairs[chunk * 2 + 1];
    }
    __syncthreads();
    for (int base = chunk * kChunk; base < (chunk + 1) * kChunk; base += 256) {
        const int i   = base + tid;
        const int idx = (i < n) ? (ids != nullptr ? ids[i] : i) : -1;
        int above = 0;
        int equal = 0;
        if (idx >= 0 && idx < visible) {
            const unsigned key = detail::bf16_order_key(scores[idx]);
            above              = key > static_cast<unsigned>(thr) ? 1 : 0;
            equal              = key == static_cast<unsigned>(thr) ? 1 : 0;
        }
        int a_ex = above;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int got = __shfl_up_sync(0xffffffffu, a_ex, off);
            if (lane >= off) { a_ex += got; }
        }
        const int a_total = __shfl_sync(0xffffffffu, a_ex, 31);
        a_ex -= above;
        int e_ex = equal;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int got = __shfl_up_sync(0xffffffffu, e_ex, off);
            if (lane >= off) { e_ex += got; }
        }
        const int e_total = __shfl_sync(0xffffffffu, e_ex, 31);
        e_ex -= equal;
        if (lane == 0) {
            warp_a[warp] = a_total;
            warp_e[warp] = e_total;
        }
        __syncthreads();
        if (tid == 0) {
            int sa = 0;
            int se = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const int ca = warp_a[w];
                const int ce = warp_e[w];
                warp_a[w]    = sa;
                warp_e[w]    = se;
                sa += ca;
                se += ce;
            }
            block_a = sa;
            block_e = se;
        }
        __syncthreads();
        const int prefix_a = warp == 0 ? 0 : warp_a[warp];
        const int prefix_e = warp == 0 ? 0 : warp_e[warp];
        if (above) {
            const int slot = run_a + prefix_a + a_ex;
            if (slot < higher && slot < kCap) { chosen[slot] = idx; }
        }
        if (equal) {
            const int rank = run_e + prefix_e + e_ex;
            if (rank < need) {
                const int slot = higher + rank;
                if (slot < kCap) { chosen[slot] = idx; }
            }
        }
        __syncthreads();
        if (tid == 0) {
            run_a += block_a;
            run_e += block_e;
        }
        __syncthreads();
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) { ticket = atomicAdd(hist + 65543, 1); }
    __syncthreads();
    if (ticket != parts - 1) { return; }
    const int equals = hist[65545];
    const int filled = higher + (equals < need ? equals : need);
    for (int i = tid; i < k && i < kCap; i += 256) {
        local_chosen[i] = i < filled ? chosen[i] : 0x7fffffff;
    }
    __syncthreads();
    int sort_n = 1;
    while (sort_n < k) { sort_n <<= 1; }
    if (sort_n > kCap) { sort_n = kCap; }
    for (int i = tid; i < sort_n; i += 256) {
        if (i >= k || i >= filled) { local_chosen[i] = 0x7fffffff; }
    }
    __syncthreads();
    bitonic_asc(local_chosen, sort_n);
    write_selected(local_chosen, filled < k ? filled : k, k, visible, offset, out);
}

bool launch_fast_topk(const float* scores, const int* ids, const int* counts, int width, int k,
                      int start_pos, int ratio, int offset, int* hist, int* scratch, int* out,
                      cudaStream_t stream) {
    if (k > 512 || k <= 0 || scratch == nullptr || hist == nullptr) { return false; }
    const int chunks = (width + 4095) / 4096;
    if (chunks <= 0 || chunks > 128) { return false; }
    const int visible = ratio > 0 ? (start_pos + 1) / ratio : 0;
    CUDA_CHECK(cudaMemsetAsync(hist + 65536, 0, 16 * sizeof(int), stream));
    bf16_hist_kernel<<<chunks, 256, 0, stream>>>(scores, ids, counts, width, visible, chunks, k, 0,
                                                 hist);
    bf16_hist_kernel<<<chunks, 256, 0, stream>>>(scores, ids, counts, width, visible, chunks, k, 1,
                                                 hist);
    bf16_threshold_kernel<<<1, 32, 0, stream>>>(hist, k);
    bf16_count_kernel<<<chunks, 256, 0, stream>>>(scores, ids, counts, width, visible, chunks, hist,
                                                  scratch);
    bf16_emit_kernel<<<chunks, 256, 0, stream>>>(scores, ids, counts, width, k, visible, offset, chunks,
                                                 hist, scratch, scratch + static_cast<long long>(chunks) * 2,
                                                 out);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return true;
}

} // namespace

struct ListScore {
    const float* row = nullptr;
    const int* ids   = nullptr;
    __device__ float operator()(int i) const { return row[ids[i]]; }
};

__global__ void topk_list_kernel(const float* __restrict__ scores, const int* __restrict__ indices,
                                 const int* __restrict__ counts, int cap, int stride, int k,
                                 int start_pos, int ratio, int offset, int* __restrict__ out) {
    __shared__ int chosen[kMaxTake];
    const int query = static_cast<int>(blockIdx.x);
    const int count = counts[query];
    const float* row = scores + static_cast<long long>(query) * stride;
    const int* ids   = indices + static_cast<long long>(query) * cap;
    const int take   = count < k ? count : k;
    if (k > kMaxTake) { return; }
    if (take > 0) { take_indices(ListScore{row, ids}, count, take, false, chosen); }
    const int visible = (start_pos + query + 1) / ratio;
    for (int i = static_cast<int>(threadIdx.x); i < k; i += static_cast<int>(blockDim.x)) {
        int value = -1;
        if (i < take) {
            const int local = chosen[i];
            if (local >= 0 && local < count) {
                const int idx = ids[local];
                if (idx >= 0 && idx < visible) { value = idx + offset; }
            }
        }
        out[static_cast<long long>(query) * k + i] = value;
    }
}

__global__ void partial_topk_kernel(const float* __restrict__ scores, int width, int stride, int k,
                                    int chunk, int* __restrict__ scratch) {
    __shared__ int chosen[kMaxTake];
    const int query = static_cast<int>(blockIdx.y);
    const int part  = static_cast<int>(blockIdx.x);
    const int begin = part * chunk;
    if (begin >= width || k > kMaxTake) { return; }
    const int count = begin + chunk < width ? chunk : width - begin;
    const float* row = scores + static_cast<long long>(query) * stride + begin;
    const int take   = count < k ? count : k;
    take_indices(RowScore{row}, count, take, false, chosen);
    int* dst = scratch + (static_cast<long long>(query) * gridDim.x + part) * k;
    for (int i = static_cast<int>(threadIdx.x); i < k; i += static_cast<int>(blockDim.x)) {
        const int local = i < take ? chosen[i] : 0x7fffffff;
        dst[i]          = local == 0x7fffffff ? local : begin + local;
    }
}

__global__ void merge_topk_kernel(const float* __restrict__ scores, const int* __restrict__ scratch,
                                  int parts, int stride, int k, int start_pos, int ratio, int offset,
                                  int* __restrict__ out) {
    __shared__ int chosen[kMaxTake];
    const int query = static_cast<int>(blockIdx.x);
    struct PartScore {
        const float* row;
        const int* ids;
        __device__ float operator()(int i) const {
            const int idx = ids[i];
            return idx == 0x7fffffff ? detail::neg_inf() : row[idx];
        }
    };
    const int* ids = scratch + static_cast<long long>(query) * parts * k;
    const int span = parts * k;
    if (k > kMaxTake) { return; }
    take_indices(PartScore{scores + static_cast<long long>(query) * stride, ids}, span, k, true, chosen);
    const int visible = (start_pos + query + 1) / ratio;
    for (int i = static_cast<int>(threadIdx.x); i < k; i += static_cast<int>(blockDim.x)) {
        const int local = chosen[i];
        int value       = -1;
        if (local >= 0 && local < span) {
            const int idx = ids[local];
            if (idx >= 0 && idx < visible) { value = idx + offset; }
        }
        out[static_cast<long long>(query) * k + i] = value;
    }
}

std::size_t align256_host(std::size_t n) { return (n + 255u) & ~std::size_t{255}; }

void indexer(const IndexerArgs& args, cudaStream_t stream) {
    if (args.n <= 0) { return; }
    const int width = compress_len_end(args.start_pos, args.n, args.ratio);
    const int topk  = args.topk > 0 ? args.topk : indexer_topk_width(args.start_pos, args.n, args.ratio,
                                                                     args.index_topk);
    if (topk > kMaxTake || (args.write_candidates && args.candidate_topk_blocks > kMaxTake)) {
        throw std::invalid_argument("indexer top-k exceeds 2048");
    }
    const std::size_t need =
        indexer_workspace_bytes(args.n, args.index_heads, args.index_dim, width);
    if (args.workspace == nullptr || args.workspace_bytes < need) {
        throw std::invalid_argument("indexer workspace is short");
    }
    if (width <= 0 || topk <= 0) { return; }
    auto* base = static_cast<unsigned char*>(args.workspace);
    const int stride = indexer_score_stride(width);
    const int cap    = indexer_index_cap(width);
    std::size_t at   = align256_host(static_cast<std::size_t>(args.n) * args.index_heads *
                                    args.index_dim * sizeof(__nv_bfloat16));
    auto* q_quant = reinterpret_cast<__nv_bfloat16*>(base);
    auto* scores  = reinterpret_cast<float*>(base + at);
    at            = align256_host(at + static_cast<std::size_t>(args.n) * stride * sizeof(float));
    auto* counts  = reinterpret_cast<int*>(base + at);
    at            = align256_host(at + static_cast<std::size_t>(args.n) * sizeof(int));
    auto* indices = reinterpret_cast<int*>(base + at);
    at            = align256_host(at + static_cast<std::size_t>(args.n) * cap * sizeof(int));
    auto* hist = reinterpret_cast<int*>(base + at);
    constexpr int kHistInts = 65536 + 16;
    at = align256_host(at + static_cast<std::size_t>(kHistInts) * sizeof(int));
    auto* scratch = reinterpret_cast<int*>(base + at);
    const bool heads_ok = (args.index_dim == 64 || args.index_dim == 128) && args.index_heads <= 32;
    const bool want_fast = args.n == 1 && heads_ok && topk <= 512;

    const bool masked = args.use_candidates && !args.write_candidates && args.candidate_mask != nullptr;
    if (masked) {
        const int words = args.mask_words > 0 ? args.mask_words : candidate_mask_words(width);
        compact_mask_kernel<<<args.n, 256, 0, stream>>>(args.candidate_mask, words, width, cap, counts,
                                                        indices);
        CUDA_CHECK(cudaGetLastError());
    }
    launch_indexer_scores(args, width, stride, q_quant, scores, masked ? indices : nullptr,
                          masked ? counts : nullptr, cap, nullptr, stream);
    if (args.write_candidates) {
        const int words = args.mask_words > 0 ? args.mask_words : candidate_mask_words(width);
        candidate_kernel<<<args.n, 256, 0, stream>>>(
            scores, width, stride, args.start_pos, args.ratio, args.candidate_block_size,
            args.candidate_topk_blocks, args.candidate_mask_out, words);
        CUDA_CHECK(cudaGetLastError());
    }
    if (want_fast &&
        launch_fast_topk(scores, masked ? indices : nullptr, masked ? counts : nullptr, width, topk,
                         args.start_pos, args.ratio, args.offset, hist, scratch, args.topk_idx,
                         stream)) {
        return;
    }
    if (masked) {
        topk_list_kernel<<<args.n, 256, 0, stream>>>(scores, indices, counts, cap, stride, topk,
                                                     args.start_pos, args.ratio, args.offset,
                                                     args.topk_idx);
    } else if (width > 4096 && args.n == 1) {
        constexpr int kChunk = 4096;
        const int parts      = (width + kChunk - 1) / kChunk;
        partial_topk_kernel<<<dim3(parts, args.n), 256, 0, stream>>>(scores, width, stride, topk,
                                                                     kChunk, scratch);
        CUDA_CHECK(cudaGetLastError());
        merge_topk_kernel<<<args.n, 256, 0, stream>>>(scores, scratch, parts, stride, topk,
                                                      args.start_pos, args.ratio, args.offset,
                                                      args.topk_idx);
    } else {
        topk_kernel<<<args.n, 256, 0, stream>>>(scores, width, stride, topk, args.start_pos, args.ratio,
                                                args.offset, args.topk_idx);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::models::deepseek_v41::kernels
