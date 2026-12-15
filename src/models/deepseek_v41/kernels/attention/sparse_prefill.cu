// Prefill sparse attention (n > 16). One CTA owns one query and all 64 heads, so a
// gathered KV row is reused across every head. QK writes scaled fp32 scores; PV
// takes one global max, forms p = bf16(exp(s - max)), and divides by the fp32
// denominator (sum of exp(s - max) plus exp(sink - max)). Empty slots stay -inf
// and stay out of the denominator.
//
// Slot addressing matches sparse.cu. Head dim other than 128 or 512 is rejected.

#include "models/deepseek_v41/kernels/attention/attention.h"

#include "core/device.h"
#include "models/deepseek_v41/kernels/attention/detail/mma_tile.cuh"
#include "models/deepseek_v41/kernels/attention/detail/numerics.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>

namespace ninfer::models::deepseek_v41::kernels {
namespace {

struct SparseMap {
    int mode = 0;
    int start = 0, window = 0, offset = 0, ctopk = 0, kv_len = 0, slots = 0, block_rows = 0;
    const __nv_bfloat16* kv       = nullptr;
    const std::int32_t* topk      = nullptr;
    const __nv_bfloat16* ring     = nullptr;
    const __nv_bfloat16* chunk    = nullptr;
    const __nv_bfloat16* compress = nullptr;
    const std::int32_t* cidx      = nullptr;
    const __nv_bfloat16* block_kv = nullptr;
};

__device__ const __nv_bfloat16* slot_row(const SparseMap& map, int query, int slot, int dim) {
    if (slot < 0 || slot >= map.slots) { return nullptr; }
    if (map.mode == 0) {
        const int idx = map.topk[static_cast<long long>(query) * map.slots + slot];
        if (idx < 0 || idx >= map.kv_len || map.kv == nullptr) { return nullptr; }
        return map.kv + static_cast<long long>(idx) * dim;
    }
    if (map.mode == 3) {
        const int count = map.window < map.start + 1 ? map.window : map.start + 1;
        if (slot < count && map.ring != nullptr) {
            return map.ring + static_cast<long long>(slot) * dim;
        }
        if (slot >= map.window && slot < map.window + map.block_rows && map.block_kv != nullptr) {
            return map.block_kv + static_cast<long long>(slot - map.window) * dim;
        }
        return nullptr;
    }
    const int t = map.start + query;
    if (slot < map.window) {
        if (map.mode == 1) {
            const int oldest = t % map.window + 1;
            const int tail   = map.window - oldest;
            const int idx    = slot < tail ? oldest + slot : slot - tail;
            if (idx > t || map.ring == nullptr) { return nullptr; }
            return map.ring + static_cast<long long>(idx) * dim;
        }
        const int pos = t - map.window + 1 + slot;
        if (pos < 0 || pos > t) { return nullptr; }
        if (pos >= map.start) { return map.chunk + static_cast<long long>(pos - map.start) * dim; }
        return map.ring + static_cast<long long>(pos % map.window) * dim;
    }
    const int c = slot - map.window;
    if (c >= map.ctopk || map.cidx == nullptr || map.compress == nullptr) { return nullptr; }
    const int idx = map.cidx[static_cast<long long>(query) * map.ctopk + c];
    if (idx < 0) { return nullptr; }
    const int pos = idx - map.offset;
    if (pos < 0) { return nullptr; }
    return map.compress + static_cast<long long>(pos) * dim;
}

SparseMap make_map(const SparseAttnArgs& args) {
    SparseMap map;
    if (args.kv != nullptr) {
        map.mode   = 0;
        map.slots  = args.topk;
        map.kv     = args.kv;
        map.topk   = args.topk_idx;
        map.kv_len = args.kv_len;
    } else if (args.block_kv != nullptr) {
        map.mode       = 3;
        map.slots      = args.window + args.block_rows;
        map.start      = args.start_pos;
        map.window     = args.window;
        map.ring       = args.ring;
        map.block_kv   = args.block_kv;
        map.block_rows = args.block_rows;
    } else if (args.chunk_kv == nullptr) {
        map.mode     = 1;
        map.slots    = args.window + args.compress_topk;
        map.start    = args.start_pos;
        map.window   = args.window;
        map.offset   = args.offset;
        map.ctopk    = args.compress_topk;
        map.ring     = args.ring;
        map.compress = args.compress_kv;
        map.cidx     = args.compress_idx;
    } else {
        map.mode     = 2;
        map.slots    = args.window + args.compress_topk;
        map.start    = args.start_pos;
        map.window   = args.window;
        map.offset   = args.offset;
        map.ctopk    = args.compress_topk;
        map.ring     = args.ring;
        map.chunk    = args.chunk_kv;
        map.compress = args.compress_kv;
        map.cidx     = args.compress_idx;
    }
    return map;
}

__device__ int query_origin(int query_pos, int start, int query) {
    const int origin = query_pos >= 0 ? query_pos : start;
    return origin + query;
}

// 64 query rows, swizzled. Forward-rope the tail when `freq` is set.
template <int D>
__device__ void stage_q(const __nv_bfloat16* q, int heads, int query, int rope_dim, const float* freq,
                        __nv_bfloat16* tile, int tid, int threads) {
    constexpr int kRows = 64;
    if (freq == nullptr) {
        const __nv_bfloat16* src =
            q == nullptr ? nullptr : q + static_cast<long long>(query) * heads * D;
        detail::stage_swizzled<D>(tile, kRows, src, D, heads, tid, threads);
        return;
    }
    const int tail = D - rope_dim;
    const int vecs = kRows * (D / 8);
    for (int i = tid; i < vecs; i += threads) {
        const int row = i / (D / 8);
        const int d   = (i - row * (D / 8)) * 8;
        __nv_bfloat16 packed[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) { packed[k] = detail::to_bf(0.f); }
        if (q != nullptr && row < heads) {
            const int4 got = ninfer::ops::load_vec<int4>(
                q + (static_cast<long long>(query) * heads + row) * D + d);
            const unsigned w[4] = {static_cast<unsigned>(got.x), static_cast<unsigned>(got.y),
                                   static_cast<unsigned>(got.z), static_cast<unsigned>(got.w)};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                packed[k * 2]     = __ushort_as_bfloat16(static_cast<unsigned short>(w[k] & 0xffffu));
                packed[k * 2 + 1] = __ushort_as_bfloat16(static_cast<unsigned short>(w[k] >> 16));
            }
            if (d + 8 > tail) {
#pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    const int elem = d + 2 * pair;
                    if (elem < tail) { continue; }
                    const int local = (elem - tail) >> 1;
                    float y0, y1;
                    detail::rope_pair(detail::to_f(packed[2 * pair]), detail::to_f(packed[2 * pair + 1]),
                                      freq[2 * local], freq[2 * local + 1], false, y0, y1);
                    packed[2 * pair]     = detail::to_bf(y0);
                    packed[2 * pair + 1] = detail::to_bf(y1);
                }
            }
        }
        unsigned o[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            o[k] = static_cast<unsigned>(__bfloat16_as_ushort(packed[k * 2])) |
                   (static_cast<unsigned>(__bfloat16_as_ushort(packed[k * 2 + 1])) << 16);
        }
        ninfer::ops::store_vec(tile + row * D + detail::swizzle(row, d),
                               make_int4(static_cast<int>(o[0]), static_cast<int>(o[1]),
                                         static_cast<int>(o[2]), static_cast<int>(o[3])));
    }
    __syncthreads();
}

// Every thread calls this the same number of times. One commit per call.
template <int D, int kSlots>
__device__ void issue_swizzled(const SparseMap& map, int query, int tile, __nv_bfloat16* dst,
                               const __nv_bfloat16** ptrs, unsigned char* live, int tid, int threads) {
    const int slot0 = tile * kSlots;
    if (tid < kSlots) {
        const int slot = slot0 + tid;
        const __nv_bfloat16* src = slot < map.slots ? slot_row(map, query, slot, D) : nullptr;
        ptrs[tid] = src;
        live[tid] = src != nullptr ? 1 : 0;
    }
    __syncthreads();
    detail::gather_async<D>(dst, kSlots, ptrs, tid, threads);
    ninfer::ops::cp_commit();
    __syncthreads();
}

template <int D, int kSlots>
__device__ void issue_linear(const SparseMap& map, int query, int tile, __nv_bfloat16* dst,
                             const __nv_bfloat16** ptrs, int tid, int threads) {
    const int slot0 = tile * kSlots;
    if (tid < kSlots) {
        const int slot = slot0 + tid;
        ptrs[tid]      = slot < map.slots ? slot_row(map, query, slot, D) : nullptr;
    }
    __syncthreads();
    constexpr int kVec = 8;
    const int vecs     = kSlots * (D / kVec);
    for (int i = tid; i < vecs; i += threads) {
        const int col      = i / (D / kVec);
        const int d        = (i - col * (D / kVec)) * kVec;
        __nv_bfloat16* out = dst + static_cast<long long>(col) * D + d;
        if (ptrs[col] != nullptr) {
            ninfer::ops::cp_async<16, ninfer::ops::Cache::cg>(out, ptrs[col] + d);
        } else {
            ninfer::ops::store_vec(out, make_int4(0, 0, 0, 0));
        }
    }
    ninfer::ops::cp_commit();
    __syncthreads();
}

template <int D>
__global__ void __launch_bounds__(128, 1) sparse_prefill_qk(SparseMap map, const __nv_bfloat16* __restrict__ q,
                                                           float* __restrict__ scores, const float* __restrict__ rope,
                                                           float scale, int n, int heads, int rope_dim, int query_pos,
                                                           int rope_q) {
    constexpr int kHeads = 64;
    constexpr int kSlots = 32;
    constexpr int kN     = 4;
    extern __shared__ __align__(16) char raw[];
    auto* qtile = reinterpret_cast<__nv_bfloat16*>(raw);
    auto* kbuf  = qtile + kHeads * D;

    const int query = static_cast<int>(blockIdx.x);
    if (query >= n) { return; }
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int pos   = query_origin(query_pos, map.start, query);
    const float* freq =
        (rope_q && rope != nullptr && rope_dim > 0) ? rope + static_cast<long long>(pos) * rope_dim : nullptr;
    stage_q<D>(q, heads, query, rope_dim, freq, qtile, tid, 128);

    __shared__ const __nv_bfloat16* ptrs[kSlots];
    __shared__ unsigned char live[kSlots];
    const int tiles   = (map.slots + kSlots - 1) / kSlots;
    const int threads = 128;
#pragma unroll 1
    for (int tile = 0; tile < tiles; ++tile) {
        const int slot0 = tile * kSlots;
        issue_swizzled<D, kSlots>(map, query, tile, kbuf, ptrs, live, tid, threads);
        ninfer::ops::cp_wait<0>();
        __syncthreads();
        float frag[kN][4] = {};
        detail::mma_a_bt<D, kN>(qtile, kbuf, warp, lane, frag);
        int row0, row1, col0;
        detail::fragment_rows(warp, lane, row0, row1, col0);
#pragma unroll
        for (int nt = 0; nt < kN; ++nt) {
            const int col = nt * 8 + col0;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int local     = col + c;
                const int slot      = slot0 + local;
                const bool on       = live[local] != 0;
                const int hs[2]     = {row0, row1};
                const float dots[2] = {frag[nt][c], frag[nt][2 + c]};
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int h = hs[r];
                    if (h < heads && slot < map.slots) {
                        scores[(static_cast<long long>(query) * heads + h) * map.slots + slot] =
                            on ? dots[r] * scale : detail::neg_inf();
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <int D>
__global__ void __launch_bounds__(512, 1) sparse_prefill_pv(SparseMap map, __nv_bfloat16* __restrict__ out,
                                                           const float* __restrict__ scores,
                                                           const float* __restrict__ sink,
                                                           const float* __restrict__ rope, int n, int heads,
                                                           int rope_dim, int query_pos) {
    // One 64-slot V tile. Dim groups share a single B buffer and multiply in turn.
    constexpr int kHeads  = 64;
    constexpr int kSlots  = 64;
    constexpr int kGroups = 4;
    constexpr int kDim    = D / kGroups;
    constexpr int kN      = kDim / 8;
    extern __shared__ __align__(16) char raw[];
    auto* vrow = reinterpret_cast<__nv_bfloat16*>(raw);
    auto* prob = vrow + kSlots * D;
    auto* vals = prob + kGroups * 16 * kSlots;

    const int query = static_cast<int>(blockIdx.x);
    if (query >= n) { return; }
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int hg    = warp & 3;
    const int dg    = warp >> 2;
    const int slots = map.slots;

    __shared__ float smax[kHeads];
    __shared__ float sden[kHeads];
    __shared__ const __nv_bfloat16* ptrs[kSlots];
    for (int h = warp; h < heads; h += 16) {
        const float* row = scores + (static_cast<long long>(query) * heads + h) * slots;
        float m          = -1.0e30f;
        for (int s = lane; s < slots; s += 32) { m = fmaxf(m, row[s]); }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) { m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off)); }
        const float sink_v = sink != nullptr ? sink[h] : 0.f;
        float den          = lane == 0 ? expf(sink_v - m) : 0.f;
        for (int s = lane; s < slots; s += 32) {
            const float v = row[s];
            if (v > -1.0e20f) { den += expf(v - m); }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) { den += __shfl_xor_sync(0xffffffffu, den, off); }
        if (lane == 0) {
            smax[h] = fmaxf(m, -1.0e30f);
            sden[h] = den;
        }
    }
    __syncthreads();

    float acc[kN][4] = {};

    const int tiles   = (slots + kSlots - 1) / kSlots;
    const int threads = 512;
#pragma unroll 1
    for (int tile = 0; tile < tiles; ++tile) {
        const int slot0 = tile * kSlots;
        issue_linear<D, kSlots>(map, query, tile, vrow, ptrs, tid, threads);
        ninfer::ops::cp_wait<0>();
        __syncthreads();
        for (int i = tid; i < kGroups * 16 * kSlots; i += threads) {
            const int group = i / (16 * kSlots);
            const int rem   = i - group * 16 * kSlots;
            const int row   = rem / kSlots;
            const int col   = rem - row * kSlots;
            const int head  = group * 16 + row;
            const int slot  = slot0 + col;
            float p         = 0.f;
            if (head < heads && slot < slots) {
                const float s = scores[(static_cast<long long>(query) * heads + head) * slots + slot];
                if (s > -1.0e20f) { p = expf(s - smax[head]); }
            }
            prob[(group * 16 + row) * kSlots + detail::swizzle(row, col)] = detail::to_bf(p);
        }
        __syncthreads();
        for (int pass = 0; pass < kGroups; ++pass) {
            for (int i = tid; i < kDim * kSlots; i += threads) {
                const int row = i / kSlots;
                const int col = i - row * kSlots;
                vals[row * kSlots + detail::swizzle(row, col)] =
                    vrow[static_cast<long long>(col) * D + pass * kDim + row];
            }
            __syncthreads();
            if (dg == pass) {
                detail::mma_a_bt<kSlots, kN>(prob + hg * 16 * kSlots, vals, 0, lane, acc);
            }
            __syncthreads();
        }
    }

    int row0, row1, col0;
    detail::fragment_rows(0, lane, row0, row1, col0);
    const int dim0 = dg * kDim;
    const int hs[2] = {hg * 16 + row0, hg * 16 + row1};
#pragma unroll
    for (int nt = 0; nt < kN; ++nt) {
        const int base = dim0 + nt * 8 + col0;
        const float a[2][2] = {{acc[nt][0], acc[nt][1]}, {acc[nt][2], acc[nt][3]}};
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int h = hs[r];
            if (h >= heads || base + 1 >= D) { continue; }
            const float den = sden[h];
            const bool ok   = den > 0.f && isfinite(den);
            const float y0  = ok ? a[r][0] / den : 0.f;
            const float y1  = ok ? a[r][1] / den : 0.f;
            const unsigned packed =
                static_cast<unsigned>(__bfloat16_as_ushort(detail::to_bf(y0))) |
                (static_cast<unsigned>(__bfloat16_as_ushort(detail::to_bf(y1))) << 16);
            *reinterpret_cast<unsigned*>(out + (static_cast<long long>(query) * heads + h) * D + base) = packed;
        }
    }
    __syncthreads();
    if (rope != nullptr && rope_dim > 0) {
        const int pos = query_origin(query_pos, map.start, query);
        for (int h = warp; h < heads; h += 16) {
            detail::rope_tail(out + (static_cast<long long>(query) * heads + h) * D, D, rope_dim, pos, rope,
                              true, lane, 32);
        }
    }
}

template <int D>
void launch_kernels(const SparseMap& map, const SparseAttnArgs& args, float* scores, cudaStream_t stream) {
    constexpr int kQkSlots = 32;
    constexpr int kPvSlots = 64;
    constexpr int kQk      = (64 * D + kQkSlots * D) * static_cast<int>(sizeof(__nv_bfloat16));
    constexpr int kDim     = D / 4;
    constexpr int kPv      = (kPvSlots * D + 4 * 16 * kPvSlots + kDim * kPvSlots) *
                        static_cast<int>(sizeof(__nv_bfloat16));
    auto* qk = sparse_prefill_qk<D>;
    auto* pv = sparse_prefill_pv<D>;
    CUDA_CHECK(cudaFuncSetAttribute(qk, cudaFuncAttributeMaxDynamicSharedMemorySize, kQk));
    CUDA_CHECK(cudaFuncSetAttribute(pv, cudaFuncAttributeMaxDynamicSharedMemorySize, kPv));
    qk<<<args.n, 128, kQk, stream>>>(map, args.q, scores, args.rope, args.softmax_scale, args.n, args.heads,
                                     args.rope_dim, args.query_pos, args.rope_on_q ? 1 : 0);
    CUDA_CHECK(cudaGetLastError());
    pv<<<args.n, 512, kPv, stream>>>(map, args.out, scores, args.sink, args.rope, args.n, args.heads,
                                     args.rope_dim, args.query_pos);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void launch_sparse_prefill(const SparseAttnArgs& args, cudaStream_t stream) {
    if (args.head_dim != 128 && args.head_dim != 512) {
        throw std::invalid_argument("sparse prefill head_dim must be 128 or 512");
    }
    if (args.heads <= 0 || args.heads > 64) {
        throw std::invalid_argument("sparse prefill supports 1 to 64 heads");
    }
    if (args.rope_dim < 0 || (args.rope_dim & 1) != 0 || args.rope_dim > args.head_dim) {
        throw std::invalid_argument("sparse prefill rope_dim is invalid");
    }
    const SparseMap map = make_map(args);
    if (args.n <= 0 || map.slots <= 0) { return; }
    if (args.workspace == nullptr) { throw std::invalid_argument("sparse prefill workspace is null"); }
    auto* scores = static_cast<float*>(args.workspace);
    if (args.head_dim == 512) {
        launch_kernels<512>(map, args, scores, stream);
    } else {
        launch_kernels<128>(map, args, scores, stream);
    }
}

} // namespace ninfer::models::deepseek_v41::kernels
