#include "models/deepseek_v41/kernels/attention/attention.h"

#include "core/device.h"
#include "models/deepseek_v41/kernels/attention/detail/mma_tile.cuh"
#include "models/deepseek_v41/kernels/attention/detail/numerics.cuh"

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

struct Scratch {
    float* scores     = nullptr;
    float* split_max  = nullptr;
    float* partial    = nullptr;
    float* partial_den = nullptr;
};

struct Launch {
    SparseMap map;
    const __nv_bfloat16* q = nullptr;
    __nv_bfloat16* out     = nullptr;
    const float* sink      = nullptr;
    const float* rope      = nullptr;
    float scale            = 0.f;
    int n = 0, heads = 0, rope_dim = 0, query_pos = 0, rope_q = 0;
    int qk_tiles = 0, pv_tiles = 0, dim_tiles = 0;
    int* barrier = nullptr;
    int goal     = 0;
    Scratch ws;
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
        if (pos >= map.start) {
            return map.chunk + static_cast<long long>(pos - map.start) * dim;
        }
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

__device__ int query_position(const Launch& p, int query) {
    const int origin = p.query_pos >= 0 ? p.query_pos : p.map.start;
    return origin + query;
}

template <int D, int Rows>
__device__ void stage_q_rope(const __nv_bfloat16* q, int heads, int query, int head0, int valid,
                             int rope_dim, const float* freq, __nv_bfloat16* tile, int tid) {
    const int tail    = D - rope_dim;
    const int threads = static_cast<int>(blockDim.x);
    const int vecs    = Rows * (D / 8);
    for (int i = tid; i < vecs; i += threads) {
        const int row = i / (D / 8);
        const int d   = (i - row * (D / 8)) * 8;
        __nv_bfloat16 packed[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) { packed[k] = detail::to_bf(0.f); }
        if (q != nullptr && row < valid) {
            const int4 got = ninfer::ops::load_vec<int4>(
                q + (static_cast<long long>(query) * heads + (head0 + row)) * D + d);
            const unsigned w[4] = {static_cast<unsigned>(got.x), static_cast<unsigned>(got.y),
                                   static_cast<unsigned>(got.z), static_cast<unsigned>(got.w)};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                packed[k * 2] =
                    __ushort_as_bfloat16(static_cast<unsigned short>(w[k] & 0xffffu));
                packed[k * 2 + 1] =
                    __ushort_as_bfloat16(static_cast<unsigned short>(w[k] >> 16));
            }
            if (freq != nullptr && d + 8 > tail) {
#pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    const int elem = d + 2 * pair;
                    if (elem < tail) { continue; }
                    const int local = (elem - tail) >> 1;
                    float y0, y1;
                    detail::rope_pair(detail::to_f(packed[2 * pair]),
                                      detail::to_f(packed[2 * pair + 1]), freq[2 * local],
                                      freq[2 * local + 1], false, y0, y1);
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

template <int D>
__global__ void __launch_bounds__(128, 1) prefill_kernel(Launch p) {
    constexpr int kHeads = 64;
    constexpr int kSlots = 32;
    constexpr int kK     = 64;
    constexpr int kDim   = 64;
    extern __shared__ __align__(16) char raw[];
    auto* query_tile = reinterpret_cast<__nv_bfloat16*>(raw);
    auto* key_tile   = query_tile + kHeads * D;
    const int query  = static_cast<int>(blockIdx.x);
    if (query >= p.n) { return; }
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pos  = query_position(p, query);
    const float* freq =
        (p.rope_q && p.rope != nullptr) ? p.rope + static_cast<long long>(pos) * p.rope_dim : nullptr;
    stage_q_rope<D, kHeads>(p.q, p.heads, query, 0, p.heads, p.rope_dim, freq, query_tile, tid);

    __shared__ const __nv_bfloat16* pre_rows[kSlots];
    __shared__ unsigned char pre_live[kSlots];
    __shared__ const __nv_bfloat16* pre_wide[kK];
    const int qk_tiles = (p.map.slots + kSlots - 1) / kSlots;
    for (int tile = 0; tile < qk_tiles; ++tile) {
        const int slot0 = tile * kSlots;
        if (tid < kSlots) {
            const int slot    = slot0 + tid;
            const __nv_bfloat16* src =
                slot < p.map.slots ? slot_row(p.map, query, slot, D) : nullptr;
            pre_rows[tid] = src;
            pre_live[tid] = src != nullptr ? 1 : 0;
        }
        __syncthreads();
        detail::gather_async<D>(key_tile, kSlots, pre_rows, tid, static_cast<int>(blockDim.x));
        ninfer::ops::cp_commit();
        ninfer::ops::cp_wait<0>();
        __syncthreads();
        float frag[4][4] = {};
        detail::mma_a_bt<D, 4>(query_tile, key_tile, warp, lane, frag);
        int row0, row1, col0;
        detail::fragment_rows(warp, lane, row0, row1, col0);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int col = nt * 8 + col0;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int slot = slot0 + col + c;
                if (slot >= p.map.slots) { continue; }
                const bool live     = pre_live[col + c] != 0;
                const int hs[2]     = {row0, row1};
                const float dots[2] = {frag[nt][c], frag[nt][2 + c]};
                auto* staged      = reinterpret_cast<float*>(key_tile);
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int head = hs[r];
                    if (head >= kHeads) { continue; }
                    const float value = live ? dots[r] * p.scale : detail::neg_inf();
                    staged[head * kSlots + (slot - slot0)] = value;
                }
            }
        }
        __syncthreads();
        for (int i = tid; i < kHeads * kSlots; i += static_cast<int>(blockDim.x)) {
            const int head  = i / kSlots;
            const int local = i - head * kSlots;
            const int slot  = slot0 + local;
            if (head < p.heads && slot < p.map.slots) {
                p.ws.scores[(static_cast<long long>(query) * p.heads + head) * p.map.slots + slot] =
                    reinterpret_cast<float*>(key_tile)[i];
            }
        }
        __syncthreads();
    }

    __shared__ float smax[kHeads];
    __shared__ float sden[kHeads];
    for (int h = warp; h < p.heads && h < kHeads; h += 4) {
        const float* row = p.ws.scores + (static_cast<long long>(query) * p.heads + h) * p.map.slots;
        float m          = -1.0e30f;
        for (int s = lane; s < p.map.slots; s += 32) { m = fmaxf(m, row[s]); }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) { m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off)); }
        float den = lane == 0 ? expf(p.sink[h] - m) : 0.f;
        for (int s = lane; s < p.map.slots; s += 32) {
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

    auto* prob = query_tile;
    auto* vals = prob + kHeads * kK;
    for (int d0 = 0; d0 < D; d0 += kDim) {
        float frag[8][4] = {};
        for (int s0 = 0; s0 < p.map.slots; s0 += kK) {
            if (tid < kK) {
                const int slot = s0 + tid;
                pre_wide[tid]  = slot < p.map.slots ? slot_row(p.map, query, slot, D) : nullptr;
            }
            __syncthreads();
            for (int i = tid; i < kHeads * kK; i += static_cast<int>(blockDim.x)) {
                const int row  = i / kK;
                const int col  = i - row * kK;
                const int slot = s0 + col;
                float pexact   = 0.f;
                if (row < p.heads && slot < p.map.slots) {
                    const float v = p.ws.scores[(static_cast<long long>(query) * p.heads + row) *
                                                    p.map.slots +
                                                slot];
                    if (v > -1.0e20f) { pexact = expf(v - smax[row]); }
                }
                prob[row * kK + detail::swizzle(row, col)] = detail::to_bf(pexact);
            }
            detail::stage_columns<kDim>(vals, key_tile, kK, pre_wide, d0, tid,
                                        static_cast<int>(blockDim.x));
            detail::mma_a_bt<kK, 8>(prob, vals, warp, lane, frag);
            __syncthreads();
        }
        int row0, row1, col0;
        detail::fragment_rows(warp, lane, row0, row1, col0);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int d = d0 + nt * 8 + col0;
            if (d >= D) { continue; }
            const int hs[2]     = {row0, row1};
            const float a[2][2] = {{frag[nt][0], frag[nt][1]}, {frag[nt][2], frag[nt][3]}};
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int head = hs[r];
                if (head >= p.heads) { continue; }
                const float den = sden[head];
                const bool ok   = den > 0.f && isfinite(den);
                __nv_bfloat16* dst =
                    p.out + (static_cast<long long>(query) * p.heads + head) * D + d;
                dst[0] = detail::to_bf(ok ? a[r][0] / den : 0.f);
                if (d + 1 < D) { dst[1] = detail::to_bf(ok ? a[r][1] / den : 0.f); }
            }
        }
        __syncthreads();
    }
    if (p.rope != nullptr && p.rope_dim > 0) {
        for (int h = warp; h < p.heads; h += 4) {
            detail::rope_tail(p.out + (static_cast<long long>(query) * p.heads + h) * D, D, p.rope_dim,
                              pos, p.rope, true, lane, 32);
        }
    }
}

__global__ void sparse_scalar_kernel(const __nv_bfloat16* __restrict__ q, float* __restrict__ scores,
                                     const float* __restrict__ sink, __nv_bfloat16* __restrict__ out,
                                     SparseMap map, int n, int heads, int dim, float scale,
                                     const float* rope, int rope_dim, int query_pos, int rope_q) {
    const int query = static_cast<int>(blockIdx.x);
    if (query >= n) { return; }
    const int origin = query_pos >= 0 ? query_pos : map.start;
    extern __shared__ __align__(16) char raw[];
    auto* rowbuf = reinterpret_cast<__nv_bfloat16*>(raw);
    for (int head = static_cast<int>(threadIdx.x); head < heads; head += static_cast<int>(blockDim.x)) {
        const __nv_bfloat16* src = q + (static_cast<long long>(query) * heads + head) * dim;
        for (int d = 0; d < dim; ++d) { rowbuf[head * dim + d] = src[d]; }
    }
    __syncthreads();
    if (rope_q && rope != nullptr && rope_dim > 0) {
        for (int head = 0; head < heads; ++head) {
            detail::rope_tail(rowbuf + head * dim, dim, rope_dim, origin + query, rope, false,
                              static_cast<int>(threadIdx.x), static_cast<int>(blockDim.x));
            __syncthreads();
        }
    }
    for (int head = static_cast<int>(threadIdx.x); head < heads; head += static_cast<int>(blockDim.x)) {
        const __nv_bfloat16* qv = rowbuf + head * dim;
        float* row = scores + (static_cast<long long>(query) * heads + head) * map.slots;
        float m    = -1.0e30f;
        for (int s = 0; s < map.slots; ++s) {
            const __nv_bfloat16* kv = slot_row(map, query, s, dim);
            float dot               = 0.f;
            if (kv != nullptr) {
                for (int d = 0; d < dim; ++d) {
                    dot = fmaf(detail::to_f(qv[d]), detail::to_f(kv[d]), dot);
                }
                dot *= scale;
            } else {
                dot = detail::neg_inf();
            }
            row[s] = dot;
            m      = fmaxf(m, dot);
        }
        m         = fmaxf(m, -1.0e30f);
        float den = expf(sink[head] - m);
        for (int s = 0; s < map.slots; ++s) {
            if (row[s] > -1.0e20f) { den += expf(row[s] - m); }
        }
        const bool ok = den > 0.f && isfinite(den);
        for (int d = 0; d < dim; ++d) {
            float acc = 0.f;
            for (int s = 0; s < map.slots; ++s) {
                if (!(row[s] > -1.0e20f)) { continue; }
                const float prob = detail::to_f(detail::to_bf(expf(row[s] - m)));
                const __nv_bfloat16* kv = slot_row(map, query, s, dim);
                acc = fmaf(prob, kv != nullptr ? detail::to_f(kv[d]) : 0.f, acc);
            }
            out[(static_cast<long long>(query) * heads + head) * dim + d] =
                detail::to_bf(ok ? acc / den : 0.f);
        }
    }
    __syncthreads();
    if (rope != nullptr && rope_dim > 0) {
        for (int head = 0; head < heads; ++head) {
            detail::rope_tail(out + (static_cast<long long>(query) * heads + head) * dim, dim, rope_dim,
                              origin + query, rope, true, static_cast<int>(threadIdx.x),
                              static_cast<int>(blockDim.x));
            __syncthreads();
        }
    }
}

std::size_t align256(std::size_t n) { return (n + 255u) & ~std::size_t{255}; }

Scratch bind_scratch(void* ws, int n, int heads, int slots, int dim, bool partials) {
    auto* base = static_cast<unsigned char*>(ws);
    Scratch s;
    std::size_t at = 0;
    s.scores       = reinterpret_cast<float*>(base + at);
    at             = align256(sizeof(float) * static_cast<std::size_t>(n) * heads * slots);
    s.split_max    = reinterpret_cast<float*>(base + at);
    at = align256(at + sizeof(float) * static_cast<std::size_t>(sparse_qk_tiles(slots)) * n * heads);
    if (partials) {
        s.partial = reinterpret_cast<float*>(base + at);
        at        = align256(at + sizeof(float) * static_cast<std::size_t>(sparse_pv_tiles(slots)) * n *
                                      heads * dim);
        s.partial_den = reinterpret_cast<float*>(base + at);
    }
    return s;
}

SparseMap make_map(const SparseAttnArgs& args, int& slots) {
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
    slots = map.slots;
    return map;
}

Launch make_launch(const SparseAttnArgs& args, const SparseMap& map, int slots) {
    Launch p;
    p.map       = map;
    p.q         = args.q;
    p.out       = args.out;
    p.sink      = args.sink;
    p.rope      = args.rope;
    p.scale     = args.softmax_scale;
    p.n         = args.n;
    p.heads     = args.heads;
    p.rope_dim  = args.rope_dim;
    p.query_pos = args.query_pos;
    p.rope_q    = args.rope_on_q ? 1 : 0;
    p.qk_tiles  = (slots + 31) / 32;
    p.pv_tiles  = sparse_pv_tiles(slots);
    p.dim_tiles = args.head_dim / 64;
    p.ws        = bind_scratch(args.workspace, args.n, args.heads, slots, args.head_dim, args.n <= 16);
    return p;
}

// One kernel for n <= 16. Each CTA owns one (query, 16-head group, 64-slot tile):
// fp32 dots, bf16 probabilities at that tile's max, fp32 P*V. A single tile is the
// whole sequence, so it writes the output itself (sink inside the denominator).
// Several tiles rescale and add in the last CTA of the group. That CTA is the last
// to finish; it does not wait, and no other CTA resumes. No grid sync.

template <int D, int Threads>
__global__ void __launch_bounds__(Threads, 1) decode_tile_kernel(Launch p) {
    constexpr int kHeads = 16;
    constexpr int kSlots = 32;
    constexpr int kWide  = 64;
    constexpr int kDim   = 64;
    constexpr int kHalf  = D < 256 ? D : 256;
    const int groups = (p.heads + kHeads - 1) / kHeads;
    const int tiles  = (p.map.slots + 63) / 64;
    const int span   = groups * tiles;
    const int job    = static_cast<int>(blockIdx.x);
    if (span <= 0 || job >= p.n * span) { return; }
    const int query = job / span;
    const int rest  = job - query * span;
    const int group = rest / tiles;
    const int tile  = rest - group * tiles;
    const int head0 = group * kHeads;
    const int valid = p.heads - head0 > kHeads ? kHeads : p.heads - head0;
    if (valid <= 0) { return; }
    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int nwarps = static_cast<int>(blockDim.x) >> 5;
    const int pos    = query_position(p, query);

    __shared__ float tile_scores[kHeads * 64];
    __shared__ float smax[kHeads];
    __shared__ float sden[kHeads];
    __shared__ const __nv_bfloat16* ptrs[64];
    __shared__ unsigned char live[64];
    __shared__ int ticket;
    extern __shared__ __align__(16) char raw[];
    auto* query_tile = reinterpret_cast<__nv_bfloat16*>(raw);
    auto* key0       = query_tile + kHeads * D;
    auto* key1       = key0 + kSlots * D;

    const int slot_begin = tile * 64;
    const int slot_end   = slot_begin + 64 < p.map.slots ? slot_begin + 64 : p.map.slots;
    const bool sole      = tiles == 1;
    if (tid < 64) {
        const int slot = slot_begin + tid;
        ptrs[tid]      = slot < p.map.slots ? slot_row(p.map, query, slot, D) : nullptr;
        live[tid]      = ptrs[tid] != nullptr ? 1 : 0;
    }
    __syncthreads();
    for (int i = tid; i < kHeads * 64; i += static_cast<int>(blockDim.x)) {
        tile_scores[i] = detail::neg_inf();
    }
    {
        const float* freq =
            (p.rope_q && p.rope != nullptr) ? p.rope + static_cast<long long>(pos) * p.rope_dim : nullptr;
        stage_q_rope<D, kHeads>(p.q, p.heads, query, head0, valid, p.rope_dim, freq, query_tile, tid);
        detail::gather_async<D>(key0, kSlots, ptrs, tid, static_cast<int>(blockDim.x));
        detail::gather_async<D>(key1, kSlots, ptrs + kSlots, tid, static_cast<int>(blockDim.x));
        ninfer::ops::cp_commit();
        ninfer::ops::cp_wait<0>();
        __syncthreads();
    if (warp < 2) {
        const int slot0 = slot_begin + warp * kSlots;
        if (slot0 < slot_end) {
            float frag[4][4] = {};
            detail::mma_a_bt<D, 4>(query_tile, warp == 0 ? key0 : key1, 0, lane, frag);
            int row0, row1, col0;
            detail::fragment_rows(0, lane, row0, row1, col0);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int col = nt * 8 + col0;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int local = col + c;
                    const int slot  = slot0 + local;
                    if (slot >= p.map.slots) { continue; }
                    const int hs[2]     = {row0, row1};
                    const float dots[2] = {frag[nt][c], frag[nt][2 + c]};
                    const int column    = warp * kSlots + local;
                    const bool on       = live[column] != 0;
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        if (hs[r] >= valid) { continue; }
                        tile_scores[hs[r] * 64 + column] =
                            on ? dots[r] * p.scale : detail::neg_inf();
                    }
                }
            }
        }
    }
        __syncthreads();
    }
    for (int h = warp; h < valid; h += nwarps) {
        float m = -1.0e30f;
        for (int s = lane; s < 64; s += 32) { m = fmaxf(m, tile_scores[h * 64 + s]); }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) { m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off)); }
        float den = (sole && lane == 0) ? expf(p.sink[head0 + h] - m) : 0.f;
        for (int s = lane; s < 64; s += 32) {
            const float v = tile_scores[h * 64 + s];
            if (v > -1.0e20f) { den += expf(v - m); }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) { den += __shfl_xor_sync(0xffffffffu, den, off); }
        if (lane == 0) {
            smax[h] = fmaxf(m, -1.0e30f);
            sden[h] = den;
        }
    }
    if constexpr (D == 512) {
        // Eight warps own disjoint 64-wide slices of V and keep the accumulator
        // in registers. Nothing on V is reduced across warps.
        constexpr int kSlice = 64;
        auto* prob           = reinterpret_cast<__nv_bfloat16*>(raw);
        auto* vals           = prob + kHeads * kWide;
        auto* myvals         = vals + warp * (kSlice * kWide);
        const int dim0   = warp * kSlice;
        float mine[8][4] = {};
        for (int i = tid; i < kHeads * kWide; i += static_cast<int>(blockDim.x)) {
            const int row = i / kWide;
            const int col = i - row * kWide;
            float pexact  = 0.f;
            const int slot = slot_begin + col;
            if (row < valid && slot < slot_end && slot < p.map.slots) {
                const float v = tile_scores[row * 64 + col];
                if (v > -1.0e20f) { pexact = expf(v - smax[row]); }
            }
            prob[row * kWide + detail::swizzle(row, col)] = detail::to_bf(pexact);
        }
        __syncthreads();
#pragma unroll
        for (int v = lane; v < kWide * 8; v += 32) {
            const int slot = v >> 3;
            const int d8   = (v & 7) << 3;
            int4 got       = make_int4(0, 0, 0, 0);
            if (slot < 64 && ptrs[slot] != nullptr) {
                got = ninfer::ops::load_vec<int4>(ptrs[slot] + dim0 + d8);
            }
            const unsigned w[4] = {static_cast<unsigned>(got.x), static_cast<unsigned>(got.y),
                                   static_cast<unsigned>(got.z), static_cast<unsigned>(got.w)};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int ld           = d8 + 2 * k;
                const __nv_bfloat16 lo = __ushort_as_bfloat16(static_cast<unsigned short>(w[k] & 0xffffu));
                const __nv_bfloat16 hi = __ushort_as_bfloat16(static_cast<unsigned short>(w[k] >> 16));
                myvals[ld * kWide + detail::swizzle(ld, slot)]           = lo;
                myvals[(ld + 1) * kWide + detail::swizzle(ld + 1, slot)] = hi;
            }
        }
        __syncwarp();
        detail::mma_a_bt<kWide, 8>(prob, myvals, 0, lane, mine);
        __syncthreads();
        auto* acc = reinterpret_cast<float*>(raw);
        int row0, row1, col0;
        detail::fragment_rows(0, lane, row0, row1, col0);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int d         = dim0 + nt * 8 + col0;
            const int hs[2]     = {row0, row1};
            const float a[2][2] = {{mine[nt][0], mine[nt][1]}, {mine[nt][2], mine[nt][3]}};
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                if (hs[r] >= valid) { continue; }
                acc[hs[r] * D + d]     = a[r][0];
                acc[hs[r] * D + d + 1] = a[r][1];
            }
        }
        __syncthreads();
        for (int i = tid; i < valid * D; i += static_cast<int>(blockDim.x)) {
            const int h = i / D;
            const int d = i - h * D;
            if (sole) {
                const float den = sden[h];
                const bool ok   = den > 0.f && isfinite(den);
                p.out[(static_cast<long long>(query) * p.heads + head0 + h) * D + d] =
                    detail::to_bf(ok ? acc[h * D + d] / den : 0.f);
            } else {
                p.ws.partial[(((static_cast<long long>(tile) * p.n + query) * p.heads + head0 + h) * D) + d] =
                    acc[h * D + d];
            }
        }
    } else {
        auto* acc = reinterpret_cast<float*>(raw);
        for (int i = tid; i < kHeads * D; i += static_cast<int>(blockDim.x)) { acc[i] = 0.f; }
        __syncthreads();
        auto* vrow = reinterpret_cast<__nv_bfloat16*>(acc + kHeads * D);
        auto* prob = vrow + kSlots * D;
        auto* vals = prob + kHeads * kWide;
#pragma unroll 1
        for (int slot0 = slot_begin; slot0 < slot_end; slot0 += kSlots) {
            const int column0 = slot0 - slot_begin;
            if (tid < kSlots) { ptrs[tid] = ptrs[column0 + tid]; }
            __syncthreads();
            const int vecs = kSlots * (D / 8);
            for (int i = tid; i < vecs; i += static_cast<int>(blockDim.x)) {
                const int col      = i / (D / 8);
                const int d        = (i - col * (D / 8)) * 8;
                __nv_bfloat16* dst = vrow + static_cast<long long>(col) * D + d;
                if (ptrs[col] != nullptr) {
                    ninfer::ops::cp_async<16, ninfer::ops::Cache::cg>(dst, ptrs[col] + d);
                } else {
                    ninfer::ops::store_vec(dst, make_int4(0, 0, 0, 0));
                }
            }
            ninfer::ops::cp_commit();
            ninfer::ops::cp_wait<0>();
            __syncthreads();
            for (int i = tid; i < kHeads * kWide; i += static_cast<int>(blockDim.x)) {
                const int row  = i / kWide;
                const int col  = i - row * kWide;
                float pexact   = 0.f;
                const int slot = slot0 + col;
                if (col < kSlots && row < valid && slot < p.map.slots) {
                    const float v = tile_scores[row * 64 + column0 + col];
                    if (v > -1.0e20f) { pexact = expf(v - smax[row]); }
                }
                prob[row * kWide + detail::swizzle(row, col)] = detail::to_bf(pexact);
            }
#pragma unroll
            for (int sub = 0; sub < D; sub += kDim) {
                for (int i = tid; i < kDim * kWide; i += static_cast<int>(blockDim.x)) {
                    const int row       = i / kWide;
                    const int col       = i - row * kWide;
                    __nv_bfloat16 value = detail::to_bf(0.f);
                    if (col < kSlots) { value = vrow[static_cast<long long>(col) * D + sub + row]; }
                    vals[row * kWide + detail::swizzle(row, col)] = value;
                }
                __syncthreads();
                if (warp == 0) {
                    float frag[8][4] = {};
                    detail::mma_a_bt<kWide, 8>(prob, vals, 0, lane, frag);
                    int row0, row1, col0;
                    detail::fragment_rows(0, lane, row0, row1, col0);
#pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        const int d = sub + nt * 8 + col0;
                        if (d >= D) { continue; }
                        const int hs[2]     = {row0, row1};
                        const float a[2][2] = {{frag[nt][0], frag[nt][1]}, {frag[nt][2], frag[nt][3]}};
#pragma unroll
                        for (int r = 0; r < 2; ++r) {
                            if (hs[r] >= valid) { continue; }
                            acc[hs[r] * D + d] += a[r][0];
                            if (d + 1 < D) { acc[hs[r] * D + d + 1] += a[r][1]; }
                        }
                    }
                }
                __syncthreads();
            }
        }
        if (sole) {
            for (int i = tid; i < valid * D; i += static_cast<int>(blockDim.x)) {
                const int h     = i / D;
                const int d     = i - h * D;
                const float den = sden[h];
                const bool ok   = den > 0.f && isfinite(den);
                p.out[(static_cast<long long>(query) * p.heads + head0 + h) * D + d] =
                    detail::to_bf(ok ? acc[h * D + d] / den : 0.f);
            }
        } else {
            for (int i = tid; i < valid * D; i += static_cast<int>(blockDim.x)) {
                const int h = i / D;
                const int d = i - h * D;
                p.ws.partial[(((static_cast<long long>(tile) * p.n + query) * p.heads + head0 + h) * D) + d] =
                    acc[h * D + d];
            }
        }
    }
    __syncthreads();
    if (sole) {
        if (p.rope != nullptr && p.rope_dim > 0) {
            for (int h = warp; h < valid; h += nwarps) {
                detail::rope_tail(p.out + (static_cast<long long>(query) * p.heads + head0 + h) * D, D,
                                  p.rope_dim, pos, p.rope, true, lane, 32);
            }
        }
        return;
    }
    if (lane == 0) {
        for (int h = warp; h < valid; h += nwarps) {
            const int index = (tile * p.n + query) * p.heads + head0 + h;
            p.ws.partial_den[index] = smax[h];
            p.ws.split_max[index]   = sden[h];
        }
    }
    __syncthreads();
    __threadfence();
    if (tid == 0) {
        auto* ctr = reinterpret_cast<int*>(p.ws.split_max + static_cast<long long>(tiles) * p.n * p.heads);
        ticket    = atomicAdd(ctr + query * groups + group, 1);
    }
    __syncthreads();
    if (ticket != tiles - 1) { return; }

    __shared__ float gmax[kHeads];
    __shared__ float gden[kHeads];
    if (lane == 0) {
        for (int h = warp; h < valid; h += nwarps) {
            float m = -1.0e30f;
            for (int t = 0; t < tiles; ++t) {
                m = fmaxf(m, p.ws.partial_den[(t * p.n + query) * p.heads + head0 + h]);
            }
            float den = expf(p.sink[head0 + h] - m);
            for (int t = 0; t < tiles; ++t) {
                const int index = (t * p.n + query) * p.heads + head0 + h;
                den += p.ws.split_max[index] * expf(p.ws.partial_den[index] - m);
            }
            gmax[h] = m;
            gden[h] = den;
        }
    }
    __syncthreads();
    if (tiles <= 16) {
        auto* scale = reinterpret_cast<float*>(raw);
        for (int i = tid; i < valid * tiles; i += static_cast<int>(blockDim.x)) {
            const int h     = i / tiles;
            const int t     = i - h * tiles;
            const int index = (t * p.n + query) * p.heads + head0 + h;
            scale[h * 16 + t] = expf(p.ws.partial_den[index] - gmax[h]);
        }
        __syncthreads();
        const int vecs = valid * (D / 4);
        for (int i = tid; i < vecs; i += static_cast<int>(blockDim.x)) {
            const int elem = i << 2;
            const int h    = elem / D;
            const int d    = elem - h * D;
            float4 sum     = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
            for (int t = 0; t < tiles; ++t) {
                const int index = (t * p.n + query) * p.heads + head0 + h;
                const float4 got = ninfer::ops::load_vec<float4>(
                    p.ws.partial + (static_cast<long long>(index) * D + d));
                const float w = scale[h * 16 + t];
                sum.x += got.x * w;
                sum.y += got.y * w;
                sum.z += got.z * w;
                sum.w += got.w * w;
            }
            const float den = gden[h];
            const bool ok   = den > 0.f && isfinite(den);
            const float packed[4] = {sum.x, sum.y, sum.z, sum.w};
            auto* dst = p.out + (static_cast<long long>(query) * p.heads + head0 + h) * D + d;
#pragma unroll
            for (int k = 0; k < 4; ++k) { dst[k] = detail::to_bf(ok ? packed[k] / den : 0.f); }
        }
    } else {
        for (int pass = 0; pass < D; pass += kHalf) {
            for (int i = tid; i < valid * kHalf; i += static_cast<int>(blockDim.x)) {
                const int h = i / kHalf;
                const int d = i - h * kHalf;
                float sum   = 0.f;
                for (int t = 0; t < tiles; ++t) {
                    const int index = (t * p.n + query) * p.heads + head0 + h;
                    const float rescale = expf(p.ws.partial_den[index] - gmax[h]);
                    sum += p.ws.partial[(((static_cast<long long>(t) * p.n + query) * p.heads + head0 + h) * D) +
                                        pass + d] *
                           rescale;
                }
                const float den = gden[h];
                const bool ok   = den > 0.f && isfinite(den);
                p.out[(static_cast<long long>(query) * p.heads + head0 + h) * D + pass + d] =
                    detail::to_bf(ok ? sum / den : 0.f);
            }
        }
    }
    if (p.rope != nullptr && p.rope_dim > 0) {
        for (int h = warp; h < valid; h += nwarps) {
            detail::rope_tail(p.out + (static_cast<long long>(query) * p.heads + head0 + h) * D, D,
                              p.rope_dim, pos, p.rope, true, lane, 32);
        }
    }
}

template <int D>
void launch_decode(const Launch& p, cudaStream_t stream) {
    constexpr int kQk   = (16 + 64) * D * static_cast<int>(sizeof(__nv_bfloat16));
    constexpr int kPv   = 16 * D * static_cast<int>(sizeof(float)) +
                        32 * D * static_cast<int>(sizeof(__nv_bfloat16)) +
                        (16 * 64 + 64 * 64) * static_cast<int>(sizeof(__nv_bfloat16));
    constexpr int smem = kQk > kPv ? kQk : kPv;
    const int groups = (p.heads + 15) / 16;
    const int tiles  = (p.map.slots + 63) / 64;
    if (tiles > 1) {
        const int tail = sparse_qk_tiles(p.map.slots) * p.n * p.heads;
        const int used = tiles * p.n * p.heads + p.n * groups;
        if (used > tail) { throw std::invalid_argument("decode split counters do not fit"); }
        auto* ctr = reinterpret_cast<int*>(p.ws.split_max + static_cast<long long>(tiles) * p.n * p.heads);
        CUDA_CHECK(cudaMemsetAsync(ctr, 0, static_cast<std::size_t>(p.n) * groups * sizeof(int), stream));
    }
    if (tiles > 0) {
        if constexpr (D == 512) {
            auto* kernel = decode_tile_kernel<512, 256>;
            CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
            kernel<<<p.n * groups * tiles, 256, smem, stream>>>(p);
        } else {
            auto* kernel = decode_tile_kernel<D, 128>;
            CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
            kernel<<<p.n * groups * tiles, 128, smem, stream>>>(p);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}


template <int D>
__global__ void __launch_bounds__(128, 1) prefill_half_kernel(Launch p) {
    constexpr int kHeads = 32;
    constexpr int kSlots = 32;
    constexpr int kWide  = 64;
    constexpr int kDim   = 64;
    constexpr int kHalf  = D < 256 ? D : 256;
    extern __shared__ __align__(16) char raw[];
    auto* query_tile = reinterpret_cast<__nv_bfloat16*>(raw);
    auto* buf0       = query_tile + kHeads * D;
    auto* buf1       = buf0 + kSlots * D;
    const int query  = static_cast<int>(blockIdx.x);
    const int half   = static_cast<int>(blockIdx.y);
    if (query >= p.n) { return; }
    const int head0 = half * kHeads;
    const int valid = p.heads - head0 > kHeads ? kHeads : p.heads - head0;
    if (valid <= 0) { return; }
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pos  = query_position(p, query);
    const float* freq =
        (p.rope_q && p.rope != nullptr) ? p.rope + static_cast<long long>(pos) * p.rope_dim : nullptr;
    stage_q_rope<D, kHeads>(p.q, p.heads, query, head0, valid, p.rope_dim, freq, query_tile, tid);

    __shared__ const __nv_bfloat16* ptrs[kSlots];
    __shared__ unsigned char live_s[2][kSlots];
    __nv_bfloat16* bufs[2] = {buf0, buf1};
    const int tiles = (p.map.slots + kSlots - 1) / kSlots;
    for (int tile = 0; tile < tiles; ++tile) {
        const int phase = 0;
        const int slot0 = tile * kSlots;
        if (tid < kSlots) {
            const int slot = slot0 + tid;
            const __nv_bfloat16* src = slot < p.map.slots ? slot_row(p.map, query, slot, D) : nullptr;
            ptrs[tid]      = src;
            live_s[0][tid] = src != nullptr ? 1 : 0;
        }
        __syncthreads();
        detail::gather_async<D>(bufs[0], kSlots, ptrs, tid, static_cast<int>(blockDim.x));
        ninfer::ops::cp_commit();
        ninfer::ops::cp_wait<0>();
        __syncthreads();
        auto* key = bufs[phase];
        if (warp < 2) {
            float frag[4][4] = {};
            detail::mma_a_bt<D, 4>(query_tile, key, warp, lane, frag);
            int row0, row1, col0;
            detail::fragment_rows(warp, lane, row0, row1, col0);
            auto* staged = reinterpret_cast<float*>(key);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int col = nt * 8 + col0;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int local = col + c;
                    const int slot  = slot0 + local;
                    if (slot >= p.map.slots) { continue; }
                    const bool on = live_s[phase][local] != 0;
                    const int hs[2] = {row0, row1};
                    const float dots[2] = {frag[nt][c], frag[nt][2 + c]};
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        if (hs[r] >= kHeads) { continue; }
                        staged[hs[r] * kSlots + local] = on ? dots[r] * p.scale : detail::neg_inf();
                    }
                }
            }
        }
        __syncthreads();
        for (int i = tid; i < kHeads * kSlots; i += static_cast<int>(blockDim.x)) {
            const int local_h = i / kSlots;
            const int local   = i - local_h * kSlots;
            const int slot    = slot0 + local;
            if (local_h < valid && slot < p.map.slots) {
                p.ws.scores[(static_cast<long long>(query) * p.heads + head0 + local_h) * p.map.slots +
                            slot] = reinterpret_cast<float*>(key)[i];
            }
        }
        __syncthreads();
    }

    __shared__ float smax[kHeads];
    __shared__ float sden[kHeads];
    for (int h = warp; h < valid; h += 4) {
        const float* row =
            p.ws.scores + (static_cast<long long>(query) * p.heads + head0 + h) * p.map.slots;
        float m = -1.0e30f;
        for (int s = lane; s < p.map.slots; s += 32) { m = fmaxf(m, row[s]); }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) { m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off)); }
        float den = lane == 0 ? expf(p.sink[head0 + h] - m) : 0.f;
        for (int s = lane; s < p.map.slots; s += 32) {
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

    auto* acc  = reinterpret_cast<float*>(raw);
    auto* vrow = reinterpret_cast<__nv_bfloat16*>(acc + kHeads * kHalf);
    auto* prob = vrow + kSlots * D;
    auto* vals = prob + kHeads * kWide;
    const int pv_tiles = (p.map.slots + kSlots - 1) / kSlots;
    for (int pass = 0; pass < D; pass += kHalf) {
        for (int i = tid; i < kHeads * kHalf; i += static_cast<int>(blockDim.x)) { acc[i] = 0.f; }
        __syncthreads();
        for (int tile = 0; tile < pv_tiles; ++tile) {
            const int slot0 = tile * kSlots;
            if (tid < kSlots) {
                const int slot = slot0 + tid;
                ptrs[tid] = slot < p.map.slots ? slot_row(p.map, query, slot, D) : nullptr;
            }
            __syncthreads();
            const int vecs = kSlots * (D / 8);
            for (int i = tid; i < vecs; i += static_cast<int>(blockDim.x)) {
                const int col = i / (D / 8);
                const int d   = (i - col * (D / 8)) * 8;
                __nv_bfloat16* dst = vrow + static_cast<long long>(col) * D + d;
                if (ptrs[col] != nullptr) {
                    ninfer::ops::cp_async<16, ninfer::ops::Cache::cg>(dst, ptrs[col] + d);
                } else {
                    ninfer::ops::store_vec(dst, make_int4(0, 0, 0, 0));
                }
            }
            ninfer::ops::cp_commit();
            ninfer::ops::cp_wait<0>();
            __syncthreads();
            for (int i = tid; i < kHeads * kWide; i += static_cast<int>(blockDim.x)) {
                const int row = i / kWide;
                const int col = i - row * kWide;
                float pexact  = 0.f;
                const int slot = slot0 + col;
                if (col < kSlots && row < valid && slot < p.map.slots) {
                    const float v = p.ws.scores[(static_cast<long long>(query) * p.heads + head0 + row) *
                                                    p.map.slots +
                                                slot];
                    if (v > -1.0e20f) { pexact = expf(v - smax[row]); }
                }
                prob[row * kWide + detail::swizzle(row, col)] = detail::to_bf(pexact);
            }
            for (int sub = 0; sub < kHalf; sub += kDim) {
                for (int i = tid; i < kDim * kWide; i += static_cast<int>(blockDim.x)) {
                    const int row = i / kWide;
                    const int col = i - row * kWide;
                    __nv_bfloat16 value = detail::to_bf(0.f);
                    if (col < kSlots) { value = vrow[static_cast<long long>(col) * D + pass + sub + row]; }
                    vals[row * kWide + detail::swizzle(row, col)] = value;
                }
                __syncthreads();
                if (warp < 2) {
                    float frag[8][4] = {};
                    detail::mma_a_bt<kWide, 8>(prob, vals, warp, lane, frag);
                    int row0, row1, col0;
                    detail::fragment_rows(warp, lane, row0, row1, col0);
#pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        const int d = sub + nt * 8 + col0;
                        if (d >= kHalf) { continue; }
                        const int hs[2] = {row0, row1};
                        const float a[2][2] = {{frag[nt][0], frag[nt][1]}, {frag[nt][2], frag[nt][3]}};
#pragma unroll
                        for (int r = 0; r < 2; ++r) {
                            if (hs[r] >= valid) { continue; }
                            acc[hs[r] * kHalf + d] += a[r][0];
                            if (d + 1 < kHalf) { acc[hs[r] * kHalf + d + 1] += a[r][1]; }
                        }
                    }
                }
                __syncthreads();
            }
        }
        for (int i = tid; i < valid * kHalf; i += static_cast<int>(blockDim.x)) {
            const int h = i / kHalf;
            const int d = i - h * kHalf;
            const float den = sden[h];
            const bool ok   = den > 0.f && isfinite(den);
            p.out[(static_cast<long long>(query) * p.heads + head0 + h) * D + pass + d] =
                detail::to_bf(ok ? acc[h * kHalf + d] / den : 0.f);
        }
        __syncthreads();
    }
    if (p.rope != nullptr && p.rope_dim > 0) {
        for (int h = warp; h < valid; h += 4) {
            detail::rope_tail(p.out + (static_cast<long long>(query) * p.heads + head0 + h) * D, D,
                              p.rope_dim, pos, p.rope, true, lane, 32);
        }
    }
}

template <int D>
void launch_prefill(const Launch& p, cudaStream_t stream) {
    constexpr int kQk = (32 * D + 32 * D + 32 * D) * static_cast<int>(sizeof(__nv_bfloat16));
    constexpr int kHalf = D < 256 ? D : 256;
    constexpr int kPv = 32 * kHalf * static_cast<int>(sizeof(float)) + 32 * D * static_cast<int>(sizeof(__nv_bfloat16)) +
                        (32 * 64 + 64 * 64) * static_cast<int>(sizeof(__nv_bfloat16));
    constexpr int kSmem = kQk > kPv ? kQk : kPv;
    auto* kernel        = prefill_half_kernel<D>;
    CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    kernel<<<dim3(p.n, 2), 128, kSmem, stream>>>(p);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void launch_sparse_prefill(const SparseAttnArgs& args, cudaStream_t stream);

void sparse_attention(const SparseAttnArgs& args, cudaStream_t stream) {
    if (args.n <= 0 || args.heads <= 0 || args.head_dim <= 0) { return; }
    int slots = 0;
    const SparseMap map = make_map(args, slots);
    if (slots <= 0) {
        CUDA_CHECK(cudaMemsetAsync(args.out, 0,
                                   static_cast<std::size_t>(args.n) * args.heads * args.head_dim *
                                       sizeof(__nv_bfloat16),
                                   stream));
        return;
    }
    if (args.heads > 64) { throw std::invalid_argument("sparse attention supports at most 64 heads"); }
    const bool partials = args.n <= 16 && (args.head_dim == 128 || args.head_dim == 512);
    const std::size_t need =
        sparse_workspace_bytes(args.n, args.heads, slots, partials ? args.head_dim : 0);
    if (args.workspace == nullptr || args.workspace_bytes < need) {
        throw std::invalid_argument("sparse attention workspace is short");
    }
    if (args.head_dim != 128 && args.head_dim != 512) {
        if (args.n <= 16) {
            throw std::invalid_argument("sparse attention n<=16 supports head_dim 128 or 512");
        }
        const int smem = args.heads * args.head_dim * static_cast<int>(sizeof(__nv_bfloat16));
        sparse_scalar_kernel<<<args.n, 128, smem, stream>>>(
            args.q, static_cast<float*>(args.workspace), args.sink, args.out, map, args.n, args.heads,
            args.head_dim, args.softmax_scale, args.rope, args.rope_dim, args.query_pos,
            args.rope_on_q ? 1 : 0);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (partials) {
        const Launch launch = make_launch(args, map, slots);
        if (args.head_dim == 512) {
            launch_decode<512>(launch, stream);
        } else {
            launch_decode<128>(launch, stream);
        }
        return;
    }
    launch_sparse_prefill(args, stream);
}

} // namespace ninfer::models::deepseek_v41::kernels
