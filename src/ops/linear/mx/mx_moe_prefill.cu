#include "ops/linear/mx/mx_moe_prefill.cuh"

#include "core/device.h"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/linear/mx/mx_codec.cuh"
#include "ops/linear/mx/mx_ops.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::mx {
namespace {

constexpr int kBK      = 128;
constexpr int kBN      = 128;
constexpr int kAStages = 3;
constexpr int kMask    = (kBK >> 4) - 1;

struct Tile {
    int slot;
    int m0;
    int n0;
    int pad;
};

struct PrefillLayout {
    std::size_t bytes = 0;
    std::size_t slot_counts = 0, slot_offsets = 0, slot_cursor = 0, slot_order = 0;
    std::size_t tok_counts = 0, tok_offsets = 0, tok_cursor = 0, tok_order = 0;
    std::size_t q = 0, s = 0, gate = 0, h = 0, qh = 0, sh = 0, down = 0;
    std::size_t tiles128 = 0, tiles64 = 0, ntiles = 0;
    int cap = 1;
};

std::size_t align256(std::size_t value) { return (value + 255u) & ~std::size_t{255}; }

int sms_count() {
    static int sms = 0;
    if (sms > 0) return sms;
    int dev = 0;
    int got = 1;
    if (cudaGetDevice(&dev) != cudaSuccess) return 1;
    if (cudaDeviceGetAttribute(&got, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return 1;
    sms = got > 0 ? got : 1;
    return sms;
}

PrefillLayout make_layout(int tokens, int pairs, int slots) {
    PrefillLayout layout;
    tokens = std::max(tokens, 0);
    pairs  = std::max(pairs, 0);
    slots  = std::max(slots, 0);
    const std::size_t groups =
        static_cast<std::size_t>(pairs) + 2u * static_cast<std::size_t>(slots) + 1u;
    const std::size_t cap64 = groups * static_cast<std::size_t>(kExpertHidden / kBN);
    layout.cap = cap64 > 0x7fffffffu ? 0x7fffffff : static_cast<int>(cap64);

    std::size_t cursor = 0;
    auto place         = [&](std::size_t bytes, std::size_t& dest) {
        dest   = cursor;
        cursor = align256(cursor + bytes);
    };
    place(static_cast<std::size_t>(slots) * sizeof(int), layout.slot_counts);
    place(static_cast<std::size_t>(slots + 1) * sizeof(int), layout.slot_offsets);
    place(static_cast<std::size_t>(slots) * sizeof(int), layout.slot_cursor);
    place(static_cast<std::size_t>(pairs) * sizeof(int), layout.slot_order);
    place(static_cast<std::size_t>(tokens) * sizeof(int), layout.tok_counts);
    place(static_cast<std::size_t>(tokens + 1) * sizeof(int), layout.tok_offsets);
    place(static_cast<std::size_t>(tokens) * sizeof(int), layout.tok_cursor);
    place(static_cast<std::size_t>(pairs) * sizeof(int), layout.tok_order);
    place(static_cast<std::size_t>(tokens) * kExpertHidden, layout.q);
    place(static_cast<std::size_t>(tokens) * (kExpertHidden / 32), layout.s);
    place(static_cast<std::size_t>(pairs) * kExpertIntermediate * sizeof(__nv_bfloat16), layout.gate);
    place(static_cast<std::size_t>(pairs) * kExpertIntermediate * sizeof(__nv_bfloat16), layout.h);
    place(static_cast<std::size_t>(pairs) * kExpertIntermediate, layout.qh);
    place(static_cast<std::size_t>(pairs) * (kExpertIntermediate / 32), layout.sh);
    place(static_cast<std::size_t>(pairs) * kExpertHidden * sizeof(__nv_bfloat16), layout.down);
    place(static_cast<std::size_t>(layout.cap) * sizeof(Tile), layout.tiles128);
    place(static_cast<std::size_t>(layout.cap) * sizeof(Tile), layout.tiles64);
    place(2 * sizeof(int), layout.ntiles);
    layout.bytes = cursor;
    return layout;
}

__global__ void prefill_count(const int* __restrict__ key, int n, int* __restrict__ counts) {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < n) atomicAdd(counts + key[index], 1);
}

__global__ void prefill_scan(const int* __restrict__ counts, int* __restrict__ offsets, int n) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int sum = 0;
    for (int i = 0; i < n; ++i) {
        offsets[i] = sum;
        sum += counts[i];
    }
    offsets[n] = sum;
}

__global__ void prefill_stable(const int* __restrict__ key, int n, int* __restrict__ cursor,
                               int* __restrict__ order) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    for (int i = 0; i < n; ++i) {
        const int pos = cursor[key[i]]++;
        order[pos]    = i;
    }
}

__global__ void prefill_build(const int* __restrict__ offsets, int slots, int n, int bn, int cap,
                              Tile* __restrict__ wide, int* __restrict__ nwide,
                              Tile* __restrict__ narrow, int* __restrict__ nnarrow) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int wide_n   = 0;
    int narrow_n = 0;
    for (int slot = 0; slot < slots; ++slot) {
        const int count = offsets[slot + 1] - offsets[slot];
        int m0          = 0;
        for (; m0 + 128 <= count; m0 += 128) {
            for (int n0 = 0; n0 < n; n0 += bn) {
                if (wide_n < cap) wide[wide_n] = Tile{slot, m0, n0, 0};
                ++wide_n;
            }
        }
        for (; m0 < count; m0 += 64) {
            for (int n0 = 0; n0 < n; n0 += bn) {
                if (narrow_n < cap) narrow[narrow_n] = Tile{slot, m0, n0, 0};
                ++narrow_n;
            }
        }
    }
    *nwide   = wide_n;
    *nnarrow = narrow_n;
}

__global__ void prefill_combine(const int* __restrict__ offsets, const int* __restrict__ order,
                                const __nv_bfloat16* __restrict__ down, float* __restrict__ y,
                                int tokens, int hidden) {
    const int token = static_cast<int>(blockIdx.y);
    const int col   = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (token >= tokens || col >= hidden) return;
    const int begin = offsets[token];
    const int end   = offsets[token + 1];
    float sum       = y[static_cast<std::int64_t>(token) * hidden + col];
    for (int i = begin; i < end; ++i) {
        const int pair = order[i];
        sum += __bfloat162float(down[static_cast<std::int64_t>(pair) * hidden + col]);
    }
    y[static_cast<std::int64_t>(token) * hidden + col] = sum;
}

struct GroupArgs {
    const int* offsets;
    const int* order;
    const int* pair_token;
    const float* pair_route;
    const std::uint8_t* q;
    const std::uint8_t* s;
    const std::uint8_t* const* slabs;
    const std::uint8_t* const* slabs_b;
    const __nv_bfloat16* gate;
    __nv_bfloat16* out;
    const Tile* tiles;
    const int* ntiles;
    int n;
    int k;
};

__device__ __forceinline__ int swizzle_byte(int row, int logical) {
    const int segment = logical >> 4;
    const int within  = logical & 15;
    return ((segment ^ (row & kMask)) << 4) + within;
}

__device__ __forceinline__ unsigned expand_nibbles(unsigned packed) {
    const unsigned mags  = packed & 0x7777u;
    const unsigned b0    = packed & 0xffu;
    const unsigned b1    = (packed >> 8) & 0xffu;
    const unsigned signs = ((b0 & 0x08u) << 4) | ((b0 & 0x80u) << 8) | ((b1 & 0x08u) << 20) |
                           ((b1 & 0x80u) << 24);
    return __byte_perm(0x3c383000u, 0x4c484440u, mags) | signs;
}

__device__ __forceinline__ void expand16(uint4 in, uint4& lo, uint4& hi) {
    const unsigned word[4] = {in.x, in.y, in.z, in.w};
    unsigned out[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[2 * i]     = expand_nibbles(word[i] & 0xffffu);
        out[2 * i + 1] = expand_nibbles(word[i] >> 16);
    }
    lo = make_uint4(out[0], out[1], out[2], out[3]);
    hi = make_uint4(out[4], out[5], out[6], out[7]);
}

__device__ __forceinline__ float swiglu_term(unsigned packed, int half, float value, float route) {
    const unsigned short bits = static_cast<unsigned short>((packed >> (16 * half)) & 0xffffu);
    float g                   = __bfloat162float(__ushort_as_bfloat16(bits));
    float u                   = round_bf16(value);
    u                         = fminf(fmaxf(u, -10.f), 10.f);
    g                         = fminf(g, 10.f);
    return ninfer::ops::silu(g) * u * route;
}

__device__ __forceinline__ void scatter_scales(unsigned packed, std::uint8_t* dst, int stride, int index) {
#pragma unroll
    for (int step = 0; step < 4; ++step)
        dst[step * stride + index] = static_cast<std::uint8_t>(packed >> (8 * step));
}

__device__ __forceinline__ uint4 load_packed(const std::uint8_t* codes, int col, int k, int k0,
                                             int chunk) {
    const std::int64_t byte = static_cast<std::int64_t>(col) * (k >> 1) + (k0 >> 1) + chunk * 16;
    return ld_cs_v4(codes + byte);
}

__device__ __forceinline__ void st16(void* ptr, uint4 value) {
    *reinterpret_cast<uint4*>(ptr) = value;
}

__device__ __forceinline__ void store_expanded(std::uint8_t* stage, int row, int chunk, uint4 nibbles) {
    uint4 lo, hi;
    expand16(nibbles, lo, hi);
    const int base = chunk << 5;
    st16(stage + row * kBK + swizzle_byte(row, base), lo);
    st16(stage + row * kBK + swizzle_byte(row, base + 16), hi);
}

template <int BM, int Threads>
__device__ void load_a(int stage, int k_tile, int live, int k, const std::uint8_t* q, const int* qrow,
                       std::uint8_t* as) {
    constexpr int kChunks = kBK >> 4;
    const int tid         = static_cast<int>(threadIdx.x);
    const int k0          = k_tile * kBK;
    auto* a_stage         = as + stage * BM * kBK;
    for (int item = tid; item < BM * kChunks; item += Threads) {
        const int row     = item / kChunks;
        const int chunk   = item - row * kChunks;
        const int logical = chunk << 4;
        const bool valid  = row < live;
        const int src_row = valid ? qrow[row] : 0;
        const std::uint8_t* src =
            valid ? q + static_cast<std::int64_t>(src_row) * k + k0 + logical : q;
        ninfer::ops::cp_async_zfill<16, ninfer::ops::Cache::ca>(
            a_stage + row * kBK + swizzle_byte(row, logical), src, valid ? 16 : 0);
    }
    ninfer::ops::cp_commit();
}

template <int BM, int Threads>
__device__ void store_b(int k_tile, int n0, int n, int k, const std::uint8_t* codes, std::uint8_t* b_stage,
                        int use_packed, uint4 packed0, uint4 packed1) {
    const int tid = static_cast<int>(threadIdx.x);
    const int k0  = k_tile * kBK;
    int local     = 0;
    for (int item = tid; item < kBN * 4; item += Threads) {
        const int row   = item >> 2;
        const int chunk = item & 3;
        const int gcol  = n0 + row;
        uint4 nibbles   = make_uint4(0, 0, 0, 0);
        if (use_packed)
            nibbles = local == 0 ? packed0 : packed1;
        else if (gcol < n)
            nibbles = load_packed(codes, gcol, k, k0, chunk);
        if (gcol < n) store_expanded(b_stage, row, chunk, nibbles);
        ++local;
    }
}

template <int BM, int Threads>
__device__ void store_scales(int k_tile, int live, int n0, int n, int k, const int* qrow,
                             const std::uint8_t* a_scales, const std::uint8_t* b_scales,
                             std::uint8_t* a_sc, std::uint8_t* b_sc) {
    const int tid      = static_cast<int>(threadIdx.x);
    const int kb_count = k >> 5;
    for (int row = tid; row < BM; row += Threads) {
        unsigned packed_s = 0x7f7f7f7fu;
        if (row < live) {
            packed_s = *reinterpret_cast<const unsigned*>(
                a_scales + static_cast<std::int64_t>(qrow[row]) * kb_count + k_tile * 4);
        }
        scatter_scales(packed_s, a_sc, BM, row);
    }
    for (int col = tid; col < kBN; col += Threads) {
        const int global  = n0 + col;
        unsigned packed_s = 0x7f7f7f7fu;
        if (global < n) {
            packed_s = *reinterpret_cast<const unsigned*>(
                b_scales + static_cast<std::int64_t>(global) * kb_count + k_tile * 4);
        }
        scatter_scales(packed_s, b_sc, kBN, col);
    }
}

template <int BM>
__device__ void consume_stage(const std::uint8_t* a_stage, const std::uint8_t* b_stage,
                              const std::uint8_t* a_sc, const std::uint8_t* b_sc, int warp_m, int warp_n,
                              int lane, int live, int n0, int n, float (&acc)[1][8][4]) {
    constexpr int kWM = 16;
    constexpr int kWN = 64;
    constexpr int kNT = 8;
    const int a_matrix     = lane >> 3;
    const int a_row_offset = (lane & 7) + ((a_matrix & 1) << 3);
    const int a_col_byte   = (a_matrix >> 1) << 4;
    const int b_row_offset = lane & 7;
    const int b_col_byte   = ((lane >> 3) & 1) << 4;
    const int grp          = lane >> 2;
    const int tig          = lane & 3;

#pragma unroll
    for (int step = 0; step < 4; ++step) {
        unsigned a_frag[4];
        unsigned b_frag[kNT][2];
        const int a_row     = warp_m * kWM + a_row_offset;
        const int a_logical = step * 32 + a_col_byte;
        ninfer::ops::ldmatrix_x4(a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                                 ninfer::ops::smem_addr(a_stage + a_row * kBK +
                                                        swizzle_byte(a_row, a_logical)));
#pragma unroll
        for (int ni = 0; ni < kNT; ++ni) {
            const int row     = warp_n * kWN + ni * 8 + b_row_offset;
            const int logical = step * 32 + b_col_byte;
            ninfer::ops::ldmatrix_x2(b_frag[ni][0], b_frag[ni][1],
                                     ninfer::ops::smem_addr(b_stage + row * kBK +
                                                            swizzle_byte(row, logical)));
        }
#pragma unroll
        for (int ni = 0; ni < kNT; ++ni) {
            unsigned sfa = 0x7fu;
            unsigned sfb = 0x7fu;
            if (tig < 2) {
                const int local = tig == 0 ? grp : grp + 8;
                const int row   = warp_m * kWM + local;
                if (row < live) sfa = a_sc[step * BM + row];
            }
            if (tig == 0) {
                const int col = warp_n * kWN + ni * 8 + grp;
                if (n0 + col < n) sfb = b_sc[step * kBN + col];
            }
            ninfer::ops::mma_mxfp8_e4m3_scaled(acc[0][ni][0], acc[0][ni][1], acc[0][ni][2],
                                               acc[0][ni][3], a_frag[0], a_frag[1], a_frag[2],
                                               a_frag[3], b_frag[ni][0], b_frag[ni][1], sfa, 0, 0,
                                               sfb, 0, 0);
        }
    }
}

template <int BM, int Threads, int Phase, bool ByToken>
__global__ void __launch_bounds__(Threads, (Threads <= 256 ? 2 : 1))
    moe_grouped_kernel(GroupArgs args) {
    // 512 threads so each thread expands one FP4 chunk. M is 4 warps; only the first two N-warps own the 128 columns.
    constexpr int kWarpsM = (BM == 64 && Threads == 512) ? 4 : Threads / 64;
    constexpr int kWM     = 16;
    constexpr int kWN     = 64;
    constexpr int kNT     = 8;
    constexpr int kABytes = kAStages * BM * kBK;
    constexpr int kBBytes = kBN * kBK;
    constexpr int kSBytes = 4 * (BM + kBN);
    static_assert(kWarpsM * kWM == BM, "M tile is 16 rows per warp");
    static_assert(kABytes + kBBytes + kSBytes <= 99 * 1024, "smem cap");

    extern __shared__ __align__(16) char shared[];
    auto* as   = reinterpret_cast<std::uint8_t*>(shared);
    auto* bs   = as + kABytes;
    auto* a_sc = bs + kBBytes;
    auto* b_sc = a_sc + 4 * BM;
    __shared__ int qrow_of[BM];
    __shared__ int pair_of[BM];
    __shared__ float route_of[BM];

    const int ntiles = *args.ntiles;
    const int tid    = static_cast<int>(threadIdx.x);
    const int lane   = tid & 31;
    const int warp   = tid >> 5;
    const int warp_m = warp % kWarpsM;
    const int warp_n = warp / kWarpsM;

    for (int tile_id = static_cast<int>(blockIdx.x); tile_id < ntiles;
         tile_id += static_cast<int>(gridDim.x)) {
        const Tile tile = args.tiles[tile_id];
        const int begin = args.offsets[tile.slot];
        const int count = args.offsets[tile.slot + 1] - begin;
        const int live  = count - tile.m0 < BM ? count - tile.m0 : BM;
        if (tid < BM) {
            if (tid < live) {
                const int pair = args.order[begin + tile.m0 + tid];
                pair_of[tid]   = pair;
                qrow_of[tid]   = ByToken ? args.pair_token[pair] : pair;
                route_of[tid]  = args.pair_route ? args.pair_route[pair] : 1.f;
            } else {
                pair_of[tid]  = 0;
                qrow_of[tid]  = 0;
                route_of[tid] = 0.f;
            }
        }
        __syncthreads();

        const std::uint8_t* codes    = args.slabs[tile.slot];
        const std::uint8_t* scales_g = codes + kMxfp4ScaleBytes;
        const int k_tiles            = args.k / kBK;

        float acc[1][kNT][4];
        float carry[1][kNT][4];
#pragma unroll
        for (int ni = 0; ni < kNT; ++ni)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                acc[0][ni][c]   = 0.f;
                carry[0][ni][c] = 0.f;
            }

        const int primed = k_tiles < kAStages ? k_tiles : kAStages;
        for (int stage = 0; stage < primed; ++stage)
            load_a<BM, Threads>(stage, stage, live, args.k, args.q, qrow_of, as);
        if (k_tiles > 0)
            store_b<BM, Threads>(0, tile.n0, args.n, args.k, codes, bs, 0, make_uint4(0, 0, 0, 0),
                                 make_uint4(0, 0, 0, 0));
        if (k_tiles > 0)
            store_scales<BM, Threads>(0, live, tile.n0, args.n, args.k, qrow_of, args.s, scales_g, a_sc,
                                      b_sc);

#pragma unroll 1
        for (int k_tile = 0; k_tile < k_tiles; ++k_tile) {
            const int stage = k_tile - (k_tile / kAStages) * kAStages;
            const int next  = k_tile + kAStages;
            const int b_next = k_tile + 1;
            uint4 ahead0     = make_uint4(0, 0, 0, 0);
            uint4 ahead1     = make_uint4(0, 0, 0, 0);
            if (b_next < k_tiles) {
                int local = 0;
                for (int item = tid; item < kBN * 4; item += Threads) {
                    const int row   = item >> 2;
                    const int chunk = item & 3;
                    const int gcol  = tile.n0 + row;
                    uint4 got       = make_uint4(0, 0, 0, 0);
                    if (gcol < args.n) got = load_packed(codes, gcol, args.k, b_next * kBK, chunk);
                    if (local == 0)
                        ahead0 = got;
                    else
                        ahead1 = got;
                    ++local;
                }
            }
            if (k_tile + kAStages <= k_tiles)
                ninfer::ops::cp_wait<kAStages - 1>();
            else
                ninfer::ops::cp_wait<0>();
            __syncthreads();

            if (warp_n < kBN / kWN)
                consume_stage<BM>(as + stage * BM * kBK, bs, a_sc, b_sc, warp_m, warp_n, lane, live,
                                  tile.n0, args.n, acc);
            if ((k_tile & 3) == 3) {
#pragma unroll
                for (int ni = 0; ni < kNT; ++ni)
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        carry[0][ni][c] += acc[0][ni][c];
                        acc[0][ni][c] = 0.f;
                    }
            }
            __syncthreads();
            if (b_next < k_tiles) {
                store_b<BM, Threads>(b_next, tile.n0, args.n, args.k, codes, bs, 1, ahead0, ahead1);
                store_scales<BM, Threads>(b_next, live, tile.n0, args.n, args.k, qrow_of, args.s,
                                          scales_g, a_sc, b_sc);
            }
            if (next < k_tiles) load_a<BM, Threads>(stage, next, live, args.k, args.q, qrow_of, as);
        }

#pragma unroll
        for (int ni = 0; ni < kNT; ++ni)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[0][ni][c] += carry[0][ni][c];

        __syncthreads();
        float* staged       = reinterpret_cast<float*>(as);
        const int acc_m     = lane >> 2;
        const int acc_n     = (lane & 3) << 1;
#pragma unroll
        for (int ni = 0; ni < kNT; ++ni) {
            const int row0    = warp_m * kWM + acc_m;
            const int col0    = warp_n * kWN + ni * 8 + acc_n;
            const int rows[4] = {row0, row0, row0 + 8, row0 + 8};
            const int cols[4] = {col0, col0 + 1, col0, col0 + 1};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                if (rows[e] < BM && cols[e] < kBN) staged[rows[e] * kBN + cols[e]] = acc[0][ni][e];
            }
        }
        __syncthreads();

        constexpr int kVec = (BM * kBN) >> 3;
        for (int item = tid; item < kVec; item += Threads) {
            const int elem = item << 3;
            const int row  = elem >> 7;
            const int col  = elem & 127;
            if (row >= live || tile.n0 + col >= args.n) continue;
            const int pair   = pair_of[row];
            const float* src = staged + elem;
            auto* dst        = args.out + static_cast<std::int64_t>(pair) * args.n + tile.n0 + col;
            unsigned p0, p1, p2, p3;
            if constexpr (Phase == 1) {
                const float route = route_of[row];
                const __nv_bfloat16* gp =
                    args.gate + static_cast<std::int64_t>(pair) * args.n + tile.n0 + col;
                unsigned g0, g1, g2, g3;
                asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                             : "=r"(g0), "=r"(g1), "=r"(g2), "=r"(g3)
                             : "l"(gp));
                p0 = ninfer::ops::pack_bf16x2(swiglu_term(g0, 0, src[0], route),
                                              swiglu_term(g0, 1, src[1], route));
                p1 = ninfer::ops::pack_bf16x2(swiglu_term(g1, 0, src[2], route),
                                              swiglu_term(g1, 1, src[3], route));
                p2 = ninfer::ops::pack_bf16x2(swiglu_term(g2, 0, src[4], route),
                                              swiglu_term(g2, 1, src[5], route));
                p3 = ninfer::ops::pack_bf16x2(swiglu_term(g3, 0, src[6], route),
                                              swiglu_term(g3, 1, src[7], route));
            } else {
                p0 = ninfer::ops::pack_bf16x2(src[0], src[1]);
                p1 = ninfer::ops::pack_bf16x2(src[2], src[3]);
                p2 = ninfer::ops::pack_bf16x2(src[4], src[5]);
                p3 = ninfer::ops::pack_bf16x2(src[6], src[7]);
            }
            asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(dst), "r"(p0), "r"(p1),
                         "r"(p2), "r"(p3));
        }
        __syncthreads();
    }
}

template <int BM, int Threads, int Phase, bool ByToken>
void launch_grouped(const GroupArgs& args, int grid, cudaStream_t stream) {
    constexpr int kSmem = kAStages * BM * kBK + kBN * kBK + 4 * (BM + kBN);
    static bool ready   = false;
    if (!ready) {
        CUDA_CHECK(cudaFuncSetAttribute(moe_grouped_kernel<BM, Threads, Phase, ByToken>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
        CUDA_CHECK(cudaFuncSetAttribute(moe_grouped_kernel<BM, Threads, Phase, ByToken>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        ready = true;
    }
    moe_grouped_kernel<BM, Threads, Phase, ByToken><<<grid, Threads, kSmem, stream>>>(args);
}


template <int Phase, bool ByToken>
void launch_kind(GroupArgs args, const Tile* tiles64, int grid64, int grid128, cudaStream_t stream) {
    const int* n64 = args.ntiles + 1;
    launch_grouped<128, 512, Phase, ByToken>(args, grid128, stream);
    args.tiles  = tiles64;
    args.ntiles = n64;
    launch_grouped<64, 512, Phase, ByToken>(args, grid64, stream);
}

} // namespace

std::size_t moe_prefill_workspace(int tokens, int pairs, int slots) {
    return make_layout(tokens, pairs, slots).bytes;
}

void launch_moe_prefill(const MoePrefillArgs& args) {
    if (args.pairs <= 0 || args.slots <= 0 || args.tokens <= 0) return;
    const PrefillLayout layout = make_layout(args.tokens, args.pairs, args.slots);
    auto* base                  = static_cast<char*>(args.workspace);
    auto* slot_counts           = reinterpret_cast<int*>(base + layout.slot_counts);
    auto* slot_offsets          = reinterpret_cast<int*>(base + layout.slot_offsets);
    auto* slot_cursor           = reinterpret_cast<int*>(base + layout.slot_cursor);
    auto* slot_order            = reinterpret_cast<int*>(base + layout.slot_order);
    auto* tok_counts            = reinterpret_cast<int*>(base + layout.tok_counts);
    auto* tok_offsets           = reinterpret_cast<int*>(base + layout.tok_offsets);
    auto* tok_cursor            = reinterpret_cast<int*>(base + layout.tok_cursor);
    auto* tok_order             = reinterpret_cast<int*>(base + layout.tok_order);
    auto* q                     = reinterpret_cast<std::uint8_t*>(base + layout.q);
    auto* s                     = reinterpret_cast<std::uint8_t*>(base + layout.s);
    auto* gate                  = reinterpret_cast<__nv_bfloat16*>(base + layout.gate);
    auto* h                     = reinterpret_cast<__nv_bfloat16*>(base + layout.h);
    auto* qh                    = reinterpret_cast<std::uint8_t*>(base + layout.qh);
    auto* sh                    = reinterpret_cast<std::uint8_t*>(base + layout.sh);
    auto* down                  = reinterpret_cast<__nv_bfloat16*>(base + layout.down);
    auto* tiles128              = reinterpret_cast<Tile*>(base + layout.tiles128);
    auto* tiles64               = reinterpret_cast<Tile*>(base + layout.tiles64);
    auto* ntiles                = reinterpret_cast<int*>(base + layout.ntiles);

    act_quant_e4m3(args.x_bf16, kExpertHidden, args.tokens, kExpertHidden, q, s, args.stream);

    const int pair_blocks = std::max(1, (args.pairs + 255) / 256);
    CUDA_CHECK(cudaMemsetAsync(slot_counts, 0, static_cast<std::size_t>(args.slots) * sizeof(int),
                               args.stream));
    prefill_count<<<pair_blocks, 256, 0, args.stream>>>(args.pair_slot, args.pairs, slot_counts);
    prefill_scan<<<1, 1, 0, args.stream>>>(slot_counts, slot_offsets, args.slots);
    CUDA_CHECK(cudaMemcpyAsync(slot_cursor, slot_offsets,
                               static_cast<std::size_t>(args.slots) * sizeof(int),
                               cudaMemcpyDeviceToDevice, args.stream));
    prefill_stable<<<1, 1, 0, args.stream>>>(args.pair_slot, args.pairs, slot_cursor, slot_order);

    prefill_build<<<1, 1, 0, args.stream>>>(slot_offsets, args.slots, kExpertIntermediate, kBN,
                                            layout.cap, tiles128, ntiles, tiles64, ntiles + 1);

    const int sms     = sms_count();
    const int grid64  = sms * 3;
    const int grid128 = sms * 2;
    GroupArgs up;
    up.offsets    = slot_offsets;
    up.order      = slot_order;
    up.pair_token = args.pair_token;
    up.pair_route = args.pair_route;
    up.q          = q;
    up.s          = s;
    up.slabs      = args.w1;
    up.gate       = nullptr;
    up.out        = gate;
    up.tiles      = tiles128;
    up.ntiles     = ntiles;
    up.n          = kExpertIntermediate;
    up.k          = kExpertHidden;
    launch_grouped<128, 512, 0, true>(up, grid128, args.stream);
    GroupArgs narrow = up;
    narrow.tiles     = tiles64;
    narrow.ntiles    = ntiles + 1;
    launch_grouped<64, 512, 0, true>(narrow, grid64, args.stream);
    narrow.slabs = args.w3;
    narrow.gate  = gate;
    narrow.out   = h;
    launch_grouped<64, 512, 1, true>(narrow, grid64, args.stream);
    up.slabs  = args.w3;
    up.gate   = gate;
    up.out    = h;
    up.tiles  = tiles128;
    up.ntiles = ntiles;
    launch_grouped<128, 512, 1, true>(up, grid128, args.stream);

    act_quant_e4m3(h, kExpertIntermediate, args.pairs, kExpertIntermediate, qh, sh, args.stream);
    prefill_build<<<1, 1, 0, args.stream>>>(slot_offsets, args.slots, kExpertHidden, kBN, layout.cap,
                                            tiles128, ntiles, tiles64, ntiles + 1);
    GroupArgs down_args = up;
    down_args.q      = qh;
    down_args.s      = sh;
    down_args.slabs  = args.w2;
    down_args.gate   = nullptr;
    down_args.out    = down;
    down_args.tiles  = tiles128;
    down_args.ntiles = ntiles;
    down_args.n      = kExpertHidden;
    down_args.k      = kExpertIntermediate;
    launch_kind<2, false>(down_args, tiles64, grid64, grid128, args.stream);

    CUDA_CHECK(cudaMemsetAsync(tok_counts, 0, static_cast<std::size_t>(args.tokens) * sizeof(int),
                               args.stream));
    prefill_count<<<pair_blocks, 256, 0, args.stream>>>(args.pair_token, args.pairs, tok_counts);
    prefill_scan<<<1, 1, 0, args.stream>>>(tok_counts, tok_offsets, args.tokens);
    CUDA_CHECK(cudaMemcpyAsync(tok_cursor, tok_offsets,
                               static_cast<std::size_t>(args.tokens) * sizeof(int),
                               cudaMemcpyDeviceToDevice, args.stream));
    prefill_stable<<<1, 1, 0, args.stream>>>(args.pair_token, args.pairs, tok_cursor, tok_order);
    const dim3 combine_grid((kExpertHidden + 255) / 256, args.tokens);
    prefill_combine<<<combine_grid, 256, 0, args.stream>>>(tok_offsets, tok_order, down, args.y,
                                                           args.tokens, kExpertHidden);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::mx
