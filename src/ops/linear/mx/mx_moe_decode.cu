#include "ops/linear/mx/mx_moe_decode.cuh"

#include "core/device.h"
#include "ops/common/math.cuh"
#include "ops/common/mbarrier.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/linear/mx/mx_codec.cuh"
#include "ops/linear/mx/mx_ops.h"

#include <cuda.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::ops::mx {
namespace {

// Grouped TMA GEMV for decode MoE. Two launches: gate+up+SwiGLU, then down.
// Down adds bf16 products with atomicAdd. hidden and inter come from the args.

constexpr int kMaxSlots = kMoeDecodeMaxSlots;

struct Group {
    int slot;
    int qrow;
    int live;
    int fp8;
};

struct Registry {
    const std::uint8_t** w1 = nullptr;
    const std::uint8_t** w3 = nullptr;
    const std::uint8_t** w2 = nullptr;
    int count               = 0;
    const std::uint8_t* sw1 = nullptr;
    const std::uint8_t* ss1 = nullptr;
    const std::uint8_t* sw3 = nullptr;
    const std::uint8_t* ss3 = nullptr;
    const std::uint8_t* sw2 = nullptr;
    const std::uint8_t* ss2 = nullptr;
};

Registry& registry() {
    static Registry reg;
    return reg;
}

std::size_t align256(std::size_t value) { return (value + 255u) & ~std::size_t{255}; }

struct Layout {
    std::size_t bytes  = 0;
    std::size_t counts = 0, offsets = 0, cursor = 0, order = 0, gather = 0;
    std::size_t q = 0, s = 0, qs = 0, ss = 0;
    std::size_t h = 0, hs = 0, qh = 0, qhs = 0, sh = 0, shs = 0;
    std::size_t groups = 0, n_groups = 0;
    int max_groups = 1;
};

Layout make_layout(int pairs, int slots, int shared_rows, int hidden, int inter) {
    Layout layout;
    const int shared_groups = shared_rows > 0 ? (shared_rows + 7) / 8 : 0;
    layout.max_groups       = std::max(pairs, 0) + shared_groups;
    if (layout.max_groups < 1) layout.max_groups = 1;

    std::size_t cursor = 0;
    auto place         = [&](std::size_t bytes, std::size_t& dest) {
        dest   = cursor;
        cursor = align256(cursor + bytes);
    };
    const std::size_t rows  = static_cast<std::size_t>(std::max(pairs, 0));
    const std::size_t srows = static_cast<std::size_t>(std::max(shared_rows, 0));
    place(static_cast<std::size_t>(std::max(slots, 0)) * sizeof(int), layout.counts);
    place(static_cast<std::size_t>(std::max(slots, 0) + 1) * sizeof(int), layout.offsets);
    place(static_cast<std::size_t>(std::max(slots, 0)) * sizeof(int), layout.cursor);
    place(rows * sizeof(int), layout.order);
    place(rows * static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16), layout.gather);
    place(rows * static_cast<std::size_t>(hidden), layout.q);
    place(rows * static_cast<std::size_t>(hidden / 32), layout.s);
    place(srows * static_cast<std::size_t>(hidden), layout.qs);
    place(srows * static_cast<std::size_t>(hidden / 32), layout.ss);
    place(rows * static_cast<std::size_t>(inter) * sizeof(__nv_bfloat16), layout.h);
    place(srows * static_cast<std::size_t>(inter) * sizeof(__nv_bfloat16), layout.hs);
    place(rows * static_cast<std::size_t>(inter), layout.qh);
    place(srows * static_cast<std::size_t>(inter), layout.qhs);
    place(rows * static_cast<std::size_t>(inter / 32), layout.sh);
    place(srows * static_cast<std::size_t>(inter / 32), layout.shs);
    place(static_cast<std::size_t>(layout.max_groups) * sizeof(Group), layout.groups);
    place(sizeof(int), layout.n_groups);
    layout.bytes = cursor;
    return layout;
}

__device__ __forceinline__ unsigned expand4(unsigned nibbles16) {
    const unsigned mags = nibbles16 & 0x7777u;
    const unsigned b0   = nibbles16 & 0xffu;
    const unsigned b1   = (nibbles16 >> 8) & 0xffu;
    const unsigned signs =
        ((b0 & 0x08u) << 4) | ((b0 & 0x80u) << 8) | ((b1 & 0x08u) << 20) | ((b1 & 0x80u) << 24);
    return __byte_perm(0x3c383000u, 0x4c484440u, mags) | signs;
}

__device__ __forceinline__ unsigned packed_half(uint4 value, int quad, int high) {
    const unsigned word = (quad < 2) ? (high ? value.z : value.x) : (high ? value.w : value.y);
    return (quad & 1) ? (word >> 16) : (word & 0xffffu);
}

constexpr int kRows  = 64;
constexpr int kBytes = 128;
constexpr int kStage = kRows * kBytes;

// Routed groups list tokens sent to one slot. That is at most `tokens` rows when each
// token names a slot once, and never more than `pairs`. Shared groups have at most
// shared_rows. Builders chunk both at 8. tokens == 0 falls back to pairs.
std::atomic<bool> g_moe_bulk_tight{true};

struct SmemLay {
    int weight_off = 0;
    int scale_off  = 0;
    int bar_off    = 0;
    int gate_off   = 0;
    int total      = 0;
};

__host__ __device__ SmemLay smem_lay(int k, bool gate_buf, int act_rows, int stages) {
    SmemLay lay;
    const int act    = act_rows * k + act_rows * (k / 32);
    lay.weight_off   = (act + 1023) & ~1023;
    const int scales = kRows * (k / 32);
    lay.scale_off    = lay.weight_off + stages * kStage;
    lay.bar_off      = (lay.scale_off + scales + 7) & ~7;
    int end          = lay.bar_off + stages * static_cast<int>(sizeof(std::uint64_t));
    if (gate_buf) {
        end          = (end + 127) & ~127;
        lay.gate_off = end;
        end += 128 * 4 * static_cast<int>(sizeof(float));
    }
    lay.total = (end + 127) & ~127;
    return lay;
}

int bulk_act_rows(int tokens, int pairs, int shared_rows) {
    int cap = 0;
    if (pairs > 0) {
        cap = tokens > 0 ? tokens : pairs;
        if (cap > pairs) cap = pairs;
    }
    if (shared_rows > cap) cap = shared_rows;
    if (cap < 1) cap = 1;
    if (cap > 8) cap = 8;
    return cap;
}

int bulk_stages(int k, bool gate_buf, int act_rows) {
    constexpr int kBudget = 100 * 1024;
    for (int stages = 4; stages >= 2; --stages) {
        const int total = smem_lay(k, gate_buf, act_rows, stages).total;
        if (2 * (total + 1024 + 1024) <= kBudget) return stages;
    }
    return 4;
}

__device__ __forceinline__ unsigned ld_swizzled(const std::uint8_t* stage, int row, int logical) {
    const int physical = logical ^ ((row & 7) << 4);
    return *reinterpret_cast<const unsigned*>(stage + row * kBytes + physical);
}

__device__ __forceinline__ uint4 ld_swizzled4(const std::uint8_t* stage, int row, int logical) {
    const int physical = logical ^ ((row & 7) << 4);
    return *reinterpret_cast<const uint4*>(stage + row * kBytes + physical);
}

__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* map, int k_byte, int row,
                                            std::uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];" ::"r"(smem_addr(dst)),
                 "l"(map), "r"(k_byte), "r"(row), "r"(smem_addr(bar))
                 : "memory");
}

__device__ __forceinline__ void fence_map(const CUtensorMap* map) {
    if (map == nullptr) return;
    asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;" ::"l"(map) : "memory");
}

struct BulkArgs {
    const Group* groups;
    const int* n_groups;
    const std::uint8_t* q_routed;
    const std::uint8_t* s_routed;
    const std::uint8_t* q_shared;
    const std::uint8_t* s_shared;
    const int* order;
    const int* token;
    const float* route;
    const std::uint8_t* const* w1;
    const std::uint8_t* const* w3;
    const std::uint8_t* const* w2;
    const std::uint8_t* sw1;
    const std::uint8_t* ss1;
    const std::uint8_t* sw3;
    const std::uint8_t* ss3;
    const std::uint8_t* sw2;
    const std::uint8_t* ss2;
    const CUtensorMap* const* maps_a;
    const CUtensorMap* const* maps_b;
    const CUtensorMap* shared_a;
    const CUtensorMap* shared_b;
    __nv_bfloat16* h_routed;
    __nv_bfloat16* h_shared;
    float* y;
    int k;
    int n;
    int tiles;
    int hidden;
    int weight_off;
    int scale_off;
    int bar_off;
    int gate_off;
    int act_rows;
    int stages;
};

#define MOE_FOLD()                                                                                 \
    do {                                                                                           \
        switch (fold & 7) {                                                                        \
        case 0:                                                                                    \
            s00 += c0;                                                                             \
            s01 += c1;                                                                             \
            s02 += c2;                                                                             \
            s03 += c3;                                                                             \
            break;                                                                                 \
        case 1:                                                                                    \
            s10 += c0;                                                                             \
            s11 += c1;                                                                             \
            s12 += c2;                                                                             \
            s13 += c3;                                                                             \
            break;                                                                                 \
        case 2:                                                                                    \
            s20 += c0;                                                                             \
            s21 += c1;                                                                             \
            s22 += c2;                                                                             \
            s23 += c3;                                                                             \
            break;                                                                                 \
        case 3:                                                                                    \
            s30 += c0;                                                                             \
            s31 += c1;                                                                             \
            s32 += c2;                                                                             \
            s33 += c3;                                                                             \
            break;                                                                                 \
        case 4:                                                                                    \
            s40 += c0;                                                                             \
            s41 += c1;                                                                             \
            s42 += c2;                                                                             \
            s43 += c3;                                                                             \
            break;                                                                                 \
        case 5:                                                                                    \
            s50 += c0;                                                                             \
            s51 += c1;                                                                             \
            s52 += c2;                                                                             \
            s53 += c3;                                                                             \
            break;                                                                                 \
        case 6:                                                                                    \
            s60 += c0;                                                                             \
            s61 += c1;                                                                             \
            s62 += c2;                                                                             \
            s63 += c3;                                                                             \
            break;                                                                                 \
        default:                                                                                   \
            s70 += c0;                                                                             \
            s71 += c1;                                                                             \
            s72 += c2;                                                                             \
            s73 += c3;                                                                             \
            break;                                                                                 \
        }                                                                                          \
        c0 = c1 = c2 = c3 = 0.f;                                                                   \
        ++fold;                                                                                    \
    } while (0)

template <bool Fp4, int Kind>
__device__ void tma_tile(const BulkArgs& pack, Group group, int tile, const CUtensorMap* map,
                         const std::uint8_t* scales, int matrix, char* smem) {
    const int lane      = static_cast<int>(threadIdx.x) & 31;
    const int warp      = static_cast<int>(threadIdx.x) >> 5;
    const int tid       = static_cast<int>(threadIdx.x);
    const int grp       = lane >> 2;
    const int quad      = lane & 3;
    const int kb_count  = pack.k >> 5;
    constexpr int k_per = Fp4 ? 8 : 4;
    const int nstage    = kb_count / k_per;
    const int stages    = pack.stages;
    const int act_rows  = pack.act_rows;
    auto* act           = reinterpret_cast<std::uint8_t*>(smem);
    auto* act_sc        = act + act_rows * pack.k;
    auto* weights       = reinterpret_cast<std::uint8_t*>(smem + pack.weight_off);
    auto* sc            = reinterpret_cast<std::uint8_t*>(smem + pack.scale_off);
    auto* bars          = reinterpret_cast<std::uint64_t*>(smem + pack.bar_off);
    auto* gate          = reinterpret_cast<float*>(smem + pack.gate_off);

    if (tid == 0) {
        if (matrix == 1) {
            for (int stage = 0; stage < stages; ++stage) {
                asm volatile("mbarrier.inval.shared::cta.b64 [%0];" ::"r"(smem_addr(bars + stage))
                             : "memory");
            }
        }
        for (int stage = 0; stage < stages; ++stage) cta_mbarrier_init(bars + stage, 1);
        cta_mbarrier_fence_init();
        fence_map(map);
    }
    __syncthreads();

    auto issue = [&](int stage, int seq) {
        cta_mbarrier_arrive_expect_tx(bars + stage, kStage);
        tma_load_2d(weights + stage * kStage, map, seq * kBytes, tile * kRows, bars + stage);
    };
    if (tid == 0) {
        const int warm = nstage < stages ? nstage : stages;
        for (int seq = 0; seq < warm; ++seq) issue(seq, seq);
    }

    // The tile's scale rows are contiguous: kRows rows (FP4) or two 32-row blocks (FP8).
    const int scale_span = (Fp4 ? kRows : 2) * kb_count;
    const int scale_row  = Fp4 ? tile * kRows : (tile * kRows) >> 5;
    stage_rows(sc, scales + static_cast<std::int64_t>(scale_row) * kb_count, 1, scale_span, 0);
    __syncthreads();

    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    float s00 = 0.f, s01 = 0.f, s02 = 0.f, s03 = 0.f;
    float s10 = 0.f, s11 = 0.f, s12 = 0.f, s13 = 0.f;
    float s20 = 0.f, s21 = 0.f, s22 = 0.f, s23 = 0.f;
    float s30 = 0.f, s31 = 0.f, s32 = 0.f, s33 = 0.f;
    float s40 = 0.f, s41 = 0.f, s42 = 0.f, s43 = 0.f;
    float s50 = 0.f, s51 = 0.f, s52 = 0.f, s53 = 0.f;
    float s60 = 0.f, s61 = 0.f, s62 = 0.f, s63 = 0.f;
    float s70 = 0.f, s71 = 0.f, s72 = 0.f, s73 = 0.f;
    int fold        = 0;
    const int row_a = warp * 16 + grp;
    for (int seq = 0; seq < nstage; ++seq) {
        const int stage = seq % stages;
        cta_mbarrier_wait(bars + stage, static_cast<unsigned>((seq / stages) & 1));
        const std::uint8_t* stage_ptr = weights + stage * kStage;
#pragma unroll
        for (int step = 0; step < k_per; ++step) {
            const int kb_local = seq * k_per + step;
            unsigned a0, a1, a2, a3;
            if constexpr (Fp4) {
                const uint4 plo = ld_swizzled4(stage_ptr, row_a, step * 16);
                const uint4 phi = ld_swizzled4(stage_ptr, row_a + 8, step * 16);
                a0              = expand4(packed_half(plo, quad, 0));
                a1              = expand4(packed_half(phi, quad, 0));
                a2              = expand4(packed_half(plo, quad, 1));
                a3              = expand4(packed_half(phi, quad, 1));
            } else {
                const int logical = step * 32;
                a0                = ld_swizzled(stage_ptr, row_a, logical + quad * 4);
                a2                = ld_swizzled(stage_ptr, row_a, logical + 16 + quad * 4);
                a1                = ld_swizzled(stage_ptr, row_a + 8, logical + quad * 4);
                a3                = ld_swizzled(stage_ptr, row_a + 8, logical + 16 + quad * 4);
            }
            unsigned sfa = 0x7fu;
            if constexpr (Fp4) {
                if (quad == 0)
                    sfa = sc[(warp * 16 + grp) * kb_count + kb_local];
                else if (quad == 1)
                    sfa = sc[(warp * 16 + grp + 8) * kb_count + kb_local];
            } else if (quad <= 1) {
                sfa = sc[(warp >> 1) * kb_count + kb_local];
            }
            unsigned b0 = 0, b1 = 0, sfb = 0x7fu;
            if (grp < group.live) {
                const std::uint8_t* brow = act + (grp * kb_count + kb_local) * 32;
                b0                       = *reinterpret_cast<const unsigned*>(brow + quad * 4);
                b1                       = *reinterpret_cast<const unsigned*>(brow + 16 + quad * 4);
                if (quad == 0) sfb = act_sc[grp * kb_count + kb_local];
            }
            ninfer::ops::mma_mxfp8_e4m3_scaled(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, sfa, 0, 0,
                                               sfb, 0, 0);
            if ((step & 3) == 3) MOE_FOLD();
        }
        __syncthreads();
        if (tid == 0 && seq + stages < nstage) issue(stage, seq + stages);
        __syncthreads();
    }

    auto pair           = [](float a, float b, float c, float d) { return (a + b) + (c + d); };
    const float vals[4] = {pair(s00, s10, s20, s30) + pair(s40, s50, s60, s70) + c0,
                           pair(s01, s11, s21, s31) + pair(s41, s51, s61, s71) + c1,
                           pair(s02, s12, s22, s32) + pair(s42, s52, s62, s72) + c2,
                           pair(s03, s13, s23, s33) + pair(s43, s53, s63, s73) + c3};
    const int row0      = tile * kRows + warp * 16;
    const int token0    = 2 * quad;
    const int cols[4]   = {row0 + grp, row0 + grp, row0 + grp + 8, row0 + grp + 8};
    const int toks[4]   = {token0, token0 + 1, token0, token0 + 1};
    float* mine         = gate + tid * 4;
    if (matrix == 0 && Kind == 0) {
        mine[0] = vals[0];
        mine[1] = vals[1];
        mine[2] = vals[2];
        mine[3] = vals[3];
        return;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (toks[i] >= group.live || cols[i] >= pack.n) continue;
        if constexpr (Kind == 0) {
            float weight = 1.f;
            if (!group.fp8) weight = pack.route[pack.order[group.qrow + toks[i]]];
            float g = round_bf16(mine[i]);
            float u = round_bf16(vals[i]);
            u       = fminf(fmaxf(u, -10.f), 10.f);
            g       = fminf(g, 10.f);
            auto* h = group.fp8 ? pack.h_shared : pack.h_routed;
            h[static_cast<std::int64_t>(group.qrow + toks[i]) * pack.n + cols[i]] =
                __float2bfloat16(ninfer::ops::silu(g) * u * weight);
        } else {
            int which = group.qrow + toks[i];
            if (!group.fp8) which = pack.token[pack.order[group.qrow + toks[i]]];
            atomicAdd(pack.y + static_cast<std::int64_t>(which) * pack.hidden + cols[i],
                      round_bf16(vals[i]));
        }
    }
}

#undef MOE_FOLD

template <int Kind>
__global__ void moe_bulk(BulkArgs pack) {
    extern __shared__ __align__(128) char smem[];
    const int mis =
        static_cast<int>((1024u - (static_cast<unsigned>(smem_addr(smem)) & 1023u)) & 1023u);
    pack.weight_off += mis;
    pack.scale_off += mis;
    pack.bar_off += mis;
    pack.gate_off += mis;
    const int tile  = static_cast<int>(blockIdx.x) % pack.tiles;
    const int which = static_cast<int>(blockIdx.x) / pack.tiles;
    __shared__ int ngroups;
    __shared__ Group group;
    if (threadIdx.x == 0) ngroups = pack.n_groups ? *pack.n_groups : 0;
    __syncthreads();
    if (which >= ngroups || tile >= pack.tiles) return;
    if (threadIdx.x == 0) group = pack.groups[which];
    __syncthreads();

    const int kb_count    = pack.k >> 5;
    auto* act             = reinterpret_cast<std::uint8_t*>(smem);
    auto* act_sc          = act + pack.act_rows * pack.k;
    const std::uint8_t* q = group.fp8 ? pack.q_shared : pack.q_routed;
    const std::uint8_t* s = group.fp8 ? pack.s_shared : pack.s_routed;
    // The group's activation rows and their scale rows are contiguous in q and s.
    stage_rows(act, q + static_cast<std::int64_t>(group.qrow) * pack.k, 1, group.live * pack.k, 0);
    stage_rows(act_sc, s + static_cast<std::int64_t>(group.qrow) * kb_count, 1, group.live * kb_count, 0);
    __syncthreads();

    const CUtensorMap* map_a    = group.fp8 ? pack.shared_a : pack.maps_a[group.slot];
    const CUtensorMap* map_b    = nullptr;
    const std::uint8_t* scale_a = nullptr;
    const std::uint8_t* scale_b = nullptr;
    if (group.fp8) {
        scale_a = Kind == 0 ? pack.ss1 : pack.ss2;
        if constexpr (Kind == 0) {
            map_b   = pack.shared_b;
            scale_b = pack.ss3;
        }
    } else if constexpr (Kind == 0) {
        scale_a = pack.w1[group.slot] + kMxfp4ScaleBytes;
        map_b   = pack.maps_b[group.slot];
        scale_b = pack.w3[group.slot] + kMxfp4ScaleBytes;
    } else {
        scale_a = pack.w2[group.slot] + kMxfp4ScaleBytes;
    }

    if (group.fp8) {
        tma_tile<false, Kind>(pack, group, tile, map_a, scale_a, 0, smem);
        if constexpr (Kind == 0) {
            __syncthreads();
            tma_tile<false, Kind>(pack, group, tile, map_b, scale_b, 1, smem);
        }
    } else {
        tma_tile<true, Kind>(pack, group, tile, map_a, scale_a, 0, smem);
        if constexpr (Kind == 0) {
            __syncthreads();
            tma_tile<true, Kind>(pack, group, tile, map_b, scale_b, 1, smem);
        }
    }
}

__global__ void moe_count_pairs(const int* __restrict__ slot_of, int pairs, int slots,
                                int* __restrict__ counts) {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index >= pairs) return;
    const int slot = slot_of[index];
    if (slot >= 0 && slot < slots) atomicAdd(counts + slot, 1);
}

__global__ void moe_scan(const int* __restrict__ counts, int* __restrict__ offsets, int slots) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int sum = 0;
    for (int slot = 0; slot < slots; ++slot) {
        offsets[slot] = sum;
        sum += counts[slot];
    }
    offsets[slots] = sum;
}

__global__ void moe_scatter(const int* __restrict__ slot_of, int pairs, int slots,
                            int* __restrict__ cursor, int* __restrict__ order) {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index >= pairs) return;
    const int slot = slot_of[index];
    if (slot < 0 || slot >= slots) return;
    const int pos = atomicAdd(cursor + slot, 1);
    order[pos]    = index;
}

__global__ void moe_gather(const __nv_bfloat16* __restrict__ x, const int* __restrict__ token,
                           const int* __restrict__ order, const int* __restrict__ active_rows,
                           int rows, int k, __nv_bfloat16* __restrict__ dst) {
    const int row = static_cast<int>(blockIdx.y);
    const int col = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= rows || col >= k) return;
    if (active_rows != nullptr && row >= *active_rows) {
        dst[static_cast<std::int64_t>(row) * k + col] = __float2bfloat16(0.f);
        return;
    }
    const int src                                 = token[order[row]];
    dst[static_cast<std::int64_t>(row) * k + col] = x[static_cast<std::int64_t>(src) * k + col];
}

__global__ void moe_build_groups(const int* offsets, int slots, int shared_rows, int cap,
                                 Group* groups, int* n_groups) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int n = 0;
    if (offsets != nullptr) {
        for (int slot = 0; slot < slots; ++slot) {
            const int begin = offsets[slot];
            const int count = offsets[slot + 1] - begin;
            for (int tok = 0; tok < count; tok += 8) {
                if (n >= cap) break;
                Group item{};
                item.slot   = slot;
                item.qrow   = begin + tok;
                int live    = count - tok;
                item.live   = live > 8 ? 8 : live;
                item.fp8    = 0;
                groups[n++] = item;
            }
        }
    }
    for (int tok = 0; tok < shared_rows; tok += 8) {
        if (n >= cap) break;
        Group item{};
        item.slot   = -1;
        item.qrow   = tok;
        int live    = shared_rows - tok;
        item.live   = live > 8 ? 8 : live;
        item.fp8    = 1;
        groups[n++] = item;
    }
    *n_groups = n;
}

constexpr int kRouteSmallPairs = 64;
constexpr int kRouteThreads    = 512;

// Decode-sized routing in one block: what moe_count_pairs, moe_scan, moe_scatter, moe_gather,
// and moe_build_groups produce (offsets, order, gathered rows, groups), without four launches and
// two copies between them. Pairs keep their pair order inside a slot, one of the orders the
// atomic scatter could produce.
__global__ void __launch_bounds__(kRouteThreads)
    moe_route_small(const int* __restrict__ slot_of, const int* __restrict__ token, int pairs, int slots,
                    const __nv_bfloat16* __restrict__ x, int hidden, int shared_rows, int cap,
                    int* __restrict__ offsets, int* __restrict__ order, __nv_bfloat16* __restrict__ gather,
                    Group* __restrict__ groups, int* __restrict__ n_groups) {
    __shared__ int count[kMaxSlots];
    __shared__ int first[kMaxSlots + 1];
    __shared__ int group0[kMaxSlots];
    __shared__ int pair_slot[kRouteSmallPairs];
    __shared__ int sorted[kRouteSmallPairs];
    __shared__ int total_rows;
    __shared__ int total_groups;
    const int tid = static_cast<int>(threadIdx.x);
    for (int s = tid; s < slots; s += kRouteThreads) count[s] = 0;
    if (tid < pairs) {
        const int s    = slot_of[tid];
        pair_slot[tid] = (s >= 0 && s < slots) ? s : -1;
    }
    __syncthreads();
    if (tid < pairs && pair_slot[tid] >= 0) atomicAdd(&count[pair_slot[tid]], 1);
    __syncthreads();
    if (tid < 32) {
        const int per = (slots + 31) / 32;
        const int lo  = tid * per;
        const int hi  = min(lo + per, slots);
        int rows = 0, grps = 0;
        for (int s = lo; s < hi; ++s) {
            rows += count[s];
            grps += (count[s] + 7) >> 3;
        }
        int rows_in = rows, grps_in = grps;
        for (int d = 1; d < 32; d <<= 1) {
            const int r = __shfl_up_sync(0xffffffffu, rows_in, d);
            const int g = __shfl_up_sync(0xffffffffu, grps_in, d);
            if (tid >= d) {
                rows_in += r;
                grps_in += g;
            }
        }
        int row_at = rows_in - rows, group_at = grps_in - grps;
        for (int s = lo; s < hi; ++s) {
            first[s]  = row_at;
            group0[s] = group_at;
            row_at += count[s];
            group_at += (count[s] + 7) >> 3;
        }
        if (tid == 31) {
            first[slots] = rows_in;
            total_rows   = rows_in;
            total_groups = grps_in;
        }
    }
    __syncthreads();
    for (int s = tid; s <= slots; s += kRouteThreads) offsets[s] = first[s];
    if (tid < pairs && pair_slot[tid] >= 0) {
        const int s = pair_slot[tid];
        int rank    = 0;
        for (int j = 0; j < tid; ++j) rank += pair_slot[j] == s ? 1 : 0;
        sorted[first[s] + rank] = tid;
        order[first[s] + rank]  = tid;
    }
    for (int s = tid; s < slots; s += kRouteThreads) {
        const int c = count[s];
        for (int t = 0; t < c; t += 8) {
            Group item{};
            item.slot                     = s;
            item.qrow                     = first[s] + t;
            item.live                     = min(c - t, 8);
            item.fp8                      = 0;
            groups[group0[s] + (t >> 3)] = item;
        }
    }
    if (tid == 0) {
        int n = total_groups;
        for (int t = 0; t < shared_rows && n < cap; t += 8) {
            Group item{};
            item.slot   = -1;
            item.qrow   = t;
            item.live   = min(shared_rows - t, 8);
            item.fp8    = 1;
            groups[n++] = item;
        }
        *n_groups = n;
    }
    __syncthreads();
    const int vecs = hidden >> 3;
    for (int i = tid; i < pairs * vecs; i += kRouteThreads) {
        const int row = i / vecs;
        const int col = i - row * vecs;
        uint4 value   = make_uint4(0u, 0u, 0u, 0u);
        if (row < total_rows) {
            value = reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(token[sorted[row]]) * hidden)[col];
        }
        reinterpret_cast<uint4*>(gather + static_cast<std::int64_t>(row) * hidden)[col] = value;
    }
}

void set_smem(int kind, int bytes) {
    static int cap[2]    = {0, 0};
    static int carved[2] = {0, 0};
    const void* fn       = kind == 0 ? reinterpret_cast<const void*>(moe_bulk<0>)
                                     : reinterpret_cast<const void*>(moe_bulk<1>);
    if (carved[kind] == 0) {
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        carved[kind] = 1;
    }
    if (bytes <= cap[kind]) return;
    if (bytes > 101376) throw std::runtime_error("moe bulk smem over the opt-in cap");
    CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    cap[kind] = bytes;
}

struct DeviceMapItem {
    const std::uint8_t* ptr;
    int rows;
    int stride;
    CUtensorMap* dev;
};

struct TableMapsItem {
    const std::uint8_t* const* table;
    int n;
    int rows;
    int stride;
    const CUtensorMap** dev;
};

std::vector<DeviceMapItem>& device_map_cache() {
    static std::vector<DeviceMapItem> cache;
    return cache;
}

std::vector<TableMapsItem>& table_maps_cache() {
    static std::vector<TableMapsItem> cache;
    return cache;
}

const CUtensorMap* device_map(const std::uint8_t* ptr, int rows, int stride) {
    auto& cache = device_map_cache();
    for (const DeviceMapItem& item : cache) {
        if (item.ptr == ptr && item.rows == rows && item.stride == stride) return item.dev;
    }
    if (ptr == nullptr || rows <= 0 || (stride & 127) != 0 || (rows & 63) != 0) {
        throw std::runtime_error("moe tensor map: bad pointer or shape");
    }
    int device_id = 0;
    CUDA_CHECK(cudaGetDevice(&device_id));
    CUtensorMap host_map{};
    const std::uint64_t dims[]{static_cast<std::uint64_t>(stride),
                               static_cast<std::uint64_t>(rows)};
    const std::uint64_t strides[]{static_cast<std::uint64_t>(stride)};
    const std::uint32_t box[]{static_cast<std::uint32_t>(kBytes),
                              static_cast<std::uint32_t>(kRows)};
    const std::uint32_t steps[]{1u, 1u};
    const CUresult status = cuTensorMapEncodeTiled(
        &host_map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<std::uint8_t*>(ptr), dims, strides,
        box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (status != CUDA_SUCCESS) {
        const char* name = nullptr;
        cuGetErrorName(status, &name);
        throw std::runtime_error(std::string("moe tensor map: ") + (name ? name : "CUDA error"));
    }
    CUtensorMap* dev = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dev), sizeof(CUtensorMap)));
    CUDA_CHECK(cudaMemcpy(dev, &host_map, sizeof(CUtensorMap), cudaMemcpyHostToDevice));
    // Ensure the default-stream H2D copy is visible to cudaStreamNonBlocking callers.
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    cache.push_back(DeviceMapItem{ptr, rows, stride, dev});
    return dev;
}

const CUtensorMap* const* table_maps(const std::uint8_t* const* table, int n, int rows,
                                     int stride) {
    auto& cache = table_maps_cache();
    if (table == nullptr || n <= 0) return nullptr;
    for (const TableMapsItem& item : cache) {
        if (item.table == table && item.n == n && item.rows == rows && item.stride == stride)
            return item.dev;
    }
    std::vector<const std::uint8_t*> ptrs(static_cast<std::size_t>(n));
    CUDA_CHECK(cudaMemcpy(ptrs.data(), table, static_cast<std::size_t>(n) * sizeof(void*),
                          cudaMemcpyDeviceToHost));
    std::vector<const CUtensorMap*> maps(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i)
        maps[static_cast<std::size_t>(i)] = device_map(ptrs[i], rows, stride);
    const CUtensorMap** dev = nullptr;
    CUDA_CHECK(
        cudaMalloc(reinterpret_cast<void**>(&dev), static_cast<std::size_t>(n) * sizeof(void*)));
    CUDA_CHECK(cudaMemcpy(dev, maps.data(), static_cast<std::size_t>(n) * sizeof(void*),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    cache.push_back(TableMapsItem{table, n, rows, stride, dev});
    return dev;
}

void launch_bulk(const MoeDecodeArgs& args, const Layout& layout, int kind, int hidden, int inter,
                 const std::uint8_t* q, const std::uint8_t* s, const std::uint8_t* qs,
                 const std::uint8_t* ss, __nv_bfloat16* h, __nv_bfloat16* hs) {
    const bool up                   = kind == 0;
    const int n                     = up ? inter : hidden;
    const int k                     = up ? hidden : inter;
    const bool tight                = g_moe_bulk_tight.load(std::memory_order_relaxed);
    const int act_rows              = tight ? bulk_act_rows(args.tokens, args.pairs, args.shared_rows) : 8;
    const int stages                = tight ? bulk_stages(k, up, act_rows) : 4;
    const SmemLay lay               = smem_lay(k, up, act_rows, stages);
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(args.stream, &capture);
    const int smem_bytes = lay.total + 1024;
    if (capture == cudaStreamCaptureStatusNone) set_smem(up ? 0 : 1, smem_bytes);

    BulkArgs pack{};
    pack.groups =
        reinterpret_cast<const Group*>(static_cast<char*>(args.workspace) + layout.groups);
    pack.n_groups =
        reinterpret_cast<const int*>(static_cast<char*>(args.workspace) + layout.n_groups);
    pack.q_routed = q;
    pack.s_routed = s;
    pack.q_shared = qs;
    pack.s_shared = ss;
    pack.order    = reinterpret_cast<const int*>(static_cast<char*>(args.workspace) + layout.order);
    pack.token    = args.pair_token;
    pack.route    = args.pair_route;
    pack.w1       = args.w1;
    pack.w3       = args.w3;
    pack.w2       = args.w2;
    pack.sw1      = args.shared_w1;
    pack.ss1      = args.shared_s1;
    pack.sw3      = args.shared_w3;
    pack.ss3      = args.shared_s3;
    pack.sw2      = args.shared_w2;
    pack.ss2      = args.shared_s2;
    pack.h_routed = h;
    pack.h_shared = hs;
    pack.y        = args.y;
    pack.k        = k;
    pack.n        = n;
    pack.hidden   = hidden;
    pack.tiles    = n / kRows;
    pack.weight_off = lay.weight_off;
    pack.scale_off  = lay.scale_off;
    pack.bar_off    = lay.bar_off;
    pack.gate_off   = lay.gate_off;
    pack.act_rows   = act_rows;
    pack.stages     = stages;
    if (up) {
        pack.maps_a = table_maps(args.w1, args.slots, inter, hidden / 2);
        pack.maps_b = table_maps(args.w3, args.slots, inter, hidden / 2);
        if (args.shared_rows > 0) {
            pack.shared_a = device_map(args.shared_w1, inter, hidden);
            pack.shared_b = device_map(args.shared_w3, inter, hidden);
        }
    } else {
        pack.maps_a = table_maps(args.w2, args.slots, hidden, inter / 2);
        if (args.shared_rows > 0) pack.shared_a = device_map(args.shared_w2, hidden, inter);
    }
    const int grid = pack.tiles * layout.max_groups;
    if (up)
        moe_bulk<0><<<grid, 128, smem_bytes, args.stream>>>(pack);
    else
        moe_bulk<1><<<grid, 128, smem_bytes, args.stream>>>(pack);
    CUDA_CHECK(cudaGetLastError());
}

void apply_registry(MoeDecodeArgs& args) {
    const Registry& reg = registry();
    if (args.w1 == nullptr && reg.count > 0) {
        args.w1 = reg.w1;
        args.w3 = reg.w3;
        args.w2 = reg.w2;
    }
    if (args.shared_w1 == nullptr && reg.sw1 != nullptr) {
        args.shared_w1 = reg.sw1;
        args.shared_s1 = reg.ss1;
        args.shared_w3 = reg.sw3;
        args.shared_s3 = reg.ss3;
        args.shared_w2 = reg.sw2;
        args.shared_s2 = reg.ss2;
    }
}

} // namespace

std::size_t moe_decode_workspace(int pairs, int slots, int shared_rows) {
    if (pairs < 0) pairs = 0;
    if (slots < 0) slots = 0;
    if (shared_rows < 0) shared_rows = 0;
    if (pairs == 0 && shared_rows == 0) return 0;
    return make_layout(pairs, slots, shared_rows, kExpertHidden, kExpertIntermediate).bytes;
}

int moe_decode_register_slot(const std::uint8_t* w1, const std::uint8_t* w3,
                             const std::uint8_t* w2) {
    Registry& reg = registry();
    if (reg.count >= kMaxSlots) return -1;
    if (w1) device_map(w1, kExpertIntermediate, kExpertHidden / 2);
    if (w3) device_map(w3, kExpertIntermediate, kExpertHidden / 2);
    if (w2) device_map(w2, kExpertHidden, kExpertIntermediate / 2);
    if (reg.w1 == nullptr) {
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&reg.w1), kMaxSlots * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&reg.w3), kMaxSlots * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&reg.w2), kMaxSlots * sizeof(void*)));
    }
    const int id = reg.count++;
    CUDA_CHECK(cudaMemcpy(reg.w1 + id, &w1, sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(reg.w3 + id, &w3, sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(reg.w2 + id, &w2, sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    return id;
}

void moe_decode_register_shared(const std::uint8_t* w1, const std::uint8_t* s1,
                                const std::uint8_t* w3, const std::uint8_t* s3,
                                const std::uint8_t* w2, const std::uint8_t* s2) {
    if (w1) device_map(w1, kExpertIntermediate, kExpertHidden);
    if (w3) device_map(w3, kExpertIntermediate, kExpertHidden);
    if (w2) device_map(w2, kExpertHidden, kExpertIntermediate);
    Registry& reg = registry();
    reg.sw1       = w1;
    reg.ss1       = s1;
    reg.sw3       = w3;
    reg.ss3       = s3;
    reg.sw2       = w2;
    reg.ss2       = s2;
}

void moe_decode_reset_slots() {
    Registry& reg = registry();
    reg.count     = 0;
    reg.sw1 = reg.ss1 = reg.sw3 = reg.ss3 = reg.sw2 = reg.ss2 = nullptr;
    for (TableMapsItem& item : table_maps_cache()) {
        if (item.dev != nullptr) { cudaFree(const_cast<CUtensorMap**>(item.dev)); }
    }
    table_maps_cache().clear();
    for (DeviceMapItem& item : device_map_cache()) {
        if (item.dev != nullptr) { cudaFree(item.dev); }
    }
    device_map_cache().clear();
}

void launch_moe_decode(const MoeDecodeArgs& incoming) {
    MoeDecodeArgs args = incoming;
    apply_registry(args);
    if (args.y == nullptr || args.workspace == nullptr) return;
    if (args.pairs <= 0 && args.shared_rows <= 0) return;
    if (args.pairs > 0 && (args.w1 == nullptr || args.w3 == nullptr || args.w2 == nullptr)) return;
    const int hidden = args.hidden;
    const int inter  = args.inter;
    if (hidden <= 0 || inter <= 0 || (hidden % 256) != 0 || (inter % 256) != 0) {
        throw std::invalid_argument(
            "decode MoE wants hidden and intermediate multiples of 256; use the linear path");
    }
    const Layout layout = make_layout(args.pairs, args.slots, args.shared_rows, hidden, inter);
    auto* base          = static_cast<char*>(args.workspace);
    auto* q             = reinterpret_cast<std::uint8_t*>(base + layout.q);
    auto* s             = reinterpret_cast<std::uint8_t*>(base + layout.s);
    auto* qs            = reinterpret_cast<std::uint8_t*>(base + layout.qs);
    auto* ss            = reinterpret_cast<std::uint8_t*>(base + layout.ss);
    auto* h             = reinterpret_cast<__nv_bfloat16*>(base + layout.h);
    auto* hs            = reinterpret_cast<__nv_bfloat16*>(base + layout.hs);
    auto* qh            = reinterpret_cast<std::uint8_t*>(base + layout.qh);
    auto* qhs           = reinterpret_cast<std::uint8_t*>(base + layout.qhs);
    auto* sh            = reinterpret_cast<std::uint8_t*>(base + layout.sh);
    auto* shs           = reinterpret_cast<std::uint8_t*>(base + layout.shs);

    const int* offsets = nullptr;
    auto* groups       = reinterpret_cast<Group*>(base + layout.groups);
    auto* n_groups     = reinterpret_cast<int*>(base + layout.n_groups);
    const bool small   = args.pairs > 0 && args.pairs <= kRouteSmallPairs && args.slots <= kMaxSlots;
    if (small) {
        auto* gather = reinterpret_cast<__nv_bfloat16*>(base + layout.gather);
        moe_route_small<<<1, kRouteThreads, 0, args.stream>>>(
            args.pair_slot, args.pair_token, args.pairs, args.slots,
            static_cast<const __nv_bfloat16*>(args.x_bf16), hidden, args.shared_rows, layout.max_groups,
            reinterpret_cast<int*>(base + layout.offsets), reinterpret_cast<int*>(base + layout.order), gather,
            groups, n_groups);
        CUDA_CHECK(cudaGetLastError());
        act_quant_e4m3(gather, hidden, args.pairs, hidden, q, s, args.stream);
    } else if (args.pairs > 0) {
        auto* counts = reinterpret_cast<int*>(base + layout.counts);
        auto* offs   = reinterpret_cast<int*>(base + layout.offsets);
        auto* cursor = reinterpret_cast<int*>(base + layout.cursor);
        auto* order  = reinterpret_cast<int*>(base + layout.order);
        auto* gather = reinterpret_cast<__nv_bfloat16*>(base + layout.gather);
        offsets      = offs;
        CUDA_CHECK(cudaMemsetAsync(counts, 0, static_cast<std::size_t>(args.slots) * sizeof(int),
                                   args.stream));
        const int blocks = std::max(1, (args.pairs + 255) / 256);
        moe_count_pairs<<<blocks, 256, 0, args.stream>>>(args.pair_slot, args.pairs, args.slots,
                                                         counts);
        moe_scan<<<1, 1, 0, args.stream>>>(counts, offs, args.slots);
        CUDA_CHECK(cudaMemcpyAsync(cursor, offs, static_cast<std::size_t>(args.slots) * sizeof(int),
                                   cudaMemcpyDeviceToDevice, args.stream));
        moe_scatter<<<blocks, 256, 0, args.stream>>>(args.pair_slot, args.pairs, args.slots, cursor,
                                                     order);
        const dim3 gather_grid((hidden + 255) / 256, args.pairs);
        moe_gather<<<gather_grid, 256, 0, args.stream>>>(
            static_cast<const __nv_bfloat16*>(args.x_bf16), args.pair_token, order,
            offs + args.slots, args.pairs, hidden, gather);
        act_quant_e4m3(gather, hidden, args.pairs, hidden, q, s, args.stream);
    }
    if (args.shared_rows > 0) {
        act_quant_e4m3(args.x_bf16, hidden, args.shared_rows, hidden, qs, ss, args.stream);
    }
    if (!small) {
        moe_build_groups<<<1, 1, 0, args.stream>>>(offsets, args.pairs > 0 ? args.slots : 0, args.shared_rows,
                                                   layout.max_groups, groups, n_groups);
    }
    launch_bulk(args, layout, 0, hidden, inter, q, s, qs, ss, h, hs);
    if (args.pairs > 0) act_quant_e4m3(h, inter, args.pairs, inter, qh, sh, args.stream);
    if (args.shared_rows > 0)
        act_quant_e4m3(hs, inter, args.shared_rows, inter, qhs, shs, args.stream);
    launch_bulk(args, layout, 1, hidden, inter, qh, sh, qhs, shs, h, hs);
}

void set_moe_decode_bulk_tight(bool tight) noexcept {
    g_moe_bulk_tight.store(tight, std::memory_order_relaxed);
}

int moe_decode_bulk_blocks_per_sm(int k, int tokens, bool up) {
    const bool tight   = g_moe_bulk_tight.load(std::memory_order_relaxed);
    const int act_rows = tight ? bulk_act_rows(tokens, tokens > 0 ? tokens : 0, 0) : 8;
    const int stages   = tight ? bulk_stages(k, up, act_rows) : 4;
    const int bytes    = smem_lay(k, up, act_rows, stages).total + 1024;
    set_smem(up ? 0 : 1, bytes);
    int blocks = 0;
    if (up) {
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, moe_bulk<0>, 128, bytes));
    } else {
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, moe_bulk<1>, 128, bytes));
    }
    return blocks;
}

} // namespace ninfer::ops::mx
