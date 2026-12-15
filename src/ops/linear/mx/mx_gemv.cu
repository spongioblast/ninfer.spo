#include "ops/linear/mx/mx_internal.h"

#include "core/device.h"
#include "ops/common/mbarrier.cuh"
#include "ops/common/mma.cuh"
#include "ops/linear/mx/mx_codec.cuh"

#include <cuda.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::mx {
namespace {

// Decode GEMV, M <= 8. One m16n8k32 block-scaled MMA covers 16 weight rows and 8
// tokens. Fragment map (SM120): group = lane>>2, quad = lane&3.
//   A row group:   a0 = k[quad*4, +4), a2 = k[16+quad*4, +4)
//   A row group+8: a1, a3 at those k offsets
//   B column group: b0 / b1 at the same k offsets
//   acc (group, 2*quad), (group, 2*quad+1), (group+8, 2*quad), (group+8, 2*quad+1)
// The bulk kernel copies 64x128 weight tiles with cp.async.bulk.tensor into a
// 4-stage ring (TMA 128B swizzle) so bytes in flight are shared memory, not
// registers. The register kernel below stays for shapes where it is faster.
// FP8 register path: streaming u32s, eight K blocks issued before any MMA.
// FP4 register path: one 16-byte load per row, expanded with a register LUT.
// Partial sums are folded so the fp32 chain stays inside
// |y-y_ref| <= 2e-6 * sum |a*w*sa*sw|.

__device__ __forceinline__ unsigned ld_stream_u32(const void* ptr) {
    unsigned value;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(value) : "l"(ptr));
    return value;
}

__device__ __forceinline__ uint4 ld_stream_v4(const void* ptr) {
    uint4 value;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
                 : "l"(ptr));
    return value;
}

// nibble i in bits [4*i, 4*i+4). Register LUT: mag 0..7 -> 00 30 38 3c 40 44 48 4c.
__device__ __forceinline__ unsigned expand4(unsigned nibbles16) {
    unsigned mags  = 0;
    unsigned signs = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned nib = (nibbles16 >> (4 * i)) & 0xfu;
        mags |= (nib & 7u) << (4 * i);
        signs |= ((nib & 8u) << 4) << (8 * i);
    }
    return __byte_perm(0x3c383000u, 0x4c484440u, mags) | signs;
}

__device__ __forceinline__ unsigned packed_half(uint4 value, int quad, int high) {
    const unsigned word = (quad < 2) ? (high ? value.z : value.x) : (high ? value.w : value.y);
    return (quad & 1) ? (word >> 16) : (word & 0xffffu);
}

__device__ __forceinline__ char* dynamic_smem() {
    extern __shared__ __align__(128) char smem[];
    return smem;
}

__device__ __forceinline__ void split_bounds(int split, int splits, int kb_count, int& base,
                                             int& len) {
    const int major = kb_count / splits;
    base            = split * major;
    const int end   = (split + 1 == splits) ? kb_count : base + major;
    len             = end - base;
}

template <bool Fp4>
__device__ __forceinline__ void
mma_step(unsigned a0, unsigned a1, unsigned a2, unsigned a3, int lane, int row0, int n, int k_rows,
         int group, int kb, int kb_count, int rows, int kb_local, int slice_len,
         const std::uint8_t* scales, const std::uint8_t* act, const std::uint8_t* act_scale,
         float& c0, float& c1, float& c2, float& c3) {
    const int grp  = lane >> 2;
    const int quad = lane & 3;
    unsigned sfa   = 0x7fu;
    if constexpr (Fp4) {
        if (quad == 0) {
            const int row = row0 + grp;
            if (row < n) {
                const std::int64_t global = static_cast<std::int64_t>(group) * k_rows + row;
                sfa                       = ld_u8(scales + global * kb_count + kb);
            }
        } else if (quad == 1) {
            const int row = row0 + grp + 8;
            if (row < n) {
                const std::int64_t global = static_cast<std::int64_t>(group) * k_rows + row;
                sfa                       = ld_u8(scales + global * kb_count + kb);
            }
        }
    } else if (quad <= 1 && row0 < n) {
        const std::int64_t global = static_cast<std::int64_t>(group) * k_rows + row0;
        sfa                       = ld_u8(scales + (global >> 5) * kb_count + kb);
    }
    unsigned b0 = 0, b1 = 0, sfb = 0x7fu;
    if (grp < rows) {
        const std::uint8_t* brow =
            act + (static_cast<std::int64_t>(grp) * slice_len + kb_local) * 32;
        b0 = *reinterpret_cast<const unsigned*>(brow + quad * 4);
        b1 = *reinterpret_cast<const unsigned*>(brow + 16 + quad * 4);
        if (quad == 0) sfb = act_scale[grp * slice_len + kb_local];
    }
    ninfer::ops::mma_mxfp8_e4m3_scaled(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, sfa, 0, 0, sfb, 0,
                                       0);
}

#define MX_FOLD_ONE(S0, S1, S2, S3)                                                                \
    do {                                                                                           \
        S0 += c0;                                                                                  \
        S1 += c1;                                                                                  \
        S2 += c2;                                                                                  \
        S3 += c3;                                                                                  \
        c0 = c1 = c2 = c3 = 0.f;                                                                   \
        ++slot;                                                                                    \
    } while (0)

#define MX_FOLD_SLOT()                                                                             \
    do {                                                                                           \
        switch (slot & 7) {                                                                        \
        case 0:                                                                                    \
            MX_FOLD_ONE(s00, s01, s02, s03);                                                       \
            break;                                                                                 \
        case 1:                                                                                    \
            MX_FOLD_ONE(s10, s11, s12, s13);                                                       \
            break;                                                                                 \
        case 2:                                                                                    \
            MX_FOLD_ONE(s20, s21, s22, s23);                                                       \
            break;                                                                                 \
        case 3:                                                                                    \
            MX_FOLD_ONE(s30, s31, s32, s33);                                                       \
            break;                                                                                 \
        case 4:                                                                                    \
            MX_FOLD_ONE(s40, s41, s42, s43);                                                       \
            break;                                                                                 \
        case 5:                                                                                    \
            MX_FOLD_ONE(s50, s51, s52, s53);                                                       \
            break;                                                                                 \
        case 6:                                                                                    \
            MX_FOLD_ONE(s60, s61, s62, s63);                                                       \
            break;                                                                                 \
        default:                                                                                   \
            MX_FOLD_ONE(s70, s71, s72, s73);                                                       \
            break;                                                                                 \
        }                                                                                          \
    } while (0)

#define MX_LD8(X0, X1, X2, X3, BASE)                                                               \
    do {                                                                                           \
        _Pragma("unroll") for (int step = 0; step < 8; ++step) {                                   \
            const std::uint8_t* mx_col =                                                           \
                row_lo + static_cast<std::int64_t>((BASE) + step) * 32 + quad * 4;                 \
            const std::uint8_t* mx_col_b =                                                         \
                row_hi + static_cast<std::int64_t>((BASE) + step) * 32 + quad * 4;                 \
            (X0)[step] = ld_stream_u32(mx_col);                                                    \
            (X2)[step] = ld_stream_u32(mx_col + 16);                                               \
            (X1)[step] = ld_stream_u32(mx_col_b);                                                  \
            (X3)[step] = ld_stream_u32(mx_col_b + 16);                                             \
        }                                                                                          \
    } while (0)

#define MX_MMA4(X0, X1, X2, X3, BASE, FROM)                                                        \
    do {                                                                                           \
        _Pragma("unroll") for (int step = 0; step < 4; ++step) {                                   \
            const int mx_at = (BASE) + (FROM) + step;                                              \
            mma_step<false>((X0)[(FROM) + step], (X1)[(FROM) + step], (X2)[(FROM) + step],         \
                            (X3)[(FROM) + step], lane, row0, n, n, group, mx_at, kb_count, rows,   \
                            mx_at - slice_base, slice_len, scales, act, act_sc, c0, c1, c2, c3);   \
        }                                                                                          \
    } while (0)

template <bool Fp4>
__global__ void mx_decode_kernel(const std::uint8_t* __restrict__ q,
                                 const std::uint8_t* __restrict__ s, int rows, int k, int n,
                                 int groups, const std::uint8_t* __restrict__ codes,
                                 const std::uint8_t* __restrict__ scales, void* __restrict__ out,
                                 std::int64_t ldo, int bf16_out, int splits,
                                 unsigned* __restrict__ counters, float* __restrict__ partial) {
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int tile  = static_cast<int>(blockIdx.x) * 4 + warp;
    const int split = static_cast<int>(blockIdx.y);
    const int group = static_cast<int>(blockIdx.z);
    const int tiles = (n + 15) >> 4;
    const int row0  = tile << 4;
    const int grp   = lane >> 2;
    const int quad  = lane & 3;

    const int kb_count = k >> 5;
    const int q_stride = groups * k;
    const int s_stride = groups * kb_count;
    int slice_base     = 0;
    int slice_len      = kb_count;
    split_bounds(split, splits, kb_count, slice_base, slice_len);

    char* smem           = dynamic_smem();
    std::uint8_t* act    = reinterpret_cast<std::uint8_t*>(smem);
    std::uint8_t* act_sc = act + 8 * slice_len * 32;
    const int k_bias     = group * k;
    const int scale_bias = group * kb_count;
    stage_rows(act, q + k_bias + static_cast<std::int64_t>(slice_base) * 32, rows, slice_len * 32, q_stride);
    stage_rows(act_sc, s + scale_bias + slice_base, rows, slice_len, s_stride);
    __syncthreads();

    if (tile >= tiles || group >= groups || row0 >= n) return;

    // Four-block chains, folded into eight fp32 partials. A single running sum over
    // K/32 blocks exceeds the 2e-6 * L1 test on the long shapes; this keeps each
    // chain short enough that the fp32 result stays inside that bound.
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    float s00 = 0.f, s01 = 0.f, s02 = 0.f, s03 = 0.f;
    float s10 = 0.f, s11 = 0.f, s12 = 0.f, s13 = 0.f;
    float s20 = 0.f, s21 = 0.f, s22 = 0.f, s23 = 0.f;
    float s30 = 0.f, s31 = 0.f, s32 = 0.f, s33 = 0.f;
    float s40 = 0.f, s41 = 0.f, s42 = 0.f, s43 = 0.f;
    float s50 = 0.f, s51 = 0.f, s52 = 0.f, s53 = 0.f;
    float s60 = 0.f, s61 = 0.f, s62 = 0.f, s63 = 0.f;
    float s70 = 0.f, s71 = 0.f, s72 = 0.f, s73 = 0.f;
    int slot         = 0;
    const int kb_end = slice_base + slice_len;
    int kb           = slice_base;
    const std::uint8_t* row_lo =
        codes + ((static_cast<std::int64_t>(group) * n + row0 + grp) * (Fp4 ? (k >> 1) : k));
    const std::uint8_t* row_hi =
        codes + ((static_cast<std::int64_t>(group) * n + row0 + grp + 8) * (Fp4 ? (k >> 1) : k));
    if constexpr (Fp4) {
        const int stride = 16;
        for (; kb + 4 <= kb_end; kb += 4) {
            const uint4 p0 = ld_stream_v4(row_lo + static_cast<std::int64_t>(kb) * stride);
            const uint4 q0 = ld_stream_v4(row_hi + static_cast<std::int64_t>(kb) * stride);
            const uint4 p1 = ld_stream_v4(row_lo + static_cast<std::int64_t>(kb + 1) * stride);
            const uint4 q1 = ld_stream_v4(row_hi + static_cast<std::int64_t>(kb + 1) * stride);
            const uint4 p2 = ld_stream_v4(row_lo + static_cast<std::int64_t>(kb + 2) * stride);
            const uint4 q2 = ld_stream_v4(row_hi + static_cast<std::int64_t>(kb + 2) * stride);
            const uint4 p3 = ld_stream_v4(row_lo + static_cast<std::int64_t>(kb + 3) * stride);
            const uint4 q3 = ld_stream_v4(row_hi + static_cast<std::int64_t>(kb + 3) * stride);
            mma_step<true>(expand4(packed_half(p0, quad, 0)), expand4(packed_half(q0, quad, 0)),
                           expand4(packed_half(p0, quad, 1)), expand4(packed_half(q0, quad, 1)),
                           lane, row0, n, n, group, kb, kb_count, rows, kb - slice_base, slice_len,
                           scales, act, act_sc, c0, c1, c2, c3);
            mma_step<true>(expand4(packed_half(p1, quad, 0)), expand4(packed_half(q1, quad, 0)),
                           expand4(packed_half(p1, quad, 1)), expand4(packed_half(q1, quad, 1)),
                           lane, row0, n, n, group, kb + 1, kb_count, rows, kb + 1 - slice_base,
                           slice_len, scales, act, act_sc, c0, c1, c2, c3);
            mma_step<true>(expand4(packed_half(p2, quad, 0)), expand4(packed_half(q2, quad, 0)),
                           expand4(packed_half(p2, quad, 1)), expand4(packed_half(q2, quad, 1)),
                           lane, row0, n, n, group, kb + 2, kb_count, rows, kb + 2 - slice_base,
                           slice_len, scales, act, act_sc, c0, c1, c2, c3);
            mma_step<true>(expand4(packed_half(p3, quad, 0)), expand4(packed_half(q3, quad, 0)),
                           expand4(packed_half(p3, quad, 1)), expand4(packed_half(q3, quad, 1)),
                           lane, row0, n, n, group, kb + 3, kb_count, rows, kb + 3 - slice_base,
                           slice_len, scales, act, act_sc, c0, c1, c2, c3);
            MX_FOLD_SLOT();
        }
        for (; kb < kb_end; ++kb) {
            const uint4 plo = ld_stream_v4(row_lo + static_cast<std::int64_t>(kb) * stride);
            const uint4 phi = ld_stream_v4(row_hi + static_cast<std::int64_t>(kb) * stride);
            mma_step<true>(expand4(packed_half(plo, quad, 0)), expand4(packed_half(phi, quad, 0)),
                           expand4(packed_half(plo, quad, 1)), expand4(packed_half(phi, quad, 1)),
                           lane, row0, n, n, group, kb, kb_count, rows, kb - slice_base, slice_len,
                           scales, act, act_sc, c0, c1, c2, c3);
        }
    } else {
        // Eight K blocks in registers, and the next eight issued before those MMAs.
        unsigned a0[8], a1[8], a2[8], a3[8];
        unsigned b0[8], b1[8], b2[8], b3[8];
        while (kb + 16 <= kb_end) {
            MX_LD8(a0, a1, a2, a3, kb);
            MX_LD8(b0, b1, b2, b3, kb + 8);
            asm volatile("" ::: "memory");
            MX_MMA4(a0, a1, a2, a3, kb, 0);
            MX_FOLD_SLOT();
            MX_MMA4(a0, a1, a2, a3, kb, 4);
            MX_FOLD_SLOT();
            MX_MMA4(b0, b1, b2, b3, kb + 8, 0);
            MX_FOLD_SLOT();
            MX_MMA4(b0, b1, b2, b3, kb + 8, 4);
            MX_FOLD_SLOT();
            kb += 16;
        }
        if (kb + 8 <= kb_end) {
            MX_LD8(a0, a1, a2, a3, kb);
            asm volatile("" ::: "memory");
            MX_MMA4(a0, a1, a2, a3, kb, 0);
            MX_FOLD_SLOT();
            MX_MMA4(a0, a1, a2, a3, kb, 4);
            MX_FOLD_SLOT();
            kb += 8;
        }
        for (; kb < kb_end; ++kb) {
            const std::uint8_t* col   = row_lo + static_cast<std::int64_t>(kb) * 32 + quad * 4;
            const std::uint8_t* col_b = row_hi + static_cast<std::int64_t>(kb) * 32 + quad * 4;
            mma_step<false>(ld_stream_u32(col), ld_stream_u32(col_b), ld_stream_u32(col + 16),
                            ld_stream_u32(col_b + 16), lane, row0, n, n, group, kb, kb_count, rows,
                            kb - slice_base, slice_len, scales, act, act_sc, c0, c1, c2, c3);
        }
    }

    auto pair           = [](float a, float b, float c, float d) { return (a + b) + (c + d); };
    const float vals[4] = {pair(s00, s10, s20, s30) + pair(s40, s50, s60, s70) + c0,
                           pair(s01, s11, s21, s31) + pair(s41, s51, s61, s71) + c1,
                           pair(s02, s12, s22, s32) + pair(s42, s52, s62, s72) + c2,
                           pair(s03, s13, s23, s33) + pair(s43, s53, s63, s73) + c3};
    const int acc_m     = lane >> 2;
    const int token0    = 2 * (lane & 3);
    const int cols[4]   = {row0 + acc_m, row0 + acc_m, row0 + acc_m + 8, row0 + acc_m + 8};
    const int toks[4]   = {token0, token0 + 1, token0, token0 + 1};
    const int n_total   = groups * n;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (toks[i] >= rows || cols[i] >= n) continue;
        const int col = group * n + cols[i];
        if (splits == 1) {
            store_out(out, ldo, toks[i], col, vals[i], bf16_out != 0);
        } else {
            partial[(static_cast<std::int64_t>(split) * rows + toks[i]) * n_total + col] = vals[i];
        }
    }
    if (splits > 1) {
        __threadfence();
        unsigned ticket = 0;
        if (lane == 0) {
            ticket = atomicInc(counters + static_cast<std::int64_t>(group) * tiles + tile,
                               static_cast<unsigned>(splits - 1));
        }
        ticket = __shfl_sync(0xffffffffu, ticket, 0);
        if (ticket == static_cast<unsigned>(splits - 1)) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (toks[i] >= rows || cols[i] >= n) continue;
                const int col = group * n + cols[i];
                float chunk   = 0.f;
                int got       = 0;
                float sum     = 0.f;
                for (int sp = 0; sp < splits; ++sp) {
                    chunk +=
                        partial[(static_cast<std::int64_t>(sp) * rows + toks[i]) * n_total + col];
                    if (++got == 4) {
                        sum += chunk;
                        chunk = 0.f;
                        got   = 0;
                    }
                }
                sum += chunk;
                store_out(out, ldo, toks[i], col, sum, bf16_out != 0);
            }
        }
    }
}

#undef MX_FOLD_ONE
#undef MX_FOLD_SLOT
#undef MX_LD8
#undef MX_MMA4

// 64 weight rows x 128 bytes of K, four stages. TMA applies the 128B swizzle
// physical = logical ^ ((row & 7) << 4), which keeps a warp's fragment loads
// on distinct banks. Scales for the K slice sit beside the ring.
constexpr int kBulkRows   = 64;
constexpr int kBulkBytes  = 128;
constexpr int kBulkStages = 4;
constexpr int kBulkStage  = kBulkRows * kBulkBytes;

struct alignas(64) MxBulkMap {
    CUtensorMap codes;
};

struct BulkLayout {
    int weight_off = 0;
    int scale_off  = 0;
    int bar_off    = 0;
    int total      = 0;
};

__host__ __device__ BulkLayout bulk_layout(bool fp4, int slice_len) {
    BulkLayout layout;
    const int act = 8 * slice_len * 32 + 8 * slice_len;
    // 128B TMA swizzle is a function of the absolute shared address. The tile base
    // has to be 1024-byte aligned or the fragment loads decode the wrong bytes.
    layout.weight_off = (act + 1023) & ~1023;
    const int scales  = (fp4 ? kBulkRows : 2) * slice_len;
    layout.scale_off  = layout.weight_off + kBulkStages * kBulkStage;
    const int bars    = layout.scale_off + scales;
    layout.bar_off    = (bars + 7) & ~7;
    layout.total =
        (layout.bar_off + kBulkStages * static_cast<int>(sizeof(std::uint64_t)) + 127) & ~127;
    return layout;
}

__device__ __forceinline__ unsigned ld_swizzled(const std::uint8_t* stage, int row, int logical) {
    const int physical = logical ^ ((row & 7) << 4);
    return *reinterpret_cast<const unsigned*>(stage + row * kBulkBytes + physical);
}

__device__ __forceinline__ uint4 ld_swizzled4(const std::uint8_t* stage, int row, int logical) {
    const int physical = logical ^ ((row & 7) << 4);
    return *reinterpret_cast<const uint4*>(stage + row * kBulkBytes + physical);
}

__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* map, int k_byte, int row,
                                            std::uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];" ::"r"(smem_addr(dst)),
                 "l"(map), "r"(k_byte), "r"(row), "r"(smem_addr(bar))
                 : "memory");
}

#define MXB_FOLD()                                                                                 \
    do {                                                                                           \
        switch (slot & 7) {                                                                        \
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
        ++slot;                                                                                    \
    } while (0)

template <bool Fp4>
__global__ void
mx_bulk_kernel(const __grid_constant__ MxBulkMap mapped, const std::uint8_t* __restrict__ q,
               const std::uint8_t* __restrict__ s, int tokens, int k, int n, int groups,
               const std::uint8_t* __restrict__ scales, void* __restrict__ out, std::int64_t ldo,
               int bf16_out, int splits, int workers, unsigned* __restrict__ counters,
               float* __restrict__ partial) {
    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const int warp     = static_cast<int>(threadIdx.x) >> 5;
    const int tid      = static_cast<int>(threadIdx.x);
    const int sg       = static_cast<int>(blockIdx.x) / workers;
    const int worker   = static_cast<int>(blockIdx.x) - sg * workers;
    const int split    = sg % splits;
    const int group    = sg / splits;
    const int tiles64  = n >> 6;
    const int kb_count = k >> 5;
    const int q_stride = groups * k;
    const int s_stride = groups * kb_count;
    int slice_base     = 0;
    int slice_len      = kb_count;
    split_bounds(split, splits, kb_count, slice_base, slice_len);
    const BulkLayout layout = bulk_layout(Fp4, slice_len);
    char* smem              = dynamic_smem();
    std::uint8_t* act       = reinterpret_cast<std::uint8_t*>(smem);
    std::uint8_t* act_sc    = act + 8 * slice_len * 32;
    std::uint8_t* weights   = reinterpret_cast<std::uint8_t*>(smem + layout.weight_off);
    std::uint8_t* sc        = reinterpret_cast<std::uint8_t*>(smem + layout.scale_off);
    auto* bars              = reinterpret_cast<std::uint64_t*>(smem + layout.bar_off);

    const int k_bias     = group * k;
    const int scale_bias = group * kb_count;
    stage_rows(act, q + k_bias + static_cast<std::int64_t>(slice_base) * 32, tokens, slice_len * 32, q_stride);
    stage_rows(act_sc, s + scale_bias + slice_base, tokens, slice_len, s_stride);
    __syncthreads();

    constexpr int k_per_stage = Fp4 ? 8 : 4;
    const int nstage          = slice_len / k_per_stage;
    const int k_byte0         = slice_base * (Fp4 ? 16 : 32);
    const int grp             = lane >> 2;
    const int quad            = lane & 3;
    const int tiles16         = (n + 15) >> 4;
    const int n_total         = groups * n;

    for (int tile = worker; tile < tiles64; tile += workers) {
        const int row0 = tile * kBulkRows + warp * 16;
        if (tid == 0) {
#pragma unroll
            for (int stage = 0; stage < kBulkStages; ++stage) cta_mbarrier_init(bars + stage, 1);
            cta_mbarrier_fence_init();
        }
        __syncthreads();
        auto issue = [&](int stage, int seq) {
            cta_mbarrier_arrive_expect_tx(bars + stage, kBulkStage);
            tma_load_2d(weights + stage * kBulkStage, &mapped.codes, k_byte0 + seq * kBulkBytes,
                        group * n + tile * kBulkRows, bars + stage);
        };
        if (tid == 0) {
            const int warm = nstage < kBulkStages ? nstage : kBulkStages;
            for (int seq = 0; seq < warm; ++seq) issue(seq, seq);
        }

        // kBulkRows scale rows (FP4) or two 32-row blocks (FP8), this split's slice of each.
        const int scale_row = Fp4 ? group * n + tile * kBulkRows : (group * n + tile * kBulkRows) >> 5;
        stage_rows(sc, scales + static_cast<std::int64_t>(scale_row) * kb_count + slice_base, Fp4 ? kBulkRows : 2,
                   slice_len, kb_count);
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
        int slot = 0;
        for (int seq = 0; seq < nstage; ++seq) {
            const int stage = seq % kBulkStages;
            cta_mbarrier_wait(bars + stage, static_cast<unsigned>((seq / kBulkStages) & 1));
            const std::uint8_t* stage_ptr = weights + stage * kBulkStage;
            const int row_a               = warp * 16 + grp;
#pragma unroll
            for (int step = 0; step < k_per_stage; ++step) {
                const int kb_local = seq * k_per_stage + step;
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
                        sfa = sc[(warp * 16 + grp) * slice_len + kb_local];
                    else if (quad == 1)
                        sfa = sc[(warp * 16 + grp + 8) * slice_len + kb_local];
                } else if (quad <= 1) {
                    sfa = sc[(warp >> 1) * slice_len + kb_local];
                }
                unsigned b0 = 0, b1 = 0, sfb = 0x7fu;
                if (grp < tokens) {
                    const std::uint8_t* brow = act + (grp * slice_len + kb_local) * 32;
                    b0                       = *reinterpret_cast<const unsigned*>(brow + quad * 4);
                    b1 = *reinterpret_cast<const unsigned*>(brow + 16 + quad * 4);
                    if (quad == 0) sfb = act_sc[grp * slice_len + kb_local];
                }
                ninfer::ops::mma_mxfp8_e4m3_scaled(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, sfa, 0,
                                                   0, sfb, 0, 0);
                if ((step & 3) == 3) MXB_FOLD();
            }
            __syncthreads();
            if (tid == 0 && seq + kBulkStages < nstage) issue(stage, seq + kBulkStages);
            __syncthreads();
        }

        auto pair           = [](float a, float b, float c, float d) { return (a + b) + (c + d); };
        const float vals[4] = {pair(s00, s10, s20, s30) + pair(s40, s50, s60, s70) + c0,
                               pair(s01, s11, s21, s31) + pair(s41, s51, s61, s71) + c1,
                               pair(s02, s12, s22, s32) + pair(s42, s52, s62, s72) + c2,
                               pair(s03, s13, s23, s33) + pair(s43, s53, s63, s73) + c3};
        const int acc_m     = lane >> 2;
        const int token0    = 2 * (lane & 3);
        const int cols[4]   = {row0 + acc_m, row0 + acc_m, row0 + acc_m + 8, row0 + acc_m + 8};
        const int toks[4]   = {token0, token0 + 1, token0, token0 + 1};
        const int tile16    = (tile * kBulkRows) / 16 + warp;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (toks[i] >= tokens || cols[i] >= n) continue;
            const int col = group * n + cols[i];
            if (splits == 1) {
                store_out(out, ldo, toks[i], col, vals[i], bf16_out != 0);
            } else {
                partial[(static_cast<std::int64_t>(split) * tokens + toks[i]) * n_total + col] =
                    vals[i];
            }
        }
        if (splits > 1) {
            __threadfence();
            unsigned ticket = 0;
            if (lane == 0) {
                ticket = atomicInc(counters + static_cast<std::int64_t>(group) * tiles16 + tile16,
                                   static_cast<unsigned>(splits - 1));
            }
            ticket = __shfl_sync(0xffffffffu, ticket, 0);
            if (ticket == static_cast<unsigned>(splits - 1)) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (toks[i] >= tokens || cols[i] >= n) continue;
                    const int col = group * n + cols[i];
                    float chunk   = 0.f;
                    int got       = 0;
                    float sum     = 0.f;
                    for (int sp = 0; sp < splits; ++sp) {
                        chunk +=
                            partial[(static_cast<std::int64_t>(sp) * tokens + toks[i]) * n_total +
                                    col];
                        if (++got == 4) {
                            sum += chunk;
                            chunk = 0.f;
                            got   = 0;
                        }
                    }
                    sum += chunk;
                    store_out(out, ldo, toks[i], col, sum, bf16_out != 0);
                }
            }
        }
        __syncthreads();
    }
}

#undef MXB_FOLD

int device_sms();
int decode_splits(int n, int k, int groups, int sms);
std::size_t decode_counter_bytes(int n, int groups);

// Register kernel wins these shapes on the graph replay (TB/s). The bulk ring
// is faster on the other aligned shapes, including wq_b, wo_b, wo_a, and the
// shared-expert pair.
bool bulk_skip(bool fp4, int n, int k, int groups) {
    if (groups != 1) return false;
    if (!fp4 && n == 1280 && k == 5120) return true;
    if (!fp4 && n == 512 && k == 5120) return true;
    if (fp4 && n == 5120 && k == 2304) return true;
    return false;
}

bool bulk_geometry(bool fp4, int n, int k) {
    if (n < kBulkRows || (n & (kBulkRows - 1))) return false;
    const int row = fp4 ? (k >> 1) : k;
    return row >= kBulkBytes && (row & (kBulkBytes - 1)) == 0 && (k & 31) == 0;
}

bool use_bulk(bool fp4, int n, int k, int groups) {
    return bulk_geometry(fp4, n, k) && !bulk_skip(fp4, n, k, groups);
}

// Split K so the grid fills the SMs, and each split still has a run of 128-byte
// stages (four when that still covers the SMs, otherwise two).
int bulk_splits(bool fp4, int n, int k, int groups, int sms) {
    const int row    = fp4 ? (k >> 1) : k;
    const int stages = row >> 7;
    const int tiles  = (n >> 6) * (groups > 0 ? groups : 1);
    if (stages < 1 || tiles < 1 || sms <= 0) return 1;
    const int target = (sms + tiles - 1) / tiles;
    auto choose      = [&](int min_stages) {
        int cap = stages / min_stages;
        if (cap < 1) cap = 1;
        int best_lo = 1;
        int best_hi = 0;
        for (int s = 1; s <= cap; ++s) {
            if (stages % s) continue;
            if (s <= target) best_lo = s;
            if (s >= target && (best_hi == 0 || s < best_hi)) best_hi = s;
        }
        return best_hi ? best_hi : best_lo;
    };
    const int roomy = choose(4);
    if (tiles * roomy >= sms) return roomy;
    return choose(2);
}

int chosen_splits(bool fp4, int n, int k, int groups, int sms, bool allow_split) {
    if (!allow_split) return 1;
    if (use_bulk(fp4, n, k, groups)) return bulk_splits(fp4, n, k, groups, sms);
    return decode_splits(n, k, groups, sms);
}

template <bool Fp4>
void launch_bulk(const LinearSpec& spec, int tokens, const std::uint8_t* q, const std::uint8_t* s,
                 void* out) {
    const bool allow        = spec.workspace != nullptr;
    const int sms           = device_sms();
    const int splits        = chosen_splits(Fp4, spec.n, spec.k, spec.groups, sms, allow);
    const int slice         = (spec.k >> 5) / splits;
    const BulkLayout layout = bulk_layout(Fp4, slice);
    auto* kernel            = mx_bulk_kernel<Fp4>;
    static int smem_cap     = 0;
    if (layout.total > smem_cap) {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        layout.total));
        smem_cap = layout.total;
    }
    const int row_bytes = Fp4 ? (spec.k >> 1) : spec.k;
    const std::uint64_t dims[]{static_cast<std::uint64_t>(row_bytes),
                               static_cast<std::uint64_t>(spec.groups) *
                                   static_cast<std::uint64_t>(spec.n)};
    const std::uint64_t strides[]{static_cast<std::uint64_t>(row_bytes)};
    const std::uint32_t box[]{static_cast<std::uint32_t>(kBulkBytes),
                              static_cast<std::uint32_t>(kBulkRows)};
    const std::uint32_t steps[]{1u, 1u};
    MxBulkMap mapped{};
    const CUresult status = cuTensorMapEncodeTiled(
        &mapped.codes, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<std::uint8_t*>(spec.w_codes),
        dims, strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (status != CUDA_SUCCESS) {
        const char* name = nullptr;
        cuGetErrorName(status, &name);
        throw std::runtime_error(std::string("mx gemv tensor map: ") +
                                 (name ? name : "CUDA error"));
    }
    const int sg      = splits * spec.groups;
    const int tiles   = spec.n >> 6;
    static int per_sm = 0;
    if (per_sm <= 0) {
        int dev = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(
            cudaDeviceGetAttribute(&per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
        if (per_sm <= 0) per_sm = layout.total;
    }
    const int want = (layout.total * 2 <= per_sm) ? sms * 2 : sms;
    int workers    = (want + sg - 1) / sg;
    if (workers > tiles) workers = tiles;
    if (workers < 1) workers = 1;
    const int grid     = workers * sg;
    const int bf16     = spec.dtype == OutDType::BF16 ? 1 : 0;
    unsigned* counters = nullptr;
    float* partial     = nullptr;
    if (splits > 1 && spec.workspace != nullptr) {
        const std::size_t counters_b = decode_counter_bytes(spec.n, spec.groups);
        partial  = reinterpret_cast<float*>(static_cast<char*>(spec.workspace) + counters_b);
        // A scratch buffer is not zero. atomicInc only wraps a counter that starts at 0;
        // a stale value drops the store or adds the partials before every split has written.
        counters = static_cast<unsigned*>(spec.workspace);
        CUDA_CHECK(cudaMemsetAsync(counters, 0, counters_b, spec.stream));
    }
    kernel<<<grid, 128, layout.total, spec.stream>>>(mapped, q, s, tokens, spec.k, spec.n,
                                                     spec.groups, spec.w_scales, out, spec.ldo,
                                                     bf16, splits, workers, counters, partial);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void mx_stream_read_kernel(const std::uint8_t* __restrict__ src, std::size_t bytes,
                                      unsigned* __restrict__ sink) {
    const std::size_t nvec = bytes >> 4;
    unsigned acc           = 0;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < nvec;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const uint4 value = ld_stream_v4(src + i * 16);
        acc += value.x + value.y + value.z + value.w;
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 16);
    acc += __shfl_xor_sync(0xffffffffu, acc, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if ((threadIdx.x & 31) == 0) atomicAdd(sink, acc);
}

int device_sms() {
    static int sms = 0;
    if (sms > 0) return sms;
    int dev = 0;
    int got = 1;
    if (cudaGetDevice(&dev) != cudaSuccess) return 1;
    if (cudaDeviceGetAttribute(&got, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return 1;
    sms = got > 0 ? got : 1;
    return sms;
}

// One warp owns 16 rows. Split K so a big shape launches about 14 warps per SM,
// and keep at least 8 K-blocks in each split (16 when that still leaves 12 warps
// per SM) so eight loads can sit in flight.
int decode_splits(int n, int k, int groups, int sms) {
    if (n <= 0 || k < 32 || sms <= 0) return 1;
    const int tiles = (n + 15) >> 4;
    const int warps = tiles * (groups > 0 ? groups : 1);
    const int kb    = k >> 5;
    if (warps <= 0 || kb < 8) return 1;
    const int target = sms * 14;
    int splits       = (target + warps - 1) / warps;
    if (splits < 1) splits = 1;
    int cap               = kb / 8;
    const int roomy       = kb / 16;
    const int wide_enough = sms * 12;
    if (roomy >= 1 && warps * roomy >= wide_enough) cap = roomy;
    if (splits > cap) splits = cap;
    if (splits < 1) splits = 1;
    return splits;
}

std::size_t decode_counter_bytes(int n, int groups) {
    const int tiles = (n + 15) >> 4;
    std::size_t bytes =
        static_cast<std::size_t>(tiles) * static_cast<std::size_t>(groups) * sizeof(unsigned);
    return (bytes + 255u) & ~std::size_t{255};
}

int max_slice(int k, int splits) {
    const int kb    = k >> 5;
    const int major = kb / splits;
    const int last  = kb - (splits - 1) * major;
    return last > major ? last : major;
}

template <bool Fp4>
void launch_decode(const LinearSpec& spec, int rows, const std::uint8_t* q, const std::uint8_t* s,
                   void* out) {
    if (use_bulk(Fp4, spec.n, spec.k, spec.groups)) {
        launch_bulk<Fp4>(spec, rows, q, s, out);
        return;
    }
    const bool allow    = spec.workspace != nullptr;
    const int splits    = allow ? decode_splits(spec.n, spec.k, spec.groups, device_sms()) : 1;
    const int slice     = max_slice(spec.k, splits);
    const int smem      = 8 * slice * 32 + 8 * slice;
    auto* kernel        = mx_decode_kernel<Fp4>;
    static int smem_cap = 0;
    if (smem > smem_cap) {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        smem_cap = smem;
    }
    const int tiles = (spec.n + 15) >> 4;
    const dim3 grid((tiles + 3) >> 2, splits, spec.groups);
    const int bf16     = spec.dtype == OutDType::BF16 ? 1 : 0;
    unsigned* counters = nullptr;
    float* partial     = nullptr;
    if (splits > 1 && spec.workspace != nullptr) {
        const std::size_t counters_b = decode_counter_bytes(spec.n, spec.groups);
        partial  = reinterpret_cast<float*>(static_cast<char*>(spec.workspace) + counters_b);
        counters = static_cast<unsigned*>(spec.workspace);
        CUDA_CHECK(cudaMemsetAsync(counters, 0, counters_b, spec.stream));
    }
    kernel<<<grid, 128, smem, spec.stream>>>(q, s, rows, spec.k, spec.n, spec.groups, spec.w_codes,
                                             spec.w_scales, out, spec.ldo, bf16, splits, counters,
                                             partial);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

std::size_t mx_decode_workspace(int m, int k, int n, int groups) {
    if (m <= 0 || m >= 32 || n <= 0 || k <= 0 || groups <= 0) return 0;
    const int sms = device_sms();
    // The same query serves FP8 and FP4. Size it for whichever kernel each one runs.
    int splits = chosen_splits(false, n, k, groups, sms, true);
    splits     = std::max(splits, chosen_splits(true, n, k, groups, sms, true));
    if (splits <= 1) return 0;
    const int rows            = m < 8 ? m : 8;
    const std::size_t partial = static_cast<std::size_t>(splits) * static_cast<std::size_t>(rows) *
                                static_cast<std::size_t>(groups) * static_cast<std::size_t>(n) *
                                sizeof(float);
    return decode_counter_bytes(n, groups) + partial;
}

void mx_stream_read(const void* src, std::size_t bytes, unsigned* sink, cudaStream_t stream) {
    if (src == nullptr || sink == nullptr || bytes < 16) return;
    const int sms = device_sms();
    mx_stream_read_kernel<<<sms * 8, 256, 0, stream>>>(static_cast<const std::uint8_t*>(src), bytes,
                                                       sink);
    CUDA_CHECK(cudaGetLastError());
}

void launch_mx_gemv(const LinearSpec& spec) {
    if (spec.m <= 0 || spec.n <= 0 || spec.k <= 0 || spec.groups <= 0) return;
    const int q_stride = spec.groups * spec.k;
    const int s_stride = spec.groups * (spec.k >> 5);
    const int elem     = spec.dtype == OutDType::BF16 ? static_cast<int>(sizeof(__nv_bfloat16))
                                                      : static_cast<int>(sizeof(float));
    for (int row0 = 0; row0 < spec.m; row0 += 8) {
        const int rows = std::min(8, spec.m - row0);
        const auto* q  = spec.q + static_cast<std::int64_t>(row0) * q_stride;
        const auto* s  = spec.s + static_cast<std::int64_t>(row0) * s_stride;
        void* out =
            static_cast<char*>(spec.out) + static_cast<std::int64_t>(row0) * spec.ldo * elem;
        if (spec.fp4)
            launch_decode<true>(spec, rows, q, s, out);
        else
            launch_decode<false>(spec, rows, q, s, out);
    }
}

} // namespace ninfer::ops::mx
