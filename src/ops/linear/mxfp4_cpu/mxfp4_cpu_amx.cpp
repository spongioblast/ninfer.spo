#include "ops/linear/mxfp4_cpu/mxfp4_cpu_detail.h"

#include "core/cpu_isa.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>

#include <immintrin.h>

namespace ninfer::ops::mxcpu::detail {
namespace {

// Tiles 0..3 are 16x16 FP32 accumulators, tile 4 is A, tile 5 is B.
// A 4x1 block is 64 rows by 16 columns: one 1 KB B tile feeds every row.
void configure_tiles() {
    alignas(64) unsigned char config[64] = {};
    config[0]                            = 1;
    auto* colsb                          = reinterpret_cast<std::uint16_t*>(config + 16);
    for (int tile = 0; tile < 6; ++tile) {
        colsb[tile]       = 64;
        config[48 + tile] = 16;
    }
    _tile_loadconfig(config);
}

// E2M1 at exponent bias 127. Nibbles 0 and 8 are zero and must stay zero when scaled.
alignas(32) constexpr std::uint16_t kE2m1Bf16[16] = {
    0x0000, 0x3f00, 0x3f80, 0x3fc0, 0x4000, 0x4040, 0x4080, 0x40c0,
    0x0000, 0xbf00, 0xbf80, 0xbfc0, 0xc000, 0xc040, 0xc080, 0xc0c0,
};

struct ScaleOps {
    __m256i lut;
    __m256i nibble_mask;
    __m256i mag_mask;
    __m256i exp_mask;
    __m256i man_mask;
    __m256i sign_mask;
    __m256i inf_bits;
    __m256i one;
    __m256i exp_max;
    __m256i zero;
};

ScaleOps scale_ops() {
    ScaleOps ops;
    ops.lut         = _mm256_load_si256(reinterpret_cast<const __m256i*>(kE2m1Bf16));
    ops.nibble_mask = _mm256_set1_epi16(0x0f);
    ops.mag_mask    = _mm256_set1_epi16(7);
    ops.exp_mask    = _mm256_set1_epi16(0xff);
    ops.man_mask    = _mm256_set1_epi16(0x7f);
    ops.sign_mask   = _mm256_set1_epi16(static_cast<short>(0x8000));
    ops.inf_bits    = _mm256_set1_epi16(static_cast<short>(0x7f80));
    ops.one         = _mm256_set1_epi16(1);
    ops.exp_max     = _mm256_set1_epi16(254);
    ops.zero        = _mm256_setzero_si256();
    return ops;
}

// bits * 2^(scale-127). Adding ((scale-127) << 7) touches only the exponent. A zero nibble
// (magnitude 0, including negative zero) stays zero.
__forceinline __m256i apply_scale_fast(const ScaleOps& ops, __m256i bits, __m256i index,
                                       int scale) {
    const __m256i live = _mm256_cmpgt_epi16(_mm256_and_si256(index, ops.mag_mask), ops.zero);
    const __m256i delta =
        _mm256_and_si256(_mm256_set1_epi16(static_cast<short>((scale - 127) << 7)), live);
    return _mm256_add_epi16(bits, delta);
}

// Scales outside [10, 240] can overflow or underflow.
__declspec(noinline) __m256i apply_scale_clamped(const ScaleOps& ops, __m256i bits, __m256i index,
                                                 int scale) {
    const __m256i magnitude = _mm256_and_si256(index, ops.mag_mask);
    const __m256i live      = _mm256_cmpgt_epi16(magnitude, ops.zero);
    if (scale >= 10 && scale <= 240) { return apply_scale_fast(ops, bits, index, scale); }
    const __m256i bias    = _mm256_set1_epi16(static_cast<short>(scale - 127));
    const __m256i old_exp = _mm256_and_si256(_mm256_srli_epi16(bits, 7), ops.exp_mask);
    const __m256i new_exp = _mm256_add_epi16(old_exp, bias);
    const __m256i normal  = _mm256_or_si256(
        _mm256_and_si256(bits, ops.sign_mask),
        _mm256_or_si256(_mm256_slli_epi16(new_exp, 7), _mm256_and_si256(bits, ops.man_mask)));
    const __m256i overflow  = _mm256_cmpgt_epi16(new_exp, ops.exp_max);
    const __m256i underflow = _mm256_cmpgt_epi16(ops.one, new_exp);
    const __m256i inf       = _mm256_or_si256(_mm256_and_si256(bits, ops.sign_mask), ops.inf_bits);
    __m256i result          = _mm256_blendv_epi8(normal, ops.zero, underflow);
    result                  = _mm256_blendv_epi8(result, inf, overflow);
    return _mm256_and_si256(result, live);
}

__forceinline __m256i apply_scale(const ScaleOps& ops, __m256i bits, __m256i index, int scale) {
    if (scale >= 10 && scale <= 240) { return apply_scale_fast(ops, bits, index, scale); }
    return apply_scale_clamped(ops, bits, index, scale);
}

// Eight K-pairs as uint32 {even BF16, odd BF16}. 128-bit unpack only: a 256-bit unpack
// would swap the middle columns.
__forceinline __m256i interleave8(__m128i even, __m128i odd) {
    return _mm256_set_m128i(_mm_unpackhi_epi16(even, odd), _mm_unpacklo_epi16(even, odd));
}

// 8 columns x 8 K-pairs. A 16-ZMM transpose spills out of the register file; eight YMM
// registers stay there. Unpack is lane-local and permute2x128 finishes the transpose.
__forceinline void transpose8(__m256i& r0, __m256i& r1, __m256i& r2, __m256i& r3, __m256i& r4,
                              __m256i& r5, __m256i& r6, __m256i& r7) {
    const __m256i a0 = _mm256_unpacklo_epi32(r0, r1);
    const __m256i a1 = _mm256_unpackhi_epi32(r0, r1);
    const __m256i a2 = _mm256_unpacklo_epi32(r2, r3);
    const __m256i a3 = _mm256_unpackhi_epi32(r2, r3);
    const __m256i a4 = _mm256_unpacklo_epi32(r4, r5);
    const __m256i a5 = _mm256_unpackhi_epi32(r4, r5);
    const __m256i a6 = _mm256_unpacklo_epi32(r6, r7);
    const __m256i a7 = _mm256_unpackhi_epi32(r6, r7);
    const __m256i b0 = _mm256_unpacklo_epi64(a0, a2);
    const __m256i b1 = _mm256_unpackhi_epi64(a0, a2);
    const __m256i b2 = _mm256_unpacklo_epi64(a1, a3);
    const __m256i b3 = _mm256_unpackhi_epi64(a1, a3);
    const __m256i b4 = _mm256_unpacklo_epi64(a4, a6);
    const __m256i b5 = _mm256_unpackhi_epi64(a4, a6);
    const __m256i b6 = _mm256_unpacklo_epi64(a5, a7);
    const __m256i b7 = _mm256_unpackhi_epi64(a5, a7);
    r0               = _mm256_permute2x128_si256(b0, b4, 0x20);
    r1               = _mm256_permute2x128_si256(b1, b5, 0x20);
    r2               = _mm256_permute2x128_si256(b2, b6, 0x20);
    r3               = _mm256_permute2x128_si256(b3, b7, 0x20);
    r4               = _mm256_permute2x128_si256(b0, b4, 0x31);
    r5               = _mm256_permute2x128_si256(b1, b5, 0x31);
    r6               = _mm256_permute2x128_si256(b2, b6, 0x31);
    r7               = _mm256_permute2x128_si256(b3, b7, 0x31);
}

// Low 8 K-pairs in registers. High 8 are parked so the transpose has only eight live YMM.
__forceinline __m256i decode_low(const std::uint8_t* packed, int scale, const ScaleOps& ops,
                                 __m256i* high_out) {
    const __m256i bytes =
        _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(packed)));
    const __m256i even_index = _mm256_and_si256(bytes, ops.nibble_mask);
    const __m256i odd_index  = _mm256_srli_epi16(bytes, 4);
    const __m256i even =
        apply_scale(ops, _mm256_permutexvar_epi16(even_index, ops.lut), even_index, scale);
    const __m256i odd =
        apply_scale(ops, _mm256_permutexvar_epi16(odd_index, ops.lut), odd_index, scale);
    *high_out = interleave8(_mm256_extracti128_si256(even, 1), _mm256_extracti128_si256(odd, 1));
    return interleave8(_mm256_castsi256_si128(even), _mm256_castsi256_si128(odd));
}

__forceinline void store8(std::uint16_t* panel, int pair0, int col0, __m256i r0, __m256i r1,
                          __m256i r2, __m256i r3, __m256i r4, __m256i r5, __m256i r6, __m256i r7) {
    __m256i rows[8] = {r0, r1, r2, r3, r4, r5, r6, r7};
    for (int pair = 0; pair < 8; ++pair) {
        _mm256_store_si256(reinterpret_cast<__m256i*>(panel + (pair0 + pair) * 32 + col0 * 2),
                           rows[pair]);
    }
}

// One 16-column by 32-K B tile, 1 KB, laid out for _tile_loadd stride 64.
// Scales outside [10, 240] only. The fast path must not call this.
void pack_b_tile_slow(const std::uint8_t* codes, const std::uint8_t* scales, int k, int n_base,
                      int k_base, std::uint16_t* panel, const ScaleOps& ops) {
    const int code_stride  = k >> 1;
    const int scale_stride = k >> 5;
    const int scale_index  = k_base >> 5;
    for (int group = 0; group < 2; ++group) {
        const int col0 = group * 8;
        __m256i high[8];
        __m256i l0 = decode_low(
            codes + static_cast<std::size_t>(n_base + col0) * code_stride + (k_base >> 1),
            scales[static_cast<std::size_t>(n_base + col0) * scale_stride + scale_index], ops,
            high + 0);
        __m256i l1 = decode_low(
            codes + static_cast<std::size_t>(n_base + col0 + 1) * code_stride + (k_base >> 1),
            scales[static_cast<std::size_t>(n_base + col0 + 1) * scale_stride + scale_index], ops,
            high + 1);
        __m256i l2 = decode_low(
            codes + static_cast<std::size_t>(n_base + col0 + 2) * code_stride + (k_base >> 1),
            scales[static_cast<std::size_t>(n_base + col0 + 2) * scale_stride + scale_index], ops,
            high + 2);
        __m256i l3 = decode_low(
            codes + static_cast<std::size_t>(n_base + col0 + 3) * code_stride + (k_base >> 1),
            scales[static_cast<std::size_t>(n_base + col0 + 3) * scale_stride + scale_index], ops,
            high + 3);
        __m256i l4 = decode_low(
            codes + static_cast<std::size_t>(n_base + col0 + 4) * code_stride + (k_base >> 1),
            scales[static_cast<std::size_t>(n_base + col0 + 4) * scale_stride + scale_index], ops,
            high + 4);
        __m256i l5 = decode_low(
            codes + static_cast<std::size_t>(n_base + col0 + 5) * code_stride + (k_base >> 1),
            scales[static_cast<std::size_t>(n_base + col0 + 5) * scale_stride + scale_index], ops,
            high + 5);
        __m256i l6 = decode_low(
            codes + static_cast<std::size_t>(n_base + col0 + 6) * code_stride + (k_base >> 1),
            scales[static_cast<std::size_t>(n_base + col0 + 6) * scale_stride + scale_index], ops,
            high + 6);
        __m256i l7 = decode_low(
            codes + static_cast<std::size_t>(n_base + col0 + 7) * code_stride + (k_base >> 1),
            scales[static_cast<std::size_t>(n_base + col0 + 7) * scale_stride + scale_index], ops,
            high + 7);
        transpose8(l0, l1, l2, l3, l4, l5, l6, l7);
        store8(panel, 0, col0, l0, l1, l2, l3, l4, l5, l6, l7);
        l0 = high[0];
        l1 = high[1];
        l2 = high[2];
        l3 = high[3];
        l4 = high[4];
        l5 = high[5];
        l6 = high[6];
        l7 = high[7];
        transpose8(l0, l1, l2, l3, l4, l5, l6, l7);
        store8(panel, 8, col0, l0, l1, l2, l3, l4, l5, l6, l7);
    }
}

// Hot path. Every scale is in [10, 240], so the exponent add cannot overflow and this
// function makes no calls. High pairs are parked so the 8x8 transpose keeps eight YMM.
// ((scale-127) << 7) for every ue8m0 byte. One load, shared by the even and odd halves.
const __m256i* exponent_delta() {
    struct Table {
        alignas(64) __m256i value[256];

        Table() {
            for (int scale = 0; scale < 256; ++scale) {
                value[scale] =
                    _mm256_slli_epi16(_mm256_set1_epi16(static_cast<short>(scale - 127)), 7);
            }
        }
    };

    static const Table table;
    return table.value;
}

// 256-bit unpack stays inside 128-bit lanes, so pairs 4..7 land in the high half of the
// other register. permute2x128 puts pairs 0..7 and 8..15 back in order.
#define MX_DECODE(PACKED, DELTA, LO, HI)                                                             \
    do {                                                                                             \
        const __m256i bytes_ =                                                                       \
            _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(PACKED)));         \
        const __m256i even_i_    = _mm256_and_si256(bytes_, nibble_);                                \
        const __m256i odd_i_     = _mm256_srli_epi16(bytes_, 4);                                     \
        const __m256i even_bits_ = _mm256_permutexvar_epi16(even_i_, lut_);                          \
        const __m256i odd_bits_  = _mm256_permutexvar_epi16(odd_i_, lut_);                           \
        const __mmask16 even_live_ =                                                                 \
            _mm256_cmpgt_epi16_mask(_mm256_and_si256(even_i_, mag_), zero_);                         \
        const __mmask16 odd_live_ =                                                                  \
            _mm256_cmpgt_epi16_mask(_mm256_and_si256(odd_i_, mag_), zero_);                          \
        const __m256i even_    = _mm256_mask_add_epi16(even_bits_, even_live_, even_bits_, (DELTA)); \
        const __m256i odd_     = _mm256_mask_add_epi16(odd_bits_, odd_live_, odd_bits_, (DELTA));    \
        const __m256i pair_lo_ = _mm256_unpacklo_epi16(even_, odd_);                                 \
        const __m256i pair_hi_ = _mm256_unpackhi_epi16(even_, odd_);                                 \
        (LO)                   = _mm256_permute2x128_si256(pair_lo_, pair_hi_, 0x20);                \
        (HI)                   = _mm256_permute2x128_si256(pair_lo_, pair_hi_, 0x31);                \
    } while (0)

#define MX_XPOSE(r0, r1, r2, r3, r4, r5, r6, r7)                                                   \
    do {                                                                                           \
        const __m256i a0_ = _mm256_unpacklo_epi32(r0, r1);                                         \
        const __m256i a1_ = _mm256_unpackhi_epi32(r0, r1);                                         \
        const __m256i a2_ = _mm256_unpacklo_epi32(r2, r3);                                         \
        const __m256i a3_ = _mm256_unpackhi_epi32(r2, r3);                                         \
        const __m256i a4_ = _mm256_unpacklo_epi32(r4, r5);                                         \
        const __m256i a5_ = _mm256_unpackhi_epi32(r4, r5);                                         \
        const __m256i a6_ = _mm256_unpacklo_epi32(r6, r7);                                         \
        const __m256i a7_ = _mm256_unpackhi_epi32(r6, r7);                                         \
        const __m256i b0_ = _mm256_unpacklo_epi64(a0_, a2_);                                       \
        const __m256i b1_ = _mm256_unpackhi_epi64(a0_, a2_);                                       \
        const __m256i b2_ = _mm256_unpacklo_epi64(a1_, a3_);                                       \
        const __m256i b3_ = _mm256_unpackhi_epi64(a1_, a3_);                                       \
        const __m256i b4_ = _mm256_unpacklo_epi64(a4_, a6_);                                       \
        const __m256i b5_ = _mm256_unpackhi_epi64(a4_, a6_);                                       \
        const __m256i b6_ = _mm256_unpacklo_epi64(a5_, a7_);                                       \
        const __m256i b7_ = _mm256_unpackhi_epi64(a5_, a7_);                                       \
        (r0)              = _mm256_permute2x128_si256(b0_, b4_, 0x20);                             \
        (r1)              = _mm256_permute2x128_si256(b1_, b5_, 0x20);                             \
        (r2)              = _mm256_permute2x128_si256(b2_, b6_, 0x20);                             \
        (r3)              = _mm256_permute2x128_si256(b3_, b7_, 0x20);                             \
        (r4)              = _mm256_permute2x128_si256(b0_, b4_, 0x31);                             \
        (r5)              = _mm256_permute2x128_si256(b1_, b5_, 0x31);                             \
        (r6)              = _mm256_permute2x128_si256(b2_, b6_, 0x31);                             \
        (r7)              = _mm256_permute2x128_si256(b3_, b7_, 0x31);                             \
    } while (0)

#define MX_STORE(PAIR0, COL0, r0, r1, r2, r3, r4, r5, r6, r7)                                      \
    do {                                                                                           \
        _mm256_store_si256(reinterpret_cast<__m256i*>(panel + ((PAIR0) + 0) * 32 + (COL0) * 2),    \
                           r0);                                                                    \
        _mm256_store_si256(reinterpret_cast<__m256i*>(panel + ((PAIR0) + 1) * 32 + (COL0) * 2),    \
                           r1);                                                                    \
        _mm256_store_si256(reinterpret_cast<__m256i*>(panel + ((PAIR0) + 2) * 32 + (COL0) * 2),    \
                           r2);                                                                    \
        _mm256_store_si256(reinterpret_cast<__m256i*>(panel + ((PAIR0) + 3) * 32 + (COL0) * 2),    \
                           r3);                                                                    \
        _mm256_store_si256(reinterpret_cast<__m256i*>(panel + ((PAIR0) + 4) * 32 + (COL0) * 2),    \
                           r4);                                                                    \
        _mm256_store_si256(reinterpret_cast<__m256i*>(panel + ((PAIR0) + 5) * 32 + (COL0) * 2),    \
                           r5);                                                                    \
        _mm256_store_si256(reinterpret_cast<__m256i*>(panel + ((PAIR0) + 6) * 32 + (COL0) * 2),    \
                           r6);                                                                    \
        _mm256_store_si256(reinterpret_cast<__m256i*>(panel + ((PAIR0) + 7) * 32 + (COL0) * 2),    \
                           r7);                                                                    \
    } while (0)

void pack_b_tile_fast(const std::uint8_t* codes, const std::uint8_t* scales, int k, int n_base,
                      int k_base, std::uint16_t* panel, const ScaleOps& ops) {
    const __m256i lut_     = ops.lut;
    const __m256i nibble_  = ops.nibble_mask;
    const __m256i mag_     = ops.mag_mask;
    const __m256i zero_    = ops.zero;
    const __m256i* deltas_ = exponent_delta();
    const int code_stride  = k >> 1;
    const int scale_stride = k >> 5;
    const int scale_index  = k_base >> 5;
    for (int group = 0; group < 2; ++group) {
        const int col = group * 8;
        alignas(32) __m256i parked[8];
        __m256i r0, r1, r2, r3, r4, r5, r6, r7;
        MX_DECODE(
            codes + static_cast<std::size_t>(n_base + col) * code_stride + (k_base >> 1),
            deltas_[scales[static_cast<std::size_t>(n_base + col) * scale_stride + scale_index]],
            r0, parked[0]);
        MX_DECODE(codes + static_cast<std::size_t>(n_base + col + 1) * code_stride + (k_base >> 1),
                  deltas_[scales[static_cast<std::size_t>(n_base + col + 1) * scale_stride +
                                 scale_index]],
                  r1, parked[1]);
        MX_DECODE(codes + static_cast<std::size_t>(n_base + col + 2) * code_stride + (k_base >> 1),
                  deltas_[scales[static_cast<std::size_t>(n_base + col + 2) * scale_stride +
                                 scale_index]],
                  r2, parked[2]);
        MX_DECODE(codes + static_cast<std::size_t>(n_base + col + 3) * code_stride + (k_base >> 1),
                  deltas_[scales[static_cast<std::size_t>(n_base + col + 3) * scale_stride +
                                 scale_index]],
                  r3, parked[3]);
        MX_DECODE(codes + static_cast<std::size_t>(n_base + col + 4) * code_stride + (k_base >> 1),
                  deltas_[scales[static_cast<std::size_t>(n_base + col + 4) * scale_stride +
                                 scale_index]],
                  r4, parked[4]);
        MX_DECODE(codes + static_cast<std::size_t>(n_base + col + 5) * code_stride + (k_base >> 1),
                  deltas_[scales[static_cast<std::size_t>(n_base + col + 5) * scale_stride +
                                 scale_index]],
                  r5, parked[5]);
        MX_DECODE(codes + static_cast<std::size_t>(n_base + col + 6) * code_stride + (k_base >> 1),
                  deltas_[scales[static_cast<std::size_t>(n_base + col + 6) * scale_stride +
                                 scale_index]],
                  r6, parked[6]);
        MX_DECODE(codes + static_cast<std::size_t>(n_base + col + 7) * code_stride + (k_base >> 1),
                  deltas_[scales[static_cast<std::size_t>(n_base + col + 7) * scale_stride +
                                 scale_index]],
                  r7, parked[7]);
        MX_XPOSE(r0, r1, r2, r3, r4, r5, r6, r7);
        MX_STORE(0, col, r0, r1, r2, r3, r4, r5, r6, r7);
        r0 = parked[0];
        r1 = parked[1];
        r2 = parked[2];
        r3 = parked[3];
        r4 = parked[4];
        r5 = parked[5];
        r6 = parked[6];
        r7 = parked[7];
        MX_XPOSE(r0, r1, r2, r3, r4, r5, r6, r7);
        MX_STORE(8, col, r0, r1, r2, r3, r4, r5, r6, r7);
    }
}

#undef MX_DECODE
#undef MX_XPOSE
#undef MX_STORE

void pack_b_tile(const std::uint8_t* codes, const std::uint8_t* scales, int k, int n_base,
                 int k_base, std::uint16_t* panel, const ScaleOps& ops) {
    const int scale_stride = k >> 5;
    const int scale_index  = k_base >> 5;
    for (int col = 0; col < 16; ++col) {
        const int scale =
            scales[static_cast<std::size_t>(n_base + col) * scale_stride + scale_index];
        if (scale < 10 || scale > 240) {
            pack_b_tile_slow(codes, scales, k, n_base, k_base, panel, ops);
            return;
        }
    }
    pack_b_tile_fast(codes, scales, k, n_base, k_base, panel, ops);
}

void store_bf16(__m512 value, std::uint16_t* destination) {
    const __m512i bits   = _mm512_castps_si512(value);
    const __m512i lsb    = _mm512_and_si512(_mm512_srli_epi32(bits, 16), _mm512_set1_epi32(1));
    const __m512i sum    = _mm512_add_epi32(bits, _mm512_add_epi32(_mm512_set1_epi32(0x7fff), lsb));
    const __m256i packed = _mm512_cvtepi32_epi16(_mm512_srli_epi32(sum, 16));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(destination), packed);
}

} // namespace

// E4M3 bits shifted left by 7 are an FP16 number equal to the value * 2^-8, subnormals
// included, so vcvtph2ps replaces a 256-entry gather. Multiplying by 256 and then by the
// scale gives the same float as e4m3_to_f32(code) * scale; codes 0x7f and 0xff stay NaN.
void decode_e4m3_block(const std::uint8_t* codes, float scale, std::uint16_t* destination) {
    const __m512 scale_v = _mm512_set1_ps(scale);
    const __m512 unbias  = _mm512_set1_ps(256.f);
    const __m512 nan     = _mm512_set1_ps(std::numeric_limits<float>::quiet_NaN());
    const __m256i low7   = _mm256_set1_epi16(0x7f);
    const __m256i sign   = _mm256_set1_epi16(0x80);
    for (int half = 0; half < 2; ++half) {
        const __m256i wide =
            _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(codes + half * 16)));
        const __m256i magnitude = _mm256_and_si256(wide, low7);
        const __m256i bits      = _mm256_or_si256(_mm256_slli_epi16(magnitude, 7),
                                                  _mm256_slli_epi16(_mm256_and_si256(wide, sign), 8));
        __m512 value = _mm512_mul_ps(_mm512_cvtph_ps(bits), unbias);
        value        = _mm512_mask_mov_ps(value, _mm256_cmpeq_epi16_mask(magnitude, low7), nan);
        store_bf16(_mm512_mul_ps(value, scale_v), destination + half * 16);
    }
}

namespace {

// One pass over every token row. Rows past m up to the next multiple of 16 are zero so a
// partial AMX tile does not read uninitialized activation.
void prepare_activation(const std::uint8_t* act_q, const std::uint8_t* act_scales, int m, int k,
                        std::uint16_t* destination) {
    const int blocks = k >> 5;
    for (int row = 0; row < m; ++row) {
        std::uint16_t* out         = destination + static_cast<std::size_t>(row) * k;
        const std::uint8_t* codes  = act_q + static_cast<std::size_t>(row) * k;
        const std::uint8_t* scales = act_scales + static_cast<std::size_t>(row) * blocks;
        for (int block = 0; block < blocks; ++block) {
            decode_e4m3_block(codes + (block << 5), ue8m0_to_f32(scales[block]), out + (block << 5));
        }
    }
    const int padded = (m + 15) & ~15;
    for (int row = m; row < padded; ++row) {
        std::memset(destination + static_cast<std::size_t>(row) * k, 0,
                    static_cast<std::size_t>(k) * sizeof(std::uint16_t));
    }
}

void store_c_tile(const float* tile, float* destination, int rows, int y_stride) {
    for (int row = 0; row < rows; ++row) {
        _mm512_storeu_ps(destination + static_cast<std::size_t>(row) * y_stride,
                         _mm512_loadu_ps(tile + row * 16));
    }
}

// MT is 1..4 M-tiles of 16 rows. B is unpacked once per K-block and reused for every tile.
// With `strip` (the column strip already packed, one 16x32 tile per K-block) nothing is unpacked.
template <int MT>
void accumulate_block(const std::uint16_t* activation, int k, int stride, const std::uint8_t* codes,
                      const std::uint8_t* scales, int n, int m0, int m_rows, float* y, int y_stride,
                      int n0, const ScaleOps& ops, const std::uint16_t* strip) {
    alignas(64) std::uint16_t b_tile[16 * 32];
    alignas(64) float c_tile[16 * 16];
    _tile_zero(0);
    if constexpr (MT > 1) { _tile_zero(1); }
    if constexpr (MT > 2) { _tile_zero(2); }
    if constexpr (MT > 3) { _tile_zero(3); }
    for (int k_base = 0; k_base < k; k_base += 32) {
        if (strip != nullptr) {
            _tile_loadd(5, strip + static_cast<std::size_t>(k_base >> 5) * (16 * 32), 64);
        } else {
            pack_b_tile(codes, scales, k, n, k_base, b_tile, ops);
            _tile_loadd(5, b_tile, 64);
        }
        _tile_loadd(4, activation + static_cast<std::size_t>(m0) * k + k_base, stride);
        _tile_dpbf16ps(0, 4, 5);
        if constexpr (MT > 1) {
            _tile_loadd(4, activation + static_cast<std::size_t>(m0 + 16) * k + k_base, stride);
            _tile_dpbf16ps(1, 4, 5);
        }
        if constexpr (MT > 2) {
            _tile_loadd(4, activation + static_cast<std::size_t>(m0 + 32) * k + k_base, stride);
            _tile_dpbf16ps(2, 4, 5);
        }
        if constexpr (MT > 3) {
            _tile_loadd(4, activation + static_cast<std::size_t>(m0 + 48) * k + k_base, stride);
            _tile_dpbf16ps(3, 4, 5);
        }
    }
    auto publish = [&](int tile, int row0) {
        if (tile == 0) { _tile_stored(0, c_tile, 64); }
        if (tile == 1) { _tile_stored(1, c_tile, 64); }
        if (tile == 2) { _tile_stored(2, c_tile, 64); }
        if (tile == 3) { _tile_stored(3, c_tile, 64); }
        const int rows = std::min(16, m_rows - row0);
        if (rows > 0) {
            store_c_tile(c_tile, y + static_cast<std::size_t>(m0 + row0) * y_stride + (n - n0),
                         rows, y_stride);
        }
    };
    publish(0, 0);
    if constexpr (MT > 1) { publish(1, 16); }
    if constexpr (MT > 2) { publish(2, 32); }
    if constexpr (MT > 3) { publish(3, 48); }
}

} // namespace

bool gemm_amx(const std::uint8_t* act_q, const std::uint8_t* act_scales, const std::uint8_t* codes,
              const std::uint8_t* weight_scales, int m, int k, int n0, int n1, float* y,
              int y_stride) {
    if (m < 2 || k < 32 || (k & 31) != 0 || n0 >= n1) { return false; }
    if (!ninfer::enable_amx()) { return false; }
    const int rows_padded = (m + 15) & ~15;
    thread_local AlignedBf16 activation_store;
    std::uint16_t* activation = activation_store.ensure(static_cast<std::size_t>(rows_padded) *
                                                        static_cast<std::size_t>(k));
    prepare_activation(act_q, act_scales, m, k, activation);
    configure_tiles();
    const ScaleOps ops = scale_ops();
    const int stride   = k * static_cast<int>(sizeof(std::uint16_t));
    const int aligned  = n0 + ((n1 - n0) & ~15);
    // Over 64 rows a strip feeds several 4-tile blocks, so it is unpacked once (k / 32 KB).
    thread_local AlignedBf16 strip_store;
    std::uint16_t* strip = m > 64 ? strip_store.ensure(static_cast<std::size_t>(k) * 16) : nullptr;
    for (int n = n0; n < aligned; n += 16) {
        if (strip != nullptr) {
            for (int k_base = 0; k_base < k; k_base += 32) {
                pack_b_tile(codes, weight_scales, k, n, k_base,
                            strip + static_cast<std::size_t>(k_base >> 5) * (16 * 32), ops);
            }
        }
        for (int m0 = 0; m0 < m;) {
            int tiles = (m - m0 + 15) >> 4;
            if (tiles > 4) { tiles = 4; }
            if (tiles == 4) {
                accumulate_block<4>(activation, k, stride, codes, weight_scales, n, m0, m - m0, y,
                                    y_stride, n0, ops, strip);
            } else if (tiles == 3) {
                accumulate_block<3>(activation, k, stride, codes, weight_scales, n, m0, m - m0, y,
                                    y_stride, n0, ops, strip);
            } else if (tiles == 2) {
                accumulate_block<2>(activation, k, stride, codes, weight_scales, n, m0, m - m0, y,
                                    y_stride, n0, ops, strip);
            } else {
                accumulate_block<1>(activation, k, stride, codes, weight_scales, n, m0, m - m0, y,
                                    y_stride, n0, ops, strip);
            }
            m0 += tiles * 16;
        }
    }
    if (aligned < n1) {
        gemm_avx512(act_q, act_scales, codes, weight_scales, m, k, aligned, n1, y + (aligned - n0),
                    y_stride);
    }
    _tile_release();
    return true;
}

} // namespace ninfer::ops::mxcpu::detail
