#include "ops/linear/mxfp4_cpu/mxfp4_cpu_detail.h"

#include "core/cpu_isa.h"

#include <atomic>
#include <cstring>

#include <immintrin.h>

namespace ninfer::ops::mxcpu::detail {
namespace {

#if defined(__GNUC__)
#    define MX_INLINE __attribute__((always_inline)) inline
#else
#    define MX_INLINE __forceinline
#endif

// One weight row is a few KB, so the lookahead has to stay inside it. 256 bytes is
// four cache lines: enough misses in flight to cover DRAM on four streams.
constexpr int kPrefetchBytes = 256;

alignas(64) constexpr float kE2m1[16] = {0.f, 0.5f,  1.f,  1.5f,  2.f,  3.f,  4.f,  6.f,
                                         0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

const __m512i kNibbleMask = _mm512_set1_epi32(0x0f);

MX_INLINE float ue8_fast(std::uint8_t scale) noexcept {
    const std::uint32_t exponent = scale;
    const std::uint32_t zero     = (exponent - 1u) >> 31;
    return std::bit_cast<float>((exponent << 23) | (zero << 22));
}

MX_INLINE float e4m3_fast(std::uint8_t code) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(code & 0x80u) << 24;
    const int exp            = (code >> 3) & 0xf;
    const int man            = code & 7;
    if (exp == 0xf && man == 7) { return std::bit_cast<float>(sign | 0x7fc00000u); }
    if (exp == 0) {
        const float magnitude = static_cast<float>(man) * std::bit_cast<float>(0x3b000000u);
        return std::bit_cast<float>(sign | std::bit_cast<std::uint32_t>(magnitude));
    }
    const std::uint32_t bits = sign | (static_cast<std::uint32_t>(exp + 120) << 23) |
                               (static_cast<std::uint32_t>(man) << 20);
    return std::bit_cast<float>(bits);
}

MX_INLINE float hsum_ps(__m512 value) {
    const __m256 low =
        _mm256_add_ps(_mm512_castps512_ps256(value), _mm512_extractf32x8_ps(value, 1));
    const __m128 sum    = _mm_add_ps(_mm256_castps256_ps128(low), _mm256_extractf128_ps(low, 1));
    const __m128 folded = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    return _mm_cvtss_f32(_mm_add_ss(folded, _mm_shuffle_ps(folded, folded, 1)));
}

MX_INLINE void decode16(const std::uint8_t* packed, __m512 table, __m512& even, __m512& odd) {
    const __m512i index =
        _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(packed)));
    even = _mm512_permutexvar_ps(_mm512_and_si512(index, kNibbleMask), table);
    odd  = _mm512_permutexvar_ps(_mm512_srli_epi32(index, 4), table);
}

void cache_scales(const std::uint8_t* scales, int blocks, float* dst) {
    for (int block = 0; block < blocks; ++block) { dst[block] = ue8_fast(scales[block]); }
}

MX_INLINE void prefetch_l1(const void* address) {
    _mm_prefetch(static_cast<const char*>(address), _MM_HINT_T0);
}

MX_INLINE void prefetch_l2(const void* address) {
    _mm_prefetch(static_cast<const char*>(address), _MM_HINT_T2);
}

// Several distances on the one sequential group stream. A dense L1 fan-out was slower, and
// prefetching only the far lines was slower still; this mix is the one that held up at 64 threads.
MX_INLINE void prefetch_stream(const void* address, int bytes_left) {
    const char* cursor = static_cast<const char*>(address);
    if (bytes_left > 256) { prefetch_l1(cursor + 256); }
    if (bytes_left > 512) { prefetch_l1(cursor + 512); }
    if (bytes_left > 1024) { prefetch_l1(cursor + 1024); }
    if (bytes_left > 2048) { prefetch_l2(cursor + 2048); }
    if (bytes_left > 4096) { prefetch_l2(cursor + 4096); }
}

void prefetch_row_start(const std::uint8_t* row, int code_bytes) {
    const int limit = code_bytes < 512 ? code_bytes : 512;
    for (int offset = 0; offset < limit; offset += 64) { prefetch_l1(row + offset); }
}

MX_INLINE __m512 e4m3_vec16(__m128i packed) {
    const __m512i value  = _mm512_cvtepu8_epi32(packed);
    const __m512i sign   = _mm512_slli_epi32(_mm512_and_si512(value, _mm512_set1_epi32(0x80)), 24);
    const __m512i exp    = _mm512_and_si512(_mm512_srli_epi32(value, 3), _mm512_set1_epi32(0xf));
    const __m512i man    = _mm512_and_si512(value, _mm512_set1_epi32(7));
    const __m512i normal = _mm512_or_si512(
        sign, _mm512_or_si512(_mm512_slli_epi32(_mm512_add_epi32(exp, _mm512_set1_epi32(120)), 23),
                              _mm512_slli_epi32(man, 20)));
    const __m512 sub =
        _mm512_mul_ps(_mm512_cvtepi32_ps(man), _mm512_castsi512_ps(_mm512_set1_epi32(0x3b000000)));
    const __mmask16 subnormal = _mm512_cmpeq_epi32_mask(exp, _mm512_setzero_si512());
    const __mmask16 nan       = _mm512_mask_cmpeq_epi32_mask(
        _mm512_cmpeq_epi32_mask(exp, _mm512_set1_epi32(15)), man, _mm512_set1_epi32(7));
    __m512 out = _mm512_mask_blend_ps(subnormal, _mm512_castsi512_ps(normal),
                                      _mm512_or_ps(sub, _mm512_castsi512_ps(sign)));
    return _mm512_mask_blend_ps(
        nan, out, _mm512_castsi512_ps(_mm512_or_si512(sign, _mm512_set1_epi32(0x7fc00000))));
}

void split_activation(const std::uint8_t* codes, int k, float* even, float* odd) {
    const int pairs           = k >> 1;
    const __m128i deinterlace = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    int index                 = 0;
    for (; index + 16 <= pairs; index += 16) {
        const __m128i lo = _mm_shuffle_epi8(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes + index * 2)), deinterlace);
        const __m128i hi = _mm_shuffle_epi8(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes + index * 2 + 16)), deinterlace);
        _mm512_store_ps(even + index, e4m3_vec16(_mm_unpacklo_epi64(lo, hi)));
        _mm512_store_ps(odd + index, e4m3_vec16(_mm_unpackhi_epi64(lo, hi)));
    }
    for (; index < pairs; ++index) {
        even[index] = e4m3_fast(codes[index * 2]);
        odd[index]  = e4m3_fast(codes[index * 2 + 1]);
    }
}

MX_INLINE __m512 pair_prod(__m512 act_even, __m512 act_odd, __m512 weight_even, __m512 weight_odd) {
    return _mm512_fmadd_ps(act_odd, weight_odd, _mm512_mul_ps(act_even, weight_even));
}

MX_INLINE void scale_into(__m512& acc, __m512 prod, float scale) {
    acc = _mm512_fmadd_ps(prod, _mm512_set1_ps(scale), acc);
}

// Four independent weight rows. The 16-lane pair partial is multiplied by sa*sw (exact: the
// product of two powers of two) and stays in the lane until one horizontal sum per output.
void gemm_f32_m1(const float* even, const float* odd, const float* act_scale,
                 const std::uint8_t* codes, const std::uint8_t* weight_scales, int k, int n0,
                 int n1, float* y) {
    const int blocks     = k >> 5;
    const int code_bytes = k >> 1;
    const __m512 table   = _mm512_load_ps(kE2m1);
    const __m512 zero    = _mm512_setzero_ps();
    thread_local AlignedFloats scale_store;
    float* sw = scale_store.ensure(static_cast<std::size_t>(4) * blocks);
    int n     = n0;
    for (; n + 3 < n1; n += 4) {
        const std::uint8_t* row0 = codes + static_cast<std::size_t>(n) * code_bytes;
        const std::uint8_t* row1 = row0 + code_bytes;
        const std::uint8_t* row2 = row1 + code_bytes;
        const std::uint8_t* row3 = row2 + code_bytes;
        cache_scales(weight_scales + static_cast<std::size_t>(n) * blocks, blocks, sw);
        cache_scales(weight_scales + static_cast<std::size_t>(n + 1) * blocks, blocks, sw + blocks);
        cache_scales(weight_scales + static_cast<std::size_t>(n + 2) * blocks, blocks,
                     sw + blocks * 2);
        cache_scales(weight_scales + static_cast<std::size_t>(n + 3) * blocks, blocks,
                     sw + blocks * 3);
        prefetch_row_start(row0, code_bytes);
        prefetch_row_start(row1, code_bytes);
        prefetch_row_start(row2, code_bytes);
        prefetch_row_start(row3, code_bytes);
        __m512 acc0 = zero, acc1 = zero, acc2 = zero, acc3 = zero;
        for (int block = 0; block < blocks; ++block) {
            const int off         = block << 4;
            const __m512 act_even = _mm512_load_ps(even + (block << 4));
            const __m512 act_odd  = _mm512_load_ps(odd + (block << 4));
            const float sa        = act_scale[block];
            if ((block & 3) == 0 && off + kPrefetchBytes + 64 <= code_bytes) {
                prefetch_l1(row0 + off + kPrefetchBytes);
                prefetch_l1(row1 + off + kPrefetchBytes);
                prefetch_l1(row2 + off + kPrefetchBytes);
                prefetch_l1(row3 + off + kPrefetchBytes);
            }
            __m512 e0, o0, e1, o1, e2, o2, e3, o3;
            decode16(row0 + off, table, e0, o0);
            decode16(row1 + off, table, e1, o1);
            decode16(row2 + off, table, e2, o2);
            decode16(row3 + off, table, e3, o3);
            scale_into(acc0, pair_prod(act_even, act_odd, e0, o0), sa * sw[block]);
            scale_into(acc1, pair_prod(act_even, act_odd, e1, o1), sa * sw[blocks + block]);
            scale_into(acc2, pair_prod(act_even, act_odd, e2, o2), sa * sw[blocks * 2 + block]);
            scale_into(acc3, pair_prod(act_even, act_odd, e3, o3), sa * sw[blocks * 3 + block]);
        }
        y[n - n0]     = hsum_ps(acc0);
        y[n - n0 + 1] = hsum_ps(acc1);
        y[n - n0 + 2] = hsum_ps(acc2);
        y[n - n0 + 3] = hsum_ps(acc3);
    }
    for (; n < n1; ++n) {
        const std::uint8_t* row = codes + static_cast<std::size_t>(n) * code_bytes;
        const std::uint8_t* raw = weight_scales + static_cast<std::size_t>(n) * blocks;
        __m512 acc              = zero;
        for (int block = 0; block < blocks; ++block) {
            __m512 weight_even, weight_odd;
            decode16(row + (block << 4), table, weight_even, weight_odd);
            const __m512 prod =
                pair_prod(_mm512_load_ps(even + (block << 4)), _mm512_load_ps(odd + (block << 4)),
                          weight_even, weight_odd);
            scale_into(acc, prod, act_scale[block] * ue8_fast(raw[block]));
        }
        y[n - n0] = hsum_ps(acc);
    }
}

// M=6, two weight rows. Each block is decoded once and reused for all six tokens.
void gemm_f32_m6(const float* folded, const float* act_scale, const std::uint8_t* codes,
                 const std::uint8_t* weight_scales, int k, int n0, int n1, float* y, int y_stride) {
    const int blocks     = k >> 5;
    const int code_bytes = k >> 1;
    const int pairs      = k >> 1;
    const __m512 table   = _mm512_load_ps(kE2m1);
    const __m512 zero    = _mm512_setzero_ps();
    thread_local AlignedFloats scale_store;
    float* sw = scale_store.ensure(static_cast<std::size_t>(2) * blocks);
    const float* row_even[6];
    const float* row_odd[6];
    const float* row_sa[6];
    for (int row = 0; row < 6; ++row) {
        row_even[row] = folded + static_cast<std::size_t>(row) * k;
        row_odd[row]  = row_even[row] + pairs;
        row_sa[row]   = act_scale + static_cast<std::size_t>(row) * blocks;
    }
    int n = n0;
    for (; n + 1 < n1; n += 2) {
        const std::uint8_t* row0 = codes + static_cast<std::size_t>(n) * code_bytes;
        const std::uint8_t* row1 = row0 + code_bytes;
        cache_scales(weight_scales + static_cast<std::size_t>(n) * blocks, blocks, sw);
        cache_scales(weight_scales + static_cast<std::size_t>(n + 1) * blocks, blocks, sw + blocks);
        prefetch_row_start(row0, code_bytes);
        prefetch_row_start(row1, code_bytes);
        __m512 a0 = zero, a1 = zero, a2 = zero, a3 = zero, a4 = zero, a5 = zero;
        __m512 b0 = zero, b1 = zero, b2 = zero, b3 = zero, b4 = zero, b5 = zero;
        for (int block = 0; block < blocks; ++block) {
            const int off = block << 4;
            if ((block & 3) == 0 && off + kPrefetchBytes + 64 <= code_bytes) {
                prefetch_l1(row0 + off + kPrefetchBytes);
                prefetch_l1(row1 + off + kPrefetchBytes);
            }
            __m512 even_w, odd_w, even_v, odd_v;
            decode16(row0 + off, table, even_w, odd_w);
            decode16(row1 + off, table, even_v, odd_v);
            const float sw_a = sw[block];
            const float sw_b = sw[blocks + block];
            const __m512 ae0 = _mm512_load_ps(row_even[0] + off);
            const __m512 ao0 = _mm512_load_ps(row_odd[0] + off);
            const __m512 ae1 = _mm512_load_ps(row_even[1] + off);
            const __m512 ao1 = _mm512_load_ps(row_odd[1] + off);
            const __m512 ae2 = _mm512_load_ps(row_even[2] + off);
            const __m512 ao2 = _mm512_load_ps(row_odd[2] + off);
            const __m512 ae3 = _mm512_load_ps(row_even[3] + off);
            const __m512 ao3 = _mm512_load_ps(row_odd[3] + off);
            const __m512 ae4 = _mm512_load_ps(row_even[4] + off);
            const __m512 ao4 = _mm512_load_ps(row_odd[4] + off);
            const __m512 ae5 = _mm512_load_ps(row_even[5] + off);
            const __m512 ao5 = _mm512_load_ps(row_odd[5] + off);
            scale_into(a0, pair_prod(ae0, ao0, even_w, odd_w), row_sa[0][block] * sw_a);
            scale_into(b0, pair_prod(ae0, ao0, even_v, odd_v), row_sa[0][block] * sw_b);
            scale_into(a1, pair_prod(ae1, ao1, even_w, odd_w), row_sa[1][block] * sw_a);
            scale_into(b1, pair_prod(ae1, ao1, even_v, odd_v), row_sa[1][block] * sw_b);
            scale_into(a2, pair_prod(ae2, ao2, even_w, odd_w), row_sa[2][block] * sw_a);
            scale_into(b2, pair_prod(ae2, ao2, even_v, odd_v), row_sa[2][block] * sw_b);
            scale_into(a3, pair_prod(ae3, ao3, even_w, odd_w), row_sa[3][block] * sw_a);
            scale_into(b3, pair_prod(ae3, ao3, even_v, odd_v), row_sa[3][block] * sw_b);
            scale_into(a4, pair_prod(ae4, ao4, even_w, odd_w), row_sa[4][block] * sw_a);
            scale_into(b4, pair_prod(ae4, ao4, even_v, odd_v), row_sa[4][block] * sw_b);
            scale_into(a5, pair_prod(ae5, ao5, even_w, odd_w), row_sa[5][block] * sw_a);
            scale_into(b5, pair_prod(ae5, ao5, even_v, odd_v), row_sa[5][block] * sw_b);
        }
        y[n - n0]                      = hsum_ps(a0);
        y[n - n0 + 1]                  = hsum_ps(b0);
        y[y_stride + (n - n0)]         = hsum_ps(a1);
        y[y_stride + (n - n0) + 1]     = hsum_ps(b1);
        y[y_stride * 2 + (n - n0)]     = hsum_ps(a2);
        y[y_stride * 2 + (n - n0) + 1] = hsum_ps(b2);
        y[y_stride * 3 + (n - n0)]     = hsum_ps(a3);
        y[y_stride * 3 + (n - n0) + 1] = hsum_ps(b3);
        y[y_stride * 4 + (n - n0)]     = hsum_ps(a4);
        y[y_stride * 4 + (n - n0) + 1] = hsum_ps(b4);
        y[y_stride * 5 + (n - n0)]     = hsum_ps(a5);
        y[y_stride * 5 + (n - n0) + 1] = hsum_ps(b5);
    }
    if (n < n1) {
        const std::uint8_t* row = codes + static_cast<std::size_t>(n) * code_bytes;
        const std::uint8_t* raw = weight_scales + static_cast<std::size_t>(n) * blocks;
        __m512 acc0 = zero, acc1 = zero, acc2 = zero, acc3 = zero, acc4 = zero, acc5 = zero;
        for (int block = 0; block < blocks; ++block) {
            __m512 even_w, odd_w;
            decode16(row + (block << 4), table, even_w, odd_w);
            const float weight_scale = ue8_fast(raw[block]);
            const int off            = block << 4;
            scale_into(acc0,
                       pair_prod(_mm512_load_ps(row_even[0] + off),
                                 _mm512_load_ps(row_odd[0] + off), even_w, odd_w),
                       row_sa[0][block] * weight_scale);
            scale_into(acc1,
                       pair_prod(_mm512_load_ps(row_even[1] + off),
                                 _mm512_load_ps(row_odd[1] + off), even_w, odd_w),
                       row_sa[1][block] * weight_scale);
            scale_into(acc2,
                       pair_prod(_mm512_load_ps(row_even[2] + off),
                                 _mm512_load_ps(row_odd[2] + off), even_w, odd_w),
                       row_sa[2][block] * weight_scale);
            scale_into(acc3,
                       pair_prod(_mm512_load_ps(row_even[3] + off),
                                 _mm512_load_ps(row_odd[3] + off), even_w, odd_w),
                       row_sa[3][block] * weight_scale);
            scale_into(acc4,
                       pair_prod(_mm512_load_ps(row_even[4] + off),
                                 _mm512_load_ps(row_odd[4] + off), even_w, odd_w),
                       row_sa[4][block] * weight_scale);
            scale_into(acc5,
                       pair_prod(_mm512_load_ps(row_even[5] + off),
                                 _mm512_load_ps(row_odd[5] + off), even_w, odd_w),
                       row_sa[5][block] * weight_scale);
        }
        y[n - n0]                  = hsum_ps(acc0);
        y[y_stride + (n - n0)]     = hsum_ps(acc1);
        y[y_stride * 2 + (n - n0)] = hsum_ps(acc2);
        y[y_stride * 3 + (n - n0)] = hsum_ps(acc3);
        y[y_stride * 4 + (n - n0)] = hsum_ps(acc4);
        y[y_stride * 5 + (n - n0)] = hsum_ps(acc5);
    }
}

// Two weight rows, decoded once and reused for every token (at most 8 tokens per call).
void gemm_f32_rows_chunk(const float* folded, const float* act_scale, const std::uint8_t* codes,
                         const std::uint8_t* weight_scales, int m, int k, int n0, int n1, float* y,
                         int y_stride) {
    const int blocks     = k >> 5;
    const int code_bytes = k >> 1;
    const int pairs      = k >> 1;
    const __m512 table   = _mm512_load_ps(kE2m1);
    const __m512 zero    = _mm512_setzero_ps();
    thread_local AlignedFloats scale_store;
    float* sw    = scale_store.ensure(static_cast<std::size_t>(2) * blocks);
    auto one_col = [&](int n) {
        const std::uint8_t* row = codes + static_cast<std::size_t>(n) * code_bytes;
        const std::uint8_t* raw = weight_scales + static_cast<std::size_t>(n) * blocks;
        __m512 acc[8];
        for (int row_index = 0; row_index < m; ++row_index) { acc[row_index] = zero; }
        for (int block = 0; block < blocks; ++block) {
            __m512 weight_even, weight_odd;
            decode16(row + (block << 4), table, weight_even, weight_odd);
            const float weight_scale = ue8_fast(raw[block]);
            for (int row_index = 0; row_index < m; ++row_index) {
                const float* base = folded + static_cast<std::size_t>(row_index) * k + (block << 4);
                const __m512 prod = pair_prod(_mm512_load_ps(base), _mm512_load_ps(base + pairs),
                                              weight_even, weight_odd);
                const float scale =
                    act_scale[static_cast<std::size_t>(row_index) * blocks + block] * weight_scale;
                scale_into(acc[row_index], prod, scale);
            }
        }
        for (int row_index = 0; row_index < m; ++row_index) {
            y[static_cast<std::size_t>(row_index) * y_stride + (n - n0)] = hsum_ps(acc[row_index]);
        }
    };
    int n = n0;
    for (; n + 1 < n1; n += 2) {
        const std::uint8_t* row0 = codes + static_cast<std::size_t>(n) * code_bytes;
        const std::uint8_t* row1 = row0 + code_bytes;
        cache_scales(weight_scales + static_cast<std::size_t>(n) * blocks, blocks, sw);
        cache_scales(weight_scales + static_cast<std::size_t>(n + 1) * blocks, blocks, sw + blocks);
        prefetch_row_start(row0, code_bytes);
        prefetch_row_start(row1, code_bytes);
        __m512 acc_a[8];
        __m512 acc_b[8];
        for (int row_index = 0; row_index < m; ++row_index) {
            acc_a[row_index] = zero;
            acc_b[row_index] = zero;
        }
        for (int block = 0; block < blocks; ++block) {
            const int off = block << 4;
            if ((block & 3) == 0 && off + kPrefetchBytes + 64 <= code_bytes) {
                prefetch_l1(row0 + off + kPrefetchBytes);
                prefetch_l1(row1 + off + kPrefetchBytes);
            }
            __m512 even_a, odd_a, even_b, odd_b;
            decode16(row0 + off, table, even_a, odd_a);
            decode16(row1 + off, table, even_b, odd_b);
            const float sw_a = sw[block];
            const float sw_b = sw[blocks + block];
            for (int row_index = 0; row_index < m; ++row_index) {
                const float* base = folded + static_cast<std::size_t>(row_index) * k + (block << 4);
                const __m512 act_even = _mm512_load_ps(base);
                const __m512 act_odd  = _mm512_load_ps(base + pairs);
                const float sa = act_scale[static_cast<std::size_t>(row_index) * blocks + block];
                scale_into(acc_a[row_index], pair_prod(act_even, act_odd, even_a, odd_a),
                           sa * sw_a);
                scale_into(acc_b[row_index], pair_prod(act_even, act_odd, even_b, odd_b),
                           sa * sw_b);
            }
        }
        for (int row_index = 0; row_index < m; ++row_index) {
            float* out = y + static_cast<std::size_t>(row_index) * y_stride + (n - n0);
            out[0]     = hsum_ps(acc_a[row_index]);
            out[1]     = hsum_ps(acc_b[row_index]);
        }
    }
    if (n < n1) { one_col(n); }
}

void gemm_f32_rows(const float* folded, const float* act_scale, const std::uint8_t* codes,
                   const std::uint8_t* weight_scales, int m, int k, int n0, int n1, float* y,
                   int y_stride) {
    const int blocks = k >> 5;
    for (int m0 = 0; m0 < m; m0 += 8) {
        const int rows = std::min(8, m - m0);
        gemm_f32_rows_chunk(folded + static_cast<std::size_t>(m0) * k,
                            act_scale + static_cast<std::size_t>(m0) * blocks, codes, weight_scales,
                            rows, k, n0, n1, y + static_cast<std::size_t>(m0) * y_stride, y_stride);
    }
}

// E2M1 nibble -> bf16 bits, sign included. Duplicated so a 32-lane vpermw stays in range.
alignas(64) constexpr std::uint16_t kE2m1Bf16[32] = {
    0x0000, 0x3f00, 0x3f80, 0x3fc0, 0x4000, 0x4040, 0x4080, 0x40c0, 0x8000, 0xbf00, 0xbf80,
    0xbfc0, 0xc000, 0xc040, 0xc080, 0xc0c0, 0x0000, 0x3f00, 0x3f80, 0x3fc0, 0x4000, 0x4040,
    0x4080, 0x40c0, 0x8000, 0xbf00, 0xbf80, 0xbfc0, 0xc000, 0xc040, 0xc080, 0xc0c0};

const __m512i kByteNibble = _mm512_set1_epi8(0x0f);

MX_INLINE __m512 dp_bf16(__m512 acc, __m512i a, __m512i b) {
    return _mm512_dpbf16_ps(acc, (__m512bh)a, (__m512bh)b);
}

// Low nibbles in the low 16 bf16 lanes, high nibbles in the high 16. The activation block is
// stored in that same order, so one vdpbf16ps covers the 32 weights.
template <int Lane>
MX_INLINE __m512i weight_bf16(__m512i lo, __m512i hi, __m512i lut) {
    const __m128i lo8   = _mm512_extracti32x4_epi32(lo, Lane);
    const __m128i hi8   = _mm512_extracti32x4_epi32(hi, Lane);
    const __m256i bytes = _mm256_inserti128_si256(_mm256_castsi128_si256(lo8), hi8, 1);
    return _mm512_permutexvar_epi16(_mm512_cvtepu8_epi16(bytes), lut);
}

MX_INLINE void split_nibbles(__m512i raw, __m512i& lo, __m512i& hi) {
    lo = _mm512_and_si512(raw, kByteNibble);
    hi = _mm512_and_si512(_mm512_srli_epi16(raw, 4), kByteNibble);
}

void pack_act_halves(const float* even, const float* odd, int blocks, std::uint16_t* dst) {
    for (int block = 0; block < blocks; ++block) {
        std::uint16_t* out = dst + static_cast<std::size_t>(block) * 32;
        for (int lane = 0; lane < 16; ++lane) {
            out[lane]      = f32_to_bf16(even[block * 16 + lane]);
            out[16 + lane] = f32_to_bf16(odd[block * 16 + lane]);
        }
    }
}

// Eight weight rows, one token. One 64-byte load is four rows; the nibble split is once per load.
void gemm_bf16_m1(const std::uint16_t* act, const float* act_scale, const std::uint8_t* codes,
                  const float* weight_scale, int blocks, int n0, int n1, float* y) {
    const __m512i lut          = _mm512_load_si512(kE2m1Bf16);
    const __m512 zero          = _mm512_setzero_ps();
    const int groups           = (n1 - n0) >> 3;
    const std::uint8_t* cursor = codes;
    const float* sw            = weight_scale;
    // Four rows per pass. The 8-row loop was ~560 bytes and fell out of the loop buffer; each
    // half is one 64-byte load, and the second half is reread from L1 (a group is ~20 KB).
    for (int group = 0; group < groups; ++group) {
        __m512 acc0 = zero, acc1 = zero, acc2 = zero, acc3 = zero;
        const std::uint8_t* row = cursor;
        const float* row_sw     = sw;
        for (int block = 0; block < blocks; ++block) {
            prefetch_stream(row, (blocks - block) * 128);
            const __m512i act_i = _mm512_load_si512(act + static_cast<std::size_t>(block) * 32);
            const float sa      = act_scale[block];
            const __m512i raw   = _mm512_load_si512(row);
            __m512i lo, hi;
            split_nibbles(raw, lo, hi);
            acc0 = _mm512_fmadd_ps(dp_bf16(zero, act_i, weight_bf16<0>(lo, hi, lut)),
                                   _mm512_set1_ps(sa * row_sw[0]), acc0);
            acc1 = _mm512_fmadd_ps(dp_bf16(zero, act_i, weight_bf16<1>(lo, hi, lut)),
                                   _mm512_set1_ps(sa * row_sw[1]), acc1);
            acc2 = _mm512_fmadd_ps(dp_bf16(zero, act_i, weight_bf16<2>(lo, hi, lut)),
                                   _mm512_set1_ps(sa * row_sw[2]), acc2);
            acc3 = _mm512_fmadd_ps(dp_bf16(zero, act_i, weight_bf16<3>(lo, hi, lut)),
                                   _mm512_set1_ps(sa * row_sw[3]), acc3);
            row += 128;
            row_sw += 8;
        }
        __m512 acc4 = zero, acc5 = zero, acc6 = zero, acc7 = zero;
        row    = cursor + 64;
        row_sw = sw + 4;
        for (int block = 0; block < blocks; ++block) {
            const __m512i act_i = _mm512_load_si512(act + static_cast<std::size_t>(block) * 32);
            const float sa      = act_scale[block];
            const __m512i raw   = _mm512_load_si512(row);
            __m512i lo, hi;
            split_nibbles(raw, lo, hi);
            acc4 = _mm512_fmadd_ps(dp_bf16(zero, act_i, weight_bf16<0>(lo, hi, lut)),
                                   _mm512_set1_ps(sa * row_sw[0]), acc4);
            acc5 = _mm512_fmadd_ps(dp_bf16(zero, act_i, weight_bf16<1>(lo, hi, lut)),
                                   _mm512_set1_ps(sa * row_sw[1]), acc5);
            acc6 = _mm512_fmadd_ps(dp_bf16(zero, act_i, weight_bf16<2>(lo, hi, lut)),
                                   _mm512_set1_ps(sa * row_sw[2]), acc6);
            acc7 = _mm512_fmadd_ps(dp_bf16(zero, act_i, weight_bf16<3>(lo, hi, lut)),
                                   _mm512_set1_ps(sa * row_sw[3]), acc7);
            row += 128;
            row_sw += 8;
        }
        cursor += static_cast<std::size_t>(blocks) * 128;
        sw += static_cast<std::size_t>(blocks) * 8;
        const int base = group << 3;
        y[base]        = hsum_ps(acc0);
        y[base + 1]    = hsum_ps(acc1);
        y[base + 2]    = hsum_ps(acc2);
        y[base + 3]    = hsum_ps(acc3);
        y[base + 4]    = hsum_ps(acc4);
        y[base + 5]    = hsum_ps(acc5);
        y[base + 6]    = hsum_ps(acc6);
        y[base + 7]    = hsum_ps(acc7);
    }
}

// Two weight rows, the activation block reused for every token (at most 8 tokens per call).
void gemm_bf16_rows_chunk(const std::uint16_t* act, const float* act_scale,
                          const std::uint8_t* codes, const float* weight_scale, int m, int blocks,
                          int n0, int n1, float* y, int y_stride) {
    const __m512i lut          = _mm512_load_si512(kE2m1Bf16);
    const __m512 zero          = _mm512_setzero_ps();
    const int groups           = (n1 - n0) >> 3;
    const std::uint8_t* cursor = codes;
    const float* sw            = weight_scale;
    for (int group = 0; group < groups; ++group) {
        __m512 left[8];
        __m512 right[8];
        auto pair_pass = [&](int pair, auto decode) {
            for (int row = 0; row < m; ++row) {
                left[row]  = zero;
                right[row] = zero;
            }
            for (int block = 0; block < blocks; ++block) {
                const std::uint8_t* bytes = cursor + static_cast<std::size_t>(block) * 128 +
                                            static_cast<std::size_t>(pair >> 1) * 64;
                const float* scale_row = sw + static_cast<std::size_t>(block) * 8 + pair * 2;
                const __m512i raw      = _mm512_load_si512(bytes);
                __m512i lo, hi;
                split_nibbles(raw, lo, hi);
                const __m512i w0 = decode(lo, hi, lut, 0);
                const __m512i w1 = decode(lo, hi, lut, 1);
                const float sw0  = scale_row[0];
                const float sw1  = scale_row[1];
                for (int row = 0; row < m; ++row) {
                    const __m512i act_i = _mm512_load_si512(
                        act + (static_cast<std::size_t>(row) * blocks + block) * 32);
                    const float sa = act_scale[static_cast<std::size_t>(row) * blocks + block];
                    left[row]  = _mm512_fmadd_ps(dp_bf16(zero, act_i, w0), _mm512_set1_ps(sa * sw0),
                                                 left[row]);
                    right[row] = _mm512_fmadd_ps(dp_bf16(zero, act_i, w1), _mm512_set1_ps(sa * sw1),
                                                 right[row]);
                }
            }
            const int col = (group << 3) + pair * 2;
            for (int row = 0; row < m; ++row) {
                float* out = y + static_cast<std::size_t>(row) * y_stride + col;
                out[0]     = hsum_ps(left[row]);
                out[1]     = hsum_ps(right[row]);
            }
        };
        // The extract lane has to be a constant. Pairs 0 and 2 use lanes 0,1; 1 and 3 use 2,3.
        auto low_lanes = [](__m512i lo, __m512i hi, __m512i table, int which) {
            return which == 0 ? weight_bf16<0>(lo, hi, table) : weight_bf16<1>(lo, hi, table);
        };
        auto high_lanes = [](__m512i lo, __m512i hi, __m512i table, int which) {
            return which == 0 ? weight_bf16<2>(lo, hi, table) : weight_bf16<3>(lo, hi, table);
        };
        pair_pass(0, low_lanes);
        pair_pass(1, high_lanes);
        pair_pass(2, low_lanes);
        pair_pass(3, high_lanes);
        cursor += static_cast<std::size_t>(blocks) * 128;
        sw += static_cast<std::size_t>(blocks) * 8;
    }
}

void gemm_bf16_rows(const std::uint16_t* act, const float* act_scale, const std::uint8_t* codes,
                    const float* weight_scale, int m, int blocks, int n0, int n1, float* y,
                    int y_stride) {
    for (int m0 = 0; m0 < m; m0 += 8) {
        const int rows = std::min(8, m - m0);
        gemm_bf16_rows_chunk(act + static_cast<std::size_t>(m0) * blocks * 32,
                             act_scale + static_cast<std::size_t>(m0) * blocks, codes, weight_scale,
                             rows, blocks, n0, n1, y + static_cast<std::size_t>(m0) * y_stride,
                             y_stride);
    }
}

void gemm_f32_packed_m1(const float* even, const float* odd, const float* act_scale,
                        const std::uint8_t* codes, const float* weight_scale, int blocks, int n0,
                        int n1, float* y) {
    const __m512 table         = _mm512_load_ps(kE2m1);
    const __m512 zero          = _mm512_setzero_ps();
    const int groups           = (n1 - n0) >> 3;
    const std::uint8_t* cursor = codes;
    const float* sw            = weight_scale;
    for (int group = 0; group < groups; ++group) {
        __m512 acc0 = zero, acc1 = zero, acc2 = zero, acc3 = zero;
        __m512 acc4 = zero, acc5 = zero, acc6 = zero, acc7 = zero;
        for (int block = 0; block < blocks; ++block) {
            prefetch_stream(cursor, (blocks - block) * 128);
            prefetch_stream(sw, (blocks - block) * 8);
            const __m512 act_even = _mm512_load_ps(even + (block << 4));
            const __m512 act_odd  = _mm512_load_ps(odd + (block << 4));
            const float sa        = act_scale[block];
            __m512 even_w, odd_w;
            decode16(cursor, table, even_w, odd_w);
            scale_into(acc0, pair_prod(act_even, act_odd, even_w, odd_w), sa * sw[0]);
            decode16(cursor + 16, table, even_w, odd_w);
            scale_into(acc1, pair_prod(act_even, act_odd, even_w, odd_w), sa * sw[1]);
            decode16(cursor + 32, table, even_w, odd_w);
            scale_into(acc2, pair_prod(act_even, act_odd, even_w, odd_w), sa * sw[2]);
            decode16(cursor + 48, table, even_w, odd_w);
            scale_into(acc3, pair_prod(act_even, act_odd, even_w, odd_w), sa * sw[3]);
            decode16(cursor + 64, table, even_w, odd_w);
            scale_into(acc4, pair_prod(act_even, act_odd, even_w, odd_w), sa * sw[4]);
            decode16(cursor + 80, table, even_w, odd_w);
            scale_into(acc5, pair_prod(act_even, act_odd, even_w, odd_w), sa * sw[5]);
            decode16(cursor + 96, table, even_w, odd_w);
            scale_into(acc6, pair_prod(act_even, act_odd, even_w, odd_w), sa * sw[6]);
            decode16(cursor + 112, table, even_w, odd_w);
            scale_into(acc7, pair_prod(act_even, act_odd, even_w, odd_w), sa * sw[7]);
            cursor += 128;
            sw += 8;
        }
        const int base = group << 3;
        y[base]        = hsum_ps(acc0);
        y[base + 1]    = hsum_ps(acc1);
        y[base + 2]    = hsum_ps(acc2);
        y[base + 3]    = hsum_ps(acc3);
        y[base + 4]    = hsum_ps(acc4);
        y[base + 5]    = hsum_ps(acc5);
        y[base + 6]    = hsum_ps(acc6);
        y[base + 7]    = hsum_ps(acc7);
    }
}

// One pass per pair of packed rows. A group is ~20 KB, so the later pairs reread L1.
void gemm_f32_packed_m6(const float* folded, const float* act_scale, const std::uint8_t* codes,
                        const float* weight_scale, int k, int blocks, int n0, int n1, float* y,
                        int y_stride) {
    const __m512 table = _mm512_load_ps(kE2m1);
    const __m512 zero  = _mm512_setzero_ps();
    const float* even[6];
    const float* odd[6];
    const float* sa[6];
    for (int row = 0; row < 6; ++row) {
        even[row] = folded + static_cast<std::size_t>(row) * k;
        odd[row]  = even[row] + (k >> 1);
        sa[row]   = act_scale + static_cast<std::size_t>(row) * blocks;
    }
    const int groups           = (n1 - n0) >> 3;
    const std::uint8_t* cursor = codes;
    const float* sw            = weight_scale;
    for (int group = 0; group < groups; ++group) {
        for (int pair = 0; pair < 4; ++pair) {
            __m512 a0 = zero, a1 = zero, a2 = zero, a3 = zero, a4 = zero, a5 = zero;
            __m512 b0 = zero, b1 = zero, b2 = zero, b3 = zero, b4 = zero, b5 = zero;
            const std::uint8_t* row = cursor + pair * 32;
            const float* row_sw     = sw + pair * 2;
            for (int block = 0; block < blocks; ++block) {
                prefetch_stream(row, (blocks - block) * 128);
                const int off = block << 4;
                __m512 e0, o0, e1, o1;
                decode16(row, table, e0, o0);
                decode16(row + 16, table, e1, o1);
                const float s0 = row_sw[0];
                const float s1 = row_sw[1];
                scale_into(
                    a0,
                    pair_prod(_mm512_load_ps(even[0] + off), _mm512_load_ps(odd[0] + off), e0, o0),
                    sa[0][block] * s0);
                scale_into(
                    b0,
                    pair_prod(_mm512_load_ps(even[0] + off), _mm512_load_ps(odd[0] + off), e1, o1),
                    sa[0][block] * s1);
                scale_into(
                    a1,
                    pair_prod(_mm512_load_ps(even[1] + off), _mm512_load_ps(odd[1] + off), e0, o0),
                    sa[1][block] * s0);
                scale_into(
                    b1,
                    pair_prod(_mm512_load_ps(even[1] + off), _mm512_load_ps(odd[1] + off), e1, o1),
                    sa[1][block] * s1);
                scale_into(
                    a2,
                    pair_prod(_mm512_load_ps(even[2] + off), _mm512_load_ps(odd[2] + off), e0, o0),
                    sa[2][block] * s0);
                scale_into(
                    b2,
                    pair_prod(_mm512_load_ps(even[2] + off), _mm512_load_ps(odd[2] + off), e1, o1),
                    sa[2][block] * s1);
                scale_into(
                    a3,
                    pair_prod(_mm512_load_ps(even[3] + off), _mm512_load_ps(odd[3] + off), e0, o0),
                    sa[3][block] * s0);
                scale_into(
                    b3,
                    pair_prod(_mm512_load_ps(even[3] + off), _mm512_load_ps(odd[3] + off), e1, o1),
                    sa[3][block] * s1);
                scale_into(
                    a4,
                    pair_prod(_mm512_load_ps(even[4] + off), _mm512_load_ps(odd[4] + off), e0, o0),
                    sa[4][block] * s0);
                scale_into(
                    b4,
                    pair_prod(_mm512_load_ps(even[4] + off), _mm512_load_ps(odd[4] + off), e1, o1),
                    sa[4][block] * s1);
                scale_into(
                    a5,
                    pair_prod(_mm512_load_ps(even[5] + off), _mm512_load_ps(odd[5] + off), e0, o0),
                    sa[5][block] * s0);
                scale_into(
                    b5,
                    pair_prod(_mm512_load_ps(even[5] + off), _mm512_load_ps(odd[5] + off), e1, o1),
                    sa[5][block] * s1);
                row += 128;
                row_sw += 8;
            }
            const int base             = (group << 3) + pair * 2;
            y[base]                    = hsum_ps(a0);
            y[y_stride + base]         = hsum_ps(a1);
            y[2 * y_stride + base]     = hsum_ps(a2);
            y[3 * y_stride + base]     = hsum_ps(a3);
            y[4 * y_stride + base]     = hsum_ps(a4);
            y[5 * y_stride + base]     = hsum_ps(a5);
            y[base + 1]                = hsum_ps(b0);
            y[y_stride + base + 1]     = hsum_ps(b1);
            y[2 * y_stride + base + 1] = hsum_ps(b2);
            y[3 * y_stride + base + 1] = hsum_ps(b3);
            y[4 * y_stride + base + 1] = hsum_ps(b4);
            y[5 * y_stride + base + 1] = hsum_ps(b5);
        }
        cursor += static_cast<std::size_t>(blocks) * 128;
        sw += static_cast<std::size_t>(blocks) * 8;
    }
}

// Decode each 32-weight block once per chunk and FMA it into every token. A chunk is small
// enough that the later row-pairs reread L1 instead of DRAM, so M tokens share one weight load.
template <int M>
void gemm_f32_packed_chunked(const float* folded, const float* act_scale, const std::uint8_t* codes,
                             const float* weight_scale, int k, int blocks, int n0, int n1, float* y,
                             int y_stride) {
    const __m512 table = _mm512_load_ps(kE2m1);
    const float* even[M];
    const float* odd[M];
    const float* sa[M];
    for (int row = 0; row < M; ++row) {
        even[row] = folded + static_cast<std::size_t>(row) * k;
        odd[row]  = even[row] + (k >> 1);
        sa[row]   = act_scale + static_cast<std::size_t>(row) * blocks;
    }
    constexpr int kChunk       = 32;
    const int groups           = (n1 - n0) >> 3;
    const std::uint8_t* cursor = codes;
    const float* sw            = weight_scale;
    for (int group = 0; group < groups; ++group) {
        alignas(64) float lane[8 * M * 16];
        std::memset(lane, 0, sizeof(lane));
        const int group_bytes = blocks * 128;
        prefetch_stream(cursor, group_bytes);
        if (group_bytes > 64) { prefetch_stream(cursor + 64, group_bytes - 64); }
        for (int start = 0; start < blocks; start += kChunk) {
            int count = kChunk;
            if (count > blocks - start) { count = blocks - start; }
            for (int pair = 0; pair < 4; ++pair) {
                __m512 a[M];
                __m512 b[M];
                for (int token = 0; token < M; ++token) {
                    a[token] = _mm512_load_ps(lane + ((pair * 2) * M + token) * 16);
                    b[token] = _mm512_load_ps(lane + ((pair * 2 + 1) * M + token) * 16);
                }
                const std::uint8_t* row =
                    cursor + static_cast<std::size_t>(start) * 128 + pair * 32;
                const float* row_sw = sw + static_cast<std::size_t>(start) * 8 + pair * 2;
                if (pair == 0 && start + count < blocks) {
                    const int left = (blocks - start - count) * 128;
                    const std::uint8_t* next =
                        cursor + static_cast<std::size_t>(start + count) * 128;
                    prefetch_stream(next, left);
                    if (left > 64) { prefetch_stream(next + 64, left - 64); }
                }
                for (int step = 0; step < count; ++step) {
                    const int block = start + step;
                    const int off   = block << 4;
                    __m512 e0, o0, e1, o1;
                    decode16(row, table, e0, o0);
                    decode16(row + 16, table, e1, o1);
                    const float s0 = row_sw[0];
                    const float s1 = row_sw[1];
                    for (int token = 0; token < M; ++token) {
                        const __m512 ae = _mm512_load_ps(even[token] + off);
                        const __m512 ao = _mm512_load_ps(odd[token] + off);
                        scale_into(a[token], pair_prod(ae, ao, e0, o0), sa[token][block] * s0);
                        scale_into(b[token], pair_prod(ae, ao, e1, o1), sa[token][block] * s1);
                    }
                    row += 128;
                    row_sw += 8;
                }
                for (int token = 0; token < M; ++token) {
                    _mm512_store_ps(lane + ((pair * 2) * M + token) * 16, a[token]);
                    _mm512_store_ps(lane + ((pair * 2 + 1) * M + token) * 16, b[token]);
                }
            }
        }
        for (int row = 0; row < 8; ++row) {
            for (int token = 0; token < M; ++token) {
                y[static_cast<std::size_t>(token) * y_stride + (group << 3) + row] =
                    hsum_ps(_mm512_load_ps(lane + (row * M + token) * 16));
            }
        }
        cursor += static_cast<std::size_t>(blocks) * 128;
        sw += static_cast<std::size_t>(blocks) * 8;
    }
}

std::atomic<int>& repacked_bf16_flag() {
    static std::atomic<int> flag{0};
    return flag;
}

} // namespace

void set_repacked_bf16(bool enabled) noexcept {
    repacked_bf16_flag().store(enabled ? 1 : 0, std::memory_order_relaxed);
}

void gemm_avx512(const std::uint8_t* act_q, const std::uint8_t* act_scales,
                 const std::uint8_t* codes, const std::uint8_t* weight_scales, int m, int k, int n0,
                 int n1, float* y, int y_stride) {
    const int blocks = k >> 5;
    thread_local AlignedFloats store;
    float* folded =
        store.ensure(static_cast<std::size_t>(m) * k + static_cast<std::size_t>(m) * blocks);
    float* scales = folded + static_cast<std::size_t>(m) * k;
    for (int row = 0; row < m; ++row) {
        split_activation(act_q + static_cast<std::size_t>(row) * k, k,
                         folded + static_cast<std::size_t>(row) * k,
                         folded + static_cast<std::size_t>(row) * k + (k >> 1));
        cache_scales(act_scales + static_cast<std::size_t>(row) * blocks, blocks,
                     scales + static_cast<std::size_t>(row) * blocks);
    }
    if (m == 1) {
        gemm_f32_m1(folded, folded + (k >> 1), scales, codes, weight_scales, k, n0, n1, y);
        return;
    }
    if (m == 6) {
        gemm_f32_m6(folded, scales, codes, weight_scales, k, n0, n1, y, y_stride);
        return;
    }
    gemm_f32_rows(folded, scales, codes, weight_scales, m, k, n0, n1, y, y_stride);
}

struct RepackPrep {
    AlignedFloats store;
    float* folded = nullptr;
    float* scales = nullptr;
    int m         = 0;
    int k         = 0;
    int blocks    = 0;
};

RepackPrep& repack_prep() {
    thread_local RepackPrep prep;
    return prep;
}

void begin_repacked(const std::uint8_t* act_q, const std::uint8_t* act_scales, int m, int k,
                    int max_rows) {
    RepackPrep& prep = repack_prep();
    prep.m           = m;
    prep.k           = k;
    prep.blocks      = k >> 5;
    const int groups = max_rows >> 3;
    prep.folded      = prep.store.ensure(static_cast<std::size_t>(m) * k +
                                         static_cast<std::size_t>(m) * prep.blocks +
                                         static_cast<std::size_t>(groups) * prep.blocks * 8);
    prep.scales      = prep.folded + static_cast<std::size_t>(m) * k;
    for (int row = 0; row < m; ++row) {
        split_activation(act_q + static_cast<std::size_t>(row) * k, k,
                         prep.folded + static_cast<std::size_t>(row) * k,
                         prep.folded + static_cast<std::size_t>(row) * k + (k >> 1));
        cache_scales(act_scales + static_cast<std::size_t>(row) * prep.blocks, prep.blocks,
                     prep.scales + static_cast<std::size_t>(row) * prep.blocks);
    }
}

void gemm_repacked_span(const std::uint8_t* packed, int rows, int n0, int n1, float* y,
                        int y_stride) {
    RepackPrep& prep = repack_prep();
    const int m      = prep.m;
    const int k      = prep.k;
    if (m <= 0 || n0 >= n1) { return; }
    const int use0 = (n0 + 7) & ~7;
    const int use1 = n1 & ~7;
    if (use0 != n0 || use1 != n1 || use0 >= use1) { return; }
    const int blocks             = prep.blocks;
    const int groups             = rows >> 3;
    const int slice_groups       = (use1 - use0) >> 3;
    const std::size_t code_bytes = static_cast<std::size_t>(groups) * blocks * 128;
    const std::uint8_t* codes    = packed + static_cast<std::size_t>(use0 >> 3) * blocks * 128;
    const std::uint8_t* raw_sw =
        packed + code_bytes + static_cast<std::size_t>(use0 >> 3) * blocks * 8;
    float* wscale         = prep.scales + static_cast<std::size_t>(m) * blocks;
    const int scale_count = slice_groups * blocks * 8;
    for (int index = 0; index < scale_count; ++index) { wscale[index] = ue8_fast(raw_sw[index]); }
    const float* folded = prep.folded;
    const float* scales = prep.scales;

    if (m == 1) {
        if (repacked_bf16_flag().load(std::memory_order_relaxed) != 0 &&
            ninfer::cpu_isa().avx512bf16 && ninfer::cpu_isa().os_zmm) {
            thread_local AlignedBf16 bits;
            std::uint16_t* act = bits.ensure(static_cast<std::size_t>(blocks) * 32);
            pack_act_halves(folded, folded + (k >> 1), blocks, act);
            gemm_bf16_m1(act, scales, codes, wscale, blocks, use0, use1, y);
            return;
        }
        gemm_f32_packed_m1(folded, folded + (k >> 1), scales, codes, wscale, blocks, use0, use1, y);
        return;
    }
    if (repacked_bf16_flag().load(std::memory_order_relaxed) == 0 && m >= 2 && m <= 8) {
        switch (m) {
        case 2:
            gemm_f32_packed_chunked<2>(folded, scales, codes, wscale, k, blocks, use0, use1, y,
                                       y_stride);
            return;
        case 3:
            gemm_f32_packed_chunked<3>(folded, scales, codes, wscale, k, blocks, use0, use1, y,
                                       y_stride);
            return;
        case 4:
            gemm_f32_packed_chunked<4>(folded, scales, codes, wscale, k, blocks, use0, use1, y,
                                       y_stride);
            return;
        case 5:
            gemm_f32_packed_chunked<5>(folded, scales, codes, wscale, k, blocks, use0, use1, y,
                                       y_stride);
            return;
        case 6:
            gemm_f32_packed_chunked<6>(folded, scales, codes, wscale, k, blocks, use0, use1, y,
                                       y_stride);
            return;
        case 7:
            gemm_f32_packed_chunked<7>(folded, scales, codes, wscale, k, blocks, use0, use1, y,
                                       y_stride);
            return;
        default:
            gemm_f32_packed_chunked<8>(folded, scales, codes, wscale, k, blocks, use0, use1, y,
                                       y_stride);
            return;
        }
    }
    const bool bf16 = ninfer::cpu_isa().avx512bf16 && ninfer::cpu_isa().os_zmm;
    if (bf16) {
        thread_local AlignedBf16 bits;
        std::uint16_t* act = bits.ensure(static_cast<std::size_t>(m) * blocks * 32);
        for (int row = 0; row < m; ++row) {
            pack_act_halves(folded + static_cast<std::size_t>(row) * k,
                            folded + static_cast<std::size_t>(row) * k + (k >> 1), blocks,
                            act + static_cast<std::size_t>(row) * blocks * 32);
        }
        gemm_bf16_rows(act, scales, codes, wscale, m, blocks, use0, use1, y, y_stride);
        return;
    }
    for (int row = 0; row < m; ++row) {
        gemm_f32_packed_m1(folded + static_cast<std::size_t>(row) * k,
                           folded + static_cast<std::size_t>(row) * k + (k >> 1),
                           scales + static_cast<std::size_t>(row) * blocks, codes, wscale, blocks,
                           use0, use1, y + static_cast<std::size_t>(row) * y_stride);
    }
}

void gemm_repacked(const std::uint8_t* act_q, const std::uint8_t* act_scales,
                   const std::uint8_t* packed, int m, int k, int rows, int n0, int n1, float* y,
                   int y_stride) {
    begin_repacked(act_q, act_scales, m, k, rows);
    gemm_repacked_span(packed, rows, n0, n1, y, y_stride);
}

void prepare_folded(const std::uint8_t* act_q, const std::uint8_t* act_scales, int m, int k,
                    float* folded, float* scales) {
    const int blocks = k >> 5;
    for (int row = 0; row < m; ++row) {
        split_activation(act_q + static_cast<std::size_t>(row) * k, k,
                         folded + static_cast<std::size_t>(row) * k,
                         folded + static_cast<std::size_t>(row) * k + (k >> 1));
        cache_scales(act_scales + static_cast<std::size_t>(row) * blocks, blocks,
                     scales + static_cast<std::size_t>(row) * blocks);
    }
}

void gemm_folded_artifact(const float* folded, const float* scales, int m, int k,
                          const std::uint8_t* codes, const std::uint8_t* weight_scales, int n0,
                          int n1, float* y, int y_stride) {
    if (m <= 0 || n0 >= n1) { return; }
    if (m == 1) {
        gemm_f32_m1(folded, folded + (k >> 1), scales, codes, weight_scales, k, n0, n1, y);
        return;
    }
    if (m == 6) {
        gemm_f32_m6(folded, scales, codes, weight_scales, k, n0, n1, y, y_stride);
        return;
    }
    gemm_f32_rows(folded, scales, codes, weight_scales, m, k, n0, n1, y, y_stride);
}

void gemm_repacked_prepared(const float* folded, const float* scales, int m, int k,
                            const std::uint8_t* packed, int rows, int n0, int n1, float* y,
                            int y_stride) {
    if (m <= 0 || n0 >= n1) { return; }
    const int use0 = (n0 + 7) & ~7;
    const int use1 = n1 & ~7;
    if (use0 != n0 || use1 != n1 || use0 >= use1) { return; }
    const int blocks             = k >> 5;
    const int groups             = rows >> 3;
    const int slice_groups       = (use1 - use0) >> 3;
    const std::size_t code_bytes = static_cast<std::size_t>(groups) * blocks * 128;
    const std::uint8_t* codes    = packed + static_cast<std::size_t>(use0 >> 3) * blocks * 128;
    const std::uint8_t* raw_sw =
        packed + code_bytes + static_cast<std::size_t>(use0 >> 3) * blocks * 8;
    thread_local AlignedFloats scale_store;
    const int scale_count = slice_groups * blocks * 8;
    float* wscale         = scale_store.ensure(static_cast<std::size_t>(scale_count));
    for (int index = 0; index < scale_count; ++index) { wscale[index] = ue8_fast(raw_sw[index]); }

    if (m == 1) {
        gemm_f32_packed_m1(folded, folded + (k >> 1), scales, codes, wscale, blocks, use0, use1, y);
        return;
    }
    if (m >= 2 && m <= 8) {
        switch (m) {
        case 2:
            gemm_f32_packed_chunked<2>(folded, scales, codes, wscale, k, blocks, use0, use1, y,
                                       y_stride);
            return;
        case 3:
            gemm_f32_packed_chunked<3>(folded, scales, codes, wscale, k, blocks, use0, use1, y,
                                       y_stride);
            return;
        case 4:
            gemm_f32_packed_chunked<4>(folded, scales, codes, wscale, k, blocks, use0, use1, y,
                                       y_stride);
            return;
        case 5:
            gemm_f32_packed_chunked<5>(folded, scales, codes, wscale, k, blocks, use0, use1, y,
                                       y_stride);
            return;
        case 6:
            gemm_f32_packed_chunked<6>(folded, scales, codes, wscale, k, blocks, use0, use1, y,
                                       y_stride);
            return;
        case 7:
            gemm_f32_packed_chunked<7>(folded, scales, codes, wscale, k, blocks, use0, use1, y,
                                       y_stride);
            return;
        default:
            gemm_f32_packed_chunked<8>(folded, scales, codes, wscale, k, blocks, use0, use1, y,
                                       y_stride);
            return;
        }
    }
    for (int row = 0; row < m; ++row) {
        gemm_f32_packed_m1(folded + static_cast<std::size_t>(row) * k,
                           folded + static_cast<std::size_t>(row) * k + (k >> 1),
                           scales + static_cast<std::size_t>(row) * blocks, codes, wscale, blocks,
                           use0, use1, y + static_cast<std::size_t>(row) * y_stride);
    }
}

} // namespace ninfer::ops::mxcpu::detail
