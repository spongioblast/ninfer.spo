#include "ops/linear/mxfp4_cpu/mxfp4_cpu.h"

#include "ops/linear/mxfp4_cpu/mxfp4_cpu_detail.h"

#include <algorithm>
#include <bit>
#include <cstdint>

#include <immintrin.h>

namespace ninfer::ops::mxcpu::detail {
namespace {

constexpr float kInv448 = 1.0f / 448.0f;

// f32_to_e4m3 of 16 lanes after the +-448 clamp, bit for bit: round to nearest even with the
// carry trick on the raw bits, E4M3 subnormals through variable shifts.
__m128i e4m3_lanes(__m512 value) {
    const __m512i bits = _mm512_castps_si512(value);
    const __m512i one  = _mm512_set1_epi32(1);
    const __m512i sign = _mm512_and_si512(_mm512_srli_epi32(bits, 24), _mm512_set1_epi32(0x80));
    const __m512i a    = _mm512_and_si512(bits, _mm512_set1_epi32(0x7fffffff));
    const __m512i exp  = _mm512_srli_epi32(a, 23);

    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(a, 20), one);
    __m512i normal    = _mm512_srli_epi32(_mm512_add_epi32(_mm512_add_epi32(a, _mm512_set1_epi32(0x7ffff)), lsb), 20);
    normal = _mm512_min_epu32(_mm512_sub_epi32(normal, _mm512_set1_epi32(120 << 3)), _mm512_set1_epi32(0x7e));

    const __m512i shift = _mm512_sub_epi32(_mm512_set1_epi32(141), exp);
    const __m512i sig   = _mm512_or_si512(_mm512_and_si512(a, _mm512_set1_epi32(0x7fffff)), _mm512_set1_epi32(1 << 23));
    const __m512i half  = _mm512_sllv_epi32(one, _mm512_sub_epi32(shift, one));
    const __m512i odd   = _mm512_and_si512(_mm512_srlv_epi32(sig, shift), one);
    __m512i sub = _mm512_srlv_epi32(_mm512_add_epi32(_mm512_add_epi32(sig, _mm512_sub_epi32(half, one)), odd), shift);
    sub         = _mm512_min_epu32(sub, _mm512_set1_epi32(8));

    __m512i code = _mm512_mask_mov_epi32(sub, _mm512_cmpge_epi32_mask(exp, _mm512_set1_epi32(121)), normal);
    code = _mm512_mask_mov_epi32(code, _mm512_cmpgt_epi32_mask(a, _mm512_set1_epi32(0x7f800000)), _mm512_set1_epi32(0x7f));
    return _mm512_cvtepi32_epi8(_mm512_or_si512(code, sign));
}

// Largest |x| of 32 values, NaN lanes counted as 0 like std::max in the scalar loop.
float block_amax(__m512 lo, __m512 hi) {
    const __m512i abs_mask = _mm512_set1_epi32(0x7fffffff);
    const __m512i inf      = _mm512_set1_epi32(0x7f800000);
    __m512i a = _mm512_and_si512(_mm512_castps_si512(lo), abs_mask);
    __m512i b = _mm512_and_si512(_mm512_castps_si512(hi), abs_mask);
    a         = _mm512_maskz_mov_epi32(_mm512_cmple_epu32_mask(a, inf), a);
    b         = _mm512_maskz_mov_epi32(_mm512_cmple_epu32_mask(b, inf), b);
    const __m512i m16 = _mm512_max_epu32(a, b);
    const __m256i m8  = _mm256_max_epu32(_mm512_castsi512_si256(m16), _mm512_extracti64x4_epi64(m16, 1));
    __m128i m4        = _mm_max_epu32(_mm256_castsi256_si128(m8), _mm256_extracti128_si256(m8, 1));
    m4                = _mm_max_epu32(m4, _mm_shuffle_epi32(m4, 0x4e));
    m4                = _mm_max_epu32(m4, _mm_shuffle_epi32(m4, 0xb1));
    return std::bit_cast<float>(static_cast<std::uint32_t>(_mm_cvtsi128_si32(m4)));
}

} // namespace

void act_quant_e4m3_avx512(const std::uint16_t* x_bf16, int k, std::uint8_t* codes, std::uint8_t* scales) {
    const int blocks = k >> 5;
    for (int block = 0; block < blocks; ++block) {
        const std::uint16_t* row = x_bf16 + (block << 5);
        const __m512i raw        = _mm512_loadu_si512(row);
        const __m512 lo = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(raw)), 16));
        const __m512 hi = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(raw, 1)), 16));
        const float amax             = std::max(block_amax(lo, hi), 1e-4f);
        const float scaled           = amax * kInv448;
        const auto bits              = std::bit_cast<std::uint32_t>(scaled);
        const std::uint32_t exponent = (bits >> 23) & 0xffu;
        const std::uint32_t mantissa = bits & 0x7fffffu;
        const int power              = static_cast<int>(exponent) - 127 + (mantissa != 0);
        const int biased             = 127 - power;
        if (biased <= 0 || biased >= 255) {
            act_quant_e4m3(row, 32, codes + (block << 5), scales + block);
            continue;
        }
        scales[block]         = static_cast<std::uint8_t>(power + 127);
        const __m512 inv      = _mm512_set1_ps(std::bit_cast<float>(static_cast<std::uint32_t>(biased) << 23));
        std::uint8_t* out     = codes + (block << 5);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out), e4m3_lanes(_mm512_mul_ps(lo, inv)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 16), e4m3_lanes(_mm512_mul_ps(hi, inv)));
    }
}

} // namespace ninfer::ops::mxcpu::detail
