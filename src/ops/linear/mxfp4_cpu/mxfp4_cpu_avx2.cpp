#include "ops/linear/mxfp4_cpu/mxfp4_cpu_detail.h"

#include <immintrin.h>

namespace ninfer::ops::mxcpu::detail {
namespace {

alignas(32) constexpr float kE2m1[16] = {0.f, 0.5f,  1.f,  1.5f,  2.f,  3.f,  4.f,  6.f,
                                         0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

float horizontal(__m256 value) {
    __m128 low  = _mm256_castps256_ps128(value);
    __m128 high = _mm256_extractf128_ps(value, 1);
    low         = _mm_add_ps(low, high);
    low         = _mm_add_ps(low, _mm_movehl_ps(low, low));
    low         = _mm_add_ss(low, _mm_shuffle_ps(low, low, 1));
    return _mm_cvtss_f32(low);
}

void decode_block(const std::uint8_t* packed, __m256 out[4]) {
    const __m128i raw      = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed));
    const __m256i words    = _mm256_cvtepu8_epi16(raw);
    const __m256i low      = _mm256_and_si256(words, _mm256_set1_epi16(0x0f));
    const __m256i high     = _mm256_and_si256(_mm256_srli_epi16(words, 4), _mm256_set1_epi16(0x0f));
    const __m256i nibbles  = _mm256_or_si256(low, _mm256_slli_epi16(high, 8));
    const __m128i first    = _mm256_castsi256_si128(nibbles);
    const __m128i second   = _mm256_extracti128_si256(nibbles, 1);
    const __m256i index[4] = {
        _mm256_cvtepu8_epi32(first),
        _mm256_cvtepu8_epi32(_mm_srli_si128(first, 8)),
        _mm256_cvtepu8_epi32(second),
        _mm256_cvtepu8_epi32(_mm_srli_si128(second, 8)),
    };
    for (int part = 0; part < 4; ++part) { out[part] = _mm256_i32gather_ps(kE2m1, index[part], 4); }
}

} // namespace

void gemm_avx2(const std::uint8_t* act_q, const std::uint8_t* act_scales, const std::uint8_t* codes,
               const std::uint8_t* weight_scales, int m, int k, int n0, int n1, float* y,
               int y_stride) {
    thread_local AlignedFloats folded_store;
    float* folded        = folded_store.ensure(static_cast<std::size_t>(m) * k);
    const int blocks     = k >> 5;
    const int code_bytes = k >> 1;
    for (int row = 0; row < m; ++row) {
        expand_e4m3(act_q + static_cast<std::size_t>(row) * k, k,
                    folded + static_cast<std::size_t>(row) * k);
    }
    for (int n = n0; n < n1; ++n) {
        const std::uint8_t* code_row  = codes + static_cast<std::size_t>(n) * code_bytes;
        const std::uint8_t* scale_row = weight_scales + static_cast<std::size_t>(n) * blocks;
        if (n + 2 < n1) {
            _mm_prefetch(
                reinterpret_cast<const char*>(code_row + static_cast<std::size_t>(code_bytes) * 2),
                _MM_HINT_T0);
        }
        __m256 lane[8][4];
        for (int row = 0; row < m; ++row) {
            for (int part = 0; part < 4; ++part) { lane[row][part] = _mm256_setzero_ps(); }
        }
        for (int block = 0; block < blocks; ++block) {
            __m256 weight[4];
            decode_block(code_row + (block << 4), weight);
            const float weight_scale = ue8m0_to_f32(scale_row[block]);
            for (int row = 0; row < m; ++row) {
                const float* act   = folded + static_cast<std::size_t>(row) * k + (block << 5);
                const __m256 scale = _mm256_set1_ps(
                    ue8m0_to_f32(act_scales[static_cast<std::size_t>(row) * blocks + block]) *
                    weight_scale);
                lane[row][0] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(act), weight[0]),
                                               scale, lane[row][0]);
                lane[row][1] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(act + 8), weight[1]),
                                               scale, lane[row][1]);
                lane[row][2] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(act + 16), weight[2]),
                                               scale, lane[row][2]);
                lane[row][3] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(act + 24), weight[3]),
                                               scale, lane[row][3]);
            }
        }
        for (int row = 0; row < m; ++row) {
            const __m256 sum = _mm256_add_ps(_mm256_add_ps(lane[row][0], lane[row][1]),
                                             _mm256_add_ps(lane[row][2], lane[row][3]));
            y[static_cast<std::size_t>(row) * y_stride + (n - n0)] = horizontal(sum);
        }
    }
}

} // namespace ninfer::ops::mxcpu::detail
