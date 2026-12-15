#include "ops/linear/mxfp4_cpu/mxfp4_cpu.h"

#include "ops/linear/mxfp4_cpu/mxfp4_cpu_detail.h"

#include <algorithm>
#include <cmath>

namespace ninfer::ops::mxcpu {
namespace {

constexpr float kInv448 = 1.0f / 448.0f;

} // namespace

void act_quant_e4m3(const std::uint16_t* x_bf16, int k, std::uint8_t* codes, std::uint8_t* scales) {
    const int blocks = k >> 5;
    for (int block = 0; block < blocks; ++block) {
        const std::uint16_t* row = x_bf16 + (block << 5);
        float amax               = 0.f;
        for (int lane = 0; lane < 32; ++lane) {
            amax = std::max(amax, std::fabs(detail::bf16_to_f32(row[lane])));
        }
        amax                         = std::max(amax, 1e-4f);
        const float scaled           = amax * kInv448;
        const auto bits              = std::bit_cast<std::uint32_t>(scaled);
        const std::uint32_t exponent = (bits >> 23) & 0xffu;
        const std::uint32_t mantissa = bits & 0x7fffffu;
        const int power              = static_cast<int>(exponent) - 127 + (mantissa != 0);
        scales[block]                = static_cast<std::uint8_t>(power + 127);
        std::uint8_t* quantized      = codes + (block << 5);
        const int biased             = 127 - power;
        auto store_lane              = [&](int lane, float value) {
            if (value > 448.f) {
                value = 448.f;
            } else if (value < -448.f) {
                value = -448.f;
            }
            quantized[lane] = detail::f32_to_e4m3(value);
        };
        if (biased > 0 && biased < 255) {
            const float inv_scale = std::bit_cast<float>(static_cast<std::uint32_t>(biased) << 23);
            for (int lane = 0; lane < 32; ++lane) {
                store_lane(lane, detail::bf16_to_f32(row[lane]) * inv_scale);
            }
        } else {
            for (int lane = 0; lane < 32; ++lane) {
                store_lane(lane, std::ldexp(detail::bf16_to_f32(row[lane]), -power));
            }
        }
    }
}

namespace detail {

void expand_e4m3(const std::uint8_t* codes, int k, float* dst) {
    for (int index = 0; index < k; ++index) { dst[index] = e4m3_to_f32(codes[index]); }
}

void gemm_scalar(const std::uint8_t* act_q, const std::uint8_t* act_scales,
                 const std::uint8_t* codes, const std::uint8_t* weight_scales, int m, int k, int n0,
                 int n1, float* y, int y_stride) {
    const int blocks      = k >> 5;
    const int code_stride = k >> 1;
    for (int n = n0; n < n1; ++n) {
        const std::uint8_t* code_row  = codes + static_cast<std::size_t>(n) * code_stride;
        const std::uint8_t* scale_row = weight_scales + static_cast<std::size_t>(n) * blocks;
        for (int row = 0; row < m; ++row) {
            const std::uint8_t* aq = act_q + static_cast<std::size_t>(row) * k;
            const std::uint8_t* as = act_scales + static_cast<std::size_t>(row) * blocks;
            float acc              = 0.f;
            for (int block = 0; block < blocks; ++block) {
                float partial                = 0.f;
                const std::uint8_t* packed   = code_row + (block << 4);
                const std::uint8_t* aq_block = aq + (block << 5);
                for (int lane = 0; lane < 32; ++lane) {
                    const std::uint8_t byte = packed[lane >> 1];
                    const int nibble        = (lane & 1) ? (byte >> 4) : (byte & 0x0f);
                    partial += e4m3_to_f32(aq_block[lane]) * e2m1_to_f32(nibble);
                }
                acc += partial * ue8m0_to_f32(as[block]) * ue8m0_to_f32(scale_row[block]);
            }
            y[static_cast<std::size_t>(row) * y_stride + (n - n0)] = acc;
        }
    }
}

} // namespace detail
} // namespace ninfer::ops::mxcpu
