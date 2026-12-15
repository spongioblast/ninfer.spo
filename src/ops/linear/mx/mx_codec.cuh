#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace ninfer::ops::mx {

__device__ __forceinline__ float ue8m0_to_f32(unsigned byte) {
    return __uint_as_float((byte & 0xffu) << 23);
}

__device__ __forceinline__ float e2m1_to_f32(unsigned nibble) {
    float mag;
    switch (nibble & 7u) {
    case 0:
        mag = 0.f;
        break;
    case 1:
        mag = 0.5f;
        break;
    case 2:
        mag = 1.f;
        break;
    case 3:
        mag = 1.5f;
        break;
    case 4:
        mag = 2.f;
        break;
    case 5:
        mag = 3.f;
        break;
    case 6:
        mag = 4.f;
        break;
    default:
        mag = 6.f;
        break;
    }
    return (nibble & 8u) ? -mag : mag;
}

__device__ __forceinline__ std::uint8_t e2m1_to_e4m3(unsigned nibble) {
    unsigned mag;
    switch (nibble & 7u) {
    case 0:
        mag = 0x00u;
        break;
    case 1:
        mag = 0x30u;
        break;
    case 2:
        mag = 0x38u;
        break;
    case 3:
        mag = 0x3cu;
        break;
    case 4:
        mag = 0x40u;
        break;
    case 5:
        mag = 0x44u;
        break;
    case 6:
        mag = 0x48u;
        break;
    default:
        mag = 0x4cu;
        break;
    }
    return static_cast<std::uint8_t>(mag | ((nibble & 8u) << 4));
}

__device__ __forceinline__ float2 e4m3x2_to_f32(unsigned packed16) {
    __nv_fp8x2_e4m3 value;
    value.__x = static_cast<unsigned short>(packed16);
    return static_cast<float2>(value);
}

__device__ __forceinline__ float round_bf16(float x) {
    return __bfloat162float(__float2bfloat16(x));
}

__device__ __forceinline__ uint4 ld_cs_v4(const void* ptr) {
    uint4 value;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
                 : "l"(ptr));
    return value;
}

__device__ __forceinline__ uint4 ld_cg_v4(const void* ptr) {
    uint4 value;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
                 : "l"(ptr));
    return value;
}

__device__ __forceinline__ uint4 ld_ca_v4(const void* ptr) {
    uint4 value;
    asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
                 : "l"(ptr));
    return value;
}

__device__ __forceinline__ unsigned ld_u8(const std::uint8_t* ptr) {
    unsigned value;
    asm volatile("ld.global.nc.u8 %0, [%1];" : "=r"(value) : "l"(ptr));
    return value & 0xffu;
}

// Block-wide copy of `rows` rows of `len` bytes, `stride` bytes apart in global memory, into
// packed rows in shared memory. Loads go out in batches ahead of their stores, so a warp waits
// once per batch instead of once per load (each load and store pair would otherwise stall the
// warp for a full memory round trip). 16-byte loads when every address and length is 16-aligned.
__device__ __forceinline__ void stage_rows(std::uint8_t* dst, const std::uint8_t* src, int rows, int len,
                                           std::int64_t stride) {
    constexpr int kBatch = 8;
    const int tid        = static_cast<int>(threadIdx.x);
    const int step       = static_cast<int>(blockDim.x);
    const auto ends      = reinterpret_cast<std::uintptr_t>(src) | reinterpret_cast<std::uintptr_t>(dst) |
                      static_cast<std::uintptr_t>(len) | static_cast<std::uintptr_t>(stride);
    if ((ends & 15u) == 0) {
        const int per   = len >> 4;
        const int total = rows * per;
        for (int base = tid; base < total; base += step * kBatch) {
            uint4 value[kBatch];
#pragma unroll
            for (int j = 0; j < kBatch; ++j) {
                const int i = base + j * step;
                if (i < total) value[j] = ld_ca_v4(src + (i / per) * stride + 16 * (i % per));
            }
#pragma unroll
            for (int j = 0; j < kBatch; ++j) {
                const int i = base + j * step;
                if (i < total) *reinterpret_cast<uint4*>(dst + 16 * i) = value[j];
            }
        }
        return;
    }
    const int total = rows * len;
    for (int base = tid; base < total; base += step * kBatch) {
        unsigned value[kBatch];
#pragma unroll
        for (int j = 0; j < kBatch; ++j) {
            const int i = base + j * step;
            if (i < total) value[j] = ld_u8(src + (i / len) * stride + i % len);
        }
#pragma unroll
        for (int j = 0; j < kBatch; ++j) {
            const int i = base + j * step;
            if (i < total) dst[i] = static_cast<std::uint8_t>(value[j]);
        }
    }
}

// codes is 16 bytes = 32 E2M1 values. act0/act1 are the 32 E4M3 bytes.
__device__ __forceinline__ float dot32_fp4(uint4 codes, uint4 act0, uint4 act1) {
    const unsigned cw[4] = {codes.x, codes.y, codes.z, codes.w};
    const unsigned aw[8] = {act0.x, act0.y, act0.z, act0.w, act1.x, act1.y, act1.z, act1.w};
    float partial[4]     = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int byte = 0; byte < 16; ++byte) {
        const unsigned nibbles = (cw[byte >> 2] >> (8 * (byte & 3))) & 0xffu;
        const unsigned pair    = (aw[byte >> 1] >> (16 * (byte & 1))) & 0xffffu;
        const float2 decoded   = e4m3x2_to_f32(pair);
        float& slot            = partial[byte & 3];
        slot                   = fmaf(e2m1_to_f32(nibbles & 0xfu), decoded.x, slot);
        slot                   = fmaf(e2m1_to_f32(nibbles >> 4), decoded.y, slot);
    }
    return (partial[0] + partial[1]) + (partial[2] + partial[3]);
}

__device__ __forceinline__ float dot32_fp8(uint4 w0, uint4 w1, uint4 act0, uint4 act1) {
    const unsigned ww[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    const unsigned aw[8] = {act0.x, act0.y, act0.z, act0.w, act1.x, act1.y, act1.z, act1.w};
    float partial[4]     = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int word = 0; word < 8; ++word) {
        const float2 a0 = e4m3x2_to_f32(aw[word]);
        const float2 b0 = e4m3x2_to_f32(ww[word]);
        const float2 a1 = e4m3x2_to_f32(aw[word] >> 16);
        const float2 b1 = e4m3x2_to_f32(ww[word] >> 16);
        float& slot     = partial[word & 3];
        slot            = fmaf(b0.x, a0.x, slot);
        slot            = fmaf(b0.y, a0.y, slot);
        slot            = fmaf(b1.x, a1.x, slot);
        slot            = fmaf(b1.y, a1.y, slot);
    }
    return (partial[0] + partial[1]) + (partial[2] + partial[3]);
}

__device__ __forceinline__ void store_out(void* out, std::int64_t ldo, int row, int col,
                                          float value, bool bf16) {
    if (bf16) {
        auto* dst = reinterpret_cast<__nv_bfloat16*>(out) + row * ldo + col;
        *dst      = __float2bfloat16(value);
    } else {
        auto* dst = reinterpret_cast<float*>(out) + row * ldo + col;
        *dst      = value;
    }
}

__device__ __forceinline__ int shared_byte(int row, int logical_byte, int segment_mask) {
    const int segment = logical_byte >> 4;
    const int within  = logical_byte & 15;
    return ((segment ^ (row & segment_mask)) << 4) + within;
}

} // namespace ninfer::ops::mx
