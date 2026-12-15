#pragma once

#include "ops/linear/mx/mx_codec.cuh"
#include "ops/common/mma.cuh"

namespace ninfer::ops::mx {
namespace mma_detail {

constexpr int kBM = 64;
constexpr int kBN = 64;
constexpr int kBK = 32;

__device__ __forceinline__ void scale_regs(int lane, int row_base, int col_base, int m, int n,
                                           int group, int scale_col, int k_block, int k_blocks,
                                           int s_stride, const std::uint8_t* s,
                                           const std::uint8_t* w_scales, bool fp4, unsigned& sfa,
                                           unsigned& sfb) {
    const int quad = lane >> 2;
    const int tig  = lane & 3;
    sfa            = 0x7fu;
    sfb            = 0x7fu;
    if (tig < 2) {
        const int local = tig == 0 ? quad : quad + 8;
        const int row   = row_base + local;
        if (row >= 0 && row < m) { sfa = s[static_cast<std::int64_t>(row) * s_stride + scale_col]; }
    }
    if (tig == 0) {
        const int col = col_base + quad;
        if (col >= 0 && col < n) {
            const std::int64_t global = static_cast<std::int64_t>(group) * n + col;
            const std::uint8_t* ptr   = fp4 ? w_scales + global * k_blocks + k_block
                                            : w_scales + (global >> 5) * k_blocks + k_block;
            sfb                       = *ptr;
        }
    }
}

template <bool Fp4>
__global__ void mx_mma_kernel(const std::uint8_t* __restrict__ q,
                              const std::uint8_t* __restrict__ s, int m, int k, int n, int groups,
                              const std::uint8_t* __restrict__ codes,
                              const std::uint8_t* __restrict__ scales, void* __restrict__ out,
                              std::int64_t ldo, int bf16_out) {
    constexpr int kSeg = kBK / 16 - 1;
    const int group    = static_cast<int>(blockIdx.z);
    const int m0       = static_cast<int>(blockIdx.y) * kBM;
    const int n0       = static_cast<int>(blockIdx.x) * kBN;
    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const int warp     = static_cast<int>(threadIdx.x) >> 5;
    const int warp_m   = warp >> 1;
    const int warp_n   = warp & 1;
    const int kb_count = k >> 5;
    const int q_stride = groups * k;
    const int s_stride = groups * kb_count;
    const int k_bias   = group * k;
    const int s_bias   = group * kb_count;

    __shared__ __align__(16) std::uint8_t a_tile[kBM * kBK];
    __shared__ __align__(16) std::uint8_t b_tile[kBN * kBK];

    float acc[2][4][4];
    float carry[2][4][4];
#pragma unroll
    for (int mm = 0; mm < 2; ++mm)
#pragma unroll
        for (int nn = 0; nn < 4; ++nn)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                acc[mm][nn][c]   = 0.f;
                carry[mm][nn][c] = 0.f;
            }

    const int a_matrix      = lane >> 3;
    const int a_row_offset  = (lane & 7) + ((a_matrix & 1) << 3);
    const int a_column_byte = (a_matrix >> 1) * 16;
    const int b_row_offset  = lane & 7;
    const int b_column_byte = ((lane >> 3) & 1) * 16;

    for (int kb = 0; kb < kb_count; ++kb) {
        const int k_base = kb * kBK;
        const int task   = static_cast<int>(threadIdx.x);
        {
            const int row     = task >> 1;
            const int logical = (task & 1) * 16;
            uint4 value       = make_uint4(0, 0, 0, 0);
            const int grow    = m0 + row;
            if (grow < m) {
                value = ld_cg_v4(q + static_cast<std::int64_t>(grow) * q_stride + k_bias + k_base +
                                 logical);
            }
            const int phys                                       = shared_byte(row, logical, kSeg);
            *reinterpret_cast<uint4*>(a_tile + row * kBK + phys) = value;
        }
        if constexpr (Fp4) {
            if (task < kBN) {
                const int grow                        = n0 + task;
                alignas(16) std::uint8_t expanded[32] = {};
                if (grow < n) {
                    const std::int64_t global = static_cast<std::int64_t>(group) * n + grow;
                    const uint4 packed        = ld_cs_v4(codes + global * (k >> 1) + (k_base >> 1));
                    const unsigned word[4]    = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
                    for (int byte = 0; byte < 16; ++byte) {
                        const unsigned nibbles = (word[byte >> 2] >> (8 * (byte & 3))) & 0xffu;
                        expanded[2 * byte]     = e2m1_to_e4m3(nibbles & 0xfu);
                        expanded[2 * byte + 1] = e2m1_to_e4m3(nibbles >> 4);
                    }
                }
#pragma unroll
                for (int seg = 0; seg < 2; ++seg) {
                    const uint4 chunk = *reinterpret_cast<const uint4*>(expanded + seg * 16);
                    const int phys    = shared_byte(task, seg * 16, kSeg);
                    *reinterpret_cast<uint4*>(b_tile + task * kBK + phys) = chunk;
                }
            }
        } else {
            const int row     = task >> 1;
            const int logical = (task & 1) * 16;
            uint4 value       = make_uint4(0, 0, 0, 0);
            const int grow    = n0 + row;
            if (grow < n) {
                const std::int64_t global = static_cast<std::int64_t>(group) * n + grow;
                value                     = ld_cs_v4(codes + global * k + k_base + logical);
            }
            const int phys                                       = shared_byte(row, logical, kSeg);
            *reinterpret_cast<uint4*>(b_tile + row * kBK + phys) = value;
        }
        __syncthreads();

        unsigned a_frag[2][4];
        unsigned b_frag[4][2];
#pragma unroll
        for (int mm = 0; mm < 2; ++mm) {
            const int row  = warp_m * 32 + mm * 16 + a_row_offset;
            const int phys = shared_byte(row, a_column_byte, kSeg);
            ninfer::ops::ldmatrix_x4(a_frag[mm][0], a_frag[mm][1], a_frag[mm][2], a_frag[mm][3],
                                     ninfer::ops::smem_addr(a_tile + row * kBK + phys));
        }
#pragma unroll
        for (int nn = 0; nn < 4; ++nn) {
            const int row  = warp_n * 32 + nn * 8 + b_row_offset;
            const int phys = shared_byte(row, b_column_byte, kSeg);
            ninfer::ops::ldmatrix_x2(b_frag[nn][0], b_frag[nn][1],
                                     ninfer::ops::smem_addr(b_tile + row * kBK + phys));
        }

#pragma unroll
        for (int mm = 0; mm < 2; ++mm) {
#pragma unroll
            for (int nn = 0; nn < 4; ++nn) {
                unsigned sfa, sfb;
                scale_regs(lane, m0 + warp_m * 32 + mm * 16, n0 + warp_n * 32 + nn * 8, m, n, group,
                           s_bias + kb, kb, kb_count, s_stride, s, scales, Fp4, sfa, sfb);
                ninfer::ops::mma_mxfp8_e4m3_scaled(acc[mm][nn][0], acc[mm][nn][1], acc[mm][nn][2],
                                                   acc[mm][nn][3], a_frag[mm][0], a_frag[mm][1],
                                                   a_frag[mm][2], a_frag[mm][3], b_frag[nn][0],
                                                   b_frag[nn][1], sfa, 0, 0, sfb, 0, 0);
            }
        }
        __syncthreads();
        if (((kb + 1) & 15) == 0) {
#pragma unroll
            for (int mm = 0; mm < 2; ++mm)
#pragma unroll
                for (int nn = 0; nn < 4; ++nn)
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        carry[mm][nn][c] += acc[mm][nn][c];
                        acc[mm][nn][c] = 0.f;
                    }
        }
    }
#pragma unroll
    for (int mm = 0; mm < 2; ++mm)
#pragma unroll
        for (int nn = 0; nn < 4; ++nn)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[mm][nn][c] += carry[mm][nn][c];

    const int acc_m = lane >> 2;
    const int acc_n = 2 * (lane & 3);
#pragma unroll
    for (int mm = 0; mm < 2; ++mm) {
#pragma unroll
        for (int nn = 0; nn < 4; ++nn) {
            const int r0  = m0 + warp_m * 32 + mm * 16 + acc_m;
            const int c0  = n0 + warp_n * 32 + nn * 8 + acc_n;
            const int col = group * n + c0;
            if (r0 < m && c0 < n) store_out(out, ldo, r0, col, acc[mm][nn][0], bf16_out != 0);
            if (r0 < m && c0 + 1 < n)
                store_out(out, ldo, r0, col + 1, acc[mm][nn][1], bf16_out != 0);
            if (r0 + 8 < m && c0 < n)
                store_out(out, ldo, r0 + 8, col, acc[mm][nn][2], bf16_out != 0);
            if (r0 + 8 < m && c0 + 1 < n)
                store_out(out, ldo, r0 + 8, col + 1, acc[mm][nn][3], bf16_out != 0);
        }
    }
}

} // namespace mma_detail
} // namespace ninfer::ops::mx
