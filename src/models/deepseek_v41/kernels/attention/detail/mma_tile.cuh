#pragma once

// BF16 m16n8k16 tile: C[m, n] = A[m, k] x B[n, k]^T with FP32 accumulation.
// A and B rows are XOR-swizzled so ldmatrix sees the standard layout. NRows of B
// is NTiles * 8 and NTiles is even (ldmatrix.x4 covers two n8 tiles).

#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"

#include <cuda_bf16.h>

namespace ninfer::models::deepseek_v41::kernels::detail {

__device__ __forceinline__ int swizzle(int row, int col) {
    return (((col >> 3) ^ (row & 7)) << 3) | (col & 7);
}

__device__ __forceinline__ unsigned swizzle_addr(unsigned base, unsigned column, unsigned matrix,
                                                 unsigned row_bits) {
    return base + ((column | matrix) ^ row_bits);
}

// Every thread in the CTA calls this. `src_stride` is in elements; a null src zeros the tile.
template <int D>
__device__ void stage_swizzled(__nv_bfloat16* tile, int rows, const __nv_bfloat16* src,
                               long long src_stride, int valid_rows, int tid, int threads) {
    constexpr int kVec = 8;
    const int vecs     = rows * (D / kVec);
    for (int i = tid; i < vecs; i += threads) {
        const int row = i / (D / kVec);
        const int d   = (i - row * (D / kVec)) * kVec;
        __nv_bfloat16* dst = tile + row * D + swizzle(row, d);
        if (src != nullptr && row < valid_rows) {
            ninfer::ops::cp_async<16, ninfer::ops::Cache::cg>(
                dst, src + static_cast<long long>(row) * src_stride + d);
        } else {
            ninfer::ops::store_vec(dst, make_int4(0, 0, 0, 0));
        }
    }
    ninfer::ops::cp_commit();
    ninfer::ops::cp_wait<0>();
    __syncthreads();
}

// Gather `rows` sources into a swizzled tile. Null sources are zero-filled.
// Copies are committed by the caller (`cp_commit` / `cp_wait`); every thread participates.
template <int D>
__device__ void gather_async(__nv_bfloat16* tile, int rows, const __nv_bfloat16* const* srcs,
                             int tid, int threads) {
    constexpr int kVec = 8;
    const int vecs     = rows * (D / kVec);
    for (int i = tid; i < vecs; i += threads) {
        const int row          = i / (D / kVec);
        const int d            = (i - row * (D / kVec)) * kVec;
        __nv_bfloat16* dst     = tile + row * D + swizzle(row, d);
        const __nv_bfloat16* src = srcs[row];
        if (src != nullptr) {
            ninfer::ops::cp_async<16, ninfer::ops::Cache::cg>(dst, src + d);
        } else {
            ninfer::ops::store_vec(dst, make_int4(0, 0, 0, 0));
        }
    }
}

// Stage columns: srcs[col][d0, d0+N) becomes swizzled tile rows. `scratch` holds cols*N.
// Every thread participates. Ends with a block barrier.
template <int N>
__device__ void stage_columns(__nv_bfloat16* tile, __nv_bfloat16* scratch, int cols,
                              const __nv_bfloat16* const* srcs, int d0, int tid, int threads) {
    constexpr int kVec = 8;
    const int vecs     = cols * (N / kVec);
    for (int i = tid; i < vecs; i += threads) {
        const int col            = i / (N / kVec);
        const int d              = (i - col * (N / kVec)) * kVec;
        __nv_bfloat16* dst       = scratch + col * N + d;
        const __nv_bfloat16* src = srcs[col];
        if (src != nullptr) {
            ninfer::ops::cp_async<16, ninfer::ops::Cache::cg>(dst, src + d0 + d);
        } else {
            ninfer::ops::store_vec(dst, make_int4(0, 0, 0, 0));
        }
    }
    ninfer::ops::cp_commit();
    ninfer::ops::cp_wait<0>();
    __syncthreads();
    for (int i = tid; i < N * cols; i += threads) {
        const int col = i / N;
        const int row = i - col * N;
        tile[row * N + swizzle(row, col)] = scratch[i];
    }
    __syncthreads();
}

// One gathered row. All threads cooperate. `src` null zeros the row.
template <int D>
__device__ void stage_gathered_row(__nv_bfloat16* tile, int row, const __nv_bfloat16* src,
                                   int tid, int threads) {
    for (int d = tid * 8; d < D; d += threads * 8) {
        __nv_bfloat16* dst = tile + row * D + swizzle(row, d);
        if (src != nullptr) {
            ninfer::ops::store_vec(dst, ninfer::ops::load_vec<int4>(src + d));
        } else {
            ninfer::ops::store_vec(dst, make_int4(0, 0, 0, 0));
        }
    }
}

// Warp `warp` owns A rows [warp * 16, warp * 16 + 16). acc is zeroed by the caller.
template <int D, int NTiles>
__device__ void mma_a_bt(const __nv_bfloat16* a, const __nv_bfloat16* b, int warp, int lane,
                         float acc[NTiles][4]) {
    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_row    = a_rin + ((a_mat & 1) << 3);
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 3;
    const int row_base = warp * 16;
    const unsigned a_base =
        ninfer::ops::smem_addr(a + (row_base + a_row) * D);
    const unsigned a_as = static_cast<unsigned>((a_mat >> 1) << 4);
    const unsigned a_r  = static_cast<unsigned>(a_rin << 4);
    const unsigned b_base = ninfer::ops::smem_addr(b + b_rin * D) +
                            static_cast<unsigned>(lane >> 4) * (8u * D * 2u);
    const unsigned b_as = static_cast<unsigned>((b_koff >> 3) << 4);
    const unsigned b_r  = static_cast<unsigned>(b_rin << 4);

#pragma unroll
    for (int step = 0; step < D / 16; ++step) {
        const unsigned ck = static_cast<unsigned>(step << 5);
        unsigned ar0, ar1, ar2, ar3;
        ninfer::ops::ldmatrix_x4(ar0, ar1, ar2, ar3, swizzle_addr(a_base, ck, a_as, a_r));
#pragma unroll
        for (int nt = 0; nt < NTiles; nt += 2) {
            unsigned br0, br1, br2, br3;
            const unsigned bt = b_base + static_cast<unsigned>(nt) * (8u * D * 2u);
            ninfer::ops::ldmatrix_x4(br0, br1, br2, br3, swizzle_addr(bt, ck, b_as, b_r));
            ninfer::ops::mma_bf16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], ar0, ar1, ar2,
                                  ar3, br0, br1);
            ninfer::ops::mma_bf16(acc[nt + 1][0], acc[nt + 1][1], acc[nt + 1][2], acc[nt + 1][3],
                                  ar0, ar1, ar2, ar3, br2, br3);
        }
    }
}

__device__ __forceinline__ void fragment_rows(int warp, int lane, int& row0, int& row1, int& col_pair) {
    row0     = warp * 16 + (lane >> 2);
    row1     = row0 + 8;
    col_pair = 2 * (lane & 3);
}

} // namespace ninfer::models::deepseek_v41::kernels::detail
