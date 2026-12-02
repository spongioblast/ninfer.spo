#pragma once

// Implements: include/ninfer/ops/read_through.h
// Match: 16-byte aligned device memory, a multiple of 16 bytes. Each block folds its share
// with 128-bit loads that bypass L1 and leaves one atomic on the sink.

#include <cstdint>

namespace ninfer::ops {

template <int Block>
__global__ void read_through_kernel(const uint4* __restrict__ data, std::int64_t packs,
                                    std::uint32_t* __restrict__ sink) {
    std::uint32_t fold = 0;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * Block;
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * Block + threadIdx.x; i < packs;
         i += stride) {
        const uint4 v = __ldcs(data + i);
        fold ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        fold ^= __shfl_xor_sync(0xffffffffu, fold, offset);
    }
    __shared__ std::uint32_t warps[Block / 32];
    if ((threadIdx.x & 31) == 0) { warps[threadIdx.x >> 5] = fold; }
    __syncthreads();
    if (threadIdx.x == 0) {
        std::uint32_t block_fold = 0;
        for (int w = 0; w < Block / 32; ++w) { block_fold ^= warps[w]; }
        atomicXor(sink, block_fold);
    }
}

} // namespace ninfer::ops
