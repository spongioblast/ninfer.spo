#include "ops/launcher/read_through.h"

#include "core/device.h"
#include "ops/kernel/read_through.cuh"

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::detail {

void read_through_launch(const void* data, std::size_t bytes, std::uint32_t* sink,
                         cudaStream_t stream) {
    constexpr int block = 256;
    const auto packs    = static_cast<std::int64_t>(bytes / 16);
    int device = 0;
    int sms    = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    const int grid = static_cast<int>(std::clamp<std::int64_t>(
        (packs + block - 1) / block, 1, static_cast<std::int64_t>(sms) * 8));
    read_through_kernel<block>
        <<<grid, block, 0, stream>>>(static_cast<const uint4*>(data), packs, sink);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
