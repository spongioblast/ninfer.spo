#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

void read_through_launch(const void* data, std::size_t bytes, std::uint32_t* sink,
                         cudaStream_t stream);

} // namespace ninfer::ops::detail
