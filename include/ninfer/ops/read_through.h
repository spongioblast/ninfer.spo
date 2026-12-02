#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

/**
 * Reads `bytes` of device memory from `data` and folds them into `*sink`:
 *
 *   *sink ^= w[0] ^ w[1] ^ ... ^ w[bytes/4 - 1], with w the 32-bit words of data.
 *
 * `data` must be 16-byte aligned and `bytes` a multiple of 16; `sink` is one device uint32.
 * The Op exists for its memory traffic (it keeps a device's clocks up between requests); the
 * fold makes the reads observable. It writes only `*sink` and uses no workspace.
 */
void read_through(const void* data, std::size_t bytes, std::uint32_t* sink, cudaStream_t stream);

} // namespace ninfer::ops
