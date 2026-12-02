#include "ninfer/ops/read_through.h"

#include "ops/launcher/read_through.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {

void read_through(const void* data, std::size_t bytes, std::uint32_t* sink, cudaStream_t stream) {
    if (sink == nullptr) { throw std::invalid_argument("read_through: sink must be non-null"); }
    if (bytes == 0) { return; }
    if (data == nullptr) { throw std::invalid_argument("read_through: data must be non-null"); }
    if ((reinterpret_cast<std::uintptr_t>(data) & 15u) != 0 || (bytes & 15u) != 0) {
        throw std::invalid_argument("read_through: data and bytes must be 16-byte aligned");
    }
    detail::read_through_launch(data, bytes, sink, stream);
}

} // namespace ninfer::ops
