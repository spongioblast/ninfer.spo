#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::mx {

// Grouped prefill MoE for tokens > 8. Slot tables are arbitrary device slab
// pointers (one allocation per slot, not an index into one array). y is fp32
// and is not zeroed. Each token's routes are added in increasing pair-index
// order, with no atomic on y. Down products are rounded to bf16 before that add.
struct MoePrefillArgs {
    const void* x_bf16             = nullptr;
    int tokens                     = 0;
    const std::int32_t* pair_token = nullptr;
    const std::int32_t* pair_slot  = nullptr;
    const float* pair_route        = nullptr;
    int pairs                      = 0;
    const std::uint8_t* const* w1  = nullptr;
    const std::uint8_t* const* w3  = nullptr;
    const std::uint8_t* const* w2  = nullptr;
    int slots                      = 0;
    float* y                       = nullptr;
    void* workspace                = nullptr;
    cudaStream_t stream            = nullptr;
};

[[nodiscard]] std::size_t moe_prefill_workspace(int tokens, int pairs, int slots);

void launch_moe_prefill(const MoePrefillArgs& args);

} // namespace ninfer::ops::mx
