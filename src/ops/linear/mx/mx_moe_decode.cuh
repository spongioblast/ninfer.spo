#pragma once

#include "ops/linear/mx/mx_ops.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::mx {

// Decode MoE (tokens <= 8) and the optional fused shared expert.
// Two compute launches on one stream: gate+up+SwiGLU, then down+fp32 atomicAdd.
// hidden and inter must be multiples of 256; other shapes throw so the caller
// can use mxfp4_linear / mxfp8_linear. Weight bytes are device memory. A slot
// address stays fixed for the life of the model; only the expert bytes behind
// it change. See moe_decode_register_slot.
struct MoeDecodeArgs {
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
    const std::uint8_t* shared_w1  = nullptr;
    const std::uint8_t* shared_s1  = nullptr;
    const std::uint8_t* shared_w3  = nullptr;
    const std::uint8_t* shared_s3  = nullptr;
    const std::uint8_t* shared_w2  = nullptr;
    const std::uint8_t* shared_s2  = nullptr;
    int shared_rows                = 0;
    float* y                       = nullptr;
    void* workspace                = nullptr;
    cudaStream_t stream            = nullptr;
    // Both must be multiples of 256 (fp4 row bytes are a 128 B swizzle). Other
    // shapes are rejected so the caller can use mxfp4_linear / mxfp8_linear.
    int hidden = kExpertHidden;
    int inter  = kExpertIntermediate;
};

[[nodiscard]] std::size_t moe_decode_workspace(int pairs, int slots, int shared_rows);

void launch_moe_decode(const MoeDecodeArgs& args);

// true (the default) sizes activation rows and pipeline stages so two blocks can
// share an SM when that fits. false keeps 8 activation rows and 4 stages.
void set_moe_decode_bulk_tight(bool tight) noexcept;

// Resident blocks per SM for the smem launch_moe_decode would pick for `tokens`
// (pairs >= tokens, no shared rows above that). `up` selects moe_bulk<0>.
int moe_decode_bulk_blocks_per_sm(int k, int tokens, bool up);

// Bind one GPU-resident MXFP4 expert. w1/w3/w2 are slab bases (scales at +kMxfp4ScaleBytes).
// Returns a slot id, or -1 when the table is full (256). The id is the pair_slot index.
// Encodes one TMA descriptor per matrix into device memory and keeps it while the process
// lives; the bytes behind the pointer may change, the address may not. Pass the same
// pointers in the launch's w1/w3/w2 tables, or pass null tables to use this registry.
// A launch that passes tables directly encodes on first sight, so warm up every table
// before graph capture. Calling this does not copy weights. Cold experts stay on the CPU.
// Reset drops the ids; it does not free the descriptor cache.
inline constexpr int kMoeDecodeMaxSlots = 512;

int moe_decode_register_slot(const std::uint8_t* w1, const std::uint8_t* w3,
                             const std::uint8_t* w2);

// The one shared expert (MXFP8 codes and scales, separate allocations). Used when a launch
// leaves shared_w1 null. Addresses stay fixed; the scheduler may rewrite the bytes.
void moe_decode_register_shared(const std::uint8_t* w1, const std::uint8_t* s1,
                                const std::uint8_t* w3, const std::uint8_t* s3,
                                const std::uint8_t* w2, const std::uint8_t* s2);

void moe_decode_reset_slots();

} // namespace ninfer::ops::mx
