#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::mx {

enum class OutDType { BF16, FP32 };

// MXFP4 expert slab: codes, then UE8M0 scales at the next 4 KiB boundary.
// w1/w3 [2304,5120] and w2 [5120,2304] are both exactly this size.
inline constexpr int kMxfp4ScaleBytes    = 5898240;
inline constexpr int kMxfp4SlabBytes     = 6266880;
inline constexpr int kExpertHidden       = 5120;
inline constexpr int kExpertIntermediate = 2304;

// x is BF16 with row stride ldx (elements). q is packed [m,k], s is packed [m,k/32].
// K must be a multiple of 32. ldx must keep each row 16-byte aligned.
void act_quant_e4m3(const void* x_bf16, std::int64_t ldx, int m, int k, std::uint8_t* q_e4m3,
                    std::uint8_t* s_ue8m0, cudaStream_t stream);

// Grouped: for g in [0, groups), out[:, g*n:(g+1)*n] = q[:, g*k:(g+1)*k] x W[g]^T.
// q row stride is groups*k elements; s row stride is groups*(k/32).
// w_codes is [groups*n, k] E4M3, w_scales is [groups*n/32, k/32] UE8M0.
// N per group is a multiple of 32. M < 32 is a tensor-core GEMV (16 weight rows
// by up to 8 tokens). M >= 32 is a tiled tensor-core GEMM.
// workspace may be null (one K slice, direct store). The decode path passes
// mx_decode_workspace(). That buffer holds K-split fp32 partials and one counter
// per tile. The launch zeros the counters, including on a dirty scratch buffer.
// The linear workspace queries stay 0.
void mxfp8_linear(const std::uint8_t* q, const std::uint8_t* s, int m, int k,
                  const std::uint8_t* w_codes, const std::uint8_t* w_scales, int n_per_group,
                  int groups, void* out, std::int64_t ldo, OutDType out_dtype, void* workspace,
                  cudaStream_t stream);

// w_codes is [n, k/2] (low nibble is element 2i). w_scales is [n, k/32] UE8M0.
void mxfp4_linear(const std::uint8_t* q, const std::uint8_t* s, int m, int k,
                  const std::uint8_t* w_codes, const std::uint8_t* w_scales, int n, void* out,
                  std::int64_t ldo, OutDType out_dtype, void* workspace, cudaStream_t stream);

[[nodiscard]] std::size_t mxfp8_linear_workspace(int m, int k, int n_per_group, int groups);
[[nodiscard]] std::size_t mxfp4_linear_workspace(int m, int k, int n);

// K-split buffer for M < 32. Zero before the first call. Zero when M >= 32 or K
// is too short to split (fewer than 8 scale blocks).
[[nodiscard]] std::size_t mx_decode_workspace(int m, int k, int n, int groups);

// Streaming read of `bytes` (multiple of 16). Adds a fingerprint into *sink so the
// loads stay live. Used to measure DRAM read bandwidth on the same buffer.
void mx_stream_read(const void* src, std::size_t bytes, unsigned* sink, cudaStream_t stream);

// Routed experts. Each slab pointer is the expert base (codes, scales at +kMxfp4ScaleBytes).
// y is FP32 [tokens, 5120] and is accumulated into (not zeroed).
// Slots touched by several pairs (up to 8) read that slot's weights once.
void mxfp4_moe_ffn(const void* x_bf16, int tokens, const std::int32_t* pair_token,
                   const std::int32_t* pair_slot, const float* pair_route, int pairs,
                   const std::uint8_t* const* w1_slab, const std::uint8_t* const* w3_slab,
                   const std::uint8_t* const* w2_slab, int slots, float* y, void* workspace,
                   cudaStream_t stream);

[[nodiscard]] std::size_t mxfp4_moe_ffn_workspace(int tokens, int pairs, int slots);

// Shared expert: same Expert math with MXFP8 block scales and route weight 1.
// Equivalent composition: act_quant(x), mxfp8_linear(w1), mxfp8_linear(w3),
// BF16-round then clamp/silu, act_quant(h), mxfp8_linear(w2), FP32 accumulate.
void mxfp8_shared_expert_ffn(const void* x_bf16, int tokens, const std::uint8_t* w1_codes,
                             const std::uint8_t* w1_scales, const std::uint8_t* w3_codes,
                             const std::uint8_t* w3_scales, const std::uint8_t* w2_codes,
                             const std::uint8_t* w2_scales, float* y, void* workspace,
                             cudaStream_t stream);

[[nodiscard]] std::size_t mxfp8_shared_expert_ffn_workspace(int tokens);

} // namespace ninfer::ops::mx
