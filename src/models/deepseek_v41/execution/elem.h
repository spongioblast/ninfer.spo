#pragma once

#include "models/deepseek_v41/load/weights.h"
#include "ops/linear/mx/mx_ops.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::models::deepseek_v41::exec {

void quantize_bf16(const void* x, int m, int k, std::uint8_t* q, std::uint8_t* s, cudaStream_t stream);

// groups == 1 is a plain matrix. Grouped wo_a passes o_groups; each group owns rows/groups outputs
// and `cols` inputs. The activation row is groups * cols elements.
void linear_mxfp8(const void* x, int m, const MxView& weight, int groups, void* out,
                  ninfer::ops::mx::OutDType dtype, void* workspace, cudaStream_t stream);

void linear_mxfp4(const void* x, int m, const std::uint8_t* codes, const std::uint8_t* scales, int rows,
                  int cols, void* out, ninfer::ops::mx::OutDType dtype, void* workspace,
                  cudaStream_t stream);

// BF16 weight [rows, cols], BF16 x [m, cols], FP32 accumulation. fp32_out keeps the FP32 value.
void linear_bf16(const void* x, int m, const void* weight, int rows, int cols, void* out, bool fp32_out,
                 cudaStream_t stream);

// Shared expert. Uses mxfp8_shared_expert_ffn when the shape is the real 5120/2304 expert,
// otherwise the same math composed from mxfp8_linear. y is accumulated into.
void shared_expert(const void* x, int m, const MxView& w1, const MxView& w3, const MxView& w2,
                   float swiglu_limit, float* y, void* workspace, cudaStream_t stream);

void swiglu_route(const void* gate, const void* up, const float* route, float limit, void* h, int n,
                  int inter, cudaStream_t stream);

void accumulate_bf16(const void* src, float* y, int count, cudaStream_t stream);

void expand_pairs(const std::int32_t* ids, const float* weights, std::int32_t* pair_token,
                  std::int32_t* pair_slot, float* pair_route, int n, int k, cudaStream_t stream);

void route_for_expert(const std::int32_t* ids, const float* weights, int expert, float* route, int n,
                      int k, cudaStream_t stream);

void scatter_hidden(const void* src, void* dst, int n, int start, int slot, int targets, int dim,
                    cudaStream_t stream);

void add_logits(float* dst, const float* bias, int vocab, cudaStream_t stream);

void argmax_row(const float* logits, int vocab, std::int32_t* id, cudaStream_t stream);

void promote_bf16(const void* src, float* dst, int count, cudaStream_t stream);

[[nodiscard]] std::size_t mx_workspace_bytes(int m, int k, int n, int groups);
[[nodiscard]] std::size_t shared_workspace_bytes(int m, int hidden, int inter);

} // namespace ninfer::models::deepseek_v41::exec
