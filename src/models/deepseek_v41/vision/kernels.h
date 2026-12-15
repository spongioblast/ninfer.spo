#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::models::deepseek_v41::vision::gpu {

void linear(cublasHandle_t handle, const void* x, const void* weight, const void* bias, void* y,
            int rows, int k, int n, cudaStream_t stream);

void rope_table(float* cos, float* sin, int n_h, int n_w, int head_dim, float theta,
                cudaStream_t stream);

// qkv is bf16 [tokens, 3, dim] (q, then k, then v) and is rotated in place. attn is bf16
// [tokens, dim]. cos/sin are the rope tables from rope_table, length tokens * (head_dim / 2).
void flash_attend(void* qkv, void* attn, const float* cos, const float* sin, int tokens, int dim,
                  int heads, cudaStream_t stream);

void residual(void* x, const void* delta, int n, cudaStream_t stream);

void silu_mul(const void* gate_up, void* mid, int rows, int inter, cudaStream_t stream);

void gelu(void* x, int n, cudaStream_t stream);

void unfold(const void* x, void* y, int n_h, int n_w, int dim, int ratio, cudaStream_t stream);

void write_span(void* span, const std::int32_t* types, int n_tokens, const void* embeds,
                const void* image_start, const void* image_end, const void* image_newline, int dim,
                cudaStream_t stream);

void fill_unit(void* data, std::size_t n, unsigned seed, cudaStream_t stream);

} // namespace ninfer::models::deepseek_v41::vision::gpu
