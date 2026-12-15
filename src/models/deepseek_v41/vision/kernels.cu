#include "models/deepseek_v41/vision/kernels.h"

#include "core/device.h"

#include <cuda_bf16.h>

#include <stdexcept>
#include <string>

namespace ninfer::models::deepseek_v41::vision::gpu {
namespace {

void check_cublas(cublasStatus_t status, const char* what) {
    if (status == CUBLAS_STATUS_SUCCESS) { return; }
    throw std::runtime_error(std::string(what) + " failed: " + std::to_string(static_cast<int>(status)));
}

__device__ float ld(const __nv_bfloat16* p) { return __bfloat162float(*p); }
__device__ __nv_bfloat16 st(float v) { return __float2bfloat16(v); }

__global__ void bias_kernel(__nv_bfloat16* y, const __nv_bfloat16* bias, int rows, int n) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= rows * n) { return; }
    const int col = idx - (idx / n) * n;
    y[idx]         = st(ld(y + idx) + ld(bias + col));
}

__global__ void rope_freqs(float* cos_out, float* sin_out, int n_h, int n_w, int rope, float theta) {
    const int token = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int count = n_h * n_w;
    if (token >= count) { return; }
    const int h    = token / n_w;
    const int w    = token - h * n_w;
    const int half = rope / 2;
    float* cos     = cos_out + static_cast<long long>(token) * rope;
    float* sin     = sin_out + static_cast<long long>(token) * rope;
    for (int i = 0; i < half; ++i) {
        const float power = static_cast<float>(i * 2) / static_cast<float>(rope);
        const float inv   = 1.0f / powf(theta, power);
        const float fh    = static_cast<float>(h) * inv;
        const float fw    = static_cast<float>(w) * inv;
        cos[i]            = cosf(fh);
        sin[i]            = sinf(fh);
        cos[half + i]     = cosf(fw);
        sin[half + i]     = sinf(fw);
    }
}

__global__ void residual_kernel(__nv_bfloat16* x, const __nv_bfloat16* delta, int n) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) { x[i] = st(ld(x + i) + ld(delta + i)); }
}

__global__ void silu_kernel(const __nv_bfloat16* gate_up, __nv_bfloat16* mid, int inter) {
    const int row = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(threadIdx.x + blockIdx.y * blockDim.x);
    if (col >= inter) { return; }
    const float g = ld(gate_up + static_cast<long long>(row) * (inter * 2) + col);
    const float u = ld(gate_up + static_cast<long long>(row) * (inter * 2) + inter + col);
    float sig;
    if (g >= 0.0f) {
        const float e = expf(-g);
        sig           = 1.0f / (1.0f + e);
    } else {
        const float e = expf(g);
        sig           = e / (1.0f + e);
    }
    mid[static_cast<long long>(row) * inter + col] = st(g * sig * u);
}

__global__ void gelu_kernel(__nv_bfloat16* x, int n) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) { return; }
    const float v     = ld(x + i);
    constexpr float k = 0.7071067811865476f;
    x[i]              = st(0.5f * v * (1.0f + erff(v * k)));
}

__global__ void unfold_kernel(const __nv_bfloat16* x, __nv_bfloat16* y, int n_h, int n_w, int dim,
                              int ratio, int out_w, int in_dim) {
    const int window = static_cast<int>(blockIdx.x);
    const int elem   = static_cast<int>(blockIdx.y * blockDim.x + threadIdx.x);
    if (elem >= in_dim) { return; }
    const int kw = elem % ratio;
    const int kh = (elem / ratio) % ratio;
    const int c  = elem / (ratio * ratio);
    const int y0 = (window / out_w) * ratio + kh;
    const int x0 = (window - (window / out_w) * out_w) * ratio + kw;
    float value  = 0.0f;
    if (y0 < n_h && x0 < n_w) {
        value = ld(x + (static_cast<long long>(y0) * n_w + x0) * dim + c);
    }
    y[static_cast<long long>(window) * in_dim + elem] = st(value);
}

__global__ void span_kernel(__nv_bfloat16* span, const int* types, int n, const __nv_bfloat16* embeds,
                            const __nv_bfloat16* image_start, const __nv_bfloat16* image_end,
                            const __nv_bfloat16* image_newline, int dim) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n) { return; }
    const int kind = types[row];
    int image      = 0;
    for (int i = 0; i < row; ++i) {
        if (types[i] == 1) { ++image; }
    }
    const __nv_bfloat16* src = nullptr;
    if (kind == 0) {
        src = image_start;
    } else if (kind == 3) {
        src = image_end;
    } else if (kind == 2) {
        src = image_newline;
    } else if (kind == 1) {
        src = embeds + static_cast<long long>(image) * dim;
    } else {
        return;
    }
    for (int d = static_cast<int>(threadIdx.x); d < dim; d += static_cast<int>(blockDim.x)) {
        span[static_cast<long long>(row) * dim + d] = src[d];
    }
}

__global__ void fill_kernel(unsigned short* data, std::size_t n, unsigned seed) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) { return; }
    const unsigned mix = seed * 0x9E3779B9u ^ static_cast<unsigned>(i) * 0x85EBCA6Bu;
    data[i]            = static_cast<unsigned short>((120u << 7) | (mix & 0x7fu));
}

// Stream and tensor-op math mode are set once per encode, not per GEMM.
void gemm_bf16(cublasHandle_t handle, const void* x, const void* weight, void* y, int rows, int k,
               int n) {
    const float alpha = 1.0f;
    const float beta  = 0.0f;
    check_cublas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, k, &alpha, weight,
                              CUDA_R_16BF, k, x, CUDA_R_16BF, k, &beta, y, CUDA_R_16BF, n,
                              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                 "vision bf16 gemm");
}

} // namespace

void linear(cublasHandle_t handle, const void* x, const void* weight, const void* bias, void* y,
            int rows, int k, int n, cudaStream_t stream) {
    gemm_bf16(handle, x, weight, y, rows, k, n);
    if (bias == nullptr) { return; }
    const int threads = 256;
    const int blocks  = (rows * n + threads - 1) / threads;
    bias_kernel<<<blocks, threads, 0, stream>>>(static_cast<__nv_bfloat16*>(y),
                                                static_cast<const __nv_bfloat16*>(bias), rows, n);
    CUDA_CHECK(cudaGetLastError());
}

void rope_table(float* cos, float* sin, int n_h, int n_w, int head_dim, float theta,
                cudaStream_t stream) {
    const int rope  = head_dim / 2;
    const int count = n_h * n_w;
    const int threads = 128;
    const int blocks  = (count + threads - 1) / threads;
    rope_freqs<<<blocks, threads, 0, stream>>>(cos, sin, n_h, n_w, rope, theta);
    CUDA_CHECK(cudaGetLastError());
}

void residual(void* x, const void* delta, int n, cudaStream_t stream) {
    const int threads = 256;
    residual_kernel<<<(n + threads - 1) / threads, threads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(delta), n);
    CUDA_CHECK(cudaGetLastError());
}

void silu_mul(const void* gate_up, void* mid, int rows, int inter, cudaStream_t stream) {
    const int threads = 128;
    const int blocks  = (inter + threads - 1) / threads;
    silu_kernel<<<dim3(rows, blocks), threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(gate_up), static_cast<__nv_bfloat16*>(mid), inter);
    CUDA_CHECK(cudaGetLastError());
}

void gelu(void* x, int n, cudaStream_t stream) {
    const int threads = 256;
    gelu_kernel<<<(n + threads - 1) / threads, threads, 0, stream>>>(static_cast<__nv_bfloat16*>(x), n);
    CUDA_CHECK(cudaGetLastError());
}

void unfold(const void* x, void* y, int n_h, int n_w, int dim, int ratio, cudaStream_t stream) {
    const int pad_h  = (ratio - n_h % ratio) % ratio;
    const int pad_w  = (ratio - n_w % ratio) % ratio;
    const int out_h  = (n_h + pad_h) / ratio;
    const int out_w  = (n_w + pad_w) / ratio;
    const int in_dim = dim * ratio * ratio;
    const int threads = 128;
    const int blocks  = (in_dim + threads - 1) / threads;
    unfold_kernel<<<dim3(out_h * out_w, blocks), threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<__nv_bfloat16*>(y), n_h, n_w, dim, ratio,
        out_w, in_dim);
    CUDA_CHECK(cudaGetLastError());
}

void write_span(void* span, const std::int32_t* types, int n_tokens, const void* embeds,
                const void* image_start, const void* image_end, const void* image_newline, int dim,
                cudaStream_t stream) {
    const int threads = 128;
    span_kernel<<<n_tokens, threads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(span), types, n_tokens, static_cast<const __nv_bfloat16*>(embeds),
        static_cast<const __nv_bfloat16*>(image_start), static_cast<const __nv_bfloat16*>(image_end),
        static_cast<const __nv_bfloat16*>(image_newline), dim);
    CUDA_CHECK(cudaGetLastError());
}

void fill_unit(void* data, std::size_t n, unsigned seed, cudaStream_t stream) {
    const int threads = 256;
    const int blocks  = static_cast<int>((n + threads - 1) / threads);
    fill_kernel<<<blocks, threads, 0, stream>>>(static_cast<unsigned short*>(data), n, seed);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::models::deepseek_v41::vision::gpu
