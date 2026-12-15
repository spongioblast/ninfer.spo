#pragma once

// Device side of the hybrid expert split: the mapped-memory handshake with the CPU
// worker and the small routing kernels. Included through hybrid_impl.cuh by hybrid.cu,
// hybrid_prefill.cu, and hybrid_lift.cu, so every kernel is static.

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::models::deepseek_v41::hybrid_detail {

constexpr int kPairs = 64;

struct Hand {
    std::uint32_t seq;
    std::uint32_t done;
    int n_cold;
    int hidden;
    int tokens;
    int layer;
    int expert[kPairs];
    int token[kPairs];
    float route[kPairs];
};

static __global__ void publish_cold(Hand* hand, std::uint16_t* x_out, float* y_out, const std::uint8_t* hot,
                                    const std::int32_t* ids, const float* route, const void* x, int n, int k,
                                    int layer, int stride, int hidden, std::uint32_t epoch) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        int cold = 0;
        for (int i = 0; i < n * k; ++i) {
            const int expert = ids[i];
            const bool on_gpu = expert >= 0 && expert < stride && hot[layer * stride + expert] != 0;
            if (on_gpu || cold >= kPairs) { continue; }
            hand->expert[cold] = expert;
            hand->token[cold]  = i / k;
            hand->route[cold]  = route[i];
            ++cold;
        }
        hand->n_cold = cold;
        hand->hidden = hidden;
        hand->tokens = n;
        hand->layer  = layer;
    }
    __syncthreads();
    const auto* src = static_cast<const __nv_bfloat16*>(x);
    const int total = n * hidden;
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < total; i += blockDim.x * gridDim.x) {
        x_out[i] = static_cast<std::uint16_t>(__bfloat16_as_ushort(src[i]));
        y_out[i] = 0.f;
    }
    // Every thread flushes its own stores, then the block meets, then one thread publishes seq.
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0 && blockIdx.x == 0) { hand->seq = epoch; }
}

static __global__ void wait_done(volatile std::uint32_t* done, std::uint32_t epoch) {
    if (threadIdx.x == 0) {
        while (*done < epoch) { __nanosleep(200); }
        __threadfence_system();
    }
}

static __global__ void add_rows(const float* extra, float* y, int count) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < count) { y[i] += extra[i]; }
}

static __global__ void map_hot_routed(const std::int32_t* ids, const float* weight, int n, int k,
                                      const int* expert_to_slot, int stride, std::int32_t* token,
                                      std::int32_t* slot, float* route) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= n * k) { return; }
    const int expert = ids[idx];
    const int which  = (expert >= 0 && expert < stride) ? expert_to_slot[expert] : -1;
    token[idx] = idx / k;
    slot[idx]  = which;
    route[idx] = which >= 0 ? weight[idx] : 0.f;
}

// Routed hot experts only, in pair order. pair_slot is the index in this layer's hot list.
// One block; blockDim.x is a multiple of 32.
static __global__ void pack_hot_routed(const std::int32_t* ids, const float* weight, int n, int k,
                                       const int* expert_to_slot, int stride, std::int32_t* token,
                                       std::int32_t* slot, float* route, int* count) {
    __shared__ int warp_sum[32];
    __shared__ int base;
    const int lane  = static_cast<int>(threadIdx.x & 31u);
    const int warp  = static_cast<int>(threadIdx.x >> 5);
    const int warps = static_cast<int>(blockDim.x >> 5);
    if (threadIdx.x == 0) { base = 0; }
    __syncthreads();
    const int total = n * k;
    for (int start = 0; start < total; start += static_cast<int>(blockDim.x)) {
        const int i = start + static_cast<int>(threadIdx.x);
        int which   = -1;
        if (i < total) {
            const int expert = ids[i];
            which            = (expert >= 0 && expert < stride) ? expert_to_slot[expert] : -1;
        }
        const unsigned mask = __ballot_sync(0xffffffffu, which >= 0);
        if (lane == 0) { warp_sum[warp] = __popc(mask); }
        __syncthreads();
        if (which >= 0) {
            int out = base + __popc(mask & ((1u << lane) - 1u));
            for (int w = 0; w < warp; ++w) { out += warp_sum[w]; }
            token[out] = i / k;
            slot[out]  = which;
            route[out] = weight[i];
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int w = 0; w < warps; ++w) { base += warp_sum[w]; }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) { *count = base; }
}

static __global__ void count_ids(const std::int32_t* ids, int n, int k, int layer, int stride, int* hist) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n * k) {
        const int expert = ids[i];
        if (expert >= 0 && expert < stride) { atomicAdd(hist + layer * stride + expert, 1); }
    }
}

} // namespace ninfer::models::deepseek_v41::hybrid_detail
