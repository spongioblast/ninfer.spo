#include "ops/linear/mx/mx_moe_decode.cuh"
#include "ops/linear/mx/mx_moe_prefill.cuh"
#include "ops/linear/mx/mx_ops.h"

#include "core/device.h"
#include "ops/common/math.cuh"
#include "ops/linear/mx/mx_codec.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace ninfer::ops::mx {
namespace {

constexpr int kGroup       = 32;
constexpr int kColsPerWarp = 32 / kGroup;
constexpr int kThreads     = 128;

std::size_t align256(std::size_t value) { return (value + 255u) & ~std::size_t{255}; }

struct SharedLayout {
    std::size_t bytes = 0;
    std::size_t q = 0, s = 0, gate = 0, up = 0, h = 0, qh = 0, sh = 0, outb = 0;
    std::size_t order = 0, route = 0, offsets = 0, ptrs = 0;
};

SharedLayout shared_layout(int tokens) {
    SharedLayout layout;
    std::size_t cursor = 0;
    auto place         = [&](std::size_t bytes, std::size_t& dest) {
        dest   = cursor;
        cursor = align256(cursor + bytes);
    };
    const std::size_t rows = static_cast<std::size_t>(std::max(tokens, 0));
    place(rows * kExpertHidden, layout.q);
    place(rows * (kExpertHidden / 32), layout.s);
    place(rows * kExpertIntermediate * sizeof(__nv_bfloat16), layout.gate);
    place(rows * kExpertIntermediate * sizeof(__nv_bfloat16), layout.up);
    place(rows * kExpertIntermediate * sizeof(__nv_bfloat16), layout.h);
    place(rows * kExpertIntermediate, layout.qh);
    place(rows * (kExpertIntermediate / 32), layout.sh);
    place(rows * kExpertHidden * sizeof(__nv_bfloat16), layout.outb);
    place(rows * sizeof(int), layout.order);
    place(rows * sizeof(float), layout.route);
    place(2 * sizeof(int), layout.offsets);
    place(6 * sizeof(const std::uint8_t*), layout.ptrs);
    layout.bytes = cursor;
    return layout;
}

__global__ void fill_identity_kernel(int* order, float* route, int* offsets, int rows) {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < rows) {
        order[index] = index;
        route[index] = 1.f;
    }
    if (index == 0) {
        offsets[0] = 0;
        offsets[1] = rows;
    }
}

__global__ void silu_kernel(const __nv_bfloat16* __restrict__ gate,
                            const __nv_bfloat16* __restrict__ up, int count,
                            __nv_bfloat16* __restrict__ h) {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index >= count) return;
    float g  = __bfloat162float(gate[index]);
    float u  = __bfloat162float(up[index]);
    u        = fminf(fmaxf(u, -10.f), 10.f);
    g        = fminf(g, 10.f);
    h[index] = __float2bfloat16(ninfer::ops::silu(g) * u);
}

__global__ void accumulate_bf16_kernel(const __nv_bfloat16* __restrict__ value, int count,
                                       float* __restrict__ y) {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < count) y[index] += __bfloat162float(value[index]);
}

template <bool Fp4>
struct WeightK32 {
    uint4 lo;
    uint4 hi;
    float scale;
};

template <bool Fp4>
__device__ __forceinline__ WeightK32<Fp4>
load_weight_k32(const std::uint8_t* codes, const std::uint8_t* scales, int col, int k, int kb) {
    const int kb_count = k >> 5;
    WeightK32<Fp4> weight;
    if constexpr (Fp4) {
        weight.lo    = ld_cs_v4(codes + (static_cast<std::int64_t>(col) * (k >> 1) + kb * 16));
        weight.hi    = make_uint4(0, 0, 0, 0);
        weight.scale = ue8m0_to_f32(ld_u8(scales + static_cast<std::int64_t>(col) * kb_count + kb));
    } else {
        weight.lo = ld_cs_v4(codes + (static_cast<std::int64_t>(col) * k + kb * 32));
        weight.hi = ld_cs_v4(codes + (static_cast<std::int64_t>(col) * k + kb * 32 + 16));
        weight.scale =
            ue8m0_to_f32(ld_u8(scales + (static_cast<std::int64_t>(col) >> 5) * kb_count + kb));
    }
    return weight;
}

template <bool Fp4>
__device__ __forceinline__ float dot_loaded(WeightK32<Fp4> weight, const std::uint8_t* act,
                                            float sa) {
    const uint4 a0  = ld_ca_v4(act);
    const uint4 a1  = ld_ca_v4(act + 16);
    const float dot = Fp4 ? dot32_fp4(weight.lo, a0, a1) : dot32_fp8(weight.lo, weight.hi, a0, a1);
    return (dot * sa) * weight.scale;
}

template <bool Fp4>
__device__ void reduce_group(float& value) {
#pragma unroll
    for (int offset = kGroup / 2; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xffffffffu, value, offset, kGroup);
    }
}

template <bool Fp4>
__global__ void upgate_kernel(const std::uint8_t* __restrict__ q,
                              const std::uint8_t* __restrict__ s, const int* __restrict__ offsets,
                              const int* __restrict__ order, const float* __restrict__ route,
                              const std::uint8_t* const* __restrict__ w1,
                              const std::uint8_t* const* __restrict__ w1s,
                              const std::uint8_t* const* __restrict__ w3,
                              const std::uint8_t* const* __restrict__ w3s, int slots, int n, int k,
                              __nv_bfloat16* __restrict__ h) {
    const int slot = static_cast<int>(blockIdx.y);
    if (slot >= slots) return;
    const int begin = offsets[slot];
    const int count = offsets[slot + 1] - begin;
    if (count <= 0) return;

    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int member = lane % kGroup;
    const int warp =
        static_cast<int>((static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5);
    const int col          = warp * kColsPerWarp + lane / kGroup;
    const bool valid       = col < n;
    const int kb_count     = k >> 5;
    const std::uint8_t* c1 = w1[slot];
    const std::uint8_t* s1 = Fp4 ? c1 + kMxfp4ScaleBytes : w1s[slot];
    const std::uint8_t* c3 = w3[slot];
    const std::uint8_t* s3 = Fp4 ? c3 + kMxfp4ScaleBytes : w3s[slot];

    for (int base = 0; base < count; base += 8) {
        const int live = count - base < 8 ? count - base : 8;
        float gate_acc[8];
        float up_acc[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            gate_acc[t] = 0.f;
            up_acc[t]   = 0.f;
        }
        if (valid) {
            for (int kb = member; kb < kb_count; kb += kGroup) {
                const WeightK32<Fp4> gate_w = load_weight_k32<Fp4>(c1, s1, col, k, kb);
                const WeightK32<Fp4> up_w   = load_weight_k32<Fp4>(c3, s3, col, k, kb);
                for (int t = 0; t < live; ++t) {
                    const int row           = begin + base + t;
                    const std::uint8_t* act = q + static_cast<std::int64_t>(row) * k + kb * 32;
                    const float sa =
                        ue8m0_to_f32(ld_u8(s + static_cast<std::int64_t>(row) * kb_count + kb));
                    gate_acc[t] += dot_loaded<Fp4>(gate_w, act, sa);
                    up_acc[t] += dot_loaded<Fp4>(up_w, act, sa);
                }
            }
        }
        for (int t = 0; t < live; ++t) {
            reduce_group<Fp4>(gate_acc[t]);
            reduce_group<Fp4>(up_acc[t]);
            if (valid && member == 0) {
                const int row      = begin + base + t;
                float g            = round_bf16(gate_acc[t]);
                float u            = round_bf16(up_acc[t]);
                u                  = fminf(fmaxf(u, -10.f), 10.f);
                g                  = fminf(g, 10.f);
                const float weight = route ? route[order[row]] : 1.f;
                h[static_cast<std::int64_t>(row) * n + col] =
                    __float2bfloat16(ninfer::ops::silu(g) * u * weight);
            }
        }
    }
}

template <bool Fp4>
__global__ void down_kernel(const std::uint8_t* __restrict__ q, const std::uint8_t* __restrict__ s,
                            const int* __restrict__ offsets, const int* __restrict__ order,
                            const int* __restrict__ token,
                            const std::uint8_t* const* __restrict__ w2,
                            const std::uint8_t* const* __restrict__ w2s, int slots, int n, int k,
                            float* __restrict__ y) {
    const int slot = static_cast<int>(blockIdx.y);
    if (slot >= slots) return;
    const int begin = offsets[slot];
    const int count = offsets[slot + 1] - begin;
    if (count <= 0) return;

    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int member = lane % kGroup;
    const int warp =
        static_cast<int>((static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5);
    const int col              = warp * kColsPerWarp + lane / kGroup;
    const bool valid           = col < n;
    const int kb_count         = k >> 5;
    const std::uint8_t* codes  = w2[slot];
    const std::uint8_t* scales = Fp4 ? codes + kMxfp4ScaleBytes : w2s[slot];

    for (int base = 0; base < count; base += 8) {
        const int live = count - base < 8 ? count - base : 8;
        float acc[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) acc[t] = 0.f;
        if (valid) {
            for (int kb = member; kb < kb_count; kb += kGroup) {
                const WeightK32<Fp4> weight = load_weight_k32<Fp4>(codes, scales, col, k, kb);
                for (int t = 0; t < live; ++t) {
                    const int row           = begin + base + t;
                    const std::uint8_t* act = q + static_cast<std::int64_t>(row) * k + kb * 32;
                    const float sa =
                        ue8m0_to_f32(ld_u8(s + static_cast<std::int64_t>(row) * kb_count + kb));
                    acc[t] += dot_loaded<Fp4>(weight, act, sa);
                }
            }
        }
        for (int t = 0; t < live; ++t) {
            reduce_group<Fp4>(acc[t]);
            if (valid && member == 0) {
                const int row     = begin + base + t;
                const int which   = token[order[row]];
                const float value = round_bf16(acc[t]);
                atomicAdd(y + static_cast<std::int64_t>(which) * kExpertHidden + col, value);
            }
        }
    }
}

int blocks_for(int n) {
    const int warps = (n + kColsPerWarp - 1) / kColsPerWarp;
    return (warps + (kThreads / 32) - 1) / (kThreads / 32);
}

} // namespace

std::size_t mxfp4_moe_ffn_workspace(int tokens, int pairs, int slots) {
    if (tokens <= 8) return moe_decode_workspace(pairs, slots, 0);
    return moe_prefill_workspace(tokens, pairs, slots);
}

std::size_t mxfp8_shared_expert_ffn_workspace(int tokens) {
    if (tokens < 32) return moe_decode_workspace(0, 0, tokens);
    return shared_layout(tokens).bytes;
}

void mxfp4_moe_ffn(const void* x_bf16, int tokens, const std::int32_t* pair_token,
                   const std::int32_t* pair_slot, const float* pair_route, int pairs,
                   const std::uint8_t* const* w1_slab, const std::uint8_t* const* w3_slab,
                   const std::uint8_t* const* w2_slab, int slots, float* y, void* workspace,
                   cudaStream_t stream) {
    if (pairs <= 0 || slots <= 0) return;
    if (tokens <= 8) {
        MoeDecodeArgs args;
        args.x_bf16     = x_bf16;
        args.tokens     = tokens;
        args.pair_token = pair_token;
        args.pair_slot  = pair_slot;
        args.pair_route = pair_route;
        args.pairs      = pairs;
        args.w1         = w1_slab;
        args.w3         = w3_slab;
        args.w2         = w2_slab;
        args.slots      = slots;
        args.y          = y;
        args.workspace  = workspace;
        args.stream     = stream;
        launch_moe_decode(args);
        return;
    }
    MoePrefillArgs prefill;
    prefill.x_bf16     = x_bf16;
    prefill.tokens     = tokens;
    prefill.pair_token = pair_token;
    prefill.pair_slot  = pair_slot;
    prefill.pair_route = pair_route;
    prefill.pairs      = pairs;
    prefill.w1         = w1_slab;
    prefill.w3         = w3_slab;
    prefill.w2         = w2_slab;
    prefill.slots      = slots;
    prefill.y          = y;
    prefill.workspace  = workspace;
    prefill.stream     = stream;
    launch_moe_prefill(prefill);
}

void mxfp8_shared_expert_ffn(const void* x_bf16, int tokens, const std::uint8_t* w1_codes,
                             const std::uint8_t* w1_scales, const std::uint8_t* w3_codes,
                             const std::uint8_t* w3_scales, const std::uint8_t* w2_codes,
                             const std::uint8_t* w2_scales, float* y, void* workspace,
                             cudaStream_t stream) {
    if (tokens <= 0) return;
    if (tokens < 32) {
        MoeDecodeArgs args;
        args.x_bf16      = x_bf16;
        args.tokens      = tokens;
        args.shared_w1   = w1_codes;
        args.shared_s1   = w1_scales;
        args.shared_w3   = w3_codes;
        args.shared_s3   = w3_scales;
        args.shared_w2   = w2_codes;
        args.shared_s2   = w2_scales;
        args.shared_rows = tokens;
        args.y           = y;
        args.workspace   = workspace;
        args.stream      = stream;
        launch_moe_decode(args);
        return;
    }
    const SharedLayout layout = shared_layout(tokens);
    auto* base                = static_cast<char*>(workspace);
    auto* q                   = reinterpret_cast<std::uint8_t*>(base + layout.q);
    auto* s                   = reinterpret_cast<std::uint8_t*>(base + layout.s);
    auto* gate                = reinterpret_cast<__nv_bfloat16*>(base + layout.gate);
    auto* up                  = reinterpret_cast<__nv_bfloat16*>(base + layout.up);
    auto* h                   = reinterpret_cast<__nv_bfloat16*>(base + layout.h);
    auto* qh                  = reinterpret_cast<std::uint8_t*>(base + layout.qh);
    auto* sh                  = reinterpret_cast<std::uint8_t*>(base + layout.sh);
    auto* out                 = reinterpret_cast<__nv_bfloat16*>(base + layout.outb);

    act_quant_e4m3(x_bf16, kExpertHidden, tokens, kExpertHidden, q, s, stream);
    if (tokens >= 32) {
        mxfp8_linear(q, s, tokens, kExpertHidden, w1_codes, w1_scales, kExpertIntermediate, 1, gate,
                     kExpertIntermediate, OutDType::BF16, nullptr, stream);
        mxfp8_linear(q, s, tokens, kExpertHidden, w3_codes, w3_scales, kExpertIntermediate, 1, up,
                     kExpertIntermediate, OutDType::BF16, nullptr, stream);
        const int count  = tokens * kExpertIntermediate;
        const int blocks = std::max(1, (count + 255) / 256);
        silu_kernel<<<blocks, 256, 0, stream>>>(gate, up, count, h);
        act_quant_e4m3(h, kExpertIntermediate, tokens, kExpertIntermediate, qh, sh, stream);
        mxfp8_linear(qh, sh, tokens, kExpertIntermediate, w2_codes, w2_scales, kExpertHidden, 1,
                     out, kExpertHidden, OutDType::BF16, nullptr, stream);
        const int y_count  = tokens * kExpertHidden;
        const int y_blocks = std::max(1, (y_count + 255) / 256);
        accumulate_bf16_kernel<<<y_blocks, 256, 0, stream>>>(out, y_count, y);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    auto* order   = reinterpret_cast<int*>(base + layout.order);
    auto* route   = reinterpret_cast<float*>(base + layout.route);
    auto* offsets = reinterpret_cast<int*>(base + layout.offsets);
    auto* ptrs    = reinterpret_cast<const std::uint8_t**>(base + layout.ptrs);
    fill_identity_kernel<<<std::max(1, (tokens + 255) / 256), 256, 0, stream>>>(order, route,
                                                                                offsets, tokens);
    const std::uint8_t* host_ptrs[6] = {w1_codes,  w1_scales, w3_codes,
                                        w3_scales, w2_codes,  w2_scales};
    CUDA_CHECK(cudaMemcpyAsync(ptrs, host_ptrs, sizeof(host_ptrs), cudaMemcpyHostToDevice, stream));
    const dim3 up_grid(blocks_for(kExpertIntermediate), 1);
    upgate_kernel<false><<<up_grid, kThreads, 0, stream>>>(q, s, offsets, order, route, ptrs + 0,
                                                           ptrs + 1, ptrs + 2, ptrs + 3, 1,
                                                           kExpertIntermediate, kExpertHidden, h);
    act_quant_e4m3(h, kExpertIntermediate, tokens, kExpertIntermediate, qh, sh, stream);
    const dim3 down_grid(blocks_for(kExpertHidden), 1);
    down_kernel<false><<<down_grid, kThreads, 0, stream>>>(qh, sh, offsets, order, order, ptrs + 4,
                                                           ptrs + 5, 1, kExpertHidden,
                                                           kExpertIntermediate, y);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::mx
