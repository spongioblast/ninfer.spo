#include "models/deepseek_v41/config.h"
#include "models/deepseek_v41/execution/elem.h"
#include "models/deepseek_v41/execution/experts.h"
#include "ops/linear/mx/mx_ops.h"

#include "core/device.h"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace ninfer::models::deepseek_v41 {
namespace {

std::size_t align256(std::size_t n) { return (n + 255u) & ~std::size_t{255}; }

} // namespace

GpuResidentExperts::GpuResidentExperts(const Config& config, const std::vector<LayerWeights>& layers,
                                       int max_tokens)
    : max_tokens_(max_tokens),
      max_k_(std::max(config.experts_per_tok, config.mtp_topk)),
      swiglu_limit_(config.swiglu_limit) {
    if (max_tokens_ <= 0) { throw std::invalid_argument("expert backend needs a positive token cap"); }
    layers_.resize(layers.size());
    std::size_t table_ptrs = 0;
    std::size_t scratch    = 0;
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const LayerWeights& src = layers[i];
        Layer& dst = layers_[i];
        dst.w1 = src.routed_w1;
        dst.w2 = src.routed_w2;
        dst.w3 = src.routed_w3;
        dst.experts = src.routed_w1.count;
        dst.hidden  = src.routed_w2.rows;
        dst.inter   = src.routed_w1.rows;
        if (dst.experts <= 0 || dst.w1.base == nullptr || dst.w2.base == nullptr || dst.w3.base == nullptr) {
            throw std::invalid_argument("routed experts are not resident for a layer");
        }
        const bool shape = dst.hidden == ops::mx::kExpertHidden && dst.inter == ops::mx::kExpertIntermediate;
        const bool slab  = dst.w1.scale_off == static_cast<std::uint64_t>(ops::mx::kMxfp4ScaleBytes) &&
                           dst.w2.scale_off == static_cast<std::uint64_t>(ops::mx::kMxfp4ScaleBytes);
        dst.fused = shape && slab;
        table_ptrs += static_cast<std::size_t>(dst.experts) * 3u;
        const int pairs = max_tokens_ * max_k_;
        const int rows_n = std::max(max_tokens_, 32);
        const std::size_t fused = ops::mx::mxfp4_moe_ffn_workspace(max_tokens_, pairs, dst.experts) +
                                  align256(static_cast<std::size_t>(pairs) * (sizeof(int) * 2 + sizeof(float)));
        const std::size_t gemm = std::max(exec::mx_workspace_bytes(rows_n, dst.hidden, dst.inter, 1),
                                          exec::mx_workspace_bytes(rows_n, dst.inter, dst.hidden, 1));
        const std::size_t rows = align256(static_cast<std::size_t>(rows_n) * sizeof(float)) +
                                 align256(static_cast<std::size_t>(rows_n) * dst.inter * 2u) * 3u +
                                 align256(static_cast<std::size_t>(rows_n) * dst.hidden * 2u);
        scratch = std::max(scratch, std::max(fused, gemm + rows));
    }
    scratch_bytes_ = scratch;
    CUDA_CHECK(cudaMalloc(&scratch_, scratch_bytes_));
    CUDA_CHECK(cudaMalloc(&tables_, table_ptrs * sizeof(void*)));
    std::vector<const std::uint8_t*> host(table_ptrs);
    std::size_t cursor = 0;
    auto* dev = static_cast<const std::uint8_t**>(tables_);
    for (Layer& layer : layers_) {
        layer.dev_w1 = dev + cursor;
        for (int e = 0; e < layer.experts; ++e) { host[cursor++] = layer.w1.slab(e); }
        layer.dev_w2 = dev + cursor;
        for (int e = 0; e < layer.experts; ++e) { host[cursor++] = layer.w2.slab(e); }
        layer.dev_w3 = dev + cursor;
        for (int e = 0; e < layer.experts; ++e) { host[cursor++] = layer.w3.slab(e); }
    }
    CUDA_CHECK(cudaMemcpy(tables_, host.data(), host.size() * sizeof(void*), cudaMemcpyHostToDevice));
}

GpuResidentExperts::~GpuResidentExperts() {
    if (scratch_ != nullptr) { cudaFree(scratch_); }
    if (tables_ != nullptr) { cudaFree(tables_); }
}

void GpuResidentExperts::prepare(int, const std::int32_t*, const float*, int, int, cudaStream_t) {}

void GpuResidentExperts::accumulate(int layer, const void* x_bf16, const std::int32_t* expert_ids,
                                    const float* route_weights, float* y_fp32, int n, int k,
                                    cudaStream_t stream) {
    if (n <= 0) { return; }
    if (layer < 0 || layer >= static_cast<int>(layers_.size()) || n > max_tokens_ || k > max_k_) {
        throw std::invalid_argument("expert accumulate is outside the reserved shape");
    }
    Layer& slot = layers_[static_cast<std::size_t>(layer)];
    auto* base  = static_cast<unsigned char*>(scratch_);
    if (slot.fused) {
        const int pairs = n * k;
        auto* token = reinterpret_cast<std::int32_t*>(base);
        auto* which = token + pairs;
        auto* route = reinterpret_cast<float*>(which + pairs);
        auto* work  = reinterpret_cast<unsigned char*>(route + pairs);
        exec::expand_pairs(expert_ids, route_weights, token, which, route, n, k, stream);
        ops::mx::mxfp4_moe_ffn(x_bf16, n, token, which, route, pairs, slot.dev_w1, slot.dev_w3,
                               slot.dev_w2, slot.experts, y_fp32, work, stream);
        return;
    }
    std::size_t at = 0;
    auto take = [&](std::size_t bytes) {
        at = align256(at);
        void* p = base + at;
        at += bytes;
        if (at > scratch_bytes_) { throw std::invalid_argument("expert scratch is short"); }
        return p;
    };
    const int rows_n = std::max(n, 32);
    auto* route = static_cast<float*>(take(static_cast<std::size_t>(n) * sizeof(float)));
    auto* gate = take(static_cast<std::size_t>(rows_n) * slot.inter * 2u);
    auto* up   = take(static_cast<std::size_t>(rows_n) * slot.inter * 2u);
    auto* h    = take(static_cast<std::size_t>(rows_n) * slot.inter * 2u);
    auto* out  = take(static_cast<std::size_t>(rows_n) * slot.hidden * 2u);
    auto* gemm = take(std::max(exec::mx_workspace_bytes(rows_n, slot.hidden, slot.inter, 1),
                               exec::mx_workspace_bytes(rows_n, slot.inter, slot.hidden, 1)));
    for (int expert = 0; expert < slot.experts; ++expert) {
        exec::route_for_expert(expert_ids, route_weights, expert, route, n, k, stream);
        exec::linear_mxfp4(x_bf16, n, slot.w1.codes(expert), slot.w1.scales(expert), slot.inter,
                           slot.hidden, gate, ops::mx::OutDType::BF16, gemm, stream);
        exec::linear_mxfp4(x_bf16, n, slot.w3.codes(expert), slot.w3.scales(expert), slot.inter,
                           slot.hidden, up, ops::mx::OutDType::BF16, gemm, stream);
        exec::swiglu_route(gate, up, route, swiglu_limit_, h, n, slot.inter, stream);
        exec::linear_mxfp4(h, n, slot.w2.codes(expert), slot.w2.scales(expert), slot.hidden, slot.inter,
                           out, ops::mx::OutDType::BF16, gemm, stream);
        exec::accumulate_bf16(out, y_fp32, n * slot.hidden, stream);
    }
}

} // namespace ninfer::models::deepseek_v41
