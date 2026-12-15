#include "models/deepseek_v41/execution/elem.h"

#include "core/device.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::models::deepseek_v41::exec {
namespace {

std::size_t align256(std::size_t n) { return (n + 255u) & ~std::size_t{255}; }

struct Carve {
    unsigned char* base = nullptr;
    std::size_t cap = 0, at = 0;
    void* take(std::size_t bytes) {
        at = align256(at);
        if (base == nullptr || at + bytes > cap) {
            throw std::invalid_argument("deepseek mx workspace is short");
        }
        void* p = base + at;
        at += bytes;
        return p;
    }
};

} // namespace

std::size_t mx_workspace_bytes(int m, int k, int n, int groups) {
    if (m < 0 || k < 0 || n < 0) { return 0; }
    const int group_n = std::max(groups, 1);
    const int n_per   = n / group_n;
    const int k_group = groups > 1 ? k / groups : k;
    const std::size_t q = static_cast<std::size_t>(m) * static_cast<std::size_t>(k);
    const std::size_t s = static_cast<std::size_t>(m) * static_cast<std::size_t>(k / 32);
    std::size_t gemm = ops::mx::mxfp8_linear_workspace(m, k_group, n_per, group_n);
    gemm = std::max(gemm, ops::mx::mx_decode_workspace(m, k_group, n_per, group_n));
    gemm = std::max(gemm, ops::mx::mxfp4_linear_workspace(m, k, n));
    return align256(q) + align256(s) + align256(gemm);
}

void quantize_bf16(const void* x, int m, int k, std::uint8_t* q, std::uint8_t* s, cudaStream_t stream) {
    if (m <= 0) { return; }
    ops::mx::act_quant_e4m3(x, k, m, k, q, s, stream);
}

void linear_mxfp8(const void* x, int m, const MxView& weight, int groups, void* out,
                  ops::mx::OutDType dtype, void* workspace, cudaStream_t stream) {
    if (m <= 0) { return; }
    const int group_n = std::max(groups, 1);
    const int k_act   = group_n * weight.cols;
    const int n_per   = weight.rows / group_n;
    Carve carve{static_cast<unsigned char*>(workspace), mx_workspace_bytes(m, k_act, weight.rows, groups), 0};
    auto* q = static_cast<std::uint8_t*>(carve.take(static_cast<std::size_t>(m) * k_act));
    auto* s = static_cast<std::uint8_t*>(
        carve.take(static_cast<std::size_t>(m) * static_cast<std::size_t>(k_act / 32)));
    auto* extra = carve.take(0);
    quantize_bf16(x, m, k_act, q, s, stream);
    const std::int64_t ldo = weight.rows;
    ops::mx::mxfp8_linear(q, s, m, weight.cols, weight.codes, weight.scales, n_per, group_n, out, ldo,
                          dtype, extra, stream);
}

void linear_mxfp4(const void* x, int m, const std::uint8_t* codes, const std::uint8_t* scales, int rows,
                  int cols, void* out, ops::mx::OutDType dtype, void* workspace, cudaStream_t stream) {
    if (m <= 0) { return; }
    Carve carve{static_cast<unsigned char*>(workspace), mx_workspace_bytes(m, cols, rows, 1), 0};
    auto* q = static_cast<std::uint8_t*>(carve.take(static_cast<std::size_t>(m) * cols));
    auto* s = static_cast<std::uint8_t*>(
        carve.take(static_cast<std::size_t>(m) * static_cast<std::size_t>(cols / 32)));
    auto* extra = carve.take(0);
    quantize_bf16(x, m, cols, q, s, stream);
    ops::mx::mxfp4_linear(q, s, m, cols, codes, scales, rows, out, rows, dtype, extra, stream);
}

std::size_t shared_workspace_bytes(int m, int hidden, int inter) {
    if (hidden == ops::mx::kExpertHidden && inter == ops::mx::kExpertIntermediate) {
        return ops::mx::mxfp8_shared_expert_ffn_workspace(m);
    }
    auto bytes = [&](int rows, int cols) {
        return mx_workspace_bytes(m, cols, rows, 1);
    };
    const std::size_t wide = std::max(bytes(inter, hidden), bytes(hidden, inter));
    const std::size_t gate = align256(static_cast<std::size_t>(m) * inter * sizeof(unsigned short));
    const std::size_t down = align256(static_cast<std::size_t>(m) * hidden * sizeof(unsigned short));
    return wide + gate + gate + gate + down;
}

void shared_expert(const void* x, int m, const MxView& w1, const MxView& w3, const MxView& w2,
                   float swiglu_limit, float* y, void* workspace, cudaStream_t stream) {
    if (m <= 0) { return; }
    if (w1.rows == ops::mx::kExpertIntermediate && w1.cols == ops::mx::kExpertHidden &&
        w2.rows == ops::mx::kExpertHidden && w2.cols == ops::mx::kExpertIntermediate) {
        ops::mx::mxfp8_shared_expert_ffn(x, m, w1.codes, w1.scales, w3.codes, w3.scales, w2.codes,
                                         w2.scales, y, workspace, stream);
        return;
    }
    Carve carve{static_cast<unsigned char*>(workspace),
                shared_workspace_bytes(m, w1.cols, w1.rows), 0};
    const std::size_t gemm_bytes = std::max(mx_workspace_bytes(m, w1.cols, w1.rows, 1),
                                            mx_workspace_bytes(m, w2.cols, w2.rows, 1));
    auto* gemm = carve.take(gemm_bytes);
    auto* gate = carve.take(static_cast<std::size_t>(m) * w1.rows * sizeof(unsigned short));
    auto* up   = carve.take(static_cast<std::size_t>(m) * w1.rows * sizeof(unsigned short));
    auto* h    = carve.take(static_cast<std::size_t>(m) * w1.rows * sizeof(unsigned short));
    auto* out  = carve.take(static_cast<std::size_t>(m) * w2.rows * sizeof(unsigned short));
    linear_mxfp8(x, m, w1, 1, gate, ops::mx::OutDType::BF16, gemm, stream);
    linear_mxfp8(x, m, w3, 1, up, ops::mx::OutDType::BF16, gemm, stream);
    swiglu_route(gate, up, nullptr, swiglu_limit, h, m, w1.rows, stream);
    linear_mxfp8(h, m, w2, 1, out, ops::mx::OutDType::BF16, gemm, stream);
    accumulate_bf16(out, y, m * w2.rows, stream);
}

} // namespace ninfer::models::deepseek_v41::exec
