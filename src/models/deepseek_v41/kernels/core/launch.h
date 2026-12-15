#pragma once

// DeepSeek-V4.1 core math. Stream-ordered: nothing here synchronizes, and nothing
// allocates. Pointers are device memory. bf16 buffers are raw __nv_bfloat16 bits.
// The caller owns every buffer, including workspace (256-byte aligned).
//
// Layouts are row-major and contiguous:
//   hidden [n, dim], hc stream [n, hc, dim], mixes pre/post [n, hc], comb [n, hc, hc]
//   hc_fn [mix, hc*dim] fp32 with mix = (2+hc)*hc, hc_scale [3], hc_base [mix]
//   router weight [n_experts, dim] bf16, bias [n_experts] fp32
//   head weight [vocab, dim] bf16, logits [n, vocab] fp32
//   engram packed rows: n*n_cols records of `row_bytes`, each head_dim E4M3 codes
//   then head_dim/32 UE8M0 scales (row_interleaved_k32_v1). kv is the wkv GEMM
//   result [n, (hc+1)*dim] bf16, key copies then one value, per token.

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::models::deepseek_v41::kernels {

[[nodiscard]] inline std::size_t rmsnorm_workspace_bytes(int, int) { return 0; }
[[nodiscard]] inline std::size_t hc_mixes_workspace_bytes(int, int, int) { return 0; }
[[nodiscard]] inline std::size_t hc_pre_workspace_bytes(int, int, int) { return 0; }
[[nodiscard]] inline std::size_t hc_post_workspace_bytes(int, int, int) { return 0; }
[[nodiscard]] inline std::size_t head_workspace_bytes(int, int, int) { return 0; }
[[nodiscard]] inline std::size_t embed_workspace_bytes(int, int, int) { return 0; }
[[nodiscard]] inline std::size_t engram_workspace_bytes(int, int, int) { return 0; }

// Scores buffer, one fp32 per expert per token. Required by `router`.
[[nodiscard]] inline std::size_t router_workspace_bytes(int n, int n_experts) {
    return static_cast<std::size_t>(n) * static_cast<std::size_t>(n_experts) * sizeof(float);
}

// y = bf16(weight * x * rsqrt(mean(x^2) + eps)), fp32 internal. x, y [n, dim], weight [dim] bf16.
void rmsnorm(const void* x, const void* weight, float eps, void* y, int n, int dim,
             cudaStream_t stream);

// One-hot pre mix: [:, 0] = 1, the rest 0. fp32 [n, hc].
void identity_pre_mix(float* pre_mix, int n, int hc, cudaStream_t stream);

// Fused rsqrt-normalize, fp32 GEMV against hc_fn, and sinkhorn.
// pre = sigmoid(m[:hc]) + hc_eps, post = 2*sigmoid(m[hc:2hc]),
// comb = softmax over the last hc of each row, + hc_eps, column-normalize,
// then (sinkhorn_iters-1) row/column passes. norm_eps is the stream RMSNorm eps.
// x [n, hc, dim] bf16. pre, post [n, hc] fp32. comb [n, hc, hc] fp32.
void hc_mixes(const void* x, const float* hc_fn, const float* hc_scale, const float* hc_base,
              float norm_eps, float hc_eps, int sinkhorn_iters, float* pre, float* post,
              float* comb, int n, int hc, int dim, cudaStream_t stream);

// y[d] = bf16(sum_c pre[c] * x[c, d]). x [n, hc, dim] bf16, pre [n, hc] fp32, y [n, dim] bf16.
void hc_pre(const void* x, const float* pre_mix, void* y, int n, int hc, int dim,
            cudaStream_t stream);

// hc_pre, round to bf16, then rmsnorm. Matches the two official casts, without the extra store.
void hc_pre_rmsnorm(const void* x, const float* pre_mix, const void* norm_weight, float eps,
                    void* y, int n, int hc, int dim, cudaStream_t stream);

// y[j, d] = bf16(post[j] * x[d] + sum_i comb[i, j] * residual[i, d]).
// x [n, dim], residual [n, hc, dim], post [n, hc], comb [n, hc, hc], y [n, hc, dim].
void hc_post(const void* x, const void* residual, const float* post, const float* comb, void* y,
             int n, int hc, int dim, cudaStream_t stream);

// y[d] = bf16(sum_c x[c, d] / hc). fp32 sum. x [n, hc, dim], y [n, dim].
void hc_mean(const void* x, void* y, int n, int hc, int dim, cudaStream_t stream);

// sqrt(softplus(fp32 GEMM(x, weight) / gate_temp)), then top-k on scores+bias.
// image_mask != 0 selects bias_vl for that token (either pointer may be null).
// ids are sorted by biased score descending; equal scores keep the smaller expert index.
// That matches torch.topk on CUDA when every biased score is unique. torch.topk does not
// define an order among exact ties, so a true tie may disagree and still be a valid top-k.
// normalize_weights reproduces norm_topk_prob (k>1 divides by sum+1e-20).
// expert_ids int32 [n, k], route_weights fp32 [n, k]. workspace from router_workspace_bytes.
void router(const void* x, const void* weight, const float* bias, const float* bias_vl,
            const std::uint8_t* image_mask, float gate_temp, float route_scale, bool normalize,
            int32_t* expert_ids, float* route_weights, void* workspace, int n, int dim,
            int n_experts, int k, cudaStream_t stream);

// out[t] = table[ids[t]]. ids int32 [n], table bf16 [vocab, dim], out [n, dim].
void embed(const int32_t* ids, const void* table, void* out, int n, int vocab, int dim,
           cudaStream_t stream);

// Same row repeated across hc copies. out [n, hc, dim].
void embed_expand(const int32_t* ids, const void* table, void* out, int n, int vocab, int dim,
                  int hc, cudaStream_t stream);

// logits[t, v] = fp32 dot(x[t], weight[v]). x, weight bf16. n = 1..6 reads the weight once
// (decode / DSpark block). Larger n is correct and re-reads the weight in chunks of 6.
// Prefill passes only the last position (n = 1).
void head(const void* x, const void* weight, float* logits, int n, int dim, int vocab,
          cudaStream_t stream);

// fp32 dot of concat(hidden, markov) with weight [hidden_dim + markov_dim]. out [n].
void confidence(const void* hidden, const void* markov, const float* weight, float* out, int n,
                int hidden_dim, int markov_dim, cudaStream_t stream);

// Dequantize packed engram rows to bf16 [n, n_cols, head_dim]: float(e4m3) * 2^(scale-127).
void engram_dequant(const void* packed, void* out, int n, int n_cols, int head_dim, int row_bytes,
                    cudaStream_t stream);

// Gate and residual add. h [n, hc, dim] bf16. kv [n, (hc+1)*dim] bf16 is the external wkv GEMM.
// q_weight, k_weight [hc, dim] bf16, multiplied in fp32. token_mask null keeps every gate;
// a 0 byte forces that token's gate to 0. out [n, hc, dim] bf16.
// inv_sqrt(dim) is the fp32 cast of the IEEE-754 double reciprocal square root (Python **).
void engram_gate(const void* h, const void* kv, const void* q_weight, const void* k_weight,
                 const std::uint8_t* token_mask, float eps, float clamp_value, void* out, int n,
                 int hc, int dim, cudaStream_t stream);

} // namespace ninfer::models::deepseek_v41::kernels
