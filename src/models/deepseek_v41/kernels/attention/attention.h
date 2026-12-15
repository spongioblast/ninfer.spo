#pragma once

// DeepSeek-V4.1 attention kernels. One sequence per call. Activations are BF16.
// The caller owns every cache and the workspace; launches do not allocate.
//
// Call order for a prefill chunk of positions [start, start + n) and for a decode
// step (n = 1). Skip the steps a layer does not own.
//   1. window_kv_finalize. Prefill passes commit_ring = false so attention still
//      reads the ring as of the start of the chunk, then window_ring_commit.
//      Decode (n = 1) commits the ring before attention.
//   2. compress_pool (kv source). Writes unroped BF16 latents for groups that
//      finish in this chunk and updates kv_state / score_state.
//   3. Caller GEMM: index keys = wk(latent) for those rows.
//   4. index_key_append (kv source). k_norm, rope at j * ratio, FP4 group 32.
//   5. indexer (index source), which consumes the unroped latent only through the
//      keys appended in step 4. Writes topk [n, topk] and, for the candidate
//      source, the candidate bitmask later layers pass back in.
//   6. compress_cache_append. Rope at j * ratio, FP4 group 16 E4M3 scales.
//   7. apply_rope on queries (forward), unless sparse_attention is asked to rope `q`.
//   8. sparse_attention. When `rope` is set it inverse-ropes the output itself.
// DSpark decode: dspark_attention, or window_kv_finalize + sparse_attention.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::models::deepseek_v41::kernels {

struct RopeTableSpec {
    int rope_dim         = 64;
    int seq_len          = 0;
    float base           = 10000.f;
    int original_seq_len = 0; // 0 keeps the plain base-10000 table (no YaRN)
    float factor         = 16.f;
    float beta_fast      = 32.f;
    float beta_slow      = 1.f;
};

// Host table, FP32, layout [seq_len, rope_dim/2, 2] as (cos, sin) per pair.
// Matches precompute_freqs_cis, including the YaRN ramp when original_seq_len > 0.
[[nodiscard]] inline std::size_t rope_table_floats(int seq_len, int rope_dim) noexcept {
    return static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(rope_dim);
}
void build_rope_table(const RopeTableSpec& spec, float* host_cos_sin);

struct RopeApplyArgs {
    const __nv_bfloat16* x = nullptr; // [n, heads, head_dim]
    __nv_bfloat16* y       = nullptr; // may alias x
    int n = 0, heads = 1, head_dim = 0, rope_dim = 0;
    int start_pos                 = 0; // row i uses start_pos + i
    const std::int32_t* positions = nullptr; // optional absolute positions [n]
    const float* rope             = nullptr; // device table
    bool inverse                  = false;
    // Latent / index-key rows: row i rotates at (group_base + i) * group_ratio.
    int group_ratio = 0;
    int group_base  = 0;
};
void apply_rope(const RopeApplyArgs& args, cudaStream_t stream);

// Post-norm, post-rope, FP8 quant-dequant (group 32, UE8M0) window KV.
// `rows` receives every token. The ring slot is pos % window; only the latest
// token of this chunk for that slot is stored, and only when commit_ring is set.
struct WindowFinalizeArgs {
    const __nv_bfloat16* wkv = nullptr; // [n, head_dim], caller's wkv projection
    const float* norm_weight = nullptr; // [head_dim]
    float eps                 = 1e-20f;
    int n = 0, head_dim = 0, rope_dim = 0, start_pos = 0, window = 0;
    const float* rope    = nullptr;
    __nv_bfloat16* rows  = nullptr; // [n, head_dim]
    __nv_bfloat16* ring  = nullptr; // [window, head_dim], optional
    bool commit_ring     = true;
};
void window_kv_finalize(const WindowFinalizeArgs& args, cudaStream_t stream);

// Scatter the chunk rows that are the newest occupant of each ring slot.
void window_ring_commit(const __nv_bfloat16* rows, int start_pos, int n, __nv_bfloat16* ring,
                        int window, int head_dim, cudaStream_t stream);

// Ratio > 1 carries an incomplete group here. score slots start at -inf, kv at 0.
struct CompressState {
    float* kv    = nullptr; // [ratio, head_dim]
    float* score = nullptr; // [ratio, head_dim]
    int ratio = 2, head_dim = 0;
};
void clear_compressor_state(CompressState state, cudaStream_t stream);

[[nodiscard]] inline int compress_group_base(int start_pos, int ratio) noexcept {
    return ratio > 0 ? start_pos / ratio : 0;
}
[[nodiscard]] inline int compress_completed(int start_pos, int n, int ratio) noexcept {
    if (ratio <= 0 || n <= 0) { return 0; }
    return (start_pos + n) / ratio - start_pos / ratio;
}
[[nodiscard]] inline int compress_len_at(int pos, int ratio) noexcept {
    return ratio > 0 ? (pos + 1) / ratio : 0;
}
[[nodiscard]] inline int compress_len_end(int start_pos, int n, int ratio) noexcept {
    return ratio > 0 ? (start_pos + n) / ratio : 0;
}

struct CompressPoolArgs {
    // Ratio > 1: FP32 projections of x.float(). Ratio == 1: BF16 wkv, scores unused.
    const float* kv_f32            = nullptr;
    const float* score_f32         = nullptr;
    const __nv_bfloat16* wkv_bf16  = nullptr;
    const float* norm_weight       = nullptr;
    float eps                      = 1e-20f;
    int n = 0, head_dim = 0, ratio = 1, start_pos = 0;
    CompressState state{};
    __nv_bfloat16* latent = nullptr; // [completed, head_dim], unroped, dense in group order
};
void compress_pool(const CompressPoolArgs& args, cudaStream_t stream);

struct CompressCacheArgs {
    const __nv_bfloat16* latent = nullptr; // [count, head_dim], unroped pool output
    int count = 0, head_dim = 0, rope_dim = 0, group_base = 0, ratio = 1;
    const float* rope       = nullptr;
    __nv_bfloat16* cache    = nullptr; // [capacity, head_dim], written at [group_base, +count)
};
void compress_cache_append(const CompressCacheArgs& args, cudaStream_t stream);

struct IndexKeyArgs {
    const __nv_bfloat16* wk_latent = nullptr; // [count, index_dim], caller GEMM, before k_norm
    const float* norm_weight       = nullptr;
    float eps                      = 1e-20f;
    int count = 0, index_dim = 0, rope_dim = 0, group_base = 0, ratio = 1;
    const float* rope    = nullptr;
    __nv_bfloat16* cache = nullptr; // [capacity, index_dim]
};
void index_key_append(const IndexKeyArgs& args, cudaStream_t stream);

[[nodiscard]] inline int indexer_topk_width(int start_pos, int n, int ratio, int index_topk) noexcept {
    const int visible = compress_len_end(start_pos, n, ratio);
    return visible < index_topk ? visible : index_topk;
}
[[nodiscard]] inline int indexer_score_stride(int compress_len) noexcept {
    return (compress_len + 63) & ~63;
}
[[nodiscard]] inline int candidate_mask_words(int compress_len) noexcept {
    return (compress_len + 31) >> 5;
}

[[nodiscard]] inline int indexer_index_cap(int compress_len) noexcept {
    const int cap = 2048 * 8;
    return compress_len < cap ? compress_len : cap;
}

// Quantized queries, FP32 scores, candidate-index compact lists, and the radix scratch.
// compress_len is compress_len_end of the chunk.
[[nodiscard]] inline std::size_t indexer_workspace_bytes(int n, int heads, int index_dim,
                                                         int compress_len) noexcept {
    if (n < 0) { n = 0; }
    if (compress_len < 0) { compress_len = 0; }
    auto align256 = [](std::size_t v) { return (v + 255u) & ~std::size_t{255}; };
    const std::size_t q = align256(static_cast<std::size_t>(n) * static_cast<std::size_t>(heads) *
                                   static_cast<std::size_t>(index_dim) * sizeof(__nv_bfloat16));
    const std::size_t scores =
        static_cast<std::size_t>(n) * static_cast<std::size_t>(indexer_score_stride(compress_len)) *
        sizeof(float);
    const int chunks = (compress_len + 4095) / 4096;
    std::size_t at   = align256(q + scores);
    at               = align256(at + static_cast<std::size_t>(n) * sizeof(int));
    at               = align256(at + static_cast<std::size_t>(n) *
                                         static_cast<std::size_t>(indexer_index_cap(compress_len)) *
                                         sizeof(int));
    // 65536-bin histogram of the bf16 score key, plus 16 meta words, then the
    // legacy radix scratch used when n > 1.
    at = align256(at + static_cast<std::size_t>(65536 + 16) * sizeof(int));
    at += static_cast<std::size_t>(chunks) * 2048u * sizeof(int);
    return align256(at);
}

struct IndexerArgs {
    const __nv_bfloat16* q       = nullptr; // [n, index_heads, index_dim], before rope and FP4
    const __nv_bfloat16* weights = nullptr; // [n, index_heads], weights_proj output, before the scale
    // BF16(weights) * BF16(weight_scale), with weight_scale = index_dim^-0.5 * index_heads^-0.5.
    float weight_scale = 0.f;
    int n = 0, index_heads = 0, index_dim = 0, rope_dim = 0;
    int start_pos = 0, ratio = 1, index_topk = 0, offset = 0;
    const float* rope             = nullptr;
    const __nv_bfloat16* index_k  = nullptr; // [compress_len_end, index_dim], quant-dequant keys
    bool write_candidates         = false;
    bool use_candidates           = false;
    const std::uint32_t* candidate_mask = nullptr; // [n, mask_words], bit s of position s
    std::uint32_t* candidate_mask_out   = nullptr;
    int mask_words                        = 0;
    int candidate_topk_blocks             = 0;
    int candidate_block_size              = 8;
    std::int32_t* topk_idx                = nullptr; // [n, topk], position + offset, else -1
    int topk                              = 0; // 0 -> indexer_topk_width(...)
    void* workspace                       = nullptr;
    std::size_t workspace_bytes           = 0;
};
void indexer(const IndexerArgs& args, cudaStream_t stream);

// Workspace: scores [n, heads, slots], per-tile maxima, and (n <= 16) split P*V partials.
// head_dim 0 reserves partials for 512, which covers every real head width.
[[nodiscard]] inline int sparse_qk_tiles(int slots) noexcept { return (slots + 15) / 16; }
[[nodiscard]] inline int sparse_pv_tiles(int slots) noexcept { return (slots + 63) / 64; }

[[nodiscard]] inline std::size_t sparse_workspace_bytes(int n, int heads, int slots,
                                                       int head_dim = 0) noexcept {
    if (n < 0) { n = 0; }
    if (heads < 0) { heads = 0; }
    if (slots < 0) { slots = 0; }
    auto align256 = [](std::size_t v) { return (v + 255u) & ~std::size_t{255}; };
    const int qk  = sparse_qk_tiles(slots);
    std::size_t at = align256(static_cast<std::size_t>(n) * heads * slots * sizeof(float));
    at = align256(at + static_cast<std::size_t>(qk) * n * heads * sizeof(float));
    if (n <= 16) {
        const int dim = head_dim > 0 ? head_dim : 512;
        const int pv  = sparse_pv_tiles(slots);
        at = align256(at + static_cast<std::size_t>(pv) * n * heads * dim * sizeof(float));
        at += static_cast<std::size_t>(pv) * n * heads * sizeof(float);
    }
    return align256(at);
}
[[nodiscard]] inline int sparse_structured_slots(int window, int compress_topk) noexcept {
    return window + compress_topk;
}

struct SparseAttnArgs {
    const __nv_bfloat16* q = nullptr; // [n, heads, head_dim], already rope-applied
    __nv_bfloat16* out     = nullptr;
    int n = 0, heads = 0, head_dim = 0;
    const float* sink  = nullptr; // [heads]
    float softmax_scale = 0.f;    // head_dim^-0.5
    // Flat: kv[kv_len, head_dim], topk_idx[n, topk] addresses it, -1 empty.
    // Structured (kv == nullptr): window slots are generated here; compress_idx holds
    // indexer output (compressed position + offset, or -1).
    const __nv_bfloat16* kv    = nullptr;
    int kv_len                 = 0;
    const std::int32_t* topk_idx = nullptr;
    int topk                   = 0;
    int start_pos = 0, window = 0, offset = 0;
    const __nv_bfloat16* ring         = nullptr; // [window, head_dim], state at chunk start
    const __nv_bfloat16* chunk_kv     = nullptr; // [n, head_dim]
    const __nv_bfloat16* compress_kv  = nullptr;
    const std::int32_t* compress_idx  = nullptr; // [n, compress_topk]
    int compress_topk                 = 0;
    // DSpark: ring slots 0..min(window, start_pos+1) plus these rows (flat index window + i).
    const __nv_bfloat16* block_kv = nullptr;
    int block_rows                = 0;
    // Non-null rope inverse-ropes `out`. rope_on_q also forward-ropes `q` in pass 1.
    // query_pos is the absolute position of query 0; -1 uses start_pos.
    const float* rope = nullptr;
    int rope_dim      = 0;
    bool rope_on_q    = false;
    int query_pos     = -1;
    void* workspace                   = nullptr;
    std::size_t workspace_bytes       = 0;
};
void sparse_attention(const SparseAttnArgs& args, cudaStream_t stream);

// Decode block (start_pos > 0): write main_wkv into the ring, attend the block of
// draft queries to the filled ring plus every block row (non-causal inside the block),
// inverse-rope the output. start_pos == 0 only fills the ring from main_wkv and
// leaves `out` untouched.
struct DSparkArgs {
    const __nv_bfloat16* main_wkv  = nullptr; // [main_n, head_dim]
    int main_n                     = 1;
    int start_pos                  = 0;
    const __nv_bfloat16* block_wkv = nullptr; // [block, head_dim]
    const __nv_bfloat16* block_q   = nullptr; // [block, heads, head_dim], before rope
    int block = 5, heads = 0, head_dim = 0, rope_dim = 0, window = 0;
    const float* norm_weight = nullptr;
    float eps                = 1e-20f;
    const float* rope        = nullptr;
    const float* sink        = nullptr;
    float softmax_scale      = 0.f;
    __nv_bfloat16* ring      = nullptr;
    __nv_bfloat16* out       = nullptr; // [block, heads, head_dim], after inverse rope
    void* workspace          = nullptr;
    std::size_t workspace_bytes = 0;
};
[[nodiscard]] std::size_t dspark_workspace_bytes(int main_n, int block, int heads, int head_dim,
                                                 int window) noexcept;
void dspark_attention(const DSparkArgs& args, cudaStream_t stream);

// Cache rows are plain BF16, already quant-dequanted. Bytes for one sequence.
[[nodiscard]] inline std::size_t window_ring_bytes(int window, int head_dim) noexcept {
    return static_cast<std::size_t>(window) * static_cast<std::size_t>(head_dim) * sizeof(__nv_bfloat16);
}
[[nodiscard]] inline std::size_t compress_cache_bytes(int capacity, int head_dim) noexcept {
    return static_cast<std::size_t>(capacity) * static_cast<std::size_t>(head_dim) *
           sizeof(__nv_bfloat16);
}
[[nodiscard]] inline std::size_t index_cache_bytes(int capacity, int index_dim) noexcept {
    return static_cast<std::size_t>(capacity) * static_cast<std::size_t>(index_dim) *
           sizeof(__nv_bfloat16);
}
[[nodiscard]] inline std::size_t compressor_state_floats(int ratio, int head_dim) noexcept {
    return static_cast<std::size_t>(ratio) * static_cast<std::size_t>(head_dim) * 2u;
}

} // namespace ninfer::models::deepseek_v41::kernels
