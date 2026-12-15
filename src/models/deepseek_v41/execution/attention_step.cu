#include "models/deepseek_v41/execution/attention_step.h"

#include "models/deepseek_v41/execution/elem.h"
#include "models/deepseek_v41/kernels/core/launch.h"
#include "models/deepseek_v41/kernels/attention/attention.h"
#include "ops/linear/mx/mx_ops.h"

#include <cmath>
#include <stdexcept>

namespace ninfer::models::deepseek_v41 {
namespace {

float inv_sqrt(int dim) { return static_cast<float>(1.0 / std::sqrt(static_cast<double>(dim))); }

const KvSource& source_at(const SequenceState& state, int index) {
    if (index < 0 || index >= static_cast<int>(state.sources.size())) {
        throw std::invalid_argument("compressed KV source is missing");
    }
    return state.sources[static_cast<std::size_t>(index)];
}

void output_proj(const Config& cfg, const LayerWeights& layer, Memory& mem, const void* attn, void* out,
                 int n, cudaStream_t stream) {
    exec::linear_mxfp8(attn, n, layer.wo_a, cfg.o_groups, mem.wide, ops::mx::OutDType::BF16, mem.scratch,
                       stream);
    exec::linear_mxfp8(mem.wide, n, layer.wo_b, 1, out, ops::mx::OutDType::BF16, mem.scratch, stream);
}

} // namespace

void attention_main(const LoadedModel& model, SequenceState& state, int layer_index, const void* x, void* out,
                    int n, int start_pos, AttnCarry& carry, cudaStream_t stream) {
    const Config& cfg = model.config;
    const LayerWeights& layer = model.weights.layers[static_cast<std::size_t>(layer_index)];
    Memory& mem = state.memory;
    const float* rope = model.rope_for(layer_index);
    const bool decode = n == 1;

    exec::linear_mxfp8(x, n, layer.wkv, 1, mem.wkv, ops::mx::OutDType::BF16, mem.scratch, stream);
    kernels::WindowFinalizeArgs window;
    window.wkv = static_cast<const __nv_bfloat16*>(mem.wkv);
    window.norm_weight = static_cast<const float*>(layer.kv_norm);
    window.eps = cfg.rms_eps;
    window.n = n;
    window.head_dim = cfg.head_dim;
    window.rope_dim = cfg.rope_dim;
    window.start_pos = start_pos;
    window.window = cfg.window;
    window.rope = rope;
    window.rows = static_cast<__nv_bfloat16*>(mem.rows);
    window.ring = static_cast<__nv_bfloat16*>(state.rings[static_cast<std::size_t>(layer_index)]);
    window.commit_ring = decode;
    save_ring_preimage(state, layer_index, start_pos, n, cfg.window, cfg.head_dim, stream);
    kernels::window_kv_finalize(window, stream);

    exec::linear_mxfp8(x, n, layer.wq_a, 1, mem.qr, ops::mx::OutDType::BF16, mem.scratch, stream);
    kernels::rmsnorm(mem.qr, layer.q_norm, cfg.rms_eps, mem.qr, n, cfg.q_lora, stream);
    exec::linear_mxfp8(mem.qr, n, layer.wq_b, 1, mem.q, ops::mx::OutDType::BF16, mem.scratch, stream);

    const int ratio = layer.ratio;
    int topk_width = carry.topk_width;
    const __nv_bfloat16* compress = nullptr;
    if (ratio > 0) {
        const int src = cfg.kv_source_index(layer_index);
        KvSource& kv = const_cast<KvSource&>(source_at(state, src));
        compress = static_cast<const __nv_bfloat16*>(kv.compress);
        const int completed = kernels::compress_completed(start_pos, n, ratio);
        if (layer.kv_source) {
            kernels::CompressPoolArgs pool;
            pool.norm_weight = static_cast<const float*>(layer.comp_norm);
            pool.eps = cfg.rms_eps;
            pool.n = n;
            pool.head_dim = cfg.head_dim;
            pool.ratio = ratio;
            pool.start_pos = start_pos;
            pool.latent = static_cast<__nv_bfloat16*>(mem.latent);
            pool.state.kv = kv.kv_state;
            pool.state.score = kv.score_state;
            pool.state.ratio = ratio;
            pool.state.head_dim = cfg.head_dim;
            if (ratio <= 1) {
                exec::linear_bf16(x, n, layer.comp_wkv, cfg.head_dim, cfg.hidden, mem.wide, false, stream);
                pool.wkv_bf16 = static_cast<const __nv_bfloat16*>(mem.wide);
            } else {
                exec::linear_bf16(x, n, layer.comp_wkv, cfg.head_dim, cfg.hidden, mem.fp32_a, true, stream);
                exec::linear_bf16(x, n, layer.comp_wgate, cfg.head_dim, cfg.hidden, mem.fp32_b, true, stream);
                pool.kv_f32 = mem.fp32_a;
                pool.score_f32 = mem.fp32_b;
                capture_compressor_state(state, src, start_pos, n, mem.fp32_a, mem.fp32_b,
                                        static_cast<const float*>(layer.comp_norm), cfg.rms_eps, cfg.head_dim,
                                        ratio, stream);
            }
            kernels::compress_pool(pool, stream);
            if (layer.index_wk != nullptr && completed > 0) {
                exec::linear_bf16(mem.latent, completed, layer.index_wk, cfg.index_dim, cfg.head_dim, mem.wk,
                                  false, stream);
                kernels::IndexKeyArgs keys;
                keys.wk_latent = static_cast<const __nv_bfloat16*>(mem.wk);
                keys.norm_weight = static_cast<const float*>(layer.index_k_norm);
                keys.eps = cfg.rms_eps;
                keys.count = completed;
                keys.index_dim = cfg.index_dim;
                keys.rope_dim = cfg.rope_dim;
                keys.group_base = kernels::compress_group_base(start_pos, ratio);
                keys.ratio = ratio;
                keys.rope = rope;
                keys.cache = static_cast<__nv_bfloat16*>(kv.index_k);
                kernels::index_key_append(keys, stream);
            }
        }
        const int compress_len = kernels::compress_len_end(start_pos, n, ratio);
        if (layer.index_source && compress_len > 0) {
            exec::linear_mxfp8(mem.qr, n, layer.index_wq_b, 1, mem.index_q, ops::mx::OutDType::BF16, mem.scratch,
                               stream);
            exec::linear_bf16(x, n, layer.index_weights, cfg.index_heads, cfg.hidden, mem.index_w, false, stream);
            const int words = kernels::candidate_mask_words(compress_len);
            kernels::IndexerArgs index;
            index.q = static_cast<const __nv_bfloat16*>(mem.index_q);
            index.weights = static_cast<const __nv_bfloat16*>(mem.index_w);
            index.weight_scale = inv_sqrt(cfg.index_dim) * inv_sqrt(cfg.index_heads);
            index.n = n;
            index.index_heads = cfg.index_heads;
            index.index_dim = cfg.index_dim;
            index.rope_dim = cfg.rope_dim;
            index.start_pos = start_pos;
            index.ratio = ratio;
            index.index_topk = cfg.index_topk;
            index.rope = rope;
            index.index_k = static_cast<const __nv_bfloat16*>(source_at(state, src).index_k);
            index.write_candidates = layer.candidate_source;
            index.use_candidates = layer.use_candidates && carry.mask_valid;
            index.candidate_mask = index.use_candidates ? mem.candidates : nullptr;
            index.candidate_mask_out = layer.candidate_source ? mem.candidates : nullptr;
            if (index.use_candidates && words != carry.mask_words) {
                throw std::invalid_argument("candidate mask width does not match this layer's compress length");
            }
            index.mask_words = (layer.candidate_source || index.use_candidates) ? words : 0;
            index.candidate_topk_blocks = cfg.candidate_topk_blocks;
            index.candidate_block_size = cfg.candidate_block_size;
            index.topk_idx = mem.topk;
            index.workspace = mem.scratch;
            index.workspace_bytes = mem.scratch_bytes;
            kernels::indexer(index, stream);
            topk_width = kernels::indexer_topk_width(start_pos, n, ratio, cfg.index_topk);
            if (layer.candidate_source) {
                carry.mask_words = words;
                carry.mask_valid = true;
            }
        } else if (!layer.index_source) {
            topk_width = carry.topk_width;
        } else {
            topk_width = 0;
        }
        if (layer.kv_source && completed > 0) {
            kernels::CompressCacheArgs cache;
            cache.latent = static_cast<const __nv_bfloat16*>(mem.latent);
            cache.count = completed;
            cache.head_dim = cfg.head_dim;
            cache.rope_dim = cfg.rope_dim;
            cache.group_base = kernels::compress_group_base(start_pos, ratio);
            cache.ratio = ratio;
            cache.rope = rope;
            cache.cache = static_cast<__nv_bfloat16*>(kv.compress);
            kernels::compress_cache_append(cache, stream);
        }
        carry.topk_width = topk_width;
    }

    kernels::RopeApplyArgs query;
    query.x = static_cast<const __nv_bfloat16*>(mem.q);
    query.y = static_cast<__nv_bfloat16*>(mem.q);
    query.n = n;
    query.heads = cfg.heads;
    query.head_dim = cfg.head_dim;
    query.rope_dim = cfg.rope_dim;
    query.start_pos = start_pos;
    query.rope = rope;
    kernels::apply_rope(query, stream);

    kernels::SparseAttnArgs sparse;
    sparse.q = static_cast<const __nv_bfloat16*>(mem.q);
    sparse.out = static_cast<__nv_bfloat16*>(mem.attn_out);
    sparse.n = n;
    sparse.heads = cfg.heads;
    sparse.head_dim = cfg.head_dim;
    sparse.sink = layer.sink;
    sparse.softmax_scale = inv_sqrt(cfg.head_dim);
    sparse.start_pos = start_pos;
    sparse.window = cfg.window;
    sparse.ring = static_cast<const __nv_bfloat16*>(state.rings[static_cast<std::size_t>(layer_index)]);
    sparse.workspace = mem.scratch;
    sparse.workspace_bytes = mem.scratch_bytes;
    if (!decode) { sparse.chunk_kv = static_cast<const __nv_bfloat16*>(mem.rows); }
    if (ratio > 0) {
        sparse.compress_kv = compress;
        sparse.compress_idx = mem.topk;
        sparse.compress_topk = topk_width;
    }
    kernels::sparse_attention(sparse, stream);

    kernels::RopeApplyArgs inverse = query;
    inverse.x = static_cast<const __nv_bfloat16*>(mem.attn_out);
    inverse.y = static_cast<__nv_bfloat16*>(mem.attn_out);
    inverse.inverse = true;
    kernels::apply_rope(inverse, stream);
    if (!decode) {
        kernels::window_ring_commit(static_cast<const __nv_bfloat16*>(mem.rows), start_pos, n,
                                    static_cast<__nv_bfloat16*>(state.rings[static_cast<std::size_t>(layer_index)]),
                                    cfg.window, cfg.head_dim, stream);
    }
    output_proj(cfg, layer, mem, mem.attn_out, out, n, stream);
}

void attention_dspark(const LoadedModel& model, SequenceState& state, int layer_index, const void* x,
                      const void* main_x, void* out, int n, int main_n, int start_pos, bool seed_only,
                      cudaStream_t stream) {
    const Config& cfg = model.config;
    const LayerWeights& layer = model.weights.layers[static_cast<std::size_t>(layer_index)];
    Memory& mem = state.memory;
    const float* rope = model.rope_for(layer_index);
    exec::linear_mxfp8(main_x, main_n, layer.wkv, 1, mem.wkv, ops::mx::OutDType::BF16, mem.scratch, stream);
    const void* block_q = nullptr;
    const void* block_wkv = nullptr;
    if (!seed_only) {
        exec::linear_mxfp8(x, n, layer.wq_a, 1, mem.qr, ops::mx::OutDType::BF16, mem.scratch, stream);
        kernels::rmsnorm(mem.qr, layer.q_norm, cfg.rms_eps, mem.qr, n, cfg.q_lora, stream);
        exec::linear_mxfp8(mem.qr, n, layer.wq_b, 1, mem.q, ops::mx::OutDType::BF16, mem.scratch, stream);
        exec::linear_mxfp8(x, n, layer.wkv, 1, mem.rows, ops::mx::OutDType::BF16, mem.scratch, stream);
        block_q = mem.q;
        block_wkv = mem.rows;
    }
    // Same steps as the main sparse attention, on the draft block.
    auto* scratch = static_cast<unsigned char*>(mem.scratch);
    std::size_t at = 0;
    auto take = [&](std::size_t bytes) -> void* {
        at = (at + 255u) & ~std::size_t{255};
        if (scratch == nullptr || at + bytes > mem.scratch_bytes) {
            throw std::invalid_argument("dspark workspace is short");
        }
        void* p = scratch + at;
        at += bytes;
        return p;
    };
    auto* main_rows = static_cast<__nv_bfloat16*>(
        take(static_cast<std::size_t>(main_n) * cfg.head_dim * sizeof(__nv_bfloat16)));
    kernels::WindowFinalizeArgs main;
    main.wkv         = static_cast<const __nv_bfloat16*>(mem.wkv);
    main.norm_weight = static_cast<const float*>(layer.kv_norm);
    main.eps         = cfg.rms_eps;
    main.n           = main_n;
    main.head_dim    = cfg.head_dim;
    main.rope_dim    = cfg.rope_dim;
    main.start_pos   = start_pos;
    main.window      = cfg.window;
    main.rope        = rope;
    main.rows        = main_rows;
    main.ring        = static_cast<__nv_bfloat16*>(state.rings[static_cast<std::size_t>(layer_index)]);
    main.commit_ring = true;
    kernels::window_kv_finalize(main, stream);
    if (seed_only || n <= 0) { return; }

    auto* block_rows = static_cast<__nv_bfloat16*>(
        take(static_cast<std::size_t>(n) * cfg.head_dim * sizeof(__nv_bfloat16)));
    kernels::WindowFinalizeArgs block;
    block.wkv         = static_cast<const __nv_bfloat16*>(block_wkv);
    block.norm_weight = static_cast<const float*>(layer.kv_norm);
    block.eps         = cfg.rms_eps;
    block.n           = n;
    block.head_dim    = cfg.head_dim;
    block.rope_dim    = cfg.rope_dim;
    block.start_pos   = start_pos + main_n;
    block.window      = cfg.window;
    block.rope        = rope;
    block.rows        = block_rows;
    block.commit_ring = false;
    kernels::window_kv_finalize(block, stream);

    const int slots = cfg.window + n;
    const std::size_t sparse_bytes = kernels::sparse_workspace_bytes(n, cfg.heads, slots, 0);
    kernels::SparseAttnArgs sparse;
    sparse.q               = static_cast<const __nv_bfloat16*>(block_q);
    sparse.out             = static_cast<__nv_bfloat16*>(mem.attn_out);
    sparse.n               = n;
    sparse.heads           = cfg.heads;
    sparse.head_dim        = cfg.head_dim;
    sparse.sink            = layer.sink;
    sparse.softmax_scale   = inv_sqrt(cfg.head_dim);
    sparse.start_pos       = start_pos;
    sparse.window          = cfg.window;
    sparse.ring            = main.ring;
    sparse.block_kv        = block_rows;
    sparse.block_rows      = n;
    sparse.rope            = rope;
    sparse.rope_dim        = cfg.rope_dim;
    sparse.rope_on_q       = true;
    sparse.query_pos       = start_pos + main_n;
    sparse.workspace       = take(sparse_bytes);
    sparse.workspace_bytes = sparse_bytes;
    kernels::sparse_attention(sparse, stream);
    output_proj(cfg, layer, mem, mem.attn_out, out, n, stream);
}

} // namespace ninfer::models::deepseek_v41
