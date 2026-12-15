#include "models/deepseek_v41/kernels/attention/attention.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

using ninfer::models::deepseek_v41::kernels::CompressCacheArgs;
using ninfer::models::deepseek_v41::kernels::CompressPoolArgs;
using ninfer::models::deepseek_v41::kernels::CompressState;
using ninfer::models::deepseek_v41::kernels::DSparkArgs;
using ninfer::models::deepseek_v41::kernels::IndexKeyArgs;
using ninfer::models::deepseek_v41::kernels::IndexerArgs;
using ninfer::models::deepseek_v41::kernels::RopeTableSpec;
using ninfer::models::deepseek_v41::kernels::SparseAttnArgs;
using ninfer::models::deepseek_v41::kernels::WindowFinalizeArgs;
using ninfer::models::deepseek_v41::kernels::build_rope_table;
using ninfer::models::deepseek_v41::kernels::clear_compressor_state;
using ninfer::models::deepseek_v41::kernels::compress_cache_append;
using ninfer::models::deepseek_v41::kernels::compress_cache_bytes;
using ninfer::models::deepseek_v41::kernels::compress_pool;
using ninfer::models::deepseek_v41::kernels::compressor_state_floats;
using ninfer::models::deepseek_v41::kernels::dspark_attention;
using ninfer::models::deepseek_v41::kernels::dspark_workspace_bytes;
using ninfer::models::deepseek_v41::kernels::index_cache_bytes;
using ninfer::models::deepseek_v41::kernels::index_key_append;
using ninfer::models::deepseek_v41::kernels::indexer;
using ninfer::models::deepseek_v41::kernels::indexer_workspace_bytes;
using ninfer::models::deepseek_v41::kernels::sparse_attention;
using ninfer::models::deepseek_v41::kernels::sparse_workspace_bytes;
using ninfer::models::deepseek_v41::kernels::window_kv_finalize;
using ninfer::models::deepseek_v41::kernels::window_ring_bytes;

namespace {

struct Buf {
    void* p = nullptr;
    explicit Buf(std::size_t bytes) {
        if (bytes && cudaMalloc(&p, bytes) != cudaSuccess) { p = nullptr; }
        else if (p) { cudaMemset(p, 0, bytes); }
    }
    ~Buf() { if (p) { cudaFree(p); } }
    template <class T> T* as() { return static_cast<T*>(p); }
};

float elapsed_ms(void (*launch)(void*, cudaStream_t), void* ctx, int warm, int iters) {
    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) { return -1.f; }
    for (int i = 0; i < warm; ++i) { launch(ctx, stream); }
    const cudaError_t warm_err = cudaStreamSynchronize(stream);
    if (warm_err != cudaSuccess) {
        std::cout << "warmup failed " << cudaGetErrorString(warm_err) << "\n";
        cudaGetLastError();
        cudaStreamDestroy(stream);
        return -1.f;
    }
    cudaGraph_t graph = nullptr;
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) != cudaSuccess) {
        std::cout << "capture begin failed\n";
        cudaStreamDestroy(stream);
        return -1.f;
    }
    launch(ctx, stream);
    if (cudaStreamEndCapture(stream, &graph) != cudaSuccess) {
        std::cout << "capture end failed\n";
        cudaStreamDestroy(stream);
        return -1.f;
    }
    cudaGraphExec_t exec = nullptr;
    if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) {
        std::cout << "graph instantiate failed\n";
        cudaGraphDestroy(graph);
        cudaStreamDestroy(stream);
        return -1.f;
    }
    for (int i = 0; i < 2; ++i) { cudaGraphLaunch(exec, stream); }
    cudaStreamSynchronize(stream);
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a, stream);
    for (int i = 0; i < iters; ++i) { cudaGraphLaunch(exec, stream); }
    cudaEventRecord(b, stream);
    cudaEventSynchronize(b);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    return ms / static_cast<float>(iters);
}

struct AttnCtx { SparseAttnArgs args; };
void launch_attn(void* raw, cudaStream_t stream) {
    sparse_attention(static_cast<AttnCtx*>(raw)->args, stream);
}
struct IndexCtx { IndexerArgs args; };
void fill_buf(void* p, int n) {
    if (p == nullptr || n <= 0) { return; }
    std::vector<std::uint16_t> host(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        const float v = static_cast<float>((i * 17 + 3) % 251) * (1.f / 125.f) - 1.f;
        std::uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        host[static_cast<std::size_t>(i)] = static_cast<std::uint16_t>(bits >> 16);
    }
    cudaMemcpy(p, host.data(), host.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice);
}

void launch_index(void* raw, cudaStream_t stream) { indexer(static_cast<IndexCtx*>(raw)->args, stream); }
struct DsCtx { DSparkArgs args; };
void launch_ds(void* raw, cudaStream_t stream) { dspark_attention(static_cast<DsCtx*>(raw)->args, stream); }

struct LayerCtx {
    WindowFinalizeArgs win;
    CompressPoolArgs pool;
    IndexKeyArgs keys;
    IndexerArgs index;
    CompressCacheArgs append;
    SparseAttnArgs attn;
    bool compress = false;
    bool index_key = false;
    bool run_index = false;
};
void launch_layer(void* raw, cudaStream_t stream) {
    auto* c = static_cast<LayerCtx*>(raw);
    window_kv_finalize(c->win, stream);
    if (c->compress) {
        compress_pool(c->pool, stream);
        if (c->index_key) { index_key_append(c->keys, stream); }
        compress_cache_append(c->append, stream);
    }
    if (c->run_index) { indexer(c->index, stream); }
    sparse_attention(c->attn, stream);
}

} // namespace

int main() {
    constexpr int kHeads = 64, kDim = 512, kRope = 64, kWindow = 128, kTopk = 512;
    constexpr int kIh = 32, kIdim = 128;
    RopeTableSpec spec;
    spec.rope_dim = kRope;
    spec.seq_len = 512 * 1024;
    spec.base = 160000.f;
    spec.original_seq_len = 65536;
    spec.factor = 16.f;
    spec.beta_fast = 32.f;
    spec.beta_slow = 1.f;
    std::vector<float> table(static_cast<std::size_t>(spec.seq_len) * kRope);
    build_rope_table(spec, table.data());
    Buf rope(table.size() * 4);
    cudaMemcpy(rope.p, table.data(), table.size() * 4, cudaMemcpyHostToDevice);
    const float scale = static_cast<float>(1.0 / std::sqrt(512.0));
    Buf q(static_cast<std::size_t>(8) * kHeads * kDim * 2);
    Buf sink(kHeads * sizeof(float));
    Buf ring(window_ring_bytes(kWindow, kDim));
    Buf cache(compress_cache_bytes(512 * 1024, kDim));
    Buf idx(static_cast<std::size_t>(8) * kTopk * sizeof(std::int32_t));
    std::vector<std::int32_t> host_idx(static_cast<std::size_t>(8) * kTopk);
    for (int qy = 0; qy < 8; ++qy) {
        for (int i = 0; i < kTopk; ++i) { host_idx[qy * kTopk + i] = (i * 17 + qy) % (256 * 1024); }
    }
    cudaMemcpy(idx.p, host_idx.data(), host_idx.size() * 4, cudaMemcpyHostToDevice);
    const int slots = kWindow + kTopk;
    Buf scores(sparse_workspace_bytes(8, kHeads, slots, kDim));
    AttnCtx decode;
    decode.args.q = q.as<__nv_bfloat16>();
    decode.args.out = q.as<__nv_bfloat16>();
    decode.args.heads = kHeads;
    decode.args.head_dim = kDim;
    decode.args.sink = sink.as<float>();
    decode.args.softmax_scale = scale;
    decode.args.window = kWindow;
    decode.args.offset = kWindow;
    decode.args.ring = ring.as<__nv_bfloat16>();
    decode.args.compress_kv = cache.as<__nv_bfloat16>();
    decode.args.compress_idx = idx.as<std::int32_t>();
    decode.args.compress_topk = kTopk;
    decode.args.rope = rope.as<float>();
    decode.args.rope_dim = kRope;
    decode.args.rope_on_q = true;
    decode.args.workspace = scores.p;
    decode.args.workspace_bytes = sparse_workspace_bytes(8, kHeads, slots, kDim);
    for (int n : {1, 6}) {
        decode.args.n = n;
        decode.args.start_pos = 128 * 1024;
        const float ms = elapsed_ms(launch_attn, &decode, 10, 50);
        std::cout << "decode attention n=" << n << " slots=" << slots << " " << ms * 1000.f << " us\n";
    }

    Buf main_w(kDim * 2), block_w(5 * kDim * 2), block_q(5ull * kHeads * kDim * 2);
    Buf dswork(dspark_workspace_bytes(1, 5, kHeads, kDim, kWindow));
    Buf norm(kDim * sizeof(float));
    std::vector<float> ones(kDim, 1.f);
    cudaMemcpy(norm.p, ones.data(), ones.size() * 4, cudaMemcpyHostToDevice);
    DsCtx ds;
    ds.args.main_wkv = main_w.as<__nv_bfloat16>();
    ds.args.main_n = 1;
    ds.args.start_pos = 4096;
    ds.args.block_wkv = block_w.as<__nv_bfloat16>();
    ds.args.block_q = block_q.as<__nv_bfloat16>();
    ds.args.block = 5;
    ds.args.heads = kHeads;
    ds.args.head_dim = kDim;
    ds.args.rope_dim = kRope;
    ds.args.window = kWindow;
    ds.args.norm_weight = norm.as<float>();
    ds.args.eps = 1e-20f;
    ds.args.rope = rope.as<float>();
    ds.args.sink = sink.as<float>();
    ds.args.softmax_scale = scale;
    ds.args.ring = ring.as<__nv_bfloat16>();
    ds.args.out = block_q.as<__nv_bfloat16>();
    ds.args.workspace = dswork.p;
    ds.args.workspace_bytes = dspark_workspace_bytes(1, 5, kHeads, kDim, kWindow);
    std::cout << "dspark block 5 " << elapsed_ms(launch_ds, &ds, 10, 50) * 1000.f << " us\n";

    constexpr int kChunk = 4096;
    Buf pre_q(static_cast<std::size_t>(kChunk) * kHeads * kDim * 2);
    Buf pre_out(static_cast<std::size_t>(kChunk) * kHeads * kDim * 2);
    Buf pre_idx(static_cast<std::size_t>(kChunk) * kTopk * sizeof(std::int32_t));
    std::vector<std::int32_t> pre_host(static_cast<std::size_t>(kChunk) * kTopk);
    for (std::size_t i = 0; i < pre_host.size(); ++i) { pre_host[i] = static_cast<int>(i % 8192); }
    cudaMemcpy(pre_idx.p, pre_host.data(), pre_host.size() * 4, cudaMemcpyHostToDevice);
    Buf pre_work(sparse_workspace_bytes(kChunk, kHeads, slots, kDim));
    AttnCtx pre;
    pre.args.q = pre_q.as<__nv_bfloat16>();
    pre.args.out = pre_out.as<__nv_bfloat16>();
    pre.args.n = kChunk;
    pre.args.heads = kHeads;
    pre.args.head_dim = kDim;
    pre.args.sink = sink.as<float>();
    pre.args.softmax_scale = scale;
    pre.args.start_pos = 0;
    pre.args.window = kWindow;
    pre.args.offset = kWindow;
    pre.args.ring = ring.as<__nv_bfloat16>();
    pre.args.chunk_kv = nullptr;
    pre.args.compress_kv = cache.as<__nv_bfloat16>();
    pre.args.compress_idx = pre_idx.as<std::int32_t>();
    pre.args.compress_topk = kTopk;
    pre.args.workspace = pre_work.p;
    pre.args.workspace_bytes = sparse_workspace_bytes(kChunk, kHeads, slots, kDim);
    // n > 16 is the prefill kernel in sparse_prefill.cu. Timing it here is that
    // owner's measurement, and a fault there sticks to the context.
    std::cout << "prefill sparse n=" << kChunk << " slots=" << slots
              << " skipped (n>16 dispatch)\n";
    (void)pre;

    Buf ik(index_cache_bytes(512 * 1024, kIdim));
    Buf iq(static_cast<std::size_t>(kIh) * kIdim * 2);
    Buf iw(kIh * 2);
    Buf itop(kTopk * sizeof(std::int32_t));
    Buf iwork(indexer_workspace_bytes(1, kIh, kIdim, 512 * 1024));
    if (iwork.p == nullptr || ik.p == nullptr) {
        std::cout << "indexer allocation failed\n";
        return 1;
    }
    // Spread scores across histogram bins. A zeroed cache collapses into one bin.
    fill_buf(ik.p, 512 * 1024 * kIdim);
    fill_buf(iq.p, kIh * kIdim);
    fill_buf(iw.p, kIh);
    fill_buf(q.p, 8 * kHeads * kDim);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::cout << "fill failed\n";
        return 1;
    }
    IndexCtx ix;
    ix.args.q = iq.as<__nv_bfloat16>();
    ix.args.weights = iw.as<__nv_bfloat16>();
    ix.args.weight_scale = 1.f / 64.f;
    ix.args.n = 1;
    ix.args.index_heads = kIh;
    ix.args.index_dim = kIdim;
    ix.args.rope_dim = kRope;
    ix.args.ratio = 1;
    ix.args.index_topk = kTopk;
    ix.args.offset = kWindow;
    ix.args.rope = rope.as<float>();
    ix.args.index_k = ik.as<__nv_bfloat16>();
    ix.args.topk_idx = itop.as<std::int32_t>();
    ix.args.topk = kTopk;
    ix.args.workspace = iwork.p;
    ix.args.workspace_bytes = indexer_workspace_bytes(1, kIh, kIdim, 512 * 1024);
    for (int width : {32 * 1024, 128 * 1024, 512 * 1024}) {
        ix.args.start_pos = width - 1;
        ix.args.use_candidates = false;
        const float ms = elapsed_ms(launch_index, &ix, 5, 20);
        std::cout << "indexer decode source positions " << width << " " << ms * 1000.f << " us\n";
    }
    for (int width : {32 * 1024, 128 * 1024, 512 * 1024}) {
        const int words = (width + 31) / 32;
        const int blocks = width / 8;
        const int keep = blocks < 2048 ? blocks : 2048;
        std::vector<std::uint32_t> mask(static_cast<std::size_t>(words), 0);
        for (int b = 0; b < keep; ++b) {
            const int block = static_cast<int>((static_cast<long long>(b) * blocks) / keep);
            for (int j = 0; j < 8; ++j) {
                const int s = block * 8 + j;
                if (s < width) { mask[s >> 5] |= 1u << (s & 31); }
            }
        }
        Buf maskb(mask.size() * 4);
        cudaMemcpy(maskb.p, mask.data(), mask.size() * 4, cudaMemcpyHostToDevice);
        ix.args.start_pos = width - 1;
        ix.args.use_candidates = true;
        ix.args.candidate_mask = maskb.as<std::uint32_t>();
        ix.args.mask_words = words;
        const float ms = elapsed_ms(launch_index, &ix, 5, 20);
        std::cout << "indexer decode candidate positions " << width << " kept " << (keep * 8) << " "
                  << ms * 1000.f << " us\n";
        ix.args.use_candidates = false;
        ix.args.candidate_mask = nullptr;
    }

    auto layer_us = [&](int context, int ratio, bool source, bool user, bool window_only) -> float {
        LayerCtx layer;
        layer.win.wkv = main_w.as<__nv_bfloat16>();
        layer.win.norm_weight = norm.as<float>();
        layer.win.eps = 1e-20f;
        layer.win.n = 1;
        layer.win.head_dim = kDim;
        layer.win.rope_dim = kRope;
        layer.win.start_pos = context - 1;
        layer.win.window = kWindow;
        layer.win.rope = rope.as<float>();
        layer.win.rows = main_w.as<__nv_bfloat16>();
        layer.win.ring = ring.as<__nv_bfloat16>();
        layer.win.commit_ring = true;
        layer.attn = decode.args;
        layer.attn.n = 1;
        layer.attn.start_pos = context - 1;
        layer.attn.compress_topk = window_only ? 0 : kTopk;
        layer.attn.workspace_bytes = sparse_workspace_bytes(1, kHeads, kWindow + layer.attn.compress_topk, kDim);
        if (source) {
            Buf state(compressor_state_floats(ratio, kDim) * sizeof(float));
            CompressState st{state.as<float>(), state.as<float>() + static_cast<std::size_t>(ratio) * kDim,
                             ratio, kDim};
            clear_compressor_state(st, nullptr);
            Buf kvf(kDim * sizeof(float)), sf(kDim * sizeof(float));
            layer.compress = true;
            layer.pool.kv_f32 = kvf.as<float>();
            layer.pool.score_f32 = sf.as<float>();
            layer.pool.norm_weight = norm.as<float>();
            layer.pool.eps = 1e-20f;
            layer.pool.n = 1;
            layer.pool.head_dim = kDim;
            layer.pool.ratio = ratio;
            layer.pool.start_pos = ratio > 1 ? 1 : 0;
            layer.pool.state = st;
            layer.pool.wkv_bf16 = main_w.as<__nv_bfloat16>();
            layer.pool.latent = main_w.as<__nv_bfloat16>();
            layer.index_key = true;
            layer.keys.wk_latent = iq.as<__nv_bfloat16>();
            layer.keys.norm_weight = norm.as<float>();
            layer.keys.eps = 1e-20f;
            layer.keys.count = 1;
            layer.keys.index_dim = kIdim;
            layer.keys.rope_dim = kRope;
            layer.keys.group_base = 0;
            layer.keys.ratio = ratio;
            layer.keys.rope = rope.as<float>();
            layer.keys.cache = ik.as<__nv_bfloat16>();
            layer.append.latent = main_w.as<__nv_bfloat16>();
            layer.append.count = 1;
            layer.append.head_dim = kDim;
            layer.append.rope_dim = kRope;
            layer.append.group_base = 0;
            layer.append.ratio = ratio;
            layer.append.rope = rope.as<float>();
            layer.append.cache = cache.as<__nv_bfloat16>();
            layer.run_index = true;
            layer.index = ix.args;
            layer.index.start_pos = context - 1;
            layer.index.ratio = ratio;
            layer.index.use_candidates = false;
            // The pool state lives in this frame; time a copy that owns it via the launch below.
            const float ms = elapsed_ms(launch_layer, &layer, 3, 10);
            std::cout << "layer ratio " << ratio << " kv+index source context " << context << " "
                      << ms * 1000.f << " us\n";
            return ms * 1000.f;
        }
        layer.run_index = user;
        if (user) {
            layer.index = ix.args;
            layer.index.start_pos = context - 1;
            layer.index.ratio = 1;
            layer.index.use_candidates = true;
            const int words = (context + 31) / 32;
            const int blocks = context / 8;
            const int keep = blocks < 2048 ? blocks : 2048;
            std::vector<std::uint32_t> mask(static_cast<std::size_t>(words), 0);
            for (int b = 0; b < keep; ++b) {
                const int block = static_cast<int>((static_cast<long long>(b) * blocks) / keep);
                for (int j = 0; j < 8; ++j) {
                    const int s = block * 8 + j;
                    if (s < context) { mask[s >> 5] |= 1u << (s & 31); }
                }
            }
            Buf maskb(mask.size() * 4);
            cudaMemcpy(maskb.p, mask.data(), mask.size() * 4, cudaMemcpyHostToDevice);
            layer.index.candidate_mask = maskb.as<std::uint32_t>();
            layer.index.mask_words = words;
            const float ms = elapsed_ms(launch_layer, &layer, 3, 10);
            std::cout << "layer ratio 1 candidate user context " << context << " " << ms * 1000.f
                      << " us\n";
            return ms * 1000.f;
        }
        const float ms = elapsed_ms(launch_layer, &layer, 5, 20);
        std::cout << (window_only ? "layer window-only context " : "layer consumer context ")
                  << context << " " << ms * 1000.f << " us\n";
        return ms * 1000.f;
    };
    const float window = layer_us(128 * 1024, 0, false, false, true);
    const float consumer = layer_us(128 * 1024, 1, false, false, false);
    const float ratio2 = layer_us(128 * 1024, 2, true, false, false);
    const float ratio1 = layer_us(128 * 1024, 1, true, false, false);
    const float candidate = layer_us(128 * 1024, 1, false, true, false);
    // MODEL.md: 2 window, 15+15 consumers, 3 ratio-2 sources, 1 ratio-1 source, 4 candidate indexers.
    const float token = 2.f * window + 30.f * consumer + 3.f * ratio2 + ratio1 + 4.f * candidate;
    std::cout << "40-layer attention per token at 128k context " << token / 1000.f << " ms\n";
    std::cout << "launches window/consumer 2, ratio-2 source 10, ratio-1 source 10, candidate indexer 8\n";
    return 0;
}
