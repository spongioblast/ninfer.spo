#include "models/deepseek_v41/kernels/attention/attention.h"

#include "core/device.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::models::deepseek_v41::kernels {
namespace {

std::size_t align256(std::size_t n) { return (n + 255u) & ~std::size_t{255}; }

struct Cursor {
    unsigned char* base = nullptr;
    std::size_t cap = 0, at = 0;
    void* take(std::size_t bytes) {
        at = align256(at);
        if (base == nullptr || at + bytes > cap) { throw std::invalid_argument("dspark workspace is short"); }
        void* p = base + at;
        at += bytes;
        return p;
    }
};

} // namespace

std::size_t dspark_workspace_bytes(int main_n, int block, int heads, int head_dim, int window) noexcept {
    const int slots = window + block;
    std::size_t bytes = 0;
    const auto add = [&](std::size_t n) { bytes = align256(bytes) + n; };
    add(static_cast<std::size_t>(main_n) * head_dim * sizeof(__nv_bfloat16));
    add(static_cast<std::size_t>(block) * head_dim * sizeof(__nv_bfloat16));
    add(sparse_workspace_bytes(block, heads, slots, head_dim));
    return align256(bytes);
}

void dspark_attention(const DSparkArgs& args, cudaStream_t stream) {
    if (args.main_n <= 0) { return; }
    Cursor cur{static_cast<unsigned char*>(args.workspace), args.workspace_bytes, 0};
    auto* main_rows = static_cast<__nv_bfloat16*>(
        cur.take(static_cast<std::size_t>(args.main_n) * args.head_dim * sizeof(__nv_bfloat16)));
    WindowFinalizeArgs main;
    main.wkv          = args.main_wkv;
    main.norm_weight  = args.norm_weight;
    main.eps          = args.eps;
    main.n            = args.main_n;
    main.head_dim     = args.head_dim;
    main.rope_dim     = args.rope_dim;
    main.start_pos    = args.start_pos;
    main.window       = args.window;
    main.rope         = args.rope;
    main.rows         = main_rows;
    main.ring         = args.ring;
    main.commit_ring  = true;
    window_kv_finalize(main, stream);
    if (args.start_pos == 0 || args.block <= 0) { return; }

    auto* block_rows = static_cast<__nv_bfloat16*>(
        cur.take(static_cast<std::size_t>(args.block) * args.head_dim * sizeof(__nv_bfloat16)));
    WindowFinalizeArgs block;
    block.wkv         = args.block_wkv;
    block.norm_weight = args.norm_weight;
    block.eps         = args.eps;
    block.n           = args.block;
    block.head_dim    = args.head_dim;
    block.rope_dim    = args.rope_dim;
    block.start_pos   = args.start_pos + args.main_n;
    block.window      = args.window;
    block.rope        = args.rope;
    block.rows        = block_rows;
    block.commit_ring = false;
    window_kv_finalize(block, stream);

    const int slots = args.window + args.block;
    auto* scratch   = cur.take(sparse_workspace_bytes(args.block, args.heads, slots, args.head_dim));
    SparseAttnArgs attn;
    attn.q               = args.block_q;
    attn.out             = args.out;
    attn.n               = args.block;
    attn.heads           = args.heads;
    attn.head_dim        = args.head_dim;
    attn.sink            = args.sink;
    attn.softmax_scale   = args.softmax_scale;
    attn.start_pos       = args.start_pos;
    attn.window          = args.window;
    attn.ring            = args.ring;
    attn.block_kv        = block_rows;
    attn.block_rows      = args.block;
    attn.rope            = args.rope;
    attn.rope_dim        = args.rope_dim;
    attn.rope_on_q       = true;
    attn.query_pos       = args.start_pos + args.main_n;
    attn.workspace       = scratch;
    attn.workspace_bytes = sparse_workspace_bytes(args.block, args.heads, slots, args.head_dim);
    sparse_attention(attn, stream);
}

} // namespace ninfer::models::deepseek_v41::kernels
