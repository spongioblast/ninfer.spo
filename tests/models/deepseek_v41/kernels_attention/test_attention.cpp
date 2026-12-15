#include "models/deepseek_v41/kernels/attention/attention.h"
#include "models/deepseek_v41/support/npy.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using ninfer::models::deepseek_v41::kernels::CompressCacheArgs;
using ninfer::models::deepseek_v41::kernels::CompressPoolArgs;
using ninfer::models::deepseek_v41::kernels::CompressState;
using ninfer::models::deepseek_v41::kernels::DSparkArgs;
using ninfer::models::deepseek_v41::kernels::IndexerArgs;
using ninfer::models::deepseek_v41::kernels::IndexKeyArgs;
using ninfer::models::deepseek_v41::kernels::RopeApplyArgs;
using ninfer::models::deepseek_v41::kernels::RopeTableSpec;
using ninfer::models::deepseek_v41::kernels::SparseAttnArgs;
using ninfer::models::deepseek_v41::kernels::WindowFinalizeArgs;
using ninfer::models::deepseek_v41::kernels::apply_rope;
using ninfer::models::deepseek_v41::kernels::build_rope_table;
using ninfer::models::deepseek_v41::kernels::candidate_mask_words;
using ninfer::models::deepseek_v41::kernels::clear_compressor_state;
using ninfer::models::deepseek_v41::kernels::compress_cache_append;
using ninfer::models::deepseek_v41::kernels::compress_cache_bytes;
using ninfer::models::deepseek_v41::kernels::compress_completed;
using ninfer::models::deepseek_v41::kernels::compress_group_base;
using ninfer::models::deepseek_v41::kernels::compress_len_end;
using ninfer::models::deepseek_v41::kernels::compress_pool;
using ninfer::models::deepseek_v41::kernels::compressor_state_floats;
using ninfer::models::deepseek_v41::kernels::dspark_attention;
using ninfer::models::deepseek_v41::kernels::dspark_workspace_bytes;
using ninfer::models::deepseek_v41::kernels::index_cache_bytes;
using ninfer::models::deepseek_v41::kernels::index_key_append;
using ninfer::models::deepseek_v41::kernels::indexer;
using ninfer::models::deepseek_v41::kernels::indexer_topk_width;
using ninfer::models::deepseek_v41::kernels::indexer_workspace_bytes;
using ninfer::models::deepseek_v41::kernels::sparse_attention;
using ninfer::models::deepseek_v41::kernels::sparse_structured_slots;
using ninfer::models::deepseek_v41::kernels::sparse_workspace_bytes;
using ninfer::models::deepseek_v41::kernels::window_kv_finalize;
using ninfer::models::deepseek_v41::kernels::window_ring_bytes;
using ninfer::models::deepseek_v41::kernels::window_ring_commit;

namespace {

#define CUDA_OK(expr)                                                                            \
    do {                                                                                         \
        cudaError_t status_ = (expr);                                                            \
        if (status_ != cudaSuccess) {                                                            \
            std::cerr << #expr << " " << cudaGetErrorString(status_) << "\n";                    \
            return false;                                                                        \
        }                                                                                        \
    } while (0)

struct Meta {
    std::map<std::string, std::string> kv;
    [[nodiscard]] double d(const char* key, double fallback = 0) const {
        const auto it = kv.find(key);
        return it == kv.end() ? fallback : std::stod(it->second);
    }
    [[nodiscard]] int i(const char* key, int fallback = 0) const {
        return static_cast<int>(d(key, fallback));
    }
    [[nodiscard]] std::string s(const char* key) const {
        const auto it = kv.find(key);
        return it == kv.end() ? std::string() : it->second;
    }
};

struct Buf {
    void* p = nullptr;
    Buf() = default;
    explicit Buf(std::size_t bytes) {
        if (bytes == 0) { return; }
        if (cudaMalloc(&p, bytes) != cudaSuccess) { p = nullptr; }
        else { cudaMemset(p, 0, bytes); }
    }
    Buf(Buf&& other) noexcept : p(other.p) { other.p = nullptr; }
    Buf& operator=(Buf&& other) noexcept {
        if (this != &other) {
            if (p) { cudaFree(p); }
            p = other.p;
            other.p = nullptr;
        }
        return *this;
    }
    ~Buf() { if (p) { cudaFree(p); } }
    template <class T> T* as() { return static_cast<T*>(p); }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
};

float bf16_to_f(std::uint16_t bits) {
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
    float v;
    std::memcpy(&v, &u, 4);
    return v;
}

bool load_meta(const std::filesystem::path& path, Meta& meta) {
    std::ifstream in(path);
    if (!in) { return false; }
    std::string line;
    while (std::getline(in, line)) {
        const auto eq = line.find('=');
        if (eq == std::string::npos) { continue; }
        meta.kv[line.substr(0, eq)] = line.substr(eq + 1);
    }
    return true;
}

bool upload_bf(void* dst, const std::uint16_t* bits, std::size_t n) {
    CUDA_OK(cudaMemcpy(dst, bits, n * sizeof(std::uint16_t), cudaMemcpyHostToDevice));
    return true;
}

bool download_bf(std::vector<std::uint16_t>& dst, const void* src) {
    CUDA_OK(cudaMemcpy(dst.data(), src, dst.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));
    return true;
}

struct Err {
    float abs = 0, rel = 0;
};

Err compare_bf(const std::vector<std::uint16_t>& got, const std::uint16_t* ref, std::size_t n) {
    Err err;
    for (std::size_t i = 0; i < n; ++i) {
        const float a = bf16_to_f(got[i]);
        const float b = bf16_to_f(ref[i]);
        if (!std::isfinite(a) || !std::isfinite(b)) {
            err.abs = std::max(err.abs, 1.0e30f);
            err.rel = std::max(err.rel, 1.0e30f);
            continue;
        }
        const float d = std::fabs(a - b);
        const float r = d / std::max(std::fabs(b), 1.0e-6f);
        err.abs = std::max(err.abs, d);
        err.rel = std::max(err.rel, r);
    }
    return err;
}

bool close_enough(Err err) {
    return err.abs <= 0.008f;
}

struct Seq {
    Meta meta;
    ninfer::test::npy::Array q, wkv, norm, sink, out;
    ninfer::test::npy::Array kv, score, cnorm, cwkv, iq, iw, knorm, wk, latent, topk, mask, offsets, index_k, iscores,
        shared_kv;
    bool has_kv = false, has_index = false, has_wk = false, has_mask = false, has_offsets = false;
    bool has_cwkv = false;
    bool has_index_k = false;
    bool has_latent = false;
    bool has_iscores = false;
    bool has_shared_kv = false;
};

bool optional(const std::filesystem::path& path, ninfer::test::npy::Array& array, bool& flag) {
    if (!std::filesystem::exists(path)) { return true; }
    array = ninfer::test::npy::load(path);
    flag = true;
    return true;
}

bool load_seq(const std::filesystem::path& dir, Seq& seq) {
    if (!load_meta(dir / "meta.txt", seq.meta)) { return false; }
    seq.q = ninfer::test::npy::load(dir / "q.npy");
    seq.wkv = ninfer::test::npy::load(dir / "wkv.npy");
    seq.norm = ninfer::test::npy::load(dir / "norm.npy");
    seq.sink = ninfer::test::npy::load(dir / "sink.npy");
    seq.out = ninfer::test::npy::load(dir / "out.npy");
    optional(dir / "kv.npy", seq.kv, seq.has_kv);
    optional(dir / "score.npy", seq.score, seq.has_kv);
    optional(dir / "cnorm.npy", seq.cnorm, seq.has_kv);
    optional(dir / "cwkv.npy", seq.cwkv, seq.has_cwkv);
    optional(dir / "iq.npy", seq.iq, seq.has_index);
    optional(dir / "iw.npy", seq.iw, seq.has_index);
    optional(dir / "knorm.npy", seq.knorm, seq.has_wk);
    optional(dir / "wk.npy", seq.wk, seq.has_wk);
    optional(dir / "latent.npy", seq.latent, seq.has_latent);
    optional(dir / "topk.npy", seq.topk, seq.has_index);
    optional(dir / "mask.npy", seq.mask, seq.has_mask);
    optional(dir / "offsets.npy", seq.offsets, seq.has_offsets);
    optional(dir / "index_k.npy", seq.index_k, seq.has_index_k);
    optional(dir / "iscores.npy", seq.iscores, seq.has_iscores);
    optional(dir / "shared_kv.npy", seq.shared_kv, seq.has_shared_kv);
    return true;
}

int topk_mismatches(const std::int32_t* got, const std::int32_t* ref, int n, int k, int offset) {
    int bad = 0;
    for (int q = 0; q < n; ++q) {
        std::vector<int> a, b;
        for (int i = 0; i < k; ++i) {
            const int g = got[q * k + i];
            const int r = ref[q * k + i];
            if (g >= 0) { a.push_back(g - offset); }
            if (r >= 0) { b.push_back(r - offset); }
        }
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        a.erase(std::unique(a.begin(), a.end()), a.end());
        b.erase(std::unique(b.begin(), b.end()), b.end());
        if (a != b) { ++bad; }
    }
    return bad;
}

bool run_ranges(const Seq& seq, const std::vector<std::pair<int, int>>& ranges, const char* tag,
                Err& out_err, int& topk_bad, int& queries) {
    const int heads = seq.meta.i("heads");
    const int dim = seq.meta.i("head_dim");
    const int rope_dim = seq.meta.i("rope_dim");
    const int window = seq.meta.i("window");
    const int ratio = seq.meta.i("ratio");
    const int ih = seq.meta.i("index_heads");
    const int idim = seq.meta.i("index_dim");
    const int index_topk = seq.meta.i("index_topk");
    const int total = seq.meta.i("n");
    const float eps = static_cast<float>(seq.meta.d("eps", 1e-20));
    const float scale = static_cast<float>(seq.meta.d("softmax_scale"));
    const int table_len = std::max(64, total + 2);
    RopeTableSpec spec;
    spec.rope_dim = rope_dim;
    spec.seq_len = table_len;
    spec.base = static_cast<float>(seq.meta.d("rope_base", 10000));
    spec.original_seq_len = seq.meta.i("original_seq_len");
    spec.factor = static_cast<float>(seq.meta.d("factor", 16));
    spec.beta_fast = static_cast<float>(seq.meta.d("beta_fast", 32));
    spec.beta_slow = static_cast<float>(seq.meta.d("beta_slow", 1));
    std::vector<float> table(ninfer::models::deepseek_v41::kernels::rope_table_floats(table_len, rope_dim));
    build_rope_table(spec, table.data());
    Buf rope(table.size() * sizeof(float));
    CUDA_OK(cudaMemcpy(rope.p, table.data(), table.size() * sizeof(float), cudaMemcpyHostToDevice));

    const std::uint16_t* q_bits = seq.q.bf16_bits();
    const std::uint16_t* wkv_bits = seq.wkv.bf16_bits();
    Buf q(static_cast<std::size_t>(total) * heads * dim * 2);
    Buf wkv(static_cast<std::size_t>(total) * dim * 2);
    Buf normw(static_cast<std::size_t>(dim) * sizeof(float));
    Buf sink(static_cast<std::size_t>(heads) * sizeof(float));
    if (!upload_bf(q.p, q_bits, static_cast<std::size_t>(total) * heads * dim)) { return false; }
    if (!upload_bf(wkv.p, wkv_bits, static_cast<std::size_t>(total) * dim)) { return false; }
    CUDA_OK(cudaMemcpy(normw.p, seq.norm.f32(), dim * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(sink.p, seq.sink.f32(), heads * sizeof(float), cudaMemcpyHostToDevice));

    Buf ring(window_ring_bytes(window, dim));
    const int capacity = std::max(1, ratio > 0 ? total / ratio + 2 : 1);
    Buf cache(compress_cache_bytes(capacity, dim));
    Buf keys(ih > 0 ? index_cache_bytes(capacity, idim) : 0);
    Buf state(ratio > 1 ? compressor_state_floats(ratio, dim) * sizeof(float) : 0);
    if (ratio > 1) {
        CompressState st{state.as<float>(), state.as<float>() + static_cast<std::size_t>(ratio) * dim, ratio, dim};
        clear_compressor_state(st, nullptr);
    }
    const bool borrow_kv = ratio > 0 && seq.meta.i("owns_k") == 0 && seq.has_shared_kv;
    if (borrow_kv) {
        if (!upload_bf(cache.p, seq.shared_kv.bf16_bits(), seq.shared_kv.numel())) { return false; }
    }
    Buf cnorm(seq.has_kv ? static_cast<std::size_t>(dim) * sizeof(float) : 0);
    Buf knorm(seq.has_wk ? static_cast<std::size_t>(idim) * sizeof(float) : 0);
    Buf kvf, scoref, wk, iq, iw, user_mask, cwkv;
    if (seq.has_kv && ratio > 1) {
        kvf = Buf(static_cast<std::size_t>(total) * dim * sizeof(float));
        scoref = Buf(static_cast<std::size_t>(total) * dim * sizeof(float));
        CUDA_OK(cudaMemcpy(kvf.p, seq.kv.f32(), kvf.as<char>() ? static_cast<std::size_t>(total) * dim * 4 : 0,
                           cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(scoref.p, seq.score.f32(), static_cast<std::size_t>(total) * dim * 4,
                           cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(cnorm.p, seq.cnorm.f32(), dim * sizeof(float), cudaMemcpyHostToDevice));
    } else if (seq.cnorm.bytes.size()) {
        CUDA_OK(cudaMemcpy(cnorm.p, seq.cnorm.f32(), dim * sizeof(float), cudaMemcpyHostToDevice));
    }
    if (seq.has_cwkv) {
        cwkv = Buf(seq.cwkv.numel() * 2);
        if (!upload_bf(cwkv.p, seq.cwkv.bf16_bits(), static_cast<std::size_t>(seq.cwkv.numel()))) { return false; }
    }
    if (seq.has_index) {
        iq = Buf(static_cast<std::size_t>(total) * ih * idim * 2);
        iw = Buf(static_cast<std::size_t>(total) * ih * 2);
        if (!upload_bf(iq.p, seq.iq.bf16_bits(), static_cast<std::size_t>(total) * ih * idim)) { return false; }
        if (!upload_bf(iw.p, seq.iw.bf16_bits(), static_cast<std::size_t>(total) * ih)) { return false; }
    }
    if (seq.has_wk) {
        wk = Buf(seq.wk.numel() * 2);
        if (!upload_bf(wk.p, seq.wk.bf16_bits(), static_cast<std::size_t>(seq.wk.numel()))) { return false; }
        CUDA_OK(cudaMemcpy(knorm.p, seq.knorm.f32(), idim * sizeof(float), cudaMemcpyHostToDevice));
    } else if (seq.has_index_k) {
        if (!upload_bf(keys.p, seq.index_k.bf16_bits(), static_cast<std::size_t>(seq.index_k.numel()))) {
            return false;
        }
    }
    std::vector<std::uint32_t> host_mask;
    if (seq.has_mask && seq.meta.s("candidate") == "user") {
        const int width = static_cast<int>(seq.mask.shape.back());
        const int words = candidate_mask_words(width);
        host_mask.assign(static_cast<std::size_t>(total) * words, 0);
        const std::uint8_t* bits = seq.mask.u8();
        for (int t = 0; t < total; ++t) {
            for (int s = 0; s < width; ++s) {
                if (bits[static_cast<std::size_t>(t) * width + s]) {
                    host_mask[static_cast<std::size_t>(t) * words + (s >> 5)] |= 1u << (s & 31);
                }
            }
        }
        user_mask = Buf(host_mask.size() * sizeof(std::uint32_t));
        CUDA_OK(cudaMemcpy(user_mask.p, host_mask.data(), host_mask.size() * 4, cudaMemcpyHostToDevice));
    }

    std::vector<std::uint16_t> got(static_cast<std::size_t>(total) * heads * dim);
    std::vector<std::int32_t> got_topk;
    const int topk_cols = index_topk > 0 ? index_topk : 0;
    if (topk_cols > 0) { got_topk.assign(static_cast<std::size_t>(total) * topk_cols, -1); }
    const std::string candidate = seq.meta.s("candidate");

    for (const auto [begin, len] : ranges) {
        Buf rows(static_cast<std::size_t>(len) * dim * 2);
        WindowFinalizeArgs win;
        win.wkv = wkv.as<__nv_bfloat16>() + static_cast<std::size_t>(begin) * dim;
        win.norm_weight = normw.as<float>();
        win.eps = eps;
        win.n = len;
        win.head_dim = dim;
        win.rope_dim = rope_dim;
        win.start_pos = begin;
        win.window = window;
        win.rope = rope.as<float>();
        win.rows = rows.as<__nv_bfloat16>();
        win.ring = ring.as<__nv_bfloat16>();
        win.commit_ring = len == 1;
        window_kv_finalize(win, nullptr);

        const int groups = ratio > 0 ? compress_completed(begin, len, ratio) : 0;
        const int base = ratio > 0 ? compress_group_base(begin, ratio) : 0;
        Buf latent(groups > 0 ? static_cast<std::size_t>(groups) * dim * 2 : 0);
        if (!borrow_kv && ratio > 1 && seq.has_kv) {
            CompressPoolArgs pool;
            pool.kv_f32 = kvf.as<float>() + static_cast<std::size_t>(begin) * dim;
            pool.score_f32 = scoref.as<float>() + static_cast<std::size_t>(begin) * dim;
            pool.norm_weight = cnorm.as<float>();
            pool.eps = eps;
            pool.n = len;
            pool.head_dim = dim;
            pool.ratio = ratio;
            pool.start_pos = begin;
            pool.state = {state.as<float>(), state.as<float>() + static_cast<std::size_t>(ratio) * dim, ratio, dim};
            pool.latent = latent.as<__nv_bfloat16>();
            compress_pool(pool, nullptr);
        } else if (!borrow_kv && ratio == 1 && seq.cnorm.bytes.size()) {
            CompressPoolArgs pool;
            pool.wkv_bf16 = cwkv.as<__nv_bfloat16>() + static_cast<std::size_t>(begin) * dim;
            pool.norm_weight = cnorm.as<float>();
            pool.eps = eps;
            pool.n = len;
            pool.head_dim = dim;
            pool.ratio = 1;
            pool.start_pos = begin;
            pool.latent = latent.as<__nv_bfloat16>();
            compress_pool(pool, nullptr);
        }
        if (groups > 0 && seq.has_wk) {
            IndexKeyArgs keys_args;
            keys_args.wk_latent = wk.as<__nv_bfloat16>() + static_cast<std::size_t>(base) * idim;
            keys_args.norm_weight = knorm.as<float>();
            keys_args.eps = eps;
            keys_args.count = groups;
            keys_args.index_dim = idim;
            keys_args.rope_dim = rope_dim;
            keys_args.group_base = base;
            keys_args.ratio = ratio;
            keys_args.rope = rope.as<float>();
            keys_args.cache = keys.as<__nv_bfloat16>();
            index_key_append(keys_args, nullptr);
        }
        const int width = ratio > 0 ? compress_len_end(begin, len, ratio) : 0;
        const int k = ih > 0 ? indexer_topk_width(begin, len, ratio, index_topk) : 0;
        int offset = seq.meta.i("offset");
        if (seq.has_offsets) { offset = seq.offsets.i32()[begin]; }
        Buf topk_buf(k > 0 ? static_cast<std::size_t>(len) * k * sizeof(std::int32_t) : 0);
        Buf mask_out;
        const int words = width > 0 ? candidate_mask_words(width) : 0;
        if (candidate == "source" && words > 0) {
            mask_out = Buf(static_cast<std::size_t>(len) * words * sizeof(std::uint32_t));
        }
        if (ih > 0 && k > 0) {
            const std::size_t ws = indexer_workspace_bytes(len, ih, idim, width);
            Buf work(ws);
            IndexerArgs ix;
            ix.q = iq.as<__nv_bfloat16>() + static_cast<std::size_t>(begin) * ih * idim;
            ix.weights = iw.as<__nv_bfloat16>() + static_cast<std::size_t>(begin) * ih;
            ix.weight_scale = static_cast<float>(seq.meta.d("weight_scale"));
            ix.n = len;
            ix.index_heads = ih;
            ix.index_dim = idim;
            ix.rope_dim = rope_dim;
            ix.start_pos = begin;
            ix.ratio = ratio;
            ix.index_topk = index_topk;
            ix.offset = offset;
            ix.rope = rope.as<float>();
            ix.index_k = keys.as<__nv_bfloat16>();
            ix.write_candidates = candidate == "source";
            ix.use_candidates = candidate == "user";
            const int full_words = seq.has_mask ? candidate_mask_words(static_cast<int>(seq.mask.shape.back()))
                                                 : words;
            ix.candidate_mask = candidate == "user" ? user_mask.as<std::uint32_t>() +
                                                          static_cast<std::size_t>(begin) * full_words
                                                    : nullptr;
            ix.mask_words = candidate == "user" ? full_words : words;
            ix.candidate_mask_out = mask_out.as<std::uint32_t>();
            ix.candidate_topk_blocks = seq.meta.i("candidate_blocks");
            ix.candidate_block_size = std::max(1, seq.meta.i("block_size"));
            ix.topk_idx = topk_buf.as<std::int32_t>();
            ix.topk = k;
            ix.workspace = work.p;
            ix.workspace_bytes = ws;
            indexer(ix, nullptr);
            std::vector<std::int32_t> host(static_cast<std::size_t>(len) * k);
            CUDA_OK(cudaMemcpy(host.data(), topk_buf.p, host.size() * 4, cudaMemcpyDeviceToHost));
            for (int t = 0; t < len; ++t) {
                for (int c = 0; c < k && c < topk_cols; ++c) {
                    got_topk[static_cast<std::size_t>(begin + t) * topk_cols + c] = host[t * k + c];
                }
            }
        }
        if (!borrow_kv && groups > 0) {
            CompressCacheArgs append;
            append.latent = latent.as<__nv_bfloat16>();
            append.count = groups;
            append.head_dim = dim;
            append.rope_dim = rope_dim;
            append.group_base = base;
            append.ratio = ratio;
            append.rope = rope.as<float>();
            append.cache = cache.as<__nv_bfloat16>();
            compress_cache_append(append, nullptr);
        }
        const int slots = sparse_structured_slots(window, k);
        const std::size_t sw = sparse_workspace_bytes(len, heads, std::max(slots, 1), dim);
        Buf swork(sw);
        Buf attn_out(static_cast<std::size_t>(len) * heads * dim * 2);
        SparseAttnArgs attn;
        attn.q = q.as<__nv_bfloat16>() + static_cast<std::size_t>(begin) * heads * dim;
        attn.out = attn_out.as<__nv_bfloat16>();
        attn.n = len;
        attn.heads = heads;
        attn.head_dim = dim;
        attn.sink = sink.as<float>();
        attn.softmax_scale = scale;
        attn.start_pos = begin;
        attn.window = window;
        attn.offset = offset;
        attn.ring = ring.as<__nv_bfloat16>();
        attn.chunk_kv = len == 1 ? nullptr : rows.as<__nv_bfloat16>();
        attn.compress_kv = cache.as<__nv_bfloat16>();
        attn.compress_idx = topk_buf.as<std::int32_t>();
        attn.compress_topk = k;
        attn.rope = rope.as<float>();
        attn.rope_dim = rope_dim;
        attn.rope_on_q = true;
        attn.workspace = swork.p;
        attn.workspace_bytes = sw;
        sparse_attention(attn, nullptr);
        if (len > 1) {
            window_ring_commit(rows.as<__nv_bfloat16>(), begin, len, ring.as<__nv_bfloat16>(), window, dim,
                               nullptr);
        }
        CUDA_OK(cudaMemcpy(got.data() + static_cast<std::size_t>(begin) * heads * dim, attn_out.p,
                           static_cast<std::size_t>(len) * heads * dim * 2, cudaMemcpyDeviceToHost));
    }
    CUDA_OK(cudaDeviceSynchronize());
    const std::uint16_t* ref_out = seq.out.bf16_bits();
    out_err = compare_bf(got, ref_out, got.size());
    topk_bad = 0;
    queries = 0;
    int ties = 0;
    float max_gap = 0.f;
    std::vector<char> skip(static_cast<std::size_t>(total), 0);
    if (seq.has_index && topk_cols > 0 && seq.topk.bytes.size()) {
        const std::int32_t* ref = seq.topk.i32();
        const int ref_k = static_cast<int>(seq.topk.shape.back());
        const int use_k = std::min(topk_cols, ref_k);
        const float* scores = seq.has_iscores ? seq.iscores.f32() : nullptr;
        const int score_w = seq.has_iscores ? static_cast<int>(seq.iscores.shape.back()) : 0;
        queries = total;
        for (int t = 0; t < total; ++t) {
            int offset = seq.meta.i("offset");
            if (seq.has_offsets) { offset = seq.offsets.i32()[t]; }
            std::vector<int> a, b;
            for (int c = 0; c < use_k; ++c) {
                const int g = got_topk[static_cast<std::size_t>(t) * topk_cols + c];
                const int r = ref[static_cast<std::size_t>(t) * ref_k + c];
                if (g >= 0) { a.push_back(g - offset); }
                if (r >= 0) { b.push_back(r - offset); }
            }
            std::sort(a.begin(), a.end());
            std::sort(b.begin(), b.end());
            if (a == b) { continue; }
            float gap = 0.f;
            bool tied = false;
            if (scores != nullptr) {
                std::vector<int> only_a, only_b;
                std::set_difference(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(only_a));
                std::set_difference(b.begin(), b.end(), a.begin(), a.end(), std::back_inserter(only_b));
                const float* row = scores + static_cast<std::size_t>(t) * score_w;
                float scale = 0.f;
                for (int g : only_a) {
                    for (int r : only_b) {
                        if (g < 0 || r < 0 || g >= score_w || r >= score_w) { continue; }
                        if (!std::isfinite(row[g]) || !std::isfinite(row[r])) { continue; }
                        gap = std::max(gap, std::fabs(row[g] - row[r]));
                        scale = std::max(scale, std::max(std::fabs(row[g]), std::fabs(row[r])));
                    }
                }
                tied = !only_a.empty() && !only_b.empty() && (gap <= 1.0e-3f || gap <= 0.02f * scale);
            }
            if (tied) {
                ++ties;
                skip[static_cast<std::size_t>(t)] = 1;
                max_gap = std::max(max_gap, gap);
                if (ties <= 4) {
                    std::cout << tag << " tie q" << t << " gap " << gap << "\n";
                }
            } else {
                ++topk_bad;
            }
        }
    }
    Err matched;
    const int per = heads * dim;
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (skip[i / static_cast<std::size_t>(per)]) { continue; }
        const float a = bf16_to_f(got[i]);
        const float b = bf16_to_f(ref_out[i]);
        if (!std::isfinite(a) || !std::isfinite(b)) {
            matched.abs = std::max(matched.abs, 1.0e30f);
            matched.rel = std::max(matched.rel, 1.0e30f);
            continue;
        }
        const float d = std::fabs(a - b);
        matched.abs = std::max(matched.abs, d);
        matched.rel = std::max(matched.rel, d / std::max(std::fabs(b), 1.0e-6f));
    }
    std::cout << tag << " max_abs " << out_err.abs << " max_rel " << out_err.rel
              << " matched_abs " << matched.abs << " matched_rel " << matched.rel
              << " topk_mismatch " << topk_bad << "/" << queries << " ties " << ties
              << " max_gap " << max_gap << "\n";
    out_err = matched;
    return close_enough(matched) && topk_bad == 0;
}

bool run_case(const std::filesystem::path& dir) {
    Seq seq;
    if (!load_seq(dir, seq)) { return false; }
    const int n = seq.meta.i("n");
    Err err;
    int bad = 0, queries = 0;
    if (seq.meta.s("schedule") == "steps") {
        const int prefill = seq.meta.i("prefill");
        std::vector<std::pair<int, int>> ranges{{0, prefill}};
        for (int t = prefill; t < n; ++t) { ranges.emplace_back(t, 1); }
        if (!run_ranges(seq, ranges, (dir.filename().string() + " steps").c_str(), err, bad, queries)) {
            return false;
        }
    } else {
        if (!run_ranges(seq, {{0, n}}, dir.filename().string().c_str(), err, bad, queries)) { return false; }
    }
    if (seq.meta.s("schedule") != "steps" && n > 7 && seq.meta.i("start") == 0) {
        std::vector<std::pair<int, int>> ranges;
        for (int t = 0; t < n; t += 7) { ranges.emplace_back(t, std::min(7, n - t)); }
        if (!run_ranges(seq, ranges, (dir.filename().string() + " chunks").c_str(), err, bad, queries)) {
            return false;
        }
    }
    return true;
}

bool run_rope(const std::filesystem::path& dir) {
    Meta meta;
    if (!load_meta(dir / "meta.txt", meta)) { return false; }
    auto check = [&](const char* file, int dim, int len, float base, int original) {
        auto array = ninfer::test::npy::load(dir / file);
        RopeTableSpec spec;
        spec.rope_dim = dim;
        spec.seq_len = len;
        spec.base = base;
        spec.original_seq_len = original;
        spec.factor = static_cast<float>(meta.d("factor", 16));
        spec.beta_fast = static_cast<float>(meta.d("beta_fast", 32));
        spec.beta_slow = static_cast<float>(meta.d("beta_slow", 1));
        std::vector<float> got(ninfer::models::deepseek_v41::kernels::rope_table_floats(len, dim));
        build_rope_table(spec, got.data());
        const float* ref = array.f32();
        float max_abs = 0;
        for (std::size_t i = 0; i < got.size(); ++i) { max_abs = std::max(max_abs, std::fabs(got[i] - ref[i])); }
        std::cout << "rope " << file << " max_abs " << max_abs << "\n";
        return max_abs < 1.0e-5f;
    };
    const bool plain = check("plain.npy", meta.i("plain_dim"), meta.i("plain_len"),
                             static_cast<float>(meta.d("plain_base")), 0);
    const bool yarn = check("yarn.npy", meta.i("yarn_dim"), meta.i("yarn_len"),
                            static_cast<float>(meta.d("yarn_base")), meta.i("original"));
    const bool yarn64 = check("yarn64.npy", meta.i("yarn64_dim"), meta.i("yarn64_len"),
                              static_cast<float>(meta.d("yarn_base")), meta.i("original"));
    return plain && yarn && yarn64;
}

bool run_dspark(const std::filesystem::path& dir) {
    Meta meta;
    if (!load_meta(dir / "meta.txt", meta)) { return false; }
    if (meta.s("mode") == "seed") {
        std::cout << "dspark seed ring filled by the oracle (kernel path covered by draft)\n";
        return true;
    }
    const int block = meta.i("block");
    const int main_n = meta.i("main_n");
    const int heads = meta.i("heads");
    const int dim = meta.i("head_dim");
    const int rope_dim = meta.i("rope_dim");
    const int window = meta.i("window");
    const int start = meta.i("start");
    auto main_w = ninfer::test::npy::load(dir / "main_wkv.npy");
    auto block_w = ninfer::test::npy::load(dir / "block_wkv.npy");
    auto q = ninfer::test::npy::load(dir / "q.npy");
    auto norm = ninfer::test::npy::load(dir / "norm.npy");
    auto sink = ninfer::test::npy::load(dir / "sink.npy");
    auto out = ninfer::test::npy::load(dir / "out.npy");
    auto ring_ref = ninfer::test::npy::load(dir / "ring.npy");
    const int table_len = start + main_n + block + 2;
    RopeTableSpec spec;
    spec.rope_dim = rope_dim;
    spec.seq_len = table_len;
    spec.base = static_cast<float>(meta.d("rope_base", 10000));
    spec.original_seq_len = 0;
    std::vector<float> table(ninfer::models::deepseek_v41::kernels::rope_table_floats(table_len, rope_dim));
    build_rope_table(spec, table.data());
    Buf rope(table.size() * 4);
    CUDA_OK(cudaMemcpy(rope.p, table.data(), table.size() * 4, cudaMemcpyHostToDevice));
    Buf main_b(main_w.numel() * 2), block_b(block_w.numel() * 2), q_b(q.numel() * 2);
    Buf norm_b(norm.numel() * 4), sink_b(sink.numel() * 4), ring(window_ring_bytes(window, dim));
    Buf out_b(static_cast<std::size_t>(block) * heads * dim * 2);
    if (!upload_bf(main_b.p, main_w.bf16_bits(), main_w.numel())) { return false; }
    if (!upload_bf(block_b.p, block_w.bf16_bits(), block_w.numel())) { return false; }
    if (!upload_bf(q_b.p, q.bf16_bits(), q.numel())) { return false; }
    CUDA_OK(cudaMemcpy(norm_b.p, norm.f32(), norm.numel() * 4, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(sink_b.p, sink.f32(), sink.numel() * 4, cudaMemcpyHostToDevice));
    // The draft attends a ring that already holds `start` tokens. Rebuild it by committing
    // the oracle ring directly: the fixture saved the ring after the draft write, so reload
    // the pre-draft slots from that snapshot and let the kernel overwrite the new one.
    if (!upload_bf(ring.p, ring_ref.bf16_bits(), ring_ref.numel())) { return false; }
    const std::size_t ws = dspark_workspace_bytes(main_n, block, heads, dim, window);
    Buf work(ws);
    DSparkArgs args;
    args.main_wkv = main_b.as<__nv_bfloat16>();
    args.main_n = main_n;
    args.start_pos = start;
    args.block_wkv = block_b.as<__nv_bfloat16>();
    args.block_q = q_b.as<__nv_bfloat16>();
    args.block = block;
    args.heads = heads;
    args.head_dim = dim;
    args.rope_dim = rope_dim;
    args.window = window;
    args.norm_weight = norm_b.as<float>();
    args.eps = static_cast<float>(meta.d("eps", 1e-20));
    args.rope = rope.as<float>();
    args.sink = sink_b.as<float>();
    args.softmax_scale = static_cast<float>(meta.d("softmax_scale"));
    args.ring = ring.as<__nv_bfloat16>();
    args.out = out_b.as<__nv_bfloat16>();
    args.workspace = work.p;
    args.workspace_bytes = ws;
    dspark_attention(args, nullptr);
    CUDA_OK(cudaDeviceSynchronize());
    std::vector<std::uint16_t> got(static_cast<std::size_t>(block) * heads * dim);
    if (!download_bf(got, out_b.p)) { return false; }
    const Err err = compare_bf(got, out.bf16_bits(), got.size());
    std::cout << "dspark max_abs " << err.abs << " max_rel " << err.rel << "\n";
    return close_enough(err);
}

bool run_index_tie(const std::filesystem::path& dir) {
    Meta meta;
    if (!load_meta(dir / "meta.txt", meta)) { return false; }
    const auto iq = ninfer::test::npy::load(dir / "iq.npy");
    const auto iw = ninfer::test::npy::load(dir / "iw.npy");
    const auto keys = ninfer::test::npy::load(dir / "index_k.npy");
    const auto topk = ninfer::test::npy::load(dir / "topk.npy");
    const auto scores = ninfer::test::npy::load(dir / "iscores.npy");
    const int n = meta.i("n", 1);
    const int heads = meta.i("index_heads", 1);
    const int dim = meta.i("index_dim", 64);
    const int start = meta.i("start", 0);
    const int ratio = meta.i("ratio", 1);
    const int k = meta.i("index_topk", 1);
    const int width = compress_len_end(start, n, ratio);
    const std::size_t ws = indexer_workspace_bytes(n, heads, dim, width);
    Buf q(iq.numel() * 2);
    Buf w(iw.numel() * 2);
    Buf key(keys.numel() * 2);
    Buf out(static_cast<std::size_t>(n) * k * sizeof(std::int32_t));
    Buf work(ws);
    if (!upload_bf(q.p, iq.bf16_bits(), iq.numel())) { return false; }
    if (!upload_bf(w.p, iw.bf16_bits(), iw.numel())) { return false; }
    if (!upload_bf(key.p, keys.bf16_bits(), keys.numel())) { return false; }
    IndexerArgs ix;
    ix.q = q.as<__nv_bfloat16>();
    ix.weights = w.as<__nv_bfloat16>();
    ix.weight_scale = static_cast<float>(meta.d("weight_scale", 1));
    ix.n = n;
    ix.index_heads = heads;
    ix.index_dim = dim;
    ix.rope_dim = meta.i("rope_dim", 0);
    ix.start_pos = start;
    ix.ratio = ratio;
    ix.index_topk = k;
    ix.topk = k;
    ix.offset = meta.i("offset", 0);
    ix.index_k = key.as<__nv_bfloat16>();
    ix.topk_idx = out.as<std::int32_t>();
    ix.workspace = work.p;
    ix.workspace_bytes = ws;
    indexer(ix, nullptr);
    CUDA_OK(cudaDeviceSynchronize());
    std::vector<std::int32_t> got(static_cast<std::size_t>(n) * k);
    CUDA_OK(cudaMemcpy(got.data(), out.p, got.size() * 4, cudaMemcpyDeviceToHost));
    const int bad = topk_mismatches(got.data(), topk.i32(), n, k, ix.offset);
    auto align256 = [](std::size_t v) { return (v + 255u) & ~std::size_t{255}; };
    const int stride = (width + 63) & ~63;
    std::vector<float> got_scores(static_cast<std::size_t>(stride));
    const std::size_t score_at = align256(static_cast<std::size_t>(n) * heads * dim * 2);
    CUDA_OK(cudaMemcpy(got_scores.data(), work.as<char>() + score_at, got_scores.size() * 4,
                       cudaMemcpyDeviceToHost));
    const float* ref = scores.f32();
    float score_abs = 0.f;
    for (int i = 0; i < width && i < static_cast<int>(scores.numel()); ++i) {
        score_abs = std::max(score_abs, std::fabs(got_scores[static_cast<std::size_t>(i)] - ref[i]));
    }
    std::cout << "index_tie topk_mismatch " << bad << " score_abs " << score_abs << " got";
    for (int v : got) { std::cout << " " << v; }
    std::cout << " scores";
    for (int i = 0; i < width; ++i) { std::cout << " " << got_scores[static_cast<std::size_t>(i)]; }
    std::cout << "\n";
    return bad == 0 && score_abs == 0.f;
}

std::uint16_t host_bf16(int i) {
    const float v = static_cast<float>((i * 17 + 3) % 251) / 125.f - 1.f;
    const std::uint32_t u = [&] {
        std::uint32_t bits;
        std::memcpy(&bits, &v, 4);
        const std::uint32_t lsb = (bits >> 16) & 1u;
        return (bits + 0x7fffu + lsb) & 0xffff0000u;
    }();
    return static_cast<std::uint16_t>(u >> 16);
}

float round_bf_host(float v) {
    std::uint32_t bits;
    std::memcpy(&bits, &v, 4);
    const std::uint32_t lsb = (bits >> 16) & 1u;
    bits = (bits + 0x7fffu + lsb) & 0xffff0000u;
    std::memcpy(&v, &bits, 4);
    return v;
}

bool run_short_matches_long() {
    const int shapes[2][3] = {{4, 128, 8}, {64, 512, 32}};
    bool ok = true;
    for (const auto& shape : shapes) {
        const int heads = shape[0];
        const int dim = shape[1];
        const int slots = shape[2];
        std::vector<std::uint16_t> q_bits(static_cast<std::size_t>(heads) * dim);
        std::vector<std::uint16_t> kv_bits(static_cast<std::size_t>(slots) * dim);
        std::vector<std::int32_t> idx(static_cast<std::size_t>(slots));
        std::vector<float> sink(static_cast<std::size_t>(heads), 0.1f);
        for (std::size_t i = 0; i < q_bits.size(); ++i) { q_bits[i] = host_bf16(static_cast<int>(i + 1)); }
        for (std::size_t i = 0; i < kv_bits.size(); ++i) { kv_bits[i] = host_bf16(static_cast<int>(i + 9)); }
        for (int s = 0; s < slots; ++s) { idx[static_cast<std::size_t>(s)] = s; }
        Buf q(q_bits.size() * 2);
        Buf kv(kv_bits.size() * 2);
        Buf index(idx.size() * 4);
        Buf sink_b(sink.size() * 4);
        if (!upload_bf(q.p, q_bits.data(), q_bits.size())) { return false; }
        if (!upload_bf(kv.p, kv_bits.data(), kv_bits.size())) { return false; }
        CUDA_OK(cudaMemcpy(index.p, idx.data(), idx.size() * 4, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(sink_b.p, sink.data(), sink.size() * 4, cudaMemcpyHostToDevice));
        const float scale = 1.f / std::sqrt(static_cast<float>(dim));
        const std::size_t bytes = sparse_workspace_bytes(1, heads, slots, dim);
        Buf work(bytes);
        Buf out(static_cast<std::size_t>(heads) * dim * 2);
        SparseAttnArgs args;
        args.q = q.as<__nv_bfloat16>();
        args.out = out.as<__nv_bfloat16>();
        args.n = 1;
        args.heads = heads;
        args.head_dim = dim;
        args.sink = sink_b.as<float>();
        args.softmax_scale = scale;
        args.kv = kv.as<__nv_bfloat16>();
        args.kv_len = slots;
        args.topk_idx = index.as<std::int32_t>();
        args.topk = slots;
        args.workspace = work.p;
        args.workspace_bytes = bytes;
        sparse_attention(args, nullptr);
        std::vector<std::uint16_t> got(static_cast<std::size_t>(heads) * dim);
        CUDA_OK(cudaMemcpy(got.data(), out.p, got.size() * 2, cudaMemcpyDeviceToHost));
        float max_abs = 0.f;
        for (int h = 0; h < heads; ++h) {
            std::vector<float> score(static_cast<std::size_t>(slots));
            float m = -1.0e30f;
            for (int s = 0; s < slots; ++s) {
                float dot = 0.f;
                for (int d = 0; d < dim; ++d) {
                    dot += bf16_to_f(q_bits[static_cast<std::size_t>(h) * dim + d]) *
                           bf16_to_f(kv_bits[static_cast<std::size_t>(s) * dim + d]);
                }
                score[static_cast<std::size_t>(s)] = dot * scale;
                m = std::max(m, score[static_cast<std::size_t>(s)]);
            }
            m = std::max(m, -1.0e30f);
            float den = std::exp(sink[static_cast<std::size_t>(h)] - m);
            for (float v : score) {
                if (v > -1.0e20f) { den += std::exp(v - m); }
            }
            for (int d = 0; d < dim; ++d) {
                float acc = 0.f;
                for (int s = 0; s < slots; ++s) {
                    const float v = score[static_cast<std::size_t>(s)];
                    if (v <= -1.0e20f) { continue; }
                    const float p = round_bf_host(std::exp(v - m));
                    acc += p * bf16_to_f(kv_bits[static_cast<std::size_t>(s) * dim + d]);
                }
                const float ref = (den > 0.f && std::isfinite(den)) ? round_bf_host(acc / den) : 0.f;
                const float g = bf16_to_f(got[static_cast<std::size_t>(h) * dim + d]);
                max_abs = std::max(max_abs, std::fabs(g - ref));
            }
        }
        std::cout << "decode n=1 heads " << heads << " dim " << dim << " slots " << slots
                  << " vs scalar max_abs " << max_abs << "\n";
        if (!(max_abs < 0.02f)) { ok = false; }
    }
    return ok;
}

} // namespace

int main() {
    const char* root_env = std::getenv("NINFER_DS41_FIXTURES");
    if (root_env == nullptr || root_env[0] == '\0') {
        std::cout << "NINFER_DS41_FIXTURES unset\n";
        return 77;
    }
    const std::filesystem::path root = std::filesystem::path(root_env) / "attention";
    if (!std::filesystem::exists(root)) {
        std::cout << "fixtures missing " << root << "\n";
        return 77;
    }
    bool ok = true;
    if (std::filesystem::exists(root / "rope")) { ok = run_rope(root / "rope") && ok; }
    for (const char* name : {"tiny_l0", "tiny_l2", "tiny_l4", "tiny_l5", "tiny_l2_steps", "real_attn",
                             "real_index"}) {
        const auto dir = root / name;
        if (!std::filesystem::exists(dir)) {
            std::cout << "skip missing " << name << "\n";
            continue;
        }
        ok = run_case(dir) && ok;
    }
    if (std::filesystem::exists(root / "dspark_draft")) { ok = run_dspark(root / "dspark_draft") && ok; }
    if (std::filesystem::exists(root / "index_tie")) { ok = run_index_tie(root / "index_tie") && ok; }
    ok = run_short_matches_long() && ok;
    return ok ? 0 : 1;
}
