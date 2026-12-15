#include "models/deepseek_v41/execution/state.h"

#include "models/deepseek_v41/execution/elem.h"
#include "models/deepseek_v41/execution/experts.h"
#include "models/deepseek_v41/kernels/attention/attention.h"
#include "models/deepseek_v41/kernels/core/launch.h"
#include "models/deepseek_v41/load/load.h"

#include "core/device.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace ninfer::models::deepseek_v41 {
namespace {

std::size_t align256(std::size_t n) { return (n + 255u) & ~std::size_t{255}; }

int main_keep_rows(const Config& cfg) { return std::max(cfg.window, 0) + kMaxVerify; }

// Two keeps on top of a full forward, so a slide always moves the kept rows by more than their
// own length and the copy never overlaps.
int main_window_rows(const Config& cfg, int max_seq, int max_batch) {
    return std::min(max_seq, max_batch + 2 * main_keep_rows(cfg));
}

// The indexer scores compressed rows only, (pos + n) / ratio of an index-source layer.
int index_compress_cap(const Config& cfg, int max_seq) {
    const int last = max_seq + std::max(cfg.block_size, 1);
    int cap = 0;
    for (int layer = 0; layer < cfg.blocks(); ++layer) {
        if (!cfg.is_index_source(layer)) { continue; }
        cap = std::max(cap, kernels::compress_len_end(0, last, std::max(cfg.ratio_of(layer), 1)));
    }
    return cap;
}

struct Plan {
    Memory memory;
    std::vector<void*> rings;
    std::vector<KvSource> sources;
    void* main_hidden = nullptr;
    std::size_t bytes = 0;
};

Plan plan_storage(const Config& cfg, int max_seq, int max_batch, void* base) {
    auto* cursor = static_cast<std::byte*>(base);
    std::size_t at = 0;
    auto take = [&](std::size_t bytes) -> void* {
        at = align256(at);
        void* p = cursor != nullptr ? cursor + at : nullptr;
        at += bytes;
        return p;
    };
    const int n = std::clamp(max_batch, 1, max_seq);
    const int dim = cfg.hidden;
    const int hc = cfg.hc;
    const int hd = cfg.head_dim;
    const int bf = 2;
    Plan plan;
    auto& m = plan.memory;
    m.ids = static_cast<std::int32_t*>(take(static_cast<std::size_t>(n) * 4u));
    m.image = static_cast<std::uint8_t*>(take(static_cast<std::size_t>(n)));
    m.live = static_cast<std::uint8_t*>(take(static_cast<std::size_t>(n)));
    const std::size_t stream = static_cast<std::size_t>(n) * hc * dim * bf;
    m.h0 = take(stream);
    m.h1 = take(stream);
    const std::size_t row = static_cast<std::size_t>(n) * dim * bf;
    const int ecols = std::max(cfg.engram_cols(), 1);
    const int edim = std::max(cfg.engram_dim, 32);
    m.x = take(row);
    m.y = take(row);
    const int wide_cols = std::max({cfg.heads * hd, (hc + 1) * dim, ecols * edim, cfg.o_groups * cfg.o_lora,
                                    cfg.q_lora, cfg.intermediate, cfg.index_heads * cfg.index_dim});
    m.wide = take(static_cast<std::size_t>(n) * wide_cols * bf);
    m.hidden = take(row);
    m.mean = take(row);
    m.main_x = take(row);
    m.pre0 = static_cast<float*>(take(static_cast<std::size_t>(n) * hc * 4u));
    m.pre1 = static_cast<float*>(take(static_cast<std::size_t>(n) * hc * 4u));
    m.post = static_cast<float*>(take(static_cast<std::size_t>(n) * hc * 4u));
    m.comb = static_cast<float*>(take(static_cast<std::size_t>(n) * hc * hc * 4u));
    m.qr = take(static_cast<std::size_t>(n) * cfg.q_lora * bf);
    const int attn_n = std::max(n, 32);
    const std::size_t qbytes = static_cast<std::size_t>(attn_n) * cfg.heads * hd * bf;
    m.q = take(qbytes);
    m.attn_out = take(qbytes);
    const int gemm_n = std::max(n, 32);
    const std::size_t lat = static_cast<std::size_t>(gemm_n) * hd * bf;
    m.wkv = take(lat);
    m.rows = take(lat);
    m.latent = take(lat);
    m.index_q = take(static_cast<std::size_t>(n) * cfg.index_heads * cfg.index_dim * bf);
    m.index_w = take(static_cast<std::size_t>(n) * cfg.index_heads * bf);
    m.wk = take(static_cast<std::size_t>(n) * cfg.index_dim * bf);
    m.topk = static_cast<std::int32_t*>(take(static_cast<std::size_t>(n) * cfg.index_topk * 4u));
    const int words = kernels::candidate_mask_words(std::max(max_seq, 1));
    m.candidates = static_cast<std::uint32_t*>(take(static_cast<std::size_t>(n) * words * 4u));
    m.logits = static_cast<float*>(take(static_cast<std::size_t>(n) * cfg.vocab * 4u));
    m.moe = static_cast<float*>(take(static_cast<std::size_t>(n) * dim * 4u));
    const int kroute = std::max(cfg.experts_per_tok, cfg.mtp_topk);
    m.expert_ids = static_cast<std::int32_t*>(take(static_cast<std::size_t>(n) * kroute * 4u));
    m.routes = static_cast<float*>(take(static_cast<std::size_t>(n) * kroute * 4u));
    m.fp32_a = static_cast<float*>(take(static_cast<std::size_t>(n) * hd * 4u));
    m.fp32_b = static_cast<float*>(take(static_cast<std::size_t>(n) * hd * 4u));
    const int erow = edim + edim / 32;
    const int elayers = std::max(static_cast<int>(cfg.engram_layers.size()), 1);
    m.engram_packed = take(static_cast<std::size_t>(n) * elayers * ecols * erow);
    m.engram_bf = take(static_cast<std::size_t>(gemm_n) * ecols * edim * bf);
    m.engram_kv = take(static_cast<std::size_t>(gemm_n) * (hc + 1) * dim * bf);
    const int block = std::max(cfg.block_size, 1);
    const std::size_t draft_stream = static_cast<std::size_t>(block) * hc * dim * bf;
    m.draft_h0 = take(draft_stream);
    m.draft_h1 = take(draft_stream);
    m.draft_logits = static_cast<float*>(take(static_cast<std::size_t>(block) * cfg.vocab * 4u));
    m.markov = take(static_cast<std::size_t>(block) * cfg.markov * bf);
    m.markov_row = take(static_cast<std::size_t>(cfg.markov) * bf);
    m.markov_logits = static_cast<float*>(take(static_cast<std::size_t>(cfg.vocab) * 4u));
    m.confidence = static_cast<float*>(take(static_cast<std::size_t>(block) * 4u));
    m.draft_ids = static_cast<std::int32_t*>(take(static_cast<std::size_t>(block + 1) * 4u));

    const int max_k = std::max({dim, cfg.q_lora, cfg.heads * hd, ecols * edim, dim * static_cast<int>(cfg.targets.size()),
                                cfg.intermediate, cfg.index_heads * cfg.index_dim});
    const int max_n = std::max({dim, cfg.heads * hd, (hc + 1) * dim, cfg.o_groups * cfg.o_lora, cfg.intermediate});
    std::size_t scratch =
        kernels::indexer_workspace_bytes(n, cfg.index_heads, cfg.index_dim, index_compress_cap(cfg, max_seq));
    scratch = std::max(scratch, kernels::sparse_workspace_bytes(n, cfg.heads,
                                                               cfg.window + cfg.index_topk));
    scratch = std::max(scratch, kernels::router_workspace_bytes(n, std::max(cfg.experts, cfg.mtp_experts)));
    scratch = std::max(scratch, kernels::dspark_workspace_bytes(n, block, cfg.heads, hd, cfg.window));
    const int scratch_n = std::max(n, 32);
    scratch = std::max(scratch, exec::mx_workspace_bytes(scratch_n, max_k, max_n, 1));
    scratch = std::max(scratch, exec::mx_workspace_bytes(scratch_n, cfg.grouped_dim() * cfg.o_groups,
                                                        cfg.o_groups * cfg.o_lora, cfg.o_groups));
    scratch = std::max(scratch, exec::shared_workspace_bytes(scratch_n, dim, cfg.intermediate));
    m.scratch_bytes = scratch;
    m.scratch = take(scratch);

    const int targets = static_cast<int>(cfg.targets.size());
    plan.main_hidden =
        take(static_cast<std::size_t>(main_window_rows(cfg, max_seq, n)) * targets * dim * bf);
    plan.rings.resize(static_cast<std::size_t>(cfg.blocks()));
    for (int layer = 0; layer < cfg.blocks(); ++layer) {
        const int slots = cfg.window + kMaxVerify;
        plan.rings[static_cast<std::size_t>(layer)] = take(static_cast<std::size_t>(slots) * hd * bf);
    }
    plan.sources.resize(cfg.kv_sources.size());
    for (std::size_t i = 0; i < cfg.kv_sources.size(); ++i) {
        const int layer = cfg.kv_sources[i];
        const int ratio = std::max(cfg.ratio_of(layer), 1);
        KvSource src;
        src.ratio = cfg.ratio_of(layer);
        src.capacity = std::max(max_seq / ratio, 1);
        src.compress = take(static_cast<std::size_t>(src.capacity) * hd * bf);
        src.index_k = take(static_cast<std::size_t>(src.capacity) * cfg.index_dim * bf);
        if (src.ratio > 1) {
            const std::size_t state_n = static_cast<std::size_t>(src.ratio) * hd;
            src.kv_state = static_cast<float*>(take(state_n * 4u));
            src.score_state = static_cast<float*>(take(state_n * 4u));
        }
        plan.sources[i] = src;
    }
    plan.bytes = align256(at);
    return plan;
}

} // namespace

SequenceState::SequenceState(LoadedModel& model, int max_seq, cudaStream_t stream)
    : SequenceState(model, max_seq, max_seq, stream) {}

SequenceState::SequenceState(LoadedModel& model, int max_seq, int max_batch, cudaStream_t stream)
    : hash(model.hash_view()),
      engram_host(std::max<std::size_t>(
          static_cast<std::size_t>(std::clamp(max_batch, 1, std::max(max_seq, 1))) *
              std::max(static_cast<int>(model.config.engram_layers.size()), 1) *
              std::max(model.config.engram_cols(), 1) *
              (std::max(model.config.engram_dim, 32) + std::max(model.config.engram_dim, 32) / 32),
          1u)),
      max_seq_(max_seq),
      max_batch_(std::clamp(max_batch, 1, std::max(max_seq, 1))) {
    if (max_seq <= 0) { throw std::invalid_argument("sequence context must be positive"); }
    if (max_batch_ > model.expert_cap) {
        model.experts = std::make_unique<GpuResidentExperts>(model.config, model.weights.layers, max_batch_);
        model.expert_cap = max_batch_;
    }
    model.ensure_rope(max_seq + model.config.block_size, stream);
    Plan sized = plan_storage(model.config, max_seq, max_batch_, nullptr);
    storage_ = DeviceBuffer(sized.bytes);
    storage_.fill(0);
    Plan placed = plan_storage(model.config, max_seq, max_batch_, storage_.p);
    memory = placed.memory;
    rings = std::move(placed.rings);
    sources = std::move(placed.sources);
    main_hidden = placed.main_hidden;
    ring_window_ = model.config.window;
    ring_dim_ = model.config.head_dim;
    index_dim_ = model.config.index_dim;
    main_row_bytes_ = model.config.targets.size() * static_cast<std::size_t>(model.config.hidden) * 2u;
    main_capacity_ = main_window_rows(model.config, max_seq, max_batch_);
    main_keep_ = main_keep_rows(model.config);
    main_layers_ = model.config.layers;
    snaps_.resize(sources.size());
    int floats = 0;
    for (std::size_t i = 0; i < sources.size(); ++i) {
        if (sources[i].ratio <= 1 || sources[i].kv_state == nullptr) { continue; }
        Snap& snap = snaps_[i];
        snap.ratio = sources[i].ratio;
        snap.dim = model.config.head_dim;
        snap.floats = snap.ratio * snap.dim * 2;
        snap.offset = floats;
        floats += snap.floats * (kMaxVerify + 1);
    }
    int clone = 0;
    for (const Snap& snap : snaps_) { clone = std::max(clone, snap.floats); }
    const std::size_t undo_bytes = static_cast<std::size_t>(floats + clone) * sizeof(float) +
                                   static_cast<std::size_t>(model.config.head_dim) * sizeof(unsigned short) + 256u;
    undo_ = DeviceBuffer(undo_bytes);
    undo_.fill(0);
    comp_snaps_ = static_cast<float*>(undo_.p);
    comp_clone_ = comp_snaps_ + floats;
    comp_dummy_ = comp_clone_ + clone;
    engram_host_bytes = static_cast<int>(engram_host.size());
    for (KvSource& src : sources) {
        if (src.ratio > 1 && src.kv_state != nullptr) {
            kernels::CompressState state;
            state.kv = src.kv_state;
            state.score = src.score_state;
            state.ratio = src.ratio;
            state.head_dim = model.config.head_dim;
            kernels::clear_compressor_state(state, stream);
        }
    }
}

void* SequenceState::main_rows_for_write(int start, int n, cudaStream_t stream) {
    if (main_hidden == nullptr) { return nullptr; }
    if (start == 0) { main_base_ = 0; }
    if (start < main_base_ || n > main_capacity_) {
        throw std::logic_error("main hidden rows are outside the window");
    }
    auto* base = static_cast<std::byte*>(main_hidden);
    if (start + n - main_base_ > main_capacity_) {
        const int from = std::max(start - main_keep_, main_base_);
        if (start + n - from > main_capacity_ || from - main_base_ < start - from) {
            throw std::logic_error("main hidden window is too small for this chunk");
        }
        CUDA_CHECK(cudaMemcpyAsync(base, base + static_cast<std::size_t>(from - main_base_) * main_row_bytes_,
                                   static_cast<std::size_t>(start - from) * main_row_bytes_, cudaMemcpyDeviceToDevice,
                                   stream));
        main_base_ = from;
    }
    return base + static_cast<std::size_t>(start - main_base_) * main_row_bytes_;
}

const void* SequenceState::main_rows(int start, int n) const {
    if (main_hidden == nullptr || start < main_base_ || n < 0 || start + n - main_base_ > main_capacity_) {
        throw std::logic_error("main hidden rows are outside the window");
    }
    return static_cast<const std::byte*>(main_hidden) + static_cast<std::size_t>(start - main_base_) * main_row_bytes_;
}

PrefixCheckpoint capture_prefix(const SequenceState& state, int prefix_length, cudaStream_t stream) {
    if (prefix_length != state.length_) {
        throw std::invalid_argument("prefix snapshot must be taken at the sequence's current length");
    }
    const auto* base = static_cast<const std::byte*>(state.storage_.p);
    PrefixCheckpoint out;
    out.length = prefix_length;
    out.storage_bytes = state.storage_.bytes;
    auto add = [&](const void* p, std::size_t bytes) {
        if (p == nullptr || bytes == 0) { return; }
        const auto offset = static_cast<std::size_t>(static_cast<const std::byte*>(p) - base);
        if (offset + bytes > state.storage_.bytes) {
            throw std::logic_error("prefix snapshot region is outside the sequence storage");
        }
        out.regions.push_back({offset, bytes});
    };
    const std::size_t hd_bytes = static_cast<std::size_t>(state.ring_dim_) * 2u;
    out.main_base = state.main_base_;
    if (state.main_hidden != nullptr && prefix_length > state.main_base_) {
        const int main_from = std::max(state.ring_window_ > 0 ? prefix_length - state.ring_window_ : 0, state.main_base_);
        add(state.main_rows(main_from, prefix_length - main_from),
            static_cast<std::size_t>(prefix_length - main_from) * state.main_row_bytes_);
    }
    for (void* ring : state.rings) {
        add(ring, static_cast<std::size_t>(state.ring_window_ + kMaxVerify) * hd_bytes);
    }
    for (const KvSource& src : state.sources) {
        const int ratio = std::max(src.ratio, 1);
        const int rows = std::min(src.capacity, prefix_length / ratio + 1);
        add(src.compress, static_cast<std::size_t>(rows) * hd_bytes);
        add(src.index_k, static_cast<std::size_t>(rows) * static_cast<std::size_t>(state.index_dim_) * 2u);
        const std::size_t state_bytes = static_cast<std::size_t>(ratio) * state.ring_dim_ * sizeof(float);
        add(src.kv_state, state_bytes);
        add(src.score_state, state_bytes);
    }
    std::size_t total = 0;
    for (const CheckpointRegion& region : out.regions) { total += region.bytes; }
    out.device.resize(total);
    std::size_t at = 0;
    for (const CheckpointRegion& region : out.regions) {
        CUDA_CHECK(cudaMemcpyAsync(out.device.data() + at, base + region.offset, region.bytes,
                                   cudaMemcpyDeviceToHost, stream));
        at += region.bytes;
    }
    out.tokens = state.tokens;
    out.image = state.image;
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return out;
}

void restore_prefix(SequenceState& state, const PrefixCheckpoint& saved, cudaStream_t stream) {
    if (saved.storage_bytes != state.storage_.bytes) {
        throw std::invalid_argument("prefix snapshot does not match this sequence allocation");
    }
    auto* base = static_cast<std::byte*>(state.storage_.p);
    std::size_t at = 0;
    for (const CheckpointRegion& region : saved.regions) {
        if (at + region.bytes > saved.device.size()) {
            throw std::invalid_argument("prefix snapshot is shorter than its regions");
        }
        CUDA_CHECK(cudaMemcpyAsync(base + region.offset, saved.device.data() + at, region.bytes,
                                   cudaMemcpyHostToDevice, stream));
        at += region.bytes;
    }
    state.tokens = saved.tokens;
    state.image = saved.image;
    state.length_ = saved.length;
    state.main_base_ = saved.main_base;
    state.undo_armed_ = false;
    state.undo_lo_ = saved.length;
    state.undo_hi_ = saved.length;
    state.hash.reset();
    if (!saved.tokens.empty()) {
        const EngramHashTables& tables = state.hash.tables();
        std::vector<std::uint8_t> live(saved.tokens.size(), 1);
        for (std::size_t i = 0; i < saved.image.size() && i < live.size(); ++i) {
            if (saved.image[i] != 0) { live[i] = 0; }
        }
        std::vector<std::int32_t> dump(saved.tokens.size() * static_cast<std::size_t>(tables.n_layers) *
                                      static_cast<std::size_t>(tables.n_cols()));
        state.hash.consume(saved.tokens.data(), static_cast<int>(saved.tokens.size()), 0, live.data(),
                           dump.data());
    }
}

} // namespace ninfer::models::deepseek_v41
