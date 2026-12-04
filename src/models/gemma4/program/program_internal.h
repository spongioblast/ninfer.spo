#pragma once

// Private to the Gemma 4 Program translation units. Not a public header.

#include "models/gemma4/program/program.h"

#include "artifact/materializer.h"
#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/runtime_options.h"
#include "models/gemma4/execution/draft_forward.h"
#include "models/gemma4/execution/projection.h"
#include "models/gemma4/execution/text_forward.h"
#include "models/gemma4/execution/vision.h"
#include "models/gemma4/program/prefill_graphs.h"
#include "models/gemma4/program/prefix_cache.h"
#include "models/gemma4/program/sliding_ring.h"
#include "models/gemma4/program/top_tokens.h"
#include "ninfer/ops/argmax.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/read_through.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/scatter.h"
#include "ninfer/ops/speculative_round.h"
#include "ninfer/ops/target_logprobs.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
namespace ninfer::models::gemma4 {

constexpr std::int32_t kScoreTile = 128;

inline runtime::ExecutionTiming timed(std::chrono::steady_clock::time_point start) {
    runtime::ExecutionTiming timing;
    timing.device_wait_ns =
        static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                       std::chrono::steady_clock::now() - start)
                                       .count());
    return timing;
}

inline void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("gemma4 program: ") + what + ": " +
                                 cudaGetErrorString(status));
    }
}

constexpr std::uint32_t kMinChunk = 16;
constexpr std::uint32_t kMaxChunk = 16384;
// A round verifies the anchor and its drafts in one forward of at most kMinChunk tokens.
constexpr std::uint32_t kMaxDraftTokens = kMinChunk - 1;
// Round slots: the drafter's position, the anchor then the drafts (the verify ids), the verify
// positions, and the verify argmax. A sampled round also has the licensed tokens and the
// speculative accept scalars: committed length before the round (columns draw at length + 1 +
// i), anchor out, draft count, licensed count, accepted drafts, and the logical position a
// draftless round samples.
constexpr std::size_t kRoundPosition = 0;
constexpr std::size_t kRoundIds      = 1;
constexpr std::size_t kRoundVerify   = kRoundIds + kMinChunk;
constexpr std::size_t kRoundOut      = kRoundVerify + kMinChunk;
constexpr std::size_t kRoundLicensed = kRoundOut + kMinChunk;
constexpr std::size_t kRoundLength   = kRoundLicensed + kMinChunk;
constexpr std::size_t kRoundAnchor   = kRoundLength + 1;
constexpr std::size_t kRoundExtent   = kRoundAnchor + 1;
constexpr std::size_t kRoundCount    = kRoundExtent + 1;
constexpr std::size_t kRoundAccepted = kRoundCount + 1;
constexpr std::size_t kRoundLogical  = kRoundAccepted + 1;
constexpr std::size_t kRoundSlots    = kRoundLogical + 1;

// Workspace bytes of the widest layer for a `chunk`-token prefill.
inline std::size_t layer_bytes(const LoadedText& model, std::uint32_t chunk) {
    std::size_t widest = 0;
    for (const Gemma4LayerWeights& layer : model.layers) {
        widest = std::max(widest, gemma4_layer_workspace_bytes(layer, static_cast<int>(chunk)));
    }
    return widest;
}

// The widest sliding window, 0 when every layer is global.
inline int sliding_window(const LoadedText& model) {
    int window = 0;
    for (const Gemma4LayerWeights& layer : model.layers) {
        if (!layer.global_layer) { window = std::max(window, layer.window); }
    }
    return window;
}

inline std::size_t layer_kv_bytes(const Gemma4LayerWeights& layer, int pages) {
    return 2U * static_cast<std::size_t>(layer.head_dim) * kKvPageTokens *
           static_cast<std::size_t>(layer.kv_heads) * static_cast<std::size_t>(pages) * 2U;
}

struct Program::Impl {
    LoadedText* model   = nullptr;
    cudaStream_t stream = nullptr;
    ops::Bf16GemmContext gemm;
    int pages              = 0;
    int vocab              = 0;
    int hidden             = 0;
    std::uint32_t capacity = 0;
    std::uint32_t chunk    = 0;
    DeviceArena workspace;
    DeviceBuffer id_buf;
    DeviceBuffer pos_buf;
    DeviceBuffer hidden_buf;
    DeviceBuffer table_buf;
    DeviceBuffer ring_table_buf;
    DeviceBuffer config_buf;
    DeviceBuffer counts_buf;
    // One-token decode step as a CUDA graph. step_buf holds the token id, its position and the
    // logical position it predicts; step_host stages those three and receives the sampled token.
    DeviceBuffer step_buf;
    PinnedHostBuffer step_host{4 * sizeof(std::int32_t)};
    DecodeGraphDefinition decode_definition;
    DecodeGraphExecutable decode_graph;
    PrefillGraphs prefill_graphs;
    std::vector<DeviceBuffer> k_store;
    std::vector<DeviceBuffer> v_store;
    std::vector<Tensor> k_pages;
    std::vector<Tensor> v_pages;
    // Global layers: `pool_pages` pages behind the live page table `block` (see PrefixCache).
    // Sliding layers: `ring_pages` physical pages behind `ring_block`.
    Tensor block;
    int pool_pages = 0;
    int window     = 0;
    int ring_pages = 0;
    Tensor ring_block;
    std::vector<Gemma4CacheLayer> caches;
    std::unique_ptr<PrefixCache> cache;

    bool binding = false;
    std::shared_ptr<detail::RequestPlan> plan;
    runtime::BeginSummary begin;
    PrefixCache::Source bind_source;
    std::size_t next_frontier = 0;
    std::vector<std::uint16_t> top_logits;

    bool occupied         = false;
    std::uint64_t epoch   = 1;
    std::uint32_t fed     = 0;
    bool has_next         = false;
    TokenId next_id       = 0;
    bool prefilled        = false;
    TokenId pending_token = 0;
    std::vector<TokenId> pending_tokens;
    std::vector<std::int32_t> pending_counts;
    // keep_awake_burst: where the next read of the weights begins, and what it folds into.
    std::size_t awake_cursor = 0;
    DeviceBuffer awake_sink;
    DeviceBuffer vision_embed;
    bool vision_ready     = false;
    int vision_columns    = 0;
    std::uint64_t transaction = 1;
    runtime::ExecutionTiming pending_timing;
    SequenceHandle handle;

    // MTP. A round drafts up to draft_tokens tokens from carry_buf (the target's final-normed
    // hidden state at fed - 1), verifies the anchor next_id and the drafts in one forward at
    // positions [fed, fed + drafts], and offers the argmax of every column up to the first
    // mismatch. A sampled round (temperature or a penalty) instead accepts each draft with its
    // target probability and samples the correction from the residual
    // (ops::speculative_accept_greedy_drafts). Rejected K/V past the committed length is
    // overwritten by the next round.
    std::uint32_t draft_tokens = 0;
    bool speculating           = false;
    bool sampled_rounds        = false;
    bool round_pending         = false;
    std::uint32_t round_drafts = 0;
    std::uint32_t round_agreed = 0;
    DeviceBuffer carry_buf;
    // I32 round slots (kRound* offsets), mirrored in round_host. A round with draft_tokens
    // drafts runs as one CUDA graph; a shorter one near the budget or capacity runs eagerly.
    DeviceBuffer round_buf;
    PinnedHostBuffer round_host{kRoundSlots * sizeof(std::int32_t)};
    // NINFER_DRAFT_TRACE: one JSON line per round. Null leaves the captured graph unchanged.
    std::FILE* draft_trace = nullptr;
    DeviceBuffer round_prob_buf;
    std::unique_ptr<PinnedHostBuffer> round_prob_host;
    DecodeGraphDefinition round_definition;
    DecodeGraphExecutable round_graph;
    DecodeGraphDefinition sampled_round_definition;
    DecodeGraphExecutable sampled_round_graph;
    std::vector<TokenId> round_ids;
    SpeculativeStats spec_stats;

    static std::size_t workspace_bytes(const LoadedText& loaded, std::uint32_t chunk);


    Impl(LoadedText& loaded, std::uint32_t token_capacity, std::uint32_t prefill_chunk,
         std::uint32_t drafts, cudaStream_t device_stream, const CacheBudget& budget);


    ~Impl();


    [[nodiscard]] bool owns(SequenceHandle sequence) const;


    void clear_lane();


    void encode_vision(const detail::RequestPlan& request);
    void prefill_layers_body(std::int32_t width);
    void run_layers(const TokenId* ids, const PositionKey* keys, std::uint32_t first,
                    std::uint32_t count);
    [[nodiscard]] PrefixCache::Source source_for(const detail::RequestPlan& request) const;


    [[nodiscard]] Tensor hidden_columns(std::int32_t start, std::int32_t count) const;


    void upload_sampling(const ResolvedSamplingParameters& sampling);
    [[nodiscard]] TokenId sample_column(std::int32_t column, std::uint32_t position,
                                        std::int32_t purpose);
    void decode_body();
    [[nodiscard]] TokenId decode_step(TokenId id);
    void score_columns(std::int32_t start, std::int32_t count, const TokenId* targets,
                       std::vector<float>& out, TopTokenScores* top);
    void carry_column(std::int32_t column);
    void round_body(std::uint32_t drafts, bool sampled);


    PendingBatch speculative_round(std::uint32_t remaining,
                                   std::chrono::steady_clock::time_point start);
    void commit_round(std::uint32_t accepted, bool terminal);


    PendingBatch stage(TokenId token, runtime::ExecutionTiming timing);

};

} // namespace ninfer::models::gemma4
