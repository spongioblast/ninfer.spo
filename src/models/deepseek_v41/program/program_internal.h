#pragma once

#include "models/deepseek_v41/program/program.h"

#include "core/arena.h"
#include "core/sha256.h"
#include "models/deepseek_v41/execution/forward.h"
#include "models/deepseek_v41/execution/routing_stats.h"

#include <chrono>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

namespace ninfer::models::deepseek_v41 {

struct PrefixEntry {
    std::vector<TokenId> tokens;
    std::vector<std::uint8_t> image_key;
    PrefixCheckpoint checkpoint;
    std::vector<float> last_logits;
};

// NINFER_DEBUG_DS41_PROFILE totals since the last report. Host wall times; each forward ends
// in a logits copy and a stream sync, so they include the device work.
struct RoundProfile {
    std::uint64_t rounds        = 0;
    std::uint64_t committed     = 0;
    std::uint64_t verifies      = 0;
    std::uint64_t verify_tokens = 0;
    std::uint64_t verify_ns     = 0;
    std::uint64_t singles       = 0;
    std::uint64_t skipped       = 0;
    std::uint64_t single_ns     = 0;
    std::uint64_t draft_ns      = 0;
    std::uint64_t seed_ns       = 0;
    std::chrono::steady_clock::time_point since{};
};

struct Program::Impl {
    Impl(LoadedModel& loaded, ProgramOptions options, cudaStream_t stream_in);

    [[nodiscard]] bool owns(SequenceHandle sequence) const noexcept;
    [[nodiscard]] std::uint32_t reuse_for(const detail::RequestPlan& plan) const;
    void remember_prompt();
    void encode_images();
    [[nodiscard]] std::uint32_t prefill_width(std::uint32_t fed) const;
    void seed_draft();
    void forward_tokens(const TokenId* tokens, int n, int start_pos, bool all_logits);
    [[nodiscard]] TokenId sample_row(const float* row);
    [[nodiscard]] TokenId draw_row(const float* row, int exclude);
    [[nodiscard]] double probability(const float* row, TokenId token) const;
    [[nodiscard]] PendingBatch stage(TokenId token, runtime::ExecutionTiming timing);
    [[nodiscard]] PendingBatch speculative_round(std::uint32_t remaining,
                                                 std::chrono::steady_clock::time_point start,
                                                 runtime::TokenMaskProvider* provider);
    // Grammar masks for the next token and, after each draft, the one following it. Without
    // a constraint the rows are sampled as they are.
    void fill_masks(runtime::TokenMaskProvider* provider, std::span<const TokenId> drafts);
    [[nodiscard]] const float* masked(const float* row, int position);
    [[nodiscard]] bool mask_failed(std::uint32_t produced) const noexcept;
    void commit_round(std::uint32_t accepted);
    void shorten_to(int pos);
    void clear_lane() noexcept;
    void report_rounds();
    void report_prefill(std::uint32_t width, std::uint64_t forward_ns);

    LoadedModel* model = nullptr;
    SequenceState state;
    cudaStream_t stream = nullptr;
    std::uint32_t capacity = 0;
    std::uint32_t chunk    = 1;
    float draft_confidence = kDefaultDraftConfidence;
    RoutingStats routing;
    bool routing_loaded = false;
    std::unique_ptr<DraftLengthPolicy> policy;
    std::vector<float> logits;
    std::vector<PrefixEntry> prefixes;
    bool images_ready = false;

    std::shared_ptr<detail::RequestPlan> plan;
    bool binding  = false;
    bool occupied = false;
    bool prefilled = false;
    std::uint32_t fed = 0;
    std::uint32_t reuse = 0;
    bool has_next = false;
    TokenId next_id = 0;
    std::uint64_t epoch = 1;
    std::uint64_t transaction = 1;
    SequenceHandle handle;
    runtime::BeginSummary begin;
    std::vector<TokenId> pending_tokens;
    std::vector<std::int32_t> pending_counts;
    TokenId pending_token = 0;
    runtime::ExecutionTiming pending_timing;
    bool mask_active        = false;
    std::uint32_t mask_dead = 0;
    std::vector<std::uint32_t> mask_words;
    std::vector<float> masked_logits;
    mutable std::mt19937_64 rng;

    bool speculating = false;
    bool round_pending = false;
    std::uint32_t round_drafts = 0;
    std::uint32_t round_agreed = 0;
    std::uint32_t round_kept   = 0;
    std::vector<TokenId> round_ids;
    DraftCalibration calibration;
    std::vector<float> round_confidence;
    int single_streak = 0;
    bool draft_stale  = false;
    SpeculativeStats spec_stats;
    int profile_every = 0;
    RoundProfile profile;

    std::size_t awake_cursor = 0;
    DeviceBuffer awake_sink;
};

} // namespace ninfer::models::deepseek_v41
