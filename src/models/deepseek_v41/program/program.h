#pragma once

#include "models/deepseek_v41/frontend/frontend.h"
#include "models/deepseek_v41/load/load.h"
#include "models/deepseek_v41/program/contract.h"
#include "models/deepseek_v41/program/draft_gate.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <vector>

namespace ninfer::models::deepseek_v41 {

// How many DSpark tokens to propose on the next decode step. The fixed policy is the serve
// option. HybridExperts::expected_cold_experts is the later estimate; a policy may read it.
// The Program asks the policy every round and caps the result so the verify chunk fits
// rollback_to (kMaxVerify tokens, including the anchor).
class DraftLengthPolicy {
public:
    virtual ~DraftLengthPolicy()                                   = default;
    [[nodiscard]] virtual std::uint32_t draft_tokens() const = 0;
};

class FixedDraftLength final : public DraftLengthPolicy {
public:
    explicit FixedDraftLength(std::uint32_t tokens) : tokens_(tokens) {}
    [[nodiscard]] std::uint32_t draft_tokens() const override { return tokens_; }

private:
    std::uint32_t tokens_ = 0;
};

// Hybrid boot leaves routed experts in the artifact. Call this before load_model.
void defer_routed_experts(LoadOptions& options);

struct ProgramOptions {
    std::uint32_t capacity       = 0;
    std::uint32_t prefill_chunk  = 1;
    std::uint32_t draft_tokens   = 0;
    bool hybrid                  = false;
    float draft_confidence       = kDefaultDraftConfidence;
    std::uint32_t expert_vram_mib = 0;
    std::filesystem::path expert_placement;
    int expert_cpu_threads = 0;
};

// One sequence. Prefill runs in chunks of `prefill_chunk`. A nonzero `draft_tokens` proposes
// that many greedy DSpark tokens per decode step (`--spec mtp` or `--spec dspark`; the metrics
// backend stays MTP so the existing acceptance counters apply).
class Program {
public:
    Program(LoadedModel& model, ProgramOptions options, cudaStream_t stream);
    ~Program();

#include "program/program_methods.inc"

    bool keep_awake_burst(std::chrono::microseconds budget, const std::function<bool()>& stop);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct RuntimeTypes {
    using Frontend          = deepseek_v41::Frontend;
    using PreparedPrompt    = deepseek_v41::PreparedPrompt;
    using OutputSession     = deepseek_v41::OutputSession;
    using PublishedOutput   = deepseek_v41::PublishedOutput;
    using RequestBasePlan   = deepseek_v41::RequestBasePlan;
    using SequenceHandle    = deepseek_v41::SequenceHandle;
    using CheckpointHandle  = deepseek_v41::CheckpointHandle;
    using CheckpointSummary = deepseek_v41::CheckpointSummary;
    using SourceCandidate   = deepseek_v41::SourceCandidate;
    using ResumeState       = deepseek_v41::ResumeState;
    using ExecutionUnit     = deepseek_v41::ExecutionUnit;
    using ExecutionUnitKind = deepseek_v41::ExecutionUnitKind;
    using ContextProgress   = deepseek_v41::ContextProgress;
    using PendingBatch      = deepseek_v41::PendingBatch;
    using PrefillProgress   = deepseek_v41::PrefillProgress;
    using ReplayProgress    = deepseek_v41::ReplayProgress;
    using CommitResult      = deepseek_v41::CommitResult;
    using DiscardResult     = deepseek_v41::DiscardResult;
    using FinishResult      = deepseek_v41::FinishResult;
    using AbortResult       = deepseek_v41::AbortResult;
    using Program           = deepseek_v41::Program;
    using CacheSessionKey   = std::uint64_t;
};

} // namespace ninfer::models::deepseek_v41
