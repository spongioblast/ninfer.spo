#pragma once

#include "models/gemma4/frontend/frontend.h"
#include "models/gemma4/load.h"
#include "models/gemma4/program/contract.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>

namespace ninfer {
struct DeviceContext;
}

namespace ninfer::models::gemma4 {

// Retained prompt prefixes: `device_slots` sliding-window snapshots on the device, a pinned host
// arena of `host_bytes`, and `extra_tokens` of global KV pages that checkpoints may hold beyond
// the live sequence's. `history` off keeps only the live cache.
struct CacheBudget {
    bool history               = true;
    std::uint32_t device_slots = 0;
    std::size_t host_bytes     = 0;
    std::uint32_t extra_tokens = 0;
};

class Program {
public:
    // One lane with `capacity` KV positions; prefill runs in chunks of `prefill_chunk` tokens.
    // A nonzero `draft_tokens` (1..15, needs model.draft) drafts that many tokens per decode
    // round with the MTP assistant.
    Program(LoadedText& model, std::uint32_t capacity, std::uint32_t prefill_chunk,
            std::uint32_t draft_tokens, cudaStream_t stream, const CacheBudget& cache = {});
    ~Program();

    // KV bytes per position of the global layers; the sliding layers' ring is in fixed_bytes.
    [[nodiscard]] static std::size_t kv_bytes_per_token(const LoadedText& model);
    // Device bytes the Program needs besides the global layers' KV, with `device_slots`
    // checkpoint snapshots.
    [[nodiscard]] static std::size_t fixed_bytes(const LoadedText& model,
                                                 std::uint32_t prefill_chunk,
                                                 std::uint32_t device_slots = 0);

#include "program/program_methods.inc"

    // Reads the model's weights on the device, a piece at a time, for up to `budget` or until
    // `stop()` is true, going on where the last call ended. Writes nothing a request reads; it
    // keeps the device's clocks up while the engine has no request. False without weights to read.
    bool keep_awake_burst(std::chrono::microseconds budget, const std::function<bool()>& stop);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct RuntimeTypes {
    using Frontend          = gemma4::Frontend;
    using PreparedPrompt    = gemma4::PreparedPrompt;
    using OutputSession     = gemma4::OutputSession;
    using PublishedOutput   = gemma4::PublishedOutput;
    using RequestBasePlan   = gemma4::RequestBasePlan;
    using SequenceHandle    = gemma4::SequenceHandle;
    using CheckpointHandle  = gemma4::CheckpointHandle;
    using CheckpointSummary = gemma4::CheckpointSummary;
    using SourceCandidate   = gemma4::SourceCandidate;
    using ResumeState       = gemma4::ResumeState;
    using ExecutionUnit     = gemma4::ExecutionUnit;
    using ExecutionUnitKind = gemma4::ExecutionUnitKind;
    using ContextProgress   = gemma4::ContextProgress;
    using PendingBatch      = gemma4::PendingBatch;
    using PrefillProgress   = gemma4::PrefillProgress;
    using ReplayProgress    = gemma4::ReplayProgress;
    using CommitResult      = gemma4::CommitResult;
    using DiscardResult     = gemma4::DiscardResult;
    using FinishResult      = gemma4::FinishResult;
    using AbortResult       = gemma4::AbortResult;
    using Program           = gemma4::Program;
    using CacheSessionKey   = std::uint64_t;
};

} // namespace ninfer::models::gemma4
