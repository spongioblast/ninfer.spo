#include "models/deepseek_v41/program/program_internal.h"

#include "ninfer/ops/read_through.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::models::deepseek_v41 {
namespace {

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("deepseek program: ") + what + ": " + cudaGetErrorString(status));
    }
}

} // namespace

bool Program::keep_awake_burst(std::chrono::microseconds budget, const std::function<bool()>& stop) {
    Impl& lane = *impl_;
    const artifact::MaterializedArtifact* weights = lane.model->artifact.get();
    const auto* base = weights != nullptr ? static_cast<const std::byte*>(weights->device_base()) : nullptr;
    const std::size_t total = weights != nullptr ? weights->device_used() & ~std::size_t{15} : 0;
    if (base == nullptr || total == 0 || (reinterpret_cast<std::uintptr_t>(base) & 15U) != 0) {
        return false;
    }
    if (lane.awake_sink.p == nullptr) {
        lane.awake_sink = DeviceBuffer(sizeof(std::uint32_t));
        lane.awake_sink.fill(0);
    }
    constexpr std::size_t kPiece = std::size_t{64} << 20;
    const auto started = std::chrono::steady_clock::now();
    while (!stop() && std::chrono::steady_clock::now() - started < budget) {
        if (lane.awake_cursor >= total) { lane.awake_cursor = 0; }
        const std::size_t bytes = std::min(kPiece, total - lane.awake_cursor);
        ops::read_through(base + lane.awake_cursor, bytes, static_cast<std::uint32_t*>(lane.awake_sink.p),
                          lane.stream);
        check(cudaStreamSynchronize(lane.stream), "keep awake sync");
        lane.awake_cursor += bytes;
    }
    return true;
}

std::optional<SourceCandidate> Program::inspect_source(const RequestBasePlan& base,
                                                       std::optional<CheckpointHandle> checkpoint, bool,
                                                       std::span<const CheckpointHandle>,
                                                       std::span<const CheckpointHandle>) const {
    if (checkpoint) { return std::nullopt; }
    SourceCandidate source;
    source.reused_tokens  = impl_->reuse_for(*base.impl_);
    source.remaining_work = runtime::make_prefill_work(
        source.reused_tokens, base.summary().prompt_tokens - source.reused_tokens, 0, 0, impl_->chunk);
    return source;
}

PrefixShortlistKey Program::checkpoint_key(CheckpointHandle, std::uint32_t) const { return {}; }

runtime::ContextResourceUsage Program::checkpoint_footprint(std::span<const CheckpointHandle>) const {
    return {};
}

CheckpointSummary Program::checkpoint_summary(CheckpointHandle) const { return {}; }

CheckpointMetadata Program::checkpoint_metadata(CheckpointHandle) const { return {}; }

bool Program::checkpoint_matches(CheckpointHandle, const RequestBasePlan&) const { return false; }

std::uint32_t Program::checkpoint_recovery_frontier(CheckpointHandle, const RequestBasePlan&,
                                                    std::uint32_t target) const {
    return target;
}

std::uint64_t Program::checkpoint_recovery_loss(std::span<const CheckpointHandle>,
                                                std::span<const CheckpointHandle>) const {
    return 0;
}

bool Program::valid_checkpoint(CheckpointHandle) const noexcept { return false; }

bool Program::release_checkpoint(CheckpointHandle) noexcept { return false; }

bool Program::revoke_snapshot(ResumeState&) noexcept { return false; }

runtime::ContextResourceUsage Program::snapshot_resources(const ResumeState&) const { return {}; }

std::size_t Program::host_bytes_released(std::span<const CheckpointHandle>) const { return 0; }

std::optional<std::size_t> Program::pause_host_bytes(SequenceHandle) const { return std::nullopt; }

std::size_t Program::release_redundant_host(std::span<const CheckpointHandle>,
                                            std::optional<SequenceHandle>) {
    return 0;
}

bool Program::reclaim_capture_reservation(runtime::ContextResourceUsage) { return false; }

void Program::release_units(std::span<const SequenceHandle>) noexcept {}

bool Program::start_capture(SequenceHandle) { return false; }

bool Program::capture_is_input(SequenceHandle) const { return false; }

std::optional<CapturePreparation> Program::prepare_capture(SequenceHandle) { return std::nullopt; }

void Program::skip_capture(SequenceHandle) {}

ContextReclaimPlan Program::plan_reclaim(std::span<const CheckpointHandle>,
                                         std::span<const CheckpointHandle>,
                                         runtime::ContextResourceUsage) const {
    return {};
}

std::vector<ContextRelease> Program::plan_releases(std::span<const CheckpointHandle>,
                                                   std::span<const CheckpointHandle>,
                                                   runtime::ContextResourceUsage) const {
    return {};
}

bool Program::start_demote(const ContextDemotion&) { return false; }

bool Program::start_pause(SequenceHandle, bool, runtime::ExecutionTiming*) { return false; }

bool Program::context_blocks(SequenceHandle) const noexcept { return false; }

bool Program::recovery_pending(SequenceHandle) const noexcept { return false; }

} // namespace ninfer::models::deepseek_v41
