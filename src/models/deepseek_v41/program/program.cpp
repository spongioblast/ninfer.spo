#include "models/deepseek_v41/program/program_internal.h"

#include "models/deepseek_v41/load/vision_state.h"

#include "models/deepseek_v41/execution/hybrid.h"

#include "core/runtime_options.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::deepseek_v41 {

void defer_routed_experts(LoadOptions& options) { options.defer_experts = true; }

namespace {

int sequence_batch_cap(const LoadedModel& loaded, const ProgramOptions& options) {
    const std::uint32_t floor_batch = std::max<std::uint32_t>(
        {options.prefill_chunk, static_cast<std::uint32_t>(std::max(loaded.config.window, 1)),
         static_cast<std::uint32_t>(std::max(loaded.config.block_size, 1)),
         static_cast<std::uint32_t>(kMaxVerify), 1024U});
    return static_cast<int>(std::min<std::uint32_t>(std::max(options.capacity, 1U), floor_batch));
}

// A checkpoint fits a request whose first images are the checkpoint's and whose other images
// all start after the checkpoint's tokens: an agent turn that adds a screenshot keeps its cache.
bool images_extend(const PrefixEntry& entry, const detail::RequestPlan& request) {
    if (entry.image_key.size() > request.image_key.size() ||
        !std::equal(entry.image_key.begin(), entry.image_key.end(), request.image_key.begin())) {
        return false;
    }
    std::size_t held = 0;
    for (const VisionImage& image : request.images) {
        if (held < entry.image_key.size()) {
            held += image.content_hash.size();
            continue;
        }
        if (image.span_start < entry.tokens.size()) { return false; }
    }
    return held == entry.image_key.size();
}

runtime::ExecutionTiming timed(std::chrono::steady_clock::time_point start) {
    runtime::ExecutionTiming timing;
    timing.device_wait_ns = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start)
            .count());
    return timing;
}

// NINFER_ROUTING_DUMP: one line per routed layer, "layer rows ids...", for the offline
// hot-set replay. Copies the ids back and synchronises the stream, so it is a diagnostic only.
void dump_route_line(int layer, const std::int32_t* ids, int n, int k, cudaStream_t stream, void* user) {
    auto* file = static_cast<std::FILE*>(user);
    std::vector<std::int32_t> host(static_cast<std::size_t>(n) * k);
    if (cudaMemcpyAsync(host.data(), ids, host.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream) !=
            cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        return;
    }
    std::fprintf(file, "%d %d", layer, n);
    for (const std::int32_t id : host) { std::fprintf(file, " %d", id); }
    std::fputc('\n', file);
    std::fflush(file);
}

int argmax_of(const float* row, int vocab) {
    int best = 0;
    float value = row[0];
    for (int i = 1; i < vocab; ++i) {
        if (row[i] > value) {
            value = row[i];
            best  = i;
        }
    }
    return best;
}

// Appends the k largest entries of `row`, most likely first, as logprobs against `log_total`.
void append_top(const float* row, int vocab, double log_total, TopTokenScores& out) {
    std::vector<std::pair<float, TokenId>> heap;
    heap.reserve(out.k);
    const auto greater = std::greater<std::pair<float, TokenId>>();
    for (int i = 0; i < vocab; ++i) {
        if (heap.size() < out.k) {
            heap.emplace_back(row[i], i);
            std::push_heap(heap.begin(), heap.end(), greater);
        } else if (row[i] > heap.front().first) {
            std::pop_heap(heap.begin(), heap.end(), greater);
            heap.back() = {row[i], i};
            std::push_heap(heap.begin(), heap.end(), greater);
        }
    }
    std::sort_heap(heap.begin(), heap.end(), greater);
    for (const auto& [value, id] : heap) {
        out.ids.push_back(id);
        out.logprobs.push_back(static_cast<float>(static_cast<double>(value) - log_total));
    }
}

} // namespace

Program::Impl::Impl(LoadedModel& loaded, ProgramOptions options, cudaStream_t stream_in)
    : model(&loaded), state(loaded, static_cast<int>(options.capacity), sequence_batch_cap(loaded, options), stream_in),
      stream(stream_in),
      capacity(options.capacity), chunk(std::max(options.prefill_chunk, 1U)),
      draft_confidence(options.draft_confidence < 0.0F ? kDefaultDraftConfidence
                                                      : options.draft_confidence),
      policy(std::make_unique<FixedDraftLength>(options.draft_tokens)) {
    if (loaded.config.vocab <= 0) {
        throw std::invalid_argument("deepseek vocabulary is empty");
    }
    logits.resize(static_cast<std::size_t>(loaded.config.vocab));
    profile_every = runtime_switches().ds41_profile;
}

bool Program::Impl::owns(SequenceHandle sequence) const noexcept {
    return occupied && program::HandleAccess::owner(sequence) == this &&
           program::HandleAccess::epoch(sequence) == epoch;
}

std::uint32_t Program::Impl::reuse_for(const detail::RequestPlan& request) const {
    if (!request.allow_prefix_reuse || request.tokens.empty()) { return 0; }
    std::uint32_t best = 0;
    for (const PrefixEntry& entry : prefixes) {
        if (entry.tokens.size() > request.tokens.size() || entry.tokens.size() <= best) { continue; }
        if (!images_extend(entry, request)) { continue; }
        if (!std::equal(entry.tokens.begin(), entry.tokens.end(), request.tokens.begin())) { continue; }
        if (entry.last_logits.size() != static_cast<std::size_t>(model->config.vocab)) { continue; }
        best = static_cast<std::uint32_t>(entry.tokens.size());
    }
    return best;
}

void Program::Impl::remember_prompt() {
    if (plan == nullptr || !plan->allow_prefix_reuse || fed == 0 ||
        fed != static_cast<std::uint32_t>(state.length())) {
        return;
    }
    PrefixEntry entry;
    entry.tokens.assign(plan->tokens.begin(), plan->tokens.begin() + static_cast<std::ptrdiff_t>(fed));
    entry.image_key = plan->image_key;
    try {
        entry.checkpoint = capture_prefix(state, state.length(), stream);
        entry.last_logits.assign(logits.begin(), logits.begin() + model->config.vocab);
    } catch (const std::bad_alloc&) {
        prefixes.clear();
        prefixes.shrink_to_fit();
        std::fprintf(stderr, "ds41: host memory is short, prompt cache dropped (%u tokens not kept)\n", fed);
        return;
    }
    prefixes.erase(std::remove_if(prefixes.begin(), prefixes.end(),
                                  [&](const PrefixEntry& kept) { return kept.tokens == entry.tokens; }),
                   prefixes.end());
    prefixes.push_back(std::move(entry));
    constexpr std::size_t kKeep = 4;
    if (prefixes.size() > kKeep) {
        prefixes.erase(prefixes.begin(), prefixes.begin() + static_cast<std::ptrdiff_t>(prefixes.size() - kKeep));
    }
}

void Program::Impl::encode_images() {
    if (images_ready || plan == nullptr || plan->images.empty()) { return; }
    if (model->vision == nullptr || !model->vision->present) {
        throw std::invalid_argument("DeepSeek-V4.1 image prompt needs vision weights on the artifact");
    }
    for (const VisionImage& image : plan->images) {
        if (!image.payload || image.payload->prepared.patches.empty()) {
            throw std::invalid_argument("deepseek image has no patches");
        }
        const auto& patches = image.payload->prepared.patches;
        ninfer::DeviceBuffer device(patches.size() * sizeof(patches.front()));
        device.copy_from_host(patches.data(), device.bytes);
        encode_image(*model, device.p, image.n_vit_h, image.n_vit_w, nullptr, image.content_hash.data(),
                     stream);
        const cudaError_t sync = cudaStreamSynchronize(stream);
        if (sync != cudaSuccess) {
            throw std::runtime_error(std::string("vision encode: ") + cudaGetErrorString(sync));
        }
    }
    images_ready = true;
}

std::uint32_t Program::Impl::prefill_width(std::uint32_t fed) const {
    if (plan == nullptr) { return chunk; }
    const auto total = static_cast<std::uint32_t>(plan->tokens.size());
    if (fed >= total) { return 0; }
    std::uint32_t width = std::min(chunk, total - fed);
    if (!occupied || plan->images.empty()) { return width; }
    bool grew = true;
    while (grew) {
        grew = false;
        for (const VisionImage& image : plan->images) {
            const std::uint32_t begin = image.span_start;
            const std::uint32_t end   = image.span_start + image.n_tokens;
            if (begin < fed && end > fed) {
                throw std::logic_error("deepseek prefill resumed inside an image span");
            }
            if (begin > fed && begin < fed + width && end > fed + width) {
                width = begin - fed;
                grew  = true;
            } else if (begin == fed && end > fed + width) {
                width = end - fed;
                grew  = true;
            }
        }
    }
    return std::min(width, total - fed);
}

void Program::Impl::clear_lane() noexcept {
    occupied   = false;
    prefilled  = false;
    binding    = false;
    has_next   = false;
    fed        = 0;
    reuse      = 0;
    round_pending = false;
    images_ready  = false;
    pending_tokens.clear();
    pending_counts.clear();
}

PendingBatch Program::Impl::stage(TokenId token, runtime::ExecutionTiming timing) {
    pending_token  = token;
    pending_tokens = {token};
    pending_counts.clear();
    pending_timing = timing;
    ++transaction;
    PendingBatch batch = program::HandleAccess::make_pending(
        this, transaction, std::span<const SequenceHandle>(&handle, 1), 1, pending_tokens, {}, 1, timing);
    program::HandleAccess::constraint_failed(batch, 0, mask_failed(1));
    return batch;
}

Program::Program(LoadedModel& model, ProgramOptions options, cudaStream_t stream) {
    const int batch_cap = sequence_batch_cap(model, options);
    // SequenceState installs GpuResidentExperts when max_batch exceeds expert_cap. Raising the
    // cap first leaves that slot empty so HybridExperts can own it without a second upload.
    if (options.hybrid) {
        model.expert_cap = std::max(model.expert_cap, batch_cap);
    }
    impl_ = std::make_unique<Impl>(model, options, stream);
    if (!runtime_switches().ds41_dump.empty()) { set_activation_dump(runtime_switches().ds41_dump); }
    if (!runtime_switches().routing_dump.empty()) {
        static std::FILE* routes = std::fopen(runtime_switches().routing_dump.c_str(), "ab");
        if (routes != nullptr) { set_route_observer(dump_route_line, routes); }
    }
    if (!options.hybrid) { return; }
    HybridOptions placement;
    placement.max_seq = batch_cap;
    placement.adapt = runtime_switches().expert_adapt;
    placement.decode_swaps = runtime_switches().ds41_decode_swaps;
    placement.swap_policy = runtime_switches().ds41_swap_policy;
    placement.prefill_lift = runtime_switches().ds41_prefill_lift;
    placement.profile_pool = runtime_switches().ds41_profile > 0;
    placement.cpu_threads_per_node = options.expert_cpu_threads;
    if (!options.expert_placement.empty()) {
        placement.placement_path = options.expert_placement.string();
    }
    placement.artifact_path = model.artifact_path;
    if (options.expert_vram_mib > 0) {
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        const cudaError_t info = cudaMemGetInfo(&free_bytes, &total_bytes);
        if (info != cudaSuccess) {
            throw std::runtime_error(std::string("expert vram budget: ") + cudaGetErrorString(info));
        }
        const Config& cfg = model.config;
        const std::size_t kv =
            static_cast<std::size_t>(cfg.blocks()) * (cfg.window + kMaxVerify) * cfg.head_dim * 2u +
            static_cast<std::size_t>(std::max(batch_cap, 1)) * cfg.hidden * 48u;
        constexpr std::size_t kWorkspace = 64ull << 20;
        const std::size_t want = static_cast<std::size_t>(options.expert_vram_mib) << 20;
        const std::size_t room = free_bytes > kv + kWorkspace ? free_bytes - kv - kWorkspace : 0;
        if (want > room) {
            throw std::invalid_argument("expert vram budget is larger than the free device memory");
        }
        placement.safety_bytes = room - want;
    }
    model.experts =
        std::make_unique<HybridExperts>(model.config, model.weights.layers, std::move(placement));
    model.expert_cap = batch_cap;
}

Program::~Program() = default;

RequestBasePlan Program::plan_request(PreparedPrompt&& prompt,
                                      const runtime::ResolvedExecutionOptions& options) {
    if (prompt.tokens().empty()) { throw std::invalid_argument("deepseek prompt is empty"); }
    if (prompt.tokens().size() > impl_->capacity) {
        throw std::invalid_argument("deepseek prompt does not fit the context");
    }
    auto plan                = std::make_shared<detail::RequestPlan>();
    plan->tokens             = prompt.tokens();
    plan->token_types        = prompt.token_types();
    if (plan->token_types.size() < plan->tokens.size()) {
        plan->token_types.resize(plan->tokens.size(), -1);
    }
    plan->images = prompt.vision_images();
    plan->image_mask.assign(plan->tokens.size(), 0);
    for (std::size_t index = 0; index < plan->token_types.size() && index < plan->image_mask.size();
         ++index) {
        if (plan->token_types[index] != -1) { plan->image_mask[index] = 1; }
    }
    for (const VisionImage& image : plan->images) {
        plan->image_key.insert(plan->image_key.end(), image.content_hash.begin(), image.content_hash.end());
    }
    plan->sampling           = options.sampling;
    plan->allow_prefix_reuse = options.allow_prefix_reuse;
    plan->summary.prompt_tokens           = static_cast<std::uint32_t>(plan->tokens.size());
    plan->summary.requested_output_tokens = options.requested_output_tokens;
    plan->summary.effective_output_tokens = options.requested_output_tokens;
    plan->summary.effective_limit_reason  = FinishReason::OutputLimit;
    const std::uint32_t room = impl_->capacity - plan->summary.prompt_tokens + 1U;
    if (plan->summary.effective_output_tokens > room) {
        plan->summary.effective_output_tokens = room;
        plan->summary.effective_limit_reason  = FinishReason::ContextCapacity;
    }
    plan->summary.publish_continuation = false;
    return RequestBasePlan(std::move(plan));
}

std::vector<float> Program::causal_score(PreparedPrompt&& prompt, std::uint32_t first_target,
                                         TopTokenScores* top) {
    if (top != nullptr) {
        if (top->k == 0 || top->k > static_cast<std::uint32_t>(impl_->model->config.vocab)) {
            throw std::invalid_argument("deepseek causal top-k must be in [1,vocab]");
        }
        top->ids.clear();
        top->logprobs.clear();
    }
    if (impl_->occupied || impl_->binding) {
        throw std::logic_error("deepseek causal scoring needs an idle program");
    }
    const auto& tokens = prompt.tokens();
    if (tokens.size() < 2 || tokens.size() > impl_->capacity || first_target == 0 ||
        first_target >= tokens.size()) {
        throw std::invalid_argument("causal score window is outside the context");
    }
    std::vector<float> scores;
    scores.reserve(tokens.size() - first_target);
    const int vocab = impl_->model->config.vocab;
    for (std::uint32_t cursor = 0; cursor + 1 < tokens.size();) {
        const std::uint32_t width =
            std::min(impl_->chunk, static_cast<std::uint32_t>(tokens.size() - 1U - cursor));
        const auto forward_start = std::chrono::steady_clock::now();
        impl_->forward_tokens(tokens.data() + cursor, static_cast<int>(width), static_cast<int>(cursor),
                              true);
        impl_->report_prefill(width, static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                         std::chrono::steady_clock::now() - forward_start)
                                         .count()));
        for (std::uint32_t column = 0; column < width; ++column) {
            const std::uint32_t position = cursor + column;
            if (position + 1 < first_target) { continue; }
            const float* row = impl_->logits.data() + static_cast<std::size_t>(column) * vocab;
            const TokenId target = tokens[position + 1U];
            float peak = row[0];
            for (int i = 1; i < vocab; ++i) { peak = std::max(peak, row[i]); }
            double sum = 0.0;
            for (int i = 0; i < vocab; ++i) { sum += std::exp(static_cast<double>(row[i] - peak)); }
            const double prob = std::exp(static_cast<double>(row[target] - peak)) / sum;
            scores.push_back(static_cast<float>(std::log(std::max(prob, 1.0e-30))));
            if (top != nullptr) { append_top(row, vocab, static_cast<double>(peak) + std::log(sum), *top); }
        }
        cursor += width;
    }
    return scores;
}

runtime::ResourceReservation Program::reserve_units(std::span<const ExecutionUnit> units) {
    if (units.size() != 1 || !impl_->owns(units[0].sequence)) {
        throw std::logic_error("deepseek reservation does not match the active sequence");
    }
    return {.reserved = true};
}

BindingReservation Program::start_binding(const RequestBasePlan& base, runtime::LaneId lane,
                                          const SourceCandidate& source, ResumeState*,
                                          ExecutionUnitKind, std::uint32_t) {
    if (lane.value != 0 || impl_->binding || impl_->occupied) {
        return {.reserved = false, .source_valid = true, .capacity_possible = true};
    }
    const std::uint32_t reuse = impl_->reuse_for(*base.impl_);
    if (source.checkpoint || source.reused_tokens != reuse) {
        return {.reserved = false, .source_valid = false, .capacity_possible = true};
    }
    impl_->plan    = base.impl_;
    impl_->binding = true;
    impl_->reuse   = reuse;
    impl_->begin   = {.prompt_tokens        = base.summary().prompt_tokens,
                      .reused_prompt_tokens = reuse,
                      .prefix_reuse_path = reuse != 0 ? PrefixReusePath::Checkpoint : PrefixReusePath::Root};
    return {.reserved = true};
}

ContextProgress Program::poll_context(runtime::CancellationFlagView cancellation) {
    ContextProgress progress;
    progress.kind = ContextOperationKind::Bind;
    if (!impl_->binding) { return progress; }
    progress.advanced = true;
    progress.complete = true;
    if (cancellation.requested()) {
        impl_->binding = false;
        impl_->plan.reset();
        return progress;
    }
    impl_->rng.seed(impl_->plan->sampling.seed);
    impl_->fed = 0;
    if (impl_->reuse > 0) {
        const auto found = std::find_if(
            impl_->prefixes.begin(), impl_->prefixes.end(), [&](const PrefixEntry& entry) {
                return entry.tokens.size() == impl_->reuse && images_extend(entry, *impl_->plan);
            });
        if (found == impl_->prefixes.end()) {
            throw std::logic_error("deepseek prefix checkpoint disappeared before bind");
        }
        const auto restore_start = std::chrono::steady_clock::now();
        restore_prefix(impl_->state, found->checkpoint, impl_->stream);
        if (impl_->profile_every > 0) {
            std::fprintf(stderr, "ds41 profile: reused %u prompt tokens, restore %.1f ms (%.1f MiB)\n", impl_->reuse,
                         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - restore_start)
                             .count(),
                         static_cast<double>(found->checkpoint.bytes()) / double{1 << 20});
            std::fflush(stderr);
        }
        impl_->logits = found->last_logits;
        impl_->fed = impl_->reuse;
    }
    impl_->speculating = impl_->policy && impl_->policy->draft_tokens() > 0;
    impl_->spec_stats  = {};
    impl_->single_streak = 0;
    if (impl_->speculating) {
        impl_->spec_stats.backend      = SpeculativeBackend::Mtp;
        impl_->spec_stats.enabled      = true;
        impl_->spec_stats.draft_window = impl_->policy->draft_tokens();
        impl_->spec_stats.accepted_per_position.assign(impl_->policy->draft_tokens(), 0);
    }
    impl_->images_ready  = false;
    impl_->occupied      = true;
    impl_->prefilled     = false;
    impl_->has_next      = false;
    impl_->round_pending = false;
    impl_->pending_tokens.clear();
    impl_->handle = program::HandleAccess::make_sequence(impl_.get(), runtime::LaneId{0}, impl_->epoch);
    impl_->binding         = false;
    progress.published     = true;
    progress.sequence      = impl_->handle;
    return progress;
}

bool Program::has_context_transaction() const noexcept { return impl_->binding; }

PrefillProgress Program::advance_prefill(SequenceHandle sequence, runtime::ExecutionTiming*,
                                         runtime::TokenMaskProvider* masks) {
    if (!impl_->owns(sequence) || impl_->prefilled) {
        throw std::logic_error("deepseek prefill sequence is not waiting");
    }
    const auto start = std::chrono::steady_clock::now();
    const auto& tokens = impl_->plan->tokens;
    const auto total   = static_cast<std::uint32_t>(tokens.size());
    PrefillProgress progress;
    progress.summary = impl_->begin;
    if (impl_->fed < total) {
        const std::uint32_t width = impl_->prefill_width(impl_->fed);
        const auto forward_start = std::chrono::steady_clock::now();
        impl_->forward_tokens(tokens.data() + impl_->fed, static_cast<int>(width),
                              static_cast<int>(impl_->fed), false);
        impl_->report_prefill(width, static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                         std::chrono::steady_clock::now() - forward_start)
                                         .count()));
        impl_->fed += width;
        progress.processed_prompt_tokens = width;
        if (impl_->fed < total) {
            progress.timing = timed(start);
            return progress;
        }
    }
    impl_->fill_masks(masks, {});
    const TokenId next = impl_->sample_row(impl_->masked(impl_->logits.data(), 0));
    if (impl_->speculating) { impl_->seed_draft(); }
    const auto remember_start = std::chrono::steady_clock::now();
    impl_->remember_prompt();
    if (impl_->profile_every > 0) {
        std::fprintf(stderr, "ds41 profile: prompt end, seed %.1f ms, checkpoint %.1f ms (%.1f MiB)\n",
                     static_cast<double>(impl_->profile.seed_ns) / 1.0e6,
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - remember_start)
                         .count(),
                     impl_->prefixes.empty() ? 0.0
                                             : static_cast<double>(impl_->prefixes.back().checkpoint.bytes()) /
                                                   double{1 << 20});
        std::fflush(stderr);
    }
    impl_->prefilled  = true;
    progress.complete = true;
    progress.processed_prompt_tokens =
        progress.processed_prompt_tokens == 0 && impl_->reuse == total ? 0 : progress.processed_prompt_tokens;
    progress.timing = timed(start);
    progress.pending.emplace(impl_->stage(next, progress.timing));
    return progress;
}

ReplayProgress Program::advance_replay(SequenceHandle, runtime::ExecutionTiming*) {
    throw std::logic_error("deepseek replay is not wired");
}

PendingBatch Program::decode(std::span<const SequenceHandle> sequences,
                             std::span<const runtime::RoundBudget> budgets, runtime::ExecutionTiming*,
                             runtime::TokenMaskProvider* masks) {
    if (sequences.size() != 1 || budgets.size() != 1 || !impl_->owns(sequences[0]) || !impl_->has_next) {
        throw std::logic_error("deepseek decode has no accepted token to feed");
    }
    if (impl_->fed >= impl_->capacity) {
        throw std::logic_error("deepseek decode ran past the context");
    }
    const auto start = std::chrono::steady_clock::now();
    if (impl_->speculating) {
        return impl_->speculative_round(budgets[0].generated_tokens_remaining, start, masks);
    }
    impl_->forward_tokens(&impl_->next_id, 1, static_cast<int>(impl_->fed), false);
    impl_->fill_masks(masks, {});
    const TokenId next = impl_->sample_row(impl_->masked(impl_->logits.data(), 0));
    ++impl_->fed;
    impl_->has_next = false;
    return impl_->stage(next, timed(start));
}

runtime::ExecutionTiming Program::append_forced_tokens(std::span<const SequenceHandle>,
                                                       std::span<const TokenId>, std::uint32_t,
                                                       std::span<const std::optional<std::uint32_t>>,
                                                       runtime::ExecutionTiming*) {
    throw std::logic_error("deepseek has no forced target-control tokens");
}

CommitResult Program::commit(PendingBatch&& pending, std::span<const runtime::CommitDecision> decisions,
                             runtime::CommitObservation, runtime::ExecutionTiming*) {
    if (program::HandleAccess::owner(pending) != impl_.get() ||
        program::HandleAccess::transaction(pending) != impl_->transaction || decisions.size() != 1) {
        throw std::logic_error("deepseek commit does not match the pending batch");
    }
    const runtime::CommitDecision& decision = decisions[0];
    if (impl_->round_pending) {
        const bool dropped = decision.failed || decision.cancelled;
        impl_->commit_round(dropped ? 0U : decision.accepted_tokens);
    } else if (!decision.failed && !decision.cancelled && decision.accepted_tokens == 1) {
        impl_->next_id  = impl_->pending_token;
        impl_->has_next = true;
    } else if (decision.accepted_tokens != 0) {
        throw std::logic_error("deepseek commit accepted an unexpected token count");
    }
    if (impl_->profile_every > 0) {
        ++impl_->profile.rounds;
        impl_->profile.committed += decision.accepted_tokens;
        impl_->report_rounds();
    }
    impl_->pending_tokens.clear();
    program::HandleAccess::consume(pending);
    CommitResult result;
    result.row_count = 1;
    result.timing    = impl_->pending_timing;
    const SpeculativeStats& stats = impl_->spec_stats;
    result.rows[0].speculative_counters = {stats.rounds, stats.drafted_tokens, stats.accepted_tokens,
                                           stats.fallback_steps};
    if (decision.failed || decision.cancelled) { result.rows[0].speculative = stats; }
    result.rows[0].disposition = decision.failed      ? runtime::CommitDisposition::FailedReleased
                                 : decision.cancelled ? runtime::CommitDisposition::CancelledReleased
                                 : decision.terminal  ? runtime::CommitDisposition::Finishable
                                                      : runtime::CommitDisposition::Active;
    return result;
}

DiscardResult Program::abort_pending(PendingBatch&& pending) noexcept {
    if (program::HandleAccess::owner(pending) != impl_.get() ||
        program::HandleAccess::transaction(pending) != impl_->transaction) {
        return {};
    }
    impl_->round_pending = false;
    impl_->pending_tokens.clear();
    program::HandleAccess::consume(pending);
    return {.status = runtime::ConsumeStatus::Consumed, .row_count = 1};
}

FinishResult Program::finish(SequenceHandle sequence) noexcept {
    if (!impl_->owns(sequence)) { return {}; }
    ++impl_->epoch;
    auto stats = std::move(impl_->spec_stats);
    impl_->clear_lane();
    impl_->plan.reset();
    return {.status = runtime::ConsumeStatus::Consumed, .speculative = std::move(stats)};
}

AbortResult Program::abort(SequenceHandle sequence) noexcept {
    if (!impl_->owns(sequence)) { return {}; }
    ++impl_->epoch;
    auto stats = std::move(impl_->spec_stats);
    impl_->clear_lane();
    impl_->plan.reset();
    return {.status = runtime::ConsumeStatus::Consumed, .speculative = std::move(stats)};
}

void Program::fail_all_cleanup() noexcept {
    impl_->prefixes.clear();
    impl_->clear_lane();
    impl_->plan.reset();
}

PhysicalUsageSnapshot Program::physical_usage() const noexcept {
    PhysicalUsageSnapshot usage;
    usage.capacity.main_kv_pages = impl_->capacity;
    return usage;
}

MemorySummary Program::memory_summary() const noexcept {
    MemorySummary summary;
    summary.max_context = impl_->capacity;
    summary.kv_capacity = impl_->capacity;
    summary.kv_cache    = KvCacheStorage::BFloat16;
    return summary;
}

void Program::reset_memory_peaks() noexcept {}

} // namespace ninfer::models::deepseek_v41
