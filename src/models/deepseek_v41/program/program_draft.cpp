#include "models/deepseek_v41/program/program_internal.h"

#include "core/runtime_options.h"
#include "models/deepseek_v41/execution/hybrid.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::models::deepseek_v41 {
namespace {

constexpr int kSkipAfter   = 2;
constexpr int kProbeEvery  = 4;

runtime::ExecutionTiming timed(std::chrono::steady_clock::time_point start) {
    runtime::ExecutionTiming timing;
    timing.device_wait_ns = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start)
            .count());
    return timing;
}

std::uint64_t since_ns(std::chrono::steady_clock::time_point start) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
}

double per(std::uint64_t ns, std::uint64_t count) {
    return count == 0 ? 0.0 : static_cast<double>(ns) / 1.0e6 / static_cast<double>(count);
}

int argmax_row(const float* row, int vocab) {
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

bool greedy_sample(const ResolvedSamplingParameters& sampling) {
    return sampling.temperature <= 0.0F || sampling.top_k <= 1;
}

std::function<DraftScriptSample(std::int32_t)>& draft_script() {
    static std::function<DraftScriptSample(std::int32_t)> script;
    return script;
}

DraftResult scripted_draft(const LoadedModel& model, std::int32_t token, const DraftScriptSample& sample) {
    const int block = std::max(model.config.block_size, 1);
    const int count = std::min(block, static_cast<int>(sample.continuation.size()));
    DraftResult drafted;
    drafted.ids.resize(static_cast<std::size_t>(count + 1));
    drafted.ids[0] = token;
    drafted.confidence.assign(static_cast<std::size_t>(count), 1.0F);
    for (int index = 0; index < count; ++index) {
        drafted.ids[static_cast<std::size_t>(index + 1)] = sample.continuation[static_cast<std::size_t>(index)];
        if (index < static_cast<int>(sample.confidence.size())) {
            drafted.confidence[static_cast<std::size_t>(index)] = sample.confidence[static_cast<std::size_t>(index)];
        }
    }
    return drafted;
}

} // namespace

void set_draft_script(std::function<DraftScriptSample(std::int32_t token)> script) {
    draft_script() = std::move(script);
}

void Program::Impl::forward_tokens(const TokenId* tokens, int n, int start_pos, bool all_logits) {
    if (n <= 0) { throw std::invalid_argument("deepseek forward is empty"); }
    const int rows = all_logits ? n : 1;
    const int vocab = model->config.vocab;
    logits.resize(static_cast<std::size_t>(rows) * static_cast<std::size_t>(vocab));
    ChunkRequest request;
    request.token_ids  = tokens;
    request.n          = n;
    request.start_pos  = start_pos;
    request.all_logits = all_logits;
    encode_images();
    std::vector<ImageSpan> spans;
    if (plan != nullptr && start_pos >= 0 &&
        start_pos + n <= static_cast<int>(plan->image_mask.size())) {
        request.image_mask = plan->image_mask.data() + start_pos;
        for (const VisionImage& image : plan->images) {
            const int begin = static_cast<int>(image.span_start);
            const int end   = begin + static_cast<int>(image.n_tokens);
            if (end <= start_pos || begin >= start_pos + n) { continue; }
            if (begin < start_pos || end > start_pos + n) {
                throw std::logic_error("deepseek image span crosses a forward chunk");
            }
            ImageSpan span;
            span.offset       = begin - start_pos;
            span.n_tokens     = static_cast<int>(image.n_tokens);
            span.types        = plan->token_types.data() + begin;
            span.content_hash = image.content_hash.data();
            spans.push_back(span);
        }
    }
    request.image_spans      = spans.empty() ? nullptr : spans.data();
    request.image_span_count = static_cast<int>(spans.size());
    forward_chunk(*model, state, request, logits.data(), nullptr, stream);
}

void Program::Impl::fill_masks(runtime::TokenMaskProvider* provider, std::span<const TokenId> drafts) {
    mask_dead   = 0;
    mask_active = provider != nullptr && provider->constrained(0);
    if (!mask_active) { return; }
    const std::size_t stride = (static_cast<std::size_t>(model->config.vocab) + 31U) / 32U;
    mask_words.assign((drafts.size() + 1U) * stride, 0U);
    mask_dead = provider->fill(0, drafts, mask_words);
    provider->uploaded(0, mask_words.size() * sizeof(std::uint32_t));
}

const float* Program::Impl::masked(const float* row, int position) {
    if (!mask_active) { return row; }
    const int vocab          = model->config.vocab;
    const std::size_t stride = (static_cast<std::size_t>(vocab) + 31U) / 32U;
    if (position < 0 || static_cast<std::size_t>(position + 1) * stride > mask_words.size()) {
        throw std::logic_error("deepseek grammar mask position is outside the round");
    }
    const std::uint32_t* bits = mask_words.data() + static_cast<std::size_t>(position) * stride;
    masked_logits.assign(row, row + vocab);
    constexpr float kForbidden = -std::numeric_limits<float>::infinity();
    for (int id = 0; id < vocab; ++id) {
        if ((bits[id / 32] & (1U << (id % 32))) == 0U) { masked_logits[static_cast<std::size_t>(id)] = kForbidden; }
    }
    return masked_logits.data();
}

bool Program::Impl::mask_failed(std::uint32_t produced) const noexcept {
    if (!mask_active || produced == 0) { return false; }
    const std::uint32_t reached = produced >= 32U ? ~0U : (1U << produced) - 1U;
    return (mask_dead & reached) != 0U;
}

TokenId Program::Impl::sample_row(const float* row) {
    if (plan == nullptr || greedy_sample(plan->sampling)) {
        return static_cast<TokenId>(argmax_row(row, model->config.vocab));
    }
    return draw_row(row, -1);
}

double Program::Impl::probability(const float* row, TokenId token) const {
    const int vocab = model->config.vocab;
    if (token < 0 || token >= vocab) { return 0.0; }
    if (greedy_sample(plan->sampling)) {
        return argmax_row(row, vocab) == token ? 1.0 : 0.0;
    }
    const float temperature = std::max(plan->sampling.temperature, 1.0e-6F);
    const int top_k = std::clamp(plan->sampling.top_k, 1, vocab);
    std::vector<int> order(static_cast<std::size_t>(vocab));
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + top_k, order.end(),
                      [&](int left, int right) { return row[left] > row[right]; });
    const double top_p = plan->sampling.top_p > 0.0F && plan->sampling.top_p < 1.0F
                             ? plan->sampling.top_p
                             : 1.0;
    double max_logit = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < top_k; ++i) {
        max_logit = std::max(max_logit, static_cast<double>(row[order[static_cast<std::size_t>(i)]]) /
                                            temperature);
    }
    std::vector<double> weights(static_cast<std::size_t>(top_k));
    double sum = 0.0;
    for (int i = 0; i < top_k; ++i) {
        weights[static_cast<std::size_t>(i)] = std::exp(
            static_cast<double>(row[order[static_cast<std::size_t>(i)]]) / temperature - max_logit);
        sum += weights[static_cast<std::size_t>(i)];
    }
    double cumulative = 0.0;
    int keep = top_k;
    if (top_p < 1.0) {
        keep = 0;
        for (int i = 0; i < top_k; ++i) {
            cumulative += weights[static_cast<std::size_t>(i)] / sum;
            ++keep;
            if (cumulative >= top_p) { break; }
        }
    }
    double kept = 0.0;
    double hit  = 0.0;
    for (int i = 0; i < keep; ++i) {
        const double weight = weights[static_cast<std::size_t>(i)];
        kept += weight;
        if (order[static_cast<std::size_t>(i)] == token) { hit = weight; }
    }
    return kept > 0.0 ? hit / kept : 0.0;
}

TokenId Program::Impl::draw_row(const float* row, int exclude) {
    const int vocab = model->config.vocab;
    if (greedy_sample(plan->sampling)) {
        if (exclude < 0) { return sample_row(row); }
        int best = -1;
        float value = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < vocab; ++i) {
            if (i == exclude) { continue; }
            if (row[i] > value) {
                value = row[i];
                best  = i;
            }
        }
        if (best < 0) { throw std::logic_error("deepseek residual sample is empty"); }
        return static_cast<TokenId>(best);
    }
    const float temperature = std::max(plan->sampling.temperature, 1.0e-6F);
    const int top_k = std::clamp(plan->sampling.top_k, 1, vocab);
    std::vector<int> order(static_cast<std::size_t>(vocab));
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + top_k, order.end(),
                      [&](int left, int right) { return row[left] > row[right]; });
    std::vector<double> weights;
    std::vector<int> ids;
    double max_logit = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < top_k; ++i) {
        const int id = order[static_cast<std::size_t>(i)];
        if (id == exclude) { continue; }
        max_logit = std::max(max_logit, static_cast<double>(row[id]) / temperature);
        ids.push_back(id);
    }
    double sum = 0.0;
    weights.resize(ids.size());
    for (std::size_t i = 0; i < ids.size(); ++i) {
        weights[i] = std::exp(static_cast<double>(row[ids[i]]) / temperature - max_logit);
        sum += weights[i];
    }
    if (sum <= 0.0 || ids.empty()) {
        throw std::logic_error("deepseek sample has no mass");
    }
    std::uniform_real_distribution<double> unit(0.0, sum);
    double cursor = unit(rng);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        cursor -= weights[i];
        if (cursor <= 0.0) { return static_cast<TokenId>(ids[i]); }
    }
    return static_cast<TokenId>(ids.back());
}

void Program::Impl::seed_draft() {
    if (!speculating || state.length() <= 0) { return; }
    const auto start = std::chrono::steady_clock::now();
    DraftRequest request;
    request.start_pos = 0;
    request.main_rows = state.length();
    request.temperature = 0.0F;
    draft(*model, state, request, stream);
    profile.seed_ns += since_ns(start);
}

void Program::Impl::report_rounds() {
    if (profile_every <= 0 || profile.rounds < static_cast<std::uint64_t>(profile_every)) { return; }
    const auto now = std::chrono::steady_clock::now();
    const std::uint64_t wall =
        profile.since.time_since_epoch().count() == 0 ? 0 : since_ns(profile.since);
    const RoundProfile& p = profile;
    std::fprintf(stderr,
                 "ds41 profile: %llu rounds, %.2f tok/round, %.1f ms/round wall | verify %.1f ms (n=%.2f) "
                 "single %.1f ms x%llu (%llu undrafted) draft %.1f ms seed %.1f ms per round | calibration "
                 "%.2f %.2f %.2f %.2f\n",
                 static_cast<unsigned long long>(p.rounds),
                 static_cast<double>(p.committed) / static_cast<double>(p.rounds), per(wall, p.rounds),
                 per(p.verify_ns, p.verifies),
                 p.verifies == 0 ? 0.0 : static_cast<double>(p.verify_tokens) / static_cast<double>(p.verifies),
                 per(p.single_ns, p.singles), static_cast<unsigned long long>(p.singles),
                 static_cast<unsigned long long>(p.skipped), per(p.draft_ns, p.rounds), per(p.seed_ns, p.rounds),
                 calibration.scale(0), calibration.scale(1), calibration.scale(2), calibration.scale(3));
    if (auto* hybrid = dynamic_cast<HybridExperts*>(model->experts.get())) {
        const HybridProfile h = hybrid->take_profile();
        const double layers = static_cast<double>(std::max<std::uint64_t>(h.decode_layers, 1));
        std::fprintf(stderr,
                     "ds41 profile: cold %.2f experts %.2f pairs per layer, cpu %.3f ms (submit %.3f) gap %.3f ms "
                     "per layer, %llu layers | on_step %.2f ms x%llu, swaps %llu in %.1f ms, "
                     "wait %.2f ms, landed %llu\n",
                     static_cast<double>(h.cold_experts) / layers, static_cast<double>(h.cold_pairs) / layers,
                     per(h.cpu_ns, h.decode_layers), per(h.submit_ns, h.decode_layers),
                     per(h.gap_ns, h.decode_layers), static_cast<unsigned long long>(h.decode_layers),
                     per(h.step_ns, h.steps), static_cast<unsigned long long>(h.steps),
                     static_cast<unsigned long long>(h.swaps), static_cast<double>(h.swap_ns) / 1.0e6,
                     static_cast<double>(h.swap_wait_ns) / 1.0e6, static_cast<unsigned long long>(h.swap_landed));
        if (h.pool_busy_max_ns != 0) {
            std::fprintf(stderr,
                         "ds41 profile: pool per layer, busiest worker %.3f ms, mean worker %.3f ms, "
                         "longest barrier %.3f ms, last start %.3f ms, last finish %.3f ms\n",
                         per(h.pool_busy_max_ns, h.decode_layers), per(h.pool_busy_mean_ns, h.decode_layers),
                         per(h.pool_barrier_max_ns, h.decode_layers), per(h.pool_start_max_ns, h.decode_layers),
                         per(h.pool_finish_max_ns, h.decode_layers));
        }
    }
    std::fflush(stderr);
    profile       = RoundProfile{};
    profile.since = now;
}

void Program::Impl::report_prefill(std::uint32_t width, std::uint64_t forward_ns) {
    if (profile_every <= 0) { return; }
    std::fprintf(stderr, "ds41 profile: prefill %u tokens in %.1f ms (%.0f tok/s)", width,
                 static_cast<double>(forward_ns) / 1.0e6,
                 forward_ns == 0 ? 0.0 : static_cast<double>(width) * 1.0e9 / static_cast<double>(forward_ns));
    if (auto* hybrid = dynamic_cast<HybridExperts*>(model->experts.get())) {
        const HybridProfile h = hybrid->take_profile();
        std::fprintf(stderr,
                     " | cold cpu %.1f ms over %llu layers (%.1f jobs/layer, %.1f lifted/layer), host wait %.1f ms, "
                     "on_step %.1f ms, swaps %llu in %.1f ms",
                     static_cast<double>(h.prefill_cpu_ns) / 1.0e6, static_cast<unsigned long long>(h.prefill_layers),
                     h.prefill_layers == 0 ? 0.0
                                           : static_cast<double>(h.prefill_jobs) / static_cast<double>(h.prefill_layers),
                     h.prefill_layers == 0
                         ? 0.0
                         : static_cast<double>(h.prefill_lifted) / static_cast<double>(h.prefill_layers),
                     static_cast<double>(h.prefill_wait_ns) / 1.0e6, static_cast<double>(h.step_ns) / 1.0e6,
                     static_cast<unsigned long long>(h.swaps), static_cast<double>(h.swap_ns) / 1.0e6);
        if (h.prefill_lifted != 0) {
            std::fprintf(stderr, " | lift wait %.1f ms, scales cpu %.2f copy %.2f",
                         static_cast<double>(h.prefill_lift_wait_ns) / 1.0e6, h.lift_cpu_scale, h.lift_copy_scale);
        }
        if (h.prefill_busy_max_ns != 0) {
            std::fprintf(stderr,
                         " | pool per layer, busiest %.1f ms, mean %.1f ms, longest barrier %.1f ms, last start "
                         "%.1f ms, last finish %.1f ms",
                         per(h.prefill_busy_max_ns, h.prefill_layers), per(h.prefill_busy_mean_ns, h.prefill_layers),
                         per(h.prefill_barrier_max_ns, h.prefill_layers),
                         per(h.prefill_start_max_ns, h.prefill_layers),
                         per(h.prefill_finish_max_ns, h.prefill_layers));
            const auto lo = [&](int edge) { return per(h.prefill_mark_min_ns[edge], h.prefill_layers); };
            const auto hi = [&](int edge) { return per(h.prefill_mark_max_ns[edge], h.prefill_layers); };
            std::fprintf(stderr,
                         " | stage edges first-last ms: quant done %.1f-%.1f go %.1f-%.1f, up done %.1f-%.1f "
                         "go %.1f-%.1f, down done %.1f-%.1f, reduce go %.1f-%.1f",
                         lo(0), hi(0), lo(1), hi(1), lo(2), hi(2), lo(3), hi(3), lo(4), hi(4), lo(5), hi(5));
        }
    }
    std::fprintf(stderr, "\n");
    std::fflush(stderr);
    profile       = RoundProfile{};
    profile.since = std::chrono::steady_clock::now();
}

void Program::Impl::shorten_to(int pos) {
    // The verify forward armed rollback_to for [fed, fed + width]. Rejected tail positions
    // are undone in the ring and the compressor; accepted positions stay.
    rollback_to(state, pos, stream);
}

PendingBatch Program::Impl::speculative_round(std::uint32_t remaining,
                                              std::chrono::steady_clock::time_point start,
                                              runtime::TokenMaskProvider* provider) {
    const std::uint32_t room = capacity - fed;
    const std::uint32_t want = policy ? policy->draft_tokens() : 0U;
    // rollback_to records at most kMaxVerify tokens, and one of them is the anchor.
    const std::uint32_t verify_limit = static_cast<std::uint32_t>(std::max(kMaxVerify - 1, 1));
    const std::uint32_t drafts = std::min(
        {want, remaining > 0 ? remaining - 1U : 0U, room > 0 ? room - 1U : 0U, verify_limit});
    const bool scripted = static_cast<bool>(draft_script());
    auto* hybrid = dynamic_cast<HybridExperts*>(model->experts.get());
    // Once two rounds in a row fell back to one token, the draft mostly costs its few ms for
    // nothing; every kProbeEvery-th round of the streak still drafts to notice a better stretch.
    const bool skip = !scripted && hybrid != nullptr && !runtime_switches().ds41_draft_every_round &&
                      single_streak >= kSkipAfter && single_streak % kProbeEvery != 0;
    if (drafts == 0 || fed == 0 || skip) {
        if (skip) {
            ++single_streak;
            ++profile.skipped;
            draft_stale = true;
        }
        const auto single = std::chrono::steady_clock::now();
        forward_tokens(&next_id, 1, static_cast<int>(fed), false);
        profile.single_ns += since_ns(single);
        ++profile.singles;
        fill_masks(provider, {});
        const TokenId next = sample_row(masked(logits.data(), 0));
        ++fed;
        has_next = false;
        ++spec_stats.fallback_steps;
        return stage(next, timed(start));
    }
    DraftResult drafted;
    // Skipped rounds wrote no draft rows; rebuild them from the main hidden states.
    if (draft_stale) {
        seed_draft();
        draft_stale = false;
    }
    const auto draft_start = std::chrono::steady_clock::now();
    if (scripted) {
        drafted = scripted_draft(*model, next_id, draft_script()(next_id));
    } else {
        DraftRequest request;
        request.token       = next_id;
        request.start_pos   = static_cast<int>(fed) - 1;
        request.temperature = 0.0F;
        drafted = draft(*model, state, request, stream);
    }
    profile.draft_ns += since_ns(draft_start);
    const int available =
        drafted.ids.size() > 1 ? static_cast<int>(drafted.ids.size()) - 1 : 0;
    int used = std::min(available, static_cast<int>(drafts));
    round_confidence = drafted.confidence;
    if (!scripted) {
        for (std::size_t depth = 0; depth < drafted.confidence.size(); ++depth) {
            drafted.confidence[depth] = std::clamp(
                drafted.confidence[depth] * calibration.scale(static_cast<int>(depth)), 0.0F, 1.0F);
        }
    }
    if (used > 0 && !drafted.confidence.empty()) {
        used = confidence_draft_limit(drafted.confidence.data(),
                                      std::min(used, static_cast<int>(drafted.confidence.size())),
                                      draft_confidence);
    }
    if (used > 0) {
        if (hybrid != nullptr) {
            const float single = hybrid->expected_cold_experts(1);
            if (single > 1.0e-3F) {
                int best = 0;
                float gain = 1.0F;
                float joint = 1.0F;
                for (int k = 1; k <= used; ++k) {
                    const float p = (k - 1 < static_cast<int>(drafted.confidence.size()))
                                        ? drafted.confidence[static_cast<std::size_t>(k - 1)]
                                        : 1.0F;
                    joint *= std::clamp(p, 0.0F, 1.0F);
                    gain += joint;
                    // Adjacent tokens share ~25% of routed experts; keep verify when cold
                    // expert work per expected committed token beats single-token decode.
                    if (hybrid->expected_cold_experts(k + 1) * 0.75F <= single * gain) { best = k; }
                }
                used = best;
            }
        }
    }
    if (used <= 0 || drafted.ids.empty() || drafted.ids.front() != next_id) {
        ++single_streak;
        const auto single = std::chrono::steady_clock::now();
        forward_tokens(&next_id, 1, static_cast<int>(fed), false);
        profile.single_ns += since_ns(single);
        ++profile.singles;
        fill_masks(provider, {});
        const TokenId next = sample_row(masked(logits.data(), 0));
        ++fed;
        has_next = false;
        ++spec_stats.fallback_steps;
        return stage(next, timed(start));
    }
    single_streak = 0;
    round_ids.assign(drafted.ids.begin(), drafted.ids.begin() + static_cast<std::ptrdiff_t>(used + 1));
    fill_masks(provider, std::span<const TokenId>(round_ids).subspan(1));
    const auto verify_start = std::chrono::steady_clock::now();
    forward_tokens(round_ids.data(), used + 1, static_cast<int>(fed), true);
    profile.verify_ns += since_ns(verify_start);
    ++profile.verifies;
    profile.verify_tokens += static_cast<std::uint64_t>(used + 1);
    const int vocab = model->config.vocab;
    const float* rows = logits.data();
    const bool greedy = greedy_sample(plan->sampling);
    int agreed = 0;
    if (greedy) {
        while (agreed < used &&
               argmax_row(masked(rows + static_cast<std::size_t>(agreed) * vocab, agreed), vocab) ==
                   round_ids[static_cast<std::size_t>(agreed + 1)]) {
            ++agreed;
        }
    } else {
        std::uniform_real_distribution<double> unit(0.0, 1.0);
        while (agreed < used) {
            const double p = probability(masked(rows + static_cast<std::size_t>(agreed) * vocab, agreed),
                                         round_ids[static_cast<std::size_t>(agreed + 1)]);
            // Drafts are greedy, so the proposal is deterministic: accept with min(1, p_target).
            if (unit(rng) >= p) { break; }
            ++agreed;
        }
    }
    if (!scripted) {
        calibration.observe(round_confidence.data(), std::min(used, static_cast<int>(round_confidence.size())),
                            agreed);
    }
    pending_tokens.resize(static_cast<std::size_t>(agreed) + 1U);
    for (int i = 0; i < agreed; ++i) {
        pending_tokens[static_cast<std::size_t>(i)] = round_ids[static_cast<std::size_t>(i + 1)];
    }
    const float* bonus_row = masked(rows + static_cast<std::size_t>(agreed) * vocab, agreed);
    if (greedy || agreed == used) {
        pending_tokens[static_cast<std::size_t>(agreed)] =
            greedy ? static_cast<TokenId>(argmax_row(bonus_row, vocab)) : draw_row(bonus_row, -1);
    } else {
        pending_tokens[static_cast<std::size_t>(agreed)] =
            draw_row(bonus_row, round_ids[static_cast<std::size_t>(agreed + 1)]);
    }
    round_drafts  = static_cast<std::uint32_t>(used);
    round_agreed  = static_cast<std::uint32_t>(agreed);
    round_kept    = static_cast<std::uint32_t>(agreed + 1);
    round_pending = true;
    has_next      = false;
    shorten_to(static_cast<int>(fed + round_kept));
    pending_counts = {static_cast<std::int32_t>(round_kept)};
    pending_timing = timed(start);
    ++transaction;
    PendingBatch batch = program::HandleAccess::make_pending(
        this, transaction, std::span<const SequenceHandle>(&handle, 1), 1, pending_tokens, pending_counts,
        round_kept, pending_timing);
    program::HandleAccess::constraint_failed(batch, 0, mask_failed(round_kept));
    return batch;
}

void Program::Impl::commit_round(std::uint32_t accepted) {
    if (accepted > round_kept) {
        throw std::logic_error("deepseek commit accepted more tokens than the round verified");
    }
    round_pending = false;
    ++spec_stats.rounds;
    spec_stats.drafted_tokens += round_drafts;
    const std::uint32_t drafted = std::min(round_agreed, accepted);
    spec_stats.accepted_tokens += drafted;
    if (drafted == 0) { ++spec_stats.fallback_steps; }
    for (std::uint32_t index = 0; index < drafted && index < spec_stats.accepted_per_position.size();
         ++index) {
        ++spec_stats.accepted_per_position[index];
    }
    if (accepted < round_kept) { shorten_to(static_cast<int>(fed + accepted)); }
    if (accepted == 0) { return; }
    fed += accepted;
    next_id  = pending_tokens[accepted - 1U];
    has_next = true;
    seed_draft();
}

} // namespace ninfer::models::deepseek_v41
