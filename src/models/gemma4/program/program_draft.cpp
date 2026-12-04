#include "models/gemma4/program/program_internal.h"
namespace ninfer::models::gemma4 {

// The final-normed hidden state of hidden column `column` into carry_buf.
void Program::Impl::carry_column(std::int32_t column) {
    Tensor carry(carry_buf.p, DType::BF16, {hidden, 1});
    ops::rmsnorm(hidden_columns(column, 1), norm_weight(model->final_norm, hidden),
                 model->rms_eps, false, carry, stream);
}

// Drafts `drafts` tokens from carry_buf, then verifies the anchor and the drafts in one
// forward and writes the argmax of every column; a sampled round also writes the licensed
// tokens. Reads and writes only round_buf, carry_buf, hidden_buf, config_buf, counts_buf,
// the caches and the workspace, plus round_prob_buf when the draft trace is open, so one
// capture can replay it. The trace address is fixed for the process.
void Program::Impl::round_body(std::uint32_t drafts, bool sampled) {
    workspace.reset();
    auto* slots = static_cast<std::int32_t*>(round_buf.p);
    const Tensor position(slots + kRoundPosition, DType::I32, {1});
    Tensor carry(carry_buf.p, DType::BF16, {hidden, 1});
    for (std::uint32_t step = 0; step < drafts; ++step) {
        const Tensor token(slots + kRoundIds + step, DType::I32, {1});
        Tensor next(slots + kRoundIds + step + 1, DType::I32, {1});
        Tensor step_logprob;
        Tensor* top_logprob = nullptr;
        if (draft_trace != nullptr) {
            step_logprob =
                Tensor(static_cast<float*>(round_prob_buf.p) + step, DType::FP32, {1});
            top_logprob = &step_logprob;
        }
        gemma4_draft_step(token, position, carry, next, model->token_embedding, *model->draft,
                          caches, gemm, workspace, stream, top_logprob);
    }
    const auto width = static_cast<std::int32_t>(drafts + 1U);
    const Tensor ids(slots + kRoundIds, DType::I32, {width});
    const Tensor positions(slots + kRoundVerify, DType::I32, {width});
    Tensor columns(hidden_buf.p, DType::BF16, {hidden, width});
    gemma4_layers(ids, columns, model->token_embedding, model->layers, caches, positions, gemm,
                  workspace, stream);
    Tensor logits = workspace.alloc(DType::BF16, {vocab, width});
    Tensor out(slots + kRoundOut, DType::I32, {width});
    gemma4_logits(columns, logits, model->final_norm, model->output_head, model->softcap,
                  model->rms_eps, gemm, workspace, stream);
    ops::argmax(logits, out, vocab, stream);
    if (!sampled) { return; }
    const auto* config = static_cast<const ops::SamplingConfig*>(config_buf.p);
    if (drafts == 0) {
        Tensor licensed(slots + kRoundLicensed, DType::I32, {1});
        const Tensor logical(slots + kRoundLogical, DType::I32, {1});
        ops::sample(logits, licensed, vocab, config, logical, ops::kSamplePurposeDecode,
                    workspace, stream);
        return;
    }
    const auto k = static_cast<std::int32_t>(drafts);
    const Tensor verify_logits(logits.data, DType::BF16, {vocab, width, 1});
    const Tensor targets(slots + kRoundOut, DType::I32, {width, 1});
    const Tensor draft_ids(slots + kRoundIds + 1, DType::I32, {k, 1});
    const Tensor extents(slots + kRoundExtent, DType::I32, {1});
    Tensor lengths(slots + kRoundLength, DType::I32, {1});
    Tensor anchors(slots + kRoundAnchor, DType::I32, {1});
    Tensor licensed(slots + kRoundLicensed, DType::I32, {width, 1});
    Tensor counts(slots + kRoundCount, DType::I32, {1});
    Tensor accepted(slots + kRoundAccepted, DType::I32, {1});
    ops::speculative_accept_greedy_drafts(targets, verify_logits, draft_ids, extents, lengths,
                                          anchors, licensed, counts, accepted, vocab, config,
                                          workspace, stream);
}

PendingBatch Program::Impl::speculative_round(std::uint32_t remaining,
                               std::chrono::steady_clock::time_point start) {
    const std::uint32_t room = std::min(capacity - fed, chunk);
    const std::uint32_t drafts =
        std::min({draft_tokens, remaining > 0 ? remaining - 1U : 0U, room - 1U});
    const std::uint32_t width = drafts + 1U;
    if (fed == 0 || fed > cache->resident().size()) {
        throw std::logic_error("gemma4 round is outside the resident cache");
    }
    cache->truncate(fed);
    cache->prepare_write(fed, width);
    auto* host                  = static_cast<std::int32_t*>(round_host.data());
    host[kRoundPosition]        = static_cast<std::int32_t>(fed) - 1;
    host[kRoundIds]             = next_id;
    for (std::uint32_t index = 0; index < width; ++index) {
        host[kRoundVerify + index] = static_cast<std::int32_t>(fed + index);
    }
    host[kRoundLength]  = static_cast<std::int32_t>(fed);
    host[kRoundExtent]  = static_cast<std::int32_t>(drafts);
    host[kRoundLogical] = static_cast<std::int32_t>(fed + 1U);
    check(cudaMemcpyAsync(round_buf.p, host, kRoundSlots * sizeof(std::int32_t),
                          cudaMemcpyHostToDevice, stream),
          "round upload");
    const bool sampled = sampled_rounds;
    if (drafts == draft_tokens) {
        DecodeGraphDefinition& definition =
            sampled ? sampled_round_definition : round_definition;
        DecodeGraphExecutable& graph = sampled ? sampled_round_graph : round_graph;
        if (!graph.ready()) {
            definition.capture(stream,
                               [this, drafts, sampled] { round_body(drafts, sampled); });
            graph.instantiate(definition);
        }
        graph.launch(stream);
    } else {
        round_body(drafts, sampled);
    }
    check(cudaMemcpyAsync(host, round_buf.p, kRoundSlots * sizeof(std::int32_t),
                          cudaMemcpyDeviceToHost, stream),
          "round copy");
    if (draft_trace != nullptr && drafts > 0) {
        check(cudaMemcpyAsync(round_prob_host->data(), round_prob_buf.p,
                              static_cast<std::size_t>(drafts) * sizeof(float),
                              cudaMemcpyDeviceToHost, stream),
              "round logprob copy");
    }
    check(cudaStreamSynchronize(stream), "round sync");
    round_ids.assign(host + kRoundIds, host + kRoundIds + width);
    cache->wrote_tokens(fed, round_ids);
    std::uint32_t agreed = 0;
    if (sampled) {
        pending_tokens.assign(host + kRoundLicensed, host + kRoundLicensed + width);
        agreed = drafts == 0 ? 0U : static_cast<std::uint32_t>(host[kRoundAccepted]);
        if (agreed > drafts) { throw std::logic_error("gemma4 round accepted past its drafts"); }
    } else {
        pending_tokens.assign(host + kRoundOut, host + kRoundOut + width);
        while (agreed < drafts && round_ids[agreed + 1U] == pending_tokens[agreed]) {
            ++agreed;
        }
    }
    round_drafts   = drafts;
    round_agreed   = agreed;
    round_pending  = true;
    has_next       = false;
    pending_counts = {static_cast<std::int32_t>(agreed + 1U)};
    pending_timing = timed(start);
    if (draft_trace != nullptr) {
        const double seconds = static_cast<double>(pending_timing.device_wait_ns) * 1.0e-9;
        std::fprintf(draft_trace, "{\"w\":%u,\"a\":%u,\"s\":%.6f,\"p\":[", drafts, agreed,
                     seconds);
        if (drafts > 0) {
            const auto* logprobs = static_cast<const float*>(round_prob_host->data());
            for (std::uint32_t step = 0; step < drafts; ++step) {
                std::fprintf(draft_trace, step == 0 ? "%.4f" : ",%.4f",
                             std::exp(static_cast<double>(logprobs[step])));
            }
        }
        std::fputs("]}\n", draft_trace);
        std::fflush(draft_trace);
    }
    ++transaction;
    return program::HandleAccess::make_pending(this, transaction,
                                               std::span<const SequenceHandle>(&handle, 1), 1,
                                               pending_tokens, pending_counts, width,
                                               pending_timing);
}

// Keeps the first `accepted` verified tokens of the pending round.
void Program::Impl::commit_round(std::uint32_t accepted, bool terminal) {
    if (accepted > round_agreed + 1U) {
        throw std::logic_error("gemma4 commit accepted more tokens than the round verified");
    }
    round_pending = false;
    ++spec_stats.rounds;
    spec_stats.drafted_tokens += round_drafts;
    const std::uint32_t drafted = std::min(round_agreed, accepted);
    spec_stats.accepted_tokens += drafted;
    for (std::uint32_t index = 0; index < drafted; ++index) {
        ++spec_stats.accepted_per_position[index];
    }
    cache->truncate(fed + accepted);
    if (accepted == 0) { return; }
    fed += accepted;
    next_id  = pending_tokens[accepted - 1U];
    has_next = true;
    if (!terminal) { carry_column(static_cast<std::int32_t>(accepted) - 1); }
}

} // namespace ninfer::models::gemma4
