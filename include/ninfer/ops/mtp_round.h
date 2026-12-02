#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#if defined(__CUDACC__)
#define NINFER_DRAFT_CONFIDENCE_FN __host__ __device__ inline
#else
#define NINFER_DRAFT_CONFIDENCE_FN inline
#endif

namespace ninfer::ops {

/**
 * Op: mtp_prepare_next_round
 *
 * Math / indexing:
 *   For T=K+1, P=proposal_drafts (K when zero), and each row b with A=accepted[b],
 *   L=licensed_counts[b]:
 *     alignment_ids[j,b] = verify_ids[j+1,b]  for 0<=j<A
 *                          next_anchors[b]     otherwise;
 *     remaining_after = max(remaining_budgets[b]-L,0);
 *     context_after   = max(max_context-updated_frontiers[b]-1,0);
 *     next_extents[b] = min(P,max(remaining_after-1,0),context_after);
 *     For S=max(P-1,1) and 0<=s<S:
 *       ar_positions[b,s]      = updated_frontiers[b]+s;
 *       ar_rope_positions[b,s] = ar_positions[b,s]+rope_deltas[b];
 *       ar_valid_columns[b,s]  = (s+1 < next_extents[b]).
 *
 * Logical shapes / effects:
 *   verify_ids/alignment_ids are distinct contiguous I32 [K+1,B]. ar_positions,
 *   ar_rope_positions, and ar_valid_columns are I32 [B,max(P-1,1)] with contiguous rows and one
 *   shared step stride at least B; this permits an exact-B prefix of a fixed-capacity frame. All
 *   other tensors are contiguous I32 [B]. B>=1, 1<=K<=15, 1<=P<=15, 0<=accepted[b]<=K,
 *   licensed_counts[b]=accepted[b]+1, updated_frontiers and remaining_budgets are non-negative,
 *   and max_context is positive. The Op writes every output slot, including safe invalid-tail
 *   values. Inputs remain unchanged. No workspace or other state is used.
 */
void mtp_prepare_next_round(const Tensor& verify_ids, const Tensor& next_anchors,
                            const Tensor& accepted, const Tensor& updated_frontiers,
                            const Tensor& remaining_budgets, const Tensor& licensed_counts,
                            const Tensor& rope_deltas, Tensor& alignment_ids, Tensor& next_extents,
                            Tensor& ar_positions, Tensor& ar_rope_positions,
                            Tensor& ar_valid_columns, std::int32_t max_context,
                            cudaStream_t stream, std::int32_t proposal_drafts = 0);

// Chance that the target accepts a draft the draft head proposed with probability p, given that
// the drafts before it were accepted. Basalt's bins (include/basalt/core/draft_cum.hpp); ninfer's
// own calibration over 2,313 rounds agrees within a few points.
NINFER_DRAFT_CONFIDENCE_FN float draft_acceptance_chance(float p) {
    if (p < 0.30F) { return 0.12F; }
    if (p < 0.50F) { return 0.26F; }
    if (p < 0.70F) { return 0.43F; }
    if (p < 0.80F) { return 0.51F; }
    if (p < 0.90F) { return 0.59F; }
    if (p < 0.95F) { return 0.66F; }
    if (p < 0.99F) { return 0.79F; }
    return 0.96F;
}

// Leading drafts whose joint acceptance chance stays at or above `threshold`. Host and device
// use this one function so both stop at the same draft.
NINFER_DRAFT_CONFIDENCE_FN int draft_confidence_window(const float* probabilities, int stride,
                                                       int count, float threshold) {
    float chance = 1.0F;
    for (int draft = 0; draft < count; ++draft) {
        chance = chance * draft_acceptance_chance(probabilities[draft * stride]);
        if (chance < threshold) { return draft; }
    }
    return count;
}

/**
 * Op: mtp_draft_confidence_gate
 *
 * For each row b of `probabilities` (FP32 [B,P], step stride at least B) after draft `step`
 * exists, skipping rows that stopped at an earlier gate (step > 0 and produced[b] != step+1):
 *   next[b] = draft_confidence_window(probabilities[b,0..step], threshold[b]) == step+1;
 *   produced[b] = step + (next[b] ? 2 : 1);
 * The conditional `handle` is set to any next[b]: drafting goes on while one row is confident,
 * and the later drafts of stopped rows are still valid. threshold is FP32 [B], produced I32 [B].
 * One thread. Launch only inside a graph that owns `handle`.
 */
void mtp_draft_confidence_gate(cudaGraphConditionalHandle handle, const Tensor& probabilities,
                               std::int32_t step, const Tensor& threshold, Tensor& produced,
                               cudaStream_t stream);

} // namespace ninfer::ops
