#pragma once

#include "models/deepseek_v41/execution/state.h"
#include "models/deepseek_v41/load/load.h"

#include <cuda_runtime.h>

namespace ninfer::models::deepseek_v41 {

struct AttnCarry {
    int topk_width = 0;
    int mask_words = 0;
    bool mask_valid = false;
};

// Sliding-window attention plus the compressed path this layer owns. `out` is BF16 [n, dim].
void attention_main(const LoadedModel& model, SequenceState& state, int layer, const void* x, void* out,
                    int n, int start_pos, AttnCarry& carry, cudaStream_t stream);

// DSpark attention. `seed_only` fills the stage ring from main_x and leaves `out` unused.
void attention_dspark(const LoadedModel& model, SequenceState& state, int layer, const void* x,
                      const void* main_x, void* out, int n, int main_n, int start_pos, bool seed_only,
                      cudaStream_t stream);

} // namespace ninfer::models::deepseek_v41
