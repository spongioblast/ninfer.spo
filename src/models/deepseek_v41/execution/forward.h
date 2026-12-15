#pragma once

#include "models/deepseek_v41/execution/state.h"
#include "models/deepseek_v41/load/load.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace ninfer::models::deepseek_v41 {

// One image span inside a chunk. `types` is host (0 start, 1 image, 2 newline, 3 end).
// `content_hash` is 32 bytes. When `embeds` is null, the span uses the encode_image cache.
struct ImageSpan {
    int offset                   = 0;
    int n_tokens                 = 0;
    const void* embeds           = nullptr;
    int embed_rows               = 0;
    const std::int32_t* types    = nullptr;
    const std::uint8_t* content_hash = nullptr;
};

struct ChunkRequest {
    const std::int32_t* token_ids = nullptr;
    int n                         = 0;
    int start_pos                 = 0;
    const std::uint8_t* image_mask = nullptr; // 1 = image token, host, optional
    bool all_logits               = false;
    // Optional image spans inside this chunk. `offset` is a token index in the chunk.
    // `embeds` is device bf16 [embed_rows, hidden], or null when `content_hash` hits encode_image.
    const ImageSpan* image_spans = nullptr;
    int image_span_count         = 0;
};

struct ChunkResult {
    int logit_rows          = 0;
    const float* logits     = nullptr; // device [logit_rows, vocab]
    const void* main_hidden = nullptr; // device BF16 [n, targets * hidden] for this chunk
};

// Launches the chunk and, when `logits_host` is set, copies logits back and synchronizes.
// The layer loop itself does not synchronize. Pass a null host pointer to keep the stream open.
void forward_chunk(LoadedModel& model, SequenceState& state, const ChunkRequest& request,
                   float* logits_host, ChunkResult* device_out, cudaStream_t stream);

// Writes BF16/FP32 activation snapshots into `directory` (one file per tensor). Empty disables it.
void set_activation_dump(const std::string& directory);

// Optional per-layer hook after the router. Used to count routes for the residency file.
// A null function disables it. The ids pointer is device memory.
using RouteObserver = void (*)(int layer, const std::int32_t* expert_ids, int n, int k, cudaStream_t stream,
                              void* user);
void set_route_observer(RouteObserver fn, void* user);

// Encode patches into aligner rows. A null `out` stores the rows on `model`, keyed by
// `content_hash` (32 bytes). Returns the number of aligner rows.
int encode_image(LoadedModel& model, const void* patches, int n_vit_h, int n_vit_w, void* out,
                 const std::uint8_t* content_hash, cudaStream_t stream);

// Overwrite image spans in the token embedding (`hidden` is [n, hc, dim] bf16) after embed.
void apply_image_spans(LoadedModel& model, void* hidden, int n, int hc, int dim, const ImageSpan* spans,
                       int count, cudaStream_t stream);

struct DraftRequest {
    std::int32_t token = 0;
    int start_pos      = 0;
    int main_rows      = 0; // prefill rows when start_pos == 0; ignored on decode
    float temperature  = 0.f;
    bool want_logits   = false;
};

struct DraftResult {
    std::vector<std::int32_t> ids; // block + 1, empty after the start_pos == 0 seed
    std::vector<float> logits;     // [block, vocab] when DraftRequest::want_logits, else empty
    std::vector<float> confidence; // [block]
};

// start_pos == 0 only seeds each draft stage's window from main_hidden rows [0, main_rows).
// Otherwise greedy (temperature 0) draft of `block_size` tokens.
DraftResult draft(LoadedModel& model, SequenceState& state, const DraftRequest& request,
                  cudaStream_t stream);

// One DSpark stage. `seed` only fills that stage's window from `main_x`.
void run_dspark_stage(LoadedModel& model, SequenceState& state, int layer, void*& hidden,
                      float*& pre_mix, const void* main_x, int main_n, int start_pos, bool seed,
                      cudaStream_t stream);

} // namespace ninfer::models::deepseek_v41
