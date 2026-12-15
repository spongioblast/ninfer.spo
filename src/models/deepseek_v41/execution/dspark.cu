#include "models/deepseek_v41/execution/forward.h"
#include "models/deepseek_v41/execution/embed_host.h"

#include "models/deepseek_v41/execution/elem.h"
#include "models/deepseek_v41/kernels/core/launch.h"
#include "ops/linear/mx/mx_ops.h"

#include "core/device.h"

#include <stdexcept>
#include <vector>

namespace ninfer::models::deepseek_v41 {
namespace {

void project_main(const LoadedModel& model, SequenceState& state, int origin, int rows,
                  cudaStream_t stream) {
    const Config& cfg = model.config;
    const LayerWeights& stage = model.weights.layers[static_cast<std::size_t>(cfg.layers)];
    const auto* src = static_cast<const unsigned char*>(state.main_hidden) +
                      static_cast<std::size_t>(origin) * cfg.targets.size() * cfg.hidden * 2u;
    Memory& mem = state.memory;
    exec::linear_mxfp8(src, rows, stage.main_proj, 1, mem.wide, ops::mx::OutDType::BF16, mem.scratch, stream);
    kernels::rmsnorm(mem.wide, stage.main_norm, cfg.rms_eps, mem.main_x, rows, cfg.hidden, stream);
}

} // namespace

DraftResult draft(LoadedModel& model, SequenceState& state, const DraftRequest& request, cudaStream_t stream) {
    if (request.temperature != 0.f) {
        throw std::invalid_argument("only greedy drafting (temperature 0) is implemented");
    }
    const Config& cfg = model.config;
    const bool seed = request.start_pos == 0;
    int rows = seed ? request.main_rows : 1;
    int origin = seed ? 0 : request.start_pos;
    int stage_pos = request.start_pos;
    if (rows <= 0 || origin < 0 || origin + rows > state.max_seq()) {
        throw std::invalid_argument("draft main hidden is outside the sequence");
    }
    if (seed && cfg.window > 0 && rows > cfg.window) {
        origin = rows - cfg.window;
        stage_pos = origin;
        rows = cfg.window;
    }
    project_main(model, state, origin, rows, stream);
    Memory& mem = state.memory;
    void* hidden = mem.draft_h0;
    float* pre = mem.pre0;
    if (!seed) {
        std::vector<std::int32_t> ids(static_cast<std::size_t>(cfg.block_size), cfg.noise_token);
        ids[0] = request.token;
        CUDA_CHECK(cudaMemcpyAsync(mem.draft_ids, ids.data(),
                                   static_cast<std::size_t>(cfg.block_size) * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, stream));
        place_token_embed(model, ids.data(), mem.draft_ids, hidden, cfg.block_size, cfg.hc, stream);
        kernels::identity_pre_mix(pre, cfg.block_size, cfg.hc, stream);
    }
    for (int stage = 0; stage < cfg.mtp; ++stage) {
        run_dspark_stage(model, state, cfg.layers + stage, hidden, pre, mem.main_x, rows, stage_pos,
                         seed, stream);
    }
    DraftResult out;
    if (seed) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return out;
    }

    const LayerWeights& last = model.weights.layers[static_cast<std::size_t>(cfg.blocks() - 1)];
    kernels::hc_pre(hidden, pre, mem.hidden, cfg.block_size, cfg.hc, cfg.hidden, stream);
    kernels::rmsnorm(mem.hidden, last.draft_norm, cfg.rms_eps, mem.x, cfg.block_size, cfg.hidden, stream);
    kernels::head(mem.x, model.weights.head, mem.draft_logits, cfg.block_size, cfg.hidden, cfg.vocab, stream);
    for (int i = 0; i < cfg.block_size; ++i) {
        kernels::embed(mem.draft_ids + i, last.markov_embed, mem.markov_row, 1, cfg.vocab, cfg.markov, stream);
        kernels::head(mem.markov_row, last.markov_head, mem.markov_logits, 1, cfg.markov, cfg.vocab, stream);
        exec::add_logits(mem.draft_logits + static_cast<std::size_t>(i) * cfg.vocab, mem.markov_logits, cfg.vocab,
                         stream);
        exec::argmax_row(mem.draft_logits + static_cast<std::size_t>(i) * cfg.vocab, cfg.vocab,
                         mem.draft_ids + i + 1, stream);
        CUDA_CHECK(cudaMemcpyAsync(static_cast<unsigned char*>(mem.markov) +
                                       static_cast<std::size_t>(i) * cfg.markov * 2u,
                                   mem.markov_row, static_cast<std::size_t>(cfg.markov) * 2u,
                                   cudaMemcpyDeviceToDevice, stream));
    }
    kernels::confidence(mem.hidden, mem.markov, last.confidence, mem.confidence, cfg.block_size, cfg.hidden,
                        cfg.markov, stream);

    out.ids.resize(static_cast<std::size_t>(cfg.block_size + 1));
    out.confidence.resize(static_cast<std::size_t>(cfg.block_size));
    CUDA_CHECK(cudaMemcpyAsync(out.ids.data(), mem.draft_ids, out.ids.size() * sizeof(std::int32_t),
                               cudaMemcpyDeviceToHost, stream));
    if (request.want_logits) {
        out.logits.resize(static_cast<std::size_t>(cfg.block_size) * cfg.vocab);
        CUDA_CHECK(cudaMemcpyAsync(out.logits.data(), mem.draft_logits, out.logits.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(out.confidence.data(), mem.confidence, out.confidence.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return out;
}

} // namespace ninfer::models::deepseek_v41
