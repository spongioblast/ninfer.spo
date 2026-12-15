#include "models/deepseek_v41/execution/embed_host.h"

#include "models/deepseek_v41/kernels/core/launch.h"

#include "core/arena.h"

#include <cstring>
#include <stdexcept>
#include <vector>

namespace ninfer::models::deepseek_v41 {
namespace {

void require(bool ok, const char* message) {
    if (!ok) { throw std::invalid_argument(message); }
}

} // namespace

void place_token_embed(LoadedModel& model, const std::int32_t* host_ids, const std::int32_t* device_ids,
                       void* out, int n, int copies, cudaStream_t stream) {
    const Config& cfg = model.config;
    require(n >= 0 && copies > 0, "embed: bad shape");
    if (n == 0) { return; }
    if (!model.embed_host) {
        require(device_ids != nullptr && model.weights.embed != nullptr, "embed: null buffer");
        if (copies == 1) {
            kernels::embed(device_ids, model.weights.embed, out, n, cfg.vocab, cfg.hidden, stream);
        } else {
            kernels::embed_expand(device_ids, model.weights.embed, out, n, cfg.vocab, cfg.hidden, copies, stream);
        }
        return;
    }
    std::vector<std::int32_t> local;
    const std::int32_t* ids = host_ids;
    if (ids == nullptr) {
        require(device_ids != nullptr, "embed: null ids");
        local.resize(static_cast<std::size_t>(n));
        CUDA_CHECK(cudaMemcpy(local.data(), device_ids, static_cast<std::size_t>(n) * 4u, cudaMemcpyDeviceToHost));
        ids = local.data();
    }
    const auto* table = static_cast<const std::uint16_t*>(model.weights.embed);
    require(table != nullptr && out != nullptr, "embed: null host table");
    const std::size_t bytes = static_cast<std::size_t>(n) * static_cast<std::size_t>(copies) * cfg.hidden * 2u;
    if (model.embed_stage == nullptr || model.embed_stage->size() < bytes) {
        model.embed_stage = std::make_unique<PinnedHostBuffer>(bytes);
    }
    auto* dst = static_cast<std::uint16_t*>(model.embed_stage->data());
    for (int token = 0; token < n; ++token) {
        const int id = ids[token];
        require(id >= 0 && id < cfg.vocab, "embed: token id");
        const std::uint16_t* src = table + static_cast<std::size_t>(id) * static_cast<std::size_t>(cfg.hidden);
        for (int copy = 0; copy < copies; ++copy) {
            std::memcpy(dst + (static_cast<std::size_t>(token) * copies + copy) * cfg.hidden, src,
                        static_cast<std::size_t>(cfg.hidden) * 2u);
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(out, dst, bytes, cudaMemcpyHostToDevice, stream));
}

} // namespace ninfer::models::deepseek_v41
