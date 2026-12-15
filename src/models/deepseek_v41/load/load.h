#pragma once

#include "models/deepseek_v41/config.h"
#include "models/deepseek_v41/engram/hash.h"
#include "models/deepseek_v41/execution/experts.h"
#include "models/deepseek_v41/load/weights.h"

#include "artifact/materializer.h"
#include "core/arena.h"
#include "core/numa_alloc.h"

#include <memory>
#include <string>
#include <vector>

namespace ninfer {
struct DeviceContext;
}

namespace ninfer::models::deepseek_v41 {

struct VisionState;

enum class EngramResidency { Ram, Disk };

struct LoadOptions {
    // Real models (hidden >= 4096) keep embed.weight in pinned host RAM.
    bool embed_on_host = true;
    // ninfer artifact or a safetensors file/directory of mtp.* tensors. Empty uses the main file.
    std::string drafter_path;
    EngramResidency engram = EngramResidency::Ram;
    int engram_cache_mib   = 256;
    // Skip *.ffn.experts.* in the device plan. HybridExperts reads them from `artifact_path`.
    // mtp.*.ffn.experts.* stay on the device when `drafter_path` is set, so the drafter overlay
    // still has a destination (the DSpark experts are a few GiB).
    bool defer_experts = false;
};

struct LoadedModel {
    Config config;
    ModelWeights weights;
    std::unique_ptr<artifact::MaterializedArtifact> artifact;
    std::unique_ptr<ExpertBackend> experts;
    std::vector<NumaBuffer> engram_storage;
    std::unique_ptr<EngramRowSource> engram_rows;
    std::vector<std::int32_t> token_map;
    std::vector<std::int64_t> primes;
    std::vector<std::int64_t> offsets;
    std::vector<std::int64_t> multipliers;
    int compressed_pad = 0;
    DeviceBuffer rope_plain;
    DeviceBuffer rope_yarn;
    int rope_rows = 0;
    DeviceBuffer confidence_fp32;
    // kv / compressor / index-key norms, promoted from BF16. Attention kernels read them as FP32.
    DeviceBuffer norm_fp32;
    int expert_cap = 0;
    bool embed_host = false;
    int engram_gather_threads = 0;
    std::unique_ptr<PinnedHostBuffer> embed_stage;
    std::unique_ptr<VisionState> vision;
    // Path passed to load_model. HybridExperts streams deferred experts from it.
    std::string artifact_path;

    LoadedModel();
    ~LoadedModel();
    LoadedModel(LoadedModel&&) noexcept;
    LoadedModel& operator=(LoadedModel&&) noexcept;

    [[nodiscard]] EngramHashTables hash_view() const;
    void ensure_rope(int rows, cudaStream_t stream);
    [[nodiscard]] const float* rope_for(int layer) const;
};

[[nodiscard]] LoadedModel load_model(const std::string& artifact_path, DeviceContext& device);
[[nodiscard]] LoadedModel load_model(const std::string& artifact_path, DeviceContext& device,
                                     const LoadOptions& options);

} // namespace ninfer::models::deepseek_v41
