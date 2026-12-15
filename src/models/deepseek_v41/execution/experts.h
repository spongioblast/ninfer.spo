#pragma once

#include "models/deepseek_v41/load/weights.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace ninfer::models::deepseek_v41 {

struct Config;

// Routed experts only. The shared expert stays on the GPU MXFP8 path.
// `prepare` runs once per layer before `accumulate`. A CPU scheduler may synchronize there;
// the GPU-resident backend does not.
class ExpertBackend {
public:
    virtual ~ExpertBackend() = default;

    virtual void prepare(int layer, const std::int32_t* expert_ids, const float* route_weights,
                         int n, int k, cudaStream_t stream) = 0;

    // x is BF16 [n, dim]. ids and weights are [n, k]. y is FP32 [n, dim] and is accumulated into.
    virtual void accumulate(int layer, const void* x_bf16, const std::int32_t* expert_ids,
                            const float* route_weights, float* y_fp32, int n, int k,
                            cudaStream_t stream) = 0;

    // Step boundary, before the layer loop. Swaps and the first prefill copies land here.
    virtual void on_step(int /*n*/, cudaStream_t) {}

    // When true, accumulate already added the shared expert and the caller must not.
    [[nodiscard]] virtual bool runs_shared() const { return false; }
};

// Every routed expert of every layer is resident. Refuses, before any upload the caller
// already did, only through the loader's free-VRAM check. This class itself throws if a
// layer's banks were not uploaded.
class GpuResidentExperts final : public ExpertBackend {
public:
    GpuResidentExperts(const Config& config, const std::vector<LayerWeights>& layers, int max_tokens);
    ~GpuResidentExperts() override;

    void prepare(int layer, const std::int32_t* expert_ids, const float* route_weights, int n,
                 int k, cudaStream_t stream) override;
    void accumulate(int layer, const void* x_bf16, const std::int32_t* expert_ids,
                    const float* route_weights, float* y_fp32, int n, int k,
                    cudaStream_t stream) override;

private:
    struct Layer {
        BankRef w1, w2, w3;
        int experts = 0;
        int hidden  = 0;
        int inter   = 0;
        bool fused  = false;
        const std::uint8_t** dev_w1 = nullptr;
        const std::uint8_t** dev_w2 = nullptr;
        const std::uint8_t** dev_w3 = nullptr;
    };

    std::vector<Layer> layers_;
    int max_tokens_ = 0;
    int max_k_      = 0;
    float swiglu_limit_ = 10.f;
    void* scratch_  = nullptr;
    std::size_t scratch_bytes_ = 0;
    void* tables_   = nullptr;
};

} // namespace ninfer::models::deepseek_v41
