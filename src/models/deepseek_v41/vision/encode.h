#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include <cuda_runtime.h>

namespace ninfer::models::deepseek_v41::vision {

struct ModelConfig {
    int layers      = 32;
    int dim         = 1024;
    int heads       = 16;
    int inter       = 2816;
    int patch       = 14;
    int downsample  = 3;
    int text_dim    = 5120;
    float rope_theta = 10000.f;
    float rms_eps    = 1.0e-6f;
};

// Device bf16, row-major. Linear weights match nn.Linear: [out, in]. Biases are null when the
// official module has bias=False. Norms are the release bf16 vectors (fp32 inside the kernel).
struct LayerWeights {
    const void* norm1     = nullptr;
    const void* wqkv      = nullptr;
    const void* wqkv_bias = nullptr;
    const void* wo        = nullptr;
    const void* wo_bias   = nullptr;
    const void* norm2     = nullptr;
    const void* w1        = nullptr;
    const void* w2        = nullptr;
};

struct EncoderWeights {
    const void* patch       = nullptr;
    const void* patch_bias  = nullptr;
    const LayerWeights* layers = nullptr;
    int n_layers            = 0;
    const void* final_norm  = nullptr;
    const void* aligner_w1  = nullptr;
    const void* aligner_b1  = nullptr;
    const void* aligner_w2  = nullptr;
    const void* aligner_b2  = nullptr;
    const void* image_start = nullptr;
    const void* image_end   = nullptr;
    const void* image_newline = nullptr;
    ModelConfig config;
};

// One bf16 GEMM shape. rows x k times k x cols, `calls` times inside one encode.
struct GemmTiming {
    const char* name    = nullptr;
    int rows            = 0;
    int cols            = 0;
    int k               = 0;
    int calls           = 0;
    float milliseconds  = 0.f;
};

// Optional breakdown. Null on the encode path that is being timed as a whole.
struct EncodeProfile {
    float attention_ms = 0.f;
    float gemm_ms      = 0.f;
    float other_ms     = 0.f;
    GemmTiming gemm[8]{};
    int gemm_count = 0;
};

// Caller-owned device scratch. 256-byte aligned base.
[[nodiscard]] std::size_t encode_workspace_bytes(const ModelConfig& config, int n_vit_h, int n_vit_w);

// patches: device bf16 [n_vit_h * n_vit_w, 3 * patch * patch], the prepare_image order.
// out: device bf16 [n_llm_h * n_llm_w, text_dim], aligner rows in reading order (IMAGE slots only).
// Returns the number of aligner rows.
class Encoder {
public:
    Encoder();
    ~Encoder();
    Encoder(const Encoder&)            = delete;
    Encoder& operator=(const Encoder&) = delete;

    int encode(const void* patches, int n_vit_h, int n_vit_w, void* out, const EncoderWeights& weights,
               void* workspace, std::size_t workspace_bytes, cudaStream_t stream,
               EncodeProfile* profile = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Overwrite one image span. `span` is device bf16 [n_tokens, text_dim] (a slice of the text
// embedding, row-major). `types` is host. IMAGE rows consume `embeds` in order; the three
// delimiter kinds copy the learned vectors. `scratch` is device storage of at least n_tokens
// int32s (the uploaded type ids).
void write_image_span(void* span, const std::int32_t* types, int n_tokens, const void* embeds,
                      int embed_rows, const void* image_start, const void* image_end,
                      const void* image_newline, int text_dim, void* scratch,
                      std::size_t scratch_bytes, cudaStream_t stream);

} // namespace ninfer::models::deepseek_v41::vision
