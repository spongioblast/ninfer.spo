#include "models/deepseek_v41/vision/encode.h"

#include "models/deepseek_v41/kernels/core/launch.h"
#include "models/deepseek_v41/vision/kernels.h"
#include "models/deepseek_v41/vision/preprocess.h"

#include "core/device.h"

#include <cublas_v2.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

namespace ninfer::models::deepseek_v41::vision {
namespace {

void require(bool ok, const char* message) {
    if (!ok) { throw std::invalid_argument(message); }
}

void check_cublas(cublasStatus_t status, const char* what) {
    if (status == CUBLAS_STATUS_SUCCESS) { return; }
    throw std::runtime_error(std::string(what) + " failed: " + std::to_string(static_cast<int>(status)));
}

int div_up(int a, int b) { return (a + b - 1) / b; }

struct Cursor {
    std::uint8_t* base = nullptr;
    std::size_t capacity = 0;
    std::size_t used     = 0;
    bool assign          = false;

    void* take(std::size_t bytes) {
        used = (used + 255u) & ~std::size_t{255};
        void* pointer = nullptr;
        if (assign) {
            require(base != nullptr && used + bytes <= capacity, "vision workspace is short");
            pointer = base + used;
        }
        used += bytes;
        return pointer;
    }
};

struct Scratch {
    void* hidden   = nullptr;
    void* norm     = nullptr;
    void* qkv      = nullptr;
    void* attn     = nullptr;
    void* proj     = nullptr;
    void* gate     = nullptr;
    void* mid      = nullptr;
    void* align_in = nullptr;
    void* align_h  = nullptr;
    float* cos     = nullptr;
    float* sin     = nullptr;
    int tokens     = 0;
    int rows       = 0;
    int head_dim   = 0;
    std::size_t bytes = 0;
};

Scratch reserve(const ModelConfig& config, int n_h, int n_w, void* base, std::size_t capacity, bool assign) {
    require(n_h > 0 && n_w > 0, "vision grid is empty");
    require(config.layers > 0 && config.dim > 0 && config.heads > 0 && config.inter > 0, "vision config is empty");
    require(config.patch > 0 && config.downsample > 0 && config.text_dim > 0, "vision config is empty");
    require(config.dim % config.heads == 0, "vision dim is not divisible by the head count");
    const int head_dim = config.dim / config.heads;
    require(head_dim == 16 || head_dim == 64, "vision head dim must be 16 or 64");
    Scratch scratch;
    scratch.tokens   = n_h * n_w;
    scratch.rows     = div_up(n_h, config.downsample) * div_up(n_w, config.downsample);
    scratch.head_dim = head_dim;
    Cursor cursor;
    cursor.base     = static_cast<std::uint8_t*>(base);
    cursor.capacity = capacity;
    cursor.assign   = assign;
    const auto bf16 = [](int count) { return static_cast<std::size_t>(count) * 2u; };
    const int tokens = scratch.tokens;
    const int rows   = scratch.rows;
    const int dim    = config.dim;
    const int rope   = head_dim / 2;
    const int in_dim = dim * config.downsample * config.downsample;
    scratch.hidden   = cursor.take(bf16(tokens * dim));
    scratch.norm     = cursor.take(bf16(tokens * dim));
    scratch.qkv      = cursor.take(bf16(tokens * dim * 3));
    scratch.attn     = cursor.take(bf16(tokens * dim));
    scratch.proj     = cursor.take(bf16(tokens * dim));
    scratch.gate     = cursor.take(bf16(tokens * config.inter * 2));
    scratch.mid      = cursor.take(bf16(tokens * config.inter));
    scratch.align_in = cursor.take(bf16(rows * in_dim));
    scratch.align_h  = cursor.take(bf16(rows * config.text_dim));
    scratch.cos      = static_cast<float*>(cursor.take(static_cast<std::size_t>(tokens) * rope * 4u));
    scratch.sin      = static_cast<float*>(cursor.take(static_cast<std::size_t>(tokens) * rope * 4u));
    scratch.bytes    = cursor.used;
    return scratch;
}

} // namespace

struct Encoder::Impl {
    cublasHandle_t handle = nullptr;

    Impl() {
        check_cublas(cublasCreate(&handle), "cublasCreate");
        check_cublas(cublasSetMathMode(handle, CUBLAS_TENSOR_OP_MATH), "cublasSetMathMode");
    }
    ~Impl() {
        if (handle != nullptr) { cublasDestroy(handle); }
    }
};

Encoder::Encoder() : impl_(std::make_unique<Impl>()) {}
Encoder::~Encoder() = default;

std::size_t encode_workspace_bytes(const ModelConfig& config, int n_vit_h, int n_vit_w) {
    return reserve(config, n_vit_h, n_vit_w, nullptr, 0, false).bytes;
}

struct Clock {
    static constexpr int kMax   = 400;
    static constexpr int kOther = 0;
    static constexpr int kAttn  = 1;
    static constexpr int kPatch = 2;
    static constexpr int kQkv   = 3;
    static constexpr int kWo    = 4;
    static constexpr int kW1    = 5;
    static constexpr int kW2    = 6;
    static constexpr int kA1    = 7;
    static constexpr int kA2    = 8;

    EncodeProfile* profile = nullptr;
    cudaStream_t stream    = nullptr;
    cudaEvent_t ev[kMax]{};
    int tag[kMax]{};
    int n = 0;

    Clock(EncodeProfile* out, cudaStream_t active) : profile(out), stream(active) {
        if (profile == nullptr) { return; }
        for (int i = 0; i < kMax; ++i) { CUDA_CHECK(cudaEventCreate(&ev[i])); }
    }
    ~Clock() {
        for (int i = 0; i < kMax; ++i) {
            if (ev[i] != nullptr) { cudaEventDestroy(ev[i]); }
        }
    }
    Clock(const Clock&)            = delete;
    Clock& operator=(const Clock&) = delete;

    void stamp(int kind) {
        if (profile == nullptr) { return; }
        require(n < kMax, "vision profile ran out of events");
        CUDA_CHECK(cudaEventRecord(ev[n], stream));
        tag[n++] = kind;
    }

    void finish(int tokens, int dim, int layers, int inter, int patch_k, int rows, int text, int ratio) {
        if (profile == nullptr) { return; }
        stamp(kOther);
        CUDA_CHECK(cudaEventSynchronize(ev[n - 1]));
        float bucket[9] = {};
        for (int i = 1; i < n; ++i) {
            float ms = 0.f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev[i - 1], ev[i]));
            bucket[tag[i]] += ms;
        }
        profile->attention_ms = bucket[kAttn];
        profile->gemm_ms = bucket[kPatch] + bucket[kQkv] + bucket[kWo] + bucket[kW1] + bucket[kW2] +
                           bucket[kA1] + bucket[kA2];
        profile->other_ms  = bucket[kOther];
        const int in_dim   = dim * ratio * ratio;
        const GemmTiming rows_of[7] = {
            {"patch", tokens, dim, patch_k, 1, bucket[kPatch]},
            {"wqkv", tokens, dim * 3, dim, layers, bucket[kQkv]},
            {"wo", tokens, dim, dim, layers, bucket[kWo]},
            {"w1", tokens, inter * 2, dim, layers, bucket[kW1]},
            {"w2", tokens, dim, inter, layers, bucket[kW2]},
            {"aligner_w1", rows, text, in_dim, 1, bucket[kA1]},
            {"aligner_w2", rows, text, text, 1, bucket[kA2]},
        };
        profile->gemm_count = 7;
        for (int i = 0; i < 7; ++i) { profile->gemm[i] = rows_of[i]; }
    }
};

int Encoder::encode(const void* patches, int n_vit_h, int n_vit_w, void* out, const EncoderWeights& weights,
                    void* workspace, std::size_t workspace_bytes, cudaStream_t stream,
                    EncodeProfile* profile) {
    require(patches != nullptr && out != nullptr && workspace != nullptr, "vision encode is missing a buffer");
    require(weights.n_layers == weights.config.layers, "vision layer count does not match the config");
    require(weights.layers != nullptr && weights.patch != nullptr && weights.patch_bias != nullptr,
            "vision weights are missing");
    require(weights.final_norm != nullptr && weights.aligner_w1 != nullptr && weights.aligner_w2 != nullptr,
            "vision aligner weights are missing");
    const ModelConfig& config = weights.config;
    Scratch scratch = reserve(config, n_vit_h, n_vit_w, workspace, workspace_bytes, true);
    const int tokens  = scratch.tokens;
    const int dim     = config.dim;
    const int patch_k = 3 * config.patch * config.patch;
    check_cublas(cublasSetStream(impl_->handle, stream), "cublasSetStream");
    Clock clock(profile, stream);
    clock.stamp(Clock::kOther);
    gpu::linear(impl_->handle, patches, weights.patch, weights.patch_bias, scratch.hidden, tokens, patch_k,
                dim, stream);
    clock.stamp(Clock::kPatch);
    gpu::rope_table(scratch.cos, scratch.sin, n_vit_h, n_vit_w, scratch.head_dim, config.rope_theta, stream);
    for (int layer = 0; layer < config.layers; ++layer) {
        const LayerWeights& block = weights.layers[layer];
        require(block.norm1 && block.wqkv && block.wqkv_bias && block.wo && block.wo_bias && block.norm2 &&
                    block.w1 && block.w2,
                "vision block weights are missing");
        kernels::rmsnorm(scratch.hidden, block.norm1, config.rms_eps, scratch.norm, tokens, dim, stream);
        clock.stamp(Clock::kOther);
        gpu::linear(impl_->handle, scratch.norm, block.wqkv, block.wqkv_bias, scratch.qkv, tokens, dim,
                    dim * 3, stream);
        clock.stamp(Clock::kQkv);
        gpu::flash_attend(scratch.qkv, scratch.attn, scratch.cos, scratch.sin, tokens, dim, config.heads,
                          stream);
        clock.stamp(Clock::kAttn);
        gpu::linear(impl_->handle, scratch.attn, block.wo, block.wo_bias, scratch.proj, tokens, dim, dim,
                    stream);
        clock.stamp(Clock::kWo);
        gpu::residual(scratch.hidden, scratch.proj, tokens * dim, stream);
        kernels::rmsnorm(scratch.hidden, block.norm2, config.rms_eps, scratch.norm, tokens, dim, stream);
        clock.stamp(Clock::kOther);
        gpu::linear(impl_->handle, scratch.norm, block.w1, nullptr, scratch.gate, tokens, dim, config.inter * 2,
                    stream);
        clock.stamp(Clock::kW1);
        gpu::silu_mul(scratch.gate, scratch.mid, tokens, config.inter, stream);
        clock.stamp(Clock::kOther);
        gpu::linear(impl_->handle, scratch.mid, block.w2, nullptr, scratch.proj, tokens, config.inter, dim,
                    stream);
        clock.stamp(Clock::kW2);
        gpu::residual(scratch.hidden, scratch.proj, tokens * dim, stream);
    }
    kernels::rmsnorm(scratch.hidden, weights.final_norm, config.rms_eps, scratch.norm, tokens, dim, stream);
    gpu::unfold(scratch.norm, scratch.align_in, n_vit_h, n_vit_w, dim, config.downsample, stream);
    const int in_dim = dim * config.downsample * config.downsample;
    clock.stamp(Clock::kOther);
    gpu::linear(impl_->handle, scratch.align_in, weights.aligner_w1, weights.aligner_b1, scratch.align_h,
                scratch.rows, in_dim, config.text_dim, stream);
    clock.stamp(Clock::kA1);
    gpu::gelu(scratch.align_h, scratch.rows * config.text_dim, stream);
    clock.stamp(Clock::kOther);
    gpu::linear(impl_->handle, scratch.align_h, weights.aligner_w2, weights.aligner_b2, out, scratch.rows,
                config.text_dim, config.text_dim, stream);
    clock.stamp(Clock::kA2);
    clock.finish(tokens, dim, config.layers, config.inter, patch_k, scratch.rows, config.text_dim,
                 config.downsample);
    return scratch.rows;
}

void write_image_span(void* span, const std::int32_t* types, int n_tokens, const void* embeds,
                      int embed_rows, const void* image_start, const void* image_end,
                      const void* image_newline, int text_dim, void* scratch, std::size_t scratch_bytes,
                      cudaStream_t stream) {
    require(span != nullptr && types != nullptr && embeds != nullptr, "vision span is missing a buffer");
    require(image_start != nullptr && image_end != nullptr && image_newline != nullptr,
            "vision delimiter vectors are missing");
    require(n_tokens > 0 && text_dim > 0, "vision span is empty");
    require(scratch != nullptr && scratch_bytes >= static_cast<std::size_t>(n_tokens) * 4u,
            "vision span scratch is short");
    int images = 0;
    for (int i = 0; i < n_tokens; ++i) {
        const int kind = types[i];
        require(kind >= 0 && kind <= 3, "vision span type is unknown");
        if (kind == static_cast<int>(TokenKind::Image)) { ++images; }
    }
    require(images == embed_rows, "vision span image slots do not match the encoder rows");
    CUDA_CHECK(cudaMemcpyAsync(scratch, types, static_cast<std::size_t>(n_tokens) * 4u,
                               cudaMemcpyHostToDevice, stream));
    gpu::write_span(span, static_cast<const std::int32_t*>(scratch), n_tokens, embeds, image_start,
                    image_end, image_newline, text_dim, stream);
}

} // namespace ninfer::models::deepseek_v41::vision
