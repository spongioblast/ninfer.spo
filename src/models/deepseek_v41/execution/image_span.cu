#include "models/deepseek_v41/execution/forward.h"

#include "models/deepseek_v41/load/vision_state.h"
#include "models/deepseek_v41/vision/encode.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstring>
#include <stdexcept>

namespace ninfer::models::deepseek_v41 {
namespace {

void require(bool ok, const char* message) {
    if (!ok) { throw std::invalid_argument(message); }
}

__global__ void replicate_hc(const __nv_bfloat16* src, __nv_bfloat16* dst, int token0, int n, int hc, int dim) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = n * hc * dim;
    if (i >= total) { return; }
    const int token = i / (hc * dim);
    const int rem = i - token * hc * dim;
    const int k = rem % dim;
    dst[(static_cast<long long>(token0 + token) * hc + (rem / dim)) * dim + k] = src[static_cast<long long>(token) * dim + k];
}

const void* resolve_embeds(LoadedModel& model, const ImageSpan& span, int* rows) {
    if (span.embeds != nullptr) {
        *rows = span.embed_rows;
        return span.embeds;
    }
    require(model.vision != nullptr && span.content_hash != nullptr, "image span has no embeds");
    for (const VisionState::Cached& item : model.vision->cache) {
        if (std::memcmp(item.hash.data(), span.content_hash, 32) == 0) {
            *rows = item.rows;
            return item.embeds.p;
        }
    }
    require(false, "image span is not in the encode cache");
    return nullptr;
}

} // namespace

int encode_image(LoadedModel& model, const void* patches, int n_vit_h, int n_vit_w, void* out,
                 const std::uint8_t* content_hash, cudaStream_t stream) {
    require(model.vision != nullptr && model.vision->present, "vision weights are not loaded");
    VisionState& vision = *model.vision;
    if (content_hash != nullptr) {
        for (const VisionState::Cached& item : vision.cache) {
            if (std::memcmp(item.hash.data(), content_hash, 32) != 0) { continue; }
            if (out != nullptr) {
                CUDA_CHECK(cudaMemcpyAsync(out, item.embeds.p,
                                           static_cast<std::size_t>(item.rows) * vision.config.text_dim * 2u,
                                           cudaMemcpyDeviceToDevice, stream));
            }
            return item.rows;
        }
    }
    if (out == nullptr) { require(content_hash != nullptr, "encode_image needs a destination or a content hash"); }
    if (vision.encoder == nullptr) { vision.encoder = std::make_unique<vision::Encoder>(); }
    const std::size_t bytes = vision::encode_workspace_bytes(vision.config, n_vit_h, n_vit_w);
    if (vision.workspace.bytes < bytes) { vision.workspace = DeviceBuffer(bytes); }
    const bool owned = out == nullptr;
    DeviceBuffer local;
    void* dest = out;
    if (owned) {
        const int rows = ((n_vit_h + vision.config.downsample - 1) / vision.config.downsample) *
                         ((n_vit_w + vision.config.downsample - 1) / vision.config.downsample);
        local = DeviceBuffer(static_cast<std::size_t>(rows) * vision.config.text_dim * 2u);
        dest = local.p;
    }
    const int produced = vision.encoder->encode(patches, n_vit_h, n_vit_w, dest, vision.weights, vision.workspace.p,
                                                vision.workspace.bytes, stream, nullptr);
    if (owned && content_hash != nullptr) {
        VisionState::Cached cached;
        std::memcpy(cached.hash.data(), content_hash, 32);
        cached.embeds = std::move(local);
        cached.rows = produced;
        vision.cache.push_back(std::move(cached));
    }
    return produced;
}

void apply_image_spans(LoadedModel& model, void* hidden, int n, int hc, int dim, const ImageSpan* spans,
                       int count, cudaStream_t stream) {
    if (count <= 0) { return; }
    require(model.vision != nullptr && model.vision->present && hidden != nullptr && spans != nullptr,
            "image spans need vision weights");
    require(hc > 0 && dim > 0, "image span shape");
    VisionState& vision = *model.vision;
    for (int i = 0; i < count; ++i) {
        const ImageSpan& span = spans[i];
        require(span.offset >= 0 && span.n_tokens > 0 && span.offset + span.n_tokens <= n, "image span range");
        require(span.types != nullptr, "image span types");
        int rows = 0;
        const void* embeds = resolve_embeds(model, span, &rows);
        const std::size_t flat = static_cast<std::size_t>(span.n_tokens) * dim * sizeof(__nv_bfloat16);
        const std::size_t scratch = static_cast<std::size_t>(span.n_tokens) * 4u;
        if (vision.span_scratch.bytes < flat + scratch) { vision.span_scratch = DeviceBuffer(flat + scratch); }
        auto* base = static_cast<unsigned char*>(vision.span_scratch.p);
        vision::write_image_span(base, span.types, span.n_tokens, embeds, rows, vision.weights.image_start,
                                 vision.weights.image_end, vision.weights.image_newline, dim, base + flat, scratch,
                                 stream);
        const int threads = 256;
        const int work = span.n_tokens * hc * dim;
        replicate_hc<<<(work + threads - 1) / threads, threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(base), static_cast<__nv_bfloat16*>(hidden), span.offset,
            span.n_tokens, hc, dim);
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace ninfer::models::deepseek_v41
