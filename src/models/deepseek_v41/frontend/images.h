#pragma once

#include "core/sha256.h"
#include "models/deepseek_v41/vision/preprocess.h"
#include "ninfer/types/engine.h"
#include "ninfer/types/output.h"

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace ninfer::models::deepseek_v41 {

// Decoded RGB plus the bf16 patches from prepare_image. Shared by the prompt and the media cache
// so a later encode does not decode the same bytes again.
struct ImagePayload {
    Sha256Digest content_hash{};
    int width  = 0;
    int height = 0;
    std::vector<std::uint8_t> rgb;
    vision::PreparedImage prepared;
};

// One expanded image span. `token_types` on the prompt is parallel to `tokens`: Text (-1) outside
// spans, and the official Start / Image / NewLine / End kinds inside. `span_start` is the first
// of `n_tokens` copies of the image token id.
struct VisionImage {
    std::uint32_t span_start = 0;
    std::uint32_t n_tokens   = 0;
    int n_vit_h              = 0;
    int n_vit_w              = 0;
    Sha256Digest content_hash{};
    std::shared_ptr<const ImagePayload> payload;
};

struct ImageExpandStats {
    double seconds                 = 0.0;
    std::size_t media_bytes        = 0;
    std::uint64_t raw_patches      = 0;
    std::uint64_t vision_tokens    = 0;
    std::size_t patch_bytes        = 0;
    std::size_t cache_hits         = 0;
    std::size_t cache_misses       = 0;
    std::size_t built_patch_bytes  = 0;
    std::size_t reused_patch_bytes = 0;
};

// `origin_to_expanded[i]` is the expanded token index of original token i. The last entry is the
// expanded length, so a frontier of "after the last original token" maps to the expanded end.
struct ExpandedImages {
    std::vector<TokenId> tokens;
    std::vector<std::int32_t> token_types;
    std::vector<VisionImage> images;
    std::vector<std::uint32_t> origin_to_expanded;
    ImageExpandStats stats;
};

class ImageCache {
public:
    explicit ImageCache(std::size_t capacity_bytes);
    ImageCache(const ImageCache&)            = delete;
    ImageCache& operator=(const ImageCache&) = delete;
    ImageCache(ImageCache&&)                 = delete;
    ImageCache& operator=(ImageCache&&)      = delete;
    ~ImageCache();

    // Same bytes and the same geometry reuse one payload. `hit` is true when the RGB was already
    // cached. RejectOversized throws when the unshrunk grid exceeds `geometry.max_tokens`.
    [[nodiscard]] std::shared_ptr<const ImagePayload>
    prepare(std::span<const std::uint8_t> bytes, ImageResizePolicy policy,
            const vision::GeometryConfig& geometry, const PreparationControl& control, bool& hit);

    [[nodiscard]] MediaCacheSummary summary() const;

private:
    struct State;
    std::unique_ptr<State> state_;
};

// Media parts in conversation order. Video is rejected. Bytes are moved out of the messages.
[[nodiscard]] std::vector<OwnedMedia> take_image_media(std::vector<ChatMessage>& messages);

// prepare_vl_inputs: each image token id becomes `image_token_count` copies of that id, with the
// official type vector beside it. Text positions keep their ids and type Text.
[[nodiscard]] ExpandedImages expand_image_tokens(const std::vector<TokenId>& tokens,
                                                 std::vector<OwnedMedia> media, TokenId image_token,
                                                 const vision::GeometryConfig& geometry,
                                                 bool vision_enabled, ImageCache& cache,
                                                 const PreparationControl& control);

} // namespace ninfer::models::deepseek_v41
