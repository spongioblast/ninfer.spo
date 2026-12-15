#pragma once

#include <cstdint>
#include <vector>

namespace ninfer::models::deepseek_v41::vision {

// image_processor.py token kinds. TEXT is only used outside an image span.
enum class TokenKind : std::int32_t {
    Text    = -1,
    Start   = 0,
    Image   = 1,
    NewLine = 2,
    End     = 3,
};

// vision_max_wh_ratio null in the release is max_wh_ratio == 0.
struct GeometryConfig {
    int patch         = 14;
    int downsample    = 3;
    int max_tokens    = 1024;
    int min_pixels    = 295936;
    double max_wh_ratio = 0.0;
};

struct ImageGrid {
    int n_llm_h     = 0;
    int n_llm_w     = 0;
    int n_vit_h     = 0;
    int n_vit_w     = 0;
    int canvas_h    = 0;
    int canvas_w    = 0;
    int tokens      = 0;
    bool stretch    = false;
};

// [IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]
[[nodiscard]] int image_token_count(int n_llm_h, int n_llm_w);

[[nodiscard]] std::vector<std::int32_t> image_token_types(int n_llm_h, int n_llm_w);

// Resize plan for an original image of `width` x `height`. Pure function of the config.
[[nodiscard]] ImageGrid plan_image_grid(int width, int height, const GeometryConfig& config);

// `rgb` is decoded row-major RGB, `height` * `width` * 3 bytes. Patches are bf16 in the
// official order [n_vit_h * n_vit_w, 3, patch, patch], which is row-major [patches, 3*patch*patch].
struct PreparedImage {
    ImageGrid grid;
    std::vector<std::uint16_t> patches;
    std::vector<std::int32_t> types;
};

[[nodiscard]] PreparedImage prepare_image(const std::uint8_t* rgb, int width, int height,
                                          const GeometryConfig& config);

[[nodiscard]] GeometryConfig flash_geometry();

} // namespace ninfer::models::deepseek_v41::vision
