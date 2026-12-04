#pragma once

#include "media/decode/decode.h"

namespace ninfer::media::decode {

// JPEG APP1 orientation, or 1 when the buffer is not a JPEG or has no usable tag.
int jpeg_exif_orientation(std::span<const std::uint8_t> bytes);

void ensure_frame_geometry(int width, int height, std::uint64_t max_pixels);

ImageInfo oriented_info(int width, int height, int orientation);

Image apply_orientation(Image image, int orientation);

} // namespace ninfer::media::decode
