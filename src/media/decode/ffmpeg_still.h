#pragma once

#include "media/decode/decode.h"

namespace ninfer::media::decode {

// Present when a Windows build also links FFmpeg, so tests can compare it with WIC.
#if defined(NINFER_IMAGE_WIC) && defined(NINFER_HAVE_FFMPEG)
ImageInfo ffmpeg_inspect_still_image(std::span<const std::uint8_t> bytes, const Policy& policy);
Image ffmpeg_decode_still_image(std::span<const std::uint8_t> bytes, const Policy& policy);
#endif

} // namespace ninfer::media::decode
