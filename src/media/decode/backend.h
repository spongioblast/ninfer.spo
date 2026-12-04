#pragma once

#include "media/decode/decode.h"

namespace ninfer::media::decode {

ImageInfo inspect_still_image(std::span<const std::uint8_t> bytes, const Policy& policy);
Image decode_still_image(std::span<const std::uint8_t> bytes, const Policy& policy);

VideoInfo inspect_video_stream(std::span<const std::uint8_t> bytes, const Policy& policy,
                               double target_fps, int min_frames, int max_frames);
Video decode_video_stream(std::span<const std::uint8_t> bytes, const Policy& policy,
                          double target_fps, int min_frames, int max_frames);

} // namespace ninfer::media::decode
