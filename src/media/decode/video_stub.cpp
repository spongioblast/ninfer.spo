#include "media/decode/backend.h"

namespace ninfer::media::decode {
namespace {

[[noreturn]] void video_needs_ffmpeg() {
    throw Error(ErrorKind::InvalidInput,
                "video input needs a build with FFmpeg (NINFER_ENABLE_VIDEO)");
}

} // namespace

VideoInfo inspect_video_stream(std::span<const std::uint8_t>, const Policy&, double, int, int) {
    video_needs_ffmpeg();
}

Video decode_video_stream(std::span<const std::uint8_t>, const Policy&, double, int, int) {
    video_needs_ffmpeg();
}

} // namespace ninfer::media::decode
