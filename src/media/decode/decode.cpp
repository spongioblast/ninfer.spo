#include "media/decode/decode.h"

#include "media/decode/backend.h"
#include "media/decode/netpbm.h"

#include <optional>
#include <utility>

namespace ninfer::media::decode {
namespace {

void validate_input(std::span<const std::uint8_t> bytes, const Policy& policy) {
    if (policy.max_bytes == 0) { throw std::invalid_argument("media byte limit must be positive"); }
    if (bytes.empty()) { throw Error(ErrorKind::InvalidInput, "media bytes are empty"); }
    if (bytes.size() > policy.max_bytes) {
        throw Error(ErrorKind::BudgetExceeded, "media bytes exceed byte limit");
    }
}

} // namespace

ImageInfo inspect_image(std::span<const std::uint8_t> bytes, const Policy& policy) {
    validate_input(bytes, policy);
    if (policy.checkpoint) { policy.checkpoint(); }
    if (std::optional<ImageInfo> netpbm = inspect_netpbm(bytes, policy)) { return *netpbm; }
    return inspect_still_image(bytes, policy);
}

Image decode_image(std::span<const std::uint8_t> bytes, const Policy& policy) {
    validate_input(bytes, policy);
    if (policy.checkpoint) { policy.checkpoint(); }
    if (std::optional<Image> netpbm = decode_netpbm(bytes, policy)) { return std::move(*netpbm); }
    return decode_still_image(bytes, policy);
}

VideoInfo inspect_video(std::span<const std::uint8_t> bytes, const Policy& policy,
                        double target_fps, int min_frames, int max_frames) {
    validate_input(bytes, policy);
    if (policy.checkpoint) { policy.checkpoint(); }
    return inspect_video_stream(bytes, policy, target_fps, min_frames, max_frames);
}

Video decode_video(std::span<const std::uint8_t> bytes, const Policy& policy, double target_fps,
                   int min_frames, int max_frames) {
    validate_input(bytes, policy);
    if (policy.checkpoint) { policy.checkpoint(); }
    return decode_video_stream(bytes, policy, target_fps, min_frames, max_frames);
}

} // namespace ninfer::media::decode
