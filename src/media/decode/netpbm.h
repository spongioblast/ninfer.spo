#pragma once

#include "media/decode/decode.h"

#include <optional>

namespace ninfer::media::decode {

// Binary PGM (P5) and PPM (P6) with 8-bit samples. WIC has no Netpbm codec, so these are read
// here on every platform. Returns nothing when the bytes do not start with P5 or P6.
std::optional<ImageInfo> inspect_netpbm(std::span<const std::uint8_t> bytes, const Policy& policy);
std::optional<Image> decode_netpbm(std::span<const std::uint8_t> bytes, const Policy& policy);

} // namespace ninfer::media::decode
