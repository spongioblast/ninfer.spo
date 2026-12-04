#include "media/decode/orient.h"

#include <algorithm>
#include <cstring>

namespace ninfer::media::decode {

int jpeg_exif_orientation(std::span<const std::uint8_t> bytes) {
    constexpr std::size_t limit = 1ULL << 20;
    bytes                       = bytes.first(std::min(limit, bytes.size()));
    if (bytes.size() < 4 || bytes[0] != 0xff || bytes[1] != 0xd8) { return 1; }
    auto be16 = [&](std::size_t offset) {
        return static_cast<std::uint16_t>((bytes[offset] << 8U) | bytes[offset + 1]);
    };
    std::size_t marker = 2;
    while (marker + 4 <= bytes.size()) {
        if (bytes[marker] != 0xff) { break; }
        const std::uint8_t kind = bytes[marker + 1];
        if (kind == 0xda || kind == 0xd9) { break; }
        const std::uint16_t length = be16(marker + 2);
        if (length < 2 || marker + 2 + length > bytes.size()) { break; }
        const std::size_t payload      = marker + 4;
        const std::size_t payload_size = length - 2;
        if (kind == 0xe1 && payload_size >= 14 &&
            std::memcmp(bytes.data() + payload, "Exif\0\0", 6) == 0) {
            const std::size_t tiff = payload + 6;
            const bool little      = bytes[tiff] == 'I' && bytes[tiff + 1] == 'I';
            const bool big         = bytes[tiff] == 'M' && bytes[tiff + 1] == 'M';
            if (!little && !big) { return 1; }
            auto u16 = [&](std::size_t offset) -> std::uint16_t {
                if (offset + 2 > bytes.size()) { return 0; }
                return little ? static_cast<std::uint16_t>(bytes[offset] | bytes[offset + 1] << 8U)
                              : static_cast<std::uint16_t>(bytes[offset] << 8U | bytes[offset + 1]);
            };
            auto u32 = [&](std::size_t offset) -> std::uint32_t {
                if (offset + 4 > bytes.size()) { return 0; }
                if (little) {
                    return static_cast<std::uint32_t>(bytes[offset]) |
                           static_cast<std::uint32_t>(bytes[offset + 1]) << 8U |
                           static_cast<std::uint32_t>(bytes[offset + 2]) << 16U |
                           static_cast<std::uint32_t>(bytes[offset + 3]) << 24U;
                }
                return static_cast<std::uint32_t>(bytes[offset]) << 24U |
                       static_cast<std::uint32_t>(bytes[offset + 1]) << 16U |
                       static_cast<std::uint32_t>(bytes[offset + 2]) << 8U |
                       static_cast<std::uint32_t>(bytes[offset + 3]);
            };
            if (u16(tiff + 2) != 42) { return 1; }
            const std::size_t ifd = tiff + u32(tiff + 4);
            if (ifd + 2 > bytes.size()) { return 1; }
            const std::uint16_t count = u16(ifd);
            for (std::uint16_t i = 0; i < count; ++i) {
                const std::size_t entry = ifd + 2 + static_cast<std::size_t>(i) * 12;
                if (entry + 12 > bytes.size()) { return 1; }
                if (u16(entry) == 0x0112 && u16(entry + 2) == 3 && u32(entry + 4) == 1) {
                    const int orientation = u16(entry + 8);
                    return orientation >= 1 && orientation <= 8 ? orientation : 1;
                }
            }
            return 1;
        }
        marker += 2 + length;
    }
    return 1;
}

void ensure_frame_geometry(int width, int height, std::uint64_t max_pixels) {
    if (width <= 0 || height <= 0) {
        throw Error(ErrorKind::InvalidInput, "decoded media dimensions are invalid");
    }
    const auto wide = static_cast<std::uint64_t>(width);
    const auto high = static_cast<std::uint64_t>(height);
    if (high != 0 && wide > max_pixels / high) {
        throw Error(ErrorKind::BudgetExceeded, "decoded media pixels exceed processor limit");
    }
}

namespace {

int usable_orientation(int orientation) {
    return orientation >= 1 && orientation <= 8 ? orientation : 1;
}

} // namespace

ImageInfo oriented_info(int width, int height, int orientation) {
    orientation    = usable_orientation(orientation);
    const bool swap = orientation >= 5;
    return ImageInfo{.width = swap ? height : width, .height = swap ? width : height};
}

Image apply_orientation(Image image, int orientation) {
    orientation = usable_orientation(orientation);
    if (orientation == 1) { return image; }
    const int width  = image.width;
    const int height = image.height;
    Image rotated;
    const bool swap = orientation >= 5;
    rotated.width   = swap ? height : width;
    rotated.height  = swap ? width : height;
    rotated.rgb.resize(image.rgb.size());
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int rx = 0;
            int ry = 0;
            if (orientation == 2) {
                rx = width - 1 - x;
                ry = y;
            } else if (orientation == 3) {
                rx = width - 1 - x;
                ry = height - 1 - y;
            } else if (orientation == 4) {
                rx = x;
                ry = height - 1 - y;
            } else if (orientation == 5) {
                rx = y;
                ry = x;
            } else if (orientation == 6) {
                rx = height - 1 - y;
                ry = x;
            } else if (orientation == 7) {
                rx = height - 1 - y;
                ry = width - 1 - x;
            } else {
                rx = y;
                ry = width - 1 - x;
            }
            const std::size_t src = (static_cast<std::size_t>(y) * width + x) * 3;
            const std::size_t dst = (static_cast<std::size_t>(ry) * rotated.width + rx) * 3;
            std::copy_n(image.rgb.data() + src, 3, rotated.rgb.data() + dst);
        }
    }
    return rotated;
}

} // namespace ninfer::media::decode
