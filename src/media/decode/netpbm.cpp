#include "media/decode/netpbm.h"

#include "media/decode/orient.h"

#include <cstddef>

namespace ninfer::media::decode {
namespace {

struct Header {
    int channels      = 0;
    int width         = 0;
    int height        = 0;
    int max_value     = 255;
    std::size_t pixel_offset = 0;
};

bool is_space(std::uint8_t byte) {
    return byte == ' ' || byte == '\t' || byte == '\n' || byte == '\r' || byte == '\v' ||
           byte == '\f';
}

int read_field(std::span<const std::uint8_t> bytes, std::size_t& at) {
    for (;;) {
        while (at < bytes.size() && is_space(bytes[at])) { ++at; }
        if (at < bytes.size() && bytes[at] == '#') {
            while (at < bytes.size() && bytes[at] != '\n' && bytes[at] != '\r') { ++at; }
            continue;
        }
        break;
    }
    if (at >= bytes.size() || bytes[at] < '0' || bytes[at] > '9') {
        throw Error(ErrorKind::InvalidInput, "Netpbm header is malformed");
    }
    long long value = 0;
    while (at < bytes.size() && bytes[at] >= '0' && bytes[at] <= '9') {
        value = value * 10 + (bytes[at] - '0');
        if (value > 1'000'000'000) { throw Error(ErrorKind::InvalidInput, "Netpbm header is malformed"); }
        ++at;
    }
    return static_cast<int>(value);
}

std::optional<Header> read_header(std::span<const std::uint8_t> bytes, const Policy& policy) {
    if (bytes.size() < 2 || bytes[0] != 'P' || (bytes[1] != '5' && bytes[1] != '6')) {
        return std::nullopt;
    }
    Header header;
    header.channels = bytes[1] == '6' ? 3 : 1;
    std::size_t at  = 2;
    header.width    = read_field(bytes, at);
    header.height   = read_field(bytes, at);
    const int max   = read_field(bytes, at);
    header.max_value = max;
    if (max <= 0 || max > 255) {
        throw Error(ErrorKind::InvalidInput, "only 8-bit Netpbm images are supported");
    }
    if (at >= bytes.size() || !is_space(bytes[at])) {
        throw Error(ErrorKind::InvalidInput, "Netpbm header is malformed");
    }
    header.pixel_offset = at + 1;
    ensure_frame_geometry(header.width, header.height, policy.max_decoded_pixels);
    const std::uint64_t samples = static_cast<std::uint64_t>(header.width) *
                                  static_cast<std::uint64_t>(header.height) *
                                  static_cast<std::uint64_t>(header.channels);
    if (bytes.size() - header.pixel_offset < samples) {
        throw Error(ErrorKind::InvalidInput, "Netpbm pixel data is truncated");
    }
    return header;
}

} // namespace

std::optional<ImageInfo> inspect_netpbm(std::span<const std::uint8_t> bytes, const Policy& policy) {
    const std::optional<Header> header = read_header(bytes, policy);
    if (!header) { return std::nullopt; }
    return ImageInfo{.width = header->width, .height = header->height};
}

std::optional<Image> decode_netpbm(std::span<const std::uint8_t> bytes, const Policy& policy) {
    const std::optional<Header> header = read_header(bytes, policy);
    if (!header) { return std::nullopt; }
    Image image;
    image.width  = header->width;
    image.height = header->height;
    const std::size_t pixels =
        static_cast<std::size_t>(header->width) * static_cast<std::size_t>(header->height);
    const std::uint8_t* source = bytes.data() + header->pixel_offset;
    if (header->channels == 3) {
        image.rgb.assign(source, source + pixels * 3);
    } else {
        image.rgb.resize(pixels * 3);
        for (std::size_t index = 0; index < pixels; ++index) {
            image.rgb[index * 3] = image.rgb[index * 3 + 1] = image.rgb[index * 3 + 2] = source[index];
        }
    }
    if (header->max_value != 255) {
        const unsigned max = static_cast<unsigned>(header->max_value);
        for (std::uint8_t& sample : image.rgb) {
            const unsigned clamped = sample > max ? max : sample;
            sample = static_cast<std::uint8_t>((clamped * 255U + max / 2) / max);
        }
    }
    return image;
}

} // namespace ninfer::media::decode
