#include "media/decode/decode.h"
#if defined(NINFER_HAVE_FFMPEG) && defined(NINFER_IMAGE_WIC)
#include "media/decode/ffmpeg_still.h"
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

// Neroued/ninfer#20: this 300x200 yuvj420p JPEG selected an swscale SIMD path that overwrote a
// width-tight RGB24 destination. Keep the exact public reproducer so the test does not depend on
// an encoder or external files.
constexpr std::string_view issue_20_jpeg_base64 = R"jpeg(
/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAx
NDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIy
MjIyMjIyMjL/wAARCADIASwDASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUF
BAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVW
V1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi
4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAEC
AxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVm
Z2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq
8vP09fb3+Pn6/9oADAMBAAIRAxEAPwDFooor7E+RCiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAK
KKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKA
CiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiii
gAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooA7TQtC0290W3uLi23yvu3NvYZwxHY+1aP/AAjGj/8APn/5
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
z/nP/IyxH+Of/pTP0rAf7rS/wx/JBRRRXmnWFFFFABRRRQAUUUUAFFFFABRRRQAUUUUAFFFFABRRRQAUUUUAFFFFABXDeM/+QxD/
ANe6/wDoTV3NcN4z/wCQxD/17r/6E1fXcE/8jZf4ZHicQf7k/VHOUUUV+yHwoUUUUAFFFFABRRRQAUUUUAFFFFAHeeHdQsoNBto5
ry3jcbsq8oBHzHsTWr/aunf8/wDa/wDf5f8AGvLqK+HxfA+HxOIqV3Vac23surufQUeIatKlGmoLRJfceo/2rp3/AD/2v/f5f8aP
7V07/n/tf+/y/wCNeXUVz/8AEP8ADf8AP6X3I1/1lq/8+197PUf7V07/AJ/7X/v8v+NH9q6d/wA/9r/3+X/GvLqKP+If4b/n9L7k
H+stX/n2vvZ6j/aunf8AP/a/9/l/xo/tXTv+f+1/7/L/AI15dRR/xD/Df8/pfcg/1lq/8+197PUf7V07/n/tf+/y/wCNH9q6d/z/
ANr/AN/l/wAa8uoo/wCIf4b/AJ/S+5B/rLV/59r72eo/2rp3/P8A2v8A3+X/ABo/tXTv+f8Atf8Av8v+NeXUUf8AEP8ADf8AP6X3
IP8AWWr/AM+197PUf7V07/n/ALX/AL/L/jR/aunf8/8Aa/8Af5f8a8uoo/4h/hv+f0vuQf6y1f8An2vvZ6j/AGrp3/P/AGv/AH+X
/Gj+1dO/5/7X/v8AL/jXl1FH/EP8N/z+l9yD/WWr/wA+197PUf7V07/n/tf+/wAv+NH9q6d/z/2v/f5f8a8uoo/4h/hv+f0vuQf6
y1f+fa+9nqP9q6d/z/2v/f5f8aP7V07/AJ/7X/v8v+NeXUUf8Q/w3/P6X3IP9Zav/Ptfez1H+1dO/wCf+1/7/L/jR/aunf8AP/a/
9/l/xry6ij/iH+G/5/S+5B/rLV/59r72eo/2rp3/AD/2v/f5f8aP7V07/n/tf+/y/wCNeXUUf8Q/w3/P6X3IP9Zav/Ptfez1H+1d
O/5/7X/v8v8AjXGeLbiG51WJ4Jo5VEABaNgwzubjisGivUyfhOjlmJWJhUcnZqzS6nHjs6qYuj7KUUgooor6w8YKKKKACiiigAoo
ooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAK
KKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKA
CiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiii
gD//2Q==
)jpeg";

std::vector<std::uint8_t> decode_base64(std::string_view encoded) {
    std::array<int, 256> values;
    values.fill(-1);
    constexpr std::string_view alphabet =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (std::size_t i = 0; i < alphabet.size(); ++i) {
        values[static_cast<unsigned char>(alphabet[i])] = static_cast<int>(i);
    }

    std::vector<std::uint8_t> out;
    out.reserve(encoded.size() * 3 / 4);
    unsigned accumulator = 0;
    int bits             = 0;
    for (const unsigned char byte : encoded) {
        if (std::isspace(byte)) { continue; }
        if (byte == '=') { break; }
        const int value = values[byte];
        if (value < 0) { throw std::runtime_error("invalid base64 fixture"); }
        accumulator = (accumulator << 6U) | static_cast<unsigned>(value);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<std::uint8_t>(accumulator >> bits));
            accumulator &= (1U << bits) - 1U;
        }
    }
    return out;
}

void expect_pixel(const ninfer::media::decode::Image& image, int x, int y,
                  std::array<int, 3> expected, int tolerance) {
    const std::size_t offset = (static_cast<std::size_t>(y) * image.width + x) * 3;
    for (int channel = 0; channel < 3; ++channel) {
        const int actual = image.rgb[offset + static_cast<std::size_t>(channel)];
        if (actual < expected[static_cast<std::size_t>(channel)] - tolerance ||
            actual > expected[static_cast<std::size_t>(channel)] + tolerance) {
            throw std::runtime_error("decoded JPEG pixel mismatch");
        }
    }
}

void test_issue_20_unaligned_jpeg() {
    const std::vector<std::uint8_t> encoded     = decode_base64(issue_20_jpeg_base64);
    const ninfer::media::decode::ImageInfo info = ninfer::media::decode::inspect_image(encoded, {});
    const ninfer::media::decode::Image image    = ninfer::media::decode::decode_image(encoded, {});
    if (info.width != image.width || info.height != image.height || image.width != 300 ||
        image.height != 200 || image.rgb.size() != 300U * 200U * 3U) {
        throw std::runtime_error("decoded JPEG dimensions mismatch");
    }

    constexpr std::array<int, 3> blue   = {29, 120, 199};
    constexpr std::array<int, 3> yellow = {255, 200, 1};
    expect_pixel(image, 0, 0, blue, 3);
    expect_pixel(image, 299, 0, blue, 3);
    expect_pixel(image, 0, 199, blue, 3);
    expect_pixel(image, 299, 199, blue, 3);
    expect_pixel(image, 150, 100, yellow, 4);

#if defined(NINFER_HAVE_FFMPEG)
    const ninfer::media::decode::VideoInfo video_info =
        ninfer::media::decode::inspect_video(encoded, {}, 2.0, 4, 16);
    const ninfer::media::decode::Video video =
        ninfer::media::decode::decode_video(encoded, {}, 2.0, 4, 16);
    if (video_info.width != video.width || video_info.height != video.height ||
        video_info.sampled_frames != static_cast<int>(video.frames.size()) ||
        video_info.indices != video.indices) {
        throw std::runtime_error("inspected video geometry differs from decoded video");
    }
#else
    auto expect_no_video = [](auto&& call) {
        try {
            call();
            throw std::runtime_error("video was accepted without FFmpeg");
        } catch (const ninfer::media::decode::Error& error) {
            const std::string message = error.what();
            if (error.kind() != ninfer::media::decode::ErrorKind::InvalidInput ||
                message.find("NINFER_ENABLE_VIDEO") == std::string::npos) {
                throw std::runtime_error(std::string("unexpected video error: ") + message);
            }
        }
    };
    expect_no_video([&] { ninfer::media::decode::inspect_video(encoded, {}, 2.0, 4, 16); });
    expect_no_video([&] { ninfer::media::decode::decode_video(encoded, {}, 2.0, 4, 16); });
#endif
}

// A JPEG whose leading bytes look like MPEG-TS packets made FFmpeg's content probe pick the mpegts
// demuxer, which then failed with "End of file". Fake packets in a COM segment reproduce it.
void test_jpeg_resembling_mpegts() {
    const std::vector<std::uint8_t> jpeg = decode_base64(issue_20_jpeg_base64);
    constexpr std::size_t packet_size     = 188;
    constexpr std::size_t packets         = 16;
    std::vector<std::uint8_t> comment;
    for (std::size_t i = 0; i < packets; ++i) {
        const auto counter = static_cast<std::uint8_t>(0x10U | (i & 15U));
        comment.insert(comment.end(), {0x47, 0x00, 0x00, counter});
        comment.insert(comment.end(), packet_size - 4, 0xff);
    }
    const std::size_t segment_length = comment.size() + 2;
    std::vector<std::uint8_t> encoded(jpeg.begin(), jpeg.begin() + 2);
    encoded.insert(encoded.end(), {0xff, 0xfe, static_cast<std::uint8_t>(segment_length >> 8U),
                                   static_cast<std::uint8_t>(segment_length & 0xffU)});
    encoded.insert(encoded.end(), comment.begin(), comment.end());
    encoded.insert(encoded.end(), jpeg.begin() + 2, jpeg.end());

    const ninfer::media::decode::ImageInfo info = ninfer::media::decode::inspect_image(encoded, {});
    const ninfer::media::decode::Image image    = ninfer::media::decode::decode_image(encoded, {});
    if (info.width != 300 || info.height != 200 || image.width != 300 || image.height != 200) {
        throw std::runtime_error("JPEG resembling MPEG-TS decoded with wrong dimensions");
    }
    expect_pixel(image, 150, 100, {255, 200, 1}, 4);
}

std::vector<std::uint8_t> two_by_two_bmp() {
    // Top-down colors after decode: red, green / blue, white. BMP stores bottom-up BGR.
    std::vector<std::uint8_t> bytes(70, 0);
    bytes[0] = 'B';
    bytes[1] = 'M';
    bytes[2] = 70;
    bytes[10] = 54;
    bytes[14] = 40;
    bytes[18] = 2;
    bytes[22] = 2;
    bytes[26] = 1;
    bytes[28] = 24;
    const std::uint8_t pixels[] = {
        255, 0, 0, 255, 255, 255, 0, 0,  // y = 1: blue, white
        0, 0, 255, 0, 255, 0, 0, 0,      // y = 0: red, green
    };
    for (std::size_t i = 0; i < sizeof(pixels); ++i) { bytes[54 + i] = pixels[i]; }
    return bytes;
}

void expect_exact(const ninfer::media::decode::Image& image, int x, int y,
                  std::array<int, 3> expected) {
    expect_pixel(image, x, y, expected, 0);
}

void test_bmp_and_gif_pixels() {
    const ninfer::media::decode::Image bmp =
        ninfer::media::decode::decode_image(two_by_two_bmp(), {});
    if (bmp.width != 2 || bmp.height != 2) { throw std::runtime_error("BMP dimensions"); }
    expect_exact(bmp, 0, 0, {255, 0, 0});
    expect_exact(bmp, 1, 0, {0, 255, 0});
    expect_exact(bmp, 0, 1, {0, 0, 255});
    expect_exact(bmp, 1, 1, {255, 255, 255});

    const std::uint8_t gif[] = {
        0x47, 0x49, 0x46, 0x38, 0x39, 0x61, 0x01, 0x00, 0x01, 0x00, 0x80, 0x00, 0x00, 0xff, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x2c, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0x02,
        0x02, 0x44, 0x01, 0x00, 0x3b};
    const ninfer::media::decode::Image frame = ninfer::media::decode::decode_image(
        std::span<const std::uint8_t>(gif, sizeof(gif)), {});
    if (frame.width != 1 || frame.height != 1) { throw std::runtime_error("GIF dimensions"); }
    expect_exact(frame, 0, 0, {255, 0, 0});
}

std::vector<std::uint8_t> netpbm(std::string header, std::vector<std::uint8_t> samples) {
    std::vector<std::uint8_t> bytes(header.begin(), header.end());
    bytes.insert(bytes.end(), samples.begin(), samples.end());
    return bytes;
}

void test_netpbm_pixels() {
    const auto ppm = netpbm("P6\n# comment\n2 1\n255\n", {255, 0, 0, 0, 0, 255});
    const auto color = ninfer::media::decode::decode_image(ppm, {});
    if (color.width != 2 || color.height != 1) { throw std::runtime_error("PPM dimensions"); }
    expect_exact(color, 0, 0, {255, 0, 0});
    expect_exact(color, 1, 0, {0, 0, 255});
    const auto info = ninfer::media::decode::inspect_image(ppm, {});
    if (info.width != 2 || info.height != 1) { throw std::runtime_error("PPM inspect dimensions"); }

    const auto gray = ninfer::media::decode::decode_image(netpbm("P5 1 2 15\n", {15, 0}), {});
    expect_exact(gray, 0, 0, {255, 255, 255});
    expect_exact(gray, 0, 1, {0, 0, 0});

    for (const auto& broken : {netpbm("P6\n2 2\n255\n", {1, 2, 3}), netpbm("P6\n1 1\n65535\n", {0})}) {
        try {
            ninfer::media::decode::decode_image(broken, {});
            throw std::runtime_error("broken Netpbm was accepted");
        } catch (const ninfer::media::decode::Error& error) {
            if (error.kind() != ninfer::media::decode::ErrorKind::InvalidInput) { throw; }
        }
    }
}

void test_input_budgets() {
    ninfer::media::decode::Policy policy;
    policy.max_bytes = 8;
    const std::vector<std::uint8_t> jpeg = decode_base64(issue_20_jpeg_base64);
    try {
        ninfer::media::decode::decode_image(jpeg, policy);
        throw std::runtime_error("oversized media was accepted");
    } catch (const ninfer::media::decode::Error& error) {
        if (error.kind() != ninfer::media::decode::ErrorKind::BudgetExceeded) { throw; }
    }
    try {
        ninfer::media::decode::decode_image({}, {});
        throw std::runtime_error("empty media was accepted");
    } catch (const ninfer::media::decode::Error& error) {
        if (error.kind() != ninfer::media::decode::ErrorKind::InvalidInput) { throw; }
    }
    const std::uint8_t garbage[] = {0, 1, 2, 3, 4, 5, 6, 7};
    try {
        ninfer::media::decode::inspect_image(std::span<const std::uint8_t>(garbage, sizeof(garbage)),
                                             {});
        throw std::runtime_error("unsupported media was accepted");
    } catch (const ninfer::media::decode::Error& error) {
        if (error.kind() != ninfer::media::decode::ErrorKind::InvalidInput) { throw; }
    }
}

std::vector<std::uint8_t> read_fixture(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) { throw std::runtime_error("missing fixture " + path.string()); }
    return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(stream),
                                     std::istreambuf_iterator<char>());
}

int max_abs_diff(const ninfer::media::decode::Image& left, const ninfer::media::decode::Image& right) {
    if (left.width != right.width || left.height != right.height ||
        left.rgb.size() != right.rgb.size()) {
        throw std::runtime_error("backend geometry mismatch");
    }
    int diff = 0;
    for (std::size_t i = 0; i < left.rgb.size(); ++i) {
        diff = std::max(diff, std::abs(static_cast<int>(left.rgb[i]) - static_cast<int>(right.rgb[i])));
    }
    return diff;
}

void test_backend_comparison() {
#if defined(NINFER_HAVE_FFMPEG) && defined(NINFER_IMAGE_WIC)
    const std::filesystem::path root =
        std::filesystem::path(NINFER_SOURCE_DIR) / "tests" / "fixtures" / "media";
    struct Case {
        const char* name;
        int max_allowed;
    };
    const Case cases[] = {{"gradient.png", 0}, {"alpha.png", 0}, {"gradient.bmp", 0},
                          {"gradient.gif", 0}, {"anim.gif", 0},   {"gradient.tif", 0},
                          {"gradient.webp", 0}, {"gradient.jpg", 96}, {"orient6.jpg", 96}};
    for (const Case& item : cases) {
        const std::vector<std::uint8_t> bytes = read_fixture(root / item.name);
        const ninfer::media::decode::Image wic = ninfer::media::decode::decode_image(bytes, {});
        const ninfer::media::decode::Image ffmpeg =
            ninfer::media::decode::ffmpeg_decode_still_image(bytes, {});
        const int diff = max_abs_diff(wic, ffmpeg);
        long long sum = 0;
        std::size_t worst = 0;
        int worst_diff = 0;
        for (std::size_t i = 0; i < wic.rgb.size(); ++i) {
            const int delta = std::abs(static_cast<int>(wic.rgb[i]) - static_cast<int>(ffmpeg.rgb[i]));
            sum += delta;
            if (delta > worst_diff) {
                worst_diff = delta;
                worst = i;
            }
        }
        const std::size_t pixel = worst / 3;
        const std::size_t channel = worst % 3;
        std::cout << "compare " << item.name << " " << wic.width << "x" << wic.height
                  << " max_abs=" << diff << " mean_abs="
                  << (wic.rgb.empty() ? 0.0 : static_cast<double>(sum) / static_cast<double>(wic.rgb.size()))
                  << " worst=(" << (pixel % static_cast<std::size_t>(wic.width)) << ","
                  << (pixel / static_cast<std::size_t>(wic.width)) << ") ch=" << channel
                  << " wic=" << static_cast<int>(wic.rgb[worst])
                  << " ffmpeg=" << static_cast<int>(ffmpeg.rgb[worst]) << "\n";
        if (diff > item.max_allowed) {
            throw std::runtime_error(std::string(item.name) + " pixel diff " + std::to_string(diff));
        }
    }
    const ninfer::media::decode::Image plain =
        ninfer::media::decode::decode_image(read_fixture(root / "gradient.jpg"), {});
    const ninfer::media::decode::Image turned =
        ninfer::media::decode::decode_image(read_fixture(root / "orient6.jpg"), {});
    if (turned.width != plain.height || turned.height != plain.width) {
        throw std::runtime_error("EXIF orientation 6 did not swap dimensions");
    }
#else
    std::cout << "compare skipped\n";
#endif
}

} // namespace

int main() {
    try {
        test_issue_20_unaligned_jpeg();
        test_jpeg_resembling_mpegts();
        test_bmp_and_gif_pixels();
        test_netpbm_pixels();
        test_input_budgets();
        test_backend_comparison();
        std::cout << "ok\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
