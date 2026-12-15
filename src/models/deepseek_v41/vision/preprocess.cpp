#include "models/deepseek_v41/vision/preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::deepseek_v41::vision {
namespace {

constexpr int kPrecisionBits = 32 - 8 - 2;

void require(bool ok, const char* message) {
    if (!ok) { throw std::invalid_argument(message); }
}

int python_round(double value) {
    const double base = std::floor(value);
    const double frac = value - base;
    if (frac > 0.5) { return static_cast<int>(base) + 1; }
    if (frac < 0.5) { return static_cast<int>(base); }
    const auto whole = static_cast<long long>(base);
    if ((whole & 1LL) == 0) { return static_cast<int>(whole); }
    return static_cast<int>(whole + 1);
}

double bicubic(double x) {
    constexpr double a = -0.5;
    x                  = std::fabs(x);
    if (x < 1.0) { return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0; }
    if (x < 2.0) { return (((x - 5.0) * x + 8.0) * x - 4.0) * a; }
    return 0.0;
}

struct Axis {
    std::vector<int> origin;
    std::vector<int> count;
    std::vector<int> offset;
    std::vector<int> coeffs;
};

Axis resample_axis(int input, int output) {
    require(input > 0 && output > 0, "vision resize axis is empty");
    const double scale       = static_cast<double>(input) / static_cast<double>(output);
    const double filterscale = scale < 1.0 ? 1.0 : scale;
    const double support     = 2.0 * filterscale;
    const double inv         = 1.0 / filterscale;
    Axis axis;
    axis.origin.resize(static_cast<std::size_t>(output));
    axis.count.resize(static_cast<std::size_t>(output));
    axis.offset.resize(static_cast<std::size_t>(output) + 1);
    for (int xx = 0; xx < output; ++xx) {
        const double center = (static_cast<double>(xx) + 0.5) * scale;
        int xmin            = static_cast<int>(center - support + 0.5);
        if (xmin < 0) { xmin = 0; }
        int xmax = static_cast<int>(center + support + 0.5);
        if (xmax > input) { xmax = input; }
        const int taps = xmax - xmin;
        axis.origin[static_cast<std::size_t>(xx)] = xmin;
        axis.count[static_cast<std::size_t>(xx)]  = taps;
        axis.offset[static_cast<std::size_t>(xx)] = static_cast<int>(axis.coeffs.size());
        std::vector<double> weights(static_cast<std::size_t>(taps));
        double sum = 0.0;
        for (int tap = 0; tap < taps; ++tap) {
            const double w = bicubic((static_cast<double>(tap + xmin) - center + 0.5) * inv);
            weights[static_cast<std::size_t>(tap)] = w;
            sum += w;
        }
        if (sum != 0.0) {
            for (double& w : weights) { w /= sum; }
        }
        for (double w : weights) {
            const double scaled = w * static_cast<double>(1 << kPrecisionBits);
            if (w < 0.0) {
                axis.coeffs.push_back(static_cast<int>(-0.5 + scaled));
            } else {
                axis.coeffs.push_back(static_cast<int>(0.5 + scaled));
            }
        }
    }
    axis.offset[static_cast<std::size_t>(output)] = static_cast<int>(axis.coeffs.size());
    return axis;
}

int clip8(std::int32_t acc) {
    const int shifted = acc >> kPrecisionBits;
    if (shifted < 0) { return 0; }
    if (shifted > 255) { return 255; }
    return shifted;
}

std::int32_t dot8(const std::uint8_t* pixels, int stride, const int* coeffs, int taps) {
    std::int32_t acc = 1 << (kPrecisionBits - 1);
    for (int tap = 0; tap < taps; ++tap) {
        acc += static_cast<std::int32_t>(pixels[static_cast<std::size_t>(tap) * stride]) * coeffs[tap];
    }
    return acc;
}

void resize_bicubic(const std::uint8_t* src, int src_h, int src_w, std::uint8_t* dst, int dst_h,
                    int dst_w) {
    if (src_h == dst_h && src_w == dst_w) {
        std::memcpy(dst, src, static_cast<std::size_t>(src_h) * src_w * 3);
        return;
    }
    const Axis horizontal = resample_axis(src_w, dst_w);
    const Axis vertical   = resample_axis(src_h, dst_h);
    std::vector<std::uint8_t> temp(static_cast<std::size_t>(src_h) * dst_w * 3);
    for (int y = 0; y < src_h; ++y) {
        const std::uint8_t* row = src + static_cast<std::size_t>(y) * src_w * 3;
        for (int x = 0; x < dst_w; ++x) {
            const int origin = horizontal.origin[static_cast<std::size_t>(x)];
            const int taps   = horizontal.count[static_cast<std::size_t>(x)];
            const int* coeff = horizontal.coeffs.data() + horizontal.offset[static_cast<std::size_t>(x)];
            const std::uint8_t* pix = row + static_cast<std::size_t>(origin) * 3;
            std::uint8_t* out       = temp.data() + (static_cast<std::size_t>(y) * dst_w + x) * 3;
            for (int c = 0; c < 3; ++c) {
                out[c] = static_cast<std::uint8_t>(clip8(dot8(pix + c, 3, coeff, taps)));
            }
        }
    }
    for (int y = 0; y < dst_h; ++y) {
        const int origin = vertical.origin[static_cast<std::size_t>(y)];
        const int taps   = vertical.count[static_cast<std::size_t>(y)];
        const int* coeff = vertical.coeffs.data() + vertical.offset[static_cast<std::size_t>(y)];
        for (int x = 0; x < dst_w; ++x) {
            const std::uint8_t* pix =
                temp.data() + (static_cast<std::size_t>(origin) * dst_w + x) * 3;
            std::uint8_t* out = dst + (static_cast<std::size_t>(y) * dst_w + x) * 3;
            for (int c = 0; c < 3; ++c) {
                out[c] = static_cast<std::uint8_t>(
                    clip8(dot8(pix + c, static_cast<std::size_t>(dst_w) * 3, coeff, taps)));
            }
        }
    }
}

std::vector<std::uint8_t> contain(const std::uint8_t* src, int src_h, int src_w, int& dst_h,
                                  int& dst_w) {
    const double src_ratio = static_cast<double>(src_w) / static_cast<double>(src_h);
    const double dst_ratio = static_cast<double>(dst_w) / static_cast<double>(dst_h);
    int out_w              = dst_w;
    int out_h              = dst_h;
    if (src_ratio != dst_ratio) {
        if (src_ratio > dst_ratio) {
            const int fitted = python_round(static_cast<double>(src_h) / src_w * dst_w);
            if (fitted != dst_h) { out_h = fitted; }
        } else {
            const int fitted = python_round(static_cast<double>(src_w) / src_h * dst_h);
            if (fitted != dst_w) { out_w = fitted; }
        }
    }
    require(out_w > 0 && out_h > 0, "vision contain collapsed the image");
    std::vector<std::uint8_t> resized(static_cast<std::size_t>(out_h) * out_w * 3);
    resize_bicubic(src, src_h, src_w, resized.data(), out_h, out_w);
    dst_h = out_h;
    dst_w = out_w;
    return resized;
}

std::vector<std::uint8_t> pad_image(const std::uint8_t* src, int src_h, int src_w, int canvas_h,
                                    int canvas_w) {
    int fitted_h = canvas_h;
    int fitted_w = canvas_w;
    std::vector<std::uint8_t> fitted = contain(src, src_h, src_w, fitted_h, fitted_w);
    if (fitted_h == canvas_h && fitted_w == canvas_w) { return fitted; }
    std::vector<std::uint8_t> canvas(static_cast<std::size_t>(canvas_h) * canvas_w * 3, 127);
    int x = 0;
    int y = 0;
    if (fitted_w != canvas_w) {
        x = python_round((canvas_w - fitted_w) * 0.5);
    } else {
        y = python_round((canvas_h - fitted_h) * 0.5);
    }
    const int src_x = std::max(-x, 0);
    const int src_y = std::max(-y, 0);
    const int dst_x = std::max(x, 0);
    const int dst_y = std::max(y, 0);
    const int copy_w = std::min(fitted_w - src_x, canvas_w - dst_x);
    const int copy_h = std::min(fitted_h - src_y, canvas_h - dst_y);
    for (int row = 0; row < copy_h; ++row) {
        std::memcpy(canvas.data() + (static_cast<std::size_t>(dst_y + row) * canvas_w + dst_x) * 3,
                    fitted.data() + (static_cast<std::size_t>(src_y + row) * fitted_w + src_x) * 3,
                    static_cast<std::size_t>(copy_w) * 3);
    }
    return canvas;
}

int ceil_mul(double size, int patch) {
    return static_cast<int>(std::ceil(size / static_cast<double>(patch))) * patch;
}

int llm_axis(int pixels, int patch, int downsample) {
    return (pixels / patch + downsample - 1) / downsample;
}

std::pair<int, int> solve_resize(double height, double width, int patch, int downsample,
                                 int max_tokens) {
    const double ratio = height / width;
    const double max_w = std::sqrt((static_cast<double>(max_tokens) - 2.0) / ratio + 0.25) - 0.5;
    const double max_h = max_w * ratio;
    const int cell     = patch * downsample;
    if (max_w < 1.0) { return {(max_tokens - 2) / 2 * cell, cell}; }
    if (max_h < 1.0) { return {cell, (max_tokens - 3) * cell}; }
    const double beta = std::min(std::floor(max_w) * cell / width, std::floor(max_h) * cell / height);
    const int best_h  = static_cast<int>(std::floor(height * beta / patch)) * patch;
    const int best_w  = static_cast<int>(std::floor(width * beta / patch)) * patch;
    return {best_h, best_w};
}

std::uint16_t f32_to_bf16(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, 4);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<std::uint16_t>((bits >> 16) | 0x0040u);
    }
    const std::uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return static_cast<std::uint16_t>(bits >> 16);
}

} // namespace

int image_token_count(int n_llm_h, int n_llm_w) {
    require(n_llm_h > 0 && n_llm_w > 0, "vision token grid is empty");
    return n_llm_h * (n_llm_w + 1) + 2;
}

std::vector<std::int32_t> image_token_types(int n_llm_h, int n_llm_w) {
    const int n = image_token_count(n_llm_h, n_llm_w);
    std::vector<std::int32_t> types(static_cast<std::size_t>(n));
    types.front() = static_cast<std::int32_t>(TokenKind::Start);
    types.back()  = static_cast<std::int32_t>(TokenKind::End);
    int cursor    = 1;
    for (int row = 0; row < n_llm_h; ++row) {
        for (int col = 0; col < n_llm_w; ++col) {
            types[static_cast<std::size_t>(cursor++)] = static_cast<std::int32_t>(TokenKind::Image);
        }
        types[static_cast<std::size_t>(cursor++)] = static_cast<std::int32_t>(TokenKind::NewLine);
    }
    return types;
}

ImageGrid plan_image_grid(int width, int height, const GeometryConfig& config) {
    require(width > 0 && height > 0, "vision image has no pixels");
    require(config.patch > 0 && config.downsample > 0 && config.max_tokens > 2,
            "vision geometry is incomplete");
    double planned_w = width;
    double planned_h = height;
    if (config.max_wh_ratio > 0.0 && planned_w > planned_h * config.max_wh_ratio) {
        planned_w = planned_h * config.max_wh_ratio;
    }
    if (0.0 < planned_w * planned_h && planned_w * planned_h < static_cast<double>(config.min_pixels)) {
        const double ratio = std::sqrt(static_cast<double>(config.min_pixels) / (planned_w * planned_h));
        planned_w          = static_cast<double>(static_cast<int>(planned_w * ratio));
        planned_h          = static_cast<double>(static_cast<int>(planned_h * ratio));
    }
    int best_w = ceil_mul(planned_w, config.patch);
    int best_h = ceil_mul(planned_h, config.patch);
    int n_llm_h = llm_axis(best_h, config.patch, config.downsample);
    int n_llm_w = llm_axis(best_w, config.patch, config.downsample);
    if (image_token_count(n_llm_h, n_llm_w) > config.max_tokens) {
        const auto solved = solve_resize(planned_h, planned_w, config.patch, config.downsample,
                                         config.max_tokens);
        best_h            = solved.first;
        best_w            = solved.second;
        require(best_h > 0 && best_w > 0, "vision resize collapsed the image");
        n_llm_h = llm_axis(best_h, config.patch, config.downsample);
        n_llm_w = llm_axis(best_w, config.patch, config.downsample);
        require(image_token_count(n_llm_h, n_llm_w) <= config.max_tokens,
                "vision resize still exceeds the token budget");
    }
    ImageGrid grid;
    grid.n_llm_h  = n_llm_h;
    grid.n_llm_w  = n_llm_w;
    grid.canvas_h = best_h;
    grid.canvas_w = best_w;
    grid.n_vit_h  = best_h / config.patch;
    grid.n_vit_w  = best_w / config.patch;
    grid.tokens   = image_token_count(n_llm_h, n_llm_w);
    grid.stretch  = config.max_wh_ratio > 0.0 &&
                    static_cast<double>(width) >= config.max_wh_ratio * static_cast<double>(height);
    return grid;
}

PreparedImage prepare_image(const std::uint8_t* rgb, int width, int height,
                            const GeometryConfig& config) {
    require(rgb != nullptr, "vision image has no pixels");
    const ImageGrid grid = plan_image_grid(width, height, config);
    std::vector<std::uint8_t> canvas;
    if (grid.stretch) {
        canvas.resize(static_cast<std::size_t>(grid.canvas_h) * grid.canvas_w * 3);
        resize_bicubic(rgb, height, width, canvas.data(), grid.canvas_h, grid.canvas_w);
    } else {
        canvas = pad_image(rgb, height, width, grid.canvas_h, grid.canvas_w);
    }
    const int patch   = config.patch;
    const int n_h     = grid.n_vit_h;
    const int n_w     = grid.n_vit_w;
    const int pixels  = patch * patch;
    PreparedImage prepared;
    prepared.grid = grid;
    prepared.types = image_token_types(grid.n_llm_h, grid.n_llm_w);
    prepared.patches.resize(static_cast<std::size_t>(n_h) * n_w * 3 * pixels);
    for (int ih = 0; ih < n_h; ++ih) {
        for (int iw = 0; iw < n_w; ++iw) {
            std::uint16_t* patch_out =
                prepared.patches.data() +
                (static_cast<std::size_t>(ih) * n_w + iw) * 3 * pixels;
            for (int c = 0; c < 3; ++c) {
                for (int py = 0; py < patch; ++py) {
                    const int y = ih * patch + py;
                    const std::uint8_t* row =
                        canvas.data() + (static_cast<std::size_t>(y) * grid.canvas_w) * 3;
                    for (int px = 0; px < patch; ++px) {
                        const int x          = iw * patch + px;
                        const float sample   = static_cast<float>(row[x * 3 + c]);
                        const float centered = (sample / 255.0f - 0.5f) / 0.5f;
                        patch_out[(c * patch + py) * patch + px] = f32_to_bf16(centered);
                    }
                }
            }
        }
    }
    return prepared;
}

GeometryConfig flash_geometry() { return {}; }

} // namespace ninfer::models::deepseek_v41::vision
