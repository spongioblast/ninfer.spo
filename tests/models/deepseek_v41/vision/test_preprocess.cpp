#include "models/deepseek_v41/vision/preprocess.h"
#include "models/deepseek_v41/support/npy.h"

#include "media/decode/decode.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

int ordered_bf16(std::uint16_t bits) {
    return (bits & 0x8000u) ? (0x8000 - static_cast<int>(bits)) : static_cast<int>(bits);
}

void expect(bool ok, const std::string& message) {
    if (ok) { return; }
    std::cout << "FAIL " << message << "\n";
    ++g_fail;
}

void check_grid(const char* name, int width, int height, int n_llm_h, int n_llm_w, int n_vit_h,
                int n_vit_w, int tokens) {
    using ninfer::models::deepseek_v41::vision::flash_geometry;
    using ninfer::models::deepseek_v41::vision::plan_image_grid;
    const auto grid = plan_image_grid(width, height, flash_geometry());
    expect(grid.n_llm_h == n_llm_h && grid.n_llm_w == n_llm_w, std::string(name) + " llm grid");
    expect(grid.n_vit_h == n_vit_h && grid.n_vit_w == n_vit_w, std::string(name) + " vit grid");
    expect(grid.tokens == tokens && grid.canvas_h == n_vit_h * 14 && grid.canvas_w == n_vit_w * 14,
           std::string(name) + " canvas");
    expect(!grid.stretch, std::string(name) + " stretch");
}

std::filesystem::path fixture_root() {
    const char* env = std::getenv("NINFER_DS41_FIXTURES");
    if (env == nullptr || env[0] == '\0') { return {}; }
    return std::filesystem::path(env) / "vision";
}

std::vector<std::string> manifest_lines(const std::filesystem::path& root) {
    std::ifstream in(root / "manifest.txt");
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty()) { lines.push_back(line); }
    }
    return lines;
}

void check_case(const std::filesystem::path& dir) {
    using ninfer::models::deepseek_v41::vision::flash_geometry;
    using ninfer::models::deepseek_v41::vision::prepare_image;
    const auto rgb   = ninfer::test::npy::load(dir / "rgb.npy");
    const auto grid  = ninfer::test::npy::load(dir / "grid.npy");
    const auto types = ninfer::test::npy::load(dir / "types.npy");
    const auto patches = ninfer::test::npy::load(dir / "patches.npy");
    const int height = static_cast<int>(rgb.shape.at(0));
    const int width  = static_cast<int>(rgb.shape.at(1));
    const auto prepared = prepare_image(rgb.u8(), width, height, flash_geometry());
    const int* ref = grid.i32();
    expect(prepared.grid.n_llm_h == ref[0] && prepared.grid.n_llm_w == ref[1],
           dir.filename().string() + " llm");
    expect(prepared.grid.n_vit_h == ref[2] && prepared.grid.n_vit_w == ref[3],
           dir.filename().string() + " vit");
    expect(prepared.grid.canvas_h == ref[4] && prepared.grid.canvas_w == ref[5],
           dir.filename().string() + " canvas");
    expect(prepared.grid.tokens == ref[6], dir.filename().string() + " tokens");
    expect(prepared.types.size() == static_cast<std::size_t>(types.numel()),
           dir.filename().string() + " type count");
    if (prepared.types.size() == static_cast<std::size_t>(types.numel())) {
        int mismatch = 0;
        for (std::size_t i = 0; i < prepared.types.size(); ++i) {
            if (prepared.types[i] != types.i32()[i]) { ++mismatch; }
        }
        expect(mismatch == 0, dir.filename().string() + " types mismatched " + std::to_string(mismatch));
    }
    int ulp = 0;
    const auto* bits = patches.bf16_bits();
    const std::size_t n = std::min(prepared.patches.size(), static_cast<std::size_t>(patches.numel()));
    expect(prepared.patches.size() == static_cast<std::size_t>(patches.numel()),
           dir.filename().string() + " patch count");
    for (std::size_t i = 0; i < n; ++i) {
        ulp = std::max(ulp, std::abs(ordered_bf16(prepared.patches[i]) - ordered_bf16(bits[i])));
    }
    std::cout << dir.filename().string() << " patches max_ulp=" << ulp << "\n";
    expect(ulp <= 1, dir.filename().string() + " patches");
}

int rgb_delta(const std::vector<std::uint8_t>& got, const std::uint8_t* ref, std::size_t n) {
    int delta = 0;
    if (got.size() != n) { return 256; }
    for (std::size_t i = 0; i < n; ++i) {
        delta = std::max(delta, std::abs(static_cast<int>(got[i]) - static_cast<int>(ref[i])));
    }
    return delta;
}

void report_decoder(const std::filesystem::path& media) {
    const auto png_ref = ninfer::test::npy::load(media / "png_rgb.npy");
    const auto jpg_ref = ninfer::test::npy::load(media / "jpg_rgb.npy");
    auto read_file = [](const std::filesystem::path& path) {
        std::ifstream in(path, std::ios::binary);
        return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(in), {});
    };
    ninfer::media::decode::Policy policy;
    const auto png = ninfer::media::decode::decode_image(read_file(media / "sample.png"), policy);
    const auto jpg = ninfer::media::decode::decode_image(read_file(media / "sample.jpg"), policy);
    const int png_delta = rgb_delta(png.rgb, png_ref.u8(), static_cast<std::size_t>(png_ref.numel()));
    const int jpg_delta = rgb_delta(jpg.rgb, jpg_ref.u8(), static_cast<std::size_t>(jpg_ref.numel()));
    std::cout << "decoder png " << png.width << "x" << png.height << " max_abs=" << png_delta
              << "  jpeg " << jpg.width << "x" << jpg.height << " max_abs=" << jpg_delta << "\n";
}

} // namespace

int main() {
    try {
        check_grid("square", 588, 588, 14, 14, 42, 42, 212);
        check_grid("span1024", 3024, 588, 14, 72, 42, 216, 1024);
        const auto root = fixture_root();
        if (root.empty() || !std::filesystem::exists(root / "manifest.txt")) {
            std::cout << "SKIP vision fixtures\n";
            return g_fail == 0 ? 77 : 1;
        }
        for (const auto& line : manifest_lines(root)) {
            std::istringstream row(line);
            std::string kind;
            std::string name;
            row >> kind >> name;
            if (kind == "case") { check_case(root / "cases" / name); }
        }
        report_decoder(root / "media");
        std::cout << (g_fail ? "FAILED\n" : "OK\n");
        return g_fail ? 1 : 0;
    } catch (const std::exception& ex) {
        std::cout << "FAIL exception " << ex.what() << "\n";
        return 1;
    }
}
