#include "models/deepseek_v41/vision/encode.h"
#include "models/deepseek_v41/vision/kernels.h"
#include "models/deepseek_v41/vision/preprocess.h"
#include "models/deepseek_v41/support/npy.h"

#include "core/device.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void expect(bool ok, const std::string& message) {
    if (ok) { return; }
    std::cout << "FAIL " << message << "\n";
    ++g_fail;
}

float bf16_to_f(std::uint16_t bits) {
    const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16;
    float value;
    std::memcpy(&value, &wide, 4);
    return value;
}

struct Score {
    float max_abs = 0.f;
    double cosine = 0.0;
};

Score compare_bf16(const std::uint16_t* got, const std::uint16_t* ref, std::size_t n) {
    double dot = 0.0;
    double gg  = 0.0;
    double rr  = 0.0;
    Score score;
    for (std::size_t i = 0; i < n; ++i) {
        const float a = bf16_to_f(got[i]);
        const float b = bf16_to_f(ref[i]);
        score.max_abs = std::max(score.max_abs, std::fabs(a - b));
        dot += static_cast<double>(a) * b;
        gg += static_cast<double>(a) * a;
        rr += static_cast<double>(b) * b;
    }
    score.cosine = dot / std::sqrt(std::max(gg * rr, 1e-30));
    return score;
}

struct Dev {
    void* p = nullptr;
    std::size_t bytes = 0;
    explicit Dev(std::size_t size) : bytes(size) {
        if (bytes != 0) { CUDA_CHECK(cudaMalloc(&p, bytes)); }
    }
    ~Dev() {
        if (p != nullptr) { cudaFree(p); }
    }
    Dev(const Dev&)            = delete;
    Dev& operator=(const Dev&) = delete;
    Dev(Dev&& other) noexcept : p(other.p), bytes(other.bytes) {
        other.p     = nullptr;
        other.bytes = 0;
    }
    Dev& operator=(Dev&&) = delete;
    void upload(const void* host, std::size_t bytes) const {
        CUDA_CHECK(cudaMemcpy(p, host, bytes, cudaMemcpyHostToDevice));
    }
};

struct ModelPaths {
    std::filesystem::path dir;
    ninfer::models::deepseek_v41::vision::ModelConfig config;
};

ModelPaths parse_model(const std::string& line) {
    std::istringstream row(line);
    ModelPaths parsed;
    std::string kind;
    row >> kind >> parsed.config.layers >> parsed.config.dim >> parsed.config.heads >>
        parsed.config.inter >> parsed.config.patch >> parsed.config.downsample >> parsed.config.text_dim;
    parsed.config.rope_theta = 10000.f;
    parsed.config.rms_eps    = 1.0e-6f;
    return parsed;
}

struct Weights {
    std::vector<Dev> storage;
    std::vector<ninfer::models::deepseek_v41::vision::LayerWeights> layers;
    ninfer::models::deepseek_v41::vision::EncoderWeights view;

    const void* load(const std::filesystem::path& path) {
        const auto array = ninfer::test::npy::load(path);
        storage.emplace_back(array.bytes.size());
        storage.back().upload(array.bytes.data(), array.bytes.size());
        return storage.back().p;
    }
};

Weights load_weights(const std::filesystem::path& dir, const ninfer::models::deepseek_v41::vision::ModelConfig& config) {
    Weights weights;
    weights.view.patch          = weights.load(dir / "patch_w.npy");
    weights.view.patch_bias     = weights.load(dir / "patch_b.npy");
    weights.view.final_norm     = weights.load(dir / "final_norm.npy");
    weights.view.aligner_w1     = weights.load(dir / "aligner_w1.npy");
    weights.view.aligner_b1     = weights.load(dir / "aligner_b1.npy");
    weights.view.aligner_w2     = weights.load(dir / "aligner_w2.npy");
    weights.view.aligner_b2     = weights.load(dir / "aligner_b2.npy");
    weights.view.image_start    = weights.load(dir / "image_start.npy");
    weights.view.image_end      = weights.load(dir / "image_end.npy");
    weights.view.image_newline  = weights.load(dir / "image_newline.npy");
    weights.layers.resize(static_cast<std::size_t>(config.layers));
    for (int layer = 0; layer < config.layers; ++layer) {
        const std::string prefix = "l" + std::to_string(layer) + "_";
        auto& block = weights.layers[static_cast<std::size_t>(layer)];
        block.norm1     = weights.load(dir / (prefix + "norm1.npy"));
        block.wqkv      = weights.load(dir / (prefix + "wqkv_w.npy"));
        block.wqkv_bias = weights.load(dir / (prefix + "wqkv_b.npy"));
        block.wo        = weights.load(dir / (prefix + "wo_w.npy"));
        block.wo_bias   = weights.load(dir / (prefix + "wo_b.npy"));
        block.norm2     = weights.load(dir / (prefix + "norm2.npy"));
        block.w1        = weights.load(dir / (prefix + "w1.npy"));
        block.w2        = weights.load(dir / (prefix + "w2.npy"));
    }
    weights.view.layers   = weights.layers.data();
    weights.view.n_layers = config.layers;
    weights.view.config   = config;
    return weights;
}

void check_tensor(const std::string& name, const std::vector<std::uint16_t>& got, const std::uint16_t* ref,
                  std::size_t n, float abs_limit, double cosine_limit) {
    const Score score = compare_bf16(got.data(), ref, n);
    std::cout << name << " max_abs=" << score.max_abs << " cosine=" << score.cosine << "\n";
    expect(score.max_abs <= abs_limit && score.cosine >= cosine_limit, name);
}

void run_case(ninfer::models::deepseek_v41::vision::Encoder& encoder, const Weights& weights,
              const std::filesystem::path& dir, const std::string& embed_name, const std::string& span_name,
              const std::string& label, float abs_limit, double cosine_limit) {
    const auto patches = ninfer::test::npy::load(dir / "patches.npy");
    const auto grid    = ninfer::test::npy::load(dir / "grid.npy");
    const auto types   = ninfer::test::npy::load(dir / "types.npy");
    const auto embeds  = ninfer::test::npy::load(dir / embed_name);
    const auto span    = ninfer::test::npy::load(dir / span_name);
    const int n_vit_h  = grid.i32()[2];
    const int n_vit_w  = grid.i32()[3];
    const int rows     = grid.i32()[0] * grid.i32()[1];
    const int text     = weights.view.config.text_dim;
    expect(embeds.numel() == static_cast<std::int64_t>(rows) * text, label + " embed shape");
    Dev d_patches(patches.bytes.size());
    Dev d_out(static_cast<std::size_t>(rows) * text * 2u);
    Dev d_span(span.bytes.size());
    Dev d_scratch(static_cast<std::size_t>(types.numel()) * 4u);
    const auto bytes = ninfer::models::deepseek_v41::vision::encode_workspace_bytes(weights.view.config, n_vit_h,
                                                                                    n_vit_w);
    Dev workspace(bytes);
    d_patches.upload(patches.bytes.data(), patches.bytes.size());
    const int got_rows = encoder.encode(d_patches.p, n_vit_h, n_vit_w, d_out.p, weights.view, workspace.p,
                                        bytes, nullptr);
    expect(got_rows == rows, label + " row count");
    std::vector<std::uint16_t> host(static_cast<std::size_t>(rows) * text);
    CUDA_CHECK(cudaMemcpy(host.data(), d_out.p, host.size() * 2u, cudaMemcpyDeviceToHost));
    check_tensor(label + " embeds", host, embeds.bf16_bits(), host.size(), abs_limit, cosine_limit);
    ninfer::models::deepseek_v41::vision::write_image_span(
        d_span.p, types.i32(), static_cast<int>(types.numel()), d_out.p, rows, weights.view.image_start,
        weights.view.image_end, weights.view.image_newline, text, d_scratch.p, d_scratch.bytes, nullptr);
    std::vector<std::uint16_t> span_host(static_cast<std::size_t>(span.numel()));
    CUDA_CHECK(cudaMemcpy(span_host.data(), d_span.p, span_host.size() * 2u, cudaMemcpyDeviceToHost));
    check_tensor(label + " span", span_host, span.bf16_bits(), span_host.size(), abs_limit, cosine_limit);
    int delimiter_mismatch = 0;
    const int dim = text;
    for (int i = 0; i < static_cast<int>(types.numel()); ++i) {
        const int kind = types.i32()[i];
        if (kind == 1) { continue; }
        const std::uint16_t* ref_row = span.bf16_bits() + static_cast<std::size_t>(i) * dim;
        for (int d = 0; d < dim; ++d) {
            if (span_host[static_cast<std::size_t>(i) * dim + d] != ref_row[d]) { ++delimiter_mismatch; }
        }
    }
    expect(delimiter_mismatch == 0, label + " delimiter rows");
}

void run_perf() {
    using ninfer::models::deepseek_v41::vision::EncodeProfile;
    using ninfer::models::deepseek_v41::vision::Encoder;
    using ninfer::models::deepseek_v41::vision::EncoderWeights;
    using ninfer::models::deepseek_v41::vision::GemmTiming;
    using ninfer::models::deepseek_v41::vision::LayerWeights;
    using ninfer::models::deepseek_v41::vision::ModelConfig;
    using ninfer::models::deepseek_v41::vision::encode_workspace_bytes;
    using ninfer::models::deepseek_v41::vision::gpu::fill_unit;
    ModelConfig config;
    config.layers = 32;
    const int n_h = 42;
    const int n_w = 216;
    const int tokens = n_h * n_w;
    const int patch_k = 3 * config.patch * config.patch;
    auto bytes_of = [](int rows, int cols) {
        return static_cast<std::size_t>(rows) * cols * 2u;
    };
    std::vector<Dev> storage;
    auto alloc = [&](int rows, int cols, unsigned seed) {
        storage.emplace_back(bytes_of(rows, cols));
        fill_unit(storage.back().p, static_cast<std::size_t>(rows) * cols, seed, nullptr);
        return storage.back().p;
    };
    EncoderWeights weights;
    weights.config = config;
    weights.patch = alloc(config.dim, patch_k, 1);
    weights.patch_bias = alloc(1, config.dim, 2);
    weights.final_norm = alloc(1, config.dim, 3);
    weights.aligner_w1 = alloc(config.text_dim, config.dim * 9, 4);
    weights.aligner_b1 = alloc(1, config.text_dim, 5);
    weights.aligner_w2 = alloc(config.text_dim, config.text_dim, 6);
    weights.aligner_b2 = alloc(1, config.text_dim, 7);
    weights.image_start = alloc(1, config.text_dim, 8);
    weights.image_end = alloc(1, config.text_dim, 9);
    weights.image_newline = alloc(1, config.text_dim, 10);
    std::vector<LayerWeights> layers(static_cast<std::size_t>(config.layers));
    for (int layer = 0; layer < config.layers; ++layer) {
        const unsigned seed = 100u + static_cast<unsigned>(layer) * 10u;
        layers[static_cast<std::size_t>(layer)].norm1 = alloc(1, config.dim, seed);
        layers[static_cast<std::size_t>(layer)].wqkv = alloc(config.dim * 3, config.dim, seed + 1);
        layers[static_cast<std::size_t>(layer)].wqkv_bias = alloc(1, config.dim * 3, seed + 2);
        layers[static_cast<std::size_t>(layer)].wo = alloc(config.dim, config.dim, seed + 3);
        layers[static_cast<std::size_t>(layer)].wo_bias = alloc(1, config.dim, seed + 4);
        layers[static_cast<std::size_t>(layer)].norm2 = alloc(1, config.dim, seed + 5);
        layers[static_cast<std::size_t>(layer)].w1 = alloc(config.inter * 2, config.dim, seed + 6);
        layers[static_cast<std::size_t>(layer)].w2 = alloc(config.dim, config.inter, seed + 7);
    }
    weights.layers = layers.data();
    weights.n_layers = config.layers;
    Dev patches(bytes_of(tokens, patch_k));
    fill_unit(patches.p, static_cast<std::size_t>(tokens) * patch_k, 99, nullptr);
    const int rows = 14 * 72;
    Dev out(bytes_of(rows, config.text_dim));
    const auto workspace_bytes = encode_workspace_bytes(config, n_h, n_w);
    Dev workspace(workspace_bytes);
    Encoder encoder;
    encoder.encode(patches.p, n_h, n_w, out.p, weights, workspace.p, workspace_bytes, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t start = nullptr;
    cudaEvent_t stop  = nullptr;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    float best = 1.0e9f;
    for (int run = 0; run < 3; ++run) {
        CUDA_CHECK(cudaEventRecord(start));
        encoder.encode(patches.p, n_h, n_w, out.p, weights, workspace.p, workspace_bytes, nullptr);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        best = std::min(best, ms);
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    std::cout << "perf 1024-token image (vit " << n_h << "x" << n_w << ", 32 layers) " << best
              << " ms\n";
    EncodeProfile profile;
    encoder.encode(patches.p, n_h, n_w, out.p, weights, workspace.p, workspace_bytes, nullptr,
                   &profile);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::cout << "  attention " << profile.attention_ms << " ms\n";
    std::cout << "  gemm " << profile.gemm_ms << " ms\n";
    std::cout << "  other " << profile.other_ms << " ms\n";
    for (int i = 0; i < profile.gemm_count; ++i) {
        const GemmTiming& shape = profile.gemm[i];
        const double flops = 2.0 * static_cast<double>(shape.rows) * shape.cols * shape.k * shape.calls;
        const double tflops = shape.milliseconds > 0.f ? flops / (static_cast<double>(shape.milliseconds) * 1.0e9)
                                                       : 0.0;
        std::cout << "  " << shape.name << " " << shape.rows << "x" << shape.cols << "x" << shape.k
                  << " x" << shape.calls << " " << shape.milliseconds << " ms " << tflops
                  << " TFLOP/s\n";
    }
}

} // namespace

int main() {
    try {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0) {
            std::cout << "SKIP no CUDA device\n";
            return 77;
        }
        const char* env = std::getenv("NINFER_DS41_FIXTURES");
        const bool have = env != nullptr && env[0] != '\0' &&
                          std::filesystem::exists(std::filesystem::path(env) / "vision" / "manifest.txt");
        if (have) {
            const auto root = std::filesystem::path(env) / "vision";
            std::ifstream manifest(root / "manifest.txt");
            std::vector<std::string> lines;
            std::string line;
            while (std::getline(manifest, line)) {
                if (!line.empty()) { lines.push_back(line); }
            }
            ninfer::models::deepseek_v41::vision::Encoder encoder;
            std::vector<ModelPaths> models;
            for (const auto& row : lines) {
                if (row.rfind("tiny ", 0) == 0 || row.rfind("real ", 0) == 0) {
                    auto parsed = parse_model(row);
                    parsed.dir  = root / row.substr(0, row.find(' '));
                    models.push_back(std::move(parsed));
                }
            }
            for (const auto& model : models) {
                Weights weights = load_weights(model.dir, model.config);
                const bool real = model.dir.filename() == "real";
                const float abs_limit = real ? 0.15f : 0.05f;
                const double cosine_limit = real ? 0.99 : 0.9999;
                for (const auto& row : lines) {
                    std::istringstream fields(row);
                    std::string kind;
                    std::string name;
                    fields >> kind >> name;
                    const bool wanted = (!real && kind == "case") || (real && kind == "realcase");
                    if (!wanted) { continue; }
                    const auto dir = root / "cases" / name;
                    if (real) {
                        run_case(encoder, weights, dir, "real_embeds.npy", "real_span.npy", "real " + name,
                                 abs_limit, cosine_limit);
                    } else {
                        run_case(encoder, weights, dir, "embeds.npy", "span.npy", "tiny " + name, abs_limit,
                                 cosine_limit);
                    }
                }
            }
        } else {
            std::cout << "SKIP vision fixtures\n";
        }
        run_perf();
        if (!have) { return 77; }
        std::cout << (g_fail ? "FAILED\n" : "OK\n");
        return g_fail ? 1 : 0;
    } catch (const std::exception& ex) {
        std::cout << "FAIL exception " << ex.what() << "\n";
        return 1;
    }
}
