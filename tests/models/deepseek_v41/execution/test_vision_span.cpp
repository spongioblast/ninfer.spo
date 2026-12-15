#include "models/deepseek_v41/execution/forward.h"
#include "models/deepseek_v41/load/load.h"
#include "models/deepseek_v41/load/vision_state.h"

#include "core/device.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <vector>

int main() {
    const char* root = std::getenv("NINFER_DS41_TINY");
    if (root == nullptr || root[0] == '\0') {
        std::cout << "NINFER_DS41_TINY is unset\n";
        return 77;
    }
    const auto artifact = std::filesystem::path(root) / "ninfer" / "deepseek_v41.ninfer";
    if (!std::filesystem::exists(artifact)) {
        std::cout << "tiny artifact is missing\n";
        return 77;
    }
    ninfer::DeviceContext device(0);
    auto model = ninfer::models::deepseek_v41::load_model(artifact.string(), device);
    if (model.vision == nullptr || !model.vision->present) {
        std::cerr << "tiny artifact did not load vision weights\n";
        return 1;
    }
    const int dim = model.config.hidden;
    const int hc = model.config.hc;
    const int n = 4;
    const int span_n = 3;
    ninfer::DeviceBuffer hidden(static_cast<std::size_t>(n) * hc * dim * 2u);
    hidden.fill(0x11);
    std::vector<std::uint16_t> embed(static_cast<std::size_t>(dim), 0x3f80);
    ninfer::DeviceBuffer embed_dev(embed.size() * 2u);
    embed_dev.copy_from_host(embed.data(), embed.size() * 2u);
    const std::int32_t types[3] = {0, 1, 3};
    ninfer::models::deepseek_v41::ImageSpan span;
    span.offset = 0;
    span.n_tokens = span_n;
    span.embeds = embed_dev.p;
    span.embed_rows = 1;
    span.types = types;
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    ninfer::models::deepseek_v41::apply_image_spans(model, hidden.p, n, hc, dim, &span, 1, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<std::uint16_t> got(static_cast<std::size_t>(n) * hc * dim);
    CUDA_CHECK(cudaMemcpy(got.data(), hidden.p, got.size() * 2u, cudaMemcpyDeviceToHost));
    std::vector<std::uint16_t> start(static_cast<std::size_t>(dim));
    std::vector<std::uint16_t> end(static_cast<std::size_t>(dim));
    CUDA_CHECK(cudaMemcpy(start.data(), model.vision->weights.image_start, dim * 2u, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(end.data(), model.vision->weights.image_end, dim * 2u, cudaMemcpyDeviceToHost));
    auto row = [&](int token, int copy) {
        return got.data() + (static_cast<std::size_t>(token) * hc + copy) * dim;
    };
    for (int copy = 0; copy < hc; ++copy) {
        if (std::memcmp(row(0, copy), start.data(), dim * 2u) != 0 ||
            std::memcmp(row(1, copy), embed.data(), dim * 2u) != 0 ||
            std::memcmp(row(2, copy), end.data(), dim * 2u) != 0) {
            std::cerr << "image span bytes do not match the delimiter or embed\n";
            return 1;
        }
    }
    for (int k = 0; k < dim; ++k) {
        if (row(3, 0)[k] != 0x1111) {
            std::cerr << "image span wrote past its tokens\n";
            return 1;
        }
    }
    ninfer::models::deepseek_v41::SequenceState state(model, 8, stream);
    std::vector<std::int32_t> ids(4, 1);
    ninfer::models::deepseek_v41::ChunkRequest request;
    request.token_ids = ids.data();
    request.n = 4;
    request.image_spans = &span;
    request.image_span_count = 1;
    ninfer::models::deepseek_v41::forward_chunk(model, state, request, nullptr, nullptr, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaStreamDestroy(stream);
    std::cout << "vision span ok, layers " << model.vision->config.layers << "\n";
    return 0;
}
