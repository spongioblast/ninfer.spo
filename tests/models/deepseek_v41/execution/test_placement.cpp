#include "models/deepseek_v41/execution/placement.h"
#include "models/deepseek_v41/execution/routing_stats.h"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

void write_bytes(std::ofstream& out, const void* data, std::size_t bytes) {
    out.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
}

} // namespace

int main() {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "ninfer-ds41-placement";
    std::filesystem::create_directories(dir);

    ninfer::models::deepseek_v41::RoutingStats stats;
    stats.layers = 2;
    stats.experts = 4;
    stats.prompts = 1;
    stats.tokens = 3;
    stats.counts = {1, 9, 3, 0, 4, 4, 8, 2};
    const auto bin = (dir / "routing_stats.bin").string();
    stats.save(bin);
    const std::vector<double> from_bin =
        ninfer::models::deepseek_v41::load_placement_scores(bin, 2, 3, 4);
    if (from_bin.size() != 12 || from_bin[1] != 9.0 || from_bin[6] != 8.0 || from_bin[8] != 0.0) {
        std::cerr << "DS41RTS1 placement scores are wrong\n";
        return 1;
    }

    const std::int64_t order[8] = {3, 1, 0, 2, 0, 1, 2, 3};
    const float weights[2] = {2.f, 1.f};
    std::string payload(reinterpret_cast<const char*>(order), sizeof(order));
    const std::size_t weight_at = payload.size();
    payload.append(reinterpret_cast<const char*>(weights), sizeof(weights));
    const std::string header =
        std::string("{\"knapsack.priority_order\":{\"dtype\":\"I64\",\"shape\":[2,4],\"data_offsets\":[0,") +
        std::to_string(weight_at) +
        "]},\"knapsack.layer_weights\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[" +
        std::to_string(weight_at) + "," + std::to_string(payload.size()) + "]}}";
    const auto safe = dir / "knapsack.safetensors";
    std::ofstream out(safe, std::ios::binary);
    const std::uint64_t header_bytes = header.size();
    write_bytes(out, &header_bytes, 8);
    write_bytes(out, header.data(), header.size());
    write_bytes(out, payload.data(), payload.size());
    out.close();
    const std::vector<double> scores =
        ninfer::models::deepseek_v41::load_placement_scores(safe.string(), 2, 3, 4);
    const double expect[8] = {4, 6, 2, 8, 4, 3, 2, 1};
    for (int i = 0; i < 8; ++i) {
        if (scores[static_cast<std::size_t>(i)] != expect[i]) {
            std::cerr << "knapsack score " << i << " is " << scores[static_cast<std::size_t>(i)] << "\n";
            return 1;
        }
    }
    if (scores[8] != 0.0 || scores[11] != 0.0) {
        std::cerr << "mtp placement rows were filled\n";
        return 1;
    }
    std::cout << "placement ok\n";
    return 0;
}
