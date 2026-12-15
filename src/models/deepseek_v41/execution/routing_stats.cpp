#include "models/deepseek_v41/execution/routing_stats.h"

#include <cstring>
#include <fstream>
#include <stdexcept>

namespace ninfer::models::deepseek_v41 {
namespace {

void require(bool ok, const char* message) {
    if (!ok) { throw std::invalid_argument(message); }
}

} // namespace

void RoutingStats::add(int layer, int expert, std::int64_t n) {
    require(layer >= 0 && layer < layers && expert >= 0 && expert < experts, "routing stats index");
    counts[static_cast<std::size_t>(layer) * static_cast<std::size_t>(experts) + expert] += n;
}

void RoutingStats::save(const std::string& path) const {
    require(layers > 0 && experts > 0, "routing stats are empty");
    require(counts.size() == static_cast<std::size_t>(layers) * static_cast<std::size_t>(experts),
            "routing stats width");
    std::ofstream out(path, std::ios::binary);
    require(static_cast<bool>(out), "routing stats path");
    char magic[8] = {'D', 'S', '4', '1', 'R', 'T', 'S', '1'};
    const std::uint32_t version = 1;
    const std::int32_t reserved = 0;
    out.write(magic, 8);
    out.write(reinterpret_cast<const char*>(&version), 4);
    const std::int32_t layers_i = layers;
    const std::int32_t experts_i = experts;
    const std::int32_t prompts_i = prompts;
    const std::int32_t tokens_i = tokens;
    out.write(reinterpret_cast<const char*>(&layers_i), 4);
    out.write(reinterpret_cast<const char*>(&experts_i), 4);
    out.write(reinterpret_cast<const char*>(&prompts_i), 4);
    out.write(reinterpret_cast<const char*>(&tokens_i), 4);
    out.write(reinterpret_cast<const char*>(&reserved), 4);
    out.write(reinterpret_cast<const char*>(counts.data()),
              static_cast<std::streamsize>(counts.size() * sizeof(std::int64_t)));
    require(static_cast<bool>(out), "routing stats write");
}

RoutingStats RoutingStats::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    require(static_cast<bool>(in), "routing stats missing");
    char magic[8] = {};
    in.read(magic, 8);
    require(std::memcmp(magic, "DS41RTS1", 8) == 0, "routing stats magic");
    std::uint32_t version = 0;
    std::int32_t layers_i = 0, experts_i = 0, prompts_i = 0, tokens_i = 0, reserved = 0;
    in.read(reinterpret_cast<char*>(&version), 4);
    in.read(reinterpret_cast<char*>(&layers_i), 4);
    in.read(reinterpret_cast<char*>(&experts_i), 4);
    in.read(reinterpret_cast<char*>(&prompts_i), 4);
    in.read(reinterpret_cast<char*>(&tokens_i), 4);
    in.read(reinterpret_cast<char*>(&reserved), 4);
    require(version == 1 && layers_i > 0 && experts_i > 0, "routing stats header");
    RoutingStats stats;
    stats.layers = layers_i;
    stats.experts = experts_i;
    stats.prompts = prompts_i;
    stats.tokens = tokens_i;
    stats.counts.resize(static_cast<std::size_t>(layers_i) * static_cast<std::size_t>(experts_i));
    in.read(reinterpret_cast<char*>(stats.counts.data()),
            static_cast<std::streamsize>(stats.counts.size() * sizeof(std::int64_t)));
    require(static_cast<bool>(in), "routing stats truncated");
    return stats;
}

} // namespace ninfer::models::deepseek_v41
