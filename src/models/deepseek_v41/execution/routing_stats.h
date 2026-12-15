#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ninfer::models::deepseek_v41 {

// Counts of (layer, expert) routes. Saved beside an artifact as
// `deepseek_v41.routing_stats.bin`, little-endian:
//   char magic[8] = "DS41RTS1"
//   uint32 version = 1
//   int32  n_layers
//   int32  n_experts   // row stride; every layer uses this width
//   int32  n_prompts
//   int32  n_tokens
//   int32  reserved
//   int64  counts[n_layers * n_experts]
struct RoutingStats {
    int layers   = 0;
    int experts  = 0;
    int prompts  = 0;
    int tokens   = 0;
    std::vector<std::int64_t> counts;

    void add(int layer, int expert, std::int64_t n = 1);
    void save(const std::string& path) const;
    [[nodiscard]] static RoutingStats load(const std::string& path);
};

} // namespace ninfer::models::deepseek_v41
