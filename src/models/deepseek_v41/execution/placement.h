#pragma once

#include <string>
#include <vector>

namespace ninfer::models::deepseek_v41 {

// Higher is hotter. Length is `blocks * stride`. Backbone rows come from a DS41RTS1
// routing-stats file or from Hyperflare knapsack.safetensors
// (`knapsack.priority_order`, `knapsack.layer_weights`). MTP rows stay 0; the caller
// keeps those experts on the GPU before spending the backbone budget.
[[nodiscard]] std::vector<double> load_placement_scores(const std::string& path, int backbone_layers,
                                                        int blocks, int stride);

} // namespace ninfer::models::deepseek_v41
