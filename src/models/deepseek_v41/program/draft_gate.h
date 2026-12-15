#pragma once

// Host-side DSpark draft cuts. Kept out of program.h so engine tests can call them
// without pulling CUDA headers.

#include <algorithm>
#include <cstdint>
#include <functional>
#include <vector>

namespace ninfer::models::deepseek_v41 {

// Tokens the draft head would have proposed after `token`. A test installs one of these so
// acceptance, rollback, and the confidence gate can be checked on weights whose real draft
// never matches. An empty function leaves the real draft() call in place.
struct DraftScriptSample {
    std::vector<std::int32_t> continuation;
    std::vector<float> confidence;
};

void set_draft_script(std::function<DraftScriptSample(std::int32_t token)> script);

// First index whose confidence is below `threshold`. Zero disables the cut.
[[nodiscard]] inline int confidence_draft_limit(const float* confidence, int count,
                                                float threshold) noexcept {
    if (threshold <= 0.0F || confidence == nullptr || count <= 0) { return count < 0 ? 0 : count; }
    int kept = 0;
    while (kept < count && confidence[kept] >= threshold) { ++kept; }
    return kept;
}

// Largest draft count whose verify (width = drafts + 1) does not pull more cold experts than
// one decode token. `expected` is HybridExperts::expected_cold_experts.
template <class Expected>
[[nodiscard]] int cold_expert_draft_limit(Expected&& expected, int drafts) {
    if (drafts <= 0) { return 0; }
    const float single = expected(1);
    for (int kept = drafts; kept > 0; --kept) {
        if (expected(kept + 1) <= single + 1.0e-3F) { return kept; }
    }
    return 0;
}

// Per-depth correction of the draft head's confidence: tokens accepted at a depth over the
// confidence summed there, counted only when every earlier draft was accepted. `kPrior`
// pseudo-rounds at ratio one keep the raw value until real rounds outweigh them.
struct DraftCalibration {
    static constexpr int kDepths = 16;
    static constexpr float kPrior = 8.0F;
    float confidence[kDepths] = {};
    float accepted[kDepths]   = {};

    [[nodiscard]] float scale(int depth) const noexcept {
        if (depth < 0 || depth >= kDepths) { return 1.0F; }
        return (accepted[depth] + kPrior) / (confidence[depth] + kPrior);
    }

    // `used` drafts were verified and the first `agreed` of them were accepted.
    void observe(const float* raw, int used, int agreed) noexcept {
        const int tested = std::min({used, agreed + 1, kDepths});
        for (int depth = 0; depth < tested; ++depth) {
            confidence[depth] += std::clamp(raw[depth], 0.0F, 1.0F);
            accepted[depth] += depth < agreed ? 1.0F : 0.0F;
        }
    }
};

inline constexpr float kDefaultDraftConfidence = 0.5F;

} // namespace ninfer::models::deepseek_v41
