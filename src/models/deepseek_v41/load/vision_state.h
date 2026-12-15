#pragma once

#include "models/deepseek_v41/vision/encode.h"

#include "core/arena.h"

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace ninfer::models::deepseek_v41 {

struct VisionState {
    bool present = false;
    vision::ModelConfig config;
    std::vector<vision::LayerWeights> layers;
    vision::EncoderWeights weights;
    std::unique_ptr<vision::Encoder> encoder;
    DeviceBuffer workspace;
    DeviceBuffer span_scratch;
    struct Cached {
        std::array<std::uint8_t, 32> hash{};
        DeviceBuffer embeds;
        int rows = 0;
    };
    std::vector<Cached> cache;
};

} // namespace ninfer::models::deepseek_v41
