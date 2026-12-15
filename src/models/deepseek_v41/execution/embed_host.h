#pragma once

#include "models/deepseek_v41/load/load.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::models::deepseek_v41 {

// Host gather when embed.weight lives in pinned RAM; otherwise the device embed kernel.
void place_token_embed(LoadedModel& model, const std::int32_t* host_ids, const std::int32_t* device_ids,
                       void* out, int n, int copies, cudaStream_t stream);

} // namespace ninfer::models::deepseek_v41
