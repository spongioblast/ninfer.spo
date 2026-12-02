#pragma once

// ninfer::ops::detail - private launch prototype for top_probability.

#include "core/tensor.h"

#include <cstdint>

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

void top_probability_launch(const Tensor& logits, const Tensor& ids, std::int32_t valid_rows,
                            Tensor& output, cudaStream_t stream);

} // namespace ninfer::ops::detail
