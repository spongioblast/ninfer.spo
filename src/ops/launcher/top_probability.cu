// Implements: include/ninfer/ops/top_probability.h
// Match: wrapper-validated contiguous tensors and valid vocabulary rows.
// Algorithm assumptions: one independent CTA per column; the shared target_logprobs
// reduction writes exp of its log-probability. No global workspace.
#include "ops/launcher/top_probability.h"

#include "core/device.h"
#include "ops/kernel/target_logprobs.cuh"

namespace ninfer::ops::detail {

void top_probability_launch(const Tensor& logits, const Tensor& ids, std::int32_t valid_rows,
                            Tensor& output, cudaStream_t stream) {
    const auto columns = static_cast<unsigned int>(logits.ne[1]);
    target_logprobs_kernel<kTargetLogprobsBlock, true>
        <<<columns, kTargetLogprobsBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits.data), static_cast<const std::int32_t*>(ids.data),
        static_cast<float*>(output.data), valid_rows, logits.ne[0]);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
