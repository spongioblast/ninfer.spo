#pragma once

#include "core/tensor.h"

#include <cstdint>

#include <cuda_runtime.h> // cudaStream_t

namespace ninfer::ops {

/**
 * Op: Top-token probability
 *
 * Math / indexing:
 *   Let l[r,c] be the exact real value represented by logits[r,c]. For every column c,
 *
 *     ideal[c] = exp(l[ids[c],c] - log(sum_{r=0..valid_rows-1} exp(l[r,c]))).
 *
 *   ideal[c] is the softmax probability of row ids[c], equal to exp of the target_logprobs
 *   value at the same inputs.
 *
 * Logical shapes:
 *   logits is [physical_rows,C], ids is [C], and output is [C], with C>0 and
 *   1<=valid_rows<=physical_rows. Values in ids are in [0,valid_rows). Physical rows
 *   [valid_rows,physical_rows) do not participate in either the denominator or the lookup.
 *
 * Supported domain:
 *   logits is contiguous finite BF16, ids is contiguous I32, and output is contiguous FP32.
 *   Storage has its dtype's natural alignment.
 *
 * Numeric:
 *   output is the FP32 numerical approximation of ideal, stored as exp of the FP32
 *   target_logprobs result for that column. A probability below the FP32 normal range
 *   underflows to 0. Reduction association and private accumulator precision are
 *   implementation choices; the independent oracle evaluates the full formula in FP64 from
 *   the represented BF16 inputs.
 *
 * Effects:
 *   Writes every output element and preserves both inputs. Output must not overlap logits
 *   or ids.
 *
 * Workspace:
 *   None.
 *
 * Execution:
 *   Enqueues work on stream and owns no persistent state.
 */
void top_probability(const Tensor& logits, const Tensor& ids, std::int32_t valid_rows,
                     Tensor& output, cudaStream_t stream);

} // namespace ninfer::ops
