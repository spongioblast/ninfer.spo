#include "core/cuda_error.h"

namespace ninfer {

cudaError_t cuda_context_failure(cudaStream_t stream) noexcept {
    // CUDA_CHECK and the Gemma program check throw std::runtime_error and do not attach a
    // cudaError_t. A sticky context error is returned by every later runtime call on that
    // context, so a query of the burst stream sees it. cudaGetLastError alone can miss it:
    // the throwing call already observed the status, and the per-thread slot may be empty
    // or hold an older non-sticky code. cudaErrorNotReady is a live stream, not a failure.
    const cudaError_t queried = stream != nullptr ? cudaStreamQuery(stream) : cudaSuccess;
    if (cuda_error_is_fatal(queried)) { return queried; }

    const cudaError_t last = cudaPeekAtLastError();
    if (cuda_error_is_fatal(last)) { return last; }

    // Drop a non-sticky code left in the per-thread slot so the next inference is not
    // charged for the burst. A sticky code would already have been returned above, and
    // clearing the slot would not make the next runtime call succeed.
    if (last != cudaSuccess || (queried != cudaSuccess && queried != cudaErrorNotReady)) {
        (void)cudaGetLastError();
    }
    return cudaSuccess;
}

} // namespace ninfer
