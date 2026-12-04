#pragma once

#include <cuda_runtime.h>

namespace ninfer {

// True when `error` means this process cannot issue more CUDA work. The set is the runtime
// codes whose headers say the process must be relaunched, plus a dead context
// (uninitialized, destroyed, no device, runtime unloading), uncorrectable ECC, and unknown.
[[nodiscard]] constexpr bool cuda_error_is_fatal(cudaError_t error) noexcept {
    switch (error) {
    case cudaErrorIllegalAddress:
    case cudaErrorLaunchFailure:
    case cudaErrorLaunchTimeout:
    case cudaErrorIllegalInstruction:
    case cudaErrorMisalignedAddress:
    case cudaErrorInvalidAddressSpace:
    case cudaErrorHardwareStackError:
    case cudaErrorInvalidPc:
    case cudaErrorAssert:
    case cudaErrorECCUncorrectable:
    case cudaErrorContained:
    case cudaErrorTensorMemoryLeak:
    case cudaErrorDeviceUninitialized:
    case cudaErrorContextIsDestroyed:
    case cudaErrorNoDevice:
    case cudaErrorCudartUnloading:
    case cudaErrorUnknown:
        return true;
    default:
        return false;
    }
}

// Whether `stream` (the stream a keep-awake burst used) sits on a dead context.
// Returns that fatal code, or cudaSuccess when later inference can continue.
// cudaErrorNotReady means the stream still has work and is not fatal.
[[nodiscard]] cudaError_t cuda_context_failure(cudaStream_t stream) noexcept;

} // namespace ninfer
