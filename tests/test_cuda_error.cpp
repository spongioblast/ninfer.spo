#include "core/cuda_error.h"

#include <iostream>

namespace {

int fail(const char* message) {
    std::cerr << message << '\n';
    return 1;
}

int expect(bool fatal, cudaError_t error, const char* name) {
    if (ninfer::cuda_error_is_fatal(error) == fatal) { return 0; }
    std::cerr << name << (fatal ? " was not fatal\n" : " was fatal\n");
    return 1;
}

} // namespace

static_assert(!ninfer::cuda_error_is_fatal(cudaSuccess));
static_assert(!ninfer::cuda_error_is_fatal(cudaErrorNotReady));
static_assert(!ninfer::cuda_error_is_fatal(cudaErrorMemoryAllocation));
static_assert(ninfer::cuda_error_is_fatal(cudaErrorIllegalAddress));
static_assert(ninfer::cuda_error_is_fatal(cudaErrorLaunchFailure));
static_assert(ninfer::cuda_error_is_fatal(cudaErrorUnknown));

int main() {
    int failures = 0;
    const cudaError_t fatal[] = {
        cudaErrorIllegalAddress,      cudaErrorLaunchFailure,      cudaErrorLaunchTimeout,
        cudaErrorIllegalInstruction,  cudaErrorMisalignedAddress,  cudaErrorInvalidAddressSpace,
        cudaErrorHardwareStackError,  cudaErrorInvalidPc,          cudaErrorAssert,
        cudaErrorECCUncorrectable,    cudaErrorContained,          cudaErrorTensorMemoryLeak,
        cudaErrorDeviceUninitialized, cudaErrorContextIsDestroyed, cudaErrorNoDevice,
        cudaErrorCudartUnloading,     cudaErrorUnknown,
    };
    for (const cudaError_t error : fatal) {
        if (!ninfer::cuda_error_is_fatal(error)) {
            std::cerr << "fatal code " << static_cast<int>(error) << " was classified recoverable\n";
            ++failures;
        }
    }
    failures += expect(false, cudaSuccess, "cudaSuccess");
    failures += expect(false, cudaErrorNotReady, "cudaErrorNotReady");
    failures += expect(false, cudaErrorMemoryAllocation, "cudaErrorMemoryAllocation");
    failures += expect(false, cudaErrorInvalidValue, "cudaErrorInvalidValue");
    failures += expect(false, cudaErrorInvalidConfiguration, "cudaErrorInvalidConfiguration");
    failures += expect(false, cudaErrorLaunchOutOfResources, "cudaErrorLaunchOutOfResources");
    failures += expect(false, cudaErrorIllegalState, "cudaErrorIllegalState");
    failures += expect(true, cudaErrorIllegalAddress, "cudaErrorIllegalAddress");
    failures += expect(true, cudaErrorDeviceUninitialized, "cudaErrorDeviceUninitialized");
    if (failures != 0) { return fail("cuda error classification table failed"); }
    return 0;
}
