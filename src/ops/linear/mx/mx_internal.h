#pragma once

#include "ops/linear/mx/mx_ops.h"

namespace ninfer::ops::mx {

struct LinearSpec {
    const std::uint8_t* q        = nullptr;
    const std::uint8_t* s        = nullptr;
    int m                        = 0;
    int k                        = 0;
    int n                        = 0;
    int groups                   = 1;
    const std::uint8_t* w_codes  = nullptr;
    const std::uint8_t* w_scales = nullptr;
    bool fp4                     = false;
    void* out                    = nullptr;
    std::int64_t ldo             = 0;
    OutDType dtype               = OutDType::BF16;
    cudaStream_t stream          = nullptr;
    void* workspace              = nullptr;
};

void launch_mx_gemv(const LinearSpec& spec);
void launch_mx_mma(const LinearSpec& spec);

} // namespace ninfer::ops::mx
