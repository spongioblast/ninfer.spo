#pragma once

#include "core/dtype.h"

#include <cstdint>

namespace ninfer {

enum class QType : std::uint16_t {
    Q4_G64_FP16         = 0,
    Q4_G32_FP16         = 10,
    Q5_G64_FP16         = 1,
    Q6_G64_FP16         = 2,
    Q8_G32_FP16         = 3,
    BF16                = 4,
    FP32                = 5,
    INT32               = 6,
    NVFP4               = 7,
    FP8_E4M3FN_ROW_BF16 = 8,
    FP8_E4M3FN          = 9,
    // E2M1 codes, element 2i in the low nibble; one UE8M0 scale per 32 K-axis elements.
    MXFP4               = 11,
    // E4M3FN codes with UE8M0 scales, per 32x32 block or per 32 K-axis elements.
    MXFP8               = 12,
    // Engram rows: K E4M3FN codes followed by K/32 UE8M0 scales, row after row.
    FP8_ENGRAM          = 13,
};

enum class QuantLayout : std::uint16_t {
    RowSplit            = 0,
    Contiguous          = 1,
    BlockScaleK16M128x4       = 2,
    RowScale                  = 3,
    ExpertBlockScaleK16M128x4 = 4,
    // [N,K] or an expert bank [E,N,K]: row-major codes, then row-major scales. A bank stores
    // each expert as one 4 KiB-aligned slab so it can move or be read in place on its own.
    BlockScaleK32RowMajor     = 5,
    // [N,K] MXFP8: row-major codes, then a row-major [N/32, K/32] scale grid.
    BlockScale32x32           = 6,
    // Device image of BlockScaleK32RowMajor for the SM120 block-scaled MMA. Never stored.
    BlockScaleK32M128x2       = 7,
    // [rows,K] FP8_ENGRAM: each row is its K codes then its K/32 scales.
    RowInterleavedK32         = 8,
};

struct Weight {
    const void* payload            = nullptr;
    std::uint64_t payload_bytes    = 0;
    std::uint64_t high_plane_bytes = 0;
    QType qtype                    = QType::Q4_G64_FP16;
    std::uint32_t group_size       = 0;
    std::int32_t shape[4]          = {1, 1, 1, 1};
    std::int32_t padded_shape[4]   = {1, 1, 1, 1};
    std::uint32_t ndim             = 0;

    const void* qdata          = nullptr;
    const void* qhigh          = nullptr;
    const void* scales         = nullptr;
    std::int32_t n             = 0;
    std::int32_t k             = 0;
    std::int32_t group         = 0;
    QuantLayout layout         = QuantLayout::RowSplit;
    DType scale_dtype          = DType::FP32;
    std::int32_t scale_ne[4]   = {1, 1, 1, 1};
    std::int64_t scale_nb[4]   = {0, 0, 0, 0};
    float weight_scale_divisor = 0.0F;
    float input_scale_divisor  = 0.0F;
    // Q4_G32_FP16 only: BF16 row multipliers of the fused A8 prefill route, derived from the
    // scales at load (ops::linear_prepare_a8_rows). Null makes the route derive them per call.
    const void* row_scales = nullptr;
};

} // namespace ninfer
