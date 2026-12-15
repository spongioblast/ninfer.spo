#include "ops/linear/mx/mx_internal.h"

#include "core/device.h"
#include "ops/linear/mx/mx_mma.cuh"
#include "ops/linear/mx/mx_prefill_gemm.cuh"

namespace ninfer::ops::mx {
namespace {

LinearSpec make_spec(const std::uint8_t* q, const std::uint8_t* s, int m, int k, int n, int groups,
                     const std::uint8_t* codes, const std::uint8_t* scales, bool fp4, void* out,
                     std::int64_t ldo, OutDType dtype, void* workspace, cudaStream_t stream) {
    LinearSpec spec;
    spec.q         = q;
    spec.s         = s;
    spec.m         = m;
    spec.k         = k;
    spec.n         = n;
    spec.groups    = groups;
    spec.w_codes   = codes;
    spec.w_scales  = scales;
    spec.fp4       = fp4;
    spec.out       = out;
    spec.ldo       = ldo;
    spec.dtype     = dtype;
    spec.workspace = workspace;
    spec.stream    = stream;
    return spec;
}

void launch_linear(const LinearSpec& spec) {
    if (spec.m >= 32)
        launch_mx_mma(spec);
    else
        launch_mx_gemv(spec);
}

} // namespace

void launch_mx_mma(const LinearSpec& spec) {
    if (spec.m <= 0 || spec.n <= 0 || spec.k <= 0 || spec.groups <= 0) return;
    if (mx_prefill_covers(spec)) {
        launch_mx_prefill(spec);
        return;
    }
    const dim3 grid((spec.n + mma_detail::kBN - 1) / mma_detail::kBN,
                    (spec.m + mma_detail::kBM - 1) / mma_detail::kBM, spec.groups);
    const int bf16 = spec.dtype == OutDType::BF16 ? 1 : 0;
    if (spec.fp4) {
        mma_detail::mx_mma_kernel<true>
            <<<grid, 128, 0, spec.stream>>>(spec.q, spec.s, spec.m, spec.k, spec.n, spec.groups,
                                            spec.w_codes, spec.w_scales, spec.out, spec.ldo, bf16);
    } else {
        mma_detail::mx_mma_kernel<false>
            <<<grid, 128, 0, spec.stream>>>(spec.q, spec.s, spec.m, spec.k, spec.n, spec.groups,
                                            spec.w_codes, spec.w_scales, spec.out, spec.ldo, bf16);
    }
    CUDA_CHECK(cudaGetLastError());
}

void mxfp8_linear(const std::uint8_t* q, const std::uint8_t* s, int m, int k,
                  const std::uint8_t* w_codes, const std::uint8_t* w_scales, int n_per_group,
                  int groups, void* out, std::int64_t ldo, OutDType out_dtype, void* workspace,
                  cudaStream_t stream) {
    launch_linear(make_spec(q, s, m, k, n_per_group, groups < 1 ? 1 : groups, w_codes, w_scales,
                            false, out, ldo, out_dtype, workspace, stream));
}

void mxfp4_linear(const std::uint8_t* q, const std::uint8_t* s, int m, int k,
                  const std::uint8_t* w_codes, const std::uint8_t* w_scales, int n, void* out,
                  std::int64_t ldo, OutDType out_dtype, void* workspace, cudaStream_t stream) {
    launch_linear(make_spec(q, s, m, k, n, 1, w_codes, w_scales, true, out, ldo, out_dtype,
                            workspace, stream));
}

std::size_t mxfp8_linear_workspace(int m, int k, int n_per_group, int groups) {
    (void)m;
    (void)k;
    (void)n_per_group;
    (void)groups;
    return 0;
}

std::size_t mxfp4_linear_workspace(int m, int k, int n) {
    (void)m;
    (void)k;
    (void)n;
    return 0;
}

} // namespace ninfer::ops::mx
