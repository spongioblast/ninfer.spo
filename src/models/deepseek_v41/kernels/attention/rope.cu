#include "models/deepseek_v41/kernels/attention/attention.h"

#include "core/device.h"
#include "models/deepseek_v41/kernels/attention/detail/numerics.cuh"

#include <algorithm>
#include <cmath>
#include <vector>

namespace ninfer::models::deepseek_v41::kernels {
namespace {

__global__ void rope_kernel(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ y,
                            int n, int heads, int head_dim, int rope_dim, int start_pos,
                            const int* __restrict__ positions, int group_ratio, int group_base,
                            const float* __restrict__ table, int inverse) {
    const int pairs = rope_dim >> 1;
    const int prefix = head_dim - rope_dim;
    if (x != y && prefix > 0) {
        const int prefix_total = n * heads * prefix;
        for (int job = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); job < prefix_total;
             job += static_cast<int>(blockDim.x * gridDim.x)) {
            const int col   = job % prefix;
            const int row   = job / prefix;
            const int token = row / heads;
            const int head  = row - token * heads;
            const long long elem =
                (static_cast<long long>(token) * heads + head) * head_dim + col;
            y[elem] = x[elem];
        }
    }
    const int total = n * heads * pairs;
    for (int job = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); job < total;
         job += static_cast<int>(blockDim.x * gridDim.x)) {
        const int pair = job % pairs;
        const int row  = job / pairs;
        const int token = row / heads;
        const int head  = row - token * heads;
        int pos;
        if (positions != nullptr) {
            pos = positions[token];
        } else if (group_ratio > 0) {
            pos = (group_base + token) * group_ratio;
        } else {
            pos = start_pos + token;
        }
        const long long elem =
            (static_cast<long long>(token) * heads + head) * head_dim + (head_dim - rope_dim) +
            2 * pair;
        const float x0 = detail::to_f(x[elem]);
        const float x1 = detail::to_f(x[elem + 1]);
        const float c  = table[(static_cast<long long>(pos) * pairs + pair) * 2];
        const float s  = table[(static_cast<long long>(pos) * pairs + pair) * 2 + 1];
        float y0, y1;
        detail::rope_pair(x0, x1, c, s, inverse != 0, y0, y1);
        y[elem]     = detail::to_bf(y0);
        y[elem + 1] = detail::to_bf(y1);
    }
}

} // namespace

void build_rope_table(const RopeTableSpec& spec, float* host_cos_sin) {
    const int dim   = spec.rope_dim;
    const int pairs = dim >> 1;
    std::vector<float> freq(static_cast<std::size_t>(pairs));
    for (int i = 0; i < pairs; ++i) {
        const float exponent = static_cast<float>(2 * i) / static_cast<float>(dim);
        freq[static_cast<std::size_t>(i)] = 1.0f / powf(spec.base, exponent);
    }
    if (spec.original_seq_len > 0) {
        const auto corrected = [&](double rotations) {
            return static_cast<double>(dim) *
                   std::log(static_cast<double>(spec.original_seq_len) /
                            (rotations * 2.0 * 3.14159265358979323846)) /
                   (2.0 * std::log(static_cast<double>(spec.base)));
        };
        const int low  = std::max(static_cast<int>(std::floor(corrected(spec.beta_fast))), 0);
        const int high = std::min(static_cast<int>(std::ceil(corrected(spec.beta_slow))), dim - 1);
        float span     = static_cast<float>(high - low);
        if (span < 1.0e-3f) { span = 1.0e-3f; }
        for (int i = 0; i < pairs; ++i) {
            float ramp = (static_cast<float>(i) - static_cast<float>(low)) / span;
            ramp       = std::min(1.0f, std::max(0.0f, ramp));
            const float smooth = 1.0f - ramp;
            const float f      = freq[static_cast<std::size_t>(i)];
            freq[static_cast<std::size_t>(i)] =
                (f / spec.factor) * (1.0f - smooth) + f * smooth;
        }
    }
    for (int pos = 0; pos < spec.seq_len; ++pos) {
        const float pf = static_cast<float>(pos);
        float* row     = host_cos_sin + static_cast<std::size_t>(pos) * static_cast<std::size_t>(dim);
        for (int i = 0; i < pairs; ++i) {
            const float angle = pf * freq[static_cast<std::size_t>(i)];
            row[2 * i]        = cosf(angle);
            row[2 * i + 1]    = sinf(angle);
        }
    }
}

void apply_rope(const RopeApplyArgs& args, cudaStream_t stream) {
    if (args.n <= 0 || args.heads <= 0 || args.rope_dim <= 0) { return; }
    const int pairs = args.rope_dim >> 1;
    const int total = args.n * args.heads * pairs;
    const int threads = 256;
    const int blocks  = std::max(1, std::min((total + threads - 1) / threads, 2048));
    rope_kernel<<<blocks, threads, 0, stream>>>(
        args.x, args.y, args.n, args.heads, args.head_dim, args.rope_dim, args.start_pos,
        args.positions, args.group_ratio, args.group_base, args.rope, args.inverse ? 1 : 0);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::models::deepseek_v41::kernels
