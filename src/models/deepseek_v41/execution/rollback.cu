#include "models/deepseek_v41/execution/state.h"

#include "models/deepseek_v41/kernels/attention/attention.h"

#include "core/device.h"

#include <cuda_bf16.h>

#include <stdexcept>

namespace ninfer::models::deepseek_v41 {
namespace {

__global__ void save_ring_kernel(__nv_bfloat16* ring, int window, int head_dim, int start, int n,
                                 int undo_lo) {
    const int which = static_cast<int>(blockIdx.x);
    const int lane  = static_cast<int>(threadIdx.x);
    if (which >= n) { return; }
    const int src = (start + which) % window;
    const int dst = window + (start + which - undo_lo);
    __nv_bfloat16* from = ring + static_cast<long long>(src) * head_dim;
    __nv_bfloat16* to   = ring + static_cast<long long>(dst) * head_dim;
    for (int col = lane; col < head_dim; col += static_cast<int>(blockDim.x)) { to[col] = from[col]; }
}

__global__ void restore_ring_kernel(__nv_bfloat16* ring, int window, int head_dim, int pos, int undo_lo,
                                    int count) {
    const int which = static_cast<int>(blockIdx.x);
    const int lane  = static_cast<int>(threadIdx.x);
    if (which >= count) { return; }
    const int position = pos + which;
    const int dst      = position % window;
    const int src      = window + (position - undo_lo);
    __nv_bfloat16* from = ring + static_cast<long long>(src) * head_dim;
    __nv_bfloat16* to   = ring + static_cast<long long>(dst) * head_dim;
    for (int col = lane; col < head_dim; col += static_cast<int>(blockDim.x)) { to[col] = from[col]; }
}

} // namespace

void begin_chunk_undo(SequenceState& state, int start, int n) {
    if (start < 0 || n < 0) { throw std::invalid_argument("undo chunk is negative"); }
    state.comp_base_ = start;
    if (n > 0 && n <= kMaxVerify) {
        state.undo_armed_ = true;
        state.undo_lo_    = start;
        state.undo_hi_    = start + n;
        return;
    }
    state.undo_armed_ = false;
    state.undo_lo_    = start + n;
    state.undo_hi_    = start + n;
}

void save_ring_preimage(SequenceState& state, int layer, int start, int n, int window, int head_dim,
                        cudaStream_t stream) {
    if (!state.undo_armed_ || n <= 0 || layer < 0 || layer >= state.main_layers_) { return; }
    if (start < state.undo_lo_ || start + n > state.undo_hi_) {
        throw std::invalid_argument("ring undo is outside the recorded chunk");
    }
    if (window != state.ring_window_ || head_dim != state.ring_dim_) {
        throw std::invalid_argument("ring undo shape does not match the sequence");
    }
    auto* ring = static_cast<__nv_bfloat16*>(state.rings[static_cast<std::size_t>(layer)]);
    save_ring_kernel<<<n, 128, 0, stream>>>(ring, window, head_dim, start, n, state.undo_lo_);
    CUDA_CHECK(cudaGetLastError());
}

void capture_compressor_state(SequenceState& state, int source, int start, int n, const float* kv,
                             const float* score, const float* norm, float eps, int head_dim, int ratio,
                             cudaStream_t stream) {
    if (!state.undo_armed_ || n <= 0 || ratio <= 1) { return; }
    if (source < 0 || source >= static_cast<int>(state.snaps_.size())) { return; }
    const SequenceState::Snap& snap = state.snaps_[static_cast<std::size_t>(source)];
    if (snap.floats == 0 || kv == nullptr || score == nullptr) { return; }
    if (start != state.comp_base_ || n > kMaxVerify) {
        throw std::invalid_argument("compressor undo is outside the recorded chunk");
    }
    KvSource& live = state.sources[static_cast<std::size_t>(source)];
    const std::size_t bytes = static_cast<std::size_t>(snap.floats) * sizeof(float);
    const std::size_t half  = static_cast<std::size_t>(snap.ratio) * snap.dim * sizeof(float);
    float* slot0            = state.comp_snaps_ + snap.offset;
    CUDA_CHECK(cudaMemcpyAsync(slot0, live.kv_state, half, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(slot0 + snap.ratio * snap.dim, live.score_state, half,
                               cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(state.comp_clone_, live.kv_state, half, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(state.comp_clone_ + snap.ratio * snap.dim, live.score_state, half,
                               cudaMemcpyDeviceToDevice, stream));
    for (int i = 0; i < n; ++i) {
        kernels::CompressPoolArgs step;
        step.kv_f32 = kv + static_cast<long long>(i) * head_dim;
        step.score_f32 = score + static_cast<long long>(i) * head_dim;
        step.norm_weight = norm;
        step.eps = eps;
        step.n = 1;
        step.head_dim = head_dim;
        step.ratio = ratio;
        step.start_pos = start + i;
        step.state.kv = state.comp_clone_;
        step.state.score = state.comp_clone_ + snap.ratio * snap.dim;
        step.state.ratio = ratio;
        step.state.head_dim = head_dim;
        step.latent = static_cast<__nv_bfloat16*>(state.comp_dummy_);
        kernels::compress_pool(step, stream);
        float* dest = slot0 + static_cast<long long>(i + 1) * snap.floats;
        CUDA_CHECK(cudaMemcpyAsync(dest, state.comp_clone_, bytes, cudaMemcpyDeviceToDevice, stream));
    }
}

void rollback_to(SequenceState& state, int pos, cudaStream_t stream) {
    if (pos < 0 || pos > state.length_) {
        throw std::invalid_argument("rollback position is outside the sequence");
    }
    if (!state.undo_armed_ || pos < state.undo_lo_ || pos > state.undo_hi_) {
        throw std::invalid_argument("rollback position is outside the recorded verify chunk");
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const int count = state.undo_hi_ - pos;
    if (count > 0) {
        for (int layer = 0; layer < state.main_layers_; ++layer) {
            auto* ring = static_cast<__nv_bfloat16*>(state.rings[static_cast<std::size_t>(layer)]);
            restore_ring_kernel<<<count, 128, 0, stream>>>(ring, state.ring_window_, state.ring_dim_, pos,
                                                          state.undo_lo_, count);
            CUDA_CHECK(cudaGetLastError());
        }
    }
    const int step = pos - state.comp_base_;
    for (std::size_t i = 0; i < state.snaps_.size(); ++i) {
        const SequenceState::Snap& snap = state.snaps_[i];
        if (snap.floats == 0) { continue; }
        KvSource& live = state.sources[i];
        const float* src = state.comp_snaps_ + snap.offset + static_cast<long long>(step) * snap.floats;
        const std::size_t half = static_cast<std::size_t>(snap.ratio) * snap.dim * sizeof(float);
        CUDA_CHECK(cudaMemcpyAsync(live.kv_state, src, half, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(live.score_state, src + snap.ratio * snap.dim, half,
                                   cudaMemcpyDeviceToDevice, stream));
    }
    state.hash.rewind(pos);
    if (static_cast<int>(state.tokens.size()) > pos) {
        state.tokens.resize(static_cast<std::size_t>(pos));
    }
    if (static_cast<int>(state.image.size()) > pos) {
        state.image.resize(static_cast<std::size_t>(pos));
    }
    state.length_ = pos;
    state.undo_hi_ = pos;
}

} // namespace ninfer::models::deepseek_v41
