#pragma once

#include "models/deepseek_v41/engram/hash.h"

#include "core/arena.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer::models::deepseek_v41 {

struct LoadedModel;

// Device scratch and caches for one sequence. Pointers are into `storage` unless noted.
struct Memory {
    std::int32_t* ids         = nullptr;
    std::uint8_t* image       = nullptr;
    std::uint8_t* live        = nullptr;
    void* h0                  = nullptr;
    void* h1                  = nullptr;
    void* x                   = nullptr;
    void* y                   = nullptr;
    void* wide                = nullptr;
    void* hidden              = nullptr;
    float* pre0               = nullptr;
    float* pre1               = nullptr;
    float* post               = nullptr;
    float* comb               = nullptr;
    void* qr                  = nullptr;
    void* q                   = nullptr;
    void* attn_out            = nullptr;
    void* wkv                 = nullptr;
    void* rows                = nullptr;
    void* latent              = nullptr;
    void* index_q             = nullptr;
    void* index_w             = nullptr;
    void* wk                  = nullptr;
    std::int32_t* topk        = nullptr;
    std::uint32_t* candidates = nullptr;
    float* logits             = nullptr;
    float* moe                = nullptr;
    std::int32_t* expert_ids  = nullptr;
    float* routes             = nullptr;
    float* fp32_a             = nullptr;
    float* fp32_b             = nullptr;
    void* mean                = nullptr;
    void* engram_packed       = nullptr;
    void* engram_bf           = nullptr;
    void* engram_kv           = nullptr;
    void* main_x              = nullptr;
    void* draft_h0            = nullptr;
    void* draft_h1            = nullptr;
    float* draft_logits       = nullptr;
    void* markov              = nullptr;
    void* markov_row          = nullptr;
    float* markov_logits      = nullptr;
    float* confidence         = nullptr;
    std::int32_t* draft_ids   = nullptr;
    void* scratch             = nullptr;
    std::size_t scratch_bytes = 0;
};

struct KvSource {
    void* compress   = nullptr;
    void* index_k    = nullptr;
    float* kv_state  = nullptr;
    float* score_state = nullptr;
    int capacity     = 0;
    int ratio        = 1;
};

// A byte range of the sequence storage, as an offset from its base.
struct CheckpointRegion {
    std::size_t offset = 0;
    std::size_t bytes  = 0;
};

// Only state that outlives a forward: main_hidden rows [length - window, length) (a draft seed
// reads no earlier row), every window ring, the written compressed and index rows, and the
// compressor states. Per-forward scratch is not kept.
struct PrefixCheckpoint {
    int length                = 0;
    int main_base             = 0;
    std::size_t storage_bytes = 0;
    std::vector<CheckpointRegion> regions;
    std::vector<std::byte> device;
    std::vector<std::int32_t> tokens;
    std::vector<std::uint8_t> image;

    [[nodiscard]] std::size_t bytes() const { return device.size(); }
};

// A verify chunk may roll back at most this many tokens. The window ring is allocated
// with this many extra slots so a rejected token can be undone without copying the cache.
inline constexpr int kMaxVerify = 8;

class SequenceState {
public:
    SequenceState(LoadedModel& model, int max_seq, cudaStream_t stream);
    SequenceState(LoadedModel& model, int max_seq, int max_batch, cudaStream_t stream);
    ~SequenceState() = default;
    SequenceState(const SequenceState&) = delete;
    SequenceState& operator=(const SequenceState&) = delete;

    [[nodiscard]] int max_seq() const { return max_seq_; }
    [[nodiscard]] int max_batch() const { return max_batch_; }
    [[nodiscard]] int length() const { return length_; }

    Memory memory;
    std::vector<void*> rings;
    std::vector<KvSource> sources;
    void* main_hidden = nullptr;
    EngramHashState hash;
    std::vector<std::int32_t> tokens;
    std::vector<std::uint8_t> image;
    PinnedHostBuffer engram_host;
    int engram_host_bytes = 0;
    int length_           = 0;

    void set_length(int n) { length_ = n; }

    // main_hidden holds a window of positions starting at main_base_: one forward's rows plus the
    // window + kMaxVerify rows before it, which is all a draft seed or a single draft reads.
    // main_rows_for_write slides the window (copying those trailing rows to the front) when a
    // forward at `start` would run past its end, and returns the row for `start`.
    [[nodiscard]] void* main_rows_for_write(int start, int n, cudaStream_t stream);
    [[nodiscard]] const void* main_rows(int start, int n) const;

private:
    struct Snap {
        int offset = 0;
        int floats = 0;
        int ratio  = 0;
        int dim    = 0;
    };

    int max_seq_      = 0;
    int max_batch_    = 0;
    int ring_window_  = 0;
    int ring_dim_     = 0;
    int index_dim_    = 0;
    std::size_t main_row_bytes_ = 0;
    int main_base_     = 0;
    int main_capacity_ = 0;
    int main_keep_     = 0;
    int main_layers_  = 0;
    int undo_lo_      = 0;
    int undo_hi_      = 0;
    int comp_base_    = 0;
    bool undo_armed_  = false;
    DeviceBuffer storage_;
    DeviceBuffer undo_;
    float* comp_snaps_ = nullptr;
    float* comp_clone_ = nullptr;
    void* comp_dummy_  = nullptr;
    std::vector<Snap> snaps_;

    friend PrefixCheckpoint capture_prefix(const SequenceState&, int, cudaStream_t);
    friend void restore_prefix(SequenceState&, const PrefixCheckpoint&, cudaStream_t);
    friend void begin_chunk_undo(SequenceState&, int, int);
    friend void save_ring_preimage(SequenceState&, int, int, int, int, int, cudaStream_t);
    friend void capture_compressor_state(SequenceState&, int, int, int, const float*, const float*,
                                        const float*, float, int, int, cudaStream_t);
    friend void rollback_to(SequenceState&, int, cudaStream_t);
};

// Marks the chunk that is about to write positions [start, start+n). A chunk of at most
// kMaxVerify tokens keeps ring preimages and compressor snapshots so rollback_to can undo it.
void begin_chunk_undo(SequenceState& state, int start, int n);

// Copies the ring slots a commit is about to overwrite into the extra ring tail.
void save_ring_preimage(SequenceState& state, int layer, int start, int n, int window, int head_dim,
                        cudaStream_t stream);

// Snapshots compressor state at `start` and after each of the n tokens. The live state is not written.
void capture_compressor_state(SequenceState& state, int source, int start, int n, const float* kv,
                             const float* score, const float* norm, float eps, int head_dim, int ratio,
                             cudaStream_t stream);

// Restores caches to the sequence as of `pos` (the next token to be written). `pos` must fall inside
// the last recorded verify chunk. Compressed and index rows are left in place; the next accepted
// token rewrites them. Does not copy the whole cache.
void rollback_to(SequenceState& state, int pos, cudaStream_t stream);

// Copies the persistent device state (see PrefixCheckpoint) and the token log. `prefix_length`
// must be the current length: the copy is the state at that moment, not a reconstructed
// earlier prefix.
[[nodiscard]] PrefixCheckpoint capture_prefix(const SequenceState& state, int prefix_length,
                                              cudaStream_t stream);
void restore_prefix(SequenceState& state, const PrefixCheckpoint& saved, cudaStream_t stream);

} // namespace ninfer::models::deepseek_v41
