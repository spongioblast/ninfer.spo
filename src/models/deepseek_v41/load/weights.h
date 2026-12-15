#pragma once

#include <cstdint>
#include <vector>

namespace ninfer::models::deepseek_v41 {

struct MxView {
    const std::uint8_t* codes  = nullptr;
    const std::uint8_t* scales = nullptr;
    int rows                   = 0;
    int cols                   = 0;
};

// One MXFP4 expert bank. `codes(e)` is the slab base; scales sit `scale_off` bytes later.
struct BankRef {
    const std::uint8_t* base = nullptr;
    std::uint64_t stride     = 0;
    std::uint64_t scale_off  = 0;
    int count                = 0;
    int rows                 = 0;
    int cols                 = 0;
    // `streamed` experts stay in the artifact. `file_offset` is expert 0; expert e is `stride` later.
    bool streamed              = false;
    std::uint64_t file_offset  = 0;

    [[nodiscard]] const std::uint8_t* slab(int expert) const {
        return base + static_cast<std::uint64_t>(expert) * stride;
    }
    [[nodiscard]] const std::uint8_t* codes(int expert) const { return slab(expert); }
    [[nodiscard]] const std::uint8_t* scales(int expert) const { return slab(expert) + scale_off; }
};

struct LayerWeights {
    int layer = 0;
    int ratio = 0;
    bool kv_source        = false;
    bool index_source     = false;
    bool candidate_source = false;
    bool use_candidates   = false;
    int engram            = -1;

    const void* attn_norm = nullptr;
    const void* ffn_norm  = nullptr;
    const float* sink     = nullptr;
    const void* q_norm    = nullptr;
    const void* kv_norm   = nullptr;
    MxView wq_a, wq_b, wkv, wo_a, wo_b;
    const void* gate_w          = nullptr;
    const float* gate_bias      = nullptr;
    const float* gate_bias_vl   = nullptr;
    const float* hc_attn_fn     = nullptr;
    const float* hc_attn_base   = nullptr;
    const float* hc_attn_scale  = nullptr;
    const float* hc_ffn_fn      = nullptr;
    const float* hc_ffn_base    = nullptr;
    const float* hc_ffn_scale   = nullptr;
    MxView shared_w1, shared_w2, shared_w3;
    BankRef routed_w1, routed_w2, routed_w3;

    const void* comp_norm  = nullptr;
    const void* comp_wkv   = nullptr;
    const void* comp_wgate = nullptr;
    MxView index_wq_b;
    const void* index_weights = nullptr;
    const void* index_wk      = nullptr;
    const void* index_k_norm  = nullptr;

    MxView engram_wkv;
    const void* engram_q = nullptr;
    const void* engram_k = nullptr;

    MxView main_proj;
    const void* main_norm    = nullptr;
    const void* draft_norm   = nullptr;
    const void* markov_embed = nullptr;
    const void* markov_head  = nullptr;
    const float* confidence  = nullptr;
};

struct ModelWeights {
    const void* embed      = nullptr;
    const void* head       = nullptr;
    const void* final_norm = nullptr;
    std::vector<LayerWeights> layers;
};

} // namespace ninfer::models::deepseek_v41
