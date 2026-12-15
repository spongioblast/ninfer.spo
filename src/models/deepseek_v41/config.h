#pragma once

#include "artifact/schema.h"

#include <cstdint>
#include <string>
#include <vector>

namespace ninfer::models::deepseek_v41 {

// Shapes and flags copied from artifact metadata. Nothing here is a released-model constant:
// a tiny checkpoint and the real checkpoint both load through this struct.
struct Config {
    int vocab            = 0;
    int hidden           = 0;
    int intermediate     = 0;
    int layers           = 0;
    int heads            = 0;
    int head_dim         = 0;
    int rope_dim         = 0;
    int q_lora           = 0;
    int o_lora           = 0;
    int o_groups         = 0;
    int experts          = 0;
    int experts_per_tok  = 0;
    float gate_temp      = 1.f;
    float route_scale    = 1.f;
    float swiglu_limit   = 10.f;
    bool norm_topk       = true;
    float rms_eps        = 1e-20f;
    int window           = 0;
    std::vector<int> compress_ratios;
    std::vector<int> kv_sources;
    std::vector<int> index_sources;
    int candidate_source       = -1;
    int candidate_topk_blocks  = 0;
    int candidate_block_size   = 0;
    float rope_theta           = 10000.f;
    float compress_rope_theta  = 160000.f;
    int original_seq_len       = 0;
    float rope_factor          = 16.f;
    float beta_fast            = 32.f;
    float beta_slow            = 1.f;
    int index_heads            = 0;
    int index_dim              = 0;
    int index_topk             = 0;
    int hc                     = 4;
    int sinkhorn_iters         = 20;
    float hc_eps               = 1e-6f;
    std::vector<int> engram_layers;
    std::vector<int> engram_rows;
    int engram_ngram           = 0;
    int engram_heads           = 0;
    int engram_dim             = 0;
    int engram_vocab           = 0;
    int engram_pad_token       = 0;
    int mtp                    = 0;
    int block_size             = 0;
    int noise_token            = 0;
    std::vector<int> targets;
    int markov                 = 0;
    int mtp_experts            = 0;
    int mtp_topk               = 0;
    int image_token            = 0;
    std::string engram_artifact;

    [[nodiscard]] int engram_cols() const { return (engram_ngram - 1) * engram_heads; }
    [[nodiscard]] int mix_rows() const { return (2 + hc) * hc; }
    [[nodiscard]] int grouped_dim() const { return heads * head_dim / o_groups; }
    [[nodiscard]] int blocks() const { return layers + mtp; }
    [[nodiscard]] int ratio_of(int layer) const;
    [[nodiscard]] bool is_kv_source(int layer) const;
    [[nodiscard]] bool is_index_source(int layer) const;
    // Latest source at or before `layer`, or -1.
    [[nodiscard]] int kv_source_index(int layer) const;
    [[nodiscard]] int index_source_index(int layer) const;
    [[nodiscard]] int engram_index(int layer) const;
    [[nodiscard]] int expert_count(int layer) const;
    [[nodiscard]] int expert_topk(int layer) const;
    [[nodiscard]] bool yarn_rope(int layer) const { return ratio_of(layer) > 0; }
};

[[nodiscard]] Config config_from_metadata(const artifact::Json& metadata);

} // namespace ninfer::models::deepseek_v41
