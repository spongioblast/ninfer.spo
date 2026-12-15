#include "models/deepseek_v41/config.h"

#include "artifact/schema.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ninfer::models::deepseek_v41 {
namespace {

using Json = artifact::Json;

void fail(const std::string& message) { throw std::invalid_argument("deepseek_v41 config: " + message); }

int as_int(const Json& value, const char* name) {
    if (value.is_number_integer()) { return static_cast<int>(value.get<std::int64_t>()); }
    if (value.is_number_float()) { return static_cast<int>(value.get<double>()); }
    fail(std::string(name) + " is not a number");
    return 0;
}

float as_float(const Json& value, const char* name) {
    if (value.is_number()) { return value.get<float>(); }
    fail(std::string(name) + " is not a number");
    return 0.f;
}

const Json* pick(const Json& object, std::initializer_list<const char*> keys) {
    for (const char* key : keys) {
        if (object.contains(key) && !object.at(key).is_null()) { return &object.at(key); }
    }
    return nullptr;
}

int field_int(const Json& object, const char* name, std::initializer_list<const char*> keys) {
    const Json* value = pick(object, keys);
    if (value == nullptr) { fail(std::string("missing ") + name); }
    return as_int(*value, name);
}

float field_float(const Json& object, const char* name, std::initializer_list<const char*> keys,
                  float fallback, bool required) {
    const Json* value = pick(object, keys);
    if (value == nullptr) {
        if (required) { fail(std::string("missing ") + name); }
        return fallback;
    }
    return as_float(*value, name);
}

std::vector<int> field_ints(const Json& object, const char* name, std::initializer_list<const char*> keys) {
    const Json* value = pick(object, keys);
    if (value == nullptr || !value->is_array()) { fail(std::string("missing ") + name); }
    std::vector<int> out;
    out.reserve(value->size());
    for (const auto& item : *value) { out.push_back(as_int(item, name)); }
    return out;
}

int find_source(const std::vector<int>& sources, int layer) {
    int best = -1;
    for (int i = 0; i < static_cast<int>(sources.size()); ++i) {
        if (sources[static_cast<std::size_t>(i)] <= layer) { best = i; }
    }
    return best;
}

bool listed(const std::vector<int>& values, int layer) {
    return std::find(values.begin(), values.end(), layer) != values.end();
}

} // namespace

int Config::ratio_of(int layer) const {
    if (layer < 0 || layer >= static_cast<int>(compress_ratios.size())) { return 0; }
    return compress_ratios[static_cast<std::size_t>(layer)];
}

bool Config::is_kv_source(int layer) const { return listed(kv_sources, layer); }

bool Config::is_index_source(int layer) const { return listed(index_sources, layer); }

int Config::kv_source_index(int layer) const { return find_source(kv_sources, layer); }

int Config::index_source_index(int layer) const { return find_source(index_sources, layer); }

int Config::engram_index(int layer) const {
    for (int i = 0; i < static_cast<int>(engram_layers.size()); ++i) {
        if (engram_layers[static_cast<std::size_t>(i)] == layer) { return i; }
    }
    return -1;
}

int Config::expert_count(int layer) const { return layer < layers ? experts : mtp_experts; }

int Config::expert_topk(int layer) const { return layer < layers ? experts_per_tok : mtp_topk; }

Config config_from_metadata(const Json& metadata) {
    if (!metadata.is_object()) { fail("metadata is not an object"); }
    const Json* text_ptr = pick(metadata, {"text_config"});
    const Json& text     = text_ptr != nullptr && text_ptr->is_object() ? *text_ptr : metadata;

    Config cfg;
    cfg.vocab       = field_int(text, "vocab", {"vocab_size"});
    cfg.hidden      = field_int(text, "hidden", {"hidden_size", "dim"});
    cfg.intermediate = field_int(text, "intermediate", {"moe_intermediate_size", "moe_inter_dim"});
    cfg.layers      = field_int(text, "layers", {"num_hidden_layers", "n_layers"});
    cfg.heads       = field_int(text, "heads", {"num_attention_heads", "n_heads"});
    cfg.head_dim    = field_int(text, "head_dim", {"head_dim"});
    cfg.rope_dim    = field_int(text, "rope_dim", {"qk_rope_head_dim", "rope_head_dim"});
    cfg.q_lora      = field_int(text, "q_lora", {"q_lora_rank"});
    cfg.o_lora      = field_int(text, "o_lora", {"o_lora_rank"});
    cfg.o_groups    = field_int(text, "o_groups", {"o_groups"});
    cfg.experts     = field_int(text, "experts", {"n_routed_experts"});
    cfg.experts_per_tok = field_int(text, "experts_per_tok", {"num_experts_per_tok", "n_activated_experts"});
    cfg.gate_temp   = field_float(text, "gate_temp", {"gate_temp"}, 1.f, false);
    cfg.route_scale = field_float(text, "route_scale", {"routed_scaling_factor", "route_scale"}, 1.f, true);
    cfg.swiglu_limit = field_float(text, "swiglu_limit", {"swiglu_limit"}, 10.f, false);
    cfg.rms_eps     = field_float(text, "rms_eps", {"rms_norm_eps", "norm_eps"}, 1e-20f, true);
    cfg.window      = field_int(text, "window", {"sliding_window", "window_size"});
    cfg.compress_ratios = field_ints(text, "compress_ratios", {"compress_ratios"});
    cfg.kv_sources  = field_ints(text, "kv_sources", {"kv_source_layer_ids", "kv_source_layers"});
    cfg.index_sources = field_ints(text, "index_sources", {"index_source_layer_ids", "index_source_layers"});
    cfg.candidate_source = field_int(text, "candidate_source",
                                    {"candidate_source_layer_id", "candidate_source_layer", "candidate_source"});
    cfg.candidate_topk_blocks = field_int(text, "candidate_topk_blocks", {"candidate_topk_blocks"});
    cfg.candidate_block_size  = field_int(text, "candidate_block_size", {"candidate_block_size"});
    cfg.rope_theta = field_float(text, "rope_theta", {"rope_theta"}, 10000.f, true);
    cfg.compress_rope_theta = field_float(text, "compress_rope_theta", {"compress_rope_theta"}, 160000.f, true);
    cfg.index_heads = field_int(text, "index_heads", {"index_n_heads"});
    cfg.index_dim   = field_int(text, "index_dim", {"index_head_dim"});
    cfg.index_topk  = field_int(text, "index_topk", {"index_topk"});
    cfg.hc          = field_int(text, "hc", {"hc_mult"});
    cfg.sinkhorn_iters = field_int(text, "sinkhorn", {"hc_sinkhorn_iters"});
    cfg.hc_eps      = field_float(text, "hc_eps", {"hc_eps"}, 1e-6f, true);
    cfg.engram_layers = field_ints(text, "engram_layers", {"engram_layer_ids"});
    cfg.engram_rows   = field_ints(text, "engram_rows", {"engram_num_embeddings"});
    cfg.engram_ngram  = field_int(text, "engram_ngram", {"engram_max_ngram_size"});
    cfg.engram_heads  = field_int(text, "engram_heads", {"engram_n_heads"});
    cfg.engram_dim    = field_int(text, "engram_dim", {"engram_head_dim"});
    cfg.engram_vocab  = field_int(text, "engram_vocab", {"engram_vocab_size"});
    cfg.engram_pad_token = field_int(text, "engram_pad", {"engram_pad_token_id", "engram_pad_id"});
    cfg.mtp         = field_int(text, "mtp", {"num_nextn_predict_layers", "n_mtp_layers"});
    cfg.block_size  = field_int(text, "block", {"dspark_block_size"});
    cfg.noise_token = field_int(text, "noise", {"dspark_noise_token_id"});
    cfg.targets     = field_ints(text, "targets", {"dspark_target_layer_ids"});
    cfg.markov      = field_int(text, "markov", {"dspark_markov_rank"});
    cfg.mtp_experts = field_int(text, "mtp_experts", {"dspark_n_routed_experts"});
    cfg.mtp_topk    = field_int(text, "mtp_topk", {"dspark_num_experts_per_tok", "dspark_n_activated_experts"});
    cfg.image_token = field_int(metadata.contains("image_token_id") ? metadata : text, "image",
                               {"image_token_id"});

    const Json* rope = pick(text, {"rope_scaling"});
    if (rope != nullptr && rope->is_object()) {
        cfg.rope_factor = field_float(*rope, "factor", {"factor"}, cfg.rope_factor, false);
        cfg.beta_fast   = field_float(*rope, "beta_fast", {"beta_fast"}, cfg.beta_fast, false);
        cfg.beta_slow   = field_float(*rope, "beta_slow", {"beta_slow"}, cfg.beta_slow, false);
        cfg.original_seq_len = field_int(*rope, "original_seq", {"original_max_position_embeddings", "original_seq_len"});
    } else {
        cfg.original_seq_len = field_int(text, "original_seq", {"original_seq_len", "original_max_position_embeddings"});
        cfg.rope_factor = field_float(text, "rope_factor", {"rope_factor"}, 16.f, false);
        cfg.beta_fast   = field_float(text, "beta_fast", {"beta_fast"}, 32.f, false);
        cfg.beta_slow   = field_float(text, "beta_slow", {"beta_slow"}, 1.f, false);
    }

    if (const Json* flag = pick(text, {"norm_topk_prob"})) {
        if (flag->is_boolean()) { cfg.norm_topk = flag->get<bool>(); }
    }
    if (metadata.contains("engram_artifact") && metadata.at("engram_artifact").is_string()) {
        cfg.engram_artifact = metadata.at("engram_artifact").get<std::string>();
    }

    if (cfg.hidden % 32 || cfg.intermediate % 32 || cfg.head_dim % 32 || cfg.q_lora % 32 || cfg.o_lora % 32) {
        fail("a projection extent is not a multiple of 32");
    }
    if (cfg.o_groups <= 0 || cfg.heads * cfg.head_dim % cfg.o_groups) { fail("o_groups does not divide the heads"); }
    if (static_cast<int>(cfg.compress_ratios.size()) != cfg.layers + cfg.mtp) {
        fail("compress_ratios does not cover the backbone and the draft stages");
    }
    if (cfg.engram_layers.size() != cfg.engram_rows.size()) { fail("engram layer and row counts differ"); }
    if (cfg.hc <= 0 || cfg.block_size <= 0 || cfg.targets.empty()) { fail("hc, draft block, or targets are empty"); }
    if (cfg.experts_per_tok > cfg.experts || cfg.mtp_topk > cfg.mtp_experts) { fail("topk exceeds the expert count"); }
    if (cfg.rope_dim <= 0 || cfg.rope_dim > cfg.head_dim || cfg.rope_dim % 2) { fail("rope dim"); }
    const char* score = "sqrtsoftplus";
    if (const Json* fn = pick(text, {"scoring_func", "score_func"})) {
        if (fn->is_string() && fn->get<std::string>() != score) { fail("only sqrtsoftplus routing is implemented"); }
    }
    return cfg;
}

} // namespace ninfer::models::deepseek_v41
