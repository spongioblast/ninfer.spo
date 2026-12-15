#include "models/deepseek_v41/frontend/frontend.h"

#include "models/deepseek_v41/frontend/tokens.h"
#include "models/deepseek_v41/frontend/tool_grammar.h"
#include "ninfer/types/engine.h"
#include "text/grammar.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <memory>
#include <stdexcept>
#include <utility>

namespace ninfer::models::deepseek_v41 {
namespace {

using Json = nlohmann::json;

float read_float(const Json& root, const char* key, float fallback) {
    if (!root.contains(key) || root.at(key).is_null()) { return fallback; }
    if (!root.at(key).is_number()) {
        throw std::invalid_argument(std::string(key) + " must be a number in generation_config.json");
    }
    return root.at(key).get<float>();
}

std::vector<TokenId> read_eos(const Json& root, TokenId fallback) {
    if (!root.contains("eos_token_id") || root.at("eos_token_id").is_null()) { return {fallback}; }
    const Json& eos = root.at("eos_token_id");
    std::vector<TokenId> ids;
    if (eos.is_number_integer()) {
        ids.push_back(eos.get<TokenId>());
    } else if (eos.is_array()) {
        if (eos.empty()) {
            throw std::invalid_argument("eos_token_id must not be empty in generation_config.json");
        }
        for (const Json& item : eos) {
            if (!item.is_number_integer()) {
                throw std::invalid_argument("eos_token_id must be an integer or array");
            }
            ids.push_back(item.get<TokenId>());
        }
    } else {
        throw std::invalid_argument("eos_token_id must be an integer or array");
    }
    return ids;
}

int read_int(const Json& object, const char* key, int fallback) {
    if (!object.contains(key) || object.at(key).is_null()) { return fallback; }
    if (!object.at(key).is_number_integer()) {
        throw std::invalid_argument(std::string(key) + " must be an integer in config.json");
    }
    return object.at(key).get<int>();
}

double read_ratio(const Json& object, const char* key, double fallback) {
    if (!object.contains(key) || object.at(key).is_null()) { return fallback; }
    if (!object.at(key).is_number()) {
        throw std::invalid_argument(std::string(key) + " must be a number in config.json");
    }
    return object.at(key).get<double>();
}

void read_vision(const Json& root, vision::GeometryConfig& geometry, bool& enabled) {
    geometry = vision::flash_geometry();
    std::optional<int> layers;
    if (root.contains("vision_config") && root.at("vision_config").is_object()) {
        const Json& vision = root.at("vision_config");
        geometry.patch       = read_int(vision, "patch_size", geometry.patch);
        geometry.downsample  = read_int(vision, "downsample_ratio", geometry.downsample);
        geometry.max_tokens  = read_int(vision, "max_image_tokens", geometry.max_tokens);
        geometry.min_pixels  = read_int(vision, "min_pixels", geometry.min_pixels);
        geometry.max_wh_ratio = read_ratio(vision, "max_wh_ratio", geometry.max_wh_ratio);
        if (vision.contains("num_hidden_layers") && !vision.at("num_hidden_layers").is_null()) {
            layers = read_int(vision, "num_hidden_layers", 0);
        }
    }
    geometry.patch        = read_int(root, "vision_patch_size", geometry.patch);
    geometry.downsample   = read_int(root, "vision_downsample_ratio", geometry.downsample);
    geometry.max_tokens   = read_int(root, "vision_max_n_token", geometry.max_tokens);
    geometry.min_pixels   = read_int(root, "vision_min_pixels", geometry.min_pixels);
    geometry.max_wh_ratio = read_ratio(root, "vision_max_wh_ratio", geometry.max_wh_ratio);
    if (root.contains("vision_n_layers") && !root.at("vision_n_layers").is_null()) {
        layers = read_int(root, "vision_n_layers", 0);
    }
    enabled = !layers.has_value() || *layers > 0;
    if (!enabled) { return; }
    if (geometry.patch <= 0 || geometry.downsample <= 0 || geometry.max_tokens <= 2 ||
        geometry.min_pixels < 0) {
        throw std::invalid_argument("vision geometry is incomplete");
    }
}

void expect_id(const Json& root, const char* key, TokenId id) {
    if (!root.contains(key) || root.at(key).is_null()) { return; }
    if (!root.at(key).is_number_integer() || root.at(key).get<TokenId>() != id) {
        throw std::invalid_argument(std::string(key) + " does not match the tokenizer");
    }
}

std::optional<std::uint32_t> frontier_at(const Tokenizer& tokenizer, std::string_view text,
                                         std::size_t byte, const std::vector<TokenId>& full) {
    if (byte > text.size()) { return std::nullopt; }
    const auto prefix = tokenizer.encode(text.substr(0, byte));
    if (prefix.size() > full.size()) { return std::nullopt; }
    if (!std::equal(prefix.begin(), prefix.end(), full.begin())) { return std::nullopt; }
    return static_cast<std::uint32_t>(prefix.size());
}

} // namespace

struct Frontend::Impl {
    explicit Impl(std::size_t media_cache_bytes) : images(media_cache_bytes) {}

    std::shared_ptr<Tokenizer> tokenizer;
    MarkerIds markers;
    ModelSamplingDefaults sampling;
    StopPolicy stops;
    std::uint32_t max_context = 0;
    vision::GeometryConfig geometry = vision::flash_geometry();
    bool vision_enabled = true;
    mutable ImageCache images;
    mutable std::unique_ptr<text::GrammarCompiler> grammars;
};

Frontend::Frontend(FrontendResources resources)
    : impl_(std::make_unique<Impl>(kDefaultMediaCacheBytes)) {
    if (resources.tokenizer_json.empty()) {
        throw std::invalid_argument("deepseek tokenizer json is empty");
    }
    impl_->tokenizer = std::make_shared<Tokenizer>(resources.tokenizer_json);
    impl_->markers   = MarkerIds::resolve(*impl_->tokenizer);
    SamplingPreset preset;
    preset.temperature = 1.0F;
    preset.top_p       = 1.0F;
    preset.top_k       = 0;
    std::vector<TokenId> eos{impl_->markers.eos};
    if (!resources.generation_config_json.empty()) {
        const Json root = Json::parse(resources.generation_config_json);
        if (!root.is_object()) {
            throw std::invalid_argument("generation_config.json must be an object");
        }
        preset.temperature = read_float(root, "temperature", preset.temperature);
        preset.top_p       = read_float(root, "top_p", preset.top_p);
        if (root.contains("top_k") && !root.at("top_k").is_null()) {
            if (!root.at("top_k").is_number_integer()) {
                throw std::invalid_argument("top_k must be an integer in generation_config.json");
            }
            preset.top_k = root.at("top_k").get<std::int32_t>();
        }
        eos = read_eos(root, impl_->markers.eos);
    }
    impl_->sampling.thinking     = preset;
    impl_->sampling.non_thinking = preset;
    impl_->stops.token_ids       = std::move(eos);
    impl_->max_context           = resources.max_context;
    if (!resources.config_json.empty()) {
        const Json root = Json::parse(resources.config_json);
        if (!root.is_object()) { throw std::invalid_argument("config.json must be an object"); }
        expect_id(root, "bos_token_id", impl_->markers.bos);
        expect_id(root, "eos_token_id", impl_->markers.eos);
        expect_id(root, "pad_token_id", impl_->markers.pad);
        expect_id(root, "image_token_id", impl_->markers.image);
        read_vision(root, impl_->geometry, impl_->vision_enabled);
        if (impl_->max_context == 0 && root.contains("model_max_length") &&
            root.at("model_max_length").is_number_integer()) {
            impl_->max_context = root.at("model_max_length").get<std::uint32_t>();
        }
    }
    if (impl_->max_context == 0) { impl_->max_context = 1'048'576; }
}

Frontend::Frontend(Frontend&&) noexcept            = default;
Frontend& Frontend::operator=(Frontend&&) noexcept = default;
Frontend::~Frontend()                              = default;

PreparedPrompt Frontend::prepare(PromptInput input, const PreparationControl& control) const {
    if (control.cancellation.requested()) {
        throw RequestError(RequestErrorKind::Cancelled, "prompt preparation was cancelled");
    }
    const auto started = std::chrono::steady_clock::now();
    RenderedPrompt rendered = render_prompt(input);
    const auto rendered_at  = std::chrono::steady_clock::now();
    auto tokens             = impl_->tokenizer->encode(rendered.text);
    const auto encoded_at   = std::chrono::steady_clock::now();
    auto media              = take_image_media(input.messages);
    if (media.size() != rendered.images.size()) {
        throw RequestError(RequestErrorKind::InvalidMedia,
                           "image placeholder count does not match decoded images");
    }
    auto expanded = expand_image_tokens(tokens, std::move(media), impl_->markers.image, impl_->geometry,
                                        impl_->vision_enabled, impl_->images, control);
    if (expanded.tokens.size() > impl_->max_context) {
        throw RequestError(RequestErrorKind::ContextLengthExceeded,
                           "prompt exceeds the context length");
    }
    const auto frontier_started = std::chrono::steady_clock::now();
    std::optional<std::uint32_t> rewrite;
    if (rendered.rewrite_byte) {
        rewrite = frontier_at(*impl_->tokenizer, rendered.text, *rendered.rewrite_byte, tokens);
    }
    std::vector<std::uint32_t> execution;
    for (const std::size_t byte : rendered.execution_bytes) {
        if (const auto frontier = frontier_at(*impl_->tokenizer, rendered.text, byte, tokens)) {
            if (execution.empty() || execution.back() != *frontier) { execution.push_back(*frontier); }
        }
    }
    const auto finished = std::chrono::steady_clock::now();
    PreparedPrompt prompt;
    prompt.summary_.prompt_tokens       = static_cast<std::uint32_t>(expanded.tokens.size());
    prompt.summary_.starts_in_reasoning = rendered.starts_in_reasoning;
    prompt.summary_.has_media           = !expanded.images.empty();
    for (std::size_t index = 0; index < expanded.images.size(); ++index) {
        rendered.images[index].token_index = expanded.images[index].span_start;
    }
    prompt.images_        = std::move(rendered.images);
    prompt.vision_images_ = std::move(expanded.images);
    prompt.tokens_        = std::move(expanded.tokens);
    prompt.token_types_   = std::move(expanded.token_types);
    const auto& origin    = expanded.origin_to_expanded;
    if (rewrite && *rewrite < origin.size()) { prompt.rewrite_frontier_ = origin[*rewrite]; }
    for (const std::uint32_t frontier : execution) {
        if (frontier >= origin.size()) { continue; }
        const std::uint32_t mapped = origin[frontier];
        if (prompt.execution_frontiers_.empty() || prompt.execution_frontiers_.back() != mapped) {
            prompt.execution_frontiers_.push_back(mapped);
        }
    }
    const auto seconds = [](auto from, auto to) {
        return std::chrono::duration<double>(to - from).count();
    };
    prompt.stats_.render_seconds                = seconds(started, rendered_at);
    prompt.stats_.tokenize_seconds              = seconds(rendered_at, encoded_at);
    prompt.stats_.frontier_seconds              = seconds(frontier_started, finished);
    prompt.stats_.media_preprocess_seconds      = expanded.stats.seconds;
    prompt.stats_.media_preprocess_work_seconds = expanded.stats.seconds;
    prompt.stats_.seconds                       = seconds(started, finished);
    prompt.stats_.media_items                   = prompt.vision_images_.size();
    prompt.stats_.media_bytes                   = expanded.stats.media_bytes;
    prompt.stats_.raw_patches                   = expanded.stats.raw_patches;
    prompt.stats_.vision_tokens                 = expanded.stats.vision_tokens;
    prompt.stats_.patch_bytes                   = expanded.stats.patch_bytes;
    prompt.stats_.media_cache_hits              = expanded.stats.cache_hits;
    prompt.stats_.media_cache_misses            = expanded.stats.cache_misses;
    prompt.stats_.built_patch_bytes             = expanded.stats.built_patch_bytes;
    prompt.stats_.reused_patch_bytes            = expanded.stats.reused_patch_bytes;
    prompt.tool_jsons_                          = std::move(input.options.tool_jsons);
    return prompt;
}

std::uint32_t Frontend::count_tokens(PromptInput input, const PreparationControl& control) const {
    return prepare(std::move(input), control).summary().prompt_tokens;
}

PreparedPrompt Frontend::prepare_tokens(std::vector<TokenId> token_ids,
                                        bool allow_prefix_identity) const {
    (void)allow_prefix_identity;
    if (token_ids.size() > impl_->max_context) {
        throw RequestError(RequestErrorKind::ContextLengthExceeded,
                           "prompt exceeds the context length");
    }
    PreparedPrompt prompt;
    prompt.summary_.prompt_tokens = static_cast<std::uint32_t>(token_ids.size());
    if (!token_ids.empty()) {
        prompt.summary_.starts_in_reasoning = token_ids.back() == impl_->markers.think_start;
    }
    prompt.tokens_ = std::move(token_ids);
    prompt.token_types_.assign(prompt.tokens_.size(), static_cast<std::int32_t>(vision::TokenKind::Text));
    return prompt;
}

std::vector<TokenId> Frontend::tokenize_text(std::string_view text) const {
    return impl_->tokenizer->encode(text);
}

std::string Frontend::render(const PromptInput& input) const { return render_prompt(input).text; }

MediaCacheSummary Frontend::media_cache_summary() const { return impl_->images.summary(); }

const ModelSamplingDefaults& Frontend::sampling_defaults() const noexcept { return impl_->sampling; }

const StopPolicy& Frontend::default_stop_policy() const noexcept { return impl_->stops; }

OutputSession Frontend::make_output_session(const PreparedPrompt& prompt, const StopPolicy& caller_stop,
                                            const OutputOptions& output,
                                            const ThinkingControlOptions& thinking,
                                            const std::optional<OutputConstraint>& constraint,
                                            const ToolChoice& tool_choice) const {
    const bool constrain = constraint.has_value() ||
                           (tool_choice.mode != ToolChoiceMode::None && !prompt.tool_jsons_.empty()) ||
                           tool_choice.mode == ToolChoiceMode::Required;
    if (constrain && (output.raw || output.preserve_special_tokens || !caller_stop.strings.empty() ||
                      !caller_stop.token_ids.empty() || !caller_stop.include_model_defaults)) {
        throw RequestError(RequestErrorKind::InvalidToolConstraint,
                           "constraints require default EOS, text output, no custom stops, and one output language");
    }
    OutputSession::Setup setup;
    setup.tokenizer = impl_->tokenizer;
    setup.markers    = impl_->markers;
    setup.stop_ids   = caller_stop.token_ids;
    if (caller_stop.include_model_defaults) {
        setup.stop_ids.insert(setup.stop_ids.end(), impl_->stops.token_ids.begin(),
                              impl_->stops.token_ids.end());
    }
    setup.stop_strings        = caller_stop.strings;
    setup.publish_stop        = caller_stop.publish_stop_token;
    setup.preserve_special    = output.preserve_special_tokens;
    setup.stream_calls        = output.stream_tool_calls;
    setup.parse_tools         = tool_choice.mode != ToolChoiceMode::None && prompt.parse_tools_;
    setup.starts_in_reasoning = prompt.summary_.starts_in_reasoning;
    setup.tool_limit          = output.tool_call_limit;
    setup.thinking_budget = thinking.budget;
    setup.forced_name     = prompt.forced_name_;
    if (constrain) {
        if (!impl_->grammars) {
            impl_->grammars = std::make_unique<text::GrammarCompiler>(
                impl_->tokenizer->vocabulary(), impl_->stops.token_ids, std::size_t{32} << 20);
        }
        const std::string close = prompt.summary_.starts_in_reasoning ? std::string(kThinkEnd) : std::string{};
        std::string continuation;
        if (close.empty() && prompt.forced_region_) { continuation = tool_prefill(std::nullopt); }
        if (close.empty() && prompt.forced_name_) { continuation = tool_prefill(prompt.forced_name_); }
        setup.grammar = compile_output_grammar(*impl_->grammars, prompt.tool_jsons_, constraint, tool_choice,
                                              close, continuation);
    }
    OutputSession session(std::move(setup));
    if (prompt.forced_region_ && !session.committed_.parser.inside_tool()) {
        session.committed_.parser.begin_region();
    }
    return session;
}

void Frontend::apply_tool_choice(PreparedPrompt& prompt, const ToolChoice& tool_choice) const {
    if (tool_choice.mode == ToolChoiceMode::None) {
        prompt.parse_tools_ = false;
        return;
    }
    if (tool_choice.mode != ToolChoiceMode::Required) { return; }
    std::optional<std::string> name;
    if (tool_choice.allowed_names && tool_choice.allowed_names->size() == 1) {
        name = tool_choice.allowed_names->front();
    }
    const auto extra = impl_->tokenizer->encode(tool_prefill(name));
    if (prompt.token_types_.size() < prompt.tokens_.size()) {
        prompt.token_types_.resize(prompt.tokens_.size(), static_cast<std::int32_t>(vision::TokenKind::Text));
    }
    prompt.tokens_.insert(prompt.tokens_.end(), extra.begin(), extra.end());
    prompt.token_types_.insert(prompt.token_types_.end(), extra.size(),
                               static_cast<std::int32_t>(vision::TokenKind::Text));
    prompt.summary_.prompt_tokens = static_cast<std::uint32_t>(prompt.tokens_.size());
    prompt.summary_.starts_in_reasoning = false;
    if (name) { prompt.forced_name_ = *name; }
    else { prompt.forced_region_ = true; }
}

} // namespace ninfer::models::deepseek_v41
