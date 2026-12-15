#include "ninfer/engine.h"

#include "core/device.h"
#include "core/nvtx.h"
#include "core/startup.h"
#include "runtime/contract/sampling.h"
#include "runtime/contract/request.h"
#include "runtime/engine/causal_score_core.h"
#include "runtime/engine/engine_core.h"
#include "runtime/engine/model_instance.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>

namespace ninfer {
namespace {

DeviceContext initialize_device(const EngineOptions& options) {
    StartupPhaseScope phase(options.startup_observer, StartupPhase::CudaInitialize);
    DeviceContext device(options.device);
    phase.complete();
    return device;
}

runtime::ResolvedRequestOptions resolve_request_options(const ModelSamplingDefaults& defaults,
                                                        SamplingMode mode, RequestOptions options) {
    if (options.execution.thinking.budget && *options.execution.thinking.budget == 0) {
        throw std::invalid_argument("thinking budget must be positive");
    }
    runtime::ResolvedRequestOptions resolved;
    resolved.execution.sampling =
        runtime::resolve_sampling(defaults, mode, options.execution.sampling);
    resolved.execution.requested_output_tokens = options.execution.requested_output_tokens;
    resolved.execution.allow_prefix_reuse      = options.execution.allow_prefix_reuse;
    resolved.execution.capture                 = options.execution.capture;
    resolved.execution.steering_strength       = options.execution.steering_strength;
    resolved.execution.thinking                = options.execution.thinking;
    resolved.stop                              = std::move(options.stop);
    resolved.output                            = options.output;
    resolved.constraint                        = options.constraint;
    resolved.tool_choice                       = std::move(options.tool_choice);
    return resolved;
}

std::string context_capacity_error(std::size_t prompt_tokens, std::uint32_t max_context) {
    return "prepared prompt has " + std::to_string(prompt_tokens) +
           " tokens, exceeding Engine max_context " + std::to_string(max_context);
}

} // namespace

class PreparedPrompt::Impl {
public:
    template <class Prompt>
    Impl(PromptSummary prompt_summary, PromptPreparationStats preparation, SamplingMode mode,
         Prompt prepared)
        : summary(std::move(prompt_summary)), prepare(std::move(preparation)), sampling_mode(mode),
          value(std::move(prepared)) {}

    PromptSummary summary;
    PromptPreparationStats prepare;
    SamplingMode sampling_mode = SamplingMode::Thinking;
    std::variant<models::qwen3_5::PreparedPrompt, models::qwen3_8_flash_next::PreparedPrompt,
                 models::gemma4::PreparedPrompt, models::deepseek_v41::PreparedPrompt>
        value;
};

PreparedPrompt::PreparedPrompt() noexcept                            = default;
PreparedPrompt::~PreparedPrompt()                                    = default;
PreparedPrompt::PreparedPrompt(PreparedPrompt&&) noexcept            = default;
PreparedPrompt& PreparedPrompt::operator=(PreparedPrompt&&) noexcept = default;

PreparedPrompt::PreparedPrompt(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

const PromptSummary& PreparedPrompt::summary() const noexcept {
    static const PromptSummary empty;
    return impl_ != nullptr ? impl_->summary : empty;
}

const PromptPreparationStats& PreparedPrompt::preparation_stats() const noexcept {
    static const PromptPreparationStats empty;
    return impl_ != nullptr ? impl_->prepare : empty;
}

PreparedPrompt::operator bool() const noexcept { return impl_ != nullptr; }

class GenerationHandle::Impl {
public:
    class Concept {
    public:
        virtual ~Concept() = default;
        virtual GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) = 0;
    };

    template <class Submission>
    class Model final : public Concept {
    public:
        Model(std::shared_ptr<void> keep_alive, Submission submission)
            : keep_alive_(std::move(keep_alive)), submission_(std::move(submission)) {}

        GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) override {
            return submission_.wait(sink, cancellation);
        }

    private:
        std::shared_ptr<void> keep_alive_;
        Submission submission_;
    };

    template <class Submission>
    Impl(std::shared_ptr<void> keep_alive, Submission submission,
         ResolvedSamplingParameters sampling)
        : state_(std::make_unique<Model<Submission>>(std::move(keep_alive), std::move(submission))),
          sampling_(sampling) {}

    GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) {
        return state_->wait(sink, cancellation);
    }

    [[nodiscard]] const ResolvedSamplingParameters& resolved_sampling() const noexcept {
        return sampling_;
    }

private:
    std::unique_ptr<Concept> state_;
    ResolvedSamplingParameters sampling_;
};

GenerationHandle::GenerationHandle() noexcept                              = default;
GenerationHandle::~GenerationHandle()                                      = default;
GenerationHandle::GenerationHandle(GenerationHandle&&) noexcept            = default;
GenerationHandle& GenerationHandle::operator=(GenerationHandle&&) noexcept = default;

GenerationHandle::GenerationHandle(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

GenerationHandle::operator bool() const noexcept { return impl_ != nullptr; }

const ResolvedSamplingParameters& GenerationHandle::resolved_sampling() const noexcept {
    static const ResolvedSamplingParameters empty;
    return impl_ != nullptr ? impl_->resolved_sampling() : empty;
}

GenerationResult GenerationHandle::wait(OutputSink* sink, const CancellationView& cancellation) {
    if (impl_ == nullptr) { throw std::logic_error("GenerationHandle is empty"); }
    std::unique_ptr<Impl> impl = std::move(impl_);
    return impl->wait(sink, cancellation);
}

class Engine::Impl {
public:
    using QwenGeneration  = runtime::EngineCore<runtime::ModelInstance>;
    using QwenScoring     = runtime::CausalScoreCore<runtime::ModelInstance>;
    using FlashGeneration = runtime::EngineCore<runtime::FlashNextInstance>;
    using FlashScoring    = runtime::CausalScoreCore<runtime::FlashNextInstance>;
    using GemmaGeneration     = runtime::EngineCore<runtime::Gemma4Instance>;
    using GemmaScoring        = runtime::CausalScoreCore<runtime::Gemma4Instance>;
    using DeepSeekGeneration  = runtime::EngineCore<runtime::DeepSeekV41Instance>;
    using DeepSeekScoring     = runtime::CausalScoreCore<runtime::DeepSeekV41Instance>;
    using Active              = std::variant<std::unique_ptr<runtime::ModelInstance>,
                                             std::unique_ptr<runtime::FlashNextInstance>,
                                             std::unique_ptr<runtime::Gemma4Instance>,
                                             std::unique_ptr<runtime::DeepSeekV41Instance>>;
    using Core                = std::variant<std::monostate, std::unique_ptr<QwenGeneration>,
                                             std::unique_ptr<QwenScoring>, std::unique_ptr<FlashGeneration>,
                                             std::unique_ptr<FlashScoring>, std::unique_ptr<GemmaGeneration>,
                                             std::unique_ptr<GemmaScoring>,
                                             std::unique_ptr<DeepSeekGeneration>,
                                             std::unique_ptr<DeepSeekScoring>>;

    explicit Impl(EngineOptions engine_options)
        : options(runtime::normalize_engine_options(std::move(engine_options))),
          device(initialize_device(options)) {
        nvtx::ScopedRange load_range(nvtx::Name::EngineLoad, nvtx::Category::Runtime);
        auto constructed    = runtime::construct_model(options, device);
        const bool flash    = constructed.flash != nullptr;
        const bool gemma    = constructed.gemma != nullptr;
        const bool deepseek = constructed.deepseek != nullptr;
        if (deepseek) {
            active.emplace<std::unique_ptr<runtime::DeepSeekV41Instance>>(std::move(constructed.deepseek));
        } else if (gemma) {
            active.emplace<std::unique_ptr<runtime::Gemma4Instance>>(std::move(constructed.gemma));
        } else if (flash) {
            active.emplace<std::unique_ptr<runtime::FlashNextInstance>>(std::move(constructed.flash));
        } else if (constructed.instance) {
            active.emplace<std::unique_ptr<runtime::ModelInstance>>(std::move(constructed.instance));
        } else {
            throw std::logic_error("engine loaded no model");
        }
        load                = std::move(constructed.load);
        load.cuda_sync_mode = device.sync_mode();
        sampling_defaults   = std::visit(
            [](const auto& instance) -> ModelSamplingDefaults {
                using Instance = std::remove_cvref_t<decltype(*instance)>;
                if constexpr (std::is_same_v<Instance, runtime::FlashNextInstance>) {
                    return instance->sampling;
                } else {
                    return instance->frontend.sampling_defaults();
                }
            },
            active);
        StartupPhaseScope finalize_phase(options.startup_observer, StartupPhase::EngineFinalize);
        const bool scoring = options.purpose == EnginePurpose::CausalScoring;
        if (deepseek) {
            auto& instance = *std::get<std::unique_ptr<runtime::DeepSeekV41Instance>>(active);
            if (scoring) {
                core = std::make_unique<DeepSeekScoring>(instance, device);
            } else {
                core = std::make_unique<DeepSeekGeneration>(instance, device, options,
                                                            std::move(constructed.context_cost));
            }
        } else if (gemma) {
            auto& instance = *std::get<std::unique_ptr<runtime::Gemma4Instance>>(active);
            if (scoring) {
                core = std::make_unique<GemmaScoring>(instance, device);
            } else {
                core = std::make_unique<GemmaGeneration>(instance, device, options,
                                                         std::move(constructed.context_cost));
            }
        } else if (flash) {
            auto& instance = *std::get<std::unique_ptr<runtime::FlashNextInstance>>(active);
            steering       = instance.program->steering_state();
            if (scoring) {
                core = std::make_unique<FlashScoring>(instance, device);
            } else {
                core = std::make_unique<FlashGeneration>(instance, device, options,
                                                         std::move(constructed.context_cost));
            }
        } else {
            auto& instance = *std::get<std::unique_ptr<runtime::ModelInstance>>(active);
            if (scoring) {
                core = std::make_unique<QwenScoring>(instance, device);
            } else {
                core = std::make_unique<QwenGeneration>(instance, device, options,
                                                        std::move(constructed.context_cost));
            }
        }
        finalize_phase.complete();
    }

    ~Impl() noexcept {
        device.bind_to_current_thread_noexcept();
        core.emplace<std::monostate>();
        try {
            device.synchronize();
        } catch (...) {}
    }

    EngineOptions options;
    SteeringState steering;
    DeviceContext device;
    Active active;
    LoadSummary load;
    ModelSamplingDefaults sampling_defaults;
    Core core;
};

Engine::Engine(EngineOptions options) {
    StartupObserver startup_observer = options.startup_observer;
    StartupPhaseScope startup_phase(startup_observer, StartupPhase::EngineStartup);
    impl_ = std::make_shared<Impl>(std::move(options));
    startup_phase.complete();
}

Engine::~Engine()                            = default;
Engine::Engine(Engine&&) noexcept            = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

PreparedPrompt Engine::prepare(PromptInput input, const PreparationControl& control) const {
    nvtx::ScopedRange prepare_range(nvtx::Name::FrontendPrepare, nvtx::Category::Runtime);
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [&](auto& instance) {
            auto prepared      = instance->frontend.prepare(std::move(input), control);
            PromptSummary info = prepared.summary();
            const SamplingMode sampling_mode =
                info.starts_in_reasoning ? SamplingMode::Thinking : SamplingMode::NonThinking;
            if (info.prompt_tokens > instance->capacity) {
                throw std::logic_error("target Frontend admitted a prompt beyond Engine capacity");
            }
            const PromptPreparationStats preparation = prepared.preparation_stats();
            return PreparedPrompt(std::make_unique<PreparedPrompt::Impl>(
                info, preparation, sampling_mode, std::move(prepared)));
        },
        impl_->active);
}

PreparedPrompt Engine::prepare_tokens(std::vector<TokenId> token_ids,
                                      bool allow_prefix_identity) const {
    nvtx::ScopedRange prepare_range(nvtx::Name::FrontendPrepare, nvtx::Category::Runtime,
                                    static_cast<std::uint64_t>(token_ids.size()));
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [&](auto& instance) {
            if (token_ids.size() > instance->capacity) {
                throw RequestError(RequestErrorKind::ContextLengthExceeded,
                                   context_capacity_error(token_ids.size(), instance->capacity));
            }
            auto prepared =
                instance->frontend.prepare_tokens(std::move(token_ids), allow_prefix_identity);
            PromptSummary info = prepared.summary();
            if (info.prompt_tokens > instance->capacity) {
                throw std::logic_error("target Frontend admitted prompt tokens beyond capacity");
            }
            const PromptPreparationStats preparation = prepared.preparation_stats();
            return PreparedPrompt(std::make_unique<PreparedPrompt::Impl>(
                info, preparation, SamplingMode::Thinking, std::move(prepared)));
        },
        impl_->active);
}

std::vector<TokenId> Engine::tokenize_text(std::string_view text) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit([&](auto& instance) { return instance->frontend.tokenize_text(text); },
                      impl_->active);
}

std::vector<float> Engine::score_tokens(std::vector<TokenId> tokens, std::uint32_t first_target) {
    return score_tokens(std::move(tokens), first_target, nullptr);
}

std::vector<float> Engine::score_tokens(std::vector<TokenId> tokens, std::uint32_t first_target,
                                        TopTokenScores* top) {
    nvtx::ScopedRange score_range(nvtx::Name::Score, nvtx::Category::Scoring,
                                  static_cast<std::uint64_t>(tokens.size()));
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (impl_->options.purpose != EnginePurpose::CausalScoring) {
        throw std::logic_error("score_tokens requires a CausalScoring Engine");
    }
    if (tokens.size() < 2 || tokens.size() > impl_->options.max_context) {
        throw std::invalid_argument("score_tokens token count must be in [2,max_context]");
    }
    if (first_target == 0 || first_target >= tokens.size()) {
        throw std::invalid_argument("score_tokens first_target must be in [1,token_count-1]");
    }
    if (top != nullptr) {
        if (top->k == 0) { throw std::invalid_argument("score_tokens top-k must be positive"); }
        top->ids.clear();
        top->logprobs.clear();
    }
    PreparedPrompt prompt      = prepare_tokens(std::move(tokens), false);
    const std::size_t expected = prompt.summary().prompt_tokens - first_target;
    std::vector<float> result  = std::visit(
        [&](auto& core) -> std::vector<float> {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::unique_ptr<Impl::QwenScoring>> ||
                          std::is_same_v<CoreState, std::unique_ptr<Impl::FlashScoring>> ||
                          std::is_same_v<CoreState, std::unique_ptr<Impl::GemmaScoring>> ||
                          std::is_same_v<CoreState, std::unique_ptr<Impl::DeepSeekScoring>>) {
                using Prompt = typename std::remove_cvref_t<decltype(*core)>::PreparedPrompt;
                auto* stored = std::get_if<Prompt>(&prompt.impl_->value);
                if (stored == nullptr) {
                    throw std::logic_error("prepared prompt does not match the loaded model");
                }
                return core->score(std::move(*stored), first_target, top);
            } else {
                throw std::logic_error("Engine scoring core is unavailable");
            }
        },
        impl_->core);
    if (result.size() != expected) {
        throw std::logic_error("target Program returned an invalid causal score count");
    }
    if (top != nullptr && top->ids.size() != static_cast<std::size_t>(top->k) * expected) {
        throw std::logic_error("target Program returned an invalid top-k score count");
    }
    return result;
}

std::uint32_t Engine::count_tokens(PromptInput input, const PreparationControl& control) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [&](auto& instance) { return instance->frontend.count_tokens(std::move(input), control); },
        impl_->active);
}

ModelSamplingDefaults Engine::sampling_defaults() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->sampling_defaults;
}

GenerationHandle Engine::submit(PreparedPrompt prompt, RequestOptions options,
                                OutputConsumerMode consumer_mode,
                                GenerationObservationOptions observation,
                                std::chrono::steady_clock::time_point pending_deadline) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (impl_->options.purpose != EnginePurpose::Generation) {
        throw std::logic_error("submit requires a Generation Engine");
    }
    if (prompt.impl_ == nullptr) { throw std::invalid_argument("PreparedPrompt is empty"); }
    if (observation.live_timings) { observation.phase_timings = true; }
    if (consumer_mode != OutputConsumerMode::Streaming &&
        (observation.live_timings || observation.prompt_progress)) {
        throw std::invalid_argument("live generation observations require a Streaming consumer");
    }

    runtime::ResolvedRequestOptions resolved_options = resolve_request_options(
        impl_->sampling_defaults, prompt.impl_->sampling_mode, std::move(options));
    SteeringState steering = impl_->steering;
    if (resolved_options.execution.steering_strength) {
        steering.strength = *resolved_options.execution.steering_strength;
    }
    if (!std::isfinite(steering.strength) || steering.strength < 0 || steering.strength > 1) {
        throw std::invalid_argument("steering strength must be in [0,1]");
    }
    if (steering.strength != 0 && impl_->steering.rank == 0) {
        throw std::invalid_argument("nonzero steering strength requires an active pack");
    }
    if (resolved_options.execution.capture) {
        if (impl_->options.capture_path.empty()) {
            throw std::invalid_argument("capture requires --capture-path");
        }
        if (resolved_options.execution.requested_output_tokens == 0) {
            throw std::invalid_argument("capture requires at least one generated token");
        }
        resolved_options.execution.allow_prefix_reuse = false;
    }
    std::visit(
        [&](auto& value) {
            using Prompt = std::remove_cvref_t<decltype(value)>;
            if constexpr (std::is_same_v<Prompt, models::qwen3_8_flash_next::PreparedPrompt>) {
                if (steering.strength != 0) {
                    models::qwen3_8_flash_next::PreparedPromptAccess::set_steering(
                        value, steering.generation, static_cast<float>(steering.strength));
                }
            } else if (resolved_options.execution.capture || steering.strength != 0) {
                throw std::invalid_argument("capture and steering require Qwen3.8 Flash-Next");
            }
            if constexpr (std::is_same_v<Prompt, models::gemma4::PreparedPrompt>) {
                models::gemma4::Frontend::apply_tool_choice(value, resolved_options.tool_choice);
                prompt.impl_->summary = value.summary();
            }
            if constexpr (std::is_same_v<Prompt, models::deepseek_v41::PreparedPrompt>) {
                auto* instance = std::get_if<std::unique_ptr<runtime::DeepSeekV41Instance>>(&impl_->active);
                if (instance == nullptr || *instance == nullptr) {
                    throw std::logic_error("deepseek prompt has no loaded frontend");
                }
                (*instance)->frontend.apply_tool_choice(value, resolved_options.tool_choice);
                prompt.impl_->summary = value.summary();
            }
        },
        prompt.impl_->value);
    resolved_options.execution.steering = steering;
    const ResolvedSamplingParameters resolved_sampling = resolved_options.execution.sampling;

    const PromptSummary prompt_summary = prompt.impl_->summary;
    if (prompt_summary.prompt_tokens > impl_->options.max_context) {
        throw RequestError(
            RequestErrorKind::ContextLengthExceeded,
            context_capacity_error(prompt_summary.prompt_tokens, impl_->options.max_context));
    }
    const double prepare_seconds = prompt.impl_->prepare.seconds;
    if (resolved_options.execution.requested_output_tokens == 0) {
        struct ImmediateSubmission {
            GenerationResult result;
            OutputConsumerMode consumer_mode = OutputConsumerMode::Aggregate;

            GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) {
                const bool streaming = consumer_mode == OutputConsumerMode::Streaming;
                if (streaming != (sink != nullptr)) {
                    throw std::invalid_argument(
                        "GenerationHandle wait sink does not match its submitted consumer mode");
                }
                if (cancellation.requested()) { result.finish_reason = FinishReason::Cancelled; }
                return std::move(result);
            }
        } immediate{.consumer_mode = consumer_mode};

        immediate.result.prompt                     = prompt_summary;
        immediate.result.finish_reason              = FinishReason::OutputLimit;
        immediate.result.thinking.configured_budget = resolved_options.execution.thinking.budget;
        immediate.result.timings.prepare_seconds    = prepare_seconds;
        immediate.result.timings.total_seconds      = prepare_seconds;
        prompt.impl_.reset();
        return GenerationHandle(std::make_unique<GenerationHandle::Impl>(
            impl_, std::move(immediate), resolved_sampling));
    }

    return std::visit(
        [&](auto& core) -> GenerationHandle {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else if constexpr (std::is_same_v<CoreState, std::unique_ptr<Impl::QwenScoring>> ||
                                 std::is_same_v<CoreState, std::unique_ptr<Impl::FlashScoring>> ||
                                 std::is_same_v<CoreState, std::unique_ptr<Impl::GemmaScoring>> ||
                                 std::is_same_v<CoreState, std::unique_ptr<Impl::DeepSeekScoring>>) {
                throw std::logic_error("Engine generation core is unavailable");
            } else {
                using Prompt = typename std::remove_cvref_t<decltype(*core)>::PreparedPrompt;
                auto* stored = std::get_if<Prompt>(&prompt.impl_->value);
                if (stored == nullptr) {
                    throw std::logic_error("prepared prompt does not match the loaded model");
                }
                auto submission =
                    core->submit(std::move(*stored), prompt_summary, prepare_seconds,
                                 std::move(resolved_options), consumer_mode, std::move(observation),
                                 pending_deadline);
                return GenerationHandle(std::make_unique<GenerationHandle::Impl>(
                    impl_, std::move(submission), resolved_sampling));
            }
        },
        impl_->core);
}

GenerationResult Engine::generate(PreparedPrompt prompt, RequestOptions options, OutputSink* sink,
                                  const CancellationView& cancellation) {
    const OutputConsumerMode consumer_mode =
        sink != nullptr ? OutputConsumerMode::Streaming : OutputConsumerMode::Aggregate;
    return submit(std::move(prompt), std::move(options), consumer_mode, {})
        .wait(sink, cancellation);
}

const EngineOptions& Engine::options() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->options;
}

LoadSummary Engine::load_summary() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->load;
}

MemorySummary Engine::memory_summary() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& core) -> MemorySummary {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else {
                return core->memory_summary();
            }
        },
        impl_->core);
}

MediaCacheSummary Engine::media_cache_summary() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit([&](auto& instance) { return instance->frontend.media_cache_summary(); },
                      impl_->active);
}

RuntimeStats Engine::runtime_stats() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& core) -> RuntimeStats {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else {
                return core->runtime_stats();
            }
        },
        impl_->core);
}

bool Engine::is_available() const {
    if (impl_ == nullptr) { return false; }
    return std::visit(
        [](const auto& core) {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                return false;
            } else {
                return core != nullptr && core->is_available();
            }
        },
        impl_->core);
}

ModelCapabilities Engine::model_capabilities() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& instance) -> ModelCapabilities {
            if constexpr (requires { instance->capabilities(); }) {
                return instance->capabilities();
            } else {
                return std::remove_cvref_t<decltype(instance->frontend)>::capabilities();
            }
        },
        impl_->active);
}

bool Engine::keep_awake(const KeepAwake& request) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [&](auto& core) {
            if constexpr (requires { core->keep_awake(request); }) {
                return core != nullptr && core->keep_awake(request);
            } else {
                return false;
            }
        },
        impl_->core);
}

KeepAwakeState Engine::keep_awake_state() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& core) {
            if constexpr (requires { core->keep_awake_state(); }) {
                return core != nullptr ? core->keep_awake_state() : KeepAwakeState{};
            } else {
                return KeepAwakeState{};
            }
        },
        impl_->core);
}

void Engine::reset_memory_peaks() noexcept {
    if (impl_ == nullptr) { return; }
    std::visit(
        [](auto& core) {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (!std::is_same_v<CoreState, std::monostate>) {
                core->reset_memory_peaks();
            }
        },
        impl_->core);
}

} // namespace ninfer
