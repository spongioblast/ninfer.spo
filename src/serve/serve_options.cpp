#include "serve/serve_options.h"
#include "core/uint128.h"
#include "product/host_options.h"
#include "product/speculative_options.h"
#include "serve/keep_awake.h"

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::serve {
namespace {

int parse_nonnegative_int(const char* text, const char* label) {
    char* end        = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || value < 0 ||
        value > static_cast<long>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<int>(value);
}

float parse_float_in(const char* text, const char* label, float lo, float hi) {
    char* end          = nullptr;
    const double value = std::strtod(text, &end);
    if (end == text || *end != '\0' || !(value >= lo) || !(value <= hi)) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<float>(value);
}

std::uint64_t parse_u64(const char* text, const char* label) {
    if (text == nullptr || *text == '\0' || *text == '-') {
        throw std::invalid_argument(std::string("invalid ") + label + ": " +
                                    (text == nullptr ? "" : text));
    }
    errno                          = 0;
    char* end                      = nullptr;
    const unsigned long long value = std::strtoull(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0') {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<std::uint64_t>(value);
}

std::size_t parse_host_context_mib(const char* text) {
    constexpr std::size_t bytes_per_mib = 1ULL << 20;
    constexpr std::size_t maximum       = std::numeric_limits<std::size_t>::max();
    const std::string_view value(text);
    const std::size_t point      = value.find('.');
    const std::string_view whole = value.substr(0, point);
    std::string_view fraction =
        point == std::string_view::npos ? std::string_view{} : value.substr(point + 1);
    if (whole.empty() || whole.find_first_not_of("0123456789") != std::string_view::npos ||
        (point != std::string_view::npos &&
         (fraction.empty() ||
          fraction.find_first_not_of("0123456789") != std::string_view::npos))) {
        throw std::invalid_argument("--host-context-mib requires a nonnegative decimal MiB value");
    }

    std::size_t whole_mib = 0;
    for (const char character : whole) {
        const std::size_t digit = static_cast<std::size_t>(character - '0');
        if (whole_mib > (maximum / bytes_per_mib - digit) / 10) {
            throw std::invalid_argument("--host-context-mib is out of range");
        }
        whole_mib = whole_mib * 10 + digit;
    }

    // A whole-byte MiB value has at most 20 fractional decimal digits (1 MiB = 2^20 bytes).
    // Use exact integer arithmetic so decimal parsing cannot round the requested budget upward.
    while (!fraction.empty() && fraction.back() == '0') { fraction.remove_suffix(1); }
    if (fraction.size() > 20) {
        throw std::invalid_argument("--host-context-mib must resolve to a whole number of bytes");
    }
    ninfer::Uint128 numerator = 0;
    ninfer::Uint128 divisor   = 1;
    for (const char character : fraction) {
        numerator = numerator * 10 + static_cast<unsigned int>(character - '0');
        divisor *= 10;
    }
    numerator *= bytes_per_mib;
    if (numerator % divisor != 0) {
        throw std::invalid_argument("--host-context-mib must resolve to a whole number of bytes");
    }
    const std::size_t fractional_bytes = static_cast<std::size_t>(numerator / divisor);
    const std::size_t whole_bytes      = whole_mib * bytes_per_mib;
    if (fractional_bytes > maximum - whole_bytes) {
        throw std::invalid_argument("--host-context-mib is out of range");
    }
    return whole_bytes + fractional_bytes;
}

KvCacheStorage parse_kv_dtype(const char* text) {
    const std::string value(text);
    if (value == "bf16") { return KvCacheStorage::BFloat16; }
    if (value == "int8") { return KvCacheStorage::Int8Group64; }
    if (value == "fp8") { return KvCacheStorage::Fp8E4M3Row256; }
    if (value == "nvfp4") { return KvCacheStorage::Nvfp4Group16; }
    if (value == "k8v4") { return KvCacheStorage::Fp8KeyNvfp4Value; }
    throw std::invalid_argument("invalid kv-dtype: " + value);
}

KvCapacityPolicy parse_kv_capacity(const char* text) {
    if (std::string_view(text) == "auto") { return KvCapacityPolicy::automatic(); }
    const int value = parse_nonnegative_int(text, "kv-capacity");
    if (value == 0) { throw std::invalid_argument("--kv-capacity must be positive"); }
    return KvCapacityPolicy::explicit_capacity(static_cast<std::uint32_t>(value));
}

} // namespace

std::string serve_usage_text(const char* argv0) {
    return std::string("usage: ") + argv0 +
           " <model.ninfer> [--host H] [--port N] [--api-key KEY] "
           "[--model-id ID] [--max-context N] [--kv-capacity N|auto] [--max-concurrency N] "
           "[--max-pending-requests N] [--pending-timeout-ms N] "
           "[--prefill-chunk N] [--log-stats-interval-ms N] [--device N] "
           "[--context-cost-presets FILE] "
           "[--max-request-mib N] [--media-cache-mib N] [--media-live-mib N] "
           "[--media-preprocess-threads N] "
           "[--device-state-slots N] [--host-context-mib N] "
           "[--request-log-jsonl FILE] "
           "[--response-store-max-records N] [--response-store-max-mib N] "
           "[--kv-dtype bf16|int8|fp8|nvfp4|k8v4] [--experts gpu|hybrid] [--spec mtp|dspark|dflash|dflash2 --draft-tokens auto|N] "
           "[--expert-vram-mib N] [--expert-placement FILE] [--expert-cpu-threads N] "
           "[--engram-residency ram|disk] [--engram-cache-mib N] [--drafter FILE] "
           "[--default-max-tokens N] [--default-thinking-budget N] "
           "[--capture-path DIR] [--capture-sites prompt_last,completion_last] "
           "[--steering-pack PATH] [--vision] [--no-cuda-graph] [--no-prefix-reuse] "
           "[--chat-template FILE] [--lm-head-draft] [--draft-confidence F] [--draft-window N] "
           "[--keep-awake-after-ms N] [--keep-awake-every-ms N] [--keep-awake-burst-ms N] "
           "[--rewrite-tail N] [--no-thinking] "
           "[--preserve-thinking] [--stream-tool-calls] "
           "[--expert-vram-gib N] "
           "[--cors] "
           "[--temperature F] [--top-p F] [--top-k N] [--min-p F] [--presence-penalty F] "
           "[--frequency-penalty F] [--seed N] [--greedy]\n"
           "       " +
           std::string(product::kHostOptionsUsage) +
           "\n"
           "       [--log-level trace|debug|info|warning|error|critical|off]\n"
           "       [--cuda-sync spin|blocking|yield|auto] [--priority high|normal] "
           "[--no-thread-tuning] [--pin-ceiling-gib N]\n"
           "       [--decode-wait spin|sleep|block|stock] [--wake-margin-us N] "
           "[--prefill-graph-max-tokens N] [--prefill-graph-cache N] [--no-prefill-graphs]\n"
           "       serves OpenAI Responses/Chat Completions and Anthropic Messages endpoints\n"
           "       --default-max-tokens defaults to " +
           std::to_string(kDefaultMaxTokens) +
           " when omitted\n"
           "       --max-request-mib defaults to 384 and is enforced before JSON parsing\n"
           "       --media-cache-mib defaults to 1024; 0 disables retained media reuse\n"
           "       --media-live-mib defaults to 2048 and bounds all live BF16 patch payloads\n"
           "       --media-preprocess-threads defaults to 0 (auto, at most 16 workers)\n"
           "       --request-log-jsonl appends full-precision server/request records\n"
           "       --model-id overrides the artifact metadata.name reported by the server\n"
           "       Responses state is process-local and bounded to 1024 records / 256 MiB by "
           "default\n"
           "       --log-stats-interval-ms defaults to 5000; 0 disables periodic throughput logs\n"
           "       --vision enables media and loads the fixed Vision GPU allocations\n"
           "       --kv-capacity auto leaves " +
           std::to_string(kDefaultKvCapacityHeadroomBytes / (1024ULL * 1024ULL)) +
           " MiB of sizing headroom\n"
           "       --no-prefix-reuse disables cross-request history; request pause/replay "
           "resources remain available\n"
           "       context defaults: device-state=max-concurrency; Host budget is resolved from "
           "8192 MiB plus eight native StateImages\n"
           "       --device-state-slots is extra capacity beyond active lanes; "
           "--host-context-mib bounds shared Host State/KV and in-flight storage in MiB\n"
           "       --host-context-mib accepts decimal MiB values that resolve to whole bytes\n"
           "       --default-thinking-budget caps model-origin thinking for enabled requests; "
           "control tokens count toward the request output limit\n"
           "       --preserve-thinking retains closed-turn assistant reasoning in later prompts\n"
           "       --stream-tool-calls streams Flash-Next Chat Completions tool names and argument "
           "fragments; off keeps the tool region held until the call is complete\n"
           "       sampler defaults come from the loaded model and resolved thinking mode; "
           "server flags and request fields override individual values.\n"
           "       --greedy forces temperature 0 (exact argmax).\n"
           "       --draft-confidence is 0 or a value in (0, 1). For --spec mtp --draft-tokens auto "
           "it defaults to 0.25; 0 turns confidence windows off. An explicit value also cuts a "
           "fixed --draft-tokens count. The Flash-Next gate needs CUDA graphs: --no-cuda-graph, or "
           "NINFER_MTP_BATCH_GRAPHS=0 for a batch larger than one, leaves rounds on the "
           "statistics window.\n"
           "       --draft-window (7..15) is the widest Flash-Next adaptive MTP window for a lone "
           "request; batched rounds stay at 7. Unset keeps 7.\n"
           "       --keep-awake-after-ms (0..600000, default 0) re-arms weight reads after each "
           "request. --keep-awake-every-ms is 10..60000 (500); --keep-awake-burst-ms is 1..1000 (30).\n"
           "       --rewrite-tail N (0..4096, default 0) splits a Flash-Next prefill only at the "
           "last N rewrite frontiers. 0 splits at every frontier.\n"
           "       --cuda-sync, --priority, --no-thread-tuning, --pin-ceiling-gib, --decode-wait,\n"
           "       --wake-margin-us and the prefill-graph flags win over their NINFER_* variables.\n" +
           product::host_options_help("       ");
}

ServeOptions parse_serve_options(int argc, char** argv) {
    ServeOptions options;
    options.startup_argv.reserve(static_cast<std::size_t>(argc));
    bool redact_next = false;
    for (int i = 0; i < argc; ++i) {
        if (redact_next) {
            options.startup_argv.emplace_back("<redacted>");
            redact_next = false;
            continue;
        }
        options.startup_argv.emplace_back(argv[i] == nullptr ? "" : argv[i]);
        redact_next = options.startup_argv.back() == "--api-key";
    }
    bool default_max_tokens_explicit = false;
    bool kv_capacity_explicit        = false;
    std::optional<std::size_t> kv_headroom_bytes;
    if (argc >= 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
        options.help_requested = true;
        return options;
    }
    if (argc < 2) { throw std::invalid_argument("artifact path is required"); }
    options.artifact_path = argv[1];
    for (int i = 2; i < argc; ++i) {
        const std::string arg    = argv[i];
        const auto require_value = [&](const char* flag) -> const char* {
            if (++i >= argc) { throw std::invalid_argument(std::string(flag) + " needs a value"); }
            return argv[i];
        };
        if (arg == "--host") {
            options.host = require_value("--host");
        } else if (arg == "--port") {
            options.port = parse_nonnegative_int(require_value("--port"), "port");
        } else if (arg == "--api-key") {
            options.api_key = require_value("--api-key");
        } else if (arg == "--model-id") {
            options.model_id_override = require_value("--model-id");
            if (options.model_id_override->empty()) {
                throw std::invalid_argument("--model-id must not be empty");
            }
        } else if (arg == "--max-context") {
            options.max_context = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--max-context"), "max-context"));
        } else if (arg == "--kv-capacity") {
            options.kv_capacity  = parse_kv_capacity(require_value("--kv-capacity"));
            kv_capacity_explicit = true;
        } else if (arg == "--max-concurrency") {
            options.max_concurrency = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--max-concurrency"), "max-concurrency"));
        } else if (arg == "--max-pending-requests") {
            options.max_pending_requests = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--max-pending-requests"), "max-pending-requests"));
        } else if (arg == "--pending-timeout-ms") {
            options.pending_timeout_ms = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--pending-timeout-ms"), "pending-timeout-ms"));
        } else if (arg == "--prefill-chunk") {
            options.prefill_chunk = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--prefill-chunk"), "prefill-chunk"));
        } else if (arg == "--context-cost-presets") {
            options.context_cost_presets = require_value("--context-cost-presets");
            if (options.context_cost_presets.empty()) {
                throw std::invalid_argument("--context-cost-presets must not be empty");
            }
        } else if (arg == "--log-stats-interval-ms") {
            options.log_stats_interval_ms = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--log-stats-interval-ms"), "log-stats-interval-ms"));
        } else if (arg == "--max-request-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--max-request-mib"), "max-request-mib");
            if (mib == 0 || mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--max-request-mib is out of range");
            }
            options.max_request_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--media-cache-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--media-cache-mib"), "media-cache-mib");
            if (mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--media-cache-mib is out of range");
            }
            options.media_cache_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--media-live-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--media-live-mib"), "media-live-mib");
            if (mib == 0 || mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--media-live-mib is out of range");
            }
            options.media_live_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--media-preprocess-threads") {
            const int threads = parse_nonnegative_int(require_value("--media-preprocess-threads"),
                                                      "media-preprocess-threads");
            if (threads > 64) {
                throw std::invalid_argument("--media-preprocess-threads must be in [0,64]");
            }
            options.media_preprocess_threads = static_cast<std::uint32_t>(threads);
        } else if (arg == "--device-state-slots") {
            options.context_cache.device_state_slots = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--device-state-slots"), "device-state-slots"));
        } else if (arg == "--host-context-mib") {
            options.context_cache.host_capacity_bytes =
                parse_host_context_mib(require_value("--host-context-mib"));
        } else if (arg == "--request-log-jsonl") {
            options.request_log_jsonl = require_value("--request-log-jsonl");
            if (options.request_log_jsonl.empty()) {
                throw std::invalid_argument("--request-log-jsonl must not be empty");
            }
        } else if (arg == "--response-store-max-records") {
            const int records = parse_nonnegative_int(require_value("--response-store-max-records"),
                                                      "response-store-max-records");
            if (records == 0) {
                throw std::invalid_argument("--response-store-max-records must be positive");
            }
            options.response_store_max_records = static_cast<std::size_t>(records);
        } else if (arg == "--response-store-max-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--response-store-max-mib"), "response-store-max-mib");
            if (mib == 0 || mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--response-store-max-mib is out of range");
            }
            options.response_store_max_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--device") {
            options.device = parse_nonnegative_int(require_value("--device"), "device");
        } else if (arg == "--kv-dtype") {
            options.kv_cache = parse_kv_dtype(require_value("--kv-dtype"));
        } else if (arg == "--experts") {
            const std::string choice = require_value("--experts");
            if (choice == "gpu") {
                options.experts = ExpertPlacement::Gpu;
            } else if (choice == "hybrid") {
                options.experts = ExpertPlacement::Hybrid;
            } else {
                throw std::invalid_argument("--experts must be gpu or hybrid");
            }
        } else if (arg == "--expert-vram-mib") {
            const int mib = parse_nonnegative_int(require_value("--expert-vram-mib"), "expert-vram-mib");
            options.deepseek.expert_vram_mib = static_cast<std::uint32_t>(mib);
            if (mib > 0) { options.runtime_switches.expert_vram_mib = mib; }
        } else if (arg == "--expert-placement") {
            options.deepseek.expert_placement = require_value("--expert-placement");
            options.runtime_switches.expert_placement = options.deepseek.expert_placement.string();
        } else if (arg == "--expert-cpu-threads") {
            const int workers =
                parse_nonnegative_int(require_value("--expert-cpu-threads"), "expert-cpu-threads");
            options.deepseek.expert_cpu_threads = workers;
            if (workers > 0) { options.runtime_switches.expert_cpu_threads = workers; }
        } else if (arg == "--engram-residency") {
            const std::string choice = require_value("--engram-residency");
            if (choice == "ram") {
                options.deepseek.engram = EngramResidency::Ram;
            } else if (choice == "disk") {
                options.deepseek.engram = EngramResidency::Disk;
            } else {
                throw std::invalid_argument("--engram-residency must be ram or disk");
            }
            options.runtime_switches.engram_residency = choice;
        } else if (arg == "--engram-cache-mib") {
            const int mib = parse_nonnegative_int(require_value("--engram-cache-mib"), "engram-cache-mib");
            options.deepseek.engram_cache_mib = static_cast<std::uint32_t>(mib);
            if (mib > 0) { options.runtime_switches.engram_cache_mib = mib; }
        } else if (arg == "--drafter") {
            options.deepseek.drafter = require_value("--drafter");
            options.runtime_switches.drafter = options.deepseek.drafter.string();
        } else if (arg == "--spec") {
            options.speculative.backend =
                product::parse_speculative_backend(require_value("--spec"));
        } else if (arg == "--draft-tokens") {
            product::parse_draft_tokens(require_value("--draft-tokens"), options.speculative);
        } else if (arg == "--default-max-tokens") {
            options.default_max_tokens =
                parse_nonnegative_int(require_value("--default-max-tokens"), "default-max-tokens");
            default_max_tokens_explicit = true;
        } else if (arg == "--default-thinking-budget") {
            const std::uint64_t budget =
                parse_u64(require_value("--default-thinking-budget"), "default-thinking-budget");
            if (budget == 0 || budget > std::numeric_limits<std::uint32_t>::max()) {
                throw std::invalid_argument("--default-thinking-budget is out of range");
            }
            options.default_thinking_budget = static_cast<std::uint32_t>(budget);
        } else if (arg == "--capture-path") {
            options.capture_path = require_value("--capture-path");
        } else if (arg == "--steering-pack") {
            options.steering_pack = require_value("--steering-pack");
        } else if (arg == "--capture-sites") {
            const std::string sites = require_value("--capture-sites");
            options.capture_sites.clear();
            std::size_t start = 0;
            for (;;) {
                const auto end = sites.find(',', start);
                options.capture_sites.push_back(sites.substr(start, end - start));
                if (end == std::string::npos) { break; }
                start = end + 1;
            }
        } else if (arg == "--vision") {
            options.enable_vision = true;
        } else if (arg == "--no-cuda-graph") {
            options.use_cuda_graph = false;
        } else if (arg == "--no-prefix-reuse") {
            options.allow_prefix_reuse = false;
        } else if (arg == "--lm-head-draft") {
            options.speculative.proposal_head = ProposalHead::Optimized;
        } else if (arg == "--draft-confidence") {
            product::parse_draft_confidence(require_value("--draft-confidence"),
                                            options.speculative);
        } else if (arg == "--draft-window") {
            product::parse_draft_window(require_value("--draft-window"), options.speculative);
        } else if (arg == "--keep-awake-after-ms") {
            const int value = parse_nonnegative_int(require_value("--keep-awake-after-ms"),
                                                    "keep-awake-after-ms");
            if (value > kKeepAwakeMaxForMs) {
                throw std::invalid_argument("--keep-awake-after-ms must be in [0,600000]");
            }
            options.keep_awake_after_ms = static_cast<std::uint32_t>(value);
        } else if (arg == "--keep-awake-every-ms") {
            const int value = parse_nonnegative_int(require_value("--keep-awake-every-ms"),
                                                    "keep-awake-every-ms");
            if (value < kKeepAwakeMinEveryMs || value > kKeepAwakeMaxEveryMs) {
                throw std::invalid_argument("--keep-awake-every-ms must be in [10,60000]");
            }
            options.keep_awake_every_ms = static_cast<std::uint32_t>(value);
        } else if (arg == "--keep-awake-burst-ms") {
            const int value = parse_nonnegative_int(require_value("--keep-awake-burst-ms"),
                                                    "keep-awake-burst-ms");
            if (value < 1 || value > kKeepAwakeMaxBurstMs) {
                throw std::invalid_argument("--keep-awake-burst-ms must be in [1,1000]");
            }
            options.keep_awake_burst_ms = static_cast<std::uint32_t>(value);
        } else if (arg == "--rewrite-tail") {
            const int value = parse_nonnegative_int(require_value("--rewrite-tail"), "rewrite-tail");
            if (value > 4096) {
                throw std::invalid_argument("--rewrite-tail must be in [0,4096]");
            }
            options.context_cache.rewrite_tail_frontiers = static_cast<std::uint32_t>(value);
        } else if (arg == "--chat-template") {
            options.chat_template_path = require_value("--chat-template");
        } else if (arg == "--no-thinking") {
            options.enable_thinking = false;
        } else if (arg == "--preserve-thinking") {
            options.preserve_thinking = true;
        } else if (arg == "--cors") {
            options.enable_cors = true;
        } else if (arg == "--stream-tool-calls") {
            options.stream_tool_calls = true;
        } else if (arg == "--temperature") {
            options.sampling_overrides.temperature =
                parse_float_in(require_value("--temperature"), "temperature", 0.0f, 2.0f);
        } else if (arg == "--top-p") {
            options.sampling_overrides.top_p =
                parse_float_in(require_value("--top-p"), "top-p", 0.0f, 1.0f);
        } else if (arg == "--top-k") {
            const int top_k = parse_nonnegative_int(require_value("--top-k"), "top-k");
            if (top_k > 20) { throw std::invalid_argument("top-k must be in [0,20]"); }
            options.sampling_overrides.top_k = top_k;
        } else if (arg == "--min-p") {
            options.sampling_overrides.min_p =
                parse_float_in(require_value("--min-p"), "min-p", 0.0f, 1.0f);
        } else if (arg == "--presence-penalty") {
            options.sampling_overrides.presence_penalty = parse_float_in(
                require_value("--presence-penalty"), "presence-penalty", -2.0f, 2.0f);
        } else if (arg == "--frequency-penalty") {
            options.sampling_overrides.frequency_penalty = parse_float_in(
                require_value("--frequency-penalty"), "frequency-penalty", -2.0f, 2.0f);
        } else if (arg == "--seed") {
            options.sampling_overrides.seed = parse_u64(require_value("--seed"), "seed");
        } else if (arg == "--greedy") {
            options.greedy = true;
        } else if (arg == "--log-level") {
            options.log_level = product::parse_log_level(require_value("--log-level"));
        } else if (arg == "--cuda-sync") {
            const std::string mode = require_value("--cuda-sync");
            if (mode != "spin" && mode != "blocking" && mode != "yield" && mode != "auto") {
                throw std::invalid_argument("--cuda-sync must be spin, blocking, yield, or auto");
            }
            options.runtime_switches.cuda_sync = mode;
        } else if (arg == "--priority") {
            const std::string priority = require_value("--priority");
            if (priority != "high" && priority != "normal") {
                throw std::invalid_argument("--priority must be high or normal");
            }
            options.runtime_switches.high_priority = priority == "high";
        } else if (arg == "--no-thread-tuning") {
            options.runtime_switches.thread_tuning = false;
        } else if (arg == "--pin-ceiling-gib") {
            const std::uint64_t gib = parse_u64(require_value("--pin-ceiling-gib"), "pin-ceiling-gib");
            if (gib > (1ULL << 20)) { throw std::invalid_argument("--pin-ceiling-gib is out of range"); }
            options.runtime_switches.pin_ceiling_gib = gib;
        } else if (arg == "--decode-wait") {
            const std::string mode = require_value("--decode-wait");
            if (mode != "spin" && mode != "sleep" && mode != "block" && mode != "stock") {
                throw std::invalid_argument("--decode-wait must be spin, sleep, block, or stock");
            }
            options.runtime_switches.decode_wait = mode;
        } else if (arg == "--wake-margin-us") {
            const int margin = parse_nonnegative_int(require_value("--wake-margin-us"), "wake-margin-us");
            if (margin > 5000) { throw std::invalid_argument("--wake-margin-us must be in [0,5000]"); }
            options.runtime_switches.wake_margin_us = margin;
        } else if (arg == "--prefill-graph-max-tokens") {
            options.runtime_switches.prefill_graph_max_tokens = parse_nonnegative_int(
                require_value("--prefill-graph-max-tokens"), "prefill-graph-max-tokens");
        } else if (arg == "--prefill-graph-cache") {
            options.runtime_switches.prefill_graph_cache =
                parse_nonnegative_int(require_value("--prefill-graph-cache"), "prefill-graph-cache");
        } else if (arg == "--no-prefill-graphs") {
            options.runtime_switches.prefill_graphs_off = true;
        } else if (arg == "--expert-vram-gib") {
            const int gib = parse_nonnegative_int(require_value("--expert-vram-gib"), "expert-vram-gib");
            if (gib <= 0 || gib > 256) {
                throw std::invalid_argument("--expert-vram-gib must be in [1,256]");
            }
            options.runtime_switches.expert_vram_gib = gib;
        } else if (!product::parse_host_option(
                       arg, [&] { return require_value(argv[i]); }, options.host_residency,
                       kv_headroom_bytes)) {
            throw std::invalid_argument("unknown argument: " + arg);
        }
    }
    if (!kv_capacity_explicit) {
        options.kv_capacity = KvCapacityPolicy::explicit_capacity(options.max_context);
    }
    if (kv_headroom_bytes) {
        if (options.kv_capacity.mode != KvCapacityMode::Automatic) {
            throw std::invalid_argument("--kv-headroom-mib needs --kv-capacity auto");
        }
        options.kv_capacity = KvCapacityPolicy::automatic(*kv_headroom_bytes);
    }
    options.context_cache.enabled = options.allow_prefix_reuse;
    if (options.port <= 0 || options.port > 65535) {
        throw std::invalid_argument("--port must be in [1,65535]");
    }
    if (options.max_context == 0) { throw std::invalid_argument("--max-context must be positive"); }
    if (options.kv_capacity.mode == KvCapacityMode::Explicit &&
        options.kv_capacity.explicit_tokens < options.max_context) {
        throw std::invalid_argument("--kv-capacity must be at least --max-context");
    }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("--max-concurrency must be in [1,8]");
    }
    if (options.max_pending_requests == 0) {
        throw std::invalid_argument("--max-pending-requests must be positive");
    }
    if (options.pending_timeout_ms == 0) {
        throw std::invalid_argument("--pending-timeout-ms must be positive");
    }
    if (options.max_request_bytes == 0) {
        throw std::invalid_argument("--max-request-mib must be positive");
    }
    if (options.prefill_chunk == 0 || options.prefill_chunk % 128 != 0) {
        throw std::invalid_argument("--prefill-chunk must be a positive multiple of 128");
    }
    product::apply_speculative_cli_defaults(options.speculative);
    product::validate_speculative_cli_options(options.speculative);
    if (default_max_tokens_explicit) {
        if (options.default_max_tokens <= 0) {
            throw std::invalid_argument("--default-max-tokens must be positive");
        }
    }
    return options;
}

std::string resolve_public_model_id(const ServeOptions& options,
                                    std::string_view artifact_model_name) {
    if (options.model_id_override.has_value()) { return *options.model_id_override; }
    if (artifact_model_name.empty()) {
        throw std::logic_error("loaded artifact model name must not be empty");
    }
    return std::string(artifact_model_name);
}

} // namespace ninfer::serve
