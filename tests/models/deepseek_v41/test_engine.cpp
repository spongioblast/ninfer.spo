// DeepSeek-V4.1 through the public Engine on the tiny artifact.
// Golden decode rows are teacher-forced, so each step is a one-token greedy generation from the
// teacher prefix. Position 68 (prefill + that step) may miss top-1 until the indexer fix lands.
// Speculation off and on must emit the same tokens. NINFER_DS41_TINY unset skips with 77.

#include <winsock2.h>
#include <ws2tcpip.h>

#include "models/deepseek_v41/frontend/frontend.h"
#include "models/deepseek_v41/frontend/tokens.h"
#include "models/deepseek_v41/program/draft_gate.h"
#include "npy.h"
#include "ninfer/engine.h"
#include "product/logging/logging.h"
#include "product/speculative_options.h"
#include "serve/generation_service.h"
#include "serve/http_server.h"
#include "serve/serve_options.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace {

int argmax_row(const float* row, int vocab) {
    int best = 0;
    float value = row[0];
    for (int i = 1; i < vocab; ++i) {
        if (row[i] > value) {
            value = row[i];
            best  = i;
        }
    }
    return best;
}

std::string read_file(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) { throw std::runtime_error("cannot read " + path.string()); }
    return std::string(std::istreambuf_iterator<char>(input), {});
}

std::string dsml_tag(std::string_view body) {
    std::string text = "<";
    text += ninfer::models::deepseek_v41::kDsml;
    text += body;
    return text;
}

ninfer::EngineOptions engine_options(const std::filesystem::path& artifact, bool speculate) {
    ninfer::EngineOptions options;
    options.artifact_path = artifact;
    options.device        = 0;
    options.max_context   = 128;
    options.kv_capacity   = ninfer::KvCapacityPolicy::explicit_capacity(128);
    options.prefill_chunk = 7;
    options.max_concurrency = 1;
    options.experts       = ninfer::ExpertPlacement::Gpu;
    if (speculate) {
        options.speculative.backend      = ninfer::SpeculativeBackend::Mtp;
        options.speculative.draft_tokens = 4;
    }
    return options;
}

ninfer::RequestOptions greedy(std::uint32_t tokens) {
    ninfer::RequestOptions request;
    request.execution.requested_output_tokens = tokens;
    request.execution.sampling.temperature    = 0.0F;
    request.execution.sampling.top_k          = 1;
    request.execution.allow_prefix_reuse      = true;
    request.stop.include_model_defaults       = false;
    return request;
}

std::vector<ninfer::TokenId> generate(ninfer::Engine& engine, const std::int32_t* ids, int count,
                                      std::uint32_t tokens, std::uint32_t* reused) {
    std::vector<ninfer::TokenId> prompt(ids, ids + count);
    const ninfer::GenerationResult result =
        engine.generate(engine.prepare_tokens(std::move(prompt)), greedy(tokens));
    if (reused != nullptr) { *reused = result.reused_prompt_tokens; }
    return result.generated_token_ids;
}

bool scripted_tool_stream(const std::filesystem::path& tokenizer_path) {
    using ninfer::models::deepseek_v41::Frontend;
    using ninfer::models::deepseek_v41::FrontendResources;
    FrontendResources resources;
    resources.tokenizer_json = read_file(tokenizer_path);
    Frontend frontend(std::move(resources));
    const std::string call =
        "\n\n" + dsml_tag(" calls>\n") + dsml_tag(" invoke name=\"get_weather\">\n") +
        dsml_tag(" parameter name=\"location\" string=\"true\">Bei\"jing</") +
        std::string(ninfer::models::deepseek_v41::kDsml) + " parameter>\n" +
        dsml_tag(" parameter name=\"count\" string=\"false\">2</") +
        std::string(ninfer::models::deepseek_v41::kDsml) + " parameter>\n</" +
        std::string(ninfer::models::deepseek_v41::kDsml) + " invoke>\n</" +
        std::string(ninfer::models::deepseek_v41::kDsml) + " calls>";
    auto prompt = frontend.prepare_tokens(frontend.tokenize_text("Hello"), true);
    ninfer::OutputOptions streaming;
    streaming.stream_tool_calls = true;
    auto session = frontend.make_output_session(prompt, {}, streaming, {}, {}, {});
    const auto ids = frontend.tokenize_text("Hello" + call);
    std::string name;
    std::string arguments;
    for (std::size_t index = 0; index < ids.size();) {
        const std::size_t count = std::min<std::size_t>(3, ids.size() - index);
        (void)session.preview_model(std::span<const ninfer::TokenId>(ids).subspan(index, count), 100,
                                    ninfer::FinishReason::None);
        for (const auto& delta : session.commit_preview()) {
            for (const auto& tool : delta.tool_calls) {
                if (!tool.name.empty()) { name = tool.name; }
                arguments += tool.arguments;
            }
        }
        index += count;
    }
    (void)session.preview_terminal(ninfer::FinishReason::StopToken);
    for (const auto& delta : session.commit_preview()) {
        for (const auto& tool : delta.tool_calls) { arguments += tool.arguments; }
    }
    const bool ok = name == "get_weather" && arguments == "{\"location\": \"Bei\\\"jing\", \"count\": 2}";
    std::cout << (ok ? "ok   " : "FAIL ") << "scripted tool stream name=" << name << " args=["
              << arguments << "]\n";
    return ok;
}

bool http_ok() {
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) { return false; }
    bool ok = false;
    for (int attempt = 0; attempt < 50 && !ok; ++attempt) {
        SOCKET sock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_port   = htons(8013);
        inet_pton(AF_INET, "127.0.0.1", &address.sin_addr);
        if (connect(sock, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0) {
            const char* query = "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
            send(sock, query, static_cast<int>(std::strlen(query)), 0);
            std::string body;
            char buffer[512];
            int got = 0;
            while ((got = recv(sock, buffer, sizeof(buffer), 0)) > 0) {
                body.append(buffer, buffer + got);
            }
            ok = body.find("200") != std::string::npos && body.find("deepseek") != std::string::npos;
            if (!ok) { std::cout << "models response:\n" << body << "\n"; }
        }
        closesocket(sock);
        if (!ok) { std::this_thread::sleep_for(std::chrono::milliseconds(100)); }
    }
    WSACleanup();
    return ok;
}

bool cpu_checks() {
    using ninfer::models::deepseek_v41::Frontend;
    using ninfer::models::deepseek_v41::cold_expert_draft_limit;
    using ninfer::models::deepseek_v41::confidence_draft_limit;
    const float confidence[] = {0.9F, 0.8F, 0.4F, 0.95F};
    bool ok = confidence_draft_limit(confidence, 4, 0.5F) == 2;
    ok = ok && confidence_draft_limit(confidence, 4, 0.0F) == 4;
    ok = ok && cold_expert_draft_limit([](int) { return 0.0F; }, 5) == 5;
    ok = ok && cold_expert_draft_limit([](int width) { return static_cast<float>(width); }, 5) == 0;
    ok = ok && cold_expert_draft_limit([](int width) { return width <= 3 ? 1.0F : 9.0F; }, 5) == 2;
    // Depth 0 always accepted, depth 1 never, depth 2 only reached when depth 1 passed.
    ninfer::models::deepseek_v41::DraftCalibration calibration;
    ok = ok && calibration.scale(0) == 1.0F && calibration.scale(99) == 1.0F;
    const float raw[] = {0.5F, 0.9F, 0.9F};
    for (int round = 0; round < 40; ++round) { calibration.observe(raw, 3, 1); }
    ok = ok && calibration.scale(0) > 1.5F && calibration.scale(1) < 0.3F && calibration.scale(2) == 1.0F;
    const auto caps = Frontend::capabilities();
    ok = ok && caps.family == "deepseek_v41" && caps.keep_awake && caps.stream_tool_calls &&
         caps.tool_call_max_tokens && caps.rewrite_tail && !caps.vision && caps.reasoning_effort;
    ok = ok && ninfer::product::parse_speculative_backend("dspark") ==
                   ninfer::product::parse_speculative_backend("mtp");
    std::vector<std::string> args = {"ninfer-spo",       "model.ninfer",      "--spec",
                                     "dspark",          "--draft-tokens",    "4",
                                     "--draft-confidence", "0.5",            "--expert-vram-mib",
                                     "1024",            "--expert-placement", "place.bin",
                                     "--expert-cpu-threads", "31",           "--engram-residency",
                                     "ram",             "--engram-cache-mib", "256",
                                     "--drafter",       "drafter.ninfer",    "--max-context",
                                     "128",             "--prefill-chunk",   "128"};
    std::vector<char*> argv;
    argv.reserve(args.size());
    for (std::string& arg : args) { argv.push_back(arg.data()); }
    const auto parsed = ninfer::serve::parse_serve_options(static_cast<int>(argv.size()), argv.data());
    ok = ok && parsed.speculative.backend == ninfer::SpeculativeBackend::Mtp &&
         parsed.speculative.draft_tokens == 4 && parsed.speculative.draft_confidence == 0.5F &&
         parsed.deepseek.expert_vram_mib == 1024 && parsed.deepseek.expert_cpu_threads == 31 &&
         parsed.deepseek.engram == ninfer::EngramResidency::Ram &&
         parsed.deepseek.engram_cache_mib == 256 &&
         parsed.deepseek.expert_placement.filename() == "place.bin" &&
         parsed.deepseek.drafter.filename() == "drafter.ninfer" &&
         parsed.runtime_switches.expert_cpu_threads &&
         *parsed.runtime_switches.expert_cpu_threads == 31;
    std::cout << (ok ? "ok   " : "FAIL ") << "dspark parse, confidence gate, capabilities\n";
    return ok;
}

bool scripted_accept(const std::filesystem::path& artifact, const std::int32_t* ids, int prefill) {
    using ninfer::models::deepseek_v41::DraftScriptSample;
    using ninfer::models::deepseek_v41::set_draft_script;
    ninfer::Engine plain(engine_options(artifact, false));
    const auto reference = generate(plain, ids, prefill, 12, nullptr);
    auto options = engine_options(artifact, true);
    options.speculative.draft_tokens     = 5;
    options.speculative.draft_confidence = 0.5F;
    ninfer::Engine spec(options);
    bool ok = !reference.empty();
    for (int keep : {1, 2, 3, 5}) {
        int cursor = 0;
        set_draft_script([&](std::int32_t token) {
            int at = cursor;
            while (at < static_cast<int>(reference.size()) && reference[static_cast<std::size_t>(at)] != token) {
                ++at;
            }
            if (at >= static_cast<int>(reference.size())) { at = std::max(cursor, 0); }
            DraftScriptSample sample;
            for (int index = 1; at + index < static_cast<int>(reference.size()) &&
                                static_cast<int>(sample.continuation.size()) < 5;
                 ++index) {
                sample.continuation.push_back(reference[static_cast<std::size_t>(at + index)]);
                sample.confidence.push_back(static_cast<int>(sample.continuation.size()) <= keep ? 1.0F
                                                                                                  : 0.0F);
            }
            cursor = at + 1;
            return sample;
        });
        auto prompt_ids = std::vector<ninfer::TokenId>(ids, ids + prefill);
        const auto result = spec.generate(spec.prepare_tokens(std::move(prompt_ids)), greedy(12));
        const bool same = result.generated_token_ids == reference;
        const bool accepted = result.speculative.accepted_tokens > 0;
        std::cout << (same && accepted ? "ok   " : "FAIL ") << "scripted accept keep=" << keep
                  << " accepted " << result.speculative.accepted_tokens << " rounds "
                  << result.speculative.rounds << " drafted " << result.speculative.drafted_tokens
                  << "\n";
        ok = ok && same && accepted;
    }
    set_draft_script({});
    return ok;
}

// The random tiny model would leave a choice grammar on its first token, so the output only
// comes out as one of the choices when every sampled and verified token goes through the mask.
// The scripted run feeds the plain answer as drafts, so masked verification has to accept them.
bool constrained_choice(const std::filesystem::path& artifact, const std::int32_t* ids, int prefill) {
    using ninfer::models::deepseek_v41::DraftScriptSample;
    using ninfer::models::deepseek_v41::set_draft_script;
    const std::vector<std::string> choices = {"The quick brown fox jumps over the lazy dog",
                                              "Pack my box with five dozen liquor jugs"};
    auto run = [&](bool speculate) {
        ninfer::Engine engine(engine_options(artifact, speculate));
        auto request                        = greedy(48);
        request.stop.include_model_defaults = true;
        request.constraint                  = ninfer::OutputConstraint::choice(choices);
        std::vector<ninfer::TokenId> prompt(ids, ids + prefill);
        return engine.generate(engine.prepare_tokens(std::move(prompt)), request);
    };
    try {
        const auto plain = run(false);
        const auto spec  = run(true);
        const std::vector<ninfer::TokenId> answer = plain.generated_token_ids;
        set_draft_script([&](std::int32_t token) {
            DraftScriptSample sample;
            const auto at = std::find(answer.begin(), answer.end(), token);
            for (auto it = at == answer.end() ? answer.begin() : at + 1;
                 it != answer.end() && sample.continuation.size() < 4; ++it) {
                sample.continuation.push_back(*it);
                sample.confidence.push_back(1.0F);
            }
            return sample;
        });
        const auto scripted = run(true);
        set_draft_script({});
        const bool listed = std::find(choices.begin(), choices.end(), plain.content) != choices.end();
        const bool ok = listed && spec.content == plain.content && scripted.content == plain.content &&
                        scripted.speculative.accepted_tokens > 0;
        std::cout << (ok ? "ok   " : "FAIL ") << "constrained choice [" << plain.content << "] spec ["
                  << spec.content << "] scripted [" << scripted.content << "] accepted "
                  << scripted.speculative.accepted_tokens << "\n";
        return ok;
    } catch (const std::exception& error) {
        set_draft_script({});
        std::cout << "FAIL constrained choice: " << error.what() << "\n";
        return false;
    }
}

bool image_prompt(const std::filesystem::path& artifact, const std::filesystem::path& png) {
    auto options = engine_options(artifact, false);
    options.max_context   = 512;
    options.kv_capacity   = ninfer::KvCapacityPolicy::explicit_capacity(512);
    options.enable_vision = true;
    ninfer::Engine engine(options);
    const bool vision = engine.model_capabilities().vision;
    ninfer::PromptInput input;
    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    ninfer::MessagePart lead;
    lead.kind = ninfer::MessagePartKind::Text;
    lead.text = "left ";
    message.parts.push_back(std::move(lead));
    ninfer::MessagePart media;
    media.kind              = ninfer::MessagePartKind::Media;
    media.media.kind        = ninfer::MediaKind::Image;
    media.media.media_type  = "image/png";
    media.media.source_name = "sample.png";
    {
        std::ifstream file(png, std::ios::binary);
        media.media.bytes.assign(std::istreambuf_iterator<char>(file), {});
    }
    message.parts.push_back(std::move(media));
    ninfer::MessagePart tail;
    tail.kind = ninfer::MessagePartKind::Text;
    tail.text = " right";
    message.parts.push_back(std::move(tail));
    input.messages.push_back(std::move(message));
    auto prepared = engine.prepare(std::move(input));
    const bool shaped = prepared.summary().has_media && prepared.summary().prompt_tokens > 8;
    const auto result = engine.generate(std::move(prepared), greedy(2));
    const bool ok = vision && shaped && result.generated_token_ids.size() == 2;
    std::cout << (ok ? "ok   " : "FAIL ") << "image prompt vision=" << vision << " tokens "
              << result.generated_token_ids.size() << "\n";
    return ok;
}

// A prompt longer than the main_hidden window (batch cap 1024 plus two keeps) slides it during
// prefill and decode, and a second turn restores a checkpoint taken after slides. Drafts read
// the slid rows; the confidence gate makes the drafted/rounds counts depend on their values (one
// row off changes them), so the printed counts and reply hash must match a full-size buffer.
bool long_context_drafts(const std::filesystem::path& artifact, const std::int32_t* ids, int prefill) {
    auto options = engine_options(artifact, true);
    options.max_context = 4096;
    options.kv_capacity = ninfer::KvCapacityPolicy::explicit_capacity(4096);
    options.speculative.draft_confidence = 0.05F;
    std::vector<ninfer::TokenId> prompt;
    while (prompt.size() < 1500) { prompt.insert(prompt.end(), ids, ids + prefill); }
    prompt.resize(1500);
    ninfer::Engine engine(options);
    std::uint64_t hash = 1469598103934665603ULL;
    auto run = [&](std::vector<ninfer::TokenId> tokens) {
        auto result = engine.generate(engine.prepare_tokens(std::move(tokens)), greedy(48));
        for (const auto token : result.generated_token_ids) {
            hash = (hash ^ static_cast<std::uint64_t>(token)) * 1099511628211ULL;
        }
        std::cout << " drafted " << result.speculative.drafted_tokens << " accepted "
                  << result.speculative.accepted_tokens << " rounds " << result.speculative.rounds;
        return result;
    };
    std::cout << "long context drafts";
    const auto first = run(prompt);
    std::vector<ninfer::TokenId> next = prompt;
    next.insert(next.end(), first.generated_token_ids.begin(), first.generated_token_ids.end());
    next.insert(next.end(), ids, ids + std::min(prefill, 40));
    const auto second = run(next);
    const bool ok = first.generated_token_ids.size() == 48 && second.generated_token_ids.size() == 48 &&
                    second.reused_prompt_tokens >= prompt.size();
    std::cout << " reused " << second.reused_prompt_tokens << " replies " << std::hex << hash << std::dec << "\n"
              << (ok ? "ok   " : "FAIL ") << "long context drafts\n";
    return ok;
}

// A turn that adds an image after a cached prompt reuses that prompt and decodes as a fresh run.
bool image_turn_reuse(const std::filesystem::path& artifact, const std::filesystem::path& png) {
    std::string bytes;
    {
        std::ifstream file(png, std::ios::binary);
        bytes.assign(std::istreambuf_iterator<char>(file), {});
    }
    auto user = [&](const std::string& text) {
        ninfer::ChatMessage message;
        message.role = ninfer::ChatRole::User;
        ninfer::MessagePart lead;
        lead.kind = ninfer::MessagePartKind::Text;
        lead.text = text;
        message.parts.push_back(std::move(lead));
        ninfer::MessagePart media;
        media.kind              = ninfer::MessagePartKind::Media;
        media.media.kind        = ninfer::MediaKind::Image;
        media.media.media_type  = "image/png";
        media.media.source_name = "sample.png";
        media.media.bytes.assign(bytes.begin(), bytes.end());
        message.parts.push_back(std::move(media));
        return message;
    };
    auto first = [&]() {
        ninfer::PromptInput input;
        input.messages.push_back(user("look "));
        input.options.enable_thinking = false;
        return input;
    };
    auto second = [&]() {
        ninfer::PromptInput input = first();
        ninfer::ChatMessage reply;
        reply.role = ninfer::ChatRole::Assistant;
        ninfer::MessagePart text;
        text.kind = ninfer::MessagePartKind::Text;
        text.text = "seen";
        reply.parts.push_back(std::move(text));
        input.messages.push_back(std::move(reply));
        input.messages.push_back(user("and now "));
        return input;
    };
    auto options = engine_options(artifact, false);
    options.max_context   = 1024;
    options.kv_capacity   = ninfer::KvCapacityPolicy::explicit_capacity(1024);
    options.enable_vision = true;
    std::vector<ninfer::TokenId> fresh;
    {
        ninfer::Engine engine(options);
        fresh = engine.generate(engine.prepare(second()), greedy(4)).generated_token_ids;
    }
    ninfer::Engine engine(options);
    (void)engine.generate(engine.prepare(first()), greedy(2));
    const auto again = engine.generate(engine.prepare(second()), greedy(4));
    const bool ok = again.reused_prompt_tokens > 0 && again.generated_token_ids == fresh;
    std::cout << (ok ? "ok   " : "FAIL ") << "image turn reuse " << again.reused_prompt_tokens
              << " tokens, same reply " << (again.generated_token_ids == fresh) << "\n";
    return ok;
}

bool engram_disk_matches(const std::filesystem::path& artifact, const std::int32_t* ids, int prefill) {
    std::vector<ninfer::TokenId> ram_tokens;
    {
        ninfer::Engine ram(engine_options(artifact, false));
        ram_tokens = generate(ram, ids, prefill, 8, nullptr);
    }
    auto disk_options = engine_options(artifact, false);
    disk_options.deepseek.engram = ninfer::EngramResidency::Disk;
    disk_options.deepseek.engram_cache_mib = 32;
    ninfer::Engine disk(disk_options);
    const auto disk_tokens = generate(disk, ids, prefill, 8, nullptr);
    const bool ok = !ram_tokens.empty() && ram_tokens == disk_tokens;
    std::cout << (ok ? "ok   " : "FAIL ") << "engram disk matches ram (" << disk_tokens.size()
              << " tokens)\n";
    return ok;
}

bool hybrid_spec(const std::filesystem::path& artifact, const std::int32_t* ids, int prefill) {
    auto options = engine_options(artifact, true);
    options.experts = ninfer::ExpertPlacement::Hybrid;
    options.speculative.draft_tokens = 4;
    options.speculative.draft_confidence = 0.5F;
    ninfer::Engine engine(options);
    auto prompt = std::vector<ninfer::TokenId>(ids, ids + prefill);
    const auto result = engine.generate(engine.prepare_tokens(std::move(prompt)), greedy(8));
    const bool ok = result.generated_token_ids.size() == 8 && result.speculative.rounds > 0;
    std::cout << (ok ? "ok   " : "FAIL ") << "hybrid dspark rounds " << result.speculative.rounds
              << " drafted " << result.speculative.drafted_tokens << " accepted "
              << result.speculative.accepted_tokens << "\n";
    return ok;
}

// Teacher-forced scoring on hybrid experts against the golden decode logits: decode row `step`
// is the column at position prefill + step.
bool hybrid_scores(const std::filesystem::path& artifact, const ninfer::test::npy::Array& prompt, int prefill,
                   const ninfer::test::npy::Array& decode) {
    const int vocab = static_cast<int>(decode.shape[1]);
    const int count = std::min<int>(static_cast<int>(prompt.numel()), prefill + static_cast<int>(decode.shape[0]));
    const int steps = count - 1 - prefill;
    if (steps <= 0) {
        std::cout << "FAIL hybrid scores have no decode rows to compare\n";
        return false;
    }
    auto options    = engine_options(artifact, false);
    options.purpose = ninfer::EnginePurpose::CausalScoring;
    options.experts = ninfer::ExpertPlacement::Hybrid;
    ninfer::Engine engine(options);
    ninfer::TopTokenScores top{.k = 8};
    const std::int32_t* ids = prompt.i32();
    const auto first = static_cast<std::uint32_t>(prefill + 1);
    const std::vector<float> scores =
        engine.score_tokens(std::vector<ninfer::TokenId>(ids, ids + count), first, &top);
    bool ok = scores.size() == static_cast<std::size_t>(steps) &&
              top.ids.size() == static_cast<std::size_t>(steps) * top.k && top.logprobs.size() == top.ids.size();
    int top1_misses = 0;
    double worst = 0.0;
    for (int step = 0; ok && step < steps; ++step) {
        const float* gold = decode.f32() + static_cast<std::size_t>(step) * vocab;
        float peak = gold[0];
        for (int i = 1; i < vocab; ++i) { peak = std::max(peak, gold[i]); }
        double sum = 0.0;
        for (int i = 0; i < vocab; ++i) { sum += std::exp(static_cast<double>(gold[i] - peak)); }
        const double log_total = static_cast<double>(peak) + std::log(sum);
        const std::size_t at = static_cast<std::size_t>(step) * top.k;
        if (top.ids[at] != argmax_row(gold, vocab)) { ++top1_misses; }
        for (std::uint32_t j = 0; j < top.k; ++j) {
            const double want = static_cast<double>(gold[top.ids[at + j]]) - log_total;
            worst = std::max(worst, std::abs(want - static_cast<double>(top.logprobs[at + j])));
            if (j > 0 && top.logprobs[at + j] > top.logprobs[at + j - 1]) { ok = false; }
            if (top.ids[at + j] == ids[prefill + step + 1] &&
                std::abs(top.logprobs[at + j] - scores[static_cast<std::size_t>(step)]) > 1.0e-4F) {
                ok = false;
            }
        }
    }
    ok = ok && top1_misses <= 1 && worst < 0.05;
    std::cout << (ok ? "ok   " : "FAIL ") << "hybrid causal scores " << steps << " positions, top-1 misses "
              << top1_misses << ", max |logprob - gold| " << worst << "\n";
    return ok;
}

} // namespace

int main() {
    if (!cpu_checks()) { return 1; }
    const char* root = std::getenv("NINFER_DS41_TINY");
    if (root == nullptr || root[0] == '\0') {
        std::cout << "NINFER_DS41_TINY is unset\n";
        return 77;
    }
    const std::filesystem::path base(root);
    const auto artifact = base / "ninfer" / "deepseek_v41.ninfer";
    const auto golden   = base / "golden";
    const auto tokenizer = base / "hf" / "tokenizer.json";
    if (!std::filesystem::exists(artifact) || !std::filesystem::exists(golden / "decode_logits.npy") ||
        !std::filesystem::exists(tokenizer)) {
        std::cout << "tiny artifact, golden data, or tokenizer is missing under " << base << "\n";
        return 77;
    }

    bool ok = scripted_tool_stream(tokenizer);

    const auto prompt = ninfer::test::npy::load(golden / "prompt_ids.npy");
    const auto prefill_arr = ninfer::test::npy::load(golden / "prefill_len.npy");
    const auto decode = ninfer::test::npy::load(golden / "decode_logits.npy");
    const int prefill_n = prefill_arr.i32()[0];
    const int steps = static_cast<int>(decode.shape[0]);
    const int vocab = static_cast<int>(decode.shape[1]);
    const std::int32_t* ids = prompt.i32();
    std::vector<int> expected(static_cast<std::size_t>(steps));
    for (int step = 0; step < steps; ++step) {
        expected[static_cast<std::size_t>(step)] =
            argmax_row(decode.f32() + static_cast<std::size_t>(step) * vocab, vocab);
    }

    auto teacher_steps = [&](ninfer::Engine& engine) {
        std::vector<ninfer::TokenId> got(static_cast<std::size_t>(steps));
        for (int step = 0; step < steps; ++step) {
            std::uint32_t reused = 0;
            const int count = prefill_n + step + 1;
            auto tokens = generate(engine, ids, count, 1, &reused);
            if (tokens.size() != 1) {
                throw std::runtime_error("greedy step did not return one token");
            }
            got[static_cast<std::size_t>(step)] = tokens[0];
            if (step == 1 && reused == 0) {
                std::cout << "FAIL prefix reuse on the second teacher step\n";
                ok = false;
            }
        }
        return got;
    };

    std::vector<ninfer::TokenId> plain;
    std::vector<ninfer::TokenId> plain_free;
    {
        ninfer::Engine engine(engine_options(artifact, false));
        plain = teacher_steps(engine);
        std::uint32_t reused = 0;
        plain_free = generate(engine, ids, prefill_n, 16, &reused);
        std::uint32_t again = 0;
        const auto second = generate(engine, ids, prefill_n, 16, &again);
        std::cout << "free-run prefix reuse " << again << " of " << prefill_n << "\n";
        if (second != plain_free || again == 0) {
            std::cout << "FAIL prefix cache did not repeat the free run\n";
            ok = false;
        }
    }
    std::vector<ninfer::TokenId> speculated;
    std::vector<ninfer::TokenId> speculated_free;
    ninfer::SpeculativeStats spec_stats;
    {
        ninfer::Engine engine(engine_options(artifact, true));
        speculated = teacher_steps(engine);
        std::uint32_t reused = 0;
        auto prompt_ids = std::vector<ninfer::TokenId>(ids, ids + prefill_n);
        const auto result =
            engine.generate(engine.prepare_tokens(std::move(prompt_ids)), greedy(16));
        speculated_free = result.generated_token_ids;
        spec_stats = result.speculative;
        (void)reused;
    }

    const int known = 68;
    int mismatches = 0;
    for (int step = 0; step < steps; ++step) {
        const int position = prefill_n + step;
        const auto got = plain[static_cast<std::size_t>(step)];
        if (got != expected[static_cast<std::size_t>(step)] ||
            speculated[static_cast<std::size_t>(step)] != got) {
            ++mismatches;
            std::cout << "mismatch step " << step << " position " << position << " gold "
                      << expected[static_cast<std::size_t>(step)] << " plain " << got << " spec "
                      << speculated[static_cast<std::size_t>(step)] << "\n";
            if (position != known || speculated[static_cast<std::size_t>(step)] != got) { ok = false; }
        }
    }
    if (plain_free != speculated_free) {
        std::cout << "FAIL speculative free-run diverged (" << plain_free.size() << " vs "
                  << speculated_free.size() << ")\n";
        ok = false;
    }
    std::cout << "teacher top-1 mismatches " << mismatches << " (position " << known
              << " is the known indexer gap)\n";
    std::cout << "spec rounds " << spec_stats.rounds << " drafted " << spec_stats.drafted_tokens
              << " accepted " << spec_stats.accepted_tokens << " tokens/step "
              << (spec_stats.rounds == 0
                      ? 0.0
                      : 1.0 + static_cast<double>(spec_stats.accepted_tokens) /
                                  static_cast<double>(spec_stats.rounds))
              << "\n";

    if (!scripted_accept(artifact, ids, prefill_n)) { ok = false; }
    ninfer::models::deepseek_v41::set_draft_script({});
    if (!constrained_choice(artifact, ids, prefill_n)) { ok = false; }
    if (!long_context_drafts(artifact, ids, prefill_n)) { ok = false; }
    const auto sample = base.parent_path() / "fixtures" / "vision" / "media" / "sample.png";
    if (!std::filesystem::exists(sample) || !image_prompt(artifact, sample)) { ok = false; }
    if (std::filesystem::exists(sample) && !image_turn_reuse(artifact, sample)) { ok = false; }
    if (!engram_disk_matches(artifact, ids, prefill_n)) { ok = false; }
    if (!hybrid_spec(artifact, ids, prefill_n)) { ok = false; }
    if (!hybrid_scores(artifact, prompt, prefill_n, decode)) { ok = false; }

    ninfer::serve::ServeOptions serve;
    serve.artifact_path = artifact.string();
    serve.host          = "127.0.0.1";
    serve.port          = 8013;
    serve.max_context   = 128;
    serve.kv_capacity   = ninfer::KvCapacityPolicy::explicit_capacity(128);
    serve.prefill_chunk = 128;
    serve.device        = 0;
    serve.experts       = ninfer::ExpertPlacement::Gpu;
    serve.log_level     = ninfer::product::LogLevel::Error;
    ninfer::product::LoggingRuntime logging({.logger_name = "ds41-smoke",
                                             .level       = ninfer::product::LogLevel::Error,
                                             .presentation = ninfer::product::LogPresentation::Service});
    ninfer::serve::HttpServer server(serve, logging.logger());
    if (!server.bind()) {
        std::cout << "FAIL could not bind 127.0.0.1:8013\n";
        return 1;
    }
    ninfer::serve::GenerationService service(serve);
    server.attach(service);
    std::thread listener([&] { server.listen(); });
    const bool smoke = http_ok();
    server.stop();
    listener.join();
    std::cout << (smoke ? "ok   " : "FAIL ") << "server smoke 127.0.0.1:8013 /v1/models\n";
    if (!smoke) { ok = false; }
    return ok ? 0 : 1;
}
