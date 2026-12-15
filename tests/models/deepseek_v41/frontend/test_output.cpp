#include "models/deepseek_v41/frontend/frontend.h"
#include "models/deepseek_v41/frontend/tokens.h"
#include "models/deepseek_v41/frontend/tokenizer.h"
#include "models/deepseek_v41/frontend/tool_parser.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ninfer::FinishReason;
using ninfer::OutputChannel;
using ninfer::OutputOptions;
using ninfer::StopPolicy;
using ninfer::ThinkingControlOptions;
using ninfer::TokenId;
using ninfer::ToolCallTokenLimit;
using ninfer::ToolChoice;
using ninfer::ToolChoiceMode;
using ninfer::models::deepseek_v41::DsmlParser;
using ninfer::models::deepseek_v41::Frontend;
using ninfer::models::deepseek_v41::FrontendResources;
using ninfer::models::deepseek_v41::MarkerIds;
using ninfer::models::deepseek_v41::OutputPiece;
using ninfer::models::deepseek_v41::Tokenizer;
using ninfer::models::deepseek_v41::kDsml;
using ninfer::runtime::ContinuationAction;

std::string read_file(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) { throw std::runtime_error("cannot read " + path.string()); }
    return std::string(std::istreambuf_iterator<char>(input), {});
}

int fail(const std::string& message) {
    std::cerr << message << '\n';
    return 1;
}

std::string tag(std::string_view body) {
    std::string text = "<";
    text += kDsml;
    text += body;
    return text;
}

struct Collected {
    std::string content;
    std::string reasoning;
    std::string arguments;
    std::string name;
};

void absorb(Collected& out, const ninfer::models::deepseek_v41::ParserUpdate& update) {
    out.content += update.content;
    out.reasoning += update.reasoning;
    for (const auto& delta : update.deltas) {
        if (!delta.name.empty() && out.name.empty()) { out.name = delta.name; }
        out.arguments += delta.arguments;
    }
}

Collected feed_pieces(DsmlParser& parser, const std::vector<OutputPiece>& pieces, bool finish) {
    Collected out;
    for (const auto& piece : pieces) { absorb(out, parser.feed(piece)); }
    if (finish) { absorb(out, parser.finish()); }
    return out;
}

std::vector<OutputPiece> pieces_of(const Tokenizer& tokenizer, const MarkerIds& markers,
                                   std::string_view text) {
    std::vector<OutputPiece> pieces;
    for (const TokenId id : tokenizer.encode(text)) {
        OutputPiece piece;
        piece.dsml      = id == markers.dsml;
        piece.think_end = id == markers.think_end;
        piece.bytes     = std::string(tokenizer.token_bytes(id));
        pieces.push_back(std::move(piece));
    }
    return pieces;
}

std::vector<OutputPiece> explode(const std::vector<OutputPiece>& pieces, std::size_t width) {
    std::vector<OutputPiece> out;
    for (const OutputPiece& piece : pieces) {
        if (piece.dsml || piece.think_end || piece.bytes.size() <= width) {
            out.push_back(piece);
            continue;
        }
        for (std::size_t index = 0; index < piece.bytes.size(); index += width) {
            OutputPiece part;
            part.bytes = piece.bytes.substr(index, width);
            out.push_back(std::move(part));
        }
    }
    return out;
}

std::vector<OutputPiece> plain_bytes(std::string_view text, std::size_t width) {
    std::vector<OutputPiece> pieces;
    for (std::size_t index = 0; index < text.size(); index += width) {
        OutputPiece piece;
        piece.bytes = std::string(text.substr(index, width));
        pieces.push_back(std::move(piece));
    }
    return pieces;
}

} // namespace

int main() {
    const Tokenizer tokenizer(read_file(std::filesystem::path(NINFER_DEEPSEEK_OFFICIAL) /
                                        "tokenizer.json"));
    const auto markers = MarkerIds::resolve(tokenizer);
    const std::string weather =
        "\n\n" + tag(" calls>\n") + tag(" invoke name=\"get_weather\">\n") +
        tag(" parameter name=\"location\" string=\"true\">Bei\"jing</") + std::string(kDsml) +
        " parameter>\n" + tag(" parameter name=\"count\" string=\"false\">2</") +
        std::string(kDsml) + " parameter>\n</" + std::string(kDsml) + " invoke>\n</" +
        std::string(kDsml) + " calls>";

    DsmlParser streamed(false, true, true);
    auto got = feed_pieces(streamed, pieces_of(tokenizer, markers, "Hello" + weather), true);
    if (got.content != "Hello" || got.name != "get_weather" ||
        got.arguments != "{\"location\": \"Bei\\\"jing\", \"count\": 2}") {
        return fail("single call content=[" + got.content + "] name=" + got.name + " args=[" +
                    got.arguments + "]");
    }
    const auto taken = streamed.take_calls();
    if (taken.size() != 1 || taken[0].arguments_json != got.arguments) { return fail("taken call"); }

    const std::string second =
        "\n\n" + tag(" calls>\n") + tag(" invoke name=\"one\">\n</") + std::string(kDsml) +
        " invoke>\n" + tag(" invoke name=\"two\">\n") +
        tag(" parameter name=\"n\" string=\"false\">1</") + std::string(kDsml) +
        " parameter>\n</" + std::string(kDsml) + " invoke>\n</" + std::string(kDsml) + " calls>";
    DsmlParser multi(false, true, true);
    std::vector<std::string> names;
    std::vector<std::string> args;
    auto take_delta = [&](const ninfer::models::deepseek_v41::ParserUpdate& update) {
        for (const auto& delta : update.deltas) {
            if (!delta.name.empty()) {
                names.push_back(delta.name);
                args.emplace_back();
            }
            if (!args.empty()) { args.back() += delta.arguments; }
        }
    };
    for (const auto& piece : pieces_of(tokenizer, markers, second)) { take_delta(multi.feed(piece)); }
    take_delta(multi.finish());
    if (names.size() != 2 || names[0] != "one" || names[1] != "two" || args[0] != "{}" ||
        args[1] != "{\"n\": 1}") {
        return fail("multiple calls");
    }

    const std::string body = tag(" invoke name=\"lookup\">\n") +
                             tag(" parameter name=\"q\" string=\"true\">abcdef</") +
                             std::string(kDsml) + " parameter>\n</" + std::string(kDsml) + " invoke>";
    const auto body_pieces = pieces_of(tokenizer, markers, body);
    for (std::size_t width = 1; width <= 5; ++width) {
        DsmlParser parser(false, true, true);
        parser.begin_region();
        got = feed_pieces(parser, explode(body_pieces, width), true);
        if (got.name != "lookup" || got.arguments != "{\"q\": \"abcdef\"}") {
            return fail("split width " + std::to_string(width) + " name=" + got.name +
                        " args=" + got.arguments);
        }
    }

    DsmlParser thinking(true, true, true);
    std::vector<OutputPiece> lead = pieces_of(tokenizer, markers, "plan the call");
    OutputPiece end;
    end.think_end = true;
    end.bytes     = "</think>";
    lead.push_back(end);
    auto tail = pieces_of(tokenizer, markers, weather);
    lead.insert(lead.end(), tail.begin(), tail.end());
    got = feed_pieces(thinking, lead, true);
    if (got.reasoning != "plan the call" || got.name != "get_weather" || !got.content.empty()) {
        return fail("think+call reasoning=[" + got.reasoning + "] content=[" + got.content + "]");
    }

    DsmlParser look(true, true, true);
    OutputPiece spelled;
    spelled.bytes = "</think>";
    got           = feed_pieces(look, {spelled}, false);
    if (!look.in_reasoning() || got.reasoning != "</think>") {
        return fail("lookalike think end closed reasoning");
    }
    const std::string fake = tag(" calls>");
    DsmlParser plain(false, true, true);
    got = feed_pieces(plain, plain_bytes(fake, 1), true);
    if (!plain.take_calls().empty() || got.content != fake) { return fail("injected opener"); }

    DsmlParser buried(false, true, true);
    buried.begin_forced("lookup");
    const std::string lookalike = tag(" calls>");
    std::vector<OutputPiece> buried_pieces = plain_bytes(tag(" parameter name=\"q\" string=\"true\">a"), 3);
    auto middle = plain_bytes(lookalike + "b</", 2);
    buried_pieces.insert(buried_pieces.end(), middle.begin(), middle.end());
    OutputPiece dsml;
    dsml.dsml  = true;
    dsml.bytes = std::string(kDsml);
    buried_pieces.push_back(dsml);
    auto closer = plain_bytes(" parameter>\n</", 4);
    buried_pieces.insert(buried_pieces.end(), closer.begin(), closer.end());
    buried_pieces.push_back(dsml);
    auto invoke_end = plain_bytes(" invoke>", 3);
    buried_pieces.insert(buried_pieces.end(), invoke_end.begin(), invoke_end.end());
    got = feed_pieces(buried, buried_pieces, true);
    const std::string expected_args = std::string("{\"q\": \"a") + lookalike + "b\"}";
    if (buried.take_calls().size() != 1 || got.arguments != expected_args) {
        return fail("marker text inside arguments: [" + got.arguments + "]");
    }

    DsmlParser truncated(false, true, true);
    truncated.begin_region();
    const std::string partial = tag(" invoke name=\"lookup\">\n") +
                                tag(" parameter name=\"q\" string=\"true\">abc");
    got = feed_pieces(truncated, pieces_of(tokenizer, markers, partial), true);
    if (got.name != "lookup" || got.arguments.empty() || got.arguments.back() != ',') {
        return fail("truncated tail [" + got.arguments + "]");
    }
    if (truncated.diagnostics().fallback_reason !=
        ninfer::ToolCallParseFallbackReason::MalformedStructure) {
        return fail("truncated diagnostic");
    }

    DsmlParser unsent(false, true, true);
    unsent.begin_region();
    got = feed_pieces(unsent, pieces_of(tokenizer, markers, tag(" inv")), true);
    if (!unsent.take_calls().empty() || got.content.find("inv") == std::string::npos) {
        return fail("unterminated call was not restored");
    }

    FrontendResources resources;
    resources.tokenizer_json =
        read_file(std::filesystem::path(NINFER_DEEPSEEK_OFFICIAL) / "tokenizer.json");
    Frontend frontend(std::move(resources));
    auto prompt = frontend.prepare_tokens(tokenizer.encode("Hello"), true);
    OutputOptions streaming;
    streaming.stream_tool_calls = true;
    auto live = frontend.make_output_session(prompt, StopPolicy{}, streaming, {}, {}, {});
    const auto ids = tokenizer.encode("Hello" + weather);
    Collected live_text;
    for (std::size_t index = 0; index < ids.size();) {
        const std::size_t count = std::min<std::size_t>(3, ids.size() - index);
        const auto step = live.preview_model(std::span<const TokenId>(ids).subspan(index, count),
                                             100, FinishReason::None);
        (void)step;
        for (const auto& delta : live.commit_preview()) {
            if (delta.channel == OutputChannel::Content) { live_text.content += delta.text; }
            for (const auto& call : delta.tool_calls) {
                if (!call.name.empty()) { live_text.name = call.name; }
                live_text.arguments += call.arguments;
            }
        }
        index += count;
    }
    const auto ended = live.preview_terminal(FinishReason::StopToken);
    (void)ended;
    for (const auto& delta : live.commit_preview()) {
        if (delta.channel == OutputChannel::Content) { live_text.content += delta.text; }
        for (const auto& call : delta.tool_calls) { live_text.arguments += call.arguments; }
    }
    if (live_text.content != "Hello" || live_text.name != "get_weather" ||
        live_text.arguments != "{\"location\": \"Bei\\\"jing\", \"count\": 2}") {
        return fail("session stream content=[" + live_text.content + "] args=[" +
                    live_text.arguments + "]");
    }

    OutputOptions limited;
    limited.stream_tool_calls = true;
    limited.tool_call_limit   = ToolCallTokenLimit{.inside = 4, .outside = 8};
    auto limited_prompt = frontend.prepare_tokens(tokenizer.encode("Hello"), true);
    auto limited_session =
        frontend.make_output_session(limited_prompt, StopPolicy{}, limited, {}, {}, {});
    const auto call_ids = tokenizer.encode(weather);
    const auto decision = limited_session.preview_model(call_ids, 100, FinishReason::OutputLimit);
    if (decision.finish_reason != FinishReason::OutputLimit || decision.accepted_tokens == 0 ||
        decision.accepted_tokens >= call_ids.size()) {
        return fail("tool token limit did not stop");
    }

    auto thinking_prompt = frontend.prepare_tokens({markers.think_start}, true);
    ThinkingControlOptions budget;
    budget.budget = 1;
    auto thinking_session =
        frontend.make_output_session(thinking_prompt, StopPolicy{}, {}, budget, {}, {});
    const auto word = tokenizer.encode("a");
    const auto closed =
        thinking_session.preview_model(word, 10, FinishReason::OutputLimit);
    if (closed.continuation != ContinuationAction::ApplyTargetControl) {
        return fail("thinking budget did not request the close token");
    }
    const auto committed_budget = thinking_session.commit_preview();
    (void)committed_budget;
    if (thinking_session.pending_control_tokens().size() != 1 ||
        thinking_session.pending_control_tokens()[0] != markers.think_end) {
        return fail("pending control is not think end");
    }
    const auto control =
        thinking_session.preview_control(thinking_session.pending_control_tokens(), 4);
    if (control.prefix_execution_split_after != 1U) { return fail("execution split"); }
    const auto committed_control = thinking_session.commit_preview();
    (void)committed_control;
    if (!thinking_session.thinking_stats().applied) { return fail("thinking budget not applied"); }

    ToolChoice required;
    required.mode          = ToolChoiceMode::Required;
    required.allowed_names = std::vector<std::string>{"lookup"};
    frontend.apply_tool_choice(prompt, required);
    if (prompt.tokens().size() <= 1) { return fail("forced opener was not appended"); }
    std::cout << "output parser ok\n";
    return 0;
}
