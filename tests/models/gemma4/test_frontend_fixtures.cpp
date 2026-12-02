// Gemma 4 tokenizer and chat template against Hugging Face fixtures.
// The fixture directory (tests/models/gemma4/fixtures, or NINFER_GEMMA4_FIXTURES) holds
// tok_fixtures.json (text, ids, decoded) and chat_fixtures20.json (messages, tools,
// enable_thinking, continue_final, text, ids).
// NINFER_GEMMA4_HF names the Hugging Face model directory with tokenizer.json and
// chat_template.jinja.

#include "models/gemma4/frontend/frontend.h"
#include "models/gemma4/frontend/tokenizer.h"
#include "ninfer/types/error.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <vector>

namespace {

using Json = nlohmann::ordered_json;

std::string read_file(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) { throw std::runtime_error("cannot read " + path.string()); }
    std::ostringstream buffer;
    buffer << input.rdbuf();
    return buffer.str();
}

ninfer::ChatRole role_of(const std::string& name) {
    if (name == "system") { return ninfer::ChatRole::System; }
    if (name == "developer") { return ninfer::ChatRole::Developer; }
    if (name == "user") { return ninfer::ChatRole::User; }
    if (name == "assistant") { return ninfer::ChatRole::Assistant; }
    if (name == "tool") { return ninfer::ChatRole::Tool; }
    throw std::runtime_error("unknown role " + name);
}

ninfer::PromptInput prompt_of(const Json& item) {
    ninfer::PromptInput input;
    for (const Json& source : item.at("messages")) {
        ninfer::ChatMessage message;
        message.role = role_of(source.at("role").get<std::string>());
        ninfer::MessagePart part;
        part.text = source.value("content", std::string());
        message.parts.push_back(std::move(part));
        message.reasoning_content = source.value("reasoning_content", std::string());
        message.tool_call_id = source.value("tool_call_id", std::string());
        if (source.contains("tool_calls")) {
            for (const Json& call : source.at("tool_calls")) {
                ninfer::ToolCall tool_call;
                tool_call.id = call.value("id", std::string());
                tool_call.name = call.at("function").at("name").get<std::string>();
                tool_call.arguments_json = call.at("function").at("arguments").dump();
                message.tool_calls.push_back(std::move(tool_call));
            }
        }
        input.messages.push_back(std::move(message));
    }
    if (item.contains("tools")) {
        for (const Json& tool : item.at("tools")) { input.options.tool_jsons.push_back(tool.dump()); }
    }
    input.options.enable_thinking = item.value("enable_thinking", false);
    if (item.value("continue_final", false)) {
        input.options.continuation = ninfer::PromptContinuationMode::ContinueFinalAssistant;
    }
    return input;
}

struct Run {
    std::string content;
    ninfer::FinishReason finish = ninfer::FinishReason::None;
    std::uint32_t accepted      = 0;
};

// Feeds `tokens` in previews of `step` tokens and collects the published content.
Run feed(ninfer::models::gemma4::OutputSession& session, const std::vector<ninfer::TokenId>& tokens,
         std::size_t step) {
    Run run;
    for (std::size_t at = 0; at < tokens.size() && run.finish == ninfer::FinishReason::None;
         at += step) {
        const std::size_t count = std::min(step, tokens.size() - at);
        const auto decision     = session.preview_model(
            std::span<const ninfer::TokenId>(tokens).subspan(at, count), 1000,
            ninfer::FinishReason::OutputLimit);
        run.finish = decision.finish_reason;
        run.accepted += decision.accepted_tokens;
        for (const auto& delta : session.commit_preview()) {
            if (delta.channel == ninfer::OutputChannel::Content) { run.content += delta.text; }
        }
    }
    if (run.finish == ninfer::FinishReason::None) {
        (void)session.preview_terminal(ninfer::FinishReason::OutputLimit);
        for (const auto& delta : session.commit_preview()) {
            if (delta.channel == ninfer::OutputChannel::Content) { run.content += delta.text; }
        }
    }
    return run;
}

int output_checks(const ninfer::models::gemma4::Frontend& frontend) {
    using ninfer::models::gemma4::Frontend;
    int failures    = 0;
    const auto fail = [&](bool ok, const std::string& label) {
        if (!ok) {
            std::cerr << "FAIL " << label << '\n';
            ++failures;
        }
    };
    const auto tools_input = [] {
        ninfer::PromptInput input;
        ninfer::ChatMessage user;
        user.role = ninfer::ChatRole::User;
        user.parts.push_back({.kind = ninfer::MessagePartKind::Text, .text = "What time is it?",
                              .media = {}});
        input.messages.push_back(std::move(user));
        input.options.enable_thinking = false;
        for (const char* name : {"get_weather", "get_time"}) {
            input.options.tool_jsons.push_back(
                Json{{"type", "function"},
                     {"function",
                      {{"name", name},
                       {"parameters", {{"type", "object"}, {"properties", Json::object()}}}}}}
                    .dump());
        }
        return input;
    };
    const auto ids = [&](std::string_view text) { return frontend.tokenize_text(text); };
    const auto with = [](std::vector<ninfer::TokenId> tokens,
                         std::initializer_list<ninfer::TokenId> tail) {
        tokens.insert(tokens.end(), tail);
        return tokens;
    };
    constexpr ninfer::TokenId kOpen = 48, kClose = 49, kTurnEnd = 106;

    {
        auto prompt          = frontend.prepare(tools_input(), {});
        const auto plain     = prompt.tokens();
        ninfer::ToolChoice choice;
        choice.mode          = ninfer::ToolChoiceMode::Required;
        choice.allowed_names = std::vector<std::string>{"get_time"};
        Frontend::apply_tool_choice(prompt, choice);
        auto expect = plain;
        expect.push_back(kOpen);
        for (const auto id : ids("call:get_time")) { expect.push_back(id); }
        fail(prompt.tokens() == expect && prompt.summary().prompt_tokens == expect.size(),
             "named tool choice appends <|tool_call>call:get_time");
        auto session = frontend.make_output_session(prompt, {}, {}, {}, std::nullopt, choice);
        const Run run =
            feed(session, with(ids("{zone:<|\"|>Berlin<|\"|>}"), {kClose, kTurnEnd}), 3);
        const auto calls = session.take_tool_calls();
        fail(run.finish == ninfer::FinishReason::StopToken && run.content.empty() &&
                 calls.size() == 1 && calls[0].name == "get_time" &&
                 calls[0].arguments_json == "{\"zone\":\"Berlin\"}",
             "named tool choice parses the forced call");
    }
    {
        auto prompt = frontend.prepare(tools_input(), {});
        ninfer::ToolChoice choice;
        choice.mode = ninfer::ToolChoiceMode::Required;
        Frontend::apply_tool_choice(prompt, choice);
        auto session = frontend.make_output_session(prompt, {}, {}, {}, std::nullopt, choice);
        (void)feed(session, with(ids("get_weather{city:<|\"|>Paris<|\"|>}"), {kClose, kTurnEnd}),
                   1);
        const auto calls = session.take_tool_calls();
        fail(calls.size() == 1 && calls[0].name == "get_weather" &&
                 calls[0].arguments_json == "{\"city\":\"Paris\"}",
             "required tool choice opens the call without a name");
    }
    {
        auto prompt = frontend.prepare(tools_input(), {});
        ninfer::ToolChoice choice;
        choice.mode          = ninfer::ToolChoiceMode::Required;
        choice.allowed_names = std::vector<std::string>{"get_weather", "get_time"};
        Frontend::apply_tool_choice(prompt, choice);
        auto session = frontend.make_output_session(prompt, {}, {}, {}, std::nullopt, choice);
        (void)feed(session, with(ids("send_mail{to:1}"), {kClose, kTurnEnd}), 4);
        fail(session.take_tool_calls().empty() &&
                 session.tool_call_parse_diagnostics().fallback_reason ==
                     ninfer::ToolCallParseFallbackReason::UndeclaredTool,
             "a call outside allowed_names is rejected");
        ninfer::ToolChoice missing;
        missing.mode          = ninfer::ToolChoiceMode::Required;
        missing.allowed_names = std::vector<std::string>{"send_mail"};
        auto other            = frontend.prepare(tools_input(), {});
        bool threw            = false;
        try {
            Frontend::apply_tool_choice(other, missing);
        } catch (const std::invalid_argument&) { threw = true; }
        fail(threw, "a named tool choice outside the declared tools throws");
    }
    for (const std::size_t step : {std::size_t{1}, std::size_t{8}}) {
        auto prompt = frontend.prepare(tools_input(), {});
        ninfer::StopPolicy stop;
        stop.strings.push_back({.text = "lo wor", .channel = ninfer::OutputChannel::Content,
                                .include_in_output = false});
        auto session = frontend.make_output_session(prompt, stop, {}, {}, std::nullopt, {});
        const auto tokens = ids("Hello world, again");
        const Run run     = feed(session, tokens, step);
        fail(tokens.size() >= 3 && run.finish == ninfer::FinishReason::StopString &&
                 run.content == "Hel" && run.accepted == 2 &&
                 session.matched_stop_string() == std::optional<std::string>("lo wor"),
             "a stop string split across tokens cuts the content (step " +
                 std::to_string(step) + ", got \"" + run.content + "\")");
    }
    // A tool call limit of its own: the tokens of a call and the others end at their own limit.
    const auto limited = [](std::uint32_t inside, std::uint32_t outside) {
        ninfer::OutputOptions output;
        output.tool_call_limit = ninfer::ToolCallTokenLimit{.inside = inside, .outside = outside};
        return output;
    };
    const auto long_call = [&] {
        auto tokens = with(ids("Ok."), {kOpen});
        for (const auto id :
             ids("call:get_weather{city:<|\"|>Llanfairpwllgwyngyllgogerychwyrndrobwllllantysilio"
                 "gogogoch, Wales, United Kingdom, Europe<|\"|>}")) {
            tokens.push_back(id);
        }
        return with(tokens, {kClose, kTurnEnd});
    };
    const std::vector<ninfer::TokenId> call_tokens = long_call();
    const std::size_t content_tokens               = ids("Ok.").size();
    const std::size_t inside_tokens                = call_tokens.size() - content_tokens - 1;
    for (const std::size_t step : {std::size_t{1}, std::size_t{8}}) {
        const std::string at = " (step " + std::to_string(step) + ")";
        {
            auto prompt  = frontend.prepare(tools_input(), {});
            auto session = frontend.make_output_session(prompt, {}, limited(200, 6), {},
                                                        std::nullopt, {});
            const auto words = with(ids("One two three four five six seven eight nine ten."),
                                    {kTurnEnd});
            const Run run = feed(session, words, step);
            fail(words.size() > 8 && run.finish == ninfer::FinishReason::OutputLimit &&
                     run.accepted == 6,
                 "a reply ends at the limit of the tokens outside calls" + at);
        }
        {
            auto prompt  = frontend.prepare(tools_input(), {});
            auto session = frontend.make_output_session(
                prompt, {}, limited(200, static_cast<std::uint32_t>(content_tokens + 1)), {},
                std::nullopt, {});
            const Run run    = feed(session, call_tokens, step);
            const auto calls = session.take_tool_calls();
            fail(inside_tokens > 20 && run.finish == ninfer::FinishReason::StopToken &&
                     run.accepted == call_tokens.size() && calls.size() == 1 &&
                     calls[0].name == "get_weather" && run.content == "Ok.",
                 "a call longer than the reply's limit is written whole" + at);
        }
        {
            auto prompt  = frontend.prepare(tools_input(), {});
            auto session = frontend.make_output_session(prompt, {}, limited(10, 100), {},
                                                        std::nullopt, {});
            const Run run = feed(session, call_tokens, step);
            fail(run.finish == ninfer::FinishReason::OutputLimit &&
                     run.accepted == content_tokens + 10 && session.take_tool_calls().empty() &&
                     run.content.find("<|tool_call>call:get_weather") != std::string::npos,
                 "a call past its own limit ends for length and is passed on as text" + at);
        }
        {
            auto prompt = frontend.prepare(tools_input(), {});
            ninfer::ToolChoice choice;
            choice.mode          = ninfer::ToolChoiceMode::Required;
            choice.allowed_names = std::vector<std::string>{"get_weather"};
            Frontend::apply_tool_choice(prompt, choice);
            auto session  = frontend.make_output_session(prompt, {}, limited(5, 100), {},
                                                         std::nullopt, choice);
            const Run run = feed(session, ids("{city:<|\"|>Bern, Switzerland<|\"|>}"), step);
            fail(run.finish == ninfer::FinishReason::OutputLimit && run.accepted == 5,
                 "a forced call counts against the call's limit from its first token" + at);
        }
    }
    {
        bool threw = false;
        try {
            auto prompt = frontend.prepare(tools_input(), {});
            (void)frontend.make_output_session(prompt, {}, limited(0, 10), {}, std::nullopt, {});
        } catch (const std::invalid_argument&) { threw = true; }
        fail(threw, "a tool call limit of zero is refused");
    }
    std::cout << "output session: " << (failures ? "FAIL" : "ok") << '\n';
    return failures;
}

// A request that only appends plain messages to the one before it extends that request's
// rendering instead of rendering every message again (Frontend::prepare). Its tokens must
// be those of a whole rendering, every time. `plain` holds the same template with a comment
// added: it is not the template the reuse was checked against, so it renders whole.
int reuse_checks(const std::string& tokenizer_json, const std::string& chat_template) {
    using ninfer::ChatRole;
    const ninfer::models::gemma4::Frontend warm(tokenizer_json, chat_template, 262144);
    const ninfer::models::gemma4::Frontend plain(tokenizer_json,
                                                 chat_template + "{#- rendered whole -#}", 262144);
    int failures       = 0;
    std::size_t reused = 0;
    std::size_t asked  = 0;
    const auto text_message = [](ChatRole role, std::string text) {
        ninfer::ChatMessage message;
        message.role = role;
        message.parts.push_back(
            {.kind = ninfer::MessagePartKind::Text, .text = std::move(text), .media = {}});
        return message;
    };
    const auto picture_message = [](std::string text) {
        // A 1x1 PNG.
        static const unsigned char png[] = {
            137, 80,  78,  71, 13,  10,  26,  10,  0,   0,  0,  13,  73,  72,  68, 82,  0,  0,
            0,   1,   0,   0,  0,   1,   8,   2,   0,   0,  0,  144, 119, 83,  222, 0,  0,  0,
            12,  73,  68,  65, 84,  120, 156, 99,  248, 207, 192, 0,  0,   3,   1,  1,  0,  201,
            254, 146, 239, 0,  0,   0,   0,   73,  69,  78, 68, 174, 66,  96,  130};
        ninfer::ChatMessage message;
        message.role = ChatRole::User;
        ninfer::MessagePart shot;
        shot.kind             = ninfer::MessagePartKind::Media;
        shot.media.kind       = ninfer::MediaKind::Image;
        shot.media.media_type = "image/png";
        shot.media.bytes.assign(png, png + sizeof(png));
        message.parts.push_back(std::move(shot));
        message.parts.push_back(
            {.kind = ninfer::MessagePartKind::Text, .text = std::move(text), .media = {}});
        return message;
    };
    const auto tool_json = [](const char* name) {
        return Json{{"type", "function"},
                    {"function",
                     {{"name", name},
                      {"description", "Look something up"},
                      {"parameters",
                       {{"type", "object"},
                        {"properties", {{"zone", {{"type", "string"}}}}},
                        {"required", Json::array({"zone"})}}}}}}
            .dump();
    };
    const auto tool_round = [&](std::vector<ninfer::ChatMessage>& messages, int number) {
        ninfer::ChatMessage call = text_message(ChatRole::Assistant, "");
        ninfer::ToolCall tool_call;
        tool_call.id             = "call-" + std::to_string(number);
        tool_call.name           = "get_time";
        tool_call.arguments_json = "{\"zone\":\"UTC\"}";
        call.tool_calls.push_back(tool_call);
        messages.push_back(std::move(call));
        ninfer::ChatMessage result = text_message(ChatRole::Tool, "12:00");
        result.tool_call_id        = tool_call.id;
        messages.push_back(std::move(result));
    };
    // expect: 1 the rendering was reused, 0 it was not, -1 either.
    const auto same = [&](const ninfer::PromptInput& input, int expect, const std::string& label) {
        ++asked;
        std::optional<ninfer::models::gemma4::PreparedPrompt> got;
        std::optional<ninfer::models::gemma4::PreparedPrompt> want;
        std::string got_error;
        std::string want_error;
        try {
            got.emplace(warm.prepare(input, {}));
        } catch (const std::exception& error) { got_error = error.what(); }
        try {
            want.emplace(plain.prepare(input, {}));
        } catch (const std::exception& error) { want_error = error.what(); }
        if (!got || !want) {
            if (got.has_value() != want.has_value() || got_error != want_error) {
                std::cerr << "FAIL reuse " << label << ": \"" << got_error << "\" against \""
                          << want_error << "\"\n";
                ++failures;
            }
            return;
        }
        const bool was_reused = got->preparation_stats().render_reused;
        reused += was_reused ? 1U : 0U;
        bool ok = got->tokens() == want->tokens() && got->images().size() == want->images().size() &&
                  got->image_scatter() == want->image_scatter() &&
                  got->cache_frontiers() == want->cache_frontiers() &&
                  got->summary().starts_in_reasoning == want->summary().starts_in_reasoning &&
                  !want->preparation_stats().render_reused;
        if (ok && want->images().empty()) {
            ok = got->tokens() == warm.tokenize_text(warm.render(input));
        }
        if (!ok) {
            std::cerr << "FAIL reuse " << label << ": " << got->tokens().size() << " tokens against "
                      << want->tokens().size() << (was_reused ? " (reused)\n" : " (whole)\n");
            ++failures;
        } else if (expect >= 0 && was_reused != (expect == 1)) {
            std::cerr << "FAIL reuse " << label << ": "
                      << (was_reused ? "reused, expected whole\n" : "whole, expected reused\n");
            ++failures;
        }
    };

    // A conversation as Orphia sends it: instructions, tools, then a message at a time.
    ninfer::PromptInput talk;
    talk.options.enable_thinking = false;
    talk.options.tool_jsons.push_back(tool_json("get_time"));
    talk.messages.push_back(text_message(ChatRole::System, "Be brief."));
    same(talk, 0, "instructions alone");
    for (int step = 0; step < 200; ++step) {
        const bool user = step % 2 == 0;
        talk.messages.push_back(
            text_message(user ? ChatRole::User : ChatRole::Assistant,
                         user ? "Question " + std::to_string(step) + "?"
                              : "Answer " + std::to_string(step) + "."));
        same(talk, 1, "message " + std::to_string(step));
    }
    same(talk, 1, "the same request again");
    {
        // A reply begun at a pause, and the person spoke on: the next request is the
        // conversation without that message, or with other words in it.
        ninfer::PromptInput guess = talk;
        guess.messages.push_back(text_message(ChatRole::User, "What is"));
        same(guess, 1, "a guess");
        same(talk, 1, "the guess taken back");
        guess.messages.back().parts[0].text = "What is the time?";
        same(guess, 1, "the guess with more words");
        guess.messages.back().parts[0].text = "What is the time in Bern?";
        same(guess, 1, "and with more again");
        guess.messages.push_back(text_message(ChatRole::Assistant, "Noon."));
        guess.messages.push_back(text_message(ChatRole::User, "Thanks."));
        same(guess, 1, "the conversation going on from the guess");
        same(talk, 1, "and back before all of it");
    }
    talk.messages.push_back(
        text_message(ChatRole::Developer, "[SESSION_STATE]\nReply language: German."));
    talk.messages.push_back(text_message(ChatRole::User, "Und jetzt?"));
    same(talk, 1, "a state note and a question");
    talk.messages.push_back(text_message(ChatRole::Assistant, "Gut."));
    talk.messages.push_back(text_message(ChatRole::User, "One."));
    talk.messages.push_back(text_message(ChatRole::User, "Two."));
    same(talk, 1, "two questions in a row");
    talk.messages.push_back(text_message(ChatRole::Developer, "A note with nothing after it."));
    same(talk, 1, "a note last");
    talk.messages.push_back(text_message(ChatRole::Assistant, "First half."));
    same(talk, 1, "a reply");
    talk.messages.push_back(text_message(ChatRole::Assistant, "Second half."));
    // Two replies in a row are one turn: the first reads differently now, and the
    // rendering is taken up before it.
    same(talk, 1, "a reply after a reply is one turn");
    talk.messages.push_back(text_message(ChatRole::User, "Go on."));
    same(talk, 1, "after the joined replies");
    for (const char* odd : {"  spaces around  \n", "", "<|channel>thought\nhidden<channel|>Shown.",
                            "<turn|>\nlooks like a turn end", "<|turn>model\n<|channel>thought\n<channel|>",
                            "<bos><|turn>user\nnested<turn|>\n", "\xc3\xa4\xc3\xb6\xc3\xbc \xf0\x9f\x99\x82"}) {
        talk.messages.push_back(text_message(ChatRole::Assistant, odd));
        same(talk, -1, std::string("an odd reply: ") + odd);
        talk.messages.push_back(text_message(ChatRole::Assistant, odd));
        same(talk, -1, std::string("an odd reply twice: ") + odd);
        talk.messages.push_back(text_message(ChatRole::User, odd));
        same(talk, -1, std::string("an odd question: ") + odd);
    }
    talk.messages.push_back(text_message(ChatRole::User, "What time is it?"));
    same(talk, -1, "before a tool round");
    // A tool round is appended like any other message. The request that ends inside it is
    // not kept, so the one after it appends the whole round to the question before it.
    tool_round(talk.messages, 1);
    same(talk, 1, "inside a tool round");
    same(talk, 1, "inside a tool round, again");
    talk.messages.push_back(text_message(ChatRole::Assistant, "It is noon."));
    same(talk, 1, "the reply after a tool");
    talk.messages.push_back(text_message(ChatRole::User, "Thanks."));
    same(talk, 1, "after a tool round");
    {
        // A call whose result never came, then two rounds in one reply.
        ninfer::ChatMessage open = text_message(ChatRole::Assistant, "");
        ninfer::ToolCall lost;
        lost.id             = "call-lost";
        lost.name           = "get_time";
        lost.arguments_json = "{\"zone\":\"CET\"}";
        open.tool_calls.push_back(lost);
        talk.messages.push_back(text_message(ChatRole::Assistant, "Let me look."));
        talk.messages.push_back(std::move(open));
        same(talk, -1, "a call without a result");
        talk.messages.push_back(text_message(ChatRole::User, "Never mind. Twice, please."));
        same(talk, -1, "a question after a call without a result");
        tool_round(talk.messages, 2);
        tool_round(talk.messages, 3);
        same(talk, -1, "two rounds");
        talk.messages.push_back(text_message(ChatRole::Assistant, "Noon, both times."));
        talk.messages.push_back(text_message(ChatRole::User, "Good."));
        same(talk, -1, "after two rounds");
        talk.messages.push_back(text_message(ChatRole::Assistant, "Yes."));
        same(talk, 1, "and the reply to that");
        talk.messages.push_back(text_message(ChatRole::User, "Thanks again."));
        same(talk, 1, "and a question");
    }

    ninfer::PromptInput partial = talk;
    partial.messages.push_back(text_message(ChatRole::Assistant, "You are"));
    partial.options.continuation = ninfer::PromptContinuationMode::ContinueFinalAssistant;
    same(partial, 1, "a reply continued");
    same(partial, 1, "a reply continued, again");
    talk.messages.push_back(text_message(ChatRole::Assistant, "You are welcome."));
    talk.messages.push_back(text_message(ChatRole::User, "Bye."));
    same(talk, 1, "after a continued reply, which now reads differently");
    talk.messages.push_back(text_message(ChatRole::Assistant, "Bye."));
    same(talk, 1, "a reply stored");
    partial = talk;
    partial.options.continuation = ninfer::PromptContinuationMode::ContinueFinalAssistant;
    same(partial, 1, "the stored reply continued");
    same(talk, 1, "and the turn after it");

    talk.messages.erase(talk.messages.begin() + 1, talk.messages.begin() + 121);
    // What is still shared is the instructions, which this conversation began with alone:
    // everything after them is rendered, after them.
    same(talk, 1, "the history window moved");
    talk.messages.push_back(text_message(ChatRole::User, "Still there?"));
    same(talk, 1, "after the window moved");
    talk.messages[5].parts[0].text += "!";
    talk.messages.push_back(text_message(ChatRole::Assistant, "Yes."));
    same(talk, 1, "an earlier message changed");
    {
        // A conversation whose first request already had a question: nothing is shared
        // with it once its window moves.
        ninfer::PromptInput moved;
        moved.options = talk.options;
        moved.messages.push_back(text_message(ChatRole::System, "Be brief, please."));
        for (int step = 0; step < 6; ++step) {
            moved.messages.push_back(text_message(step % 2 == 0 ? ChatRole::User : ChatRole::Assistant,
                                                  "Line " + std::to_string(step) + "."));
            if (step % 2 == 0) { same(moved, step == 0 ? 0 : 1, "moved " + std::to_string(step)); }
        }
        moved.messages.erase(moved.messages.begin() + 1, moved.messages.begin() + 3);
        same(moved, 0, "its window moved");
        same(talk, 0, "and the first conversation again");
    }
    talk.options.tool_jsons.push_back(tool_json("get_date"));
    talk.messages.push_back(text_message(ChatRole::User, "And the date?"));
    same(talk, 0, "another tool declared");
    talk.messages.push_back(text_message(ChatRole::Assistant, "Monday."));
    same(talk, 1, "after another tool");

    ninfer::PromptInput thinking = talk;
    thinking.options.enable_thinking = true;
    // A request that cannot reuse is rendered whole and leaves what is kept alone.
    same(thinking, 0, "thinking on");
    same(talk, 1, "thinking off again");
    ninfer::PromptInput effort = talk;
    effort.options.enable_thinking.reset();
    effort.options.reasoning_effort = ninfer::ReasoningEffort::High;
    same(effort, 0, "a reasoning effort");
    ninfer::PromptInput kwargs = talk;
    kwargs.options.chat_template_kwargs_json = R"({"enable_thinking":false})";
    same(kwargs, 0, "template parameters");
    // The server passes no template parameters as "{}" (resolve_prompt_semantics).
    ninfer::PromptInput served = talk;
    served.options.chat_template_kwargs_json = "{}";
    same(served, 0, "no template parameters, as the server says it");
    served.messages.push_back(text_message(ChatRole::User, "Served?"));
    same(served, 1, "and a message more");
    same(talk, 0, "back to the first way of saying it");
    ninfer::PromptInput unset = talk;
    unset.options.enable_thinking.reset();
    same(unset, 1, "thinking not said, which is off");
    unset.messages.push_back(text_message(ChatRole::User, "Hm."));
    same(unset, 1, "thinking not said, a message more");

    ninfer::PromptInput bare;
    bare.messages.push_back(text_message(ChatRole::User, "No instructions, no tools."));
    same(bare, 0, "a conversation without instructions");
    bare.messages.push_back(text_message(ChatRole::Assistant, "Fine."));
    bare.messages.push_back(text_message(ChatRole::User, "Good."));
    same(bare, 1, "and its second turn");

    ninfer::PromptInput pictured;
    pictured.options.enable_thinking = false;
    pictured.messages.push_back(text_message(ChatRole::System, "Be brief."));
    pictured.messages.push_back(picture_message("What colour?"));
    same(pictured, 0, "a picture");
    pictured.messages.push_back(text_message(ChatRole::Assistant, "Red."));
    same(pictured, 0, "a reply after a picture");
    pictured.messages.push_back(text_message(ChatRole::User, "Sure?"));
    same(pictured, 1, "a picture further back");
    pictured.messages.push_back(text_message(ChatRole::Assistant, "Yes."));
    pictured.messages.push_back(picture_message("And this one?"));
    same(pictured, 0, "a second picture");
    pictured.messages.push_back(text_message(ChatRole::Assistant, "Red too."));
    pictured.messages.push_back(text_message(ChatRole::User, "Thanks."));
    same(pictured, 0, "after the second picture");
    pictured.messages.push_back(text_message(ChatRole::Assistant, "Welcome."));
    same(pictured, 1, "two pictures further back");

    // The same check over a conversation that changes in every way a client can change it.
    std::uint64_t state = 0x2545f4914f6cdd1dULL;
    const auto draw     = [&state](std::uint64_t below) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return (state >> 33U) % below;
    };
    ninfer::PromptInput walk;
    walk.options.enable_thinking           = false;
    walk.options.chat_template_kwargs_json = "{}";
    walk.options.tool_jsons.push_back(tool_json("get_time"));
    walk.messages.push_back(text_message(ChatRole::System, "Be brief."));
    const std::size_t before_walk = reused;
    for (int step = 0; step < 300; ++step) {
        const std::uint64_t what = draw(100);
        const std::string words  = "words " + std::to_string(step) + (draw(5) == 0 ? "\n" : ".");
        std::string label        = "walk " + std::to_string(step);
        if (what < 34) {
            walk.messages.push_back(text_message(ChatRole::User, words));
            label += " user";
        } else if (what < 66) {
            walk.messages.push_back(text_message(ChatRole::Assistant, words));
            label += " assistant";
        } else if (what < 73) {
            walk.messages.push_back(text_message(ChatRole::Developer, words));
            label += " developer";
        } else if (what < 80) {
            tool_round(walk.messages, step);
            const std::uint64_t then = draw(4);
            if (then == 0) {
                walk.messages.pop_back(); // the result never came
            } else if (then == 1) {
                walk.messages.push_back(text_message(ChatRole::Assistant, words));
            }
            label += " tool round";
        } else if (what < 84) {
            ninfer::ChatMessage& earlier = walk.messages[draw(walk.messages.size())];
            if (!earlier.parts.empty()) { earlier.parts[0].text += " changed"; }
            label += " change";
        } else if (what < 88) {
            const std::size_t drop = std::min<std::size_t>(walk.messages.size() - 1, 1 + draw(6));
            walk.messages.erase(walk.messages.begin() + 1,
                                walk.messages.begin() + 1 + static_cast<std::ptrdiff_t>(drop));
            label += " window";
        } else if (what < 91) {
            if (walk.messages.size() > 1) { walk.messages.pop_back(); }
            label += " last removed";
        } else if (what < 95) {
            walk.messages.push_back(picture_message(words));
            label += " picture";
        } else {
            label += " again";
        }
        if (walk.messages.size() > 70) {
            walk.messages.erase(walk.messages.begin() + 1, walk.messages.begin() + 31);
        }
        // A cache marker in the middle, so that the frontiers compared are more than the
        // end of the instructions.
        walk.context_cache.markers.clear();
        if (walk.messages.size() >= 4) {
            ninfer::PromptCacheMarker marker;
            marker.after_message_count = static_cast<std::uint32_t>(walk.messages.size() / 2);
            walk.context_cache.markers.push_back(marker);
        }
        const bool reply_last = walk.messages.back().role == ChatRole::Assistant;
        walk.options.continuation = reply_last && draw(3) == 0
                                        ? ninfer::PromptContinuationMode::ContinueFinalAssistant
                                        : ninfer::PromptContinuationMode::NewAssistantTurn;
        same(walk, -1, label);
    }
    const std::size_t walk_reused = reused - before_walk;
    if (walk_reused < 60) {
        std::cerr << "FAIL reuse: only " << walk_reused << " of the walk's 300 requests reused\n";
        ++failures;
    }
    std::cout << "reuse: " << asked << " requests, " << reused << " reused (" << walk_reused
              << " of 300 in the walk), " << (failures ? "FAIL" : "ok") << '\n';
    return failures;
}

std::string first_difference(const std::string& got, const std::string& want) {
    std::size_t at = 0;
    while (at < got.size() && at < want.size() && got[at] == want[at]) { ++at; }
    const std::size_t from = at > 40 ? at - 40 : 0;
    return "at byte " + std::to_string(at) + "\n got:  " + got.substr(from, 120) +
           "\n want: " + want.substr(from, 120);
}

} // namespace

int main() {
    const char* override_dir = std::getenv("NINFER_GEMMA4_FIXTURES");
    const char* fixtures = override_dir ? override_dir : NINFER_GEMMA4_FIXTURE_DIR;
    const char* hf = std::getenv("NINFER_GEMMA4_HF");
    if (hf == nullptr) {
        std::cout << "SKIP: NINFER_GEMMA4_HF is not set\n";
        return 77;
    }
    const std::filesystem::path model = hf;
    try {
        const std::string tokenizer_json = read_file(model / "tokenizer.json");
        const ninfer::models::gemma4::Tokenizer tokenizer(tokenizer_json);
        const ninfer::models::gemma4::Frontend frontend(
            tokenizer_json, read_file(model / "chat_template.jinja"), 262144);

        int token_failures = 0;
        const Json strings = Json::parse(read_file(std::filesystem::path(fixtures) / "tok_fixtures.json"));
        for (std::size_t index = 0; index < strings.size(); ++index) {
            const Json& record = strings[index];
            const auto text = record.at("text").get<std::string>();
            const auto want = record.at("ids").get<std::vector<int>>();
            const auto got = tokenizer.encode(text);
            const auto decoded = tokenizer.decode(want, false);
            const bool ids_ok = got == want;
            const bool text_ok = decoded == record.at("decoded").get<std::string>();
            if (!ids_ok || !text_ok) {
                if (++token_failures <= 5) {
                    std::cerr << "FAIL string " << index << (ids_ok ? "" : " ids")
                              << (text_ok ? "" : " decode") << ": " << Json(text).dump() << '\n';
                }
            }
        }
        std::cout << "tokenizer: " << strings.size() - token_failures << '/' << strings.size()
                  << " strings match\n";

        int chat_failures = 0;
        const Json chats =
            Json::parse(read_file(std::filesystem::path(fixtures) / "chat_fixtures20.json"));
        for (const Json& item : chats) {
            const std::string name = item.at("name").get<std::string>();
            const std::string want = item.at("text").get<std::string>();
            std::string got;
            try {
                got = frontend.render(prompt_of(item));
            } catch (const std::exception& error) {
                ++chat_failures;
                std::cerr << "FAIL " << name << " threw: " << error.what() << '\n';
                continue;
            }
            if (got != want) {
                ++chat_failures;
                std::cerr << "FAIL " << name << " text " << first_difference(got, want) << '\n';
                continue;
            }
            const auto prepared = frontend.prepare(prompt_of(item), {});
            const auto want_ids = item.at("ids").get<std::vector<ninfer::TokenId>>();
            if (prepared.tokens() != want_ids) {
                ++chat_failures;
                std::cerr << "FAIL " << name << " ids\n";
            }
        }
        std::cout << "chat template: " << chats.size() - chat_failures << '/' << chats.size()
                  << " conversations match\n";
        const int output_failures = output_checks(frontend);

        // A prompt past max_context is a request error, which serve answers with HTTP 400.
        const ninfer::models::gemma4::Frontend tight(
            tokenizer_json, read_file(model / "chat_template.jinja"), 16);
        ninfer::PromptInput long_input;
        ninfer::ChatMessage long_user;
        long_user.role = ninfer::ChatRole::User;
        std::string words;
        for (int index = 0; index < 40; ++index) { words += "word "; }
        long_user.parts.push_back({.kind = ninfer::MessagePartKind::Text, .text = words, .media = {}});
        long_input.messages.push_back(std::move(long_user));
        bool length_ok = false;
        try {
            (void)tight.prepare(std::move(long_input), {});
        } catch (const ninfer::RequestError& error) {
            length_ok = error.kind() == ninfer::RequestErrorKind::ContextLengthExceeded;
        }
        std::cout << "context length: " << (length_ok ? "rejected" : "FAIL not rejected") << '\n';

        const int reuse_failures =
            reuse_checks(tokenizer_json, read_file(model / "chat_template.jinja"));

        const bool ok = token_failures == 0 && chat_failures == 0 && output_failures == 0 &&
                        length_ok && reuse_failures == 0;
        std::cout << (ok ? "OK" : "FAIL") << " gemma4 frontend fixtures\n";
        return ok ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "EXC " << error.what() << '\n';
        return 1;
    }
}
