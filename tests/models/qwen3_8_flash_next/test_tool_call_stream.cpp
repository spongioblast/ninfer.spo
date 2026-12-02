#include "models/qwen3_8_flash_next/frontend/tool_call_parser.h"

#include <nlohmann/json.hpp>

#include <exception>
#include <initializer_list>
#include <stdexcept>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace fi = ninfer::models::qwen3_8_flash_next::frontend_internal;

int fail(const std::string& message) {
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

int check(bool condition, const std::string& message) { return condition ? 0 : fail(message); }

std::string show(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (unsigned char byte : text) {
        if (byte >= 32 && byte < 127) {
            out.push_back(static_cast<char>(byte));
        } else {
            constexpr char kHex[] = "0123456789ABCDEF";
            out += "\\x";
            out.push_back(kHex[byte >> 4U]);
            out.push_back(kHex[byte & 0x0FU]);
        }
        if (out.size() > 160) {
            out += "...";
            break;
        }
    }
    return out;
}

std::string tool_definition(std::string_view name, std::string_view properties) {
    return std::string(R"({"type":"function","function":{"name":")") + std::string(name) +
           R"(","parameters":{"type":"object","properties":)" + std::string(properties) + "}}}";
}

std::shared_ptr<const fi::ToolCallOutputContract>
contract_of(std::initializer_list<std::string> definitions) {
    const std::vector<std::string> tools(definitions);
    return fi::build_tool_call_output_contract(tools, true);
}

std::string
tool_call(std::string_view tool_name,
          std::initializer_list<std::pair<std::string_view, std::string_view>> parameters = {}) {
    std::string text = "<tool_call>\n<function=";
    text.append(tool_name);
    text += ">\n";
    for (const auto& [name, value] : parameters) {
        text += "<parameter=";
        text.append(name);
        text += ">\n";
        text.append(value);
        text += "\n</parameter>\n";
    }
    text += "</function>\n</tool_call>";
    return text;
}

struct Fed {
    std::string visible;
    std::vector<ninfer::ToolCallDelta> deltas;
    fi::ToolCallOutputDecoder::Terminal terminal;
    std::string error;
};

template <class Drive>
Fed drive_decoder(const std::shared_ptr<const fi::ToolCallOutputContract>& contract, bool stream,
                  Drive drive) {
    Fed fed;
    try {
        fi::ToolCallOutputDecoder decoder(contract, 64, stream);
        drive(decoder, fed.visible, fed.deltas);
        fed.terminal = decoder.finish();
    } catch (const std::exception& error) { fed.error = error.what(); }
    return fed;
}

std::string rebuild(const std::vector<ninfer::ToolCallDelta>& deltas,
                    std::vector<std::pair<std::string, std::string>>& calls) {
    for (const ninfer::ToolCallDelta& delta : deltas) {
        if (delta.index == calls.size()) {
            if (delta.name.empty()) { return "call opened without a name"; }
            calls.emplace_back(delta.name, delta.arguments);
        } else if (!calls.empty() && static_cast<std::size_t>(delta.index) + 1 == calls.size()) {
            if (!delta.name.empty()) { return "continuation delta repeated the name"; }
            calls.back().second += delta.arguments;
        } else {
            return "delta index " + std::to_string(delta.index) + " is out of order";
        }
    }
    return {};
}

std::string joined(const Fed& fed) { return fed.visible + fed.terminal.content; }

enum class Expect { Match, Partial, Plain };

int exercise(const std::string& label, const std::shared_ptr<const fi::ToolCallOutputContract>& contract,
             const std::string& text, Expect expect, const std::vector<std::string>& names,
             const std::vector<std::string>& arguments) {
    if (expect == Expect::Match) {
        const auto parsed = fi::parse_qwen_tool_call_output(text, 64, *contract);
        if (!parsed.is_tool_call_response || parsed.tool_calls.size() != arguments.size()) {
            return fail(label + ": terminal parse did not produce the expected calls");
        }
        for (std::size_t index = 0; index < arguments.size(); ++index) {
            if (parsed.tool_calls[index].name != names[index] ||
                parsed.tool_calls[index].arguments_json != arguments[index]) {
                return fail(label + ": terminal arguments are " +
                            show(parsed.tool_calls[index].arguments_json) + " wanted " +
                            show(arguments[index]));
            }
        }
    }

    const auto check_fed = [&](const Fed& fed, const Fed& legacy, const std::string& where,
                               bool one_shot) -> int {
        if (!fed.error.empty()) { return fail(label + " " + where + ": " + fed.error); }
        if (!legacy.error.empty()) { return fail(label + " legacy " + where + ": " + legacy.error); }
        if (fed.visible != legacy.visible) {
            return fail(label + " " + where + ": visible text changed: " + show(fed.visible));
        }
        std::vector<std::pair<std::string, std::string>> calls;
        const std::string order = rebuild(fed.deltas, calls);
        if (!order.empty()) { return fail(label + " " + where + ": " + order); }

        if (expect == Expect::Plain) {
            if (!fed.deltas.empty() || joined(fed) != text || joined(legacy) != text) {
                return fail(label + " " + where + ": plain text was not preserved");
            }
            return 0;
        }
        if (calls.size() != names.size()) {
            return fail(label + " " + where + ": streamed " + std::to_string(calls.size()) +
                        " calls");
        }
        if (fed.terminal.tool_calls.size() != names.size() || !fed.terminal.content.empty()) {
            return fail(label + " " + where + ": terminal did not return the streamed calls");
        }
        for (std::size_t index = 0; index < names.size(); ++index) {
            const std::string& terminal = fed.terminal.tool_calls[index].arguments_json;
            if (fed.terminal.tool_calls[index].name != names[index] || calls[index].first != names[index]) {
                return fail(label + " " + where + ": streamed name " + calls[index].first);
            }
            if (!terminal.starts_with(calls[index].second)) {
                return fail(label + " " + where + ": streamed arguments are not a prefix: " +
                            show(calls[index].second));
            }
            const std::string suffix = terminal.substr(calls[index].second.size());
            if (calls[index].second + suffix != arguments[index] || terminal != arguments[index]) {
                return fail(label + " " + where + ": arguments " + show(terminal) + " streamed " +
                            show(calls[index].second));
            }
        }
        if (expect == Expect::Match) {
            if (fed.terminal.content != legacy.terminal.content ||
                fed.terminal.tool_calls.size() != legacy.terminal.tool_calls.size()) {
                return fail(label + " " + where + ": terminal result diverged from stream_calls off");
            }
            for (std::size_t index = 0; index < names.size(); ++index) {
                if (legacy.terminal.tool_calls[index].arguments_json != arguments[index]) {
                    return fail(label + " " + where + ": disabled decoder changed the call");
                }
            }
            if (one_shot && fed.deltas.size() != names.size()) {
                return fail(label + " " + where + ": one feed did not coalesce to one delta per call");
            }
        }
        return 0;
    };

    for (std::size_t cut = 0; cut <= text.size(); ++cut) {
        const auto drive = [&](fi::ToolCallOutputDecoder& decoder, std::string& visible,
                               std::vector<ninfer::ToolCallDelta>& deltas) {
            visible = decoder.feed(text.substr(0, cut), &deltas);
            visible += decoder.feed(text.substr(cut), &deltas);
        };
        const int failed = check_fed(drive_decoder(contract, true, drive),
                                     drive_decoder(contract, false, drive),
                                     "cut " + std::to_string(cut), cut == text.size());
        if (failed != 0) { return failed; }
    }

    const auto bytewise = [&](fi::ToolCallOutputDecoder& decoder, std::string& visible,
                              std::vector<ninfer::ToolCallDelta>& deltas) {
        for (char byte : text) { visible += decoder.feed(std::string_view(&byte, 1), &deltas); }
    };
    return check_fed(drive_decoder(contract, true, bytewise),
                     drive_decoder(contract, false, bytewise), "byte-at-a-time", false);
}

int check_disabled(const std::shared_ptr<const fi::ToolCallOutputContract>& contract,
                   const std::string& text) {
    for (std::size_t cut = 0; cut <= text.size(); ++cut) {
        fi::ToolCallOutputDecoder off(contract, 64, false);
        fi::ToolCallOutputDecoder legacy(contract, 64);
        std::vector<ninfer::ToolCallDelta> deltas;
        const std::string left = off.feed(text.substr(0, cut), &deltas) + off.feed(text.substr(cut), &deltas);
        const std::string right = legacy.feed(text.substr(0, cut)) + legacy.feed(text.substr(cut));
        const auto left_done  = off.finish();
        const auto right_done = legacy.finish();
        if (!deltas.empty() || left != right || left_done.content != right_done.content ||
            left_done.tool_calls.size() != right_done.tool_calls.size()) {
            return fail("stream_calls off diverged at cut " + std::to_string(cut));
        }
        for (std::size_t index = 0; index < left_done.tool_calls.size(); ++index) {
            if (left_done.tool_calls[index].name != right_done.tool_calls[index].name ||
                left_done.tool_calls[index].arguments_json !=
                    right_done.tool_calls[index].arguments_json) {
                return fail("stream_calls off changed a terminal call");
            }
        }
    }
    return 0;
}

} // namespace

int main() {
    int failures = 0;
    const auto bash = contract_of({tool_definition("bash", R"({"command":{"type":"string"}})")});
    const auto weather =
        contract_of({tool_definition("get_weather", R"({"city":{"type":"string"}})")});
    const std::string special = "a<b>\"c\\d\t\xC3\xA9\xF0\x9F\x98\x80";
    const std::string special_json =
        "{\"command\":\"a<b>\\\"c\\\\d\\t\xC3\xA9\xF0\x9F\x98\x80\"}";

    failures += exercise("string parameter", weather, tool_call("get_weather", {{"city", "Paris"}}),
                         Expect::Match, {"get_weather"}, {R"({"city":"Paris"})"});
    failures += exercise("empty arguments", bash, tool_call("bash"), Expect::Match, {"bash"}, {"{}"});
    failures += exercise("empty string", bash, tool_call("bash", {{"command", ""}}), Expect::Match,
                         {"bash"}, {R"({"command":""})"});
    failures += exercise("newline value", bash, tool_call("bash", {{"command", "\n"}}), Expect::Match,
                         {"bash"}, {"{\"command\":\"\\n\"}"});
    failures += exercise("escapes and utf-8", bash, tool_call("bash", {{"command", special}}),
                         Expect::Match, {"bash"}, {special_json});
    failures += exercise(
        "nested parameter", bash,
        tool_call("bash", {{"command", "A<parameter=x>B</parameter>C"}}), Expect::Match, {"bash"},
        {R"({"command":"A<parameter=x>B</parameter>C"})"});
    failures += exercise("unclosed nested opener", bash,
                         tool_call("bash", {{"command", "echo <parameter=oops"}}), Expect::Match,
                         {"bash"}, {R"({"command":"echo <parameter=oops"})"});
    failures += exercise("crlf value", bash, tool_call("bash", {{"command", "a\r\nb"}}), Expect::Match,
                         {"bash"}, {"{\"command\":\"a\\r\\nb\"}"});
    failures += exercise(
        "crlf framing", bash,
        "<tool_call>\r\n<function=bash>\r\n<parameter=command>\r\nhello\r\n</parameter>\r\n"
        "</function>\r\n</tool_call>",
        Expect::Match, {"bash"}, {R"({"command":"hello"})"});

    const auto calc = contract_of({tool_definition(
        "calc",
        R"({"n":{"type":"integer"},"flag":{"type":"boolean"},"obj":{"type":"object"},"arr":{"type":"array"}})")});
    failures += exercise("typed values", calc,
                         tool_call("calc", {{"n", "42"},
                                            {"flag", "TRUE"},
                                            {"obj", "{\"a\":1}"},
                                            {"arr", "[1,2]"}}),
                         Expect::Match, {"calc"},
                         {R"({"n":42,"flag":true,"obj":{"a":1},"arr":[1,2]})"});
    const auto mixed = contract_of(
        {tool_definition("fn", R"({"n":{"type":"integer"},"s":{"type":"string"}})")});
    failures += exercise("omitted empty integer", mixed, tool_call("fn", {{"n", ""}, {"s", "ok"}}),
                         Expect::Match, {"fn"}, {R"({"s":"ok"})"});
    const auto task =
        contract_of({tool_definition("task", R"({"id":{"type":["number","string"]}})")});
    failures += exercise("string union", task, tool_call("task", {{"id", "7"}}), Expect::Match,
                         {"task"}, {R"({"id":"7"})"});
    failures += exercise("undeclared parameter", weather,
                         tool_call("get_weather", {{"city", "Paris"}, {"extra", "hello"}}),
                         Expect::Match, {"get_weather"}, {R"({"city":"Paris","extra":"hello"})"});
    const auto ambiguous = contract_of(
        {tool_definition("fn", R"({"a":{"type":"string"}})"),
         tool_definition("fn", R"({"b":{"type":"integer"}})")});
    failures += exercise("ambiguous tool", ambiguous, tool_call("fn", {{"n", "2"}}), Expect::Match,
                         {"fn"}, {R"({"n":2})"});

    const auto pair = contract_of({tool_definition("first", R"({"city":{"type":"string"}})"),
                                   tool_definition("second", R"({"city":{"type":"string"}})")});
    failures += exercise("two calls", pair,
                         tool_call("first", {{"city", "Paris"}}) + "\n" +
                             tool_call("second", {{"city", "Lyon"}}),
                         Expect::Match, {"first", "second"},
                         {R"({"city":"Paris"})", R"({"city":"Lyon"})"});
    failures += exercise("text before the call", bash,
                         "Note.\n" + tool_call("bash", {{"command", "hi"}}), Expect::Match, {"bash"},
                         {R"({"command":"hi"})"});

    failures += exercise(
        "cut off inside a string", bash,
        "<tool_call>\n<function=bash>\n<parameter=command>\nhello wo", Expect::Partial, {"bash"},
        {R"({"command":"hello wo,)"});
    failures += exercise(
        "duplicate parameter", weather,
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n"
        "<parameter=city>\nLondon\n</parameter>\n</function>\n</tool_call>",
        Expect::Partial, {"get_weather"}, {R"({"city":"Paris",)"});
    failures += exercise(
        "lone cr kept in a closed value", bash,
        "<tool_call>\n<function=bash>\n<parameter=command>\nhello\r</parameter>\n</function>\n"
        "</tool_call>",
        Expect::Match, {"bash"}, {"{\"command\":\"hello\\r\"}"});
    failures += exercise(
        "final lone cr before end of input", bash,
        "<tool_call>\n<function=bash>\n<parameter=command>\nhello\r", Expect::Partial, {"bash"},
        {R"({"command":"hello,)"});
    failures += exercise(
        "cut off inside an integer", calc,
        "<tool_call>\n<function=calc>\n<parameter=n>\n42", Expect::Partial, {"calc"}, {"{,"});
    failures += exercise(
        "cut off inside an array", calc,
        "<tool_call>\n<function=calc>\n<parameter=arr>\n[1, 2", Expect::Partial, {"calc"}, {"{,"});
    failures += exercise(
        "cut off array after an integer", calc,
        "<tool_call>\n<function=calc>\n<parameter=n>\n42\n</parameter>\n<parameter=arr>\n[1, 2",
        Expect::Partial, {"calc"}, {R"({"n":42,)"});
    failures += exercise(
        "trailing content after a streamed call", bash,
        tool_call("bash", {{"command", "hi"}}) + "\nextra", Expect::Partial, {"bash"},
        {R"({"command":"hi"},)"});
    failures += exercise("undeclared tool", bash, tool_call("nope", {{"command", "hi"}}), Expect::Plain,
                         {}, {});
    failures += exercise("plain text", bash, "hello <tool", Expect::Plain, {}, {});
    failures += exercise("trailing space", bash, "hello ", Expect::Plain, {}, {});

    failures += check_disabled(weather, tool_call("get_weather", {{"city", "Paris"}}));
    failures += check_disabled(bash, "<tool_call>\n<function=bash>\n<parameter=command>\nhello wo");
    failures += check_disabled(bash, "hello <tool");

    fi::ToolCallOutputDecoder raw(nullptr, 64, true);
    std::vector<ninfer::ToolCallDelta> deltas;
    const std::string visible = raw.feed("abc<tool_call>", &deltas);
    const auto done           = raw.finish();
    failures += check(visible == "abc<tool_call>" && deltas.empty() && done.content.empty() &&
                          done.tool_calls.empty(),
                      "a decoder without a contract changed the text");

    {
        fi::ToolCallOutputDecoder decoder(bash, 64, true);
        std::vector<ninfer::ToolCallDelta> streamed;
        const std::string text = tool_call("bash", {{"command", "hi"}}) + "\nextra";
        (void)decoder.feed(text, &streamed);
        std::string arguments;
        for (const ninfer::ToolCallDelta& delta : streamed) { arguments += delta.arguments; }
        const auto terminal = decoder.finish();
        const bool terminal_parses = [&] {
            if (terminal.tool_calls.size() != 1) { return false; }
            try {
                return nlohmann::json::parse(terminal.tool_calls[0].arguments_json).is_object();
            } catch (const nlohmann::json::exception&) { return false; }
        }();
        failures += check(arguments == R"({"command":"hi"})" && !terminal_parses &&
                              terminal.tool_calls.size() == 1 &&
                              terminal.tool_calls[0].arguments_json == arguments + "," &&
                              terminal.diagnostics.fallback_reason ==
                                  ninfer::ToolCallParseFallbackReason::TrailingContent,
                          "a rejected streamed call is not valid JSON and keeps its diagnostic");
    }

    fi::ToolCallOutputDecoder finished(bash, 64, true);
    (void)finished.finish();
    bool feed_after_finish = false;
    bool finish_after_finish = false;
    try {
        (void)finished.feed("x");
    } catch (const std::logic_error&) { feed_after_finish = true; }
    try {
        (void)finished.finish();
    } catch (const std::logic_error&) { finish_after_finish = true; }
    failures += check(feed_after_finish && finish_after_finish,
                      "feed or finish after finish was accepted");

    if (failures == 0) { std::cout << "OK Flash-Next tool-call stream\n"; }
    return failures == 0 ? 0 : 1;
}
