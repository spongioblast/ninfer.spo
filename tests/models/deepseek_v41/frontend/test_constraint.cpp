#include "models/deepseek_v41/frontend/frontend.h"
#include "models/deepseek_v41/frontend/tokens.h"
#include "models/deepseek_v41/frontend/tokenizer.h"
#include "models/deepseek_v41/frontend/tool_grammar.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ninfer::ChatMessage;
using ninfer::ChatRole;
using ninfer::FinishReason;
using ninfer::MessagePart;
using ninfer::MessagePartKind;
using ninfer::OutputConstraint;
using ninfer::OutputConstraintKind;
using ninfer::PreparationControl;
using ninfer::PromptInput;
using ninfer::TokenId;
using ninfer::ToolChoice;
using ninfer::ToolChoiceMode;
using ninfer::models::deepseek_v41::Frontend;
using ninfer::models::deepseek_v41::FrontendResources;
using ninfer::models::deepseek_v41::kDsml;
using ninfer::models::deepseek_v41::OutputSession;

std::string read_file(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) { throw std::runtime_error("cannot read " + path.string()); }
    return std::string(std::istreambuf_iterator<char>(input), {});
}

int fail(const std::string& message) {
    std::cerr << message << '\n';
    return 1;
}

std::string dsml(std::string_view body) {
    std::string text = "<";
    text.append(kDsml);
    text.append(body);
    return text;
}

PromptInput hello(bool thinking) {
    PromptInput input;
    ChatMessage message;
    message.role = ChatRole::User;
    MessagePart part;
    part.kind = MessagePartKind::Text;
    part.text = "Hello";
    message.parts.push_back(std::move(part));
    input.messages.push_back(std::move(message));
    input.options.enable_thinking = thinking;
    return input;
}

bool accepts(OutputSession& session, const std::vector<TokenId>& ids) {
    try {
        const auto decision = session.preview_model(ids, 4096, FinishReason::OutputLimit);
        if (decision.accepted_tokens != ids.size()) { return false; }
        const auto published = session.commit_preview();
        (void)published;
        return true;
    } catch (const std::logic_error&) { return false; }
}

const char* kTool =
    R"({"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"city":{"type":"string"},"limit":{"type":"integer"}},"required":["city","limit"]}}})";

std::string call_block(bool city_is_text) {
    std::string text = "\n\n";
    text += dsml(" calls>\n");
    text += dsml(" invoke name=\"lookup\">\n");
    text += dsml(std::string(" parameter name=\"city\" string=\"") + (city_is_text ? "true" : "false") +
                 "\">");
    text += city_is_text ? "Beijing" : "\"Beijing\"";
    text += "</";
    text.append(kDsml);
    text += " parameter>\n";
    text += dsml(" parameter name=\"limit\" string=\"false\">2</");
    text.append(kDsml);
    text += " parameter>\n</";
    text.append(kDsml);
    text += " invoke>\n</";
    text.append(kDsml);
    text += " calls>";
    return text;
}

} // namespace

int main() {
    try {
    const auto root = std::filesystem::path(NINFER_DEEPSEEK_OFFICIAL);
    const auto tokenizer_json = read_file(root / "tokenizer.json");
    ninfer::models::deepseek_v41::Tokenizer tokenizer(tokenizer_json);
    FrontendResources resources;
    resources.tokenizer_json         = tokenizer_json;
    resources.config_json            = read_file(root / "config.json");
    resources.generation_config_json = R"({"eos_token_id":1})";
    Frontend frontend(std::move(resources));

    OutputConstraint schema;
    schema.kind   = OutputConstraintKind::JsonSchema;
    schema.source = R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false})";
    auto json_prompt = frontend.prepare(hello(false), PreparationControl{});
    auto json_session =
        frontend.make_output_session(json_prompt, {}, {}, {}, schema, {});
    if (!json_session.constrained()) { return fail("json schema session is not constrained"); }
    std::vector<std::uint32_t> words(
        (static_cast<std::size_t>(tokenizer.vocab_size()) + 31) / 32, 0);
    const auto dead = json_session.grammar_masks({}, words);
    (void)dead;
    if (std::all_of(words.begin(), words.end(), [](std::uint32_t word) { return word == 0; })) {
        return fail("json schema mask is empty");
    }
    if (!accepts(json_session, frontend.tokenize_text(R"({"city":"Beijing"})"))) {
        return fail("json schema rejected a matching object");
    }
    auto rejected = frontend.make_output_session(json_prompt, {}, {}, {}, schema, {});
    if (accepts(rejected, frontend.tokenize_text(R"({"city":1})"))) {
        return fail("json schema accepted a number for a string");
    }

    auto thinking_prompt = frontend.prepare(hello(true), PreparationControl{});
    if (!thinking_prompt.summary().starts_in_reasoning) { return fail("thinking prompt did not open think"); }
    auto reasoning = frontend.make_output_session(thinking_prompt, {}, {}, {}, schema, {});
    if (!accepts(reasoning, frontend.tokenize_text("Hello"))) {
        return fail("reasoning text was constrained");
    }
    if (!accepts(reasoning, frontend.tokenize_text("</think>{\"city\":\"Beijing\"}"))) {
        return fail("json after think end was rejected");
    }

    auto tool_input = hello(false);
    tool_input.options.tool_jsons = {kTool};
    auto tool_prompt = frontend.prepare(std::move(tool_input), PreparationControl{});
    ToolChoice required;
    required.mode     = ToolChoiceMode::Required;
    required.parallel = false;
    auto whole = frontend.make_output_session(tool_prompt, {}, {}, {}, {}, required);
    if (!accepts(whole, frontend.tokenize_text(call_block(true)))) {
        return fail("a valid DSML call was rejected");
    }
    auto broken = frontend.make_output_session(tool_prompt, {}, {}, {}, {}, required);
    if (accepts(broken, frontend.tokenize_text(call_block(false)))) {
        return fail("a string parameter marked string=false was accepted");
    }

    required.allowed_names = std::vector<std::string>{"lookup"};
    frontend.apply_tool_choice(tool_prompt, required);
    const auto prefill = frontend.tokenize_text(ninfer::models::deepseek_v41::tool_prefill(std::string{"lookup"}));
    if (tool_prompt.tokens().size() < prefill.size() ||
        !std::equal(prefill.begin(), prefill.end(), tool_prompt.tokens().end() - static_cast<std::ptrdiff_t>(prefill.size()))) {
        return fail("named tool choice did not append the invoke opener");
    }
    auto named = frontend.make_output_session(tool_prompt, {}, {}, {}, {}, required);
    const auto full = call_block(true);
    const auto opener = ninfer::models::deepseek_v41::tool_prefill(std::string{"lookup"});
    if (full.rfind(opener, 0) != 0) { return fail("call block does not start with the opener"); }
    if (!accepts(named, frontend.tokenize_text(full.substr(opener.size())))) {
        return fail("named tool choice rejected the parameter tail");
    }

    ToolChoice region;
    region.mode     = ToolChoiceMode::Required;
    region.parallel = false;
    auto region_input = hello(false);
    region_input.options.tool_jsons = {kTool};
    auto region_prompt = frontend.prepare(std::move(region_input), PreparationControl{});
    frontend.apply_tool_choice(region_prompt, region);
    const auto region_prefill = frontend.tokenize_text(ninfer::models::deepseek_v41::tool_prefill(std::nullopt));
    if (region_prompt.tokens().size() < region_prefill.size() ||
        !std::equal(region_prefill.begin(), region_prefill.end(),
                    region_prompt.tokens().end() - static_cast<std::ptrdiff_t>(region_prefill.size()))) {
        return fail("required tool choice did not append the calls opener");
    }
    std::cout << "constraints ok\n";
    return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
