#include "models/deepseek_v41/frontend/tool_grammar.h"

#include "models/deepseek_v41/frontend/tokens.h"
#include "ninfer/types/error.h"
#include "text/json_schema.h"

#include "grammar_builder.h"
#include "grammar_functor.h"
#include "json_schema_converter.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::models::deepseek_v41 {
namespace {

using Json = nlohmann::ordered_json;

[[noreturn]] void fail(std::string message) {
    throw RequestError(RequestErrorKind::InvalidToolConstraint, std::move(message), {},
                       RequestErrorSource::Tools);
}

std::string marker_tag(std::string_view body) {
    std::string text = "<";
    text.append(kDsml);
    text.append(body);
    return text;
}

bool safe_name(std::string_view name) {
    return !name.empty() && name.find_first_of("\"<>&\r\n") == std::string_view::npos;
}

// How a parameter may be written: as raw text (string="true"), as JSON (string="false"), or
// both. `literals` narrows raw text to a fixed set (string enum or const).
struct ValueForms {
    bool raw  = false;
    bool json = false;
    std::optional<std::vector<std::string>> literals;
};

ValueForms value_forms(const Json& schema) {
    ValueForms forms;
    if (!schema.is_object()) {
        forms.raw = forms.json = true;
        return forms;
    }
    auto literal_set = [](const Json& values) -> std::optional<std::vector<std::string>> {
        std::vector<std::string> out;
        for (const Json& value : values) {
            if (!value.is_string()) { return std::nullopt; }
            out.push_back(value.get<std::string>());
        }
        return out;
    };
    if (schema.contains("const")) {
        forms.raw  = schema["const"].is_string();
        forms.json = !forms.raw;
        if (forms.raw) { forms.literals = std::vector<std::string>{schema["const"].get<std::string>()}; }
        return forms;
    }
    if (schema.contains("enum") && schema["enum"].is_array()) {
        forms.literals = literal_set(schema["enum"]);
        forms.raw      = forms.literals.has_value();
        forms.json     = !forms.raw;
        return forms;
    }
    for (const char* key : {"anyOf", "oneOf"}) {
        if (!schema.contains(key) || !schema[key].is_array() || schema[key].empty()) { continue; }
        std::vector<std::string> merged;
        bool all_literal = true;
        for (const Json& branch : schema[key]) {
            const ValueForms part = value_forms(branch);
            forms.raw  = forms.raw || part.raw;
            forms.json = forms.json || part.json;
            if (part.raw && part.literals) {
                merged.insert(merged.end(), part.literals->begin(), part.literals->end());
            } else if (part.raw) {
                all_literal = false;
            }
        }
        if (forms.raw && all_literal) { forms.literals = std::move(merged); }
        return forms;
    }
    if (!schema.contains("type")) {
        forms.raw = forms.json = true;
        return forms;
    }
    const Json& type = schema["type"];
    if (type.is_string()) {
        forms.raw  = type.get<std::string>() == "string";
        forms.json = !forms.raw;
        return forms;
    }
    if (type.is_array()) {
        for (const Json& name : type) {
            const bool text = name.is_string() && name.get<std::string>() == "string";
            forms.raw       = forms.raw || text;
            forms.json      = forms.json || !text;
        }
    }
    if (!forms.raw && !forms.json) { forms.json = true; }
    return forms;
}

struct ToolSpec {
    std::string name;
    Json parameters = Json::object();
};

ToolSpec parse_tool(const std::string& text) {
    Json root;
    try {
        root = Json::parse(text);
    } catch (const Json::exception& error) {
        fail(std::string("tool declaration is not JSON: ") + error.what());
    }
    const Json& function = root.is_object() && root.contains("function") ? root["function"] : root;
    if (!function.is_object() || !function.contains("name") || !function["name"].is_string()) {
        fail("tool declaration needs a name");
    }
    ToolSpec tool;
    tool.name = function["name"].get<std::string>();
    if (!safe_name(tool.name)) { fail("tool name cannot contain markup: " + tool.name); }
    if (function.contains("parameters") && !function["parameters"].is_null()) {
        if (!function["parameters"].is_object()) { fail("tool parameters must be an object"); }
        tool.parameters = function["parameters"];
    }
    return tool;
}

std::vector<ToolSpec> select_tools(const std::vector<std::string>& tool_jsons, const ToolChoice& choice) {
    std::vector<ToolSpec> declared;
    declared.reserve(tool_jsons.size());
    for (const std::string& text : tool_jsons) { declared.push_back(parse_tool(text)); }
    if (choice.allowed_names) {
        for (const std::string& name : *choice.allowed_names) {
            const bool found = std::any_of(declared.begin(), declared.end(), [&](const ToolSpec& tool) {
                return tool.name == name;
            });
            if (!found) { fail("tool choice refers to undeclared tool: " + name); }
        }
    }
    std::vector<ToolSpec> selected;
    for (const ToolSpec& tool : declared) {
        if (!choice.allowed_names ||
            std::find(choice.allowed_names->begin(), choice.allowed_names->end(), tool.name) !=
                choice.allowed_names->end()) {
            selected.push_back(tool);
        }
    }
    if (selected.empty() && choice.mode == ToolChoiceMode::Required) {
        fail("required tool choice has no callable tools");
    }
    return selected;
}

xgrammar::Grammar json_value(const Json& schema) {
    try {
        return xgrammar::JSONSchemaToGrammar(schema.dump(), true, std::nullopt, std::nullopt, true,
                                             std::nullopt, false, xgrammar::JSONFormat::kJSON, {});
    } catch (const xgrammar::JSONSchemaCompileError& error) {
        throw RequestError(RequestErrorKind::InvalidJsonSchema,
                           std::string(error.what()) + " at " +
                               (error.pointer.empty() ? "/" : error.pointer),
                           error.pointer, RequestErrorSource::Tools);
    } catch (const xgrammar::LogFatalError& error) {
        throw RequestError(RequestErrorKind::InvalidJsonSchema, error.what(), {},
                           RequestErrorSource::Tools);
    }
}

int parameter_expr(xgrammar::GrammarBuilder& builder, const std::string& key, const Json& schema) {
    const ValueForms forms = value_forms(schema);
    const std::string open  = marker_tag(" parameter name=\"" + key + "\" string=\"");
    const std::string close = "</" + std::string(kDsml) + " parameter>";
    std::vector<int> choices;
    if (forms.raw) {
        int value = 0;
        if (forms.literals && !forms.literals->empty()) {
            std::vector<int> words;
            for (const std::string& word : *forms.literals) {
                words.push_back(word.empty() ? builder.AddEmptyStr() : builder.AddByteString(word));
            }
            value = builder.AddChoices(words);
        } else {
            // The parser ends a value at "</" plus the DSML marker, so a raw value is any text
            // without that sequence; a bare '<' (code, HTML, shell redirects) stays legal.
            value = builder.AddRuleRef(builder.AddRuleWithHint(
                "dsml_text", builder.AddTagDispatch({{}, false, {"</" + std::string(kDsml)}})));
        }
        choices.push_back(builder.AddSequence(
            {builder.AddByteString(open + "true\">"), value, builder.AddByteString(close)}));
    }
    if (forms.json) {
        const int value = builder.AddRuleRef(xgrammar::SubGrammarAdder::Apply(&builder, json_value(schema)));
        choices.push_back(builder.AddSequence(
            {builder.AddByteString(open + "false\">"), value, builder.AddByteString(close)}));
    }
    return builder.AddChoices(choices);
}

int parameters_expr(xgrammar::GrammarBuilder& builder, const Json& schema) {
    if (!schema.contains("properties") || schema["properties"].is_null()) { return builder.AddEmptyStr(); }
    if (!schema["properties"].is_object()) { fail("tool properties must be an object"); }
    std::vector<int> params;
    for (auto it = schema["properties"].begin(); it != schema["properties"].end(); ++it) {
        if (!safe_name(it.key())) { fail("parameter name cannot contain markup: " + it.key()); }
        params.push_back(builder.AddSequence({builder.AddRuleRef(
            builder.AddRuleWithHint("dsml_param", parameter_expr(builder, it.key(), it.value())))}));
    }
    if (params.empty()) { return builder.AddEmptyStr(); }
    // Declared parameters, one per line, in any order. Order, repeats, and missing required
    // ones are left to the client: forcing declared order made the model drop or rename a
    // parameter it wrote early, and tracking which ones were written needs a rule per subset.
    const int any  = builder.AddRuleRef(builder.AddRuleWithHint("dsml_param_any", builder.AddChoices(params)));
    const int more = builder.AddRepeatFromExpr("dsml_params_more",
                                               builder.AddSequence({builder.AddByteString("\n"), any}), 0, -1);
    return builder.AddChoices({builder.AddEmptyStr(), builder.AddSequence({any, more})});
}

int invoke_expr(xgrammar::GrammarBuilder& builder, const ToolSpec& tool) {
    const std::string open = marker_tag(" invoke name=\"" + tool.name + "\">\n");
    const std::string close = "\n</" + std::string(kDsml) + " invoke>";
    return builder.AddSequence({builder.AddByteString(open), parameters_expr(builder, tool.parameters),
                                builder.AddByteString(close)});
}

int call_body(xgrammar::GrammarBuilder& builder, const std::vector<ToolSpec>& tools, bool parallel) {
    std::vector<int> invokes;
    invokes.reserve(tools.size());
    for (const ToolSpec& tool : tools) { invokes.push_back(invoke_expr(builder, tool)); }
    const int one = invokes.size() == 1 ? invokes[0] : builder.AddChoices(invokes);
    if (!parallel) { return one; }
    const int again = builder.AddSequence({builder.AddByteString("\n"), one});
    const int repeat = builder.AddRepeatFromExpr("dsml_invokes", again, 0, -1);
    return builder.AddSequence({one, repeat});
}

xgrammar::Grammar calls_grammar(const std::vector<ToolSpec>& tools, bool parallel, bool required) {
    xgrammar::GrammarBuilder builder;
    const std::string open = "\n\n" + marker_tag(" calls>\n");
    const std::string close = "\n</" + std::string(kDsml) + " calls>";
    const int body = call_body(builder, tools, parallel);
    if (required) {
        const int seq  = builder.AddSequence({builder.AddByteString(open), body, builder.AddByteString(close)});
        const int root = builder.AddRuleWithHint("dsml_root", builder.AddChoices({seq}));
        return xgrammar::GrammarNormalizer::Apply(builder.Get(root));
    }
    const int seq  = builder.AddSequence({body, builder.AddByteString(close)});
    const int rule = builder.AddRuleWithHint("dsml_calls", builder.AddChoices({seq}));
    xgrammar::Grammar::Impl::TagDispatch dispatch;
    dispatch.tag_rule_pairs.emplace_back(open, rule);
    dispatch.loop_after_dispatch = false;
    const int root = builder.AddRuleWithHint("dsml_root", builder.AddTagDispatch(dispatch));
    return xgrammar::GrammarNormalizer::Apply(builder.Get(root));
}

std::string identity_for(const std::vector<std::string>& tool_jsons, const ToolChoice& choice,
                         const std::optional<OutputConstraint>& constraint) {
    std::string key = choice.mode == ToolChoiceMode::Required ? "required" : "auto";
    key.push_back(choice.parallel ? 'p' : '1');
    if (choice.allowed_names) {
        for (const std::string& name : *choice.allowed_names) { key += ":" + name; }
    }
    for (const std::string& tool : tool_jsons) { key += "\n" + tool; }
    if (constraint) {
        key += "\nconstraint:" + std::to_string(static_cast<int>(constraint->kind)) + ":" + constraint->source;
    }
    return key;
}

} // namespace

std::string tool_prefill(const std::optional<std::string>& forced_name) {
    std::string text = "\n\n";
    text += marker_tag(" calls>\n");
    if (!forced_name) { return text; }
    text += marker_tag(" invoke name=\"" + *forced_name + "\">\n");
    return text;
}

std::unique_ptr<text::GrammarSession>
compile_output_grammar(text::GrammarCompiler& compiler, const std::vector<std::string>& tool_jsons,
                       const std::optional<OutputConstraint>& constraint, const ToolChoice& choice,
                       std::string_view reasoning_close, std::string_view continuation) {
    const bool want_tools = choice.mode != ToolChoiceMode::None && !tool_jsons.empty();
    if (choice.mode == ToolChoiceMode::Required && tool_jsons.empty()) {
        fail("required tool choice has no callable tools");
    }
    if (!constraint && !want_tools) { return nullptr; }
    if (!want_tools) { return compiler.compile(*constraint, reasoning_close, continuation); }
    if (constraint && constraint->kind != OutputConstraintKind::JsonObject &&
        constraint->kind != OutputConstraintKind::JsonSchema) {
        fail("tool calls combine only with a JSON response");
    }
    if (constraint && choice.mode == ToolChoiceMode::Required) {
        fail("required tool choice cannot be combined with a response format");
    }

    const std::vector<ToolSpec> tools = select_tools(tool_jsons, choice);
    if (tools.empty()) {
        return constraint ? compiler.compile(*constraint, reasoning_close, continuation) : nullptr;
    }
    const bool required = choice.mode == ToolChoiceMode::Required;
    xgrammar::Grammar grammar = calls_grammar(tools, choice.parallel, required);
    if (constraint) {
        grammar = xgrammar::Grammar::Union({text::build_json_grammar(*constraint), grammar});
    }
    const std::string identity = identity_for(tool_jsons, choice, constraint);
    return compiler.compile_model(
        identity, [grammar]() { return grammar; }, reasoning_close, continuation);
}

} // namespace ninfer::models::deepseek_v41
