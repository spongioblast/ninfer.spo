#include "models/deepseek_v41/frontend/tool_grammar.h"

#include "models/deepseek_v41/frontend/tokens.h"
#include "ninfer/types/error.h"
#include "text/json_schema.h"

#include "grammar_builder.h"
#include "grammar_functor.h"
#include "json_schema_converter.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <stdexcept>
#include <utility>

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

bool raw_string_schema(const Json& schema) {
    if (!schema.is_object() || !schema.contains("type") || !schema["type"].is_string()) { return false; }
    return schema["type"].get<std::string>() == "string";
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
    const bool raw = raw_string_schema(schema);
    std::string open = marker_tag(" parameter name=\"" + key + "\" string=\"");
    open += raw ? "true\">" : "false\">";
    const std::string close = "</" + std::string(kDsml) + " parameter>";
    const int value = raw ? builder.AddCharacterClassStar({{0, 59}, {61, 255}}, false)
                          : builder.AddRuleRef(xgrammar::SubGrammarAdder::Apply(&builder, json_value(schema)));
    return builder.AddSequence(
        {builder.AddByteString(open), value, builder.AddByteString(close)});
}

int parameters_expr(xgrammar::GrammarBuilder& builder, const Json& schema) {
    if (!schema.contains("properties") || schema["properties"].is_null()) { return builder.AddEmptyStr(); }
    if (!schema["properties"].is_object()) { fail("tool properties must be an object"); }
    std::vector<std::string> required;
    if (schema.contains("required") && !schema["required"].is_null()) {
        if (!schema["required"].is_array()) { fail("tool required list must be an array"); }
        for (const Json& name : schema["required"]) {
            if (!name.is_string()) { fail("tool required names must be strings"); }
            required.push_back(name.get<std::string>());
        }
    }
    struct Prop {
        int rule      = 0;
        bool required = false;
    };
    std::vector<Prop> props;
    for (auto it = schema["properties"].begin(); it != schema["properties"].end(); ++it) {
        if (!safe_name(it.key())) { fail("parameter name cannot contain markup: " + it.key()); }
        Prop prop;
        prop.required = std::find(required.begin(), required.end(), it.key()) != required.end();
        prop.rule =
            builder.AddRuleWithHint("dsml_param", parameter_expr(builder, it.key(), it.value()));
        props.push_back(prop);
    }
    // Parameters appear in declared order, one per line, optional ones may be skipped.
    // first[i] covers parameters i.. when none has been written yet; rest[i] covers them
    // after one has, so each starts with a newline. Two rules per parameter keeps the
    // grammar linear instead of one branch per subset of optional parameters.
    const std::size_t count = props.size();
    std::vector<int> first(count + 1);
    std::vector<int> rest(count + 1);
    first[count] = builder.AddRuleWithHint("dsml_params_end", builder.AddEmptyStr());
    rest[count]  = first[count];
    for (std::size_t i = count; i-- > 0;) {
        std::vector<int> lead{builder.AddSequence(
            {builder.AddRuleRef(props[i].rule), builder.AddRuleRef(rest[i + 1])})};
        std::vector<int> follow{builder.AddSequence({builder.AddByteString("\n"),
                                                     builder.AddRuleRef(props[i].rule),
                                                     builder.AddRuleRef(rest[i + 1])})};
        if (!props[i].required) {
            lead.push_back(builder.AddSequence({builder.AddRuleRef(first[i + 1])}));
            follow.push_back(builder.AddSequence({builder.AddRuleRef(rest[i + 1])}));
        }
        first[i] = builder.AddRuleWithHint("dsml_params", builder.AddChoices(lead));
        rest[i]  = builder.AddRuleWithHint("dsml_params_more", builder.AddChoices(follow));
    }
    return builder.AddRuleRef(first[0]);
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
