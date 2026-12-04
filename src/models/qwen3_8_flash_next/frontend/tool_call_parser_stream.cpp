#include "models/qwen3_8_flash_next/frontend/tool_call_parser.h"
#include "models/qwen3_8_flash_next/frontend/tool_call_parser_internal.h"

#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::models::qwen3_8_flash_next::frontend_internal {

ToolCallOutputDecoder::ToolCallOutputDecoder(std::shared_ptr<const ToolCallOutputContract> contract,
                                             std::size_t max_tool_name_length, bool stream_calls)
    : contract_(std::move(contract)), max_tool_name_length_(max_tool_name_length),
      stream_calls_(stream_calls) {}

std::string ToolCallOutputDecoder::feed(std::string_view text, std::vector<ToolCallDelta>* calls) {
    if (finished_) { throw std::logic_error("tool-call output decoder is already finished"); }
    if (text.empty()) { return {}; }
    if (!contract_) { return std::string(text); }
    if (saw_tool_marker_) {
        tool_region_.append(text);
        if (stream_calls_ && calls != nullptr && !broken_) { scan(*calls); }
        return {};
    }

    std::string visible;
    for (std::size_t index = 0; index < text.size(); ++index) {
        const char byte = text[index];
        if (marker_prefix_bytes_ != 0) {
            if (byte == kToolOpen[marker_prefix_bytes_]) {
                ++marker_prefix_bytes_;
                if (marker_prefix_bytes_ == kToolOpen.size()) {
                    tool_region_ = std::move(trailing_whitespace_);
                    trailing_whitespace_.clear();
                    tool_region_.append(kToolOpen);
                    tool_region_.append(text.substr(index + 1));
                    marker_prefix_bytes_ = 0;
                    saw_tool_marker_     = true;
                    break;
                }
                continue;
            }
            visible.append(trailing_whitespace_);
            trailing_whitespace_.clear();
            visible.append(kToolOpen.substr(0, marker_prefix_bytes_));
            marker_prefix_bytes_ = 0;
        }

        if (byte == kToolOpen.front()) {
            marker_prefix_bytes_ = 1;
        } else if (is_format_whitespace(byte)) {
            trailing_whitespace_.push_back(byte);
        } else {
            visible.append(trailing_whitespace_);
            trailing_whitespace_.clear();
            visible.push_back(byte);
        }
    }
    if (stream_calls_ && calls != nullptr && saw_tool_marker_ && !broken_) { scan(*calls); }
    return visible;
}

std::size_t ToolCallOutputDecoder::tool_call_progress_bytes() const noexcept {
    return saw_tool_marker_ ? tool_region_.size() : 0;
}

ToolCallOutputDecoder::Terminal ToolCallOutputDecoder::finish() {
    if (finished_) { throw std::logic_error("tool-call output decoder is already finished"); }
    finished_ = true;
    if (!contract_) { return {}; }

    ParsedToolCallOutput parsed =
        parse_qwen_tool_call_output(tool_region_, max_tool_name_length_, *contract_);
    if (!streamed_.empty()) {
        const auto streamed_matches = [&] {
            if (!parsed.is_tool_call_response || parsed.tool_calls.size() != streamed_.size()) {
                return false;
            }
            for (std::size_t index = 0; index < streamed_.size(); ++index) {
                const GeneratedToolCall& terminal = parsed.tool_calls[index];
                if (streamed_[index].name != terminal.name ||
                    !terminal.arguments_json.starts_with(streamed_[index].arguments_sent)) {
                    return false;
                }
            }
            return true;
        };
        if (streamed_matches()) {
            trailing_whitespace_.clear();
            tool_region_.clear();
            marker_prefix_bytes_ = 0;
            return Terminal{.content     = {},
                            .tool_calls  = std::move(parsed.tool_calls),
                            .diagnostics = parsed.diagnostics};
        }
        if (parsed.is_tool_call_response &&
            parsed.diagnostics.fallback_reason == FallbackReason::None) {
            parsed.diagnostics.fallback_reason = FallbackReason::MalformedStructure;
        }
        std::vector<GeneratedToolCall> calls;
        calls.reserve(streamed_.size());
        for (const StreamedCall& call : streamed_) {
            std::string arguments = call.arguments_sent;
            arguments.push_back(kRejectedArgumentTail);
            calls.push_back(
                GeneratedToolCall{.name = call.name, .arguments_json = std::move(arguments)});
        }
        return Terminal{
            .content = {}, .tool_calls = std::move(calls), .diagnostics = parsed.diagnostics};
    }

    if (saw_tool_marker_ && parsed.is_tool_call_response) {
        trailing_whitespace_.clear();
        tool_region_.clear();
        marker_prefix_bytes_ = 0;
        return Terminal{.content     = {},
                        .tool_calls  = std::move(parsed.tool_calls),
                        .diagnostics = parsed.diagnostics};
    }

    std::string tail = std::move(trailing_whitespace_);
    tail.append(kToolOpen.substr(0, marker_prefix_bytes_));
    marker_prefix_bytes_ = 0;
    tail += tool_region_;
    tool_region_.clear();
    return Terminal{
        .content = std::move(tail), .tool_calls = {}, .diagnostics = parsed.diagnostics};
}

void ToolCallOutputDecoder::skip_scan_whitespace() {
    skip_format_whitespace(tool_region_, scan_);
}

bool ToolCallOutputDecoder::append_arguments(std::vector<ToolCallDelta>& pending,
                                             std::string_view fragment) {
    if (fragment.empty()) { return true; }
    if (streamed_.empty()) { return false; }
    streamed_.back().arguments_sent.append(fragment);
    pending.push_back(ToolCallDelta{
        .index     = static_cast<std::uint32_t>(streamed_.size() - 1),
        .arguments = std::string(fragment),
    });
    return true;
}

void ToolCallOutputDecoder::scan(std::vector<ToolCallDelta>& calls) {
    std::vector<ToolCallDelta> pending;
    while (!broken_) {
        const std::size_t scan_before    = scan_;
        const ScanState state_before     = scan_state_;
        const std::size_t pending_before = pending.size();
        ScanStep step                    = ScanStep::Broken;
        // commit_preview runs on the engine worker. An exception here fails every request.
        try {
            step = next_step(pending);
        } catch (const std::logic_error&) {
            pending.resize(pending_before);
            broken_ = true;
            break;
        }
        if (step == ScanStep::NeedMore) { break; }
        if (step == ScanStep::Broken) {
            broken_ = true;
            break;
        }
        if (scan_ == scan_before && scan_state_ == state_before) {
            broken_ = true;
            break;
        }
    }

    std::vector<ToolCallDelta> merged;
    for (ToolCallDelta& delta : pending) {
        if (!merged.empty() && merged.back().index == delta.index) {
            if (merged.back().name.empty()) { merged.back().name = std::move(delta.name); }
            merged.back().arguments += delta.arguments;
        } else {
            merged.push_back(std::move(delta));
        }
    }
    for (ToolCallDelta& delta : merged) { calls.push_back(std::move(delta)); }
}

ToolCallOutputDecoder::ScanStep
ToolCallOutputDecoder::next_step(std::vector<ToolCallDelta>& pending) {
    switch (scan_state_) {
    case ScanState::ExpectCallOpen:
        return expect_call_open();
    case ScanState::ExpectFunction:
        return expect_function(pending);
    case ScanState::ExpectParameter:
        return expect_parameter(pending);
    case ScanState::BufferedValue:
        return buffered_value(pending);
    case ScanState::StringValue:
        return string_value(pending);
    case ScanState::ExpectCallClose:
        return expect_call_close();
    }
    return ScanStep::Broken;
}

ToolCallOutputDecoder::ScanStep ToolCallOutputDecoder::expect_call_open() {
    skip_scan_whitespace();
    if (scan_ == tool_region_.size()) { return ScanStep::NeedMore; }
    const std::string_view rest(std::string_view(tool_region_).substr(scan_));
    if (proper_tag_prefix(rest, kToolOpen)) { return ScanStep::NeedMore; }
    if (!rest.starts_with(kToolOpen)) { return ScanStep::Broken; }
    scan_ += kToolOpen.size();
    scan_state_ = ScanState::ExpectFunction;
    return ScanStep::Advanced;
}

ToolCallOutputDecoder::ScanStep
ToolCallOutputDecoder::expect_function(std::vector<ToolCallDelta>& pending) {
    skip_scan_whitespace();
    if (scan_ == tool_region_.size()) { return ScanStep::NeedMore; }
    const std::string_view rest(std::string_view(tool_region_).substr(scan_));
    if (proper_tag_prefix(rest, kFunctionOpen)) { return ScanStep::NeedMore; }
    if (!rest.starts_with(kFunctionOpen)) { return ScanStep::Broken; }
    const std::size_t name_begin = scan_ + kFunctionOpen.size();
    const std::size_t name_end   = tool_region_.find('>', name_begin);
    if (name_end == std::string::npos) { return ScanStep::NeedMore; }
    const std::string name = tool_region_.substr(name_begin, name_end - name_begin);
    if (!valid_function_name(name, max_tool_name_length_)) { return ScanStep::Broken; }
    const ToolCallOutputContract::Tool* tool = find_tool_contract(*contract_, name);
    if (contract_->enforce_declared_names && tool == nullptr) { return ScanStep::Broken; }
    tool_ = tool != nullptr && tool->unambiguous ? tool : nullptr;

    const auto index = static_cast<std::uint32_t>(streamed_.size());
    streamed_.push_back(StreamedCall{.name = name, .arguments_sent = "{"});
    pending.push_back(ToolCallDelta{.index = index, .name = name, .arguments = "{"});
    scan_       = name_end + 1;
    scan_state_ = ScanState::ExpectParameter;
    return ScanStep::Advanced;
}

ToolCallOutputDecoder::ScanStep
ToolCallOutputDecoder::expect_parameter(std::vector<ToolCallDelta>& pending) {
    skip_scan_whitespace();
    if (scan_ == tool_region_.size()) { return ScanStep::NeedMore; }
    const std::string_view rest(std::string_view(tool_region_).substr(scan_));
    if (rest.starts_with(kFunctionClose)) {
        if (!append_arguments(pending, "}")) { return ScanStep::Broken; }
        scan_ += kFunctionClose.size();
        scan_state_ = ScanState::ExpectCallClose;
        return ScanStep::Advanced;
    }
    if (rest.starts_with(kParamOpen)) {
        const std::size_t name_begin = scan_ + kParamOpen.size();
        const std::size_t name_end   = tool_region_.find('>', name_begin);
        if (name_end == std::string::npos) { return ScanStep::NeedMore; }
        const std::string name = tool_region_.substr(name_begin, name_end - name_begin);
        if (name.empty()) { return ScanStep::Broken; }
        const bool duplicate = std::any_of(
            streamed_.back().parameter_names_seen.begin(),
            streamed_.back().parameter_names_seen.end(),
            [&](const std::string& seen) { return seen == name; });
        if (duplicate) { return ScanStep::Broken; }

        parameter_ = tool_ == nullptr ? nullptr : find_parameter_contract(*tool_, name);
        const bool streamable =
            tool_ != nullptr && parameter_ != nullptr &&
            parameter_->policy == ToolCallOutputContract::NormalizationPolicy::DeclaredTypes &&
            admits_type(parameter_->types, ToolCallOutputContract::SchemaType::String);
        streamed_.back().parameter_names_seen.push_back(name);
        parameter_name_  = name;
        value_begin_     = name_end + 1;
        scan_            = value_begin_;
        released_        = 0;
        framing_skip_    = 0;
        framing_checked_ = false;
        if (streamable) {
            std::string fragment;
            if (streamed_.back().any_parameter_emitted) { fragment.push_back(','); }
            fragment += encode_json_string(name);
            fragment += ":\"";
            if (!append_arguments(pending, fragment)) { return ScanStep::Broken; }
            streamed_.back().any_parameter_emitted = true;
            scan_state_                            = ScanState::StringValue;
        } else {
            scan_state_ = ScanState::BufferedValue;
        }
        return ScanStep::Advanced;
    }
    if (proper_tag_prefix(rest, kFunctionClose) || proper_tag_prefix(rest, kParamOpen)) {
        return ScanStep::NeedMore;
    }
    return ScanStep::Broken;
}

ToolCallOutputDecoder::ScanStep
ToolCallOutputDecoder::buffered_value(std::vector<ToolCallDelta>& pending) {
    std::size_t value_end = 0;
    if (!find_parameter_close(tool_region_, value_begin_, value_end)) { return ScanStep::NeedMore; }
    const std::string_view raw(
        std::string_view(tool_region_).substr(value_begin_, value_end - value_begin_));
    NormalizedParameter normalized = normalize_parameter(raw, parameter_);
    if (tool_ != nullptr && parameter_ == nullptr) {
        normalized.disposition = ParameterNormalization::SchemaMismatch;
    }
    if (normalized.disposition != ParameterNormalization::Omitted) {
        std::string fragment;
        if (streamed_.back().any_parameter_emitted) { fragment.push_back(','); }
        fragment += encode_json_string(parameter_name_);
        fragment.push_back(':');
        fragment += normalized.json_value;
        if (!append_arguments(pending, fragment)) { return ScanStep::Broken; }
        streamed_.back().any_parameter_emitted = true;
    }
    scan_            = value_end + kParamClose.size();
    parameter_       = nullptr;
    parameter_name_.clear();
    scan_state_ = ScanState::ExpectParameter;
    return ScanStep::Advanced;
}

ToolCallOutputDecoder::ScanStep
ToolCallOutputDecoder::string_value(std::vector<ToolCallDelta>& pending) {
    std::size_t value_end = 0;
    const bool closed     = find_parameter_close(tool_region_, value_begin_, value_end);
    const std::string_view region(tool_region_);
    const std::string_view raw =
        closed ? region.substr(value_begin_, value_end - value_begin_) : region.substr(value_begin_);
    if (!framing_checked_) {
        if (!closed && (raw.empty() || (raw.size() == 1 && raw.front() == '\r'))) {
            return ScanStep::NeedMore;
        }
        if (raw.starts_with("\r\n")) {
            framing_skip_ = 2;
        } else if (raw.starts_with('\n')) {
            framing_skip_ = 1;
        } else {
            framing_skip_ = 0;
        }
        framing_checked_ = true;
    }
    if (framing_skip_ > raw.size()) {
        if (!closed) { return ScanStep::NeedMore; }
        framing_skip_ = raw.size();
    }
    const std::string_view body = raw.substr(framing_skip_);

    if (closed) {
        const std::string_view framed = remove_parameter_framing_newlines(raw);
        if (released_ > body.size() || framed.size() < released_ ||
            framed.substr(0, released_) != body.substr(0, released_)) {
            return ScanStep::Broken;
        }
        const std::optional<std::string> tail = json_string_body(framed.substr(released_));
        if (!tail || !append_arguments(pending, *tail) || !append_arguments(pending, "\"")) {
            return ScanStep::Broken;
        }
        scan_            = value_end + kParamClose.size();
        released_        = 0;
        framing_skip_    = 0;
        framing_checked_ = false;
        parameter_       = nullptr;
        parameter_name_.clear();
        scan_state_ = ScanState::ExpectParameter;
        return ScanStep::Advanced;
    }

    const std::size_t hold = string_value_hold(body);
    if (hold < released_) { return ScanStep::Broken; }
    if (hold > released_) {
        const std::optional<std::string> piece =
            json_string_body(body.substr(released_, hold - released_));
        if (!piece || !append_arguments(pending, *piece)) { return ScanStep::Broken; }
        released_ = hold;
    }
    return ScanStep::NeedMore;
}

ToolCallOutputDecoder::ScanStep ToolCallOutputDecoder::expect_call_close() {
    skip_scan_whitespace();
    if (scan_ == tool_region_.size()) { return ScanStep::NeedMore; }
    const std::string_view rest(std::string_view(tool_region_).substr(scan_));
    if (proper_tag_prefix(rest, kToolClose)) { return ScanStep::NeedMore; }
    if (!rest.starts_with(kToolClose)) { return ScanStep::Broken; }
    scan_ += kToolClose.size();
    tool_       = nullptr;
    parameter_  = nullptr;
    scan_state_ = ScanState::ExpectCallOpen;
    return ScanStep::Advanced;
}

} // namespace ninfer::models::qwen3_8_flash_next::frontend_internal
