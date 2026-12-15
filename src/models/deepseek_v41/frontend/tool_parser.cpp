#include "models/deepseek_v41/frontend/tool_parser.h"

#include "models/deepseek_v41/frontend/tokens.h"

namespace ninfer::models::deepseek_v41 {
namespace {

constexpr char kRejectedTail = ',';

std::size_t hold_length(std::string_view text) {
    if (text.empty()) { return 0; }
    std::size_t end = text.size();
    if (text[end - 1] == '<') { --end; }
    std::size_t index = end;
    while (index > 0 && text[index - 1] == '\n') { --index; }
    if (end != text.size() || index != end) { return text.size() - index; }
    return 0;
}

} // namespace

DsmlParser::DsmlParser(bool start_reasoning, bool parse_tools, bool stream_calls)
    : phase_(start_reasoning ? Phase::Reason : Phase::Content), parse_tools_(parse_tools),
      stream_calls_(stream_calls), strip_newlines_(true) {}

void DsmlParser::begin_forced(std::string name) {
    phase_                   = Phase::Param;
    call_.name               = std::move(name);
    call_.streamed           = false;
    diagnostics_.marker_seen = true;
    any_streamed_            = false;
}

void DsmlParser::begin_region() {
    phase_                   = Phase::Calls;
    diagnostics_.marker_seen = true;
}

ParserUpdate DsmlParser::flush_plain(bool to_reasoning) {
    ParserUpdate update;
    if (strip_newlines_) {
        std::size_t index = 0;
        while (index < pending_.size() && pending_[index] == '\n') { ++index; }
        if (index == pending_.size()) { return update; }
        pending_.erase(0, index);
        strip_newlines_ = false;
    }
    auto& target = to_reasoning ? update.reasoning : update.content;
    target       = std::move(pending_);
    pending_.clear();
    return update;
}

void DsmlParser::note_hold(std::string& emitted) {
    if (!parse_tools_) { return; }
    const std::size_t hold = hold_length(pending_);
    if (hold >= pending_.size()) {
        emitted.clear();
        return;
    }
    emitted = pending_.substr(0, pending_.size() - hold);
    pending_.erase(0, pending_.size() - hold);
}

bool DsmlParser::ends_with_open(std::string& prefix) const {
    if (pending_.empty() || pending_.back() != '<') { return false; }
    std::size_t start = pending_.size() - 1;
    while (start > 0 && pending_[start - 1] == '\n') { --start; }
    prefix = pending_.substr(start);
    return true;
}

void DsmlParser::enter_calls(std::string prefix) {
    opener_   = std::move(prefix);
    opener_  += kDsml;
    region_.clear();
    marks_.clear();
    cursor_ = 0;
    phase_  = Phase::Calls;
    diagnostics_.marker_seen = true;
}

void DsmlParser::append_tool(std::string_view bytes, bool dsml) {
    region_.append(bytes);
    marks_.insert(marks_.end(), bytes.size(), dsml ? 1 : 0);
}

bool DsmlParser::plain_at(std::size_t index, std::string_view literal) const {
    if (index + literal.size() > region_.size()) { return false; }
    if (region_.compare(index, literal.size(), literal) != 0) { return false; }
    for (std::size_t step = 0; step < literal.size(); ++step) {
        if (marks_[index + step]) { return false; }
    }
    return true;
}

bool DsmlParser::dsml_at(std::size_t index) const {
    if (index + kDsml.size() > region_.size()) { return false; }
    if (region_.compare(index, kDsml.size(), kDsml) != 0) { return false; }
    for (std::size_t step = 0; step < kDsml.size(); ++step) {
        if (!marks_[index + step]) { return false; }
    }
    return true;
}

void DsmlParser::emit(std::string_view fragment, ParserUpdate& update) {
    call_.arguments.append(fragment);
    if (!stream_calls_ || fragment.empty()) { return; }
    ToolCallDelta delta;
    delta.index = next_index_;
    if (!call_.streamed) {
        delta.name    = call_.name;
        call_.streamed = true;
        any_streamed_  = true;
    }
    delta.arguments = std::string(fragment);
    update.deltas.push_back(std::move(delta));
}

std::string DsmlParser::escape_string(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (unsigned char byte : text) {
        switch (byte) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (byte < 0x20) {
                constexpr char hex[] = "0123456789abcdef";
                out += "\\u00";
                out.push_back(hex[byte >> 4]);
                out.push_back(hex[byte & 0x0F]);
            } else {
                out.push_back(static_cast<char>(byte));
            }
            break;
        }
    }
    return out;
}

void DsmlParser::close_invoke(ParserUpdate& update) {
    if (!call_.any_parameter) {
        emit("{}", update);
    } else {
        emit("}", update);
    }
    GeneratedToolCall call;
    call.name           = call_.name;
    call.arguments_json = call_.arguments;
    calls_.push_back(std::move(call));
    ++diagnostics_.structured_call_count;
    ++next_index_;
    call_ = {};
    phase_ = Phase::Calls;
}

bool DsmlParser::holds_open(std::size_t index) const {
    if (index >= region_.size()) { return true; }
    const std::string_view heads[] = {"invoke name=\"", "parameter name=", "</"};
    const std::size_t tail         = region_.size() - index;
    for (const std::string_view head : heads) {
        if (tail >= head.size() || region_.compare(index, tail, head, 0, tail) != 0) { continue; }
        bool marked = false;
        for (std::size_t step = 0; step < tail; ++step) { marked = marked || marks_[index + step]; }
        if (!marked) { return true; }
    }
    if (!plain_at(index, "</")) { return false; }
    const std::size_t at   = index + 2;
    const std::size_t have = region_.size() - at;
    const std::size_t n    = std::min(have, kDsml.size());
    if (region_.compare(at, n, kDsml, 0, n) != 0) { return false; }
    for (std::size_t step = 0; step < n; ++step) {
        if (!marks_[at + step]) { return false; }
    }
    if (n < kDsml.size()) { return true; }
    const std::string_view tags[] = {" calls>", "tool_calls>", " parameter>", " invoke>"};
    const std::size_t rest         = have - n;
    for (const std::string_view tag : tags) {
        if (rest >= tag.size() || region_.compare(at + n, rest, tag, 0, rest) != 0) { continue; }
        bool marked = false;
        for (std::size_t step = 0; step < rest; ++step) { marked = marked || marks_[at + n + step]; }
        if (!marked) { return true; }
    }
    return false;
}

void DsmlParser::close_calls(ParserUpdate& update) {
    pending_ = region_.substr(cursor_);
    phase_   = Phase::Content;
    opener_.clear();
    region_.clear();
    marks_.clear();
    cursor_          = 0;
    strip_newlines_  = false;
    std::string emitted = pending_;
    note_hold(emitted);
    update.content += emitted;
}

void DsmlParser::fail_region(ParserUpdate& update) {
    if (diagnostics_.fallback_reason == ToolCallParseFallbackReason::None) {
        diagnostics_.fallback_reason = ToolCallParseFallbackReason::MalformedStructure;
    }
    if (call_.streamed) {
        emit(std::string(1, kRejectedTail), update);
        GeneratedToolCall call;
        call.name           = call_.name;
        call.arguments_json = call_.arguments;
        calls_.push_back(std::move(call));
    } else if (!any_streamed_) {
        update.content += opener_;
        update.content += region_;
    }
    phase_ = Phase::Content;
    opener_.clear();
    region_.clear();
    marks_.clear();
    cursor_ = 0;
    call_   = {};
}

bool DsmlParser::scan_calls(ParserUpdate& update) {
    const std::string_view invoke = "invoke name=\"";
    const std::string_view end_a  = " calls>";
    const std::string_view end_b  = "tool_calls>";
    while (cursor_ < region_.size()) {
        if (plain_at(cursor_, invoke)) {
            cursor_ += invoke.size();
            phase_ = Phase::Name;
            return true;
        }
        if (plain_at(cursor_, "</") && dsml_at(cursor_ + 2)) {
            const std::size_t after = cursor_ + 2 + kDsml.size();
            if (plain_at(after, end_a)) {
                cursor_ = after + end_a.size();
                close_calls(update);
                return true;
            }
            if (plain_at(after, end_b)) {
                cursor_ = after + end_b.size();
                close_calls(update);
                return true;
            }
        }
        if (holds_open(cursor_)) { return false; }
        ++cursor_;
    }
    return false;
}

bool DsmlParser::scan_name(ParserUpdate& update) {
    const auto quote = region_.find('"', cursor_);
    if (quote == std::string::npos) { return false; }
    for (std::size_t index = cursor_; index < quote; ++index) {
        if (marks_[index]) { return false; }
    }
    call_.name = region_.substr(cursor_, quote - cursor_);
    cursor_    = quote + 1;
    phase_     = Phase::AfterName;
    if (stream_calls_) {
        ToolCallDelta delta;
        delta.index     = next_index_;
        delta.name      = call_.name;
        call_.streamed  = true;
        any_streamed_   = true;
        update.deltas.push_back(std::move(delta));
    }
    return true;
}

bool DsmlParser::scan_after_name(ParserUpdate&) {
    if (cursor_ >= region_.size()) { return false; }
    if (marks_[cursor_] || region_[cursor_] != '>') { return false; }
    ++cursor_;
    if (cursor_ < region_.size() && !marks_[cursor_] && region_[cursor_] == '\n') { ++cursor_; }
    phase_ = Phase::Param;
    return true;
}

bool DsmlParser::scan_param(ParserUpdate& update) {
    const std::string_view parameter = "parameter name=";
    const std::string_view invoke_end = " invoke>";
    while (cursor_ < region_.size()) {
        if (plain_at(cursor_, parameter)) {
            emit(call_.any_parameter ? ", " : "{", update);
            call_.any_parameter = true;
            cursor_ += parameter.size();
            phase_ = Phase::Attr;
            return true;
        }
        if (plain_at(cursor_, "</") && dsml_at(cursor_ + 2)) {
            const std::size_t after = cursor_ + 2 + kDsml.size();
            if (plain_at(after, invoke_end)) {
                cursor_ = after + invoke_end.size();
                close_invoke(update);
                return true;
            }
        }
        if (holds_open(cursor_)) { return false; }
        ++cursor_;
    }
    return false;
}

bool DsmlParser::scan_attr(ParserUpdate& update) {
    if (!call_.key_closed) {
        const auto space = region_.find(' ', cursor_);
        if (space == std::string::npos) {
            if (cursor_ < region_.size()) {
                emit(region_.substr(cursor_), update);
                cursor_ = region_.size();
            }
            return false;
        }
        for (std::size_t index = cursor_; index < space; ++index) {
            if (marks_[index]) { return false; }
        }
        emit(region_.substr(cursor_, space - cursor_), update);
        emit(": ", update);
        cursor_          = space + 1;
        call_.key_closed = true;
    }
    const std::string_view as_string = "string=\"true\">";
    const std::string_view as_json   = "string=\"false\">";
    if (plain_at(cursor_, as_string)) {
        call_.string_value = true;
        call_.key_closed   = false;
        emit("\"", update);
        cursor_ += as_string.size();
        phase_ = Phase::Value;
        return true;
    }
    if (plain_at(cursor_, as_json)) {
        call_.string_value = false;
        call_.key_closed   = false;
        cursor_ += as_json.size();
        phase_ = Phase::Value;
        return true;
    }
    return false;
}

bool DsmlParser::scan_value(ParserUpdate& update) {
    std::size_t index = cursor_;
    while (index < region_.size()) {
        if (plain_at(index, "</") && dsml_at(index + 2)) {
            const auto piece = region_.substr(cursor_, index - cursor_);
            emit(call_.string_value ? escape_string(piece) : piece, update);
            if (call_.string_value) { emit("\"", update); }
            cursor_ = index + 2 + kDsml.size();
            phase_  = Phase::Param;
            return true;
        }
        if (plain_at(index, "<") && index + 2 >= region_.size()) { break; }
        if (plain_at(index, "</") && index + 2 + kDsml.size() > region_.size()) { break; }
        ++index;
    }
    if (index > cursor_) {
        const auto piece = region_.substr(cursor_, index - cursor_);
        emit(call_.string_value ? escape_string(piece) : piece, update);
        cursor_ = index;
    }
    return false;
}

void DsmlParser::scan(ParserUpdate& update) {
    for (int guard = 0; guard < 64; ++guard) {
        bool advanced = false;
        switch (phase_) {
        case Phase::Calls: advanced = scan_calls(update); break;
        case Phase::Name: advanced = scan_name(update); break;
        case Phase::AfterName: advanced = scan_after_name(update); break;
        case Phase::Param: advanced = scan_param(update); break;
        case Phase::Attr: advanced = scan_attr(update); break;
        case Phase::Value: advanced = scan_value(update); break;
        default: return;
        }
        if (!advanced || phase_ == Phase::Content) { return; }
    }
}

ParserUpdate DsmlParser::feed(const OutputPiece& piece) {
    ParserUpdate update;
    if (phase_ == Phase::Reason || phase_ == Phase::Content) {
        if (piece.think_end) {
            auto flushed = flush_plain(phase_ == Phase::Reason);
            update.content += flushed.content;
            update.reasoning += flushed.reasoning;
            if (phase_ == Phase::Reason) {
                phase_          = Phase::Content;
                strip_newlines_ = true;
            }
            return update;
        }
        if (piece.dsml && parse_tools_) {
            std::string prefix;
            if (ends_with_open(prefix)) {
                pending_.resize(pending_.size() - prefix.size());
                auto flushed = flush_plain(phase_ == Phase::Reason);
                update.content += flushed.content;
                update.reasoning += flushed.reasoning;
                enter_calls(std::move(prefix));
                return update;
            }
        }
        pending_ += piece.bytes;
        std::string emitted;
        if (piece.dsml) {
            emitted  = std::move(pending_);
            pending_.clear();
        } else {
            emitted = pending_;
            note_hold(emitted);
        }
        if (strip_newlines_) {
            std::size_t index = 0;
            while (index < emitted.size() && emitted[index] == '\n') { ++index; }
            if (index == emitted.size()) {
                pending_ = emitted + pending_;
                return update;
            }
            emitted.erase(0, index);
            strip_newlines_ = false;
        }
        if (phase_ == Phase::Reason) { update.reasoning += emitted; }
        else { update.content += emitted; }
        return update;
    }
    if (piece.dsml) { append_tool(kDsml, true); }
    else { append_tool(piece.bytes, false); }
    scan(update);
    return update;
}

ParserUpdate DsmlParser::finish() {
    ParserUpdate update;
    strip_newlines_ = false;
    if (phase_ == Phase::Reason || phase_ == Phase::Content) {
        auto flushed = flush_plain(phase_ == Phase::Reason);
        update.content += flushed.content;
        update.reasoning += flushed.reasoning;
        return update;
    }
    scan(update);
    if (phase_ != Phase::Content) { fail_region(update); }
    return update;
}

std::vector<GeneratedToolCall> DsmlParser::take_calls() { return std::move(calls_); }

} // namespace ninfer::models::deepseek_v41
