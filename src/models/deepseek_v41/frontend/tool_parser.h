#pragma once

#include "ninfer/types.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::deepseek_v41 {

// One decoded token. `dsml` and `think_end` are set only when the token id is that marker.
// The same spelling produced by ordinary BPE stays plain text and cannot open a call.
struct OutputPiece {
    std::string bytes;
    bool dsml      = false;
    bool think_end = false;
};

struct ParserUpdate {
    std::string content;
    std::string reasoning;
    std::vector<ToolCallDelta> deltas;
};

// Splits reasoning from content and reads DSML calls. Marker bytes match only when the piece
// flag is set. A streamed call that never closes keeps its deltas and gains a rejected tail so
// the arguments are not valid JSON. A call that streamed nothing returns to content.
class DsmlParser {
public:
    DsmlParser(bool start_reasoning, bool parse_tools, bool stream_calls);

    // The prompt already opened `invoke name="..."`. Generation continues at the parameters.
    void begin_forced(std::string name);
    // The prompt already opened the calls block. Generation continues at the first invoke.
    void begin_region();

    [[nodiscard]] ParserUpdate feed(const OutputPiece& piece);
    [[nodiscard]] ParserUpdate finish();

    [[nodiscard]] std::vector<GeneratedToolCall> take_calls();
    [[nodiscard]] const ToolCallParseDiagnostics& diagnostics() const noexcept { return diagnostics_; }
    [[nodiscard]] bool inside_tool() const noexcept { return phase_ >= Phase::Calls; }
    [[nodiscard]] bool in_reasoning() const noexcept { return phase_ == Phase::Reason; }

private:
    enum class Phase : std::uint8_t {
        Reason,
        Content,
        Calls,
        Name,
        AfterName,
        Param,
        Attr,
        Value,
    };

    struct Call {
        std::string name;
        std::string arguments;
        bool any_parameter = false;
        bool string_value  = false;
        bool streamed      = false;
        bool key_closed    = false;
    };

    [[nodiscard]] ParserUpdate flush_plain(bool to_reasoning);
    void note_hold(std::string& emitted);
    [[nodiscard]] bool ends_with_open(std::string& prefix) const;
    void enter_calls(std::string prefix);
    void append_tool(std::string_view bytes, bool dsml);
    [[nodiscard]] bool plain_at(std::size_t index, std::string_view literal) const;
    [[nodiscard]] bool dsml_at(std::size_t index) const;
    // True when [index, end) can still grow into an invoke, a parameter, or a close tag.
    [[nodiscard]] bool holds_open(std::size_t index) const;
    void emit(std::string_view fragment, ParserUpdate& update);
    void fail_region(ParserUpdate& update);
    void scan(ParserUpdate& update);
    [[nodiscard]] bool scan_calls(ParserUpdate& update);
    [[nodiscard]] bool scan_name(ParserUpdate& update);
    [[nodiscard]] bool scan_after_name(ParserUpdate& update);
    [[nodiscard]] bool scan_param(ParserUpdate& update);
    [[nodiscard]] bool scan_attr(ParserUpdate& update);
    [[nodiscard]] bool scan_value(ParserUpdate& update);
    void close_invoke(ParserUpdate& update);
    void close_calls(ParserUpdate& update);
    [[nodiscard]] static std::string escape_string(std::string_view text);

    Phase phase_ = Phase::Content;
    bool parse_tools_  = true;
    bool stream_calls_ = false;
    bool strip_newlines_ = false;
    std::string pending_;
    std::string opener_;
    std::string region_;
    std::vector<char> marks_;
    std::size_t cursor_ = 0;
    Call call_;
    std::uint32_t next_index_ = 0;
    bool any_streamed_        = false;
    std::vector<GeneratedToolCall> calls_;
    ToolCallParseDiagnostics diagnostics_;
};

} // namespace ninfer::models::deepseek_v41
