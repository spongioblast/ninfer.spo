#pragma once

#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::qwen3_8_flash_next::frontend_internal {

// Qwen's tool syntax carries each argument as untyped text. This terminal contract records only
// the supported top-level JSON Schema types needed to normalize that text. A type mismatch remains
// a structured call for consumer validation; recursive validation is outside this non-strict
// contract.
struct ToolCallOutputContract {
    enum class SchemaType : std::uint8_t {
        Null    = 1U << 0U,
        Boolean = 1U << 1U,
        Integer = 1U << 2U,
        Number  = 1U << 3U,
        String  = 1U << 4U,
        Object  = 1U << 5U,
        Array   = 1U << 6U,
    };

    struct TypeSet {
        std::uint8_t bits = 0;
    };

    enum class NormalizationPolicy : std::uint8_t {
        Legacy,
        DeclaredTypes,
    };

    struct Parameter {
        std::string name;
        NormalizationPolicy policy = NormalizationPolicy::Legacy;
        TypeSet types;
    };

    struct Tool {
        std::string name;
        std::vector<Parameter> parameters;
        bool unambiguous = true;
    };

    std::vector<Tool> tools;
    bool enforce_declared_names = false;
};

struct ParsedToolCallOutput {
    bool is_tool_call_response = false;
    std::string content;
    std::vector<GeneratedToolCall> tool_calls;
    ToolCallParseDiagnostics diagnostics;
};

[[nodiscard]] std::shared_ptr<const ToolCallOutputContract>
build_tool_call_output_contract(std::span<const std::string> tool_jsons, bool enabled);

[[nodiscard]] ParsedToolCallOutput
parse_qwen_tool_call_output(const std::string& text, std::size_t max_tool_name_length,
                            const ToolCallOutputContract& contract);

// Incrementally publishes bytes that are provably outside a possible terminal Qwen tool-call
// suffix. At terminal time, valid calls are retained structurally; malformed output is restored
// verbatim when nothing was streamed. With stream_calls, each call's name and argument JSON are
// published as the markup becomes unambiguous. A matching terminal parse is the authority. A
// rejected region keeps the streamed calls and appends one byte so the arguments are not valid
// JSON. An internal scanner inconsistency stops further deltas and does not throw.
class ToolCallOutputDecoder {
public:
    struct Terminal {
        std::string content;
        std::vector<GeneratedToolCall> tool_calls;
        ToolCallParseDiagnostics diagnostics;
    };

    ToolCallOutputDecoder(std::shared_ptr<const ToolCallOutputContract> contract,
                          std::size_t max_tool_name_length, bool stream_calls = false);

    // `calls` receives one coalesced delta per call this feed advanced. Null leaves deltas unpublished.
    [[nodiscard]] std::string feed(std::string_view text,
                                   std::vector<ToolCallDelta>* calls = nullptr);
    [[nodiscard]] Terminal finish();
    [[nodiscard]] std::size_t tool_call_progress_bytes() const noexcept;

private:
    enum class ScanState : std::uint8_t {
        ExpectCallOpen,
        ExpectFunction,
        ExpectParameter,
        BufferedValue,
        StringValue,
        ExpectCallClose,
    };

    struct StreamedCall {
        std::string name;
        std::string arguments_sent;
        std::vector<std::string> parameter_names_seen;
        bool any_parameter_emitted = false;
    };

    enum class ScanStep : std::uint8_t { NeedMore, Advanced, Broken };

    void scan(std::vector<ToolCallDelta>& calls);
    [[nodiscard]] ScanStep next_step(std::vector<ToolCallDelta>& pending);
    [[nodiscard]] ScanStep expect_call_open();
    [[nodiscard]] ScanStep expect_function(std::vector<ToolCallDelta>& pending);
    [[nodiscard]] ScanStep expect_parameter(std::vector<ToolCallDelta>& pending);
    [[nodiscard]] ScanStep buffered_value(std::vector<ToolCallDelta>& pending);
    [[nodiscard]] ScanStep string_value(std::vector<ToolCallDelta>& pending);
    [[nodiscard]] ScanStep expect_call_close();
    [[nodiscard]] bool append_arguments(std::vector<ToolCallDelta>& pending,
                                        std::string_view fragment);
    void skip_scan_whitespace();

    std::shared_ptr<const ToolCallOutputContract> contract_;
    std::string trailing_whitespace_;
    std::string tool_region_;
    std::size_t marker_prefix_bytes_  = 0;
    std::size_t max_tool_name_length_ = 0;
    bool saw_tool_marker_             = false;
    bool finished_                    = false;
    bool stream_calls_                = false;
    std::size_t scan_                 = 0;
    ScanState scan_state_             = ScanState::ExpectCallOpen;
    bool broken_                      = false;
    std::vector<StreamedCall> streamed_;
    std::size_t value_begin_          = 0;
    std::size_t released_             = 0;
    std::size_t framing_skip_         = 0;
    bool framing_checked_             = false;
    std::string parameter_name_;
    const ToolCallOutputContract::Parameter* parameter_ = nullptr;
    const ToolCallOutputContract::Tool* tool_           = nullptr;
};

} // namespace ninfer::models::qwen3_8_flash_next::frontend_internal
