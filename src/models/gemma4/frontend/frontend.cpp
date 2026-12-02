#include "models/gemma4/frontend/frontend.h"

#include "core/sha256.h"
#include "models/gemma4/frontend/image.h"
#include "models/gemma4/frontend/tokenizer.h"
#include "text/jinja.h"

#include "ninfer/types/error.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace ninfer::models::gemma4 {
namespace {

using Json = nlohmann::ordered_json;

constexpr std::string_view kTurnEnd        = "<turn|>\n";
constexpr std::string_view kReasoningStart = "<|channel>thought\n";
constexpr std::string_view kImagePlaceholder = "<|image|>";
constexpr std::string_view kBoiToken         = "<|image>";
constexpr std::string_view kEoiToken         = "<image|>";
constexpr std::string_view kCallPrefix       = "call:";
constexpr TokenId kToolCallOpen              = 48;
constexpr TokenId kChannelClose              = 101;

void check_length(std::size_t tokens, std::uint32_t max_context) {
    if (tokens > max_context) {
        throw RequestError(RequestErrorKind::ContextLengthExceeded,
                           "prepared prompt has " + std::to_string(tokens) +
                               " tokens, beyond Engine max_context " + std::to_string(max_context));
    }
}

// The function name of each declared tool, in declaration order.
std::vector<std::string> tool_names(const std::vector<std::string>& tool_jsons) {
    std::vector<std::string> names;
    for (const std::string& tool : tool_jsons) {
        const Json parsed       = Json::parse(tool);
        const Json& function    = parsed.contains("function") ? parsed["function"] : parsed;
        if (function.contains("name") && function["name"].is_string()) {
            names.push_back(function["name"].get<std::string>());
        }
    }
    return names;
}

int single_token(const Tokenizer& tokenizer, std::string_view text, const char* name) {
    const std::vector<int> ids = tokenizer.encode(text);
    if (ids.size() != 1) {
        throw std::invalid_argument(std::string("gemma4 ") + name + " is not one tokenizer token");
    }
    return ids[0];
}

std::string message_text(const ChatMessage& message, std::vector<Gemma4PreparedImage>* images) {
    std::string text;
    for (const MessagePart& part : message.parts) {
        if (part.kind == MessagePartKind::Text) {
            text += part.text;
            continue;
        }
        if (part.kind != MessagePartKind::Media || part.media.kind != MediaKind::Image) {
            throw std::invalid_argument("gemma4 video and audio input is not wired");
        }
        if (images != nullptr) {
            images->push_back(gemma4_prepare_image(part.media.bytes, part.media));
        }
        text += kImagePlaceholder;
    }
    return text;
}

const char* role_name(ChatRole role) {
    switch (role) {
    case ChatRole::System: return "system";
    case ChatRole::Developer: return "developer";
    case ChatRole::User: return "user";
    case ChatRole::Assistant: return "assistant";
    case ChatRole::Tool: return "tool";
    }
    throw std::invalid_argument("gemma4 chat role is unknown");
}

Json tool_call_json(const ToolCall& call) {
    Json arguments = call.arguments_json.empty() ? Json::object() : Json::parse(call.arguments_json);
    if (!arguments.is_object()) {
        throw std::invalid_argument("gemma4 tool call arguments must be a JSON object");
    }
    Json function;
    function["name"]      = call.name;
    function["arguments"] = std::move(arguments);
    Json item;
    item["id"]       = call.id;
    item["type"]     = "function";
    item["function"] = std::move(function);
    return item;
}

Json template_context(const PromptInput& input, std::vector<Gemma4PreparedImage>* images) {
    const PromptOptions& options = input.options;
    Json context = options.chat_template_kwargs_json.empty()
                       ? Json::object()
                       : Json::parse(options.chat_template_kwargs_json);
    if (!context.is_object()) {
        throw std::invalid_argument("chat_template_kwargs must be a JSON object");
    }
    for (const char* reserved : {"messages", "tools", "add_generation_prompt", "bos_token"}) {
        if (context.contains(reserved)) {
            throw std::invalid_argument(std::string("chat_template_kwargs cannot override ") +
                                        reserved);
        }
    }
    if (options.enable_thinking) {
        context["enable_thinking"] = *options.enable_thinking;
    } else if (options.reasoning_effort && !context.contains("enable_thinking")) {
        context["enable_thinking"] = *options.reasoning_effort != ReasoningEffort::None;
    }
    if (options.preserve_thinking) { context["preserve_thinking"] = *options.preserve_thinking; }

    Json messages = Json::array();
    for (const ChatMessage& message : input.messages) {
        Json item;
        item["role"]    = role_name(message.role);
        item["content"] = message_text(message, images);
        if (!message.reasoning_content.empty()) {
            item["reasoning_content"] = message.reasoning_content;
        }
        if (!message.tool_calls.empty()) {
            Json calls = Json::array();
            for (const ToolCall& call : message.tool_calls) { calls.push_back(tool_call_json(call)); }
            item["tool_calls"] = std::move(calls);
        }
        if (!message.tool_call_id.empty()) { item["tool_call_id"] = message.tool_call_id; }
        messages.push_back(std::move(item));
    }
    context["messages"]  = std::move(messages);
    context["bos_token"] = "<bos>";
    context["add_generation_prompt"] =
        options.continuation == PromptContinuationMode::NewAssistantTurn;
    if (!options.tool_jsons.empty()) {
        Json tools = Json::array();
        for (const std::string& tool : options.tool_jsons) {
            Json parsed = Json::parse(tool);
            if (!parsed.is_object()) { throw std::invalid_argument("gemma4 tool must be an object"); }
            if (!parsed.contains("function")) {
                Json wrapped;
                wrapped["type"]     = "function";
                wrapped["function"] = std::move(parsed);
                parsed              = std::move(wrapped);
            }
            tools.push_back(std::move(parsed));
        }
        context["tools"] = std::move(tools);
    }
    return context;
}

// What the template appends for a new reply when thinking is off and the last message is
// not part of a tool round. A rendering is only kept, or extended up to such a message,
// after this was seen at its end.
constexpr std::string_view kGeneration = "<|turn>model\n<|channel>thought\n<channel|>";

// SHA-256 of the chat template whose renderings may be reused (Google's canonical
// Gemma 4 template of 2026-07-09, 18,683 bytes). The reuse below rests on how that
// template reads its messages; ninfer_gemma4_frontend_fixtures_test checks it.
constexpr std::string_view kCheckedTemplate =
    "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4";

// 128 bits over everything of a message or of the options that the template can see.
// Two independent lanes, each field preceded by its length, so that two different
// inputs agreeing by accident is not a practical case.
struct Digest {
    std::uint64_t a = 0xcbf29ce484222325ULL;
    std::uint64_t b = 0x9ae16a3b2f90404fULL;
    void number(std::uint64_t value) noexcept {
        a = (a ^ value) * 0x100000001b3ULL;
        b = (b + value + 1U) * 0x9e3779b97f4a7c15ULL;
        b ^= b >> 31U;
    }
    // Eight bytes at a time: a picture in the history is megabytes, on every request.
    void bytes(const void* data, std::size_t size) noexcept {
        number(size);
        const auto* at = static_cast<const unsigned char*>(data);
        std::size_t index = 0;
        for (; index + 8 <= size; index += 8) {
            std::uint64_t word = 0;
            std::memcpy(&word, at + index, 8);
            number(word);
        }
        std::uint64_t tail = 0;
        if (index < size) { std::memcpy(&tail, at + index, size - index); }
        number(tail);
    }
    void text(std::string_view value) noexcept { bytes(value.data(), value.size()); }
    friend bool operator==(const Digest&, const Digest&) noexcept = default;
};

// Options that change the rendered text, except whether a reply is being continued:
// that only adds or removes the generation suffix.
Digest options_digest(const PromptOptions& options) {
    Digest digest;
    digest.number(options.tool_jsons.size());
    for (const std::string& tool : options.tool_jsons) { digest.text(tool); }
    digest.text(options.chat_template_kwargs_json);
    return digest;
}

bool cacheable_options(const PromptOptions& options) {
    if (options.enable_thinking && *options.enable_thinking) { return false; }
    if (options.preserve_thinking && *options.preserve_thinking) { return false; }
    if (options.reasoning_effort && *options.reasoning_effort != ReasoningEffort::None) {
        return false;
    }
    // No template parameters. The server passes an object with nothing in it as "{}".
    std::string_view kwargs = options.chat_template_kwargs_json;
    const auto blank        = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; };
    while (!kwargs.empty() && blank(kwargs.front())) { kwargs.remove_prefix(1); }
    while (!kwargs.empty() && blank(kwargs.back())) { kwargs.remove_suffix(1); }
    return kwargs.empty() || kwargs == "{}";
}

// A message that may be appended to a kept rendering: text only, and no thinking, whose
// rendering depends on where in the whole conversation the message is.
bool appendable_message(const ChatMessage& message) {
    if (!message.reasoning_content.empty()) { return false; }
    for (const MessagePart& part : message.parts) {
        if (part.kind != MessagePartKind::Text) { return false; }
    }
    return true;
}

// A message a kept rendering may end with: one that is no part of a tool round, so that
// the template ends a new reply after it with kGeneration.
bool plain_message(const ChatMessage& message) {
    return message.role != ChatRole::Tool && message.tool_calls.empty() &&
           message.tool_call_id.empty() && appendable_message(message);
}

Digest message_digest(const ChatMessage& message) {
    Digest digest;
    digest.number(static_cast<std::uint64_t>(message.role));
    digest.text(message.reasoning_content);
    digest.text(message.tool_call_id);
    digest.number(message.parts.size());
    for (const MessagePart& part : message.parts) {
        digest.number(static_cast<std::uint64_t>(part.kind));
        digest.text(part.text);
        digest.number(static_cast<std::uint64_t>(part.media.kind));
        digest.number(static_cast<std::uint64_t>(part.media.image_resize_policy));
        digest.text(part.media.media_type);
        digest.text(part.media.source_name);
        digest.bytes(part.media.bytes.data(), part.media.bytes.size());
    }
    digest.number(message.tool_calls.size());
    for (const ToolCall& call : message.tool_calls) {
        digest.text(call.id);
        digest.text(call.name);
        digest.text(call.arguments_json);
    }
    return digest;
}

std::vector<Digest> message_digests(const std::vector<ChatMessage>& messages) {
    std::vector<Digest> digests;
    digests.reserve(messages.size());
    for (const ChatMessage& message : messages) { digests.push_back(message_digest(message)); }
    return digests;
}

// messages[begin, end) through the real template. add_generation_prompt is set explicitly,
// so a slice can be rendered with or without the reply suffix. The tools are left out:
// the template declares them once before the messages and reads them nowhere else, and
// what a slice begins with is cut off by its caller.
std::string render_slice(const text::JinjaTemplate& chat, const PromptInput& input,
                         std::size_t begin, std::size_t end, bool generation) {
    PromptInput slice;
    slice.options = input.options;
    slice.options.tool_jsons.clear();
    slice.messages.assign(input.messages.begin() + static_cast<std::ptrdiff_t>(begin),
                          input.messages.begin() + static_cast<std::ptrdiff_t>(end));
    Json context                     = template_context(slice, nullptr);
    context["add_generation_prompt"] = generation;
    return chat.render(context).text;
}

// The last plain prompt a frontend rendered: the text without the reply suffix, and what
// it was rendered from.
struct RenderMemo {
    bool have        = false;
    bool suffix_seen = false; // the template was seen to end a new reply with kGeneration
    Digest options;
    std::vector<Digest> messages;
    std::string closed;
    // After each request that was kept: how many messages it had and how long `closed`
    // was. `closed` only ever grew at its end since, so its beginning up to a mark is
    // still the rendering of that many messages. A request that does not continue the
    // last one takes up at a mark: a reply begun at a pause adds a message that the
    // next request does not have, or has with other words.
    struct Mark {
        std::size_t messages = 0;
        std::size_t bytes    = 0;
    };
    std::vector<Mark> marks;
};

// The kept rendering, from one of its marks, extended by the messages of this request
// after that mark; or nothing when the request has to be rendered whole.
//
// The template renders a message from that message, the role of the non-tool message
// before it, and what follows it: the role of the next non-tool message (two assistant
// messages in a row are one turn) and, after a tool call, the tool results up to there.
// So when the last shared message is plain and nothing after it holds thinking or a
// picture, the new tail is the same wherever it is rendered, and it is rendered here
// after the last shared message alone. That message is rendered twice, with and without
// the tail: if the tail changed it (an assistant message appended to an assistant
// message), the two do not agree, and the mark before is tried.
std::optional<std::string> reused_rendering(RenderMemo& memo, const text::JinjaTemplate& chat,
                                            const PromptInput& input,
                                            const std::vector<Digest>& digests,
                                            bool want_generation) {
    if (!memo.have || !(memo.options == options_digest(input.options))) { return std::nullopt; }
    // The leading messages this request has in common with the kept rendering.
    const std::size_t most = std::min(memo.messages.size(), digests.size());
    std::size_t shared     = 0;
    while (shared < most && memo.messages[shared] == digests[shared]) { ++shared; }
    const std::size_t count = input.messages.size();
    const bool closes       = plain_message(input.messages.back());
    const auto go_back_to   = [&memo](std::size_t at) {
        memo.marks.resize(at + 1);
        memo.messages.resize(memo.marks[at].messages);
        memo.closed.resize(memo.marks[at].bytes);
    };
    bool found = false;
    int tried  = 0;
    for (std::size_t at = memo.marks.size(); at-- > 0 && tried < 2;) {
        const std::size_t cut   = memo.marks[at].messages; // its last message is plain
        const std::size_t bytes = memo.marks[at].bytes;
        if (cut > shared) { continue; }
        ++tried;
        for (std::size_t index = cut; index < count; ++index) {
            if (!appendable_message(input.messages[index])) { return std::nullopt; }
        }
        if (cut == count) {
            // The request is what was kept at this mark.
            if (want_generation && !memo.suffix_seen) { return std::nullopt; }
            go_back_to(at);
            found = true;
            break;
        }
        std::string anchor;
        std::string grown;
        try {
            anchor = render_slice(chat, input, cut - 1, cut, false);
            grown  = render_slice(chat, input, cut - 1, count, want_generation);
        } catch (const std::exception&) {
            return std::nullopt; // the whole rendering reports what is wrong
        }
        if (!closes) {
            // The request ends inside a tool round, where the template ends the prompt in
            // its own way. It is extended this once and what is kept stays as it is.
            if (!grown.starts_with(anchor)) { continue; }
            std::string rendered(memo.closed, 0, bytes);
            rendered.append(grown, anchor.size());
            return rendered;
        }
        if (want_generation) {
            if (!grown.ends_with(kGeneration)) { return std::nullopt; }
            grown.resize(grown.size() - kGeneration.size());
        }
        if (!grown.starts_with(anchor)) { continue; }
        go_back_to(at);
        memo.closed.append(grown, anchor.size());
        memo.messages     = digests;
        memo.suffix_seen |= want_generation;
        memo.marks.push_back({count, memo.closed.size()});
        found = true;
        break;
    }
    if (!found) { return std::nullopt; }
    std::string rendered = memo.closed;
    if (want_generation) { rendered += kGeneration; }
    return rendered;
}

void remember_rendering(RenderMemo& memo, const PromptInput& input,
                        std::vector<Digest> digests, const std::string& rendered,
                        bool want_generation) {
    // A prompt that cannot be kept leaves what is kept alone: the request after a tool
    // result is followed by one that again continues the conversation before the tool.
    if (!plain_message(input.messages.back())) { return; }
    if (want_generation && !rendered.ends_with(kGeneration)) { return; }
    memo        = {};
    memo.closed = rendered;
    if (want_generation) { memo.closed.resize(rendered.size() - kGeneration.size()); }
    memo.suffix_seen = want_generation;
    memo.options     = options_digest(input.options);
    memo.messages    = std::move(digests);
    memo.marks.push_back({memo.messages.size(), memo.closed.size()});
    memo.have        = true;
}

// Token counts (before image expansion) of the prompt prefixes worth a checkpoint: the end of a
// leading system or developer turn, which holds the instructions and tools, and each explicit
// prompt_cache_breakpoint marker. A marker's prefix is the messages before it rendered on their
// own; its frontier is where those tokens stop matching the prompt.
std::vector<std::size_t> frontier_tokens(const text::JinjaTemplate& chat, const Tokenizer& tokenizer,
                                         int turn_close, const PromptInput& input,
                                         const std::vector<TokenId>& tokens) {
    std::vector<std::size_t> ends;
    const std::vector<ChatMessage>& messages = input.messages;
    const ChatRole lead                      = messages.front().role;
    if (lead == ChatRole::System || lead == ChatRole::Developer) {
        const auto close = std::find(tokens.begin(), tokens.end(), turn_close);
        if (close != tokens.end()) {
            ends.push_back(std::min<std::size_t>(tokens.size(), close - tokens.begin() + 2));
        }
    }
    const std::vector<PromptCacheMarker>& markers = input.context_cache.markers;
    for (std::size_t index = 0;
         index < markers.size() && index < kMaximumExplicitPromptCacheMarkers; ++index) {
        const PromptCacheMarker marker = markers[index];
        // The serve layer's automatic boundary after the last message is what the live state
        // continues anyway; capturing it every turn would only evict the useful checkpoints.
        if (marker.location == PromptCacheMarkerLocation::ToolBoundary ||
            !has_shared_candidate_evidence(marker.evidence, SharedCandidateEvidence::ExplicitBoundary)) {
            continue;
        }
        const bool leading = marker.location == PromptCacheMarkerLocation::LeadingInstructionBoundary;
        const std::size_t count = leading ? 1U : marker.after_message_count;
        if (count == 0 || count > messages.size()) { continue; }
        PromptInput partial;
        partial.options              = input.options;
        partial.options.continuation = PromptContinuationMode::ContinueFinalAssistant;
        partial.messages.assign(messages.begin(), messages.begin() + static_cast<std::ptrdiff_t>(count));
        std::vector<MessagePart>& parts = partial.messages.back().parts;
        if (marker.location == PromptCacheMarkerLocation::MessagePartBoundary &&
            marker.after_message_part_count < parts.size()) {
            parts.resize(marker.after_message_part_count);
        }
        if (leading) {
            std::size_t left = marker.leading_instruction_bytes;
            for (MessagePart& part : parts) {
                if (part.kind != MessagePartKind::Text) { continue; }
                part.text.resize(std::min(part.text.size(), left));
                left -= part.text.size();
            }
        }
        const std::vector<int> ids = tokenizer.encode(chat.render(template_context(partial, nullptr)).text);
        std::size_t length = 0;
        while (length < ids.size() && length < tokens.size() && ids[length] == tokens[length]) {
            ++length;
        }
        ends.push_back(length);
    }
    return ends;
}

} // namespace

struct Frontend::Impl {
    std::shared_ptr<const Tokenizer> tokenizer;
    // The last plain prompt this frontend rendered, so that a request which only appends
    // messages does not render the whole conversation again (the template looks forward
    // from every message, so a whole rendering costs about a millisecond a message).
    // Only for the template the reuse was checked against; any other is rendered whole.
    // Declared before `chat`, which takes the template's text away.
    bool reuse_rendering = false;
    text::JinjaTemplate chat;
    int boi_token_id   = 0;
    int eoi_token_id   = 0;
    int image_token_id = 0;
    int turn_close_id  = 0;
    std::uint32_t max_context = 0;
    // Gemma 4 runs one request at a time; the mutex covers a second caller.
    mutable std::mutex memo_mutex;
    mutable RenderMemo memo;
    Impl(const std::string& tokenizer_json, std::string chat_template, std::uint32_t max_context)
        : tokenizer(std::make_shared<const Tokenizer>(tokenizer_json)),
          reuse_rendering(sha256_hex(sha256(std::string_view(chat_template))) ==
                          kCheckedTemplate),
          chat(std::move(chat_template), "gemma4-chat"), max_context(max_context) {
        boi_token_id   = single_token(*tokenizer, kBoiToken, "boi");
        eoi_token_id   = single_token(*tokenizer, kEoiToken, "eoi");
        image_token_id = single_token(*tokenizer, kImagePlaceholder, "image");
        turn_close_id  = single_token(*tokenizer, kTurnEnd.substr(0, kTurnEnd.size() - 1), "turn end");
    }
};

Frontend::Frontend(std::string tokenizer_json, std::string chat_template, std::uint32_t max_context)
    : impl_(std::make_unique<Impl>(tokenizer_json, std::move(chat_template), max_context)) {}
Frontend::Frontend(Frontend&&) noexcept = default;
Frontend& Frontend::operator=(Frontend&&) noexcept = default;
Frontend::~Frontend() = default;

std::vector<TokenId> Frontend::tokenize_text(std::string_view text) const {
    const std::vector<int> ids = impl_->tokenizer->encode(text);
    return {ids.begin(), ids.end()};
}

PreparedPrompt Frontend::prepare_tokens(std::vector<TokenId> token_ids, bool) const {
    if (token_ids.empty()) { throw std::invalid_argument("gemma4 prompt is empty"); }
    check_length(token_ids.size(), impl_->max_context);
    PromptSummary summary;
    summary.prompt_tokens = static_cast<std::uint32_t>(token_ids.size());
    return PreparedPrompt(std::move(token_ids), summary, {});
}

std::string Frontend::render(const PromptInput& input) const {
    if (input.messages.empty()) { throw std::invalid_argument("gemma4 prompt has no messages"); }
    const bool continue_final =
        input.options.continuation == PromptContinuationMode::ContinueFinalAssistant;
    if (continue_final && input.messages.back().role != ChatRole::Assistant) {
        throw std::invalid_argument("continuing a reply needs a final assistant message");
    }
    std::string rendered = impl_->chat.render(template_context(input, nullptr)).text;
    if (continue_final && rendered.ends_with(kTurnEnd)) {
        rendered.resize(rendered.size() - kTurnEnd.size());
    }
    return rendered;
}

PreparedPrompt Frontend::prepare(PromptInput input, const PreparationControl&) const {
    std::vector<Gemma4PreparedImage> images;
    const bool continue_final =
        input.options.continuation == PromptContinuationMode::ContinueFinalAssistant;
    if (input.messages.empty()) { throw std::invalid_argument("gemma4 prompt has no messages"); }
    if (continue_final && input.messages.back().role != ChatRole::Assistant) {
        throw std::invalid_argument("continuing a reply needs a final assistant message");
    }
    const auto started = std::chrono::steady_clock::now();
    const bool want_generation = !continue_final;
    std::string rendered;
    bool reused = false;
    if (impl_->reuse_rendering && cacheable_options(input.options)) {
        std::vector<Digest> digests = message_digests(input.messages);
        {
            std::scoped_lock lock(impl_->memo_mutex);
            if (std::optional<std::string> kept = reused_rendering(
                    impl_->memo, impl_->chat, input, digests, want_generation)) {
                rendered = std::move(*kept);
                reused   = true;
            }
        }
        if (reused) {
            // The pictures of the messages, which the whole rendering prepares on its way.
            for (const ChatMessage& message : input.messages) {
                (void)message_text(message, &images);
            }
        } else {
            rendered = impl_->chat.render(template_context(input, &images)).text;
            std::scoped_lock lock(impl_->memo_mutex);
            remember_rendering(impl_->memo, input, std::move(digests), rendered,
                               want_generation);
        }
    } else {
        rendered = impl_->chat.render(template_context(input, &images)).text;
    }
    if (continue_final && rendered.ends_with(kTurnEnd)) {
        rendered.resize(rendered.size() - kTurnEnd.size());
    }
    const auto rendered_at = std::chrono::steady_clock::now();
    std::vector<TokenId> tokens = tokenize_text(rendered);
    const auto tokenized_at = std::chrono::steady_clock::now();
    std::vector<TokenId> expanded;
    std::vector<std::int32_t> scatter;
    std::vector<std::uint32_t> expanded_at;
    expanded.reserve(tokens.size());
    expanded_at.reserve(tokens.size() + 1);
    std::size_t image_index = 0;
    for (const TokenId id : tokens) {
        expanded_at.push_back(static_cast<std::uint32_t>(expanded.size()));
        if (id == impl_->image_token_id && image_index < images.size()) {
            const Gemma4PreparedImage& image = images[image_index++];
            expanded.push_back(impl_->boi_token_id);
            for (int token = 0; token < image.valid; ++token) {
                scatter.push_back(static_cast<std::int32_t>(expanded.size()));
                expanded.push_back(impl_->image_token_id);
            }
            expanded.push_back(impl_->eoi_token_id);
            continue;
        }
        expanded.push_back(id);
    }
    if (image_index != images.size()) {
        throw std::invalid_argument("gemma4 image count does not match the chat template");
    }
    check_length(expanded.size(), impl_->max_context);
    expanded_at.push_back(static_cast<std::uint32_t>(expanded.size()));
    const auto frontiers_at = std::chrono::steady_clock::now();
    std::vector<std::uint32_t> frontiers;
    for (const std::size_t end : frontier_tokens(impl_->chat, *impl_->tokenizer,
                                                 impl_->turn_close_id, input, tokens)) {
        const std::uint32_t frontier = expanded_at[end];
        if (frontier > 0 && frontier < expanded.size()) { frontiers.push_back(frontier); }
    }
    std::sort(frontiers.begin(), frontiers.end());
    frontiers.erase(std::unique(frontiers.begin(), frontiers.end()), frontiers.end());
    const auto frontiers_done = std::chrono::steady_clock::now();
    PromptSummary summary;
    summary.prompt_tokens       = static_cast<std::uint32_t>(expanded.size());
    summary.starts_in_reasoning = rendered.ends_with(kReasoningStart);
    summary.has_media           = !images.empty();
    const auto seconds = [](auto from, auto to) {
        return std::chrono::duration<double>(to - from).count();
    };
    PromptPreparationStats stats;
    stats.render_seconds   = seconds(started, rendered_at);
    stats.render_reused    = reused;
    stats.tokenize_seconds = seconds(rendered_at, tokenized_at);
    stats.frontier_seconds = seconds(frontiers_at, frontiers_done);
    stats.media_items      = images.size();
    stats.vision_tokens   = scatter.size();
    stats.raw_patches     = 0;
    for (const Gemma4PreparedImage& image : images) {
        stats.raw_patches += static_cast<std::uint64_t>(image.tokens);
        stats.media_bytes += image.patches.size() * 2;
    }
    PreparedPrompt prompt(std::move(expanded), summary, stats, std::move(images),
                          std::move(scatter));
    prompt.cache_frontiers_ = std::move(frontiers);
    if (!input.options.tool_jsons.empty()) {
        const auto tools_at = std::chrono::steady_clock::now();
        prompt.tool_openers_.push_back({"", tokenize_text(kCallPrefix)});
        for (std::string& name : tool_names(input.options.tool_jsons)) {
            std::vector<TokenId> tokens = tokenize_text(std::string(kCallPrefix) + name);
            prompt.tool_openers_.push_back({std::move(name), std::move(tokens)});
        }
        stats.tokenize_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - tools_at).count();
    }
    stats.seconds = seconds(started, std::chrono::steady_clock::now());
    prompt.stats_ = stats;
    return prompt;
}

void Frontend::apply_tool_choice(PreparedPrompt& prompt, const ToolChoice& tool_choice) {
    if (tool_choice.mode != ToolChoiceMode::Required || prompt.forced_call_) { return; }
    if (prompt.tool_openers_.empty()) {
        throw std::invalid_argument("gemma4 required tool choice needs declared tools");
    }
    std::string name;
    if (tool_choice.allowed_names && tool_choice.allowed_names->size() == 1) {
        name = tool_choice.allowed_names->front();
    }
    const auto opener =
        std::find_if(prompt.tool_openers_.begin(), prompt.tool_openers_.end(),
                     [&](const PreparedPrompt::ToolOpener& item) { return item.name == name; });
    if (opener == prompt.tool_openers_.end()) {
        throw std::invalid_argument("gemma4 tool choice names an undeclared tool: " + name);
    }
    if (prompt.summary_.starts_in_reasoning) {
        prompt.tokens_.push_back(kChannelClose);
        prompt.summary_.starts_in_reasoning = false;
    }
    prompt.tokens_.push_back(kToolCallOpen);
    prompt.tokens_.insert(prompt.tokens_.end(), opener->tokens.begin(), opener->tokens.end());
    prompt.summary_.prompt_tokens = static_cast<std::uint32_t>(prompt.tokens_.size());
    prompt.forced_call_           = std::string(kCallPrefix) + name;
}

std::uint32_t Frontend::count_tokens(PromptInput input, const PreparationControl& control) const {
    return prepare(std::move(input), control).summary().prompt_tokens;
}

ModelSamplingDefaults Frontend::sampling_defaults() const noexcept {
    ModelSamplingDefaults defaults;
    const SamplingPreset preset{.temperature = 1.0F, .top_k = 20, .top_p = 0.95F};
    defaults.thinking     = preset;
    defaults.non_thinking = preset;
    return defaults;
}

OutputSession Frontend::make_output_session(const PreparedPrompt& prompt,
                                            const StopPolicy& caller_stop,
                                            const OutputOptions& output,
                                            const ThinkingControlOptions& thinking,
                                            const std::optional<OutputConstraint>& constraint,
                                            const ToolChoice& tool_choice) const {
    if (constraint) { throw std::invalid_argument("gemma4 grammar constraints are not wired"); }
    if (tool_choice.mode == ToolChoiceMode::Required && !prompt.forced_call_) {
        throw std::invalid_argument("gemma4 required tool choice was not applied to the prompt");
    }
    OutputSession::Setup setup;
    setup.stop_ids = caller_stop.token_ids;
    if (caller_stop.include_model_defaults) {
        for (const TokenId id : {TokenId{1}, TokenId{106}, TokenId{50}}) {
            if (std::find(setup.stop_ids.begin(), setup.stop_ids.end(), id) ==
                setup.stop_ids.end()) {
                setup.stop_ids.push_back(id);
            }
        }
    }
    setup.stop_strings               = caller_stop.strings;
    setup.publish_stop               = caller_stop.publish_stop_token;
    setup.thinking.configured_budget = thinking.budget;
    setup.starts_in_reasoning        = prompt.summary().starts_in_reasoning;
    setup.forced_call                = prompt.forced_call_;
    setup.allowed_names              = tool_choice.allowed_names;
    setup.tool_call_limit            = output.tool_call_limit;
    return OutputSession(impl_->tokenizer, std::move(setup));
}

} // namespace ninfer::models::gemma4
