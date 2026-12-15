#include "models/deepseek_v41/frontend/images.h"

#include "media/decode/decode.h"

#include <chrono>
#include <cstring>
#include <iterator>
#include <list>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace ninfer::models::deepseek_v41 {
namespace {

struct DigestHash {
    std::size_t operator()(const Sha256Digest& digest) const noexcept {
        std::size_t hash = 0;
        for (std::size_t index = 0; index < digest.size(); index += sizeof(std::size_t)) {
            std::size_t word = 0;
            std::memcpy(&word, digest.data() + index, sizeof(std::size_t));
            hash ^= word + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
        }
        return hash;
    }
};

void checkpoint_or_cancel(const PreparationControl& control) {
    if (control.cancellation.requested()) {
        throw RequestError(RequestErrorKind::Cancelled, "prompt preparation was cancelled");
    }
}

void enforce_budget(int width, int height, ImageResizePolicy policy,
                    const vision::GeometryConfig& geometry) {
    if (policy != ImageResizePolicy::RejectOversized) { return; }
    vision::GeometryConfig loose = geometry;
    loose.max_tokens             = std::max(geometry.max_tokens, 1 << 20);
    const vision::ImageGrid natural = vision::plan_image_grid(width, height, loose);
    if (natural.tokens > geometry.max_tokens) {
        throw RequestError(RequestErrorKind::MediaBudgetExceeded,
                           "image exceeds the vision token budget");
    }
}

std::size_t payload_bytes(const ImagePayload& payload) {
    return payload.rgb.size() + payload.prepared.patches.size() * sizeof(std::uint16_t) +
           payload.prepared.types.size() * sizeof(std::int32_t);
}

} // namespace

struct ImageCache::State {
    explicit State(std::size_t capacity) : capacity_bytes(capacity) {}

    struct Entry {
        Sha256Digest key{};
        std::shared_ptr<const ImagePayload> payload;
        std::size_t bytes = 0;
    };

    std::mutex mutex;
    std::size_t capacity_bytes = 0;
    std::size_t retained_bytes = 0;
    std::list<Entry> lru;
    std::unordered_map<Sha256Digest, std::list<Entry>::iterator, DigestHash> index;
    std::uint64_t hits      = 0;
    std::uint64_t misses    = 0;
    std::uint64_t evictions = 0;
    std::uint64_t oversize  = 0;
};

ImageCache::ImageCache(std::size_t capacity_bytes) : state_(std::make_unique<State>(capacity_bytes)) {}

ImageCache::~ImageCache() = default;

std::shared_ptr<const ImagePayload>
ImageCache::prepare(std::span<const std::uint8_t> bytes, ImageResizePolicy policy,
                    const vision::GeometryConfig& geometry, const PreparationControl& control,
                    bool& hit) {
    hit = false;
    if (bytes.empty()) { throw RequestError(RequestErrorKind::InvalidMedia, "image bytes are empty"); }
    checkpoint_or_cancel(control);
    const Sha256Digest digest = sha256(bytes, [&] { checkpoint_or_cancel(control); });
    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        const auto found = state_->index.find(digest);
        if (found != state_->index.end()) {
            state_->lru.splice(state_->lru.end(), state_->lru, found->second);
            ++state_->hits;
            auto payload = found->second->payload;
            hit          = true;
            enforce_budget(payload->width, payload->height, policy, geometry);
            return payload;
        }
    }

    media::decode::Policy limits;
    limits.checkpoint = [&] { checkpoint_or_cancel(control); };
    media::decode::Image decoded;
    try {
        decoded = media::decode::decode_image(bytes, limits);
    } catch (const media::decode::Error& error) {
        const auto kind = error.kind() == media::decode::ErrorKind::BudgetExceeded
                              ? RequestErrorKind::MediaBudgetExceeded
                              : RequestErrorKind::InvalidMedia;
        throw RequestError(kind, error.what());
    }
    enforce_budget(decoded.width, decoded.height, policy, geometry);
    auto payload          = std::make_shared<ImagePayload>();
    payload->content_hash = digest;
    payload->width        = decoded.width;
    payload->height       = decoded.height;
    payload->rgb          = std::move(decoded.rgb);
    payload->prepared     = vision::prepare_image(payload->rgb.data(), payload->width, payload->height,
                                                  geometry);
    const std::size_t stored = payload_bytes(*payload);
    std::shared_ptr<const ImagePayload> published = std::move(payload);
    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        const auto found = state_->index.find(digest);
        if (found != state_->index.end()) {
            state_->lru.splice(state_->lru.end(), state_->lru, found->second);
            ++state_->hits;
            published = found->second->payload;
            hit       = true;
        } else {
            ++state_->misses;
            if (stored > state_->capacity_bytes) {
                ++state_->oversize;
            } else {
                while (!state_->lru.empty() && state_->retained_bytes + stored > state_->capacity_bytes) {
                    state_->retained_bytes -= state_->lru.front().bytes;
                    state_->index.erase(state_->lru.front().key);
                    state_->lru.pop_front();
                    ++state_->evictions;
                }
                state_->lru.push_back(State::Entry{digest, published, stored});
                state_->index.emplace(digest, std::prev(state_->lru.end()));
                state_->retained_bytes += stored;
            }
        }
    }
    enforce_budget(published->width, published->height, policy, geometry);
    return published;
}

MediaCacheSummary ImageCache::summary() const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    MediaCacheSummary summary;
    summary.capacity_bytes      = state_->capacity_bytes;
    summary.live_capacity_bytes = state_->capacity_bytes;
    summary.retained_bytes      = state_->retained_bytes;
    summary.live_bytes          = state_->retained_bytes;
    summary.entries             = state_->lru.size();
    summary.hits                = state_->hits;
    summary.misses              = state_->misses;
    summary.evictions           = state_->evictions;
    summary.oversize_bypasses   = state_->oversize;
    return summary;
}

std::vector<OwnedMedia> take_image_media(std::vector<ChatMessage>& messages) {
    std::vector<OwnedMedia> media;
    for (ChatMessage& message : messages) {
        for (MessagePart& part : message.parts) {
            if (part.kind != MessagePartKind::Media) { continue; }
            if (part.media.kind != MediaKind::Image) {
                throw RequestError(RequestErrorKind::InvalidMedia, "video and audio input is not wired");
            }
            media.push_back(std::move(part.media));
        }
    }
    return media;
}

ExpandedImages expand_image_tokens(const std::vector<TokenId>& tokens, std::vector<OwnedMedia> media,
                                   TokenId image_token, const vision::GeometryConfig& geometry,
                                   bool vision_enabled, ImageCache& cache,
                                   const PreparationControl& control) {
    const auto started = std::chrono::steady_clock::now();
    std::size_t placeholders = 0;
    for (const TokenId token : tokens) {
        if (token == image_token) { ++placeholders; }
    }
    if (placeholders != media.size()) {
        throw RequestError(RequestErrorKind::InvalidMedia,
                           "image token count does not match images");
    }
    if (placeholders > 0 && !vision_enabled) {
        throw RequestError(RequestErrorKind::InvalidMedia,
                           "the model config has no vision tower but the prompt contains images");
    }

    ExpandedImages expanded;
    expanded.tokens.reserve(tokens.size());
    expanded.token_types.reserve(tokens.size());
    expanded.origin_to_expanded.reserve(tokens.size() + 1);
    expanded.origin_to_expanded.push_back(0);
    const auto text = static_cast<std::int32_t>(vision::TokenKind::Text);
    std::size_t image_index = 0;
    for (const TokenId token : tokens) {
        if (token != image_token) {
            expanded.tokens.push_back(token);
            expanded.token_types.push_back(text);
        } else {
            bool hit = false;
            const OwnedMedia& source = media[image_index];
            const auto payload =
                cache.prepare(source.bytes, source.image_resize_policy, geometry, control, hit);
            const std::vector<std::int32_t>& types = payload->prepared.types;
            if (types.empty() ||
                types.size() != static_cast<std::size_t>(payload->prepared.grid.tokens)) {
                throw std::invalid_argument("image span does not match the vision grid");
            }
            if (expanded.tokens.size() > static_cast<std::size_t>(UINT32_MAX) ||
                types.size() > static_cast<std::size_t>(UINT32_MAX)) {
                throw RequestError(RequestErrorKind::ContextLengthExceeded,
                                   "prompt exceeds the context length");
            }
            VisionImage image;
            image.span_start   = static_cast<std::uint32_t>(expanded.tokens.size());
            image.n_tokens     = static_cast<std::uint32_t>(types.size());
            image.n_vit_h      = payload->prepared.grid.n_vit_h;
            image.n_vit_w      = payload->prepared.grid.n_vit_w;
            image.content_hash = payload->content_hash;
            image.payload      = payload;
            const std::size_t patch_bytes = payload->prepared.patches.size() * sizeof(std::uint16_t);
            expanded.stats.media_bytes += source.bytes.size();
            expanded.stats.raw_patches += static_cast<std::uint64_t>(image.n_vit_h) *
                                          static_cast<std::uint64_t>(image.n_vit_w);
            expanded.stats.vision_tokens += image.n_tokens;
            expanded.stats.patch_bytes += patch_bytes;
            if (hit) {
                ++expanded.stats.cache_hits;
                expanded.stats.reused_patch_bytes += patch_bytes;
            } else {
                ++expanded.stats.cache_misses;
                expanded.stats.built_patch_bytes += patch_bytes;
            }
            expanded.images.push_back(std::move(image));
            expanded.tokens.insert(expanded.tokens.end(), types.size(), image_token);
            expanded.token_types.insert(expanded.token_types.end(), types.begin(), types.end());
            ++image_index;
        }
        if (expanded.tokens.size() > static_cast<std::size_t>(UINT32_MAX)) {
            throw RequestError(RequestErrorKind::ContextLengthExceeded,
                               "prompt exceeds the context length");
        }
        expanded.origin_to_expanded.push_back(static_cast<std::uint32_t>(expanded.tokens.size()));
    }
    expanded.stats.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    return expanded;
}

} // namespace ninfer::models::deepseek_v41
