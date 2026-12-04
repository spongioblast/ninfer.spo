#include "product/media_acquire/url_policy.h"

#include <algorithm>
#include <cctype>
#include <string>

namespace ninfer::product::media_acquire {
namespace {

using Clock = std::chrono::steady_clock;

bool has_space_or_control(std::string_view text) {
    return std::any_of(text.begin(), text.end(), [](unsigned char c) {
        return c <= 0x20U || c == 0x7fU;
    });
}

std::string ascii_lower(std::string_view text) {
    std::string out(text);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') { c = static_cast<char>(c - 'A' + 'a'); }
    }
    return out;
}

std::string_view trim(std::string_view text) {
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front())) != 0) {
        text.remove_prefix(1);
    }
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back())) != 0) {
        text.remove_suffix(1);
    }
    return text;
}

void reject_invalid() { throw std::invalid_argument("invalid media URL"); }

void reject_scheme() {
    throw std::invalid_argument("media URL must be credential-free HTTP(S)");
}

bool digits_only(std::string_view text) {
    return !text.empty() &&
           std::all_of(text.begin(), text.end(), [](unsigned char c) { return std::isdigit(c) != 0; });
}

std::string origin_of(const ParsedUrl& url) {
    const std::string host = url.host.find(':') == std::string::npos ? url.host : "[" + url.host + "]";
    const bool default_port = (url.scheme == "http" && url.port == "80") ||
                              (url.scheme == "https" && url.port == "443");
    if (default_port) { return url.scheme + "://" + host; }
    return url.scheme + "://" + host + ":" + url.port;
}

} // namespace

void check_control(const Policy& policy) {
    if (policy.is_cancelled && policy.is_cancelled()) {
        throw Error(ErrorKind::Cancelled, "media acquisition was cancelled");
    }
    if (policy.deadline != Clock::time_point{} && Clock::now() >= policy.deadline) {
        throw Error(ErrorKind::DeadlineExceeded, "media acquisition exceeded request deadline");
    }
}

long bounded_timeout_ms(const Policy& policy, int configured) {
    if (policy.deadline == Clock::time_point{}) { return configured; }
    check_control(policy);
    const auto remaining =
        std::chrono::duration_cast<std::chrono::milliseconds>(policy.deadline - Clock::now())
            .count();
    return std::min<long>(configured, std::max<std::int64_t>(1, remaining));
}

ParsedUrl parse_http_url(std::string_view url) {
    if (url.empty() || has_space_or_control(url)) { reject_invalid(); }
    const std::size_t scheme_end = url.find("://");
    if (scheme_end == std::string_view::npos || scheme_end == 0) { reject_invalid(); }
    const std::string scheme = ascii_lower(url.substr(0, scheme_end));
    if (!std::all_of(scheme.begin(), scheme.end(), [](unsigned char c) {
            return std::isalpha(c) != 0;
        })) {
        reject_invalid();
    }
    std::string_view rest = url.substr(scheme_end + 3);
    const std::size_t path_at = rest.find_first_of("/?#");
    std::string_view authority = path_at == std::string_view::npos ? rest : rest.substr(0, path_at);
    std::string path           = "/";
    if (path_at != std::string_view::npos && rest[path_at] == '/') {
        path = std::string(rest.substr(path_at));
    } else if (path_at != std::string_view::npos && rest[path_at] == '?') {
        path += rest.substr(path_at);
    }
    const std::size_t fragment = path.find('#');
    if (fragment != std::string::npos) { path.resize(fragment); }
    if (path.empty()) { path = "/"; }

    if (authority.find('@') != std::string_view::npos) { reject_scheme(); }
    std::string host;
    std::string port;
    if (authority.starts_with('[')) {
        const std::size_t end = authority.find(']');
        if (end == std::string_view::npos || end == 1) { reject_invalid(); }
        host = std::string(authority.substr(1, end - 1));
        if (end + 1 < authority.size()) {
            if (authority[end + 1] != ':') { reject_invalid(); }
            port = std::string(authority.substr(end + 2));
        }
    } else {
        const std::size_t colon = authority.rfind(':');
        if (colon != std::string_view::npos) {
            host = std::string(authority.substr(0, colon));
            port = std::string(authority.substr(colon + 1));
        } else {
            host = std::string(authority);
        }
    }
    if (scheme != "http" && scheme != "https") { reject_scheme(); }
    if (host.empty()) { reject_scheme(); }
    if (port.empty()) {
        port = scheme == "https" ? "443" : "80";
    } else if (!digits_only(port)) {
        reject_invalid();
    } else {
        unsigned long value = 0;
        for (const char digit : port) {
            value = value * 10UL + static_cast<unsigned long>(digit - '0');
            if (value > 65535UL) { reject_invalid(); }
        }
        if (value == 0) { reject_invalid(); }
        port = std::to_string(value);
    }
    return ParsedUrl{.scheme = scheme, .host = std::move(host), .port = std::move(port),
                     .path = std::move(path)};
}

std::string resolve_redirect(std::string_view current, std::string_view location) {
    location = trim(location);
    if (location.empty()) {
        throw Error(ErrorKind::RemoteUnavailable, "media URL redirect has no location");
    }
    if (location.find("://") != std::string_view::npos) { return std::string(location); }
    const ParsedUrl base = parse_http_url(current);
    if (location.starts_with("//")) { return base.scheme + ":" + std::string(location); }
    const std::string origin = origin_of(base);
    if (location.starts_with('/')) { return origin + std::string(location); }
    if (location.starts_with('?')) {
        std::string path = base.path;
        const std::size_t query = path.find('?');
        if (query != std::string::npos) { path.resize(query); }
        return origin + path + std::string(location);
    }
    std::string path = base.path;
    const std::size_t query = path.find('?');
    if (query != std::string::npos) { path.resize(query); }
    const std::size_t slash = path.rfind('/');
    const std::string dir   = slash == std::string::npos ? "/" : path.substr(0, slash + 1);
    return origin + dir + std::string(location);
}

bool ipv4_address_disallowed(std::uint32_t host_order) noexcept {
    const std::uint32_t a = host_order;
    return (a >> 24U) == 0 || (a >> 24U) == 10 || (a >> 24U) == 127 || (a >> 16U) == 0xa9fe ||
           (a >> 20U) == 0xac1 || (a >> 16U) == 0xc0a8 || (a >> 22U) == 0x0191 ||
           (a >> 17U) == 0x6309 || (a >> 24U) >= 224;
}

bool ipv6_address_disallowed(std::span<const std::uint8_t, 16> bytes) noexcept {
    bool unspecified = true;
    for (const std::uint8_t byte : bytes) {
        if (byte != 0) { unspecified = false; }
    }
    if (unspecified) { return true; }
    bool loopback = true;
    for (std::size_t i = 0; i < 15; ++i) {
        if (bytes[i] != 0) { loopback = false; }
    }
    if (loopback && bytes[15] == 1) { return true; }
    if (bytes[0] == 0xfe && (bytes[1] & 0xc0U) == 0x80U) { return true; }
    if (bytes[0] == 0xff) { return true; }
    if ((bytes[0] & 0xfeU) == 0xfcU) { return true; }
    bool mapped = true;
    for (std::size_t i = 0; i < 10; ++i) {
        if (bytes[i] != 0) { mapped = false; }
    }
    if (mapped && bytes[10] == 0xff && bytes[11] == 0xff) {
        const std::uint32_t host = (static_cast<std::uint32_t>(bytes[12]) << 24U) |
                                   (static_cast<std::uint32_t>(bytes[13]) << 16U) |
                                   (static_cast<std::uint32_t>(bytes[14]) << 8U) | bytes[15];
        return ipv4_address_disallowed(host);
    }
    return false;
}

bool content_length_exceeds(std::uint64_t length, std::size_t max_bytes) noexcept {
    return length > static_cast<std::uint64_t>(max_bytes);
}

bool chunk_exceeds(std::size_t have, std::size_t amount, std::size_t max_bytes) noexcept {
    return have > max_bytes || amount > max_bytes - std::min(have, max_bytes);
}

HttpStatusClass classify_http_status(int status, int redirects_done, int max_redirects) noexcept {
    if (status >= 200 && status < 300) { return HttpStatusClass::Success; }
    if (status >= 300 && status < 400 && redirects_done < max_redirects) {
        return HttpStatusClass::Follow;
    }
    return HttpStatusClass::Fail;
}

} // namespace ninfer::product::media_acquire
