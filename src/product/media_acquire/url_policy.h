#pragma once

#include "product/media_acquire/acquire.h"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace ninfer::product::media_acquire {

struct ParsedUrl {
    std::string scheme;
    std::string host;
    std::string port;
    std::string path;
};

enum class HttpStatusClass {
    Success,
    Follow,
    Fail,
};

void check_control(const Policy& policy);
long bounded_timeout_ms(const Policy& policy, int configured);

// Throws std::invalid_argument with the same messages as the libcurl fetcher.
ParsedUrl parse_http_url(std::string_view url);

// `location` may be absolute, protocol-relative, or relative to `current`.
std::string resolve_redirect(std::string_view current, std::string_view location);

// Host-order IPv4 and a 16-byte IPv6 address. True when the address is not a public target.
bool ipv4_address_disallowed(std::uint32_t host_order) noexcept;
bool ipv6_address_disallowed(std::span<const std::uint8_t, 16> bytes) noexcept;

bool content_length_exceeds(std::uint64_t length, std::size_t max_bytes) noexcept;
bool chunk_exceeds(std::size_t have, std::size_t amount, std::size_t max_bytes) noexcept;

// `redirects_done` is how many redirects have already been followed.
HttpStatusClass classify_http_status(int status, int redirects_done, int max_redirects) noexcept;

} // namespace ninfer::product::media_acquire
