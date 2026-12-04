#include "product/media_acquire/platform/winhttp_fetch.h"

#include "product/media_acquire/url_policy.h"

#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <winhttp.h>

#include <chrono>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::product::media_acquire {
namespace {

using Clock = std::chrono::steady_clock;

std::string winhttp_error() {
    return "winhttp error " + std::to_string(GetLastError());
}

std::string winhttp_error_code(DWORD code) { return "winhttp error " + std::to_string(code); }

[[noreturn]] void fail_unavailable(const std::string& detail) {
    throw Error(ErrorKind::RemoteUnavailable, "failed to fetch media URL: " + detail);
}

[[noreturn]] void fail_timeout(const std::string& detail) {
    throw Error(ErrorKind::RemoteTimeout, "media URL fetch timed out: " + detail);
}

void ensure_wsa() {
    static std::once_flag once;
    static int rc = 0;
    std::call_once(once, [] {
        WSADATA data{};
        rc = WSAStartup(MAKEWORD(2, 2), &data);
    });
    if (rc != 0) { fail_unavailable("winsock init failed"); }
}

struct InternetHandle {
    HINTERNET handle = nullptr;

    explicit InternetHandle(HINTERNET value = nullptr) : handle(value) {}
    ~InternetHandle() {
        if (handle != nullptr) { WinHttpCloseHandle(handle); }
    }

    InternetHandle(const InternetHandle&)            = delete;
    InternetHandle& operator=(const InternetHandle&) = delete;

    InternetHandle(InternetHandle&& other) noexcept : handle(other.handle) { other.handle = nullptr; }
};

std::wstring widen(std::string_view text) {
    if (text.empty()) { return {}; }
    const int chars = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(),
                                          static_cast<int>(text.size()), nullptr, 0);
    if (chars <= 0) { throw std::invalid_argument("invalid media URL"); }
    std::wstring out(static_cast<std::size_t>(chars), L'\0');
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), static_cast<int>(text.size()),
                        out.data(), chars);
    return out;
}

std::string narrow(std::wstring_view text) {
    if (text.empty()) { return {}; }
    const int bytes = WideCharToMultiByte(CP_UTF8, 0, text.data(), static_cast<int>(text.size()),
                                          nullptr, 0, nullptr, nullptr);
    if (bytes <= 0) { fail_unavailable(winhttp_error()); }
    std::string out(static_cast<std::size_t>(bytes), '\0');
    WideCharToMultiByte(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), out.data(), bytes,
                        nullptr, nullptr);
    return out;
}

bool sockaddr_disallowed(const sockaddr* address) {
    if (address->sa_family == AF_INET) {
        const auto* v4 = reinterpret_cast<const sockaddr_in*>(address);
        return ipv4_address_disallowed(ntohl(v4->sin_addr.s_addr));
    }
    if (address->sa_family != AF_INET6) { return true; }
    const auto* v6 = reinterpret_cast<const sockaddr_in6*>(address);
    return ipv6_address_disallowed(std::span<const std::uint8_t, 16>{v6->sin6_addr.s6_addr, 16});
}

void ensure_resolved(const ParsedUrl& url, bool allow_private) {
    addrinfo hints{};
    hints.ai_family   = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* raw     = nullptr;
    const int rc      = getaddrinfo(url.host.c_str(), url.port.c_str(), &hints, &raw);
    if (rc != 0) {
        const char* text = gai_strerrorA(rc);
        throw Error(ErrorKind::RemoteUnavailable,
                    std::string("failed to resolve media URL host: ") +
                        (text == nullptr ? "" : text));
    }
    std::unique_ptr<addrinfo, decltype(&freeaddrinfo)> addresses(raw, freeaddrinfo);
    bool selected = false;
    for (const addrinfo* it = raw; it != nullptr; it = it->ai_next) {
        if (it->ai_addr == nullptr) { continue; }
        if (it->ai_family != AF_INET && it->ai_family != AF_INET6) { continue; }
        if (!allow_private && sockaddr_disallowed(it->ai_addr)) { continue; }
        selected = true;
        if (it->ai_family == AF_INET) { break; }
    }
    if (!selected) {
        throw std::invalid_argument("media URL resolves only to disallowed network addresses");
    }
}

void ensure_peer_allowed(HINTERNET request, bool allow_private) {
    if (allow_private) { return; }
    WINHTTP_CONNECTION_INFO info{};
    info.cbSize = sizeof(info);
    DWORD size  = sizeof(info);
    if (!WinHttpQueryOption(request, WINHTTP_OPTION_CONNECTION_INFO, &info, &size) ||
        sockaddr_disallowed(reinterpret_cast<const sockaddr*>(&info.RemoteAddress))) {
        throw std::invalid_argument("media URL resolves only to disallowed network addresses");
    }
}

std::optional<std::wstring> query_header(HINTERNET request, DWORD info) {
    DWORD bytes = 0;
    WinHttpQueryHeaders(request, info, WINHTTP_HEADER_NAME_BY_INDEX, WINHTTP_NO_OUTPUT_BUFFER,
                        &bytes, WINHTTP_NO_HEADER_INDEX);
    if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || bytes < sizeof(wchar_t)) {
        return std::nullopt;
    }
    std::wstring value(bytes / sizeof(wchar_t), L'\0');
    if (!WinHttpQueryHeaders(request, info, WINHTTP_HEADER_NAME_BY_INDEX, value.data(), &bytes,
                             WINHTTP_NO_HEADER_INDEX)) {
        return std::nullopt;
    }
    const std::size_t end = value.find(L'\0');
    if (end != std::wstring::npos) { value.resize(end); }
    return value;
}

std::optional<std::uint64_t> content_length_of(HINTERNET request) {
    const std::optional<std::wstring> header = query_header(request, WINHTTP_QUERY_CONTENT_LENGTH);
    if (!header || header->empty()) { return std::nullopt; }
    std::uint64_t value = 0;
    for (const wchar_t digit : *header) {
        if (digit < L'0' || digit > L'9') { return std::nullopt; }
        const auto next = static_cast<std::uint64_t>(digit - L'0');
        if (value > (std::numeric_limits<std::uint64_t>::max() - next) / 10U) {
            return std::nullopt;
        }
        value = value * 10U + next;
    }
    return value;
}

[[noreturn]] void note_transport_error(DWORD code, const Policy& policy) {
    check_control(policy);
    if (code == ERROR_WINHTTP_TIMEOUT) { fail_timeout(winhttp_error_code(code)); }
    fail_unavailable(winhttp_error_code(code));
}

std::vector<std::uint8_t> read_body(HINTERNET request, const Policy& policy,
                                    Clock::time_point deadline) {
    if (const std::optional<std::uint64_t> declared = content_length_of(request);
        declared && content_length_exceeds(*declared, policy.max_bytes)) {
        throw Error(ErrorKind::BudgetExceeded, "media URL exceeds byte limit");
    }
    std::vector<std::uint8_t> body;
    while (true) {
        check_control(policy);
        if (Clock::now() >= deadline) { fail_timeout(winhttp_error_code(ERROR_WINHTTP_TIMEOUT)); }
        DWORD available = 0;
        if (!WinHttpQueryDataAvailable(request, &available)) {
            const DWORD code = GetLastError();
            if (code == ERROR_WINHTTP_TIMEOUT) { continue; }
            note_transport_error(code, policy);
        }
        if (available == 0) { break; }
        if (chunk_exceeds(body.size(), available, policy.max_bytes)) {
            throw Error(ErrorKind::BudgetExceeded, "media URL exceeds byte limit");
        }
        const std::size_t offset = body.size();
        body.resize(offset + available);
        DWORD read = 0;
        if (!WinHttpReadData(request, body.data() + offset, available, &read)) {
            const DWORD code = GetLastError();
            body.resize(offset);
            if (code == ERROR_WINHTTP_TIMEOUT) { continue; }
            note_transport_error(code, policy);
        }
        body.resize(offset + read);
        if (read == 0) { break; }
    }
    return body;
}

struct Hop {
    bool complete = false;
    std::vector<std::uint8_t> bytes;
    std::string location;
};

Hop perform_hop(HINTERNET session, const ParsedUrl& parts, const Policy& policy, int redirect) {
    const auto budget = std::chrono::milliseconds(bounded_timeout_ms(policy, policy.timeout_ms));
    const auto deadline = Clock::now() + budget;
    const int connect_ms = static_cast<int>(bounded_timeout_ms(policy, policy.connect_timeout_ms));
    const int total_ms   = static_cast<int>(std::max<std::chrono::milliseconds::rep>(1, budget.count()));
    const int receive_ms = std::max(1, std::min(1000, total_ms));

    const unsigned long port_value = std::stoul(parts.port);
    InternetHandle connection(WinHttpConnect(session, widen(parts.host).c_str(),
                                             static_cast<INTERNET_PORT>(port_value), 0));
    if (connection.handle == nullptr) { note_transport_error(GetLastError(), policy); }
    const DWORD secure = parts.scheme == "https" ? WINHTTP_FLAG_SECURE : 0;
    InternetHandle request(WinHttpOpenRequest(connection.handle, L"GET", widen(parts.path).c_str(),
                                              nullptr, WINHTTP_NO_REFERER,
                                              WINHTTP_DEFAULT_ACCEPT_TYPES, secure));
    if (request.handle == nullptr) { note_transport_error(GetLastError(), policy); }

    // TLS certificate checks stay at WinHTTP's default. Do not set SECURITY_FLAG_IGNORE_*.
    DWORD never = WINHTTP_OPTION_REDIRECT_POLICY_NEVER;
    if (!WinHttpSetOption(request.handle, WINHTTP_OPTION_REDIRECT_POLICY, &never, sizeof(never))) {
        note_transport_error(GetLastError(), policy);
    }
    if (!WinHttpSetTimeouts(request.handle, connect_ms, connect_ms, total_ms, receive_ms)) {
        note_transport_error(GetLastError(), policy);
    }
    if (!WinHttpSendRequest(request.handle, WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA,
                            0, 0, 0)) {
        note_transport_error(GetLastError(), policy);
    }
    if (!WinHttpReceiveResponse(request.handle, nullptr)) {
        note_transport_error(GetLastError(), policy);
    }
    ensure_peer_allowed(request.handle, policy.allow_private_network);

    DWORD status = 0;
    DWORD status_size = sizeof(status);
    if (!WinHttpQueryHeaders(request.handle, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                             WINHTTP_HEADER_NAME_BY_INDEX, &status, &status_size,
                             WINHTTP_NO_HEADER_INDEX)) {
        note_transport_error(GetLastError(), policy);
    }
    if (const std::optional<std::uint64_t> declared = content_length_of(request.handle);
        declared && content_length_exceeds(*declared, policy.max_bytes)) {
        throw Error(ErrorKind::BudgetExceeded, "media URL exceeds byte limit");
    }
    const HttpStatusClass kind = classify_http_status(static_cast<int>(status), redirect,
                                                      policy.max_redirects);
    if (kind == HttpStatusClass::Fail) {
        throw Error(ErrorKind::RemoteUnavailable,
                    "media URL returned HTTP " + std::to_string(status));
    }
    if (kind == HttpStatusClass::Follow) {
        const std::optional<std::wstring> location =
            query_header(request.handle, WINHTTP_QUERY_LOCATION);
        if (!location || location->empty()) {
            throw Error(ErrorKind::RemoteUnavailable, "media URL redirect has no location");
        }
        return Hop{.complete = false, .bytes = {}, .location = narrow(*location)};
    }
    Hop hop;
    hop.complete = true;
    hop.bytes    = read_body(request.handle, policy, deadline);
    check_control(policy);
    return hop;
}

} // namespace

std::vector<std::uint8_t> fetch_url_winhttp(std::string url, const Policy& policy) {
    if (!policy.allow_remote) { throw std::invalid_argument("remote media URLs are disabled"); }
    ensure_wsa();
    // No proxy, as in the curl path: the address checks must see the real destination.
    InternetHandle session(WinHttpOpen(L"ninfer/vision", WINHTTP_ACCESS_TYPE_NO_PROXY,
                                       WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0));
    if (session.handle == nullptr) { fail_unavailable(winhttp_error()); }
    DWORD never = WINHTTP_OPTION_REDIRECT_POLICY_NEVER;
    WinHttpSetOption(session.handle, WINHTTP_OPTION_REDIRECT_POLICY, &never, sizeof(never));

    for (int redirect = 0; redirect <= policy.max_redirects; ++redirect) {
        check_control(policy);
        const ParsedUrl parts = parse_http_url(url);
        ensure_resolved(parts, policy.allow_private_network);
        check_control(policy);
        Hop hop = perform_hop(session.handle, parts, policy, redirect);
        if (hop.complete) { return std::move(hop.bytes); }
        url = resolve_redirect(url, hop.location);
    }
    throw Error(ErrorKind::RemoteUnavailable, "too many media URL redirects");
}

} // namespace ninfer::product::media_acquire
