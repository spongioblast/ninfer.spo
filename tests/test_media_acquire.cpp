#include "product/media_acquire/acquire.h"
#include "product/media_acquire/url_policy.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

int failures = 0;

void check(bool ok, std::string_view message) {
    if (ok) { return; }
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
}

void test_parse_and_redirect() {
    using ninfer::product::media_acquire::parse_http_url;
    using ninfer::product::media_acquire::resolve_redirect;
    const auto http = parse_http_url("http://example.com/a");
    check(http.scheme == "http" && http.host == "example.com" && http.port == "80" &&
              http.path == "/a",
          "http URL parts");
    const auto https = parse_http_url("https://example.com:8443/a/b?q=1#frag");
    check(https.scheme == "https" && https.port == "8443" && https.path == "/a/b?q=1",
          "https port, query, and fragment");
    const auto upper = parse_http_url("HTTP://Example.COM");
    check(upper.scheme == "http" && upper.host == "Example.COM" && upper.path == "/",
          "scheme case and default path");
    const auto v6 = parse_http_url("http://[2001:db8::1]/x");
    check(v6.host == "2001:db8::1" && v6.port == "80" && v6.path == "/x", "IPv6 literal");

    auto rejects = [](std::string_view url, std::string_view expected) {
        try {
            parse_http_url(url);
            check(false, std::string("accepted ") + std::string(url));
        } catch (const std::invalid_argument& error) {
            check(std::string(error.what()).find(expected) != std::string::npos, error.what());
        }
    };
    rejects("not a url", "invalid media URL");
    rejects("http://example.com:99999/", "invalid media URL");
    rejects("ftp://example.com/a", "credential-free");
    rejects("http://user:pass@example.com/", "credential-free");
    rejects("file:///tmp/a.png", "credential-free");

    check(resolve_redirect("https://example.com/a/b/c", "d") == "https://example.com/a/b/d",
          "relative redirect");
    check(resolve_redirect("https://example.com/a/b/c", "/z") == "https://example.com/z",
          "absolute path redirect");
    check(resolve_redirect("https://example.com/a/b/c?y=1", "?x=1") ==
              "https://example.com/a/b/c?x=1",
          "query redirect");
    check(resolve_redirect("https://example.com/a", "https://other.example/z") ==
              "https://other.example/z",
          "absolute redirect");
    check(resolve_redirect("https://example.com/a", "//other.example/z") ==
              "https://other.example/z",
          "protocol-relative redirect");
    check(resolve_redirect("https://[2001:db8::1]/a/b", "c") == "https://[2001:db8::1]/a/c",
          "IPv6 relative redirect");
}

void test_address_and_caps() {
    using ninfer::product::media_acquire::chunk_exceeds;
    using ninfer::product::media_acquire::classify_http_status;
    using ninfer::product::media_acquire::content_length_exceeds;
    using ninfer::product::media_acquire::HttpStatusClass;
    using ninfer::product::media_acquire::ipv4_address_disallowed;
    using ninfer::product::media_acquire::ipv6_address_disallowed;
    check(ipv4_address_disallowed(0x7f000001), "loopback");
    check(ipv4_address_disallowed(0x0a000001), "10/8");
    check(ipv4_address_disallowed(0xac100001), "172.16/12");
    check(!ipv4_address_disallowed(0xac0f0001), "172.15 is public");
    check(ipv4_address_disallowed(0xc0a80001), "192.168/16");
    check(ipv4_address_disallowed(0xa9fe0001), "link local");
    check(ipv4_address_disallowed(0x64400001), "CGNAT");
    check(ipv4_address_disallowed(0xc6120001), "benchmarking");
    check(ipv4_address_disallowed(0xe0000001), "multicast");
    check(ipv4_address_disallowed(0), "unspecified v4");
    check(!ipv4_address_disallowed(0x08080808), "8.8.8.8");

    auto v6_of = [](std::initializer_list<std::uint8_t> prefix) {
        std::array<std::uint8_t, 16> out{};
        std::copy(prefix.begin(), prefix.end(), out.begin());
        return out;
    };
    check(ipv6_address_disallowed(v6_of({})), "unspecified v6");
    check(ipv6_address_disallowed(v6_of({0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1})),
          "loopback v6");
    check(ipv6_address_disallowed(v6_of({0xfe, 0x80})), "link local v6");
    check(ipv6_address_disallowed(v6_of({0xff, 0x02})), "multicast v6");
    check(ipv6_address_disallowed(v6_of({0xfc})), "unique local");
    check(!ipv6_address_disallowed(v6_of({0x20, 0x01, 0x0d, 0xb8})),
          "documentation v6 is not private here");
    check(ipv6_address_disallowed(v6_of({0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 127, 0, 0, 1})),
          "v4-mapped loopback");
    check(!ipv6_address_disallowed(v6_of({0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 8, 8, 8, 8})),
          "v4-mapped public");

    check(!content_length_exceeds(100, 100) && content_length_exceeds(101, 100), "content length");
    check(!chunk_exceeds(90, 10, 100) && chunk_exceeds(90, 11, 100), "chunk cap");
    check(classify_http_status(200, 0, 3) == HttpStatusClass::Success, "200");
    check(classify_http_status(302, 0, 3) == HttpStatusClass::Follow, "302 follows");
    check(classify_http_status(302, 3, 3) == HttpStatusClass::Fail, "redirect limit");
    check(classify_http_status(404, 0, 3) == HttpStatusClass::Fail, "404");
}

void test_loopback_is_refused() {
    ninfer::product::media_acquire::Source source;
    source.kind  = ninfer::product::media_acquire::SourceKind::Url;
    source.value = "http://127.0.0.1/image.png";
    try {
        ninfer::product::media_acquire::acquire_bytes(source, {});
        check(false, "loopback URL was fetched");
    } catch (const std::invalid_argument& error) {
        check(std::string(error.what()).find("disallowed") != std::string::npos, error.what());
    }
    ninfer::product::media_acquire::Policy disabled;
    disabled.allow_remote = false;
    source.value          = "https://example.com/a.png";
    try {
        ninfer::product::media_acquire::acquire_bytes(source, disabled);
        check(false, "remote URL was fetched while disabled");
    } catch (const std::invalid_argument& error) {
        check(std::string(error.what()).find("disabled") != std::string::npos, error.what());
    }
}

void test_live_urls() {
    // The 280px thumb of this file currently returns Wikimedia's own HTTP 400.
    // The full PNG is the same public image, and its http URL redirects to https.
    const std::string https =
        "https://upload.wikimedia.org/wikipedia/commons/4/47/PNG_transparency_demonstration_1.png";
    const std::string http =
        "http://upload.wikimedia.org/wikipedia/commons/4/47/PNG_transparency_demonstration_1.png";
    ninfer::product::media_acquire::Policy policy;
    policy.connect_timeout_ms = 8000;
    policy.timeout_ms         = 20000;
    ninfer::product::media_acquire::Source source;
    source.kind  = ninfer::product::media_acquire::SourceKind::Url;
    source.value = https;
    const std::vector<std::uint8_t> png =
        ninfer::product::media_acquire::acquire_bytes(source, policy);
    check(png.size() >= 8 && png[0] == 0x89 && png[1] == 'P' && png[2] == 'N' && png[3] == 'G',
          "https image is a PNG");
    std::cout << "live https bytes=" << png.size() << "\n";

    source.value = http;
    const std::vector<std::uint8_t> redirected =
        ninfer::product::media_acquire::acquire_bytes(source, policy);
    check(redirected.size() >= 8 && redirected[0] == 0x89, "http redirect returned a PNG");
    std::cout << "live redirect bytes=" << redirected.size() << "\n";

    policy.max_bytes = 64;
    source.value     = https;
    try {
        ninfer::product::media_acquire::acquire_bytes(source, policy);
        check(false, "oversized download was accepted");
    } catch (const ninfer::product::media_acquire::Error& error) {
        check(error.kind() == ninfer::product::media_acquire::ErrorKind::BudgetExceeded,
              error.what());
        std::cout << "live cap: " << error.what() << "\n";
    }
}

} // namespace

// The live URL checks need the public internet, so ctest leaves them out.
// Run them by hand with --live.
int main(int argc, char** argv) {
    const bool live = argc > 1 && std::string_view(argv[1]) == "--live";
    try {
        test_parse_and_redirect();
        test_address_and_caps();
        test_loopback_is_refused();
        if (live) { test_live_urls(); }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) { return 1; }
    std::cout << "ok\n";
    return 0;
}
