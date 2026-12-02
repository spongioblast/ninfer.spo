#include "ninfer/ops/read_through.h"
#include "ops/op_tester.h"

#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

int run_case(std::size_t bytes, std::uint32_t seed) {
    std::vector<std::uint32_t> words(bytes / 4);
    std::mt19937 random(seed);
    std::uint32_t expected = 0x5eed1234u;
    for (std::uint32_t& word : words) {
        word = random();
        expected ^= word;
    }
    GuardedDeviceBuffer data(bytes);
    GuardedDeviceBuffer sink(sizeof(std::uint32_t));
    if (bytes > 0) { data.copy_from_host(words.data(), bytes); }
    const std::uint32_t start = 0x5eed1234u;
    sink.copy_from_host(&start, sizeof(start));

    ops::read_through(data.data(), bytes, static_cast<std::uint32_t*>(sink.data()), nullptr);
    cuda_synchronize();

    std::uint32_t got = 0;
    sink.copy_to_host(&got, sizeof(got));
    int failures = 0;
    if (got != expected) {
        std::cerr << "FAIL read_through " << bytes << " bytes: got " << got << ", expected "
                  << expected << '\n';
        ++failures;
    }
    failures += data.verify_guards("read_through data");
    failures += sink.verify_guards("read_through sink");
    return failures;
}

int run_refusals() {
    GuardedDeviceBuffer data(64);
    GuardedDeviceBuffer sink(sizeof(std::uint32_t));
    auto* out    = static_cast<std::uint32_t*>(sink.data());
    int failures = 0;
    const auto refused = [&](auto&& call, const char* label) {
        try {
            call();
        } catch (const std::invalid_argument&) { return; }
        std::cerr << "FAIL read_through accepted " << label << '\n';
        ++failures;
    };
    refused([&] { ops::read_through(data.data(), 20, out, nullptr); }, "a length not of 16");
    refused([&] { ops::read_through(static_cast<std::uint8_t*>(data.data()) + 4, 16, out, nullptr); },
            "an unaligned start");
    refused([&] { ops::read_through(data.data(), 16, nullptr, nullptr); }, "no sink");
    return failures;
}

} // namespace

int main() {
    int failures = 0;
    for (const std::size_t bytes :
         {std::size_t{0}, std::size_t{16}, std::size_t{4096}, std::size_t{16} * 1000 + 16,
          std::size_t{32} << 20}) {
        failures += run_case(bytes, static_cast<std::uint32_t>(bytes) + 7u);
    }
    failures += run_refusals();
    if (failures == 0) { std::cout << "OK read_through\n"; }
    return failures == 0 ? 0 : 1;
}
