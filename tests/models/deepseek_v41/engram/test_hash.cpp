#include "models/deepseek_v41/engram/hash.h"
#include "models/deepseek_v41/support/npy.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ninfer::models::deepseek_v41::EngramHashState;
using ninfer::models::deepseek_v41::EngramHashTables;
using ninfer::models::deepseek_v41::EngramRamLayer;
using ninfer::models::deepseek_v41::EngramRamTable;
using ninfer::models::deepseek_v41::gather_engram_rows;

int g_fail = 0;

void expect(bool ok, const char* label) {
    if (!ok) {
        std::cout << "FAIL " << label << "\n";
        ++g_fail;
    }
}

void test_gather() {
    constexpr int rows = 10;
    constexpr int bytes = 32;
    std::vector<std::uint8_t> table(static_cast<std::size_t>(rows * bytes));
    for (int row = 0; row < rows; ++row) {
        for (int i = 0; i < bytes; ++i) table[static_cast<std::size_t>(row * bytes + i)] =
            static_cast<std::uint8_t>(row * 3 + i);
    }
    EngramRamLayer layer{table.data(), rows, bytes};
    EngramRamTable ram(bytes, {layer});
    const int32_t ids[] = {3, 1, 7, 0, 9, 4};
    std::vector<std::uint8_t> dst(6 * bytes);
    gather_engram_rows(ram, 0, ids, 2, 3, dst.data(), 4);
    bool match = true;
    for (int i = 0; i < 6; ++i) {
        if (std::memcmp(dst.data() + i * bytes, table.data() + ids[i] * bytes, bytes) != 0) match = false;
    }
    expect(match, "gather threads");
    std::fill(dst.begin(), dst.end(), 0);
    gather_engram_rows(ram, 0, ids, 2, 3, dst.data(), 1);
    match = true;
    for (int i = 0; i < 6; ++i) {
        if (std::memcmp(dst.data() + i * bytes, table.data() + ids[i] * bytes, bytes) != 0) match = false;
    }
    expect(match, "gather serial");
    bool threw = false;
    const int32_t bad[] = {10};
    try {
        gather_engram_rows(ram, 0, bad, 1, 1, dst.data(), 1);
    } catch (const std::out_of_range&) { threw = true; }
    expect(threw, "gather out of range");
    std::cout << "gather self-check done\n";
}

void test_gap() {
    EngramHashTables tables;
    const int32_t map[] = {0, 1, 2, 3};
    const int64_t mult[] = {3, 5};
    const int64_t primes[] = {11};
    const int64_t offsets[] = {0};
    tables.vocab = 4;
    tables.pad_id = 2;
    tables.n_layers = 1;
    tables.max_ngram = 2;
    tables.n_heads = 1;
    tables.token_map = map;
    tables.multipliers = mult;
    tables.primes = primes;
    tables.offsets = offsets;
    EngramHashState state(tables);
    bool threw = false;
    int32_t id = 1, hash = 0;
    try {
        state.consume(&id, 1, 3, nullptr, &hash);
    } catch (const std::invalid_argument&) { threw = true; }
    expect(threw, "hash history gap");
}

int compare_ids(const std::string& name, const int32_t* got, const int32_t* ref, std::size_t n) {
    int mismatch = 0;
    for (std::size_t i = 0; i < n; ++i) mismatch += got[i] != ref[i];
    std::cout << name << " mismatches=" << mismatch << " / " << n << "\n";
    if (mismatch) {
        std::cout << "FAIL " << name << "\n";
        ++g_fail;
    }
    return mismatch;
}

void run_chunks(EngramHashState& state, const int32_t* tokens, int n, const std::uint8_t* mask,
                int32_t* out, int stride) {
    state.reset();
    for (int pos = 0; pos < n; pos += 7) {
        const int len = std::min(7, n - pos);
        state.consume(tokens + pos, len, pos, mask ? mask + pos : nullptr, out + pos * stride);
    }
}

} // namespace

int main() {
    try {
        test_gather();
        test_gap();
        const char* env = std::getenv("NINFER_DS41_FIXTURES");
        const auto root = env ? std::filesystem::path(env) / "engram" : std::filesystem::path{};
        if (env == nullptr || env[0] == '\0' || !std::filesystem::exists(root / "hash_out.npy")) {
            std::cout << "SKIP engram hash fixtures\n";
            return g_fail ? 1 : 77;
        }
        const auto token_map = ninfer::test::npy::load(root / "hash_token_map.npy");
        const auto pad       = ninfer::test::npy::load(root / "hash_pad.npy");
        const auto mult      = ninfer::test::npy::load(root / "hash_multipliers.npy");
        const auto primes    = ninfer::test::npy::load(root / "hash_primes.npy");
        const auto offsets   = ninfer::test::npy::load(root / "hash_offsets.npy");
        const auto prompt    = ninfer::test::npy::load(root / "hash_prompt.npy");
        const auto plain     = ninfer::test::npy::load(root / "hash_out.npy");
        const auto mask      = ninfer::test::npy::load(root / "hash_mask.npy");
        const auto masked    = ninfer::test::npy::load(root / "hash_out_masked.npy");

        EngramHashTables tables;
        tables.vocab     = static_cast<int32_t>(token_map.shape.at(0));
        tables.pad_id    = pad.i32()[0];
        tables.n_layers  = static_cast<int32_t>(mult.shape.at(0));
        tables.max_ngram = static_cast<int32_t>(mult.shape.at(1));
        tables.n_heads   = static_cast<int32_t>(primes.shape.at(2));
        tables.token_map = token_map.i32();
        tables.multipliers = mult.i64();
        tables.primes    = primes.i64();
        tables.offsets   = offsets.i64();
        const int n      = static_cast<int>(prompt.shape.at(0));
        const int cols   = tables.n_cols();
        const int stride = tables.n_layers * cols;
        expect(plain.numel() == static_cast<int64_t>(n) * stride, "plain shape");
        expect(masked.numel() == plain.numel(), "masked shape");

        std::vector<int32_t> once(static_cast<std::size_t>(plain.numel()));
        std::vector<int32_t> chunks(once.size());
        EngramHashState state(tables);
        state.consume(prompt.i32(), n, 0, nullptr, once.data());
        compare_ids("hash one-shot", once.data(), plain.i32(), once.size());
        run_chunks(state, prompt.i32(), n, nullptr, chunks.data(), stride);
        compare_ids("hash chunks-7", chunks.data(), plain.i32(), chunks.size());
        compare_ids("hash one-shot vs chunks", once.data(), chunks.data(), once.size());

        state.reset();
        state.consume(prompt.i32(), n, 0, nullptr, once.data());
        state.consume(prompt.i32() + 11, n - 11, 11, nullptr, once.data() + 11 * stride);
        compare_ids("hash rewind", once.data(), plain.i32(), once.size());

        std::vector<int32_t> masked_once(once.size()), masked_chunks(once.size());
        state.reset();
        state.consume(prompt.i32(), n, 0, mask.u8(), masked_once.data());
        compare_ids("hash masked", masked_once.data(), masked.i32(), masked_once.size());
        run_chunks(state, prompt.i32(), n, mask.u8(), masked_chunks.data(), stride);
        compare_ids("hash masked chunks-7", masked_chunks.data(), masked.i32(), masked_chunks.size());

        std::cout << (g_fail ? "FAILED\n" : "OK\n");
        return g_fail ? 1 : 0;
    } catch (const std::exception& ex) {
        std::cout << "FAIL exception " << ex.what() << "\n";
        return 1;
    }
}
