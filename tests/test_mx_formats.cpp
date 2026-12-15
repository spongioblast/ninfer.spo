#include "artifact/formats.h"
#include "core/cpu_isa.h"
#include "core/numa_alloc.h"
#include "core/overlapped_io.h"
#include "core/weight_view.h"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

using ninfer::QType;
using ninfer::QuantLayout;

int failures = 0;

void expect(bool condition, const char* label) {
    if (!condition) {
        std::cerr << "FAIL " << label << '\n';
        ++failures;
    }
}

void expect_u64(std::uint64_t actual, std::uint64_t expected, const char* label) {
    if (actual != expected) {
        std::cerr << "FAIL " << label << ": expected " << expected << ", got " << actual << '\n';
        ++failures;
    }
}

template <typename Fn>
void expect_throws(Fn&& fn, const char* label) {
    try {
        fn();
    } catch (const std::exception&) { return; }
    std::cerr << "FAIL " << label << " did not throw\n";
    ++failures;
}

void names_round_trip() {
    namespace a = ninfer::artifact;
    for (const auto format : {QType::MXFP4, QType::MXFP8, QType::FP8_ENGRAM}) {
        expect(a::parse_format(a::format_name(format)) == format, "format name round trip");
    }
    for (const auto layout : {QuantLayout::BlockScaleK32RowMajor, QuantLayout::BlockScale32x32,
                              QuantLayout::RowInterleavedK32}) {
        expect(a::parse_layout(a::layout_name(layout)) == layout, "layout name round trip");
    }
    expect(a::format_name(QType::MXFP4) == "mxfp4_e2m1_ue8m0", "mxfp4 name");
    expect(a::layout_name(QuantLayout::BlockScaleK32RowMajor) == "block_scale_k32_row_v1",
           "k32 row name");
    expect(a::layout_name(QuantLayout::BlockScaleK32M128x2).empty(),
           "device image layout has no artifact name");
}

void expert_bank_geometry() {
    // DeepSeek-V4.1-Flash routed experts: 384 x [2304, 5120] gate/up and [5120, 2304] down.
    const std::uint64_t gate[] = {384, 2304, 5120};
    const auto g = ninfer::weight_geometry(QType::MXFP4, QuantLayout::BlockScaleK32RowMajor, gate);
    expect_u64(g.code_bytes_per_row, 2560, "gate code row");
    expect_u64(g.scale_bytes_per_row, 160, "gate scale row");
    expect_u64(g.code_bytes, 5898240, "gate codes per expert");
    expect_u64(g.scale_offset, 5898240, "gate scale offset");
    expect_u64(g.scale_bytes, 368640, "gate scales per expert");
    expect_u64(g.expert_stride, 6266880, "gate expert stride");
    expect_u64(g.bytes, 384ULL * 6266880, "gate bank bytes");
    expect_u64(g.alignment, 4096, "bank alignment");

    const std::uint64_t down[] = {384, 5120, 2304};
    const auto d = ninfer::weight_geometry(QType::MXFP4, QuantLayout::BlockScaleK32RowMajor, down);
    expect_u64(d.expert_stride, 6266880, "down expert stride");
    expect_u64(d.scale_bytes_per_row, 72, "down scale row");

    const std::uint64_t odd[] = {3, 40, 96};
    const auto o = ninfer::weight_geometry(QType::MXFP4, QuantLayout::BlockScaleK32RowMajor, odd);
    expect_u64(o.scale_offset, 4096, "padded scale offset");
    expect_u64(o.expert_stride, 8192, "padded expert stride");
    expect_u64(o.bytes, 3 * 8192, "padded bank bytes");

    const std::uint64_t bad_k[] = {2, 16, 48};
    expect_throws(
        [&] { (void)ninfer::weight_geometry(QType::MXFP4, QuantLayout::BlockScaleK32RowMajor, bad_k); },
        "K not divisible by 32");
    expect_throws(
        [&] { (void)ninfer::weight_geometry(QType::FP8_E4M3FN, QuantLayout::BlockScaleK32RowMajor, gate); },
        "k32 row rejects plain FP8");
}

void matrix_geometry() {
    const std::uint64_t w[] = {64, 96};
    const auto mx4 = ninfer::weight_geometry(QType::MXFP4, QuantLayout::BlockScaleK32RowMajor, w);
    expect_u64(mx4.code_bytes, 64 * 48, "mxfp4 matrix codes");
    expect_u64(mx4.scale_offset, 3072, "mxfp4 matrix scale offset");
    expect_u64(mx4.bytes, 3072 + 64 * 3, "mxfp4 matrix bytes");
    expect_u64(ninfer::weight_scale_offset(mx4, 5, 2), 3072 + 5 * 3 + 2, "mxfp4 scale index");

    const auto mx8 = ninfer::weight_geometry(QType::MXFP8, QuantLayout::BlockScale32x32, w);
    expect_u64(mx8.code_bytes, 64 * 96, "mxfp8 codes");
    expect_u64(mx8.scale_offset, 6144, "mxfp8 scale offset");
    expect_u64(mx8.scale_bytes, 2 * 3, "mxfp8 scale grid");
    expect_u64(ninfer::weight_scale_offset(mx8, 33, 2), 6144 + 1 * 3 + 2, "mxfp8 scale index");
    const std::uint64_t ragged[] = {40, 96};
    expect_throws(
        [&] { (void)ninfer::weight_geometry(QType::MXFP8, QuantLayout::BlockScale32x32, ragged); },
        "32x32 requires N divisible by 32");

    const std::uint64_t table[] = {1000, 256};
    const auto engram =
        ninfer::weight_geometry(QType::FP8_ENGRAM, QuantLayout::RowInterleavedK32, table);
    expect_u64(engram.code_bytes_per_row, 264, "engram row bytes");
    expect_u64(engram.bytes, 264000, "engram table bytes");
}

void native_matrix_weight() {
    const std::uint64_t w[] = {64, 96};
    ninfer::WeightParent parent;
    parent.geometry = ninfer::weight_geometry(QType::MXFP4, QuantLayout::BlockScaleK32RowMajor, w);
    std::vector<std::byte> storage(parent.geometry.bytes);
    parent.data = storage.data();
    ninfer::WeightView view;
    view.shape = {64, 96};
    view.parts = {{&parent, 0, 64 * 96}};
    const auto weight = ninfer::native_weight(view);
    expect(weight.qtype == QType::MXFP4, "native qtype");
    expect(weight.scale_dtype == ninfer::DType::U8, "native scale dtype");
    expect(weight.scales == storage.data() + 3072, "native scale pointer");
    expect_u64(static_cast<std::uint64_t>(weight.scale_ne[0]), 3, "native scale columns");
}

void platform_primitives() {
    const auto tier = ninfer::best_cpu_kernel_tier();
    std::cout << "cpu kernel tier: " << ninfer::cpu_kernel_tier_name(tier) << '\n';
    const int nodes = ninfer::numa_node_count();
    expect(nodes >= 1, "numa node count");
    std::size_t cores = 0;
    for (int node = 0; node < nodes; ++node) {
        const auto slots = ninfer::numa_node_cores(node);
        std::cout << "numa node " << node << ": " << slots.size() << " cores\n";
        cores += slots.size();
    }
    expect(cores >= 1, "physical cores found");

    ninfer::NumaBuffer buffer(1 << 20, 0);
    expect(buffer.data() != nullptr, "numa buffer");
    std::memset(buffer.data(), 0x5A, buffer.size());
    ninfer::NumaBuffer moved = std::move(buffer);
    expect(buffer.data() == nullptr && moved.size() == (1 << 20), "numa buffer move");
}

void unbuffered_read() {
    const auto path = std::filesystem::temp_directory_path() / "ninfer_overlapped_io_test.bin";
    constexpr std::size_t kBytes = 3 * 4096 + 100;
    {
        std::ofstream out(path, std::ios::binary);
        for (std::size_t i = 0; i < kBytes; ++i) { out.put(static_cast<char>(i * 7 + 3)); }
    }
    {
        ninfer::UnbufferedFile file(path);
        expect_u64(file.size(), kBytes, "file size");
        ninfer::NumaBuffer target(4 * 4096, -1);
        std::memset(target.data(), 0, target.size());
        const ninfer::UnbufferedRead reads[] = {
            {2 * 4096, 2 * 4096, target.data()},
            {0, 4096, target.data() + 2 * 4096},
        };
        file.read(reads, 2);
        bool same = true;
        for (std::size_t i = 0; i < 4096 + 100; ++i) {
            same &= target.data()[i] == static_cast<std::byte>((2 * 4096 + i) * 7 + 3);
        }
        for (std::size_t i = 0; i < 4096; ++i) {
            same &= target.data()[2 * 4096 + i] == static_cast<std::byte>(i * 7 + 3);
        }
        expect(same, "unbuffered read contents");
        const ninfer::UnbufferedRead misaligned[] = {{100, 4096, target.data()}};
        expect_throws([&] { file.read(misaligned); }, "misaligned read rejected");
    }
    std::filesystem::remove(path);
}

} // namespace

int main() {
    names_round_trip();
    expert_bank_geometry();
    matrix_geometry();
    native_matrix_weight();
    platform_primitives();
    unbuffered_read();
    if (failures == 0) { std::cout << "mx formats: ok\n"; }
    return failures == 0 ? 0 : 1;
}
