#include "core/cpu_isa.h"
#include "core/numa_alloc.h"
#include "ops/linear/mxfp4_cpu/mxfp4_cpu.h"
#include "ops/linear/mxfp4_cpu/mxfp4_cpu_detail.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include <immintrin.h>

#ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#    define NOMINMAX
#endif
#include <windows.h>
#include <tlhelp32.h>

namespace {

constexpr int kHidden = ninfer::ops::mxcpu::kExpertHidden;
constexpr int kInter  = ninfer::ops::mxcpu::kExpertInter;

constexpr std::size_t up_codes() { return static_cast<std::size_t>(kInter) * (kHidden / 2); }

constexpr std::size_t up_scales() { return static_cast<std::size_t>(kInter) * (kHidden / 32); }

constexpr std::size_t down_codes() { return static_cast<std::size_t>(kHidden) * (kInter / 2); }

constexpr std::size_t down_scales() { return static_cast<std::size_t>(kHidden) * (kInter / 32); }

constexpr std::size_t expert_bytes() {
    return (up_codes() + up_scales()) * 2 + down_codes() + down_scales();
}

struct StoredExpert {
    int node = 0;
    ninfer::ops::mxcpu::ExpertWeights weights;
};

// The hybrid's cold layout: rows [0, rows/2) of each matrix in `low` (node 0), the rest in
// `high` (node 1), each half codes then scales.
ninfer::ops::mxcpu::ExpertWeights split_expert(const ninfer::ops::mxcpu::ExpertWeights& whole,
                                               std::uint8_t* low, std::uint8_t* high) {
    struct Part {
        const std::uint8_t* codes;
        const std::uint8_t* scales;
        int rows;
        int cols;
    };
    const Part parts[3] = {{whole.w1_codes, whole.w1_scales, kInter, kHidden},
                           {whole.w3_codes, whole.w3_scales, kInter, kHidden},
                           {whole.w2_codes, whole.w2_scales, kHidden, kInter}};
    const std::uint8_t* lo[3][2] = {};
    const std::uint8_t* hi[3][2] = {};
    for (int index = 0; index < 3; ++index) {
        const Part& part         = parts[index];
        const std::size_t rc     = static_cast<std::size_t>(part.cols) / 2;
        const std::size_t rs     = static_cast<std::size_t>(part.cols) / 32;
        const std::size_t top    = static_cast<std::size_t>(part.rows) / 2;
        const std::size_t bottom = static_cast<std::size_t>(part.rows) - top;
        lo[index][0]             = low;
        std::memcpy(low, part.codes, top * rc);
        lo[index][1] = low + top * rc;
        std::memcpy(low + top * rc, part.scales, top * rs);
        low += top * (rc + rs);
        hi[index][0] = high;
        std::memcpy(high, part.codes + top * rc, bottom * rc);
        hi[index][1] = high + bottom * rc;
        std::memcpy(high + bottom * rc, part.scales + top * rs, bottom * rs);
        high += bottom * (rc + rs);
    }
    ninfer::ops::mxcpu::ExpertWeights split;
    split.w1_codes     = lo[0][0];
    split.w1_scales    = lo[0][1];
    split.w3_codes     = lo[1][0];
    split.w3_scales    = lo[1][1];
    split.w2_codes     = lo[2][0];
    split.w2_scales    = lo[2][1];
    split.w1_codes_hi  = hi[0][0];
    split.w1_scales_hi = hi[0][1];
    split.w3_codes_hi  = hi[1][0];
    split.w3_scales_hi = hi[1][1];
    split.w2_codes_hi  = hi[2][0];
    split.w2_scales_hi = hi[2][1];
    return split;
}

ninfer::ops::mxcpu::ExpertWeights bind_expert(std::uint8_t* base) {
    ninfer::ops::mxcpu::ExpertWeights weights;
    weights.w1_codes  = base;
    weights.w1_scales = base + up_codes();
    base += up_codes() + up_scales();
    weights.w3_codes  = base;
    weights.w3_scales = base + up_codes();
    base += up_codes() + up_scales();
    weights.w2_codes  = base;
    weights.w2_scales = base + down_codes();
    return weights;
}

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

double median(std::vector<double> values) {
    if (values.empty()) { return 0; }
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

struct RunResult {
    double seconds        = 0;
    double layer_ms       = 0;
    double gigabytes      = 0;
    double bandwidth      = 0;
    std::uint64_t wake_ns = 0;
};

void run_pass(ninfer::ops::mxcpu::ExpertCpuPool& pool,
              const std::vector<std::vector<ninfer::ops::mxcpu::ExpertJob>>& layers,
              const std::uint16_t* x, int tokens, float* y) {
    for (const auto& layer : layers) {
        pool.submit(layer.data(), static_cast<int>(layer.size()), x, tokens, y);
        pool.wait();
    }
}

RunResult time_layers(ninfer::ops::mxcpu::ExpertCpuPool& pool,
                      const std::vector<std::vector<ninfer::ops::mxcpu::ExpertJob>>& layers,
                      const std::uint16_t* x, int tokens, float* y, double bytes) {
    constexpr int kWarmup = 8;
    constexpr int kIters  = 20;
    for (int pass = 0; pass < kWarmup; ++pass) { run_pass(pool, layers, x, tokens, y); }
    std::vector<double> samples;
    std::vector<std::uint64_t> wakes;
    samples.reserve(kIters);
    for (int pass = 0; pass < kIters; ++pass) {
        const auto start = std::chrono::steady_clock::now();
        run_pass(pool, layers, x, tokens, y);
        samples.push_back(seconds_since(start));
        wakes.push_back(pool.last_wakeup_ns());
    }
    RunResult result;
    result.seconds = median(samples);
    result.layer_ms =
        layers.empty() ? 0 : result.seconds / static_cast<double>(layers.size()) * 1e3;
    result.gigabytes = bytes / 1e9;
    result.bandwidth = result.seconds > 0 ? (bytes / 1e9) / result.seconds : 0;
    std::sort(wakes.begin(), wakes.end());
    result.wake_ns = wakes[wakes.size() / 2];
    return result;
}

// Same slots the pool pins. Each physical core demand-loads a private buffer. A hyperthread
// sibling, when present, prefetches that same stream instead of opening a second one: a second
// independent stream on this Xeon cuts the bus from ~280 GB/s to ~150.
double pure_read_gbs(int threads_per_node) {
    struct Worker {
        ninfer::CpuSlot slot;
        int node    = 0;
        int primary = -1;
    };

    std::vector<Worker> workers;
    const int nodes = std::max(ninfer::numa_node_count(), 1);
    for (int node = 0; node < nodes; ++node) {
        const int physical =
            static_cast<int>(ninfer::ops::mxcpu::node_worker_slots(node, 0).size());
        const int base = static_cast<int>(workers.size());
        int local      = 0;
        for (const ninfer::CpuSlot& slot :
             ninfer::ops::mxcpu::node_worker_slots(node, threads_per_node)) {
            Worker worker{slot, node, -1};
            if (local >= physical) { worker.primary = base + (local - physical); }
            workers.push_back(worker);
            ++local;
        }
    }
    constexpr std::size_t kBytes = 32ull << 20;
    std::vector<ninfer::NumaBuffer> buffers;
    int demand = 0;
    for (const Worker& worker : workers) {
        if (worker.primary >= 0) { continue; }
        buffers.emplace_back(kBytes, worker.node, true);
        std::memset(buffers.back().data(), 1, kBytes);
        ++demand;
    }
    std::vector<int> buffer_of(workers.size(), -1);
    int next_buffer = 0;
    for (std::size_t index = 0; index < workers.size(); ++index) {
        if (workers[index].primary < 0) { buffer_of[index] = next_buffer++; }
    }
    for (std::size_t index = 0; index < workers.size(); ++index) {
        if (workers[index].primary >= 0) {
            buffer_of[index] = buffer_of[static_cast<std::size_t>(workers[index].primary)];
        }
    }
    auto once = [&](int passes) {
        std::atomic<int> ready{0};
        std::atomic<int> go{0};
        std::vector<std::uint64_t> sinks(workers.size());
        std::vector<std::thread> threads;
        for (std::size_t index = 0; index < workers.size(); ++index) {
            threads.emplace_back([&, index] {
                ninfer::pin_current_thread(workers[index].slot);
                ready.fetch_add(1, std::memory_order_release);
                while (go.load(std::memory_order_acquire) == 0) { _mm_pause(); }
                const auto* pointer = reinterpret_cast<const char*>(
                    buffers[static_cast<std::size_t>(buffer_of[index])].data());
                const std::size_t lines = kBytes / 64;
                if (workers[index].primary >= 0) {
                    for (int pass = 0; pass < passes; ++pass) {
                        for (std::size_t line = 0; line < lines; line += 4) {
                            _mm_prefetch(pointer + (line + 32) * 64, _MM_HINT_T1);
                        }
                    }
                    return;
                }
                const auto* vector = reinterpret_cast<const __m512i*>(pointer);
                __m512i acc        = _mm512_setzero_si512();
                for (int pass = 0; pass < passes; ++pass) {
                    for (std::size_t line = 0; line < lines; line += 4) {
                        acc = _mm512_xor_si512(acc, _mm512_load_si512(vector + line));
                        acc = _mm512_xor_si512(acc, _mm512_load_si512(vector + line + 1));
                        acc = _mm512_xor_si512(acc, _mm512_load_si512(vector + line + 2));
                        acc = _mm512_xor_si512(acc, _mm512_load_si512(vector + line + 3));
                    }
                }
                sinks[index] =
                    static_cast<std::uint64_t>(_mm_cvtsi128_si64(_mm512_castsi512_si128(acc)));
            });
        }
        while (ready.load(std::memory_order_acquire) < static_cast<int>(workers.size())) {
            _mm_pause();
        }
        const auto start = std::chrono::steady_clock::now();
        go.store(1, std::memory_order_release);
        for (std::thread& thread : threads) { thread.join(); }
        const double seconds = seconds_since(start);
        std::uint64_t sink   = 0;
        for (std::uint64_t value : sinks) { sink += value; }
        if (sink == 1 && seconds < 0) { std::printf("sink\n"); }
        const double total = static_cast<double>(kBytes) * static_cast<double>(demand) * passes;
        return seconds > 0 ? (total / 1e9) / seconds : 0;
    };
    once(1);
    std::vector<double> samples;
    for (int sample = 0; sample < 8; ++sample) { samples.push_back(once(2)); }
    return median(samples);
}

void report_cycles(const std::uint8_t* act, const std::uint8_t* act_scales,
                   const std::uint8_t* codes, const std::uint8_t* scales,
                   const std::uint8_t* packed, int packed_rows) {
    constexpr int kRows   = 256;
    constexpr int kK      = kHidden;
    constexpr int kBlocks = kK / 32;
    constexpr int kReps   = 30;
    auto reps             = [&](auto&& call) {
        unsigned aux = 0;
        _mm_lfence();
        const std::uint64_t start = __rdtscp(&aux);
        for (int rep = 0; rep < kReps; ++rep) { call(); }
        _mm_lfence();
        const std::uint64_t stop = __rdtscp(&aux);
        return static_cast<double>(stop - start) / (static_cast<double>(kReps) * kRows * kBlocks);
    };
    std::vector<float> y(kRows, 0.f);
    for (int warm = 0; warm < 4; ++warm) {
        ninfer::ops::mxcpu::detail::gemm_avx512(act, act_scales, codes, scales, 1, kK, 0, kRows,
                                                y.data(), kRows);
    }
    const double fp32 = reps([&] {
        ninfer::ops::mxcpu::detail::gemm_avx512(act, act_scales, codes, scales, 1, kK, 0, kRows,
                                                y.data(), kRows);
    });
    ninfer::ops::mxcpu::detail::set_repacked_bf16(false);
    const double packed_f32 = reps([&] {
        ninfer::ops::mxcpu::detail::gemm_repacked(act, act_scales, packed, 1, kK, packed_rows, 0,
                                                  kRows, y.data(), kRows);
    });
    ninfer::ops::mxcpu::detail::set_repacked_bf16(true);
    const double packed_bf16 = reps([&] {
        ninfer::ops::mxcpu::detail::gemm_repacked(act, act_scales, packed, 1, kK, packed_rows, 0,
                                                  kRows, y.data(), kRows);
    });
    ninfer::ops::mxcpu::detail::set_repacked_bf16(false);
    std::printf("cycles per 32 weights   fp32 lane %.2f   packed fp32 %.2f   packed bf16 %.2f   "
                "(%d rows, K=%d, includes prep)\n",
                fp32, packed_f32, packed_bf16, kRows, kK);
    if (y[0] == 1.0e30f) { std::printf("sink\n"); }
}

void report(const char* label, const RunResult& result) {
    std::printf("%-28s %7.1f GB/s   layer %7.3f ms   read %5.2f GB   wakeup %llu ns  (median 20)\n",
                label, result.bandwidth, result.layer_ms, result.gigabytes,
                static_cast<unsigned long long>(result.wake_ns));
    std::fflush(stdout);
}

} // namespace

bool g_large_pages = true;

bool converter_running() {
    FILE* pipe = _popen(
        "powershell -NoProfile -Command \"@(Get-CimInstance Win32_Process -Filter \\\"Name = "
        "'python.exe'\\\" | Where-Object { $_.CommandLine -match 'tools.convert' }).Count\"",
        "r");
    if (pipe == nullptr) { return false; }
    char buffer[64]  = {};
    const char* line = std::fgets(buffer, sizeof(buffer), pipe);
    _pclose(pipe);
    return line != nullptr && std::atoi(line) > 0;
}

std::string quiet_snapshot() {
    const HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snap == INVALID_HANDLE_VALUE) { return "snapshot-failed"; }
    PROCESSENTRY32W entry{};
    entry.dwSize = sizeof(entry);
    std::string found;
    const wchar_t* banned[] = {L"cl.exe",    L"nvcc.exe",  L"cicc.exe",
                               L"ptxas.exe", L"ninja.exe", L"link.exe"};
    if (Process32FirstW(snap, &entry) != 0) {
        do {
            for (const wchar_t* name : banned) {
                if (_wcsicmp(entry.szExeFile, name) != 0) { continue; }
                if (!found.empty()) { found += ','; }
                char narrow[32] = {};
                WideCharToMultiByte(CP_UTF8, 0, name, -1, narrow, sizeof(narrow), nullptr, nullptr);
                found += narrow;
            }
        } while (Process32NextW(snap, &entry) != 0);
    }
    CloseHandle(snap);
    return found.empty() ? std::string("none") : found;
}

std::string wait_until_quiet() {
    for (int attempt = 0; attempt < 60; ++attempt) {
        const std::string status = quiet_snapshot();
        if (status == "none") { return "quiet: none"; }
        std::printf("quiet check: %s (waiting %ds)\n", status.c_str(), attempt * 10);
        std::fflush(stdout);
        if (attempt + 1 == 60) { return "quiet: STILL BUSY " + status; }
        std::this_thread::sleep_for(std::chrono::seconds(10));
    }
    return "quiet: STILL BUSY";
}

void enable_lock_privilege(bool& present, bool& enabled) {
    present      = false;
    enabled      = false;
    HANDLE token = nullptr;
    if (OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &token) == 0) {
        return;
    }
    LUID luid{};
    if (LookupPrivilegeValueA(nullptr, "SeLockMemoryPrivilege", &luid) == 0) {
        CloseHandle(token);
        return;
    }
    TOKEN_PRIVILEGES privileges{};
    privileges.PrivilegeCount           = 1;
    privileges.Privileges[0].Luid       = luid;
    privileges.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
    AdjustTokenPrivileges(token, FALSE, &privileges, 0, nullptr, nullptr);
    present = GetLastError() != ERROR_NOT_ALL_ASSIGNED;
    PRIVILEGE_SET set{};
    set.PrivilegeCount          = 1;
    set.Control                 = PRIVILEGE_SET_ALL_NECESSARY;
    set.Privilege[0].Luid       = luid;
    set.Privilege[0].Attributes = SE_PRIVILEGE_ENABLED;
    BOOL held                   = FALSE;
    PrivilegeCheck(token, &set, &held);
    enabled = held == TRUE;
    CloseHandle(token);
}

bool region_is_large(const void* pointer, std::size_t bytes, std::size_t& region) {
    MEMORY_BASIC_INFORMATION info{};
    region = 0;
    if (pointer == nullptr || VirtualQuery(pointer, &info, sizeof(info)) == 0) { return false; }
    region                 = info.RegionSize;
    const std::size_t page = GetLargePageMinimum();
    return page != 0 && info.RegionSize > bytes && info.RegionSize % page == 0;
}

struct ReadSlice {
    const std::uint8_t* data = nullptr;
    std::size_t bytes        = 0;
    ninfer::CpuSlot slot{};
};

struct GemmWork {
    ninfer::CpuSlot slot{};
    const std::uint8_t* const* mats = nullptr;
    int mat_count                   = 0;
    int matrix_rows                 = 0;
    int down_rows                   = 0;
    int n0 = 0, n1 = 0, d0 = 0, d1 = 0;
};

void split_span(int worker, int workers, int total, int align, int& begin, int& end) {
    if (workers <= 0 || worker < 0 || worker >= workers || total <= 0) {
        begin = 0;
        end   = 0;
        return;
    }
    const int units = total / align;
    const int base  = units / workers;
    const int extra = units % workers;
    const int mine  = base + (worker < extra ? 1 : 0);
    const int start =
        worker < extra ? worker * (base + 1) : extra * (base + 1) + (worker - extra) * base;
    begin = start * align;
    end   = begin + mine * align;
    if (begin > total) { begin = total; }
    if (end > total) { end = total; }
}

std::vector<ReadSlice> split_read(const std::uint8_t* data, std::size_t bytes,
                                  const std::vector<ninfer::CpuSlot>& slots) {
    std::vector<ReadSlice> slices;
    if (data == nullptr || slots.empty() || bytes < 256) { return slices; }
    const std::size_t lines = bytes / 64;
    const std::size_t each  = (lines / slots.size()) & ~std::size_t{3};
    std::size_t cursor      = 0;
    for (std::size_t index = 0; index < slots.size(); ++index) {
        std::size_t count = (index + 1 == slots.size()) ? lines - cursor : each;
        count &= ~std::size_t{3};
        if (count == 0) { continue; }
        ReadSlice slice;
        slice.data  = data + cursor * 64;
        slice.bytes = count * 64;
        slice.slot  = slots[index];
        slices.push_back(slice);
        cursor += count;
    }
    return slices;
}

double read_slices(const std::vector<ReadSlice>& slices, int passes) {
    if (slices.empty() || passes <= 0) { return 0; }
    std::atomic<int> ready{0};
    std::atomic<int> go{0};
    std::vector<std::uint64_t> sinks(slices.size(), 0);
    std::vector<std::thread> threads;
    for (std::size_t index = 0; index < slices.size(); ++index) {
        threads.emplace_back([&, index] {
            ninfer::pin_current_thread(slices[index].slot);
            ready.fetch_add(1, std::memory_order_release);
            while (go.load(std::memory_order_acquire) == 0) { _mm_pause(); }
            const auto* vector      = reinterpret_cast<const __m512i*>(slices[index].data);
            const std::size_t lines = slices[index].bytes / 64;
            __m512i acc             = _mm512_setzero_si512();
            for (int pass = 0; pass < passes; ++pass) {
                for (std::size_t line = 0; line + 3 < lines; line += 4) {
                    acc = _mm512_xor_si512(acc, _mm512_load_si512(vector + line));
                    acc = _mm512_xor_si512(acc, _mm512_load_si512(vector + line + 1));
                    acc = _mm512_xor_si512(acc, _mm512_load_si512(vector + line + 2));
                    acc = _mm512_xor_si512(acc, _mm512_load_si512(vector + line + 3));
                }
            }
            sinks[index] =
                static_cast<std::uint64_t>(_mm_cvtsi128_si64(_mm512_castsi512_si128(acc)));
        });
    }
    while (ready.load(std::memory_order_acquire) < static_cast<int>(slices.size())) { _mm_pause(); }
    const auto start = std::chrono::steady_clock::now();
    go.store(1, std::memory_order_release);
    for (std::thread& thread : threads) { thread.join(); }
    const double seconds = seconds_since(start);
    std::uint64_t sink   = 0;
    for (std::uint64_t value : sinks) { sink += value; }
    if (sink == 1 && seconds < 0) { std::printf("sink\n"); }
    double bytes = 0;
    for (const ReadSlice& slice : slices) { bytes += static_cast<double>(slice.bytes); }
    bytes *= static_cast<double>(passes);
    return seconds > 0 ? (bytes / 1e9) / seconds : 0;
}

double kernel_direct(const std::vector<GemmWork>& work, const std::uint8_t* act,
                     const std::uint8_t* act_scales, const std::uint8_t* hidden,
                     const std::uint8_t* hidden_scales, double bytes) {
    if (work.empty()) { return 0; }
    std::atomic<int> ready{0};
    std::atomic<int> go{0};
    std::vector<float> sinks(work.size(), 0.f);
    std::vector<std::thread> threads;
    for (std::size_t index = 0; index < work.size(); ++index) {
        threads.emplace_back([&, index] {
            const GemmWork& item = work[index];
            ninfer::pin_current_thread(item.slot);
            const int up_count   = item.n1 - item.n0;
            const int down_count = item.d1 - item.d0;
            std::vector<float> y(static_cast<std::size_t>(up_count > 0 ? up_count : 1), 0.f);
            std::vector<float> y2(static_cast<std::size_t>(down_count > 0 ? down_count : 1), 0.f);
            ready.fetch_add(1, std::memory_order_release);
            while (go.load(std::memory_order_acquire) == 0) { _mm_pause(); }
            for (int mat = 0; mat < item.mat_count; ++mat) {
                const std::uint8_t* base = item.mats[mat];
                const std::size_t up =
                    ninfer::ops::mxcpu::detail::repacked_matrix_bytes(item.matrix_rows, kHidden);
                if (up_count > 0) {
                    ninfer::ops::mxcpu::detail::gemm_repacked(act, act_scales, base, 1, kHidden,
                                                              item.matrix_rows, item.n0, item.n1,
                                                              y.data(), up_count);
                    ninfer::ops::mxcpu::detail::gemm_repacked(act, act_scales, base + up, 1,
                                                              kHidden, item.matrix_rows, item.n0,
                                                              item.n1, y.data(), up_count);
                }
                if (down_count > 0) {
                    ninfer::ops::mxcpu::detail::gemm_repacked(hidden, hidden_scales, base + up * 2,
                                                              1, kInter, item.down_rows, item.d0,
                                                              item.d1, y2.data(), down_count);
                }
            }
            sinks[index] = y[0] + y2[0];
        });
    }
    while (ready.load(std::memory_order_acquire) < static_cast<int>(work.size())) { _mm_pause(); }
    const auto start = std::chrono::steady_clock::now();
    go.store(1, std::memory_order_release);
    for (std::thread& thread : threads) { thread.join(); }
    const double seconds = seconds_since(start);
    float sink           = 0.f;
    for (float value : sinks) { sink += value; }
    if (sink == 1.0e30f && seconds < 0) { std::printf("sink\n"); }
    return seconds > 0 ? (bytes / 1e9) / seconds : 0;
}

double median_gbs(const std::vector<double>& samples) { return median(samples); }

void print_samples(const char* label, ninfer::ops::mxcpu::ExpertCpuPool& pool) {
    ninfer::ops::mxcpu::WorkerSample samples[128];
    const int count = pool.copy_worker_samples(samples, 128);
    std::printf("  %s workers %d\n", label, count);
    for (int node = 0; node < 2; ++node) {
        std::vector<std::uint64_t> busy;
        std::vector<std::uint64_t> barrier;
        int up = 0, down = 0, threads = 0;
        for (int index = 0; index < count; ++index) {
            if (samples[index].node != node) { continue; }
            ++threads;
            busy.push_back(samples[index].busy_tsc);
            barrier.push_back(samples[index].barrier_tsc);
            up += samples[index].up_groups;
            down += samples[index].down_groups;
        }
        if (threads == 0) { continue; }
        std::sort(busy.begin(), busy.end());
        std::sort(barrier.begin(), barrier.end());
        int up_min = samples[0].up_groups, up_max = 0, down_min = samples[0].down_groups,
            down_max = 0;
        bool seeded  = false;
        for (int index = 0; index < count; ++index) {
            if (samples[index].node != node) { continue; }
            if (!seeded) {
                up_min = up_max = samples[index].up_groups;
                down_min = down_max = samples[index].down_groups;
                seeded              = true;
            }
            up_min   = std::min(up_min, samples[index].up_groups);
            up_max   = std::max(up_max, samples[index].up_groups);
            down_min = std::min(down_min, samples[index].down_groups);
            down_max = std::max(down_max, samples[index].down_groups);
        }
        std::printf("  node %d  threads %d  up %d..%d (sum %d)  down %d..%d (sum %d)\n", node,
                    threads, up_min, up_max, up, down_min, down_max, down);
        std::printf(
            "    busy_tsc min %llu med %llu max %llu   barrier_tsc min %llu med %llu max %llu\n",
            static_cast<unsigned long long>(busy.front()),
            static_cast<unsigned long long>(busy[busy.size() / 2]),
            static_cast<unsigned long long>(busy.back()),
            static_cast<unsigned long long>(barrier.front()),
            static_cast<unsigned long long>(barrier[barrier.size() / 2]),
            static_cast<unsigned long long>(barrier.back()));
    }
}

void run_scale(const std::string& quiet, bool privilege_on) {
    constexpr int kExperts      = 24;
    const std::size_t raw_bytes = expert_bytes() * static_cast<std::size_t>(kExperts);
    const std::size_t full_bytes =
        ninfer::ops::mxcpu::repacked_expert_bytes() * static_cast<std::size_t>(kExperts);
    const std::size_t half_bytes =
        ninfer::ops::mxcpu::repacked_expert_half_bytes() * static_cast<std::size_t>(kExperts);
    ninfer::NumaBuffer raw(raw_bytes, 0, g_large_pages);
    ninfer::NumaBuffer full(full_bytes, 0, g_large_pages);
    ninfer::NumaBuffer low(half_bytes, 0, g_large_pages);
    ninfer::NumaBuffer high(half_bytes, 1, g_large_pages);
    std::memset(raw.data(), 0x3c, raw.size());
    auto* raw_bytes_ptr = reinterpret_cast<std::uint8_t*>(raw.data());
    for (std::size_t offset = 0; offset < raw.size(); offset += 4096) {
        raw_bytes_ptr[offset] = static_cast<std::uint8_t>(120 + (offset / 4096) % 8);
    }
    std::vector<ninfer::ops::mxcpu::ExpertWeights> full_w(static_cast<std::size_t>(kExperts));
    std::vector<ninfer::ops::mxcpu::ExpertWeights> half_w(static_cast<std::size_t>(kExperts));
    std::vector<const std::uint8_t*> full_mats(static_cast<std::size_t>(kExperts));
    std::vector<const std::uint8_t*> low_mats(static_cast<std::size_t>(kExperts));
    std::vector<const std::uint8_t*> high_mats(static_cast<std::size_t>(kExperts));
    for (int index = 0; index < kExperts; ++index) {
        auto* base = reinterpret_cast<std::uint8_t*>(raw.data()) +
                     static_cast<std::size_t>(index) * expert_bytes();
        full_w[static_cast<std::size_t>(index)] = bind_expert(base);
        auto* dst                               = reinterpret_cast<std::uint8_t*>(full.data()) +
                    static_cast<std::size_t>(index) * ninfer::ops::mxcpu::repacked_expert_bytes();
        ninfer::ops::mxcpu::repack_expert_for_cpu(full_w[static_cast<std::size_t>(index)], dst);
        full_w[static_cast<std::size_t>(index)].cpu_packed = dst;
        full_mats[static_cast<std::size_t>(index)]         = dst;
        auto* dst0 =
            reinterpret_cast<std::uint8_t*>(low.data()) +
            static_cast<std::size_t>(index) * ninfer::ops::mxcpu::repacked_expert_half_bytes();
        auto* dst1 =
            reinterpret_cast<std::uint8_t*>(high.data()) +
            static_cast<std::size_t>(index) * ninfer::ops::mxcpu::repacked_expert_half_bytes();
        ninfer::ops::mxcpu::repack_expert_for_cpu(full_w[static_cast<std::size_t>(index)], dst0,
                                                  dst1);
        half_w[static_cast<std::size_t>(index)] = full_w[static_cast<std::size_t>(index)];
        half_w[static_cast<std::size_t>(index)].cpu_packed    = dst0;
        half_w[static_cast<std::size_t>(index)].cpu_packed_hi = dst1;
        low_mats[static_cast<std::size_t>(index)]             = dst0;
        high_mats[static_cast<std::size_t>(index)]            = dst1;
    }
    std::size_t region = 0;
    const bool large   = region_is_large(full.data(), full.size(), region);
    std::printf("SeLockMemoryPrivilege enabled=%d  scale slabs %s  region %llu bytes  (%s)\n",
                privilege_on ? 1 : 0, large ? "large pages" : "4 KB FALLBACK",
                static_cast<unsigned long long>(region), quiet.c_str());
    if (!large && g_large_pages) {
        std::printf(
            "LARGE PAGE FALLBACK: lock-pages privilege is not held, expert slabs are 4 KB\n");
    }
    std::fflush(stdout);

    std::vector<std::uint16_t> x_row(kHidden, 0x3f80);
    std::vector<std::uint8_t> act(kHidden);
    std::vector<std::uint8_t> act_scales(kHidden / 32);
    ninfer::ops::mxcpu::act_quant_e4m3(x_row.data(), kHidden, act.data(), act_scales.data());
    std::vector<std::uint8_t> hidden(kInter, 0x3c);
    std::vector<std::uint8_t> hidden_scales(kInter / 32, 120);
    const double traffic = static_cast<double>(kExperts) *
                           static_cast<double>(ninfer::ops::mxcpu::repacked_expert_bytes());
    int token_id = 0;
    float route  = 1.f;
    std::vector<float> y(kHidden, 0.f);
    ninfer::ops::mxcpu::set_kernel_tier_ceiling(ninfer::CpuKernelTier::Avx512);
    std::printf("scale curve  24 experts (%.2f GB)  pure read vs M=1 kernel vs pool  (%s)\n",
                traffic / 1e9, quiet.c_str());
    std::printf("threads  read GB/s  /core   kernel GB/s  /core   frac   pool GB/s  /core\n");
    const int plan[][2] = {{1, 1}, {2, 1}, {4, 1}, {8, 1}, {16, 1}, {32, 1}, {64, 2}};
    for (const auto& point : plan) {
        const int threads = point[0];
        const int nodes   = point[1];
        if (nodes > std::max(ninfer::numa_node_count(), 1)) { continue; }
        const bool striped = nodes == 2;
        const int per_node = striped ? threads / nodes : threads;
        std::vector<ReadSlice> slices;
        std::vector<GemmWork> work;
        auto add_side = [&](const std::uint8_t* data, std::size_t bytes,
                            const std::vector<const std::uint8_t*>& mats, int node, int matrix_rows,
                            int down_rows) {
            const std::vector<ninfer::CpuSlot> slots =
                ninfer::ops::mxcpu::node_worker_slots(node, per_node);
            const std::vector<ReadSlice> part = split_read(data, bytes, slots);
            slices.insert(slices.end(), part.begin(), part.end());
            for (int worker = 0; worker < static_cast<int>(slots.size()); ++worker) {
                GemmWork item;
                item.slot        = slots[static_cast<std::size_t>(worker)];
                item.mats        = mats.data();
                item.mat_count   = static_cast<int>(mats.size());
                item.matrix_rows = matrix_rows;
                item.down_rows   = down_rows;
                split_span(worker, static_cast<int>(slots.size()), matrix_rows, 32, item.n0,
                           item.n1);
                split_span(worker, static_cast<int>(slots.size()), down_rows, 16, item.d0, item.d1);
                work.push_back(item);
            }
        };
        if (!striped) {
            add_side(reinterpret_cast<std::uint8_t*>(full.data()), full.size(), full_mats, 0,
                     kInter, kHidden);
        } else {
            add_side(reinterpret_cast<std::uint8_t*>(low.data()), low.size(), low_mats, 0,
                     kInter / 2, kHidden / 2);
            add_side(reinterpret_cast<std::uint8_t*>(high.data()), high.size(), high_mats, 1,
                     kInter / 2, kHidden / 2);
        }
        read_slices(slices, 1);
        std::vector<double> reads;
        for (int sample = 0; sample < 5; ++sample) { reads.push_back(read_slices(slices, 1)); }
        kernel_direct(work, act.data(), act_scales.data(), hidden.data(), hidden_scales.data(),
                      traffic);
        std::vector<double> kernels;
        for (int sample = 0; sample < 5; ++sample) {
            kernels.push_back(kernel_direct(work, act.data(), act_scales.data(), hidden.data(),
                                            hidden_scales.data(), traffic));
        }
        std::vector<ninfer::ops::mxcpu::ExpertJob> jobs(static_cast<std::size_t>(kExperts));
        const auto& weights = striped ? half_w : full_w;
        for (int index = 0; index < kExperts; ++index) {
            jobs[static_cast<std::size_t>(index)].weights =
                weights[static_cast<std::size_t>(index)];
            jobs[static_cast<std::size_t>(index)].tokens       = &token_id;
            jobs[static_cast<std::size_t>(index)].route_weight = &route;
            jobs[static_cast<std::size_t>(index)].m            = 1;
        }
        ninfer::ops::mxcpu::ExpertPoolConfig config;
        config.threads_per_node = per_node;
        config.nodes            = nodes;
        ninfer::ops::mxcpu::ExpertCpuPool pool(config);
        auto pool_once = [&] {
            pool.submit(jobs.data(), kExperts, x_row.data(), 1, y.data());
            pool.wait();
        };
        pool_once();
        std::vector<double> pools;
        for (int sample = 0; sample < 5; ++sample) {
            const auto start = std::chrono::steady_clock::now();
            pool_once();
            const double seconds = seconds_since(start);
            pools.push_back(seconds > 0 ? (traffic / 1e9) / seconds : 0);
        }
        const double read_gbs   = median_gbs(reads);
        const double kernel_gbs = median_gbs(kernels);
        const double pool_gbs   = median_gbs(pools);
        const double frac       = read_gbs > 0 ? kernel_gbs / read_gbs : 0;
        std::printf("%7d  %8.1f  %6.2f  %11.1f  %6.2f  %5.0f%%  %9.1f  %6.2f\n", threads, read_gbs,
                    threads > 0 ? read_gbs / threads : 0, kernel_gbs,
                    threads > 0 ? kernel_gbs / threads : 0, frac * 100.0, pool_gbs,
                    threads > 0 ? pool_gbs / threads : 0);
        std::fflush(stdout);
        if (threads == 32 || threads == 64) {
            std::vector<ninfer::ops::mxcpu::ExpertJob> layer(jobs.begin(),
                                                             jobs.begin() + std::min(6, kExperts));
            pool.submit(layer.data(), static_cast<int>(layer.size()), x_row.data(), 1, y.data());
            pool.wait();
            print_samples(threads == 32 ? "one layer, 32 threads, 6 experts"
                                        : "one layer, 64 threads, 6 experts",
                          pool);
        }
    }
    std::printf("scale curve done  (%s)\n", quiet.c_str());
    std::fflush(stdout);
}

int main(int argc, char** argv) {
    bool quick        = false;
    bool prefill_only = false;
    int prefill_threads = 0;
    for (int index = 1; index < argc; ++index) {
        if (std::strcmp(argv[index], "--quick") == 0) { quick = true; }
        if (std::strcmp(argv[index], "--prefill-only") == 0) { prefill_only = true; }
        if (std::strncmp(argv[index], "--threads=", 10) == 0) { prefill_threads = std::atoi(argv[index] + 10); }
        if (std::strcmp(argv[index], "--pages=4k") == 0) { g_large_pages = false; }
        if (std::strcmp(argv[index], "--pages=2m") == 0) { g_large_pages = true; }
    }
    const std::string quiet = wait_until_quiet();
    bool privilege_present  = false;
    bool privilege_enabled  = false;
    enable_lock_privilege(privilege_present, privilege_enabled);
    const bool converting = converter_running();
    std::printf("quiet check: %s\n", quiet.c_str());
    std::printf("converter: %s  (Get-CimInstance Win32_Process python tools.convert)\n",
                converting ? "RUNNING, numbers below are preliminary" : "idle");
    std::printf("SeLockMemoryPrivilege present=%d enabled=%d  pages requested: %s\n",
                privilege_present ? 1 : 0, privilege_enabled ? 1 : 0,
                g_large_pages ? "2MB" : "4KB");
    std::fflush(stdout);
    if (!quick && !prefill_only) { run_scale(quiet, privilege_enabled); }
    const int layers            = quick ? 2 : 40;
    const int experts_per_layer = quick ? 4 : 32;
    const int active            = 6;
    const int node_count        = std::max(ninfer::numa_node_count(), 1);
    const std::size_t bytes     = expert_bytes();
    const int total_experts     = layers * experts_per_layer;
    std::printf("tier %s  nodes %d  expert %.2f MB  storing %d experts (%.2f GB)%s\n",
                ninfer::cpu_kernel_tier_name(ninfer::best_cpu_kernel_tier()), node_count,
                bytes / 1e6, total_experts, static_cast<double>(total_experts) * bytes / 1e9,
                quick ? "  [quick]" : "");

    std::vector<int> count(static_cast<std::size_t>(node_count), 0);
    for (int index = 0; index < total_experts; ++index) {
        ++count[static_cast<std::size_t>(index % node_count)];
    }
    std::vector<ninfer::NumaBuffer> arena;
    std::vector<std::size_t> cursor(static_cast<std::size_t>(node_count), 0);
    try {
        for (int node = 0; node < node_count; ++node) {
            arena.emplace_back(bytes *
                                   static_cast<std::size_t>(count[static_cast<std::size_t>(node)]),
                               node, g_large_pages);
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "allocation failed: %s\n", error.what());
        return 1;
    }

    std::vector<StoredExpert> stored(static_cast<std::size_t>(total_experts));
    for (int index = 0; index < total_experts; ++index) {
        const int node = index % node_count;
        std::uint8_t* base =
            reinterpret_cast<std::uint8_t*>(arena[static_cast<std::size_t>(node)].data()) +
            cursor[static_cast<std::size_t>(node)];
        cursor[static_cast<std::size_t>(node)] += bytes;
        stored[static_cast<std::size_t>(index)] = StoredExpert{node, bind_expert(base)};
    }
    const auto filled = std::chrono::steady_clock::now();
    std::vector<std::thread> fillers;
    for (int node = 0; node < node_count; ++node) {
        fillers.emplace_back([&, node] {
            std::memset(arena[static_cast<std::size_t>(node)].data(), 0x3c,
                        arena[static_cast<std::size_t>(node)].size());
            auto* scales_fill =
                reinterpret_cast<std::uint8_t*>(arena[static_cast<std::size_t>(node)].data());
            for (std::size_t offset = 0; offset < arena[static_cast<std::size_t>(node)].size();
                 offset += 4096) {
                scales_fill[offset] = static_cast<std::uint8_t>(120 + (offset / 4096) % 8);
            }
        });
    }
    for (std::thread& filler : fillers) { filler.join(); }
    std::printf("filled in %.2f s\n", seconds_since(filled));
    std::fflush(stdout);

    const std::size_t half_bytes = ninfer::ops::mxcpu::repacked_expert_half_bytes();
    std::vector<ninfer::NumaBuffer> packed_arena;
    if (node_count < 2) {
        std::fprintf(stderr, "stripe needs two NUMA nodes\n");
        return 1;
    }
    packed_arena.emplace_back(half_bytes * static_cast<std::size_t>(total_experts), 0,
                              g_large_pages);
    packed_arena.emplace_back(half_bytes * static_cast<std::size_t>(total_experts), 1,
                              g_large_pages);
    std::size_t packed_region = 0;
    const bool packed_large =
        region_is_large(packed_arena[0].data(), packed_arena[0].size(), packed_region);
    std::printf("expert slabs %s  region %llu  (%s)\n",
                packed_large ? "large pages" : "4 KB FALLBACK",
                static_cast<unsigned long long>(packed_region), quiet.c_str());
    if (!packed_large && g_large_pages) {
        std::printf("LARGE PAGE FALLBACK: SeLockMemoryPrivilege is not held\n");
    }
    const auto repacked = std::chrono::steady_clock::now();
    for (int index = 0; index < total_experts; ++index) {
        std::uint8_t* dst0 = reinterpret_cast<std::uint8_t*>(packed_arena[0].data()) +
                             static_cast<std::size_t>(index) * half_bytes;
        std::uint8_t* dst1 = reinterpret_cast<std::uint8_t*>(packed_arena[1].data()) +
                             static_cast<std::size_t>(index) * half_bytes;
        ninfer::ops::mxcpu::repack_expert_for_cpu(stored[static_cast<std::size_t>(index)].weights,
                                                  dst0, dst1);
        stored[static_cast<std::size_t>(index)].weights.cpu_packed    = dst0;
        stored[static_cast<std::size_t>(index)].weights.cpu_packed_hi = dst1;
    }
    std::printf("repacked striped halves in %.2f s\n", seconds_since(repacked));
    std::fflush(stdout);

    std::vector<ninfer::NumaBuffer> split_arena;
    split_arena.emplace_back(bytes / 2 * static_cast<std::size_t>(total_experts), 0, g_large_pages);
    split_arena.emplace_back(bytes / 2 * static_cast<std::size_t>(total_experts), 1, g_large_pages);
    std::vector<std::pair<const std::uint8_t*, ninfer::ops::mxcpu::ExpertWeights>> split_of;
    split_of.reserve(static_cast<std::size_t>(total_experts));
    for (int index = 0; index < total_experts; ++index) {
        auto* dst0 = reinterpret_cast<std::uint8_t*>(split_arena[0].data()) +
                     static_cast<std::size_t>(index) * (bytes / 2);
        auto* dst1 = reinterpret_cast<std::uint8_t*>(split_arena[1].data()) +
                     static_cast<std::size_t>(index) * (bytes / 2);
        const auto& whole = stored[static_cast<std::size_t>(index)].weights;
        split_of.emplace_back(whole.w1_codes, split_expert(whole, dst0, dst1));
    }
    auto as_split = [&](ninfer::ops::mxcpu::ExpertJob& job) {
        for (const auto& [codes, split] : split_of) {
            if (codes == job.weights.w1_codes) {
                job.weights = split;
                return;
            }
        }
    };
    std::printf("split row halves across nodes\n");
    std::fflush(stdout);

    auto make_jobs = [&](int token_count, bool shared, bool distinct, bool single_node) {
        std::vector<std::vector<ninfer::ops::mxcpu::ExpertJob>> plan(
            static_cast<std::size_t>(layers));
        std::vector<std::vector<int>> token_buf(static_cast<std::size_t>(layers));
        std::vector<std::vector<float>> route_buf(static_cast<std::size_t>(layers));
        for (int layer = 0; layer < layers; ++layer) {
            std::vector<int> chosen;
            if (token_count == 1 || shared) {
                for (int slot = 0; slot < active; ++slot) {
                    int expert = (layer * 5 + slot * 3) % experts_per_layer;
                    if (single_node) {
                        int guard = 0;
                        while (stored[static_cast<std::size_t>(layer * experts_per_layer + expert)]
                                       .node != 0 &&
                               guard < experts_per_layer) {
                            expert = (expert + 1) % experts_per_layer;
                            ++guard;
                        }
                    }
                    chosen.push_back(expert);
                }
            } else if (distinct) {
                for (int token = 0; token < token_count; ++token) {
                    for (int slot = 0; slot < active; ++slot) {
                        chosen.push_back((token * active + slot) % experts_per_layer);
                    }
                }
            }
            std::sort(chosen.begin(), chosen.end());
            chosen.erase(std::unique(chosen.begin(), chosen.end()), chosen.end());
            auto& jobs   = plan[static_cast<std::size_t>(layer)];
            auto& tokens = token_buf[static_cast<std::size_t>(layer)];
            auto& routes = route_buf[static_cast<std::size_t>(layer)];
            for (int expert : chosen) {
                const int global = layer * experts_per_layer + expert;
                std::vector<int> rows;
                std::vector<float> weight;
                for (int token = 0; token < token_count; ++token) {
                    bool uses = false;
                    if (token_count == 1 || shared) {
                        uses = std::find(chosen.begin(), chosen.end(), expert) != chosen.end();
                    } else {
                        for (int slot = 0; slot < active; ++slot) {
                            if ((token * active + slot) % experts_per_layer == expert) {
                                uses = true;
                            }
                        }
                    }
                    if (!uses) { continue; }
                    rows.push_back(token);
                    weight.push_back(0.1f + 0.05f * token);
                }
                if (rows.empty()) { continue; }
                const std::size_t mark = tokens.size();
                tokens.insert(tokens.end(), rows.begin(), rows.end());
                routes.insert(routes.end(), weight.begin(), weight.end());
                ninfer::ops::mxcpu::ExpertJob job;
                job.weights      = stored[static_cast<std::size_t>(global)].weights;
                job.numa_node    = single_node ? 0 : stored[static_cast<std::size_t>(global)].node;
                job.m            = static_cast<int>(rows.size());
                job.tokens       = reinterpret_cast<const int*>(mark);
                job.route_weight = reinterpret_cast<const float*>(routes.size() - weight.size());
                jobs.push_back(job);
            }
        }
        return std::make_tuple(std::move(plan), std::move(token_buf), std::move(route_buf));
    };

    // Jobs keep pointers into the token buffers, so the buffers must outlive submit/wait.
    struct Plan {
        std::vector<std::vector<ninfer::ops::mxcpu::ExpertJob>> layers;
        std::vector<std::vector<int>> tokens;
        std::vector<std::vector<float>> routes;
        double bytes = 0;
    };

    auto bake = [&](int token_count, bool shared, bool distinct, bool single_node) {
        auto [plan, tokens, routes] = make_jobs(token_count, shared, distinct, single_node);
        double unique_bytes         = 0;
        for (int layer = 0; layer < layers; ++layer) {
            auto& jobs = plan[static_cast<std::size_t>(layer)];
            for (std::size_t job = 0; job < jobs.size(); ++job) {
                const auto mark       = reinterpret_cast<std::uintptr_t>(jobs[job].tokens);
                const auto route_mark = reinterpret_cast<std::uintptr_t>(jobs[job].route_weight);
                jobs[job].tokens      = tokens[static_cast<std::size_t>(layer)].data() + mark;
                jobs[job].route_weight =
                    routes[static_cast<std::size_t>(layer)].data() + route_mark;
            }
            unique_bytes += static_cast<double>(jobs.size()) * static_cast<double>(bytes);
        }
        return Plan{std::move(plan), std::move(tokens), std::move(routes), unique_bytes};
    };

    Plan m1       = bake(1, true, false, false);
    Plan shared   = bake(6, true, false, false);
    Plan distinct = bake(6, false, true, false);
    std::vector<std::uint16_t> x(static_cast<std::size_t>(6) * kHidden, 0x3f80);
    std::vector<float> y(static_cast<std::size_t>(6) * kHidden, 0.f);
    if (!stored.empty() && stored.front().weights.cpu_packed != nullptr) {
        std::vector<std::uint8_t> act(kHidden);
        std::vector<std::uint8_t> act_scales(kHidden / 32);
        ninfer::ops::mxcpu::act_quant_e4m3(x.data(), kHidden, act.data(), act_scales.data());
        const auto& first = stored.front().weights;
        report_cycles(act.data(), act_scales.data(), first.w1_codes, first.w1_scales,
                      first.cpu_packed, kInter / 2);
    }

    // Uniform: 285 experts x 64 rows. Skewed: 140 experts with 512/(1+i/4) rows (8.4k pairs), the
    // shape the hybrid prefill leaves on the CPU once the popular experts are hot.
    auto prefill_bench = [&](int threads_per_node) {
        if (quick || total_experts < 285) { return; }
        constexpr int kTokens = 4096;
        std::vector<std::uint16_t> px(static_cast<std::size_t>(kTokens) * kHidden, 0x3f80);
        std::vector<float> py(static_cast<std::size_t>(kTokens) * kHidden, 0.f);
        std::vector<int> tok;
        std::vector<float> route;
        auto build = [&](const std::vector<int>& rows) {
            std::vector<ninfer::ops::mxcpu::ExpertJob> jobs(rows.size());
            tok.clear();
            route.clear();
            for (std::size_t e = 0; e < rows.size(); ++e) {
                for (int row = 0; row < rows[e]; ++row) {
                    tok.push_back((static_cast<int>(e) * 17 + row) % kTokens);
                    route.push_back(1.f / 64.f);
                }
            }
            std::size_t at = 0;
            for (std::size_t e = 0; e < rows.size(); ++e) {
                auto& job     = jobs[e];
                job.weights   = stored[e].weights;
                job.numa_node = stored[e].node;
                job.weights.cpu_packed = job.weights.cpu_packed_hi = nullptr;
                as_split(job);
                job.tokens       = tok.data() + at;
                job.route_weight = route.data() + at;
                job.m            = rows[e];
                at += static_cast<std::size_t>(rows[e]);
            }
            return jobs;
        };
        ninfer::ops::mxcpu::ExpertPoolConfig whole;
        whole.threads_per_node = threads_per_node;
        whole.tile_prefill     = false;
        ninfer::ops::mxcpu::ExpertPoolConfig tiled = whole;
        tiled.tile_prefill = true;
        ninfer::ops::mxcpu::ExpertCpuPool whole_pool(whole);
        ninfer::ops::mxcpu::ExpertCpuPool tiled_pool(tiled);
        ninfer::ops::mxcpu::set_kernel_tier_ceiling(ninfer::CpuKernelTier::Amx);
        auto prefill = [&](const char* label, const std::vector<int>& rows) {
            auto jobs = build(rows);
            double pairs = 0;
            for (int m : rows) { pairs += m; }
            for (auto* which : {&whole_pool, &tiled_pool}) {
                auto once = [&] {
                    which->submit(jobs.data(), static_cast<int>(jobs.size()), px.data(), kTokens, py.data());
                    which->wait();
                };
                once();
                std::vector<double> samples;
                for (int pass = 0; pass < 5; ++pass) {
                    const auto start = std::chrono::steady_clock::now();
                    once();
                    samples.push_back(seconds_since(start) * 1e3);
                }
                const double ms    = median(samples);
                const double flops = pairs * 6.0 * 2304.0 * 5120.0; // three GEMMs, mul+add
                std::printf("prefill %s %zu experts %.0f pairs %s  %.2f ms/layer  %.1f TFLOP/s  (%s)\n", label,
                            jobs.size(), pairs, which == &whole_pool ? "whole jobs" : "tiled     ", ms,
                            ms > 0 ? flops / (ms * 1e-3) / 1e12 : 0, quiet.c_str());
                std::fflush(stdout);
            }
        };
        prefill("uniform", std::vector<int>(285, 64));
        std::vector<int> skewed(140);
        for (int e = 0; e < 140; ++e) { skewed[static_cast<std::size_t>(e)] = std::max(1, 512 / (1 + e / 4)); }
        prefill("skewed ", skewed);
    };
    if (prefill_only) {
        prefill_bench(prefill_threads);
        return 0;
    }

    auto measure = [&](int threads_per_node, const char* tag) {
        ninfer::ops::mxcpu::ExpertCpuPool pool(threads_per_node);
        std::printf("workers %d (%s)\n", pool.worker_count(), tag);
        std::fflush(stdout);
        auto run = [&](const char* label, Plan& plan, int tokens) {
            const auto result =
                time_layers(pool, plan.layers, x.data(), tokens, y.data(), plan.bytes);
            report(label, result);
        };
        ninfer::ops::mxcpu::set_kernel_tier_ceiling(ninfer::CpuKernelTier::Avx512);
        if (ninfer::ops::mxcpu::kernel_tier() >= ninfer::CpuKernelTier::Avx512) {
            run("avx512 M=1", m1, 1);
            run("avx512 M=6 shared", shared, 6);
            run("avx512 M=6 distinct", distinct, 6);
        } else if (ninfer::ops::mxcpu::kernel_tier() >= ninfer::CpuKernelTier::Avx2) {
            run("avx2 M=1", m1, 1);
            run("avx2 M=6 shared", shared, 6);
        } else {
            run("scalar M=1", m1, 1);
        }
        ninfer::ops::mxcpu::set_kernel_tier_ceiling(ninfer::CpuKernelTier::Avx512);
        auto drop_repack = [](Plan& plan) {
            for (auto& layer : plan.layers) {
                for (auto& job : layer) {
                    job.weights.cpu_packed    = nullptr;
                    job.weights.cpu_packed_hi = nullptr;
                }
            }
        };
        drop_repack(m1);
        drop_repack(shared);
        drop_repack(distinct);
        if (ninfer::ops::mxcpu::kernel_tier() >= ninfer::CpuKernelTier::Avx512) {
            run("artifact M=1", m1, 1);
            run("artifact M=6 shared", shared, 6);
            run("artifact M=6 distinct", distinct, 6);
            Plan cold3  = m1;
            cold3.bytes = 0;
            for (auto& layer : cold3.layers) {
                if (static_cast<int>(layer.size()) > 3) { layer.resize(3); }
                cold3.bytes += static_cast<double>(layer.size()) * static_cast<double>(bytes);
            }
            run("artifact M=1 3 experts", cold3, 1);
            auto split_plan = [&](Plan plan) {
                for (auto& layer : plan.layers) {
                    for (auto& job : layer) { as_split(job); }
                }
                return plan;
            };
            Plan split_m1       = split_plan(m1);
            Plan split_distinct = split_plan(distinct);
            Plan split_cold3    = split_plan(cold3);
            run("split M=1", split_m1, 1);
            run("split M=6 distinct", split_distinct, 6);
            run("split M=1 3 experts", split_cold3, 1);
            // The DeepSeek hybrid decode mix: a verify of 5 tokens reaching 10 cold experts
            // (14 pairs), and a single token reaching 5.
            auto server_plan = [&](int token_count, const std::vector<int>& rows_per_job) {
                Plan plan;
                const std::size_t n = split_m1.layers.size();
                for (std::size_t layer = 0; layer < n; ++layer) {
                    std::vector<ninfer::ops::mxcpu::ExpertJob> pool_jobs;
                    for (std::size_t from = layer; pool_jobs.size() < rows_per_job.size();
                         from = (from + n / 2 + 1) % n) {
                        for (const auto& job : split_m1.layers[from]) {
                            if (pool_jobs.size() < rows_per_job.size()) { pool_jobs.push_back(job); }
                        }
                    }
                    std::vector<int> tokens;
                    std::vector<float> routes;
                    for (std::size_t j = 0; j < pool_jobs.size(); ++j) {
                        for (int r = 0; r < rows_per_job[j]; ++r) {
                            tokens.push_back(static_cast<int>((j + static_cast<std::size_t>(r)) % token_count));
                            routes.push_back(0.1f);
                        }
                    }
                    plan.tokens.push_back(std::move(tokens));
                    plan.routes.push_back(std::move(routes));
                    plan.layers.push_back(std::move(pool_jobs));
                }
                for (std::size_t layer = 0; layer < n; ++layer) {
                    std::size_t at = 0;
                    for (std::size_t j = 0; j < plan.layers[layer].size(); ++j) {
                        auto& job        = plan.layers[layer][j];
                        job.m            = rows_per_job[j];
                        job.tokens       = plan.tokens[layer].data() + at;
                        job.route_weight = plan.routes[layer].data() + at;
                        at += static_cast<std::size_t>(job.m);
                    }
                    plan.bytes += static_cast<double>(plan.layers[layer].size()) * static_cast<double>(bytes);
                }
                return plan;
            };
            Plan verify_mix = server_plan(5, {3, 2, 2, 1, 1, 1, 1, 1, 1, 1});
            Plan single_mix = server_plan(1, {1, 1, 1, 1, 1});
            run("server verify 5 tok 10 exp", verify_mix, 5);
            run("server single 1 tok 5 exp", single_mix, 1);
        }
        if (!m1.layers.empty()) {
            const auto& layer = m1.layers.front();
            pool.submit(layer.data(), static_cast<int>(layer.size()), x.data(), 1, y.data());
            pool.wait();
            print_samples("M=1 one layer", pool);
        }
        if (ninfer::best_cpu_kernel_tier() >= ninfer::CpuKernelTier::Amx) {
            ninfer::ops::mxcpu::set_kernel_tier_ceiling(ninfer::CpuKernelTier::Amx);
            run("amx M=6 shared", shared, 6);
            run("amx M=6 distinct", distinct, 6);
            run("amx M=1 (avx512 gemv)", m1, 1);
        }
        std::vector<double> empty_us;
        std::vector<std::uint64_t> empty_wake;
        for (int sample = 0; sample < 100; ++sample) {
            const auto start = std::chrono::steady_clock::now();
            pool.submit(nullptr, 0, x.data(), 1, y.data());
            pool.wait();
            empty_us.push_back(seconds_since(start) * 1e6);
            empty_wake.push_back(pool.last_wakeup_ns());
        }
        std::sort(empty_wake.begin(), empty_wake.end());
        std::printf(
            "empty submit/wait median %.2f us   wakeup median %llu ns  (%s)\n", median(empty_us),
            static_cast<unsigned long long>(empty_wake[empty_wake.size() / 2]), quiet.c_str());
        std::fflush(stdout);

        if (!m1.layers.empty()) {
            ninfer::ops::mxcpu::ExpertPoolConfig stealing;
            stealing.static_down = false;
            ninfer::ops::mxcpu::ExpertCpuPool steal_pool(stealing);
            auto time_one = [&](ninfer::ops::mxcpu::ExpertCpuPool& which) {
                const auto& layer = m1.layers.front();
                for (int pass = 0; pass < 3; ++pass) {
                    which.submit(layer.data(), static_cast<int>(layer.size()), x.data(), 1,
                                 y.data());
                    which.wait();
                }
                std::vector<double> samples;
                for (int pass = 0; pass < 7; ++pass) {
                    const auto start = std::chrono::steady_clock::now();
                    which.submit(layer.data(), static_cast<int>(layer.size()), x.data(), 1,
                                 y.data());
                    which.wait();
                    samples.push_back(seconds_since(start) * 1e3);
                }
                return median(samples);
            };
            const double static_ms = time_one(pool);
            const double steal_ms  = time_one(steal_pool);
            std::printf("down split one layer  static %.3f ms  steal %.3f ms  (%s)\n", static_ms,
                        steal_ms, quiet.c_str());
            std::fflush(stdout);
        }

        prefill_bench(threads_per_node);
    };

    std::printf("full bench  (%s)\n", quiet.c_str());
    measure(0, "64 physical cores, striped experts");
    return 0;
}
