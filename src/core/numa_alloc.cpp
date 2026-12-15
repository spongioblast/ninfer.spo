#include "core/numa_alloc.h"

#include <atomic>
#include <bit>
#include <cstdio>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>

#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
// After windows.h.
#    include <psapi.h>
#else
#    include <fstream>
#    include <sched.h>
#    include <set>
#    include <sstream>
#    include <sys/mman.h>
#    include <sys/syscall.h>
#    include <unistd.h>
#endif

namespace ninfer {

#ifdef _WIN32

int numa_node_count() noexcept {
    ULONG highest = 0;
    if (!GetNumaHighestNodeNumber(&highest)) { return 1; }
    return static_cast<int>(highest) + 1;
}

std::vector<CpuSlot> numa_node_cores(int node) {
    std::vector<CpuSlot> cores;
    GROUP_AFFINITY node_mask{};
    if (node < 0 || !GetNumaNodeProcessorMaskEx(static_cast<USHORT>(node), &node_mask)) {
        return cores;
    }
    DWORD length = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &length);
    std::vector<std::byte> buffer(length);
    auto* first = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buffer.data());
    if (length == 0 || !GetLogicalProcessorInformationEx(RelationProcessorCore, first, &length)) {
        return cores;
    }
    for (DWORD offset = 0; offset < length;) {
        const auto* info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(
            buffer.data() + offset);
        offset += info->Size;
        const GROUP_AFFINITY& core = info->Processor.GroupMask[0];
        if (core.Group != node_mask.Group) { continue; }
        const std::uint64_t inside = static_cast<std::uint64_t>(core.Mask & node_mask.Mask);
        if (inside == 0) { continue; }
        cores.push_back({core.Group, std::uint64_t{1} << std::countr_zero(inside)});
    }
    return cores;
}

std::vector<CpuSlot> numa_node_logical_processors(int node) {
    std::vector<CpuSlot> cpus;
    GROUP_AFFINITY node_mask{};
    if (node < 0 || !GetNumaNodeProcessorMaskEx(static_cast<USHORT>(node), &node_mask)) {
        return cpus;
    }
    DWORD length = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &length);
    std::vector<std::byte> buffer(length);
    auto* first = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buffer.data());
    if (length == 0 || !GetLogicalProcessorInformationEx(RelationProcessorCore, first, &length)) {
        return cpus;
    }
    for (DWORD offset = 0; offset < length;) {
        const auto* info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(
            buffer.data() + offset);
        offset += info->Size;
        if (info->Relationship != RelationProcessorCore) { continue; }
        std::uint64_t inside = 0;
        for (WORD index = 0; index < info->Processor.GroupCount; ++index) {
            const GROUP_AFFINITY& core = info->Processor.GroupMask[index];
            if (core.Group != node_mask.Group) { continue; }
            inside |= static_cast<std::uint64_t>(core.Mask & node_mask.Mask);
        }
        while (inside != 0) {
            const int bit = std::countr_zero(inside);
            cpus.push_back({node_mask.Group, std::uint64_t{1} << bit});
            inside &= inside - 1;
        }
    }
    return cpus;
}

bool pin_current_thread(const CpuSlot& slot) noexcept {
    GROUP_AFFINITY affinity{};
    affinity.Group = slot.group;
    affinity.Mask  = static_cast<KAFFINITY>(slot.mask);
    return SetThreadGroupAffinity(GetCurrentThread(), &affinity, nullptr) != 0;
}

void enable_lock_pages() noexcept {
    static std::atomic<int> state{0};
    int expected = 0;
    if (!state.compare_exchange_strong(expected, 1, std::memory_order_acq_rel)) {
        while (state.load(std::memory_order_acquire) == 1) {}
        return;
    }
    HANDLE token = nullptr;
    if (OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &token) != 0) {
        TOKEN_PRIVILEGES privileges{};
        privileges.PrivilegeCount           = 1;
        privileges.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
        if (LookupPrivilegeValueA(nullptr, "SeLockMemoryPrivilege",
                                  &privileges.Privileges[0].Luid) != 0) {
            AdjustTokenPrivileges(token, FALSE, &privileges, 0, nullptr, nullptr);
        }
        CloseHandle(token);
    }
    state.store(2, std::memory_order_release);
}

void* numa_alloc(std::size_t bytes, int node, bool large_pages) noexcept {
    if (bytes == 0) { return nullptr; }
    const DWORD preferred = node >= 0 ? static_cast<DWORD>(node) : NUMA_NO_PREFERRED_NODE;
    if (large_pages) {
        enable_lock_pages();
        const SIZE_T large = GetLargePageMinimum();
        if (large != 0) {
            const SIZE_T rounded = (bytes + large - 1) / large * large;
            void* pointer        = VirtualAllocExNuma(GetCurrentProcess(), nullptr, rounded,
                                                      MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES,
                                                      PAGE_READWRITE, preferred);
            if (pointer != nullptr) { return pointer; }
            std::fprintf(stderr, "numa_alloc: 2MB pages unavailable, using 4KB (%zu bytes, node %d)\n",
                         bytes, node);
        }
    }
    return VirtualAllocExNuma(GetCurrentProcess(), nullptr, bytes, MEM_RESERVE | MEM_COMMIT,
                              PAGE_READWRITE, preferred);
}

void numa_free(void* pointer, std::size_t) noexcept {
    if (pointer != nullptr) { VirtualFree(pointer, 0, MEM_RELEASE); }
}

bool numa_placement(const void* pointer, std::size_t bytes, std::size_t stride, NumaPlacement& out) {
    out.counts.assign(static_cast<std::size_t>(numa_node_count()), 0);
    out.unknown = 0;
    if (pointer == nullptr || bytes == 0 || stride == 0) { return false; }
    const auto* base = static_cast<const std::byte*>(pointer);
    std::vector<PSAPI_WORKING_SET_EX_INFORMATION> batch;
    batch.reserve(4096);
    for (std::size_t at = 0; at < bytes;) {
        batch.clear();
        for (; at < bytes && batch.size() < 4096; at += stride) {
            PSAPI_WORKING_SET_EX_INFORMATION item{};
            item.VirtualAddress = const_cast<std::byte*>(base + at);
            batch.push_back(item);
        }
        const auto size = static_cast<DWORD>(batch.size() * sizeof(PSAPI_WORKING_SET_EX_INFORMATION));
        if (!K32QueryWorkingSetEx(GetCurrentProcess(), batch.data(), size)) { return false; }
        for (const auto& item : batch) {
            const auto node = static_cast<std::size_t>(item.VirtualAttributes.Node);
            if (item.VirtualAttributes.Valid == 0 || node >= out.counts.size()) {
                ++out.unknown;
            } else {
                ++out.counts[node];
            }
        }
    }
    return true;
}

#else

namespace {

std::set<int> read_cpu_list(const std::string& path) {
    std::set<int> cpus;
    std::ifstream file(path);
    std::string text;
    if (!std::getline(file, text)) { return cpus; }
    std::stringstream ranges(text);
    std::string range;
    while (std::getline(ranges, range, ',')) {
        const auto dash = range.find('-');
        const int low   = std::stoi(range.substr(0, dash));
        const int high  = dash == std::string::npos ? low : std::stoi(range.substr(dash + 1));
        for (int cpu = low; cpu <= high; ++cpu) { cpus.insert(cpu); }
    }
    return cpus;
}

std::string node_path(int node) { return "/sys/devices/system/node/node" + std::to_string(node); }

} // namespace

int numa_node_count() noexcept {
    int count = 0;
    while (std::ifstream(node_path(count) + "/cpulist")) { ++count; }
    return count > 0 ? count : 1;
}

std::vector<CpuSlot> numa_node_cores(int node) {
    std::vector<CpuSlot> cores;
    auto cpus = read_cpu_list(node_path(node) + "/cpulist");
    if (cpus.empty() && node == 0) {
        const long online = sysconf(_SC_NPROCESSORS_ONLN);
        for (int cpu = 0; cpu < online; ++cpu) { cpus.insert(cpu); }
    }
    std::set<int> taken;
    for (const int cpu : cpus) {
        if (taken.contains(cpu)) { continue; }
        const auto siblings = read_cpu_list("/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                                            "/topology/thread_siblings_list");
        taken.insert(siblings.begin(), siblings.end());
        cores.push_back({0, static_cast<std::uint64_t>(cpu)});
    }
    return cores;
}

std::vector<CpuSlot> numa_node_logical_processors(int node) {
    std::vector<CpuSlot> cpus;
    auto online = read_cpu_list(node_path(node) + "/cpulist");
    if (online.empty() && node == 0) {
        const long count = sysconf(_SC_NPROCESSORS_ONLN);
        for (int cpu = 0; cpu < count; ++cpu) { online.insert(cpu); }
    }
    for (const int cpu : online) { cpus.push_back({0, static_cast<std::uint64_t>(cpu)}); }
    return cpus;
}

bool pin_current_thread(const CpuSlot& slot) noexcept {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(static_cast<int>(slot.mask), &set);
    return sched_setaffinity(0, sizeof(set), &set) == 0;
}

void* numa_alloc(std::size_t bytes, int node, bool large_pages) noexcept {
    if (bytes == 0) { return nullptr; }
    void* pointer =
        mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (pointer == MAP_FAILED) { return nullptr; }
    if (large_pages) { madvise(pointer, bytes, MADV_HUGEPAGE); }
    if (node >= 0 && node < 64) {
        constexpr int kMpolPreferred = 1;
        const unsigned long mask     = 1UL << node;
        syscall(SYS_mbind, pointer, bytes, kMpolPreferred, &mask, 64UL, 0U);
    }
    return pointer;
}

void numa_free(void* pointer, std::size_t bytes) noexcept {
    if (pointer != nullptr) { munmap(pointer, bytes); }
}

bool numa_placement(const void*, std::size_t, std::size_t, NumaPlacement& out) {
    out.counts.assign(static_cast<std::size_t>(numa_node_count()), 0);
    out.unknown = 0;
    return false;
}

#endif

NumaBuffer::NumaBuffer(std::size_t bytes, int node, bool large_pages)
    : data_(static_cast<std::byte*>(numa_alloc(bytes, node, large_pages))), bytes_(bytes),
      node_(node) {
    if (data_ == nullptr && bytes != 0) {
        throw std::runtime_error("NUMA allocation of " + std::to_string(bytes) + " bytes on node " +
                                 std::to_string(node) + " failed");
    }
}

NumaBuffer::~NumaBuffer() { release(); }

NumaBuffer::NumaBuffer(NumaBuffer&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)), bytes_(std::exchange(other.bytes_, 0)),
      node_(std::exchange(other.node_, -1)) {}

NumaBuffer& NumaBuffer::operator=(NumaBuffer&& other) noexcept {
    if (this != &other) {
        release();
        data_  = std::exchange(other.data_, nullptr);
        bytes_ = std::exchange(other.bytes_, 0);
        node_  = std::exchange(other.node_, -1);
    }
    return *this;
}

void NumaBuffer::release() noexcept {
    numa_free(data_, bytes_);
    data_  = nullptr;
    bytes_ = 0;
}

} // namespace ninfer
