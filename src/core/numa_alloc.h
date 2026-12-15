#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer {

// One logical processor: its processor group (Windows) and a one-bit mask inside it.
struct CpuSlot {
    std::uint16_t group = 0;
    std::uint64_t mask  = 0;
};

// Host NUMA nodes the OS reports (at least 1).
[[nodiscard]] int numa_node_count() noexcept;

// The first logical processor of every physical core on `node`, in OS order. Memory-bound
// kernels run one worker per core; the sibling hyperthread only competes for the same bandwidth.
[[nodiscard]] std::vector<CpuSlot> numa_node_cores(int node);

// Every logical processor on `node`, physical core by core. The first slot of each core is the
// one numa_node_cores returns. Further slots are the other set bits of that core's processor
// mask: on Windows, the remaining bits of the GetLogicalProcessorInformationEx core mask (not
// necessarily the next bit); on Linux, the other CPUs in thread_siblings_list.
[[nodiscard]] std::vector<CpuSlot> numa_node_logical_processors(int node);

// Pins the calling thread to one logical processor. False when the OS refuses.
bool pin_current_thread(const CpuSlot& slot) noexcept;

// Committed read-write pages whose physical memory comes from `node` when the OS can place it
// there. `large_pages` tries 2 MiB pages first (needs the lock-pages privilege) and falls back.
// Returns nullptr on failure. Release with numa_free and the same byte count.
[[nodiscard]] void* numa_alloc(std::size_t bytes, int node, bool large_pages = false) noexcept;
void numa_free(void* pointer, std::size_t bytes) noexcept;

// Physical placement of committed memory, sampled every `stride` bytes: counts[n] is the number
// of sampled pages on node n (resized to numa_node_count()), `unknown` the pages the OS did not
// report. False when the platform cannot tell (Linux here).
struct NumaPlacement {
    std::vector<std::size_t> counts;
    std::size_t unknown = 0;
};
bool numa_placement(const void* pointer, std::size_t bytes, std::size_t stride, NumaPlacement& out);

// Owning wrapper around numa_alloc.
class NumaBuffer {
public:
    NumaBuffer() = default;
    NumaBuffer(std::size_t bytes, int node, bool large_pages = false);
    ~NumaBuffer();
    NumaBuffer(NumaBuffer&& other) noexcept;
    NumaBuffer& operator=(NumaBuffer&& other) noexcept;
    NumaBuffer(const NumaBuffer&)            = delete;
    NumaBuffer& operator=(const NumaBuffer&) = delete;

    [[nodiscard]] std::byte* data() const noexcept { return data_; }

    [[nodiscard]] std::size_t size() const noexcept { return bytes_; }

    [[nodiscard]] int node() const noexcept { return node_; }

private:
    void release() noexcept;

    std::byte* data_   = nullptr;
    std::size_t bytes_ = 0;
    int node_          = -1;
};

} // namespace ninfer
