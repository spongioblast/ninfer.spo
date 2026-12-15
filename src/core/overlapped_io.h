#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>

namespace ninfer {

// One read of an UnbufferedFile. offset, bytes, and destination are multiples of
// UnbufferedFile::kAlignment, except that the last read may run past the end of the file.
struct UnbufferedRead {
    std::uint64_t offset = 0;
    std::size_t bytes    = 0;
    void* destination    = nullptr;
};

// Reads that bypass the OS page cache, so streaming hundreds of GB of weights into NUMA-local
// buffers neither doubles memory use nor evicts the cache. Windows: FILE_FLAG_NO_BUFFERING with
// overlapped requests kept in flight. Elsewhere: O_DIRECT with pread.
class UnbufferedFile {
public:
    static constexpr std::size_t kAlignment = 4096;

    explicit UnbufferedFile(const std::filesystem::path& path);
    ~UnbufferedFile();
    UnbufferedFile(const UnbufferedFile&)            = delete;
    UnbufferedFile& operator=(const UnbufferedFile&) = delete;

    [[nodiscard]] std::uint64_t size() const noexcept { return size_; }

    // Issues every read, keeping up to `depth` in flight, and returns when all completed.
    // Bytes past the end of the file are left untouched. Throws on any I/O error.
    void read(std::span<const UnbufferedRead> reads, int depth = 32);

private:
    std::filesystem::path path_;
    std::uint64_t size_ = 0;
#ifdef _WIN32
    void* handle_ = nullptr;
#else
    int fd_ = -1;
#endif
};

} // namespace ninfer
