#include "core/overlapped_io.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ninfer {
namespace {

void check_read(const std::filesystem::path& path, const UnbufferedRead& read) {
    const auto address = reinterpret_cast<std::uintptr_t>(read.destination);
    if (read.offset % UnbufferedFile::kAlignment != 0 ||
        read.bytes % UnbufferedFile::kAlignment != 0 ||
        address % UnbufferedFile::kAlignment != 0) {
        throw std::invalid_argument(path.string() + ": unbuffered read at offset " +
                                    std::to_string(read.offset) + " is not 4 KiB aligned");
    }
}

[[noreturn]] void fail(const std::filesystem::path& path, const std::string& what,
                       unsigned long code) {
    throw std::runtime_error(path.string() + ": " + what + " failed (error " +
                             std::to_string(code) + ")");
}

} // namespace

#ifdef _WIN32

UnbufferedFile::UnbufferedFile(const std::filesystem::path& path) : path_(path) {
    handle_ = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                          FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
    if (handle_ == INVALID_HANDLE_VALUE) {
        handle_ = nullptr;
        fail(path_, "open", GetLastError());
    }
    LARGE_INTEGER length{};
    if (!GetFileSizeEx(handle_, &length)) {
        const auto code = GetLastError();
        CloseHandle(handle_);
        handle_ = nullptr;
        fail(path_, "size query", code);
    }
    size_ = static_cast<std::uint64_t>(length.QuadPart);
}

UnbufferedFile::~UnbufferedFile() {
    if (handle_ != nullptr) { CloseHandle(handle_); }
}

void UnbufferedFile::read(std::span<const UnbufferedRead> reads, int depth) {
    for (const auto& read : reads) { check_read(path_, read); }
    struct Slot {
        OVERLAPPED overlapped{};
        bool busy = false;
    };
    const auto slots_wanted = static_cast<std::size_t>(std::max(1, depth));
    std::vector<Slot> slots(std::min(slots_wanted, std::max<std::size_t>(reads.size(), 1)));
    for (auto& slot : slots) {
        slot.overlapped.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (slot.overlapped.hEvent == nullptr) { fail(path_, "event creation", GetLastError()); }
    }
    unsigned long error = 0;
    auto finish         = [&](Slot& slot) {
        DWORD done = 0;
        if (!GetOverlappedResult(handle_, &slot.overlapped, &done, TRUE)) {
            const auto code = GetLastError();
            if (code != ERROR_HANDLE_EOF && error == 0) { error = code; }
        }
        slot.busy = false;
    };
    std::size_t next = 0;
    for (const auto& read : reads) {
        Slot& slot = slots[next++ % slots.size()];
        if (slot.busy) { finish(slot); }
        if (error != 0 || read.offset >= size_) { continue; }
        ResetEvent(slot.overlapped.hEvent);
        slot.overlapped.Offset     = static_cast<DWORD>(read.offset);
        slot.overlapped.OffsetHigh = static_cast<DWORD>(read.offset >> 32);
        const auto bytes           = static_cast<DWORD>(read.bytes);
        if (!ReadFile(handle_, read.destination, bytes, nullptr, &slot.overlapped)) {
            const auto code = GetLastError();
            if (code != ERROR_IO_PENDING) {
                if (code != ERROR_HANDLE_EOF) { error = code; }
                continue;
            }
        }
        slot.busy = true;
    }
    for (auto& slot : slots) {
        if (slot.busy) { finish(slot); }
        CloseHandle(slot.overlapped.hEvent);
    }
    if (error != 0) { fail(path_, "overlapped read", error); }
}

#else

UnbufferedFile::UnbufferedFile(const std::filesystem::path& path) : path_(path) {
    fd_ = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd_ < 0) { fd_ = ::open(path.c_str(), O_RDONLY); }
    if (fd_ < 0) { fail(path_, "open", static_cast<unsigned long>(errno)); }
    struct stat info {};
    if (::fstat(fd_, &info) != 0) {
        const auto code = errno;
        ::close(fd_);
        fd_ = -1;
        fail(path_, "size query", static_cast<unsigned long>(code));
    }
    size_ = static_cast<std::uint64_t>(info.st_size);
}

UnbufferedFile::~UnbufferedFile() {
    if (fd_ >= 0) { ::close(fd_); }
}

void UnbufferedFile::read(std::span<const UnbufferedRead> reads, int) {
    for (const auto& read : reads) {
        check_read(path_, read);
        std::size_t done = 0;
        while (done < read.bytes && read.offset + done < size_) {
            const auto got = ::pread(fd_, static_cast<char*>(read.destination) + done,
                                     read.bytes - done, static_cast<off_t>(read.offset + done));
            if (got < 0) {
                if (errno == EINTR) { continue; }
                fail(path_, "pread", static_cast<unsigned long>(errno));
            }
            if (got == 0) { break; }
            done += static_cast<std::size_t>(got);
        }
    }
}

#endif

} // namespace ninfer
