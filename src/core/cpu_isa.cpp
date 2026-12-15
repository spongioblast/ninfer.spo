#include "core/cpu_isa.h"

#include <cstdint>
#include <mutex>

#ifdef _MSC_VER
#include <intrin.h>
#include <immintrin.h>
#else
#include <cpuid.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace ninfer {
namespace {

struct Registers {
    std::uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
};

Registers cpuid(std::uint32_t leaf, std::uint32_t subleaf) {
    Registers out;
#ifdef _MSC_VER
    int values[4] = {};
    __cpuidex(values, static_cast<int>(leaf), static_cast<int>(subleaf));
    out.eax = static_cast<std::uint32_t>(values[0]);
    out.ebx = static_cast<std::uint32_t>(values[1]);
    out.ecx = static_cast<std::uint32_t>(values[2]);
    out.edx = static_cast<std::uint32_t>(values[3]);
#else
    __cpuid_count(leaf, subleaf, out.eax, out.ebx, out.ecx, out.edx);
#endif
    return out;
}

std::uint64_t xcr0() {
#ifdef _MSC_VER
    return _xgetbv(0);
#else
    std::uint32_t low = 0, high = 0;
    __asm__ volatile("xgetbv" : "=a"(low), "=d"(high) : "c"(0));
    return (static_cast<std::uint64_t>(high) << 32) | low;
#endif
}

bool bit(std::uint32_t value, int index) { return (value >> index) & 1U; }

CpuIsa detect() {
    CpuIsa isa;
    const auto max_leaf = cpuid(0, 0).eax;
    if (max_leaf < 1) { return isa; }
    const auto leaf1 = cpuid(1, 0);
    const bool osxsave = bit(leaf1.ecx, 27);
    if (osxsave) {
        const auto state = xcr0();
        isa.os_ymm  = (state & 0x6) == 0x6;
        isa.os_zmm  = isa.os_ymm && (state & 0xE0) == 0xE0;
        isa.os_tile = (state & 0x60000) == 0x60000;
    }
    isa.fma  = bit(leaf1.ecx, 12);
    isa.f16c = bit(leaf1.ecx, 29);
    if (max_leaf < 7) { return isa; }
    const auto leaf7 = cpuid(7, 0);
    isa.avx2       = bit(leaf7.ebx, 5);
    isa.avx512f    = bit(leaf7.ebx, 16);
    isa.avx512bw   = bit(leaf7.ebx, 30);
    isa.avx512vl   = bit(leaf7.ebx, 31);
    isa.avx512vbmi = bit(leaf7.ecx, 1);
    isa.amx_bf16   = bit(leaf7.edx, 22);
    isa.amx_tile   = bit(leaf7.edx, 24);
    isa.amx_int8   = bit(leaf7.edx, 25);
    if (leaf7.eax >= 1) { isa.avx512bf16 = bit(cpuid(7, 1).eax, 5); }
    return isa;
}

bool request_amx_state() {
#ifdef _MSC_VER
    // Windows saves the tile state for every thread that touches it once XCR0 enables it.
    return true;
#else
    constexpr long kArchReqXcompPerm = 0x1023;
    constexpr long kXfeatureXtiledata = 18;
    return syscall(SYS_arch_prctl, kArchReqXcompPerm, kXfeatureXtiledata) == 0;
#endif
}

} // namespace

const CpuIsa& cpu_isa() noexcept {
    static const CpuIsa isa = detect();
    return isa;
}

CpuKernelTier best_cpu_kernel_tier() noexcept {
    const auto& isa = cpu_isa();
    const bool avx2 = isa.os_ymm && isa.avx2 && isa.fma && isa.f16c;
    if (!avx2) { return CpuKernelTier::Scalar; }
    const bool avx512 = isa.os_zmm && isa.avx512f && isa.avx512bw && isa.avx512vl &&
                        isa.avx512vbmi;
    if (!avx512) { return CpuKernelTier::Avx2; }
    if (isa.os_tile && isa.amx_tile && isa.amx_bf16 && enable_amx()) {
        return CpuKernelTier::Amx;
    }
    return CpuKernelTier::Avx512;
}

const char* cpu_kernel_tier_name(CpuKernelTier tier) noexcept {
    switch (tier) {
    case CpuKernelTier::Scalar:
        return "scalar";
    case CpuKernelTier::Avx2:
        return "avx2";
    case CpuKernelTier::Avx512:
        return "avx512";
    case CpuKernelTier::Amx:
        return "amx-bf16";
    }
    return "unknown";
}

bool enable_amx() noexcept {
    const auto& isa = cpu_isa();
    if (!isa.os_tile || !isa.amx_tile || !isa.amx_bf16) { return false; }
    static std::once_flag once;
    static bool granted = false;
    std::call_once(once, [] { granted = request_amx_state(); });
    return granted;
}

} // namespace ninfer
