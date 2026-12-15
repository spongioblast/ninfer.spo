#pragma once

namespace ninfer {

// What this CPU and its OS let user code execute. Detected once per process.
struct CpuIsa {
    bool avx2        = false;
    bool fma         = false;
    bool f16c        = false;
    bool avx512f     = false;
    bool avx512bw    = false;
    bool avx512vl    = false;
    bool avx512vbmi  = false;
    bool avx512bf16  = false;
    bool amx_tile    = false;
    bool amx_bf16    = false;
    bool amx_int8    = false;
    // The OS saves the register state (XCR0); an instruction set is usable only with it.
    bool os_ymm      = false;
    bool os_zmm      = false;
    bool os_tile     = false;
};

[[nodiscard]] const CpuIsa& cpu_isa() noexcept;

// CPU kernel families, slowest first. Each needs every tier below it.
enum class CpuKernelTier { Scalar = 0, Avx2 = 1, Avx512 = 2, Amx = 3 };

// The fastest tier both the CPU and the OS support. AMX also needs enable_amx() to succeed.
[[nodiscard]] CpuKernelTier best_cpu_kernel_tier() noexcept;
[[nodiscard]] const char* cpu_kernel_tier_name(CpuKernelTier tier) noexcept;

// Grants this process the AMX tile state. Linux requires the request once per process; Windows
// enables the state on first use when XCR0 reports it. Idempotent; false when AMX is unusable.
[[nodiscard]] bool enable_amx() noexcept;

} // namespace ninfer
