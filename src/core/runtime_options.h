#pragma once

// Every NINFER_* switch is read here, once. Callers use runtime_switches().
// Option switches can also be set by serve flags, which win over the environment.
// NINFER_DEBUG_* switches are diagnostics only and have no flag.

#include <cstdint>
#include <optional>
#include <string>

namespace ninfer {

struct RuntimeSwitches {
    // Unset means the device default (spin).
    std::optional<std::string> cuda_sync;
    std::optional<int> numa_node;
    bool high_priority = true;
    bool thread_tuning = true;
    std::uint64_t pin_ceiling_bytes = 0;

    bool planner_trace = false;
    std::string logits_dir;
    std::string state_dir;
    std::string state_frontier;

    int prefill_graph_max_tokens = 64;
    int prefill_graph_cache      = 64;
    bool prefill_graph_audit     = false;
    bool prefill_graphs_forced_off = false;
    bool prefill_graph_memlog    = false;

    // Empty keeps the platform default (spin on Windows, sleep elsewhere).
    std::string decode_wait;
    std::optional<int> wake_margin_us;
    int round_stats = 0;
    // DeepSeek-V4.1: print one timing line per N decode rounds and per prefill chunk. 0 is off.
    int ds41_profile = 0;
    // DeepSeek-V4.1: a directory that receives every layer's activations of every chunk as f32.
    std::string ds41_dump;
    // DeepSeek-V4.1: draft every round, even inside a run of single-token rounds.
    bool ds41_draft_every_round = false;
    // DeepSeek-V4.1 hybrid: expert swaps per decode step.
    int ds41_decode_swaps = 2;
    // DeepSeek-V4.1 hybrid: "counts" or "slru".
    std::string ds41_swap_policy = "counts";
    // DeepSeek-V4.1 hybrid: most cold experts per prefill layer run on the GPU. 0 is off.
    int ds41_prefill_lift = 64;

    // q4_g32 prefill keeps one FP32 scale per group instead of the baked E4M3 weights.
    bool q4_exact_prefill = false;

    // 0 keeps every routed expert in VRAM. A positive value is the VRAM budget, in GiB,
    // for the hottest routed experts; the rest stay in pinned host memory.
    int expert_vram_gib = 0;
    // Optional "<artifact>.experts.json": hottest [layer, expert] pairs first.
    std::string expert_profile;
    // 0 means the CPU tier's own default (8 workers). A DeepSeek hybrid serve flag
    // stores threads per NUMA node here; 0 on that path is resolved before the write.
    int expert_cpu_threads = 0;
    // DeepSeek hybrid VRAM budget in MiB. 0 keeps the free-VRAM estimate.
    int expert_vram_mib = 0;
    std::string expert_placement;
    // "ram" or "disk". Empty means ram.
    std::string engram_residency;
    int engram_cache_mib = 0;
    std::string drafter;
    // False freezes the hot set. True lets each round swap toward recent routes.
    bool expert_adapt = true;
    // Empty disables the route dump. A path appends one line per MoE call.
    std::string routing_dump;

    // Empty disables the draft trace. A path appends one JSON line per verified MTP round.
    std::string draft_trace;
    // NINFER_MTP_BATCH_GRAPHS=0 keeps batched MTP rounds eager (diagnostics and A/B only).
    bool mtp_batch_graphs_off = false;
};

struct RuntimeSwitchFlags {
    std::optional<std::string> cuda_sync;
    std::optional<bool> high_priority;
    std::optional<bool> thread_tuning;
    std::optional<std::uint64_t> pin_ceiling_gib;
    std::optional<std::string> decode_wait;
    std::optional<int> wake_margin_us;
    std::optional<int> prefill_graph_max_tokens;
    std::optional<int> prefill_graph_cache;
    std::optional<bool> prefill_graphs_off;
    std::optional<int> expert_vram_gib;
    std::optional<std::string> expert_profile;
    std::optional<int> expert_vram_mib;
    std::optional<std::string> expert_placement;
    std::optional<int> expert_cpu_threads;
    std::optional<std::string> engram_residency;
    std::optional<int> engram_cache_mib;
    std::optional<std::string> drafter;
};

[[nodiscard]] const RuntimeSwitches& runtime_switches();

// Call on the main thread before the engine, process tuning, or any device starts.
void apply_runtime_switch_flags(const RuntimeSwitchFlags& flags);

} // namespace ninfer
