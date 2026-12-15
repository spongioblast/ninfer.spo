#include "ops/linear/mxfp4_cpu/mxfp4_cpu.h"

#include "ops/linear/mxfp4_cpu/mxfp4_cpu_detail.h"

#include "core/cpu_isa.h"
#include "core/numa_alloc.h"
#include "core/process_tuning.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include <immintrin.h>

namespace ninfer::ops::mxcpu {
namespace {

// PAUSE every iteration trips Hyper-V pause-loop exiting. Pausing once per 64
// loads had the shortest cross-node tail.
void relax() noexcept {
    thread_local int spins = 0;
    if ((++spins & 63) == 0) { _mm_pause(); }
}

void slice_range(int count, int threads, int local, int& start, int& mine) {
    if (threads <= 0 || local < 0 || local >= threads || count <= 0) {
        start = 0;
        mine  = 0;
        return;
    }
    const int base  = count / threads;
    const int extra = count % threads;
    if (local < extra) {
        mine  = base + 1;
        start = local * mine;
    } else {
        mine  = base;
        start = extra * (base + 1) + (local - extra) * base;
    }
}

std::uint32_t stage_tag(std::uint32_t epoch, int stage) noexcept {
    return epoch * 8u + static_cast<std::uint32_t>(stage);
}

struct WorkerScratch {
    std::vector<float> gate;
    std::vector<float> up;
    std::vector<float> down;

    WorkerScratch()
        : gate(static_cast<std::size_t>(kExpertMaxRows) * 32),
          up(static_cast<std::size_t>(kExpertMaxRows) * 32),
          down(static_cast<std::size_t>(kExpertMaxRows) * 16) {}

    void grow(int rows, int up_width, int down_width) {
        const std::size_t up_n =
            static_cast<std::size_t>(rows) * static_cast<std::size_t>(up_width);
        const std::size_t down_n =
            static_cast<std::size_t>(rows) * static_cast<std::size_t>(down_width);
        if (gate.size() < up_n) { gate.resize(up_n); }
        if (up.size() < up_n) { up.resize(up_n); }
        if (down.size() < down_n) { down.resize(down_n); }
    }
};

} // namespace

std::vector<ninfer::CpuSlot> node_worker_slots(int numa_node, int threads_per_node);

struct ExpertCpuPool::Impl {
    // One line per worker. Only that worker stores it.
    struct alignas(64) Slot {
        std::atomic<std::uint32_t> phase{0};
    };

    struct alignas(64) Line {
        std::atomic<std::uint32_t> value{0};
        Line()                       = default;
        Line(const Line&)            = delete;
        Line& operator=(const Line&) = delete;

        Line(Line&&) noexcept {}

        Line& operator=(Line&&) = delete;
    };

    struct alignas(64) Counter {
        std::atomic<int> value{0};
        Counter()                          = default;
        Counter(const Counter&)            = delete;
        Counter& operator=(const Counter&) = delete;

        Counter(Counter&&) noexcept {}

        Counter& operator=(Counter&&) = delete;
    };

    struct LocalJob {
        ExpertJob job;
        int slot               = 0;
        const std::uint8_t* w1 = nullptr;
        const std::uint8_t* w3 = nullptr;
        const std::uint8_t* w2 = nullptr;
        // Artifact-layout weights. Weight row `up_base + r` is hidden column `row_origin + r`;
        // a split expert's high half starts its own buffer at row 0.
        const std::uint8_t* c1 = nullptr;
        const std::uint8_t* s1 = nullptr;
        const std::uint8_t* c3 = nullptr;
        const std::uint8_t* s3 = nullptr;
        const std::uint8_t* c2 = nullptr;
        const std::uint8_t* s2 = nullptr;
        int up_base            = 0;
        int down_base          = 0;
        int row_origin         = 0;
        int local_rows         = 0;
        int down_origin        = 0;
        int down_rows          = 0;
        // First row of this job in the node's act buffer and in the shared hidden buffer.
        int act_row            = 0;
        int hid_row            = 0;
        bool packed            = false;
    };

    struct alignas(64) TokenLock {
        std::atomic_flag flag{};
    };

    struct Node {
        Node()                       = default;
        Node(const Node&)            = delete;
        Node& operator=(const Node&) = delete;
        Node(Node&&) noexcept        = default;
        Node& operator=(Node&&)      = delete;

        int id      = 0;
        int threads = 0;
        Line epoch;
        Line step;
        Line done_flag;
        Counter up_claim;
        Counter down_claim;
        std::unique_ptr<Slot[]> slots;
        std::unique_ptr<TokenLock[]> token_locks = std::make_unique<TokenLock[]>(64);
        std::vector<LocalJob> jobs;
        std::vector<std::uint8_t> act;
        std::vector<std::uint8_t> act_scales;
        std::vector<float> fold_up;
        std::vector<float> fold_down;
        std::vector<float> partial;
        int token_cap = 0;
        int up_tiles   = 1;
        int down_tiles = 1;
        // Prefill: 0 = activations not gathered, 1 = a worker is gathering, 2 = ready.
        std::unique_ptr<std::atomic<int>[]> gathered;
        int gathered_cap = 0;
    };

    explicit Impl(ExpertPoolConfig config)
        : idle(config.idle_spin), profile(config.profile), static_down(config.static_down),
          tile_prefill(config.tile_prefill) {
        unsigned aux           = 0;
        const auto wall        = std::chrono::steady_clock::now();
        const std::uint64_t t0 = __rdtscp(&aux);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        const std::uint64_t t1 = __rdtscp(&aux);
        const double micros =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - wall)
                .count();
        const double per_us = micros > 0 ? static_cast<double>(t1 - t0) / micros : 1700.0;
        idle_ticks = static_cast<std::uint64_t>(per_us * static_cast<double>(idle.count()));
        if (idle_ticks == 0) { idle_ticks = 1; }

        int node_count = std::max(ninfer::numa_node_count(), 1);
        if (config.nodes > 0 && config.nodes < node_count) { node_count = config.nodes; }
        nodes.reserve(static_cast<std::size_t>(node_count));
        for (int node_id = 0; node_id < node_count; ++node_id) {
            const int physical = static_cast<int>(ninfer::numa_node_cores(node_id).size());
            int want           = config.threads_per_node;
            if (want <= 0 || want > physical) { want = physical; }
            if (want <= 0) { continue; }
            std::vector<ninfer::CpuSlot> assigned = node_worker_slots(node_id, want);
            if (assigned.empty()) { continue; }
            nodes.emplace_back();
            Node& node   = nodes.back();
            node.id      = node_id;
            node.threads = static_cast<int>(assigned.size());
            node.slots.reset(new Slot[static_cast<std::size_t>(node.threads)]);
            const int node_index = static_cast<int>(nodes.size()) - 1;
            for (int local = 0; local < node.threads; ++local) {
                slots.push_back(assigned[static_cast<std::size_t>(local)]);
                owners.push_back(node_index);
                locals.push_back(local);
            }
        }
        if (slots.empty()) { throw std::runtime_error("mxfp4 cpu pool found no cores"); }
        ninfer::claim_worker_cores(slots);
        samples.assign(slots.size(), WorkerSample{});
        for (std::size_t index = 0; index < slots.size(); ++index) { scratches.emplace_back(); }
        try {
            for (std::size_t index = 0; index < slots.size(); ++index) {
                threads.emplace_back([this, index] { worker_main(index); });
            }
        } catch (...) {
            stop.store(true, std::memory_order_release);
            wake_all();
            join_all();
            throw;
        }
    }

    ~Impl() {
        {
            std::lock_guard lock(control);
            stop.store(true, std::memory_order_release);
            // Changing the epoch is what wakes atomic::wait. A notify that lands
            // before the waiter enters the OS is lost if the value stayed the same.
            for (Node& node : nodes) {
                const std::uint32_t current = node.epoch.value.load(std::memory_order_relaxed);
                node.epoch.value.store(current + 1, std::memory_order_release);
            }
        }
        wake_all();
        join_all();
    }

    void wake_all() {
        for (Node& node : nodes) { node.epoch.value.notify_all(); }
    }

    void join_all() {
        for (std::thread& thread : threads) {
            if (thread.joinable()) { thread.join(); }
        }
    }

    int index_of(int numa_id) const {
        for (int index = 0; index < static_cast<int>(nodes.size()); ++index) {
            if (nodes[static_cast<std::size_t>(index)].id == numa_id) { return index; }
        }
        return -1;
    }

    bool both_nodes() const { return index_of(0) >= 0 && index_of(1) >= 0; }

    // Grows by at least half so a run of rising batch sizes reallocates a few times, not
    // once per layer. Contents are not kept.
    template <class T>
    static void grow_rows(std::vector<T>& buffer, std::size_t need) {
        if (buffer.size() >= need) { return; }
        buffer = std::vector<T>(std::max(need, buffer.size() + buffer.size() / 2));
    }

    void ensure_partial(Node& node, int token_count) {
        if (token_count > node.token_cap) {
            node.token_cap = std::max({token_count, 8, node.token_cap + node.token_cap / 2});
            node.partial.assign(static_cast<std::size_t>(node.token_cap) * kExpertHidden, 0.f);
        }
    }

    static std::size_t fold_stride(int rows, int k) {
        return static_cast<std::size_t>(rows) * static_cast<std::size_t>(k) +
               static_cast<std::size_t>(rows) * static_cast<std::size_t>(k / 32);
    }

    void ensure_act(Node& node, int rows) {
        grow_rows(node.act, static_cast<std::size_t>(rows) * kExpertHidden);
        grow_rows(node.act_scales, static_cast<std::size_t>(rows) * (kExpertHidden / 32));
        if (!use_fold) { return; }
        const std::size_t jobs = node.jobs.size();
        grow_rows(node.fold_up, jobs * fold_stride(row_stride, kExpertHidden));
        grow_rows(node.fold_down, jobs * fold_stride(row_stride, kExpertInter));
    }

    void ensure_hidden(int rows) {
        const std::size_t codes = static_cast<std::size_t>(rows) * kExpertInter;
        grow_rows(hidden, codes);
        grow_rows(hidden_q, codes);
        grow_rows(hidden_s, static_cast<std::size_t>(rows) * (kExpertInter / 32));
    }

    void ensure_tokens(int count) {
        grow_rows(token_q, static_cast<std::size_t>(count) * kExpertHidden);
        grow_rows(token_s, static_cast<std::size_t>(count) * (kExpertHidden / 32));
    }

    // Lays each job's rows end to end: act rows per node, hidden rows per kept expert.
    int assign_rows(Node& node) {
        int rows = 0;
        for (LocalJob& job : node.jobs) {
            job.act_row = rows;
            job.hid_row = slot_rows[static_cast<std::size_t>(job.slot)];
            rows += job.job.m;
        }
        return rows;
    }

    LocalJob make_local(const ExpertJob& job, int slot, bool striped, bool packed, int half) const {
        LocalJob local;
        local.job    = job;
        local.slot   = slot;
        local.packed = packed;
        if (striped && packed) {
            const std::uint8_t* base =
                half == 0 ? job.weights.cpu_packed : job.weights.cpu_packed_hi;
            const std::size_t up = detail::repacked_matrix_bytes(kExpertInter / 2, kExpertHidden);
            local.w1             = base;
            local.w3             = base + up;
            local.w2             = base + up * 2;
            local.row_origin     = half * (kExpertInter / 2);
            local.local_rows     = kExpertInter / 2;
            local.down_origin    = half * (kExpertHidden / 2);
            local.down_rows      = kExpertHidden / 2;
        } else if (striped) {
            local.row_origin  = half * (kExpertInter / 2);
            local.local_rows  = kExpertInter / 2;
            local.down_origin = half * (kExpertHidden / 2);
            local.down_rows   = kExpertHidden / 2;
        } else if (packed) {
            const std::size_t up = detail::repacked_matrix_bytes(kExpertInter, kExpertHidden);
            local.w1             = job.weights.cpu_packed;
            local.w3             = local.w1 + up;
            local.w2             = local.w1 + up * 2;
            local.local_rows     = kExpertInter;
            local.down_rows      = kExpertHidden;
        } else {
            local.local_rows = kExpertInter;
            local.down_rows  = kExpertHidden;
        }
        // Prefill reads artifact weights even when a repacked copy exists.
        const ExpertWeights& w = job.weights;
        const bool high = striped && half == 1 && w.w1_codes_hi != nullptr;
        local.c1        = high ? w.w1_codes_hi : w.w1_codes;
        local.s1        = high ? w.w1_scales_hi : w.w1_scales;
        local.c3        = high ? w.w3_codes_hi : w.w3_codes;
        local.s3        = high ? w.w3_scales_hi : w.w3_scales;
        local.c2        = high ? w.w2_codes_hi : w.w2_codes;
        local.s2        = high ? w.w2_scales_hi : w.w2_scales;
        local.up_base   = high ? 0 : local.row_origin;
        local.down_base = high ? 0 : local.down_origin;
        return local;
    }

    void quantize_token(int token) {
        act_quant_e4m3_fast(x + static_cast<std::size_t>(token) * kExpertHidden, kExpertHidden,
                       token_q.data() + static_cast<std::size_t>(token) * kExpertHidden,
                       token_s.data() + static_cast<std::size_t>(token) * (kExpertHidden / 32));
    }

    void gather_job(Node& node, int job_index) {
        const LocalJob& job = node.jobs[static_cast<std::size_t>(job_index)];
        const int m         = job.job.m;
        for (int row = 0; row < m; ++row) {
            const int token = job.job.tokens[row];
            const std::size_t at = static_cast<std::size_t>(job.act_row + row);
            std::memcpy(node.act.data() + at * kExpertHidden,
                        token_q.data() + static_cast<std::size_t>(token) * kExpertHidden,
                        kExpertHidden);
            std::memcpy(node.act_scales.data() + at * (kExpertHidden / 32),
                        token_s.data() + static_cast<std::size_t>(token) * (kExpertHidden / 32),
                        kExpertHidden / 32);
        }
    }

    // Decode: each job quantizes its own token rows, so no node waits for another's quant.
    void quant_job(Node& node, int job_index) {
        const LocalJob& job = node.jobs[static_cast<std::size_t>(job_index)];
        for (int row = 0; row < job.job.m; ++row) {
            const std::size_t at = static_cast<std::size_t>(job.act_row + row);
            act_quant_e4m3_fast(x + static_cast<std::size_t>(job.job.tokens[row]) * kExpertHidden, kExpertHidden,
                           node.act.data() + at * kExpertHidden,
                           node.act_scales.data() + at * (kExpertHidden / 32));
        }
    }

    // True when node i's jobs all write output columns [i*w, (i+1)*w), so no two nodes
    // touch one column and a finished down block can go straight to y.
    bool columns_disjoint() const {
        const int count = static_cast<int>(nodes.size());
        const int width = kExpertHidden / count;
        for (int index = 0; index < count; ++index) {
            const Node& node = nodes[static_cast<std::size_t>(index)];
            if (node.jobs.empty()) { return false; }
            for (const LocalJob& job : node.jobs) {
                if (job.down_origin != index * width || job.down_rows != width) { return false; }
            }
        }
        return true;
    }

    // Same sum as reduce_slice: the other nodes' partials are +0 in these columns.
    void write_columns(const Node& node, int local_col, int count) {
        if (y == nullptr) { return; }
        const std::size_t origin = static_cast<std::size_t>(node.jobs.front().down_origin + local_col);
        for (int token = 0; token < tokens; ++token) {
            const std::size_t row = static_cast<std::size_t>(token) * kExpertHidden + origin;
            float* destination    = y + row;
            const float* partial  = node.partial.data() + row;
            for (int lane = 0; lane < count; ++lane) {
                const float sum   = 0.f + partial[lane];
                destination[lane] = overwrite ? sum : destination[lane] + sum;
            }
        }
    }

    void fold_up_job(Node& node, int job_index) {
        const LocalJob& job      = node.jobs[static_cast<std::size_t>(job_index)];
        const std::size_t stride = fold_stride(row_stride, kExpertHidden);
        float* folded = node.fold_up.data() + static_cast<std::size_t>(job_index) * stride;
        detail::prepare_folded(node.act.data() + static_cast<std::size_t>(job.act_row) * kExpertHidden,
                               node.act_scales.data() +
                                   static_cast<std::size_t>(job.act_row) * (kExpertHidden / 32),
                               job.job.m, kExpertHidden, folded,
                               folded + static_cast<std::size_t>(row_stride) * kExpertHidden);
    }

    void fold_down_job(Node& node, int job_index) {
        const LocalJob& job      = node.jobs[static_cast<std::size_t>(job_index)];
        const std::size_t stride = fold_stride(row_stride, kExpertInter);
        float* folded = node.fold_down.data() + static_cast<std::size_t>(job_index) * stride;
        const std::uint8_t* codes =
            hidden_q.data() + static_cast<std::size_t>(job.hid_row) * kExpertInter;
        const std::uint8_t* scales =
            hidden_s.data() + static_cast<std::size_t>(job.hid_row) * (kExpertInter / 32);
        detail::prepare_folded(codes, scales, job.job.m, kExpertInter, folded,
                               folded + static_cast<std::size_t>(row_stride) * kExpertInter);
    }

    // Tiles stay multiples of 32 (one scale block) and of the 16-column AMX tile.
    static constexpr int kUpTile   = 384;
    static constexpr int kDownTile = 640;

    void plan_tiles(Node& node) {
        node.up_tiles   = 1;
        node.down_tiles = 1;
        const int count = static_cast<int>(node.jobs.size());
        if (node.gathered_cap < count) {
            node.gathered.reset(new std::atomic<int>[static_cast<std::size_t>(count)]);
            node.gathered_cap = count;
        }
        for (int job = 0; job < count; ++job) {
            node.gathered[static_cast<std::size_t>(job)].store(0, std::memory_order_relaxed);
        }
        if (!tile_prefill || count == 0) { return; }
        const int rows = node.jobs.front().local_rows;
        const int cols = node.jobs.front().down_rows;
        for (const LocalJob& job : node.jobs) {
            if (job.local_rows != rows || job.down_rows != cols) { return; }
        }
        if (rows % kUpTile == 0) { node.up_tiles = rows / kUpTile; }
        if (cols % kDownTile == 0) { node.down_tiles = cols / kDownTile; }
    }

    void ensure_gathered(Node& node, int job_index) {
        std::atomic<int>& state = node.gathered[static_cast<std::size_t>(job_index)];
        int expected            = 0;
        if (state.compare_exchange_strong(expected, 1, std::memory_order_acq_rel)) {
            gather_job(node, job_index);
            state.store(2, std::memory_order_release);
            return;
        }
        while (state.load(std::memory_order_acquire) != 2) { relax(); }
    }

    void publish(const ExpertJob* jobs, int job_count, const std::uint16_t* x_bf16, int token_count,
                 float* output) {
        if (jobs == nullptr) { job_count = 0; }
        x      = x_bf16;
        y      = output;
        tokens = token_count;
        for (Node& node : nodes) { node.jobs.clear(); }
        slot_rows.clear();
        int kept_rows   = 0;
        const int low   = index_of(0);
        const int high  = index_of(1);
        const bool pair = low >= 0 && high >= 0;
        const bool avx  = kernel_tier() == ninfer::CpuKernelTier::Avx512;
        int kept        = 0;
        int max_m       = 1;
        bool any_packed = false;
        bool any_stripe = false;
        bool any_half   = false;
        bool any_whole  = false;
        for (int index = 0; index < job_count; ++index) {
            const ExpertJob& job = jobs[index];
            if (job.m <= 0) { continue; }
            if (job.m > kExpertPrefillRows) {
                throw std::invalid_argument("mxfp4 expert m exceeds 512");
            }
            max_m                      = std::max(max_m, job.m);
            const bool packed          = job.weights.cpu_packed != nullptr && avx;
            const bool packed_stripe   = packed && job.weights.cpu_packed_hi != nullptr && pair;
            const bool artifact_stripe = !packed && pair;
            if (packed) { any_packed = true; }
            if (packed_stripe || artifact_stripe) { any_stripe = true; }
            const bool striped = packed_stripe || artifact_stripe;
            if (striped) {
                nodes[static_cast<std::size_t>(low)].jobs.push_back(
                    make_local(job, kept, true, packed, 0));
                nodes[static_cast<std::size_t>(high)].jobs.push_back(
                    make_local(job, kept, true, packed, 1));
            } else {
                int slot = index_of(job.numa_node);
                if (slot < 0) { slot = 0; }
                auto& queue = nodes[static_cast<std::size_t>(slot)].jobs;
                if (!packed && job.weights.w1_codes_hi != nullptr) {
                    queue.push_back(make_local(job, kept, true, false, 0));
                    queue.push_back(make_local(job, kept, true, false, 1));
                    any_half = true;
                } else {
                    queue.push_back(make_local(job, kept, false, packed, 0));
                    any_whole = true;
                }
            }
            slot_rows.push_back(kept_rows);
            kept_rows += job.m;
            ++kept;
        }
        if (any_half && any_whole) {
            throw std::invalid_argument("mxfp4 pool: split and whole experts on one node");
        }
        row_stride     = max_m;
        kept_jobs      = kept;
        batch_striped  = any_stripe && kept > 0;
        prefill        = max_m >= 16 && kept > 0;
        use_amx        = prefill && ninfer::enable_amx();
        use_fold       = avx && kept > 0 && !prefill;
        int up_width   = 32;
        int down_width = 16;
        if (prefill) {
            up_width   = kExpertInter;
            down_width = kExpertHidden;
        }
        for (WorkerScratch& scratch : scratches) { scratch.grow(row_stride, up_width, down_width); }
        if (prefill) {
            for (Node& node : nodes) {
                std::stable_sort(node.jobs.begin(), node.jobs.end(),
                                 [](const LocalJob& a, const LocalJob& b) { return a.job.m > b.job.m; });
                plan_tiles(node);
            }
        }
        if (kept > 0) {
            ensure_hidden(kept_rows);
            ensure_tokens(token_count);
            for (Node& node : nodes) {
                ensure_partial(node, token_count);
                ensure_act(node, assign_rows(node));
                node.up_claim.value.store(0, std::memory_order_relaxed);
                node.down_claim.value.store(0, std::memory_order_relaxed);
            }
        }
        direct_reduce = !prefill && kept > 0 && columns_disjoint();
        (void)any_packed;
        batch_open = true;
        if (profile) {
            wakeup_ns.store(0, std::memory_order_relaxed);
            publish_tsc = __rdtsc();
        }
        const std::uint32_t next = published_epoch.load(std::memory_order_relaxed) + 1;
        published_epoch.store(next, std::memory_order_release);
        for (Node& node : nodes) { node.epoch.value.store(next, std::memory_order_seq_cst); }
        if (parked.load(std::memory_order_seq_cst) != 0) {
            for (Node& node : nodes) { node.epoch.value.notify_all(); }
        }
    }

    // Worker `index` of all workers adds its token slice of every node's partial into y.
    void reduce_slice(int index) {
        if (y == nullptr || tokens <= 0) { return; }
        int start = 0;
        int mine  = 0;
        slice_range(tokens, static_cast<int>(threads.size()), index, start, mine);
        for (int token = start; token < start + mine; ++token) {
            float* destination = y + static_cast<std::size_t>(token) * kExpertHidden;
            const std::size_t row = static_cast<std::size_t>(token) * kExpertHidden;
            for (int lane = 0; lane < kExpertHidden; ++lane) {
                float sum = 0.f;
                for (const Node& node : nodes) { sum += node.partial[row + lane]; }
                destination[lane] = overwrite ? sum : destination[lane] + sum;
            }
        }
    }

    // Each node's workers clear their own node's partial rows before the first barrier.
    void zero_partial(Node& node, int local) {
        int start = 0;
        int mine  = 0;
        slice_range(tokens, node.threads, local, start, mine);
        std::fill_n(node.partial.data() + static_cast<std::size_t>(start) * kExpertHidden,
                    static_cast<std::size_t>(mine) * kExpertHidden, 0.f);
    }

    void mix_slice(const float* gate, const float* up, int count, float route,
                   std::uint16_t* hidden_row) {
        for (int lane = 0; lane < count; ++lane) {
            float g = detail::bf16_to_f32(detail::f32_to_bf16(gate[lane]));
            float u = detail::bf16_to_f32(detail::f32_to_bf16(up[lane]));
            if (u > 10.f) {
                u = 10.f;
            } else if (u < -10.f) {
                u = -10.f;
            }
            if (g > 10.f) { g = 10.f; }
            const float silu = g / (1.f + std::exp(-g));
            hidden_row[lane] = detail::f32_to_bf16(route * silu * u);
        }
    }

    void project_up(Node& node, int job_index, int local_row, WorkerScratch& scratch) {
        const LocalJob& job = node.jobs[static_cast<std::size_t>(job_index)];
        constexpr int count = 32;
        const int m         = job.job.m;
        const std::uint8_t* act =
            node.act.data() + static_cast<std::size_t>(job.act_row) * kExpertHidden;
        const std::uint8_t* scales =
            node.act_scales.data() + static_cast<std::size_t>(job.act_row) * (kExpertHidden / 32);
        if (use_fold && job.packed) {
            const std::size_t stride = fold_stride(row_stride, kExpertHidden);
            const float* folded =
                node.fold_up.data() + static_cast<std::size_t>(job_index) * stride;
            const float* folded_scales =
                folded + static_cast<std::size_t>(row_stride) * kExpertHidden;
            detail::gemm_repacked_prepared(folded, folded_scales, m, kExpertHidden, job.w1,
                                           job.local_rows, local_row, local_row + count,
                                           scratch.gate.data(), count);
            detail::gemm_repacked_prepared(folded, folded_scales, m, kExpertHidden, job.w3,
                                           job.local_rows, local_row, local_row + count,
                                           scratch.up.data(), count);
        } else if (use_fold) {
            const std::size_t stride = fold_stride(row_stride, kExpertHidden);
            const float* folded =
                node.fold_up.data() + static_cast<std::size_t>(job_index) * stride;
            const float* folded_scales =
                folded + static_cast<std::size_t>(row_stride) * kExpertHidden;
            const int n0 = job.up_base + local_row;
            detail::gemm_folded_artifact(folded, folded_scales, m, kExpertHidden, job.c1, job.s1,
                                         n0, n0 + count, scratch.gate.data(), count);
            detail::gemm_folded_artifact(folded, folded_scales, m, kExpertHidden, job.c3, job.s3,
                                         n0, n0 + count, scratch.up.data(), count);
        } else {
            const int n0 = job.up_base + local_row;
            mxfp4_gemm(act, scales, job.c1, job.s1, m, kExpertHidden, n0, n0 + count,
                       scratch.gate.data(), count);
            mxfp4_gemm(act, scales, job.c3, job.s3, m, kExpertHidden, n0, n0 + count,
                       scratch.up.data(), count);
        }
        const int hidden_col = job.row_origin + local_row;
        for (int row = 0; row < m; ++row) {
            const std::size_t at       = static_cast<std::size_t>(job.hid_row + row);
            std::uint16_t* hidden_row = hidden.data() + at * kExpertInter + hidden_col;
            mix_slice(scratch.gate.data() + static_cast<std::size_t>(row) * count,
                      scratch.up.data() + static_cast<std::size_t>(row) * count, count,
                      job.job.route_weight[row], hidden_row);
            act_quant_e4m3_fast(hidden_row, count, hidden_q.data() + at * kExpertInter + hidden_col,
                           hidden_s.data() + at * (kExpertInter / 32) + hidden_col / 32);
        }
    }

    void project_down(Node& node, int job_index, int local_col, WorkerScratch& scratch) {
        const LocalJob& job = node.jobs[static_cast<std::size_t>(job_index)];
        constexpr int count = 16;
        const int m         = job.job.m;
        if (use_fold) {
            const std::size_t stride = fold_stride(row_stride, kExpertInter);
            const float* folded =
                node.fold_down.data() + static_cast<std::size_t>(job_index) * stride;
            const float* folded_scales =
                folded + static_cast<std::size_t>(row_stride) * kExpertInter;
            if (job.packed) {
                detail::gemm_repacked_prepared(folded, folded_scales, m, kExpertInter, job.w2,
                                               job.down_rows, local_col, local_col + count,
                                               scratch.down.data(), count);
            } else {
                const int n0 = job.down_base + local_col;
                detail::gemm_folded_artifact(folded, folded_scales, m, kExpertInter, job.c2,
                                             job.s2, n0, n0 + count, scratch.down.data(), count);
            }
        } else {
            const std::uint8_t* codes =
                hidden_q.data() + static_cast<std::size_t>(job.hid_row) * kExpertInter;
            const std::uint8_t* scales =
                hidden_s.data() + static_cast<std::size_t>(job.hid_row) * (kExpertInter / 32);
            const int n0 = job.down_base + local_col;
            mxfp4_gemm(codes, scales, job.c2, job.s2, m, kExpertInter, n0, n0 + count,
                       scratch.down.data(), count);
        }
        for (int row = 0; row < m; ++row) {
            float* partial = node.partial.data() +
                             static_cast<std::size_t>(job.job.tokens[row]) * kExpertHidden +
                             job.down_origin + local_col;
            const float* projected = scratch.down.data() + static_cast<std::size_t>(row) * count;
            for (int lane = 0; lane < count; ++lane) {
                partial[lane] += detail::bf16_to_f32(detail::f32_to_bf16(projected[lane]));
            }
        }
    }

    void prefill_range(Node& node, int job_index, int tile, WorkerScratch& scratch, bool down) {
        const LocalJob& job = node.jobs[static_cast<std::size_t>(job_index)];
        const int m         = job.job.m;
        const std::uint8_t* act =
            node.act.data() + static_cast<std::size_t>(job.act_row) * kExpertHidden;
        const std::uint8_t* scales =
            node.act_scales.data() + static_cast<std::size_t>(job.act_row) * (kExpertHidden / 32);
        if (!down) {
            const int width = job.local_rows / node.up_tiles;
            const int n0    = job.row_origin + tile * width;
            const int w0    = job.up_base + tile * width;
            auto gemm = [&](const std::uint8_t* codes, const std::uint8_t* wscale, float* dest) {
                if (!(use_amx && detail::gemm_amx(act, scales, codes, wscale, m, kExpertHidden, w0,
                                                  w0 + width, dest, width))) {
                    mxfp4_gemm(act, scales, codes, wscale, m, kExpertHidden, w0, w0 + width, dest,
                               width);
                }
            };
            gemm(job.c1, job.s1, scratch.gate.data());
            gemm(job.c3, job.s3, scratch.up.data());
            for (int row = 0; row < m; ++row) {
                const std::size_t at       = static_cast<std::size_t>(job.hid_row + row);
                std::uint16_t* hidden_row = hidden.data() + at * kExpertInter + n0;
                mix_slice(scratch.gate.data() + static_cast<std::size_t>(row) * width,
                          scratch.up.data() + static_cast<std::size_t>(row) * width, width,
                          job.job.route_weight[row], hidden_row);
                act_quant_e4m3_fast(hidden_row, width, hidden_q.data() + at * kExpertInter + n0,
                               hidden_s.data() + at * (kExpertInter / 32) + n0 / 32);
            }
            return;
        }
        const int width = job.down_rows / node.down_tiles;
        const int n0    = job.down_origin + tile * width;
        const int w0    = job.down_base + tile * width;
        const std::uint8_t* codes =
            hidden_q.data() + static_cast<std::size_t>(job.hid_row) * kExpertInter;
        const std::uint8_t* hscales =
            hidden_s.data() + static_cast<std::size_t>(job.hid_row) * (kExpertInter / 32);
        if (!(use_amx && detail::gemm_amx(codes, hscales, job.c2, job.s2, m, kExpertInter, w0,
                                          w0 + width, scratch.down.data(), width))) {
            mxfp4_gemm(codes, hscales, job.c2, job.s2, m, kExpertInter, w0, w0 + width,
                       scratch.down.data(), width);
        }
        for (int row = 0; row < m; ++row) {
            const int token = job.job.tokens[row];
            float* partial =
                node.partial.data() + static_cast<std::size_t>(token) * kExpertHidden + n0;
            const float* projected = scratch.down.data() + static_cast<std::size_t>(row) * width;
            auto& lock             = node.token_locks[static_cast<std::size_t>(token & 63)].flag;
            while (lock.test_and_set(std::memory_order_acquire)) {}
            for (int lane = 0; lane < width; ++lane) {
                partial[lane] += detail::bf16_to_f32(detail::f32_to_bf16(projected[lane]));
            }
            lock.clear(std::memory_order_release);
        }
    }

    // Claims (job, tile) tickets in job order, largest job first.
    void prefill_phase(Node& node, WorkerScratch& scratch, bool down, WorkerSample& sample) {
        const int tiles   = down ? node.down_tiles : node.up_tiles;
        const int tickets = static_cast<int>(node.jobs.size()) * tiles;
        Counter& claim    = down ? node.down_claim : node.up_claim;
        for (;;) {
            const int ticket = claim.value.fetch_add(1, std::memory_order_relaxed);
            if (ticket >= tickets || stop.load(std::memory_order_acquire)) { break; }
            const int job = ticket / tiles;
            if (!down) { ensure_gathered(node, job); }
            timed_prefill(node, job, ticket % tiles, scratch, down, sample);
        }
    }

    void timed_prefill(Node& node, int job_index, int tile, WorkerScratch& scratch, bool down,
                       WorkerSample& sample) {
        std::uint64_t start = 0;
        if (profile) {
            _mm_lfence();
            start = __rdtsc();
        }
        prefill_range(node, job_index, tile, scratch, down);
        if (profile) {
            _mm_lfence();
            sample.busy_tsc += __rdtsc() - start;
        }
    }

    void phase_up(Node& node, WorkerScratch& scratch, WorkerSample& sample) {
        if (node.jobs.empty()) { return; }
        const int blocks = node.jobs.front().local_rows >> 5;
        const int jobs   = static_cast<int>(node.jobs.size());
        const int total  = jobs * blocks;
        while (!stop.load(std::memory_order_acquire)) {
            const int ticket = node.up_claim.value.fetch_add(1, std::memory_order_relaxed);
            if (ticket >= total) { break; }
            const int job = ticket / blocks;
            const int row = (ticket - job * blocks) << 5;
            if (profile) { sample.up_groups += 4; }
            std::uint64_t start = 0;
            if (profile) {
                _mm_lfence();
                start = __rdtsc();
            }
            project_up(node, job, row, scratch);
            if (profile) {
                _mm_lfence();
                sample.busy_tsc += __rdtsc() - start;
            }
        }
    }

    void phase_down(Node& node, int local, WorkerScratch& scratch, WorkerSample& sample) {
        if (node.jobs.empty()) { return; }
        const int blocks = node.jobs.front().down_rows >> 4;
        const int jobs   = static_cast<int>(node.jobs.size());
        auto run_block   = [&](int block) {
            const int col = block << 4;
            if (profile) { sample.down_groups += 2; }
            std::uint64_t start = 0;
            if (profile) {
                _mm_lfence();
                start = __rdtsc();
            }
            for (int job = 0; job < jobs; ++job) { project_down(node, job, col, scratch); }
            if (direct_reduce) { write_columns(node, col, 16); }
            if (profile) {
                _mm_lfence();
                sample.busy_tsc += __rdtsc() - start;
            }
        };
        if (static_down) {
            int start = 0;
            int mine  = 0;
            slice_range(blocks, node.threads, local, start, mine);
            for (int block = 0; block < mine; ++block) { run_block(start + block); }
            return;
        }
        while (!stop.load(std::memory_order_acquire)) {
            const int ticket = node.down_claim.value.fetch_add(1, std::memory_order_relaxed);
            if (ticket >= blocks) { break; }
            run_block(ticket);
        }
    }

    bool wait_slots(Node& node, std::uint32_t mark) {
        for (int index = 0; index < node.threads; ++index) {
            while (node.slots[static_cast<std::size_t>(index)].phase.load(
                       std::memory_order_acquire) < mark) {
                if (stop.load(std::memory_order_acquire)) { return false; }
                relax();
            }
        }
        return true;
    }

    void handshake(int node_index, std::uint32_t mark) {
        if (nodes.size() < 2) { return; }
        cross_line[node_index].value.store(mark, std::memory_order_release);
        const int other = node_index ^ 1;
        // Marks only rise, so the other node may already be at a later one.
        while (cross_line[other].value.load(std::memory_order_acquire) < mark) {
            if (stop.load(std::memory_order_acquire)) { return; }
            relax();
        }
    }

    // Every worker stores its slot, then the leader publishes `step` after the optional
    // cross-node handshake. Followers spin on that one line.
    void advance(Node& node, int node_index, int local, std::uint32_t mark, bool cross,
                 WorkerSample* sample) {
        node.slots[static_cast<std::size_t>(local)].phase.store(mark, std::memory_order_release);
        std::uint64_t start = 0;
        if (profile && sample != nullptr) {
            _mm_lfence();
            start = __rdtsc();
        }
        if (local == 0) {
            if (!wait_slots(node, mark)) { return; }
            if (cross) { handshake(node_index, mark); }
            node.step.value.store(mark, std::memory_order_release);
        } else {
            while (node.step.value.load(std::memory_order_acquire) < mark) {
                if (stop.load(std::memory_order_acquire)) { return; }
                relax();
            }
        }
        if (profile && sample != nullptr) {
            _mm_lfence();
            sample->barrier_tsc += __rdtsc() - start;
        }
    }

    void quant_slice(int local, int threads) {
        int start = 0;
        int mine  = 0;
        slice_range(tokens, threads, local, start, mine);
        for (int token = 0; token < mine; ++token) { quantize_token(start + token); }
    }

    std::uint32_t wait_epoch(Node& node, std::uint32_t seen, WorkerSample& sample) {
        int spins           = 0;
        std::uint64_t start = 0;
        std::uint64_t last  = 0;
        sample.spin_gap_tsc = 0;
        sample.parked       = false;
        while (!stop.load(std::memory_order_acquire)) {
            const std::uint32_t current = node.epoch.value.load(std::memory_order_acquire);
            if (current != seen) {
                if (profile && last != 0) {
                    sample.spin_gap_tsc = std::max(sample.spin_gap_tsc, __rdtsc() - last);
                }
                return current;
            }
            relax();
            if ((++spins & 4095) != 0) { continue; }
            const std::uint64_t now = __rdtsc();
            if (profile && last != 0) { sample.spin_gap_tsc = std::max(sample.spin_gap_tsc, now - last); }
            last = now;
            if (start == 0) {
                start = now;
                continue;
            }
            if (now - start >= idle_ticks) {
                sample.parked = true;
                parked.fetch_add(1, std::memory_order_seq_cst);
                while (node.epoch.value.load(std::memory_order_seq_cst) == seen &&
                       !stop.load(std::memory_order_seq_cst)) {
                    node.epoch.value.wait(seen);
                }
                parked.fetch_sub(1, std::memory_order_seq_cst);
            }
        }
        return node.epoch.value.load(std::memory_order_acquire);
    }

    void worker_main(std::size_t index) {
        ninfer::pin_current_thread(slots[index]);
        const int node_index   = owners[index];
        Node& node             = nodes[static_cast<std::size_t>(node_index)];
        const int local        = locals[index];
        WorkerScratch& scratch = scratches[index];
        WorkerSample& sample   = samples[index];
        sample.node            = node.id;
        std::uint32_t seen     = 0;
        while (!stop.load(std::memory_order_acquire)) {
            seen = wait_epoch(node, seen, sample);
            if (stop.load(std::memory_order_acquire)) { break; }
            sample.busy_tsc    = 0;
            sample.barrier_tsc = 0;
            sample.up_groups   = 0;
            sample.down_groups = 0;
            if (profile) {
                sample.start_tsc = __rdtsc();
                std::fill(std::begin(sample.mark_tsc), std::end(sample.mark_tsc), std::uint64_t{0});
            }
            // Stages rise within a batch: node.step only moves forward.
            constexpr int kQuantStage  = 1;
            constexpr int kGatherStage = 2;
            constexpr int kUpStage     = 3;
            constexpr int kFoldStage   = 4;
            constexpr int kReduceStage = 5;
            constexpr int kDoneStage   = 6;
            auto finish = [&] {
                if (profile) { sample.finish_tsc = __rdtsc(); }
                node.slots[static_cast<std::size_t>(local)].phase.store(stage_tag(seen, kDoneStage),
                                                                        std::memory_order_release);
                if (local == 0) {
                    wait_slots(node, stage_tag(seen, kDoneStage));
                    node.done_flag.value.store(seen, std::memory_order_release);
                }
            };
            if (kept_jobs <= 0) {
                finish();
                continue;
            }
            zero_partial(node, local);
            if (prefill) {
                quant_slice(static_cast<int>(index), static_cast<int>(threads.size()));
                mark(sample, 0);
                advance(node, node_index, local, stage_tag(seen, kQuantStage), nodes.size() > 1, &sample);
                mark(sample, 1);
                if (stop.load(std::memory_order_acquire)) { break; }
            }
            const bool cross = batch_striped && nodes.size() > 1;
            if (!node.jobs.empty() || cross) {
                if (!compute(node, node_index, local, seen, cross, scratch, sample, kGatherStage, kUpStage,
                             kFoldStage)) {
                    break;
                }
            }
            if (!direct_reduce) {
                advance(node, node_index, local, stage_tag(seen, kReduceStage), nodes.size() > 1, &sample);
                mark(sample, 5);
                if (stop.load(std::memory_order_acquire)) { break; }
                reduce_slice(static_cast<int>(index));
            }
            finish();
        }
    }

    // Up, the optional fold, and down for one node. False when the pool is stopping.
    bool compute(Node& node, int node_index, int local, std::uint32_t seen, bool cross, WorkerScratch& scratch,
                 WorkerSample& sample, int gather_stage, int up_stage, int fold_stage) {
        const auto stopping = [&] { return stop.load(std::memory_order_acquire); };
        if (prefill) {
            prefill_phase(node, scratch, false, sample);
            mark(sample, 2);
        } else {
            // Decode gathers (and folds) on the workers so submit does no per-job work.
            int start = 0;
            int mine  = 0;
            slice_range(static_cast<int>(node.jobs.size()), node.threads, local, start, mine);
            for (int job = start; job < start + mine; ++job) {
                quant_job(node, job);
                if (use_fold) { fold_up_job(node, job); }
            }
            advance(node, node_index, local, stage_tag(seen, gather_stage), false, &sample);
            if (stopping()) { return false; }
            phase_up(node, scratch, sample);
        }
        if (stopping()) { return false; }
        advance(node, node_index, local, stage_tag(seen, up_stage), cross, &sample);
        mark(sample, 3);
        if (stopping()) { return false; }
        if (use_fold) {
            int start = 0;
            int mine  = 0;
            slice_range(static_cast<int>(node.jobs.size()), node.threads, local, start, mine);
            for (int job = 0; job < mine; ++job) { fold_down_job(node, start + job); }
            advance(node, node_index, local, stage_tag(seen, fold_stage), false, &sample);
            if (stopping()) { return false; }
        }
        if (prefill) {
            prefill_phase(node, scratch, true, sample);
            mark(sample, 4);
        } else {
            phase_down(node, local, scratch, sample);
        }
        return !stopping();
    }

    void mark(WorkerSample& sample, int edge) const {
        if (profile) { sample.mark_tsc[edge] = __rdtsc(); }
    }

    bool batch_done() const {
        const std::uint32_t expect = published_epoch.load(std::memory_order_acquire);
        if (expect == 0) { return true; }
        for (const Node& node : nodes) {
            if (node.done_flag.value.load(std::memory_order_acquire) != expect) { return false; }
        }
        return true;
    }

    std::vector<Node> nodes;
    std::vector<ninfer::CpuSlot> slots;
    std::vector<int> owners;
    std::vector<int> locals;
    std::vector<WorkerScratch> scratches;
    std::vector<WorkerSample> samples;
    std::vector<std::thread> threads;
    std::vector<std::uint16_t> hidden;
    std::vector<std::uint8_t> hidden_q;
    std::vector<std::uint8_t> hidden_s;
    std::vector<std::uint8_t> token_q;
    std::vector<std::uint8_t> token_s;
    Line cross_line[2];
    std::mutex control;
    std::atomic<bool> stop{false};
    std::atomic<std::uint32_t> published_epoch{0};
    std::atomic<std::uint64_t> wakeup_ns{0};
    std::atomic<int> parked{0};
    std::chrono::microseconds idle;
    std::uint64_t idle_ticks = 1;
    const std::uint16_t* x   = nullptr;
    float* y                 = nullptr;
    int tokens               = 0;
    std::vector<int> slot_rows;
    int row_stride           = 8;
    int kept_jobs            = 0;
    bool batch_open          = false;
    bool batch_striped       = false;
    bool prefill             = false;
    bool use_amx             = false;
    bool use_fold            = false;
    bool direct_reduce       = false;
    bool profile             = false;
    bool static_down         = true;
    bool tile_prefill        = true;
    bool overwrite           = false;
    std::uint64_t publish_tsc = 0;
};

std::vector<ninfer::CpuSlot> node_worker_slots(int numa_node, int threads_per_node) {
    std::vector<ninfer::CpuSlot> assigned = ninfer::numa_node_cores(numa_node);
    if (threads_per_node > 0 && threads_per_node < static_cast<int>(assigned.size())) {
        assigned.resize(static_cast<std::size_t>(threads_per_node));
        return assigned;
    }
    if (threads_per_node <= static_cast<int>(assigned.size())) { return assigned; }
    const std::vector<ninfer::CpuSlot> logical = ninfer::numa_node_logical_processors(numa_node);
    for (const ninfer::CpuSlot& slot : logical) {
        if (static_cast<int>(assigned.size()) >= threads_per_node) { break; }
        bool seen = false;
        for (const ninfer::CpuSlot& have : assigned) {
            if (have.group == slot.group && have.mask == slot.mask) {
                seen = true;
                break;
            }
        }
        if (!seen) { assigned.push_back(slot); }
    }
    return assigned;
}

ExpertCpuPool::ExpertCpuPool(int threads_per_node, std::chrono::microseconds idle_spin)
    : ExpertCpuPool(ExpertPoolConfig{threads_per_node, 0, idle_spin}) {}

ExpertCpuPool::ExpertCpuPool(ExpertPoolConfig config)
    : impl_(std::make_unique<Impl>(std::move(config))) {}

ExpertCpuPool::~ExpertCpuPool() = default;

void ExpertCpuPool::submit(const ExpertJob* jobs, int job_count, const std::uint16_t* x_bf16,
                           int token_count, float* y, bool overwrite) {
    if (impl_->batch_open) { wait(); }
    std::lock_guard lock(impl_->control);
    if (impl_->stop.load(std::memory_order_acquire)) { return; }
    impl_->overwrite = overwrite;
    impl_->publish(jobs, job_count, x_bf16, token_count, y);
}

void ExpertCpuPool::wait() {
    while (!impl_->batch_done() && !impl_->stop.load(std::memory_order_acquire)) { relax(); }
    std::lock_guard lock(impl_->control);
    impl_->batch_open = false;
}

int ExpertCpuPool::worker_count() const noexcept { return static_cast<int>(impl_->threads.size()); }

std::uint64_t ExpertCpuPool::last_wakeup_ns() const noexcept {
    return impl_->wakeup_ns.load(std::memory_order_relaxed);
}

int ExpertCpuPool::copy_worker_samples(WorkerSample* out, int capacity) const noexcept {
    if (out == nullptr || capacity <= 0) { return 0; }
    const int count = std::min(capacity, static_cast<int>(impl_->samples.size()));
    const std::uint64_t base = impl_->publish_tsc;
    for (int index = 0; index < count; ++index) {
        WorkerSample sample = impl_->samples[static_cast<std::size_t>(index)];
        sample.start_tsc  = sample.start_tsc > base ? sample.start_tsc - base : 0;
        sample.finish_tsc = sample.finish_tsc > base ? sample.finish_tsc - base : 0;
        for (std::uint64_t& edge : sample.mark_tsc) { edge = edge > base ? edge - base : 0; }
        out[index]        = sample;
    }
    return count;
}

} // namespace ninfer::ops::mxcpu
