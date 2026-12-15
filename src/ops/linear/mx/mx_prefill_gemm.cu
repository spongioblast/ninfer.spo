#include "ops/linear/mx/mx_prefill_gemm.cuh"

#include "core/device.h"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/linear/mx/mx_codec.cuh"

namespace ninfer::ops::mx {
namespace {

constexpr int kBM      = 128;
constexpr int kBN      = 128;
constexpr int kBK      = 128;
constexpr int kStages  = 3;
constexpr int kWarpsM  = 8;
constexpr int kWarpsN  = 2;
constexpr int kThreads = (kWarpsM * kWarpsN) << 5;
constexpr int kWM      = kBM / kWarpsM;
constexpr int kWN      = kBN / kWarpsN;
constexpr int kMT      = kWM / 16;
constexpr int kNT      = kWN / 8;
constexpr int kMask    = (kBK >> 4) - 1;
constexpr int kABytes  = kStages * kBM * kBK;
constexpr int kBBytes  = kStages * kBN * kBK;
constexpr int kSBytes  = kStages * 4 * (kBM + kBN);
constexpr int kSmem    = kABytes + kBBytes + kSBytes;

static_assert(kMT == 1 && kNT == 8, "accumulator footprint is sized for this tile");
static_assert(kSmem <= 99 * 1024, "SM120 opt-in shared memory");
static_assert(kSmem % 16 == 0, "shared tile stays 16-byte aligned");

struct GemmArgs {
    const std::uint8_t* q;
    const std::uint8_t* s;
    const std::uint8_t* codes;
    const std::uint8_t* scales;
    void* out;
    int m;
    int n;
    int k;
    int groups;
    std::int64_t ldo;
    int bf16;
};

__device__ __forceinline__ int swizzle_byte(int row, int logical) {
    const int segment = logical >> 4;
    const int within  = logical & 15;
    return ((segment ^ (row & kMask)) << 4) + within;
}

__device__ __forceinline__ void store_cs(void* out, std::int64_t ldo, int row, int col, float value,
                                         int bf16) {
    if (bf16) {
        auto* ptr = reinterpret_cast<__nv_bfloat16*>(out) +
                    static_cast<std::int64_t>(row) * ldo + col;
        const unsigned short bits = static_cast<unsigned short>(__bfloat16_as_ushort(__float2bfloat16(value)));
        asm volatile("st.global.cs.u16 [%0], %1;" ::"l"(ptr), "h"(bits));
    } else {
        auto* ptr =
            reinterpret_cast<float*>(out) + static_cast<std::int64_t>(row) * ldo + col;
        asm volatile("st.global.cs.f32 [%0], %1;" ::"l"(ptr), "f"(value));
    }
}

// Four E2M1 nibbles in the low 16 bits become four E4M3 bytes.
__device__ __forceinline__ unsigned expand_nibbles(unsigned packed) {
    unsigned mag  = 0;
    unsigned sign = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned nib = (packed >> (4 * i)) & 0xfu;
        mag |= (nib & 7u) << (4 * i);
        sign |= ((nib & 8u) << 4) << (8 * i);
    }
    return __byte_perm(0x3c383000u, 0x4c484440u, mag) | sign;
}

__device__ __forceinline__ void expand16(uint4 in, uint4& lo, uint4& hi) {
    const unsigned word[4] = {in.x, in.y, in.z, in.w};
    unsigned out[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[2 * i]     = expand_nibbles(word[i] & 0xffffu);
        out[2 * i + 1] = expand_nibbles(word[i] >> 16);
    }
    lo = make_uint4(out[0], out[1], out[2], out[3]);
    hi = make_uint4(out[4], out[5], out[6], out[7]);
}

__device__ __forceinline__ void st16(void* ptr, uint4 value) {
    *reinterpret_cast<uint4*>(ptr) = value;
}

__device__ __forceinline__ void scatter_scales(unsigned packed, std::uint8_t* dst, int stride,
                                               int index) {
#pragma unroll
    for (int step = 0; step < 4; ++step)
        dst[step * stride + index] = static_cast<std::uint8_t>(packed >> (8 * step));
}

template <bool Fp4>
__device__ void load_stage(int stage, int k_tile, int m0, int n0, int group, const GemmArgs& args,
                           std::uint8_t* as, std::uint8_t* bs, std::uint8_t* scales, int use_packed,
                           uint4 packed) {
    constexpr int kChunks = kBK >> 4;
    const int tid         = static_cast<int>(threadIdx.x);
    const int k0          = k_tile * kBK;
    const int kb_count    = args.k >> 5;
    const int q_stride    = args.groups * args.k;
    const int s_stride    = args.groups * kb_count;
    const int k_bias      = group * args.k;
    const int scale_col   = group * kb_count + k_tile * 4;
    auto* a_stage         = as + stage * kBM * kBK;
    auto* b_stage         = bs + stage * kBN * kBK;
    auto* a_sc            = scales + stage * 4 * kBM;
    auto* b_sc            = scales + kStages * 4 * kBM + stage * 4 * kBN;

    for (int item = tid; item < kBM * kChunks; item += kThreads) {
        const int row     = item / kChunks;
        const int chunk   = item - row * kChunks;
        const int logical = chunk << 4;
        const int grow    = m0 + row;
        const bool valid  = grow < args.m;
        const std::uint8_t* src =
            valid ? args.q + static_cast<std::int64_t>(grow) * q_stride + k_bias + k0 + logical
                  : args.q;
        ninfer::ops::cp_async_zfill<16, ninfer::ops::Cache::ca>(
            a_stage + row * kBK + swizzle_byte(row, logical), src, valid ? 16 : 0);
    }

    if constexpr (!Fp4) {
        for (int item = tid; item < kBN * kChunks; item += kThreads) {
            const int row     = item / kChunks;
            const int chunk   = item - row * kChunks;
            const int logical = chunk << 4;
            const int gcol    = n0 + row;
            const bool valid  = gcol < args.n;
            const std::int64_t global = static_cast<std::int64_t>(group) * args.n + gcol;
            const std::uint8_t* src =
                valid ? args.codes + global * args.k + k0 + logical : args.codes;
            ninfer::ops::cp_async_zfill<16, ninfer::ops::Cache::cg>(
                b_stage + row * kBK + swizzle_byte(row, logical), src, valid ? 16 : 0);
        }
    } else {
        const int row   = tid >> 2;
        const int chunk = tid & 3;
        const int gcol  = n0 + row;
        uint4 nibbles   = packed;
        if (!use_packed) {
            nibbles = make_uint4(0, 0, 0, 0);
            if (row < kBN && gcol < args.n) {
                const std::int64_t global = static_cast<std::int64_t>(group) * args.n + gcol;
                nibbles = ld_cs_v4(args.codes + global * (args.k >> 1) + (k0 >> 1) + chunk * 16);
            }
        }
        uint4 lo, hi;
        expand16(nibbles, lo, hi);
        if (row < kBN) {
            const int base = chunk << 5;
            st16(b_stage + row * kBK + swizzle_byte(row, base), lo);
            st16(b_stage + row * kBK + swizzle_byte(row, base + 16), hi);
        }
    }

    for (int row = tid; row < kBM; row += kThreads) {
        unsigned packed = 0x7f7f7f7fu;
        const int grow  = m0 + row;
        if (grow < args.m) {
            packed = *reinterpret_cast<const unsigned*>(args.s +
                                                        static_cast<std::int64_t>(grow) * s_stride +
                                                        scale_col);
        }
        scatter_scales(packed, a_sc, kBM, row);
    }
    for (int col = tid; col < kBN; col += kThreads) {
        unsigned packed = 0x7f7f7f7fu;
        const int gcol  = n0 + col;
        if (gcol < args.n) {
            if constexpr (Fp4) {
                const std::int64_t global = static_cast<std::int64_t>(group) * args.n + gcol;
                packed                    = *reinterpret_cast<const unsigned*>(
                    args.scales + global * kb_count + k_tile * 4);
            } else {
                const std::int64_t global = static_cast<std::int64_t>(group) * args.n + (gcol & ~31);
                packed = *reinterpret_cast<const unsigned*>(
                    args.scales + (global >> 5) * kb_count + k_tile * 4);
            }
        }
        scatter_scales(packed, b_sc, kBN, col);
    }
    ninfer::ops::cp_commit();
}

template <int MT, int NT>
__device__ void consume_stage(const std::uint8_t* a_stage, const std::uint8_t* b_stage,
                              const std::uint8_t* a_sc, const std::uint8_t* b_sc, int warp_m,
                              int warp_n, int lane, int m0, int n0, int m, int n,
                              float (&acc)[MT][NT][4]) {
    const int a_matrix     = lane >> 3;
    const int a_row_offset = (lane & 7) + ((a_matrix & 1) << 3);
    const int a_col_byte   = (a_matrix >> 1) << 4;
    const int b_row_offset = lane & 7;
    const int b_col_byte   = ((lane >> 3) & 1) << 4;
    const int grp          = lane >> 2;
    const int tig          = lane & 3;

#pragma unroll
    for (int step = 0; step < 4; ++step) {
        unsigned a_frag[MT][4];
        unsigned b_frag[NT][2];
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            const int row     = warp_m * kWM + mi * 16 + a_row_offset;
            const int logical = step * 32 + a_col_byte;
            ninfer::ops::ldmatrix_x4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                                     ninfer::ops::smem_addr(a_stage + row * kBK +
                                                            swizzle_byte(row, logical)));
        }
#pragma unroll
        for (int ni = 0; ni < NT; ++ni) {
            const int row     = warp_n * kWN + ni * 8 + b_row_offset;
            const int logical = step * 32 + b_col_byte;
            ninfer::ops::ldmatrix_x2(
                b_frag[ni][0], b_frag[ni][1],
                ninfer::ops::smem_addr(b_stage + row * kBK + swizzle_byte(row, logical)));
        }
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                unsigned sfa = 0x7fu;
                unsigned sfb = 0x7fu;
                if (tig < 2) {
                    const int local = tig == 0 ? grp : grp + 8;
                    const int row   = warp_m * kWM + mi * 16 + local;
                    if (m0 + row < m) sfa = a_sc[step * kBM + row];
                }
                if (tig == 0) {
                    const int col = warp_n * kWN + ni * 8 + grp;
                    if (n0 + col < n) sfb = b_sc[step * kBN + col];
                }
                ninfer::ops::mma_mxfp8_e4m3_scaled(
                    acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3], a_frag[mi][0],
                    a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], b_frag[ni][0], b_frag[ni][1], sfa,
                    0, 0, sfb, 0, 0);
            }
        }
    }
}

template <bool Fp4>
__global__ void __launch_bounds__(kThreads, 1)
    mx_prefill_kernel(GemmArgs args) {
    extern __shared__ __align__(16) char shared[];
    auto* as     = reinterpret_cast<std::uint8_t*>(shared);
    auto* bs     = as + kABytes;
    auto* scales = bs + kBBytes;

    const int group = static_cast<int>(blockIdx.z);
    const int m0    = static_cast<int>(blockIdx.y) * kBM;
    const int n0    = static_cast<int>(blockIdx.x) * kBN;
    const int tid   = static_cast<int>(threadIdx.x);
    const int lane  = tid & 31;
    const int warp  = tid >> 5;
    const int warp_m = warp % kWarpsM;
    const int warp_n = warp / kWarpsM;
    const int k_tiles = args.k / kBK;
    const int prime   = k_tiles < kStages ? k_tiles : kStages;

    float acc[kMT][kNT][4];
    float carry[kMT][kNT][4];
#pragma unroll
    for (int mi = 0; mi < kMT; ++mi)
#pragma unroll
        for (int ni = 0; ni < kNT; ++ni)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                acc[mi][ni][c]   = 0.f;
                carry[mi][ni][c] = 0.f;
            }

    if (prime <= 0 || group >= args.groups) return;

#pragma unroll
    for (int stage = 0; stage < kStages; ++stage) {
        if (stage < prime)
            load_stage<Fp4>(stage, stage, m0, n0, group, args, as, bs, scales, 0,
                            make_uint4(0, 0, 0, 0));
    }

#pragma unroll 1
    for (int k_tile = 0; k_tile < k_tiles; ++k_tile) {
        const int stage = k_tile - (k_tile / kStages) * kStages;
        const int next  = k_tile + kStages;
        uint4 ahead     = make_uint4(0, 0, 0, 0);
        if constexpr (Fp4) {
            if (next < k_tiles) {
                const int row   = tid >> 2;
                const int chunk = tid & 3;
                const int gcol  = n0 + row;
                if (gcol < args.n) {
                    const std::int64_t global = static_cast<std::int64_t>(group) * args.n + gcol;
                    const int k_byte          = (next * kBK) >> 1;
                    ahead = ld_cs_v4(args.codes + global * (args.k >> 1) + k_byte + chunk * 16);
                }
            }
        }
        if (k_tile + kStages <= k_tiles)
            ninfer::ops::cp_wait<kStages - 1>();
        else
            ninfer::ops::cp_wait<0>();
        __syncthreads();

        auto* a_sc = scales + stage * 4 * kBM;
        auto* b_sc = scales + kStages * 4 * kBM + stage * 4 * kBN;
        consume_stage<kMT, kNT>(as + stage * kBM * kBK, bs + stage * kBN * kBK, a_sc, b_sc, warp_m,
                                warp_n, lane, m0, n0, args.m, args.n, acc);

        if ((k_tile & 3) == 3) {
#pragma unroll
            for (int mi = 0; mi < kMT; ++mi)
#pragma unroll
                for (int ni = 0; ni < kNT; ++ni)
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        carry[mi][ni][c] += acc[mi][ni][c];
                        acc[mi][ni][c] = 0.f;
                    }
        }
        __syncthreads();
        if (next < k_tiles)
            load_stage<Fp4>(stage, next, m0, n0, group, args, as, bs, scales, Fp4 ? 1 : 0, ahead);
    }

#pragma unroll
    for (int mi = 0; mi < kMT; ++mi)
#pragma unroll
        for (int ni = 0; ni < kNT; ++ni)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[mi][ni][c] += carry[mi][ni][c];

    __syncthreads();
    float* tile     = reinterpret_cast<float*>(shared);
    const int acc_m = lane >> 2;
    const int acc_n = (lane & 3) << 1;
#pragma unroll
    for (int mi = 0; mi < kMT; ++mi) {
#pragma unroll
        for (int ni = 0; ni < kNT; ++ni) {
            const int r  = warp_m * kWM + mi * 16 + acc_m;
            const int c  = warp_n * kWN + ni * 8 + acc_n;
            tile[r * kBN + c]         = acc[mi][ni][0];
            tile[r * kBN + c + 1]     = acc[mi][ni][1];
            tile[(r + 8) * kBN + c]     = acc[mi][ni][2];
            tile[(r + 8) * kBN + c + 1] = acc[mi][ni][3];
        }
    }
    __syncthreads();

    if (args.bf16) {
        constexpr int kVec = (kBM * kBN) >> 3;
        for (int item = tid; item < kVec; item += kThreads) {
            const int elem = item << 3;
            const int row  = elem >> 7;
            const int col  = elem & 127;
            const int grow = m0 + row;
            const int gcol = n0 + col;
            if (grow >= args.m || gcol >= args.n) continue;
            const float* src = tile + elem;
            unsigned p0 = ninfer::ops::pack_bf16x2(src[0], src[1]);
            unsigned p1 = ninfer::ops::pack_bf16x2(src[2], src[3]);
            unsigned p2 = ninfer::ops::pack_bf16x2(src[4], src[5]);
            unsigned p3 = ninfer::ops::pack_bf16x2(src[6], src[7]);
            auto* dst = reinterpret_cast<__nv_bfloat16*>(args.out) +
                        static_cast<std::int64_t>(grow) * args.ldo + group * args.n + gcol;
            const int tail = args.n - gcol;
            const bool aligned =
                (reinterpret_cast<std::uintptr_t>(dst) & 15u) == 0;
            if (tail >= 8 && aligned) {
                asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(dst), "r"(p0),
                             "r"(p1), "r"(p2), "r"(p3));
            } else {
                unsigned parts[4] = {p0, p1, p2, p3};
                const int count   = tail < 8 ? tail : 8;
                for (int i = 0; i < count; ++i) {
                    const unsigned short bits =
                        static_cast<unsigned short>((parts[i >> 1] >> (16 * (i & 1))) & 0xffffu);
                    asm volatile("st.global.cs.u16 [%0], %1;" ::"l"(dst + i), "h"(bits));
                }
            }
        }
    } else {
        constexpr int kVec = (kBM * kBN) >> 2;
        for (int item = tid; item < kVec; item += kThreads) {
            const int elem = item << 2;
            const int row  = elem >> 7;
            const int col  = elem & 127;
            const int grow = m0 + row;
            const int gcol = n0 + col;
            if (grow >= args.m || gcol >= args.n) continue;
            auto* dst = reinterpret_cast<float*>(args.out) +
                        static_cast<std::int64_t>(grow) * args.ldo + group * args.n + gcol;
            const float* src = tile + elem;
            const int tail   = args.n - gcol;
            const bool aligned = (reinterpret_cast<std::uintptr_t>(dst) & 15u) == 0;
            if (tail >= 4 && aligned) {
                const float f0 = src[0], f1 = src[1], f2 = src[2], f3 = src[3];
                asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(dst), "f"(f0),
                             "f"(f1), "f"(f2), "f"(f3));
            } else {
                const int count = tail < 4 ? tail : 4;
                for (int i = 0; i < count; ++i)
                    asm volatile("st.global.cs.f32 [%0], %1;" ::"l"(dst + i), "f"(src[i]));
            }
        }
    }
}

template <bool Fp4>
void launch_typed(const LinearSpec& spec) {
    static const int ready = [] {
        auto* fn = mx_prefill_kernel<Fp4>;
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        return 1;
    }();
    (void)ready;
    GemmArgs args;
    args.q      = spec.q;
    args.s      = spec.s;
    args.codes  = spec.w_codes;
    args.scales = spec.w_scales;
    args.out    = spec.out;
    args.m      = spec.m;
    args.n      = spec.n;
    args.k      = spec.k;
    args.groups = spec.groups;
    args.ldo    = spec.ldo;
    args.bf16   = spec.dtype == OutDType::BF16 ? 1 : 0;
    const dim3 grid((spec.n + kBN - 1) / kBN, (spec.m + kBM - 1) / kBM, spec.groups);
    mx_prefill_kernel<Fp4><<<grid, kThreads, kSmem, spec.stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

bool mx_prefill_covers(const LinearSpec& spec) {
    return spec.m >= 32 && spec.n > 0 && spec.k >= kBK && (spec.k % kBK) == 0 && spec.groups > 0 &&
           spec.q != nullptr && spec.w_codes != nullptr;
}

void launch_mx_prefill(const LinearSpec& spec) {
    if (!mx_prefill_covers(spec)) return;
    if (spec.fp4)
        launch_typed<true>(spec);
    else
        launch_typed<false>(spec);
}

} // namespace ninfer::ops::mx
