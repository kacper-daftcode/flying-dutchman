#include <cuda_fp16.h>
#include "exl3_decode_wave.cuh"

#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdlib>
#include "../util.h"
#include "../util.cuh"
#include "../ptx.cuh"
#include "exl3_dq.cuh"
#include "exl3_kernel_map.cuh"
#include "hadamard_inner.cuh"
#include "exl3_gemv_kernel.cuh"   // exl3_gemv_ns decode helpers
#include "exl3_moe_common.cuh"

// ---------------------------------------------------------------------------
// Chunk-flag pipelining (EXL3_WAVE_FLAGS=1, persistent-kernel campaign K3).
//
// Instead of full fork/join event barriers between the five stages, every
// stage is launched up front (launch order == dependency order, which the
// oversubscription probe validated as the forward-progress guarantee) on its
// own stream, and readiness flows through per-chunk counters in global
// memory:
//
//   stage_flags[slot]        target 32  (128-chunks of K staged per up slot)
//   up_flags[e][chunk_i]     target 12  (cb0: 2+2 items, cb2: 4+4 items)
//   act_done[e]              target 16  (128-chunks of I per expert)
//   dn_flags[e][chunk_h]     target 6   (K1: 2 items, K3: 4 items)
//
// Producer protocol: data stores -> __threadfence() in *every* participating
// thread -> block/warp sync -> single-thread atomicAdd (device-scope RED).
// Consumer protocol: single-thread volatile spin with __nanosleep backoff and
// a clock64 deadline (__trap; a healthy layer step is <1 ms, the deadline
// only fires on ordering bugs) -> __threadfence() -> sync -> consume.

namespace wave_flags
{

// Programmatic-dependent-launch trigger: releases the placement of the next
// kernel on the same stream (launch_dependents). Data ordering still flows
// through the flag counters; PDL only guarantees that CTA placement follows
// launch order, which is the deadlock-freedom condition (a spinning consumer
// can never occupy SM slots before all of its producer's CTAs are queued
// ahead of it).
__device__ __forceinline__ void trigger_dependents()
{
    asm volatile ("griddepcontrol.launch_dependents;" ::: "memory");
}

// dbg == nullptr: deadline hard-traps (production). dbg != nullptr (debug
// builds via EXL3_WAVE_FLAGS_DEBUG): the starved consumer records
// (site, index, observed value) and bails so the host can dump flag state.
__device__ __forceinline__ void spin_wait
(
    const unsigned* flag,
    unsigned want,
    unsigned* dbg,
    int site,
    int index
)
{
    const long long t0 = clock64();
    unsigned ns = 256;
    while (*((volatile const unsigned*) flag) < want)
    {
        // Exponential backoff: hundreds of resident spinners polling a hot
        // L2 line measurably slow every co-resident kernel down.
        __nanosleep(ns);
        ns = min(ns * 2, 4096u);
        if (clock64() - t0 > 6000000000LL)
        {
            if (!dbg) __trap();
            atomicAdd(&dbg[site], 1u);
            dbg[8 + site] = *((volatile const unsigned*) flag);
            dbg[16 + site] = (unsigned) index;
            return;
        }
    }
    __threadfence();
}

}

// ---------------------------------------------------------------------------
// Stage 1: input hadamard staging. Every up slot gets x transformed under its
// own suh: a_had[slot] = in_had(x * suh[slot]).

__global__ __launch_bounds__(512)
static void decode_wave_stage_in_kernel
(
    const half* __restrict__ x,
    const uintptr_t* __restrict__ suh_ptrs,
    half* __restrict__ a_had,
    const int n_slots,
    const int size_k,
    unsigned* stage_flags
)
{
    if (stage_flags) wave_flags::trigger_dependents();
    const int chunks = size_k / 128;
    const int total = n_slots * chunks;
    const int warps_grid = gridDim.x * blockDim.x / 32;
    int task = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    for (; task < total; task += warps_grid)
    {
        const int slot = task / chunks;
        const int off = (task % chunks) * 128;
        const half* suh = (const half*) suh_ptrs[slot];
        had_hf_r_128_inner<true, false>
        (
            x + off,
            a_had + (size_t) slot * size_k + off,
            suh + off,
            0.088388347648f
        );
        if (stage_flags)
        {
            __threadfence();
            __syncwarp();
            // Slot counters padded x8 (32 B apart) to spread spin polling
            if ((threadIdx.x & 31) == 0) atomicAdd(&stage_flags[slot * 8], 1u);
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 2/4: the wave GEMV. exl3_gemv_kernel's main loop (narrow config:
// 16-warp k split, register prefetch ring, in-warp shuffle extraction, fp16
// MMA folded to fp32) over a flat (slot, column-group) work queue, M = 1,
// hadamard stages lifted out. Raw (pre-output-hadamard) C per slot.
//
// FLAGS=1 (chunk-flag path, fixed-shape launches only): the CTA optionally
// spins on wait_flags[slot] before touching A, and publishes its finished
// column group to post_flags[(slot % post_mod) * post_chunks + (group >>
// post_shift)] after the C store.

template <
    int bits,
    int cb,
    int FIXED_K = 0,
    int FIXED_N = 0,
    int FIXED_SLOTS = 0,
    int FIXED_SLOT_BASE = -1,
    int FLAGS = 0>
__global__ __launch_bounds__(512, 2)
static void decode_wave_gemv_kernel
(
    const uintptr_t* __restrict__ trellis_ptrs,
    const half* __restrict__ a_had_base,
    half* __restrict__ c_base,
    const int slot_base,
    const int n_slots,
    const int size_k,
    const int size_n,
    const unsigned* wait_flags,
    const unsigned wait_target,
    const int wait_per_warp,
    unsigned* post_flags,
    const int post_mod,
    const int post_chunks,
    const int post_shift,
    unsigned* dbg,
    const int site
)
{
    static_assert(bits == 1 || bits == 2 || bits == 3,
                  "decode wave: 1/2/3 bpw register extraction only");
    constexpr int WK = 16;
    // K2-3INST benefits from reusing A across a wider 64-column tile once the
    // canonical DS4 loop is fully specialized; other classes keep 32/64.
    constexpr int WNT = bits == 1 ? 4 : (bits == 2 && cb == 0 ? 4 : 2);
    // Lower code/register footprint wins for K1 and MUL1-K2 in true-cold
    // serving; K2-3INST and K3 retain the deeper latency-hiding ring.
    constexpr int PF = bits == 2 && cb == 2 ? 1 : (bits == 1 ? 1 : 4);
    constexpr int FOLD = 4;
    constexpr int THREADS = WK * 32;
    constexpr int COLS = WNT * 16;
    constexpr int TWORDS = 8 * bits;
    constexpr int LOADS = bits == 3 ? WNT : (WNT * TWORDS) / 32;
    constexpr int LSTRIDE = bits == 3 ? 24 : 32;

    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;

    const int kdim = FIXED_K ? FIXED_K : size_k;
    const int ndim = FIXED_N ? FIXED_N : size_n;
    const int ntiles = ndim / 16;
    const int kslices = kdim / 16;
    const int groups = ndim / COLS;
    const int slots = FIXED_SLOTS ? FIXED_SLOTS : n_slots;
    const int total_items = slots * groups;

    const int chunk = CEIL_DIVIDE(kslices, WK);
    const int ks0 = warp * chunk;
    const int myn = max(0, min(chunk, kslices - ks0));

    const size_t slice_stride = (size_t) ntiles * TWORDS;
    const half2 hzero = __half2half2(__ushort_as_half(0));

    const int r0_ok = lane < 4;

    // Per-lane extraction constants (see exl3_gemv_kernel)
    [[maybe_unused]] int x_src_a = 0, x_src_b = 0, x_s2 = 0;
    if constexpr (bits == 1)
    {
        int i1 = lane >> 2;
        x_src_b = i1;
        x_src_a = (i1 + 7) & 7;
    }
    if constexpr (bits == 2)
    {
        int i1 = lane >> 1;
        x_src_b = i1;
        x_src_a = (i1 + 15) & 15;
    }
    if constexpr (bits == 3)
    {
        int t_offset = lane << 3;
        int b1 = (t_offset + 257) * 3;
        int b2 = b1 + 21;
        int i0 = (b1 - 16) / 32;
        int i2 = (b2 - 1) / 32;
        x_s2 = (i2 + 1) * 32 - b2;
        x_src_a = i0 % 24;
        x_src_b = i2 % 24;
    }

    __shared__ float sh_red[WK][COLS];

    if constexpr (FLAGS) wave_flags::trigger_dependents();

    const int first_item = blockIdx.x;
    const int item_limit = FIXED_SLOTS ? first_item + 1 : total_items;
    const int item_stride = FIXED_SLOTS ? 1 : gridDim.x;
    for (int item = first_item; item < item_limit; item += item_stride)
    {
        const int slot_local = item / groups;
        const int group = item % groups;
        const int slot =
            (FIXED_SLOT_BASE >= 0 ? FIXED_SLOT_BASE : slot_base) + slot_local;

        if constexpr (FLAGS)
        {
            if (wait_flags)
            {
                if (wait_per_warp)
                {
                    // Down classes: warp w's k-split covers exactly one
                    // 128-chunk of d_in, so each warp gates only on its own
                    // per-chunk act flag (index (e, w), rows padded to 32).
                    if (lane == 0)
                        wave_flags::spin_wait(
                            &wait_flags[(slot % post_mod) * 32 + warp],
                            wait_target, dbg, site, slot * 32 + warp);
                    __syncwarp();
                }
                else
                {
                    // Up classes: whole-slot gate on the staging counters
                    // (padded x8)
                    if (threadIdx.x == 0)
                        wave_flags::spin_wait(&wait_flags[slot * 8], wait_target,
                                              dbg, site, slot);
                    __syncthreads();
                }
            }
        }

        const uint32_t* B32 = (const uint32_t*) trellis_ptrs[slot];
        const half2* A2 = (const half2*) (a_had_base + (size_t) slot_local * kdim);

        const uint32_t* bp = B32 + (size_t) ks0 * slice_stride + group * WNT * TWORDS + lane;

        auto ld_b = [&] (int i, int l) -> uint32_t
        {
            if constexpr (bits == 3)
                return lane < 24 ? __ldcs(bp + (size_t) i * slice_stride + l * LSTRIDE) : 0;
            else
                return __ldcs(bp + (size_t) i * slice_stride + l * LSTRIDE);
        };

        uint32_t pf[PF][LOADS];
        #pragma unroll
        for (int d = 0; d < PF; ++d)
            if (d < myn)
                #pragma unroll
                for (int l = 0; l < LOADS; ++l)
                    pf[d][l] = ld_b(d, l);

        FragC_h ch[WNT][2] = {};
        float2 acc0[WNT][2] = {};

        #pragma unroll
        for (int ib = 0; ib < myn; ib += PF)
        {
        #pragma unroll
        for (int d = 0; d < PF; ++d)
        {
            const int i = ib + d;
            if (i >= myn) break;

            uint32_t bw[LOADS];
            #pragma unroll
            for (int l = 0; l < LOADS; ++l)
                bw[l] = pf[d][l];

            if (i + PF < myn)
            {
                #pragma unroll
                for (int l = 0; l < LOADS; ++l)
                    pf[d][l] = ld_b(i + PF, l);
            }

            const size_t a_col = (size_t) (ks0 + i) * 8 + (lane & 3);
            FragB a01, a23;
            a01[0] = r0_ok ? A2[a_col] : hzero;
            a23[0] = r0_ok ? A2[a_col + 4] : hzero;
            a01[1] = hzero;
            a23[1] = hzero;

            #pragma unroll
            for (int t = 0; t < WNT; ++t)
            {
                FragB f0, f1;
                if constexpr (bits == 1)
                {
                    // Four tiles per loaded word group: tile t lives in lanes t*8 .. +7
                    const uint32_t w = bw[0];
                    const int base = t << 3;
                    uint32_t bwv = __shfl_sync(0xffffffffu, w, base + x_src_b);
                    uint32_t awv = __shfl_sync(0xffffffffu, w, base + x_src_a);
                    exl3_gemv_ns::dq8_regs_1bit<cb>(awv, bwv, lane << 3, f0, f1);
                }
                else if constexpr (bits == 2)
                {
                    const uint32_t w = bw[t >> 1];
                    const int base = (t & 1) << 4;
                    uint32_t bwv = __shfl_sync(0xffffffffu, w, base + x_src_b);
                    uint32_t awv = __shfl_sync(0xffffffffu, w, base + x_src_a);
                    exl3_gemv_ns::dq8_regs_2bits<cb>(awv, bwv, lane << 3, f0, f1);
                }
                else
                {
                    uint32_t awv = __shfl_sync(0xffffffffu, bw[t], x_src_a);
                    uint32_t bwv = __shfl_sync(0xffffffffu, bw[t], x_src_b);
                    exl3_gemv_ns::dq8_regs_3bits<cb>(awv, bwv, x_s2, f0, f1);
                }

                exl3_gemv_ns::mma_ab_h(a01, a23, f0, ch[t][0]);
                exl3_gemv_ns::mma_ab_h(a01, a23, f1, ch[t][1]);
            }

            // PF is class-specific, while fp16-to-fp32 folding must retain
            // the same four-slice cadence for parity.
            if ((i + 1) % FOLD == 0 || i + 1 == myn)
            {
                #pragma unroll
                for (int t = 0; t < WNT; ++t)
                    #pragma unroll
                    for (int f = 0; f < 2; ++f)
                    {
                        acc0[t][f].x += __low2float(ch[t][f][0]);
                        acc0[t][f].y += __high2float(ch[t][f][0]);
                        ch[t][f][0] = hzero;
                    }
            }
        }
        }

        // Cross-warp reduction over k splits (row 0 only, M = 1)
        {
            const int c0 = 2 * (lane & 3);
            if (lane < 4)
            {
                #pragma unroll
                for (int t = 0; t < WNT; ++t)
                    #pragma unroll
                    for (int f = 0; f < 2; ++f)
                    {
                        const int col = t * 16 + f * 8 + c0;
                        sh_red[warp][col + 0] = acc0[t][f].x;
                        sh_red[warp][col + 1] = acc0[t][f].y;
                    }
            }
        }
        __syncthreads();

        half* c_out = c_base + (size_t) slot_local * ndim + group * COLS;
        for (int c = threadIdx.x; c < COLS; c += THREADS)
        {
            float sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < WK; ++j)
                sum += sh_red[j][c];
            c_out[c] = __float2half_rn(sum);
        }
        if constexpr (FLAGS)
        {
            __threadfence();
            __syncthreads();
            if (threadIdx.x == 0)
                atomicAdd(&post_flags[(slot % post_mod) * post_chunks
                                      + (group >> post_shift)], 1u);
        }
        if constexpr (!FIXED_SLOTS) __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Stage 3: per-expert output hadamard + stream sum + activation + down-input
// staging, one warp task per (expert, 128-chunk of I). Wraps the dual guad op.

__global__ __launch_bounds__(512)
static void decode_wave_act_stage_kernel
(
    const half* __restrict__ c_up_raw,      // (4*NA, I): [gb, ub, gd, ud]
    half* __restrict__ d_in,                // (2*NA, I): [db, dd]
    const uintptr_t* __restrict__ up_svh_ptrs,
    const uintptr_t* __restrict__ down_suh_ptrs,
    const int num_active,
    const int size_i,
    const float act_limit,
    const unsigned* up_flags,
    const unsigned up_target,
    unsigned* act_done,
    unsigned* dbg
)
{
    if (up_flags) wave_flags::trigger_dependents();
    const int chunks = size_i / 128;
    const int total = num_active * chunks;
    const int warps_grid = gridDim.x * blockDim.x / 32;
    int task = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    for (; task < total; task += warps_grid)
    {
        const int e = task / chunks;
        const int c = task % chunks;
        const int off = c * 128;
        const size_t row = (size_t) size_i;
        if (up_flags)
        {
            // up_flags rows padded to 32 words
            if ((threadIdx.x & 31) == 0)
                wave_flags::spin_wait(&up_flags[e * 32 + c], up_target,
                                      dbg, 2, e * 32 + c);
            __syncwarp();
        }
        had_hf_r_128_guad_dual_inner
        (
            c_up_raw + (0 * num_active + e) * row + off,
            c_up_raw + (1 * num_active + e) * row + off,
            c_up_raw + (2 * num_active + e) * row + off,
            c_up_raw + (3 * num_active + e) * row + off,
            d_in + (0 * num_active + e) * row + off,
            d_in + (1 * num_active + e) * row + off,
            ((const half*) up_svh_ptrs[0 * num_active + e]) + off,
            ((const half*) up_svh_ptrs[1 * num_active + e]) + off,
            ((const half*) up_svh_ptrs[2 * num_active + e]) + off,
            ((const half*) up_svh_ptrs[3 * num_active + e]) + off,
            ((const half*) down_suh_ptrs[0 * num_active + e]) + off,
            ((const half*) down_suh_ptrs[1 * num_active + e]) + off,
            0.088388347648f,
            act_limit,
            MOE_ACT_SILU
        );
        if (act_done)
        {
            // Per-chunk completion (rows padded to 32): the down GEMVs gate
            // per warp on exactly the chunk their k-split consumes.
            __threadfence();
            __syncwarp();
            if ((threadIdx.x & 31) == 0) atomicAdd(&act_done[e * 32 + c], 1u);
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 5: per-expert down output hadamard + routing weight + atomic scatter,
// both streams in one pass.

__global__ __launch_bounds__(512)
static void decode_wave_out_kernel
(
    const half* __restrict__ c_down_raw,    // (2*NA, H): [db, dd]
    float* __restrict__ output_state,       // (1, H)
    const uintptr_t* __restrict__ down_svh_ptrs,
    const half* __restrict__ weights,
    const int num_active,
    const int size_h,
    const unsigned* dn_flags,
    const unsigned dn_target,
    unsigned* dbg
)
{
    if (dn_flags) wave_flags::trigger_dependents();
    const int chunks = size_h / 128;
    const int total = num_active * chunks;
    const int warps_grid = gridDim.x * blockDim.x / 32;
    int task = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    for (; task < total; task += warps_grid)
    {
        const int e = task / chunks;
        const int c = task % chunks;
        const int off = c * 128;
        const size_t row = (size_t) size_h;
        if (dn_flags)
        {
            if ((threadIdx.x & 31) == 0)
                wave_flags::spin_wait(&dn_flags[e * chunks + c], dn_target,
                                      dbg, 5, e * chunks + c);
            __syncwarp();
        }
        had_hf_r_128_d_dual_inner
        (
            c_down_raw + (0 * num_active + e) * row + off,
            c_down_raw + (1 * num_active + e) * row + off,
            output_state + off,
            ((const half*) down_svh_ptrs[0 * num_active + e]) + off,
            ((const half*) down_svh_ptrs[1 * num_active + e]) + off,
            0.088388347648f * __half2float(weights[e])
        );
    }
}

// ---------------------------------------------------------------------------

static bool wave_flags_enabled()
{
    const char* v = getenv("EXL3_WAVE_FLAGS");
    return v && v[0] == '1';
}

static bool wave_flags_debug()
{
    const char* v = getenv("EXL3_WAVE_FLAGS_DEBUG");
    return v && v[0] == '1';
}

void exl3_decode_wave_dual
(
    const at::Tensor& hidden_state,
    const at::Tensor& output_state,
    const at::Tensor& weights,

    const at::Tensor& up_trellis_ptrs,
    const at::Tensor& up_suh_ptrs,
    const at::Tensor& up_svh_ptrs,
    const at::Tensor& down_trellis_ptrs,
    const at::Tensor& down_suh_ptrs,
    const at::Tensor& down_svh_ptrs,

    const at::Tensor& a_had,
    const at::Tensor& c_up_raw,
    const at::Tensor& d_in,
    const at::Tensor& c_down_raw,

    const float act_limit,
    const int num_active
)
{
    const at::cuda::OptionalCUDAGuard device_guard(hidden_state.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (num_active == 0) return;

    TORCH_CHECK_DTYPE(hidden_state, kHalf);
    TORCH_CHECK_DIM(hidden_state, 2);
    TORCH_CHECK(hidden_state.size(0) == 1, "decode wave v0 is M = 1 only");
    const int size_h = (int) hidden_state.size(1);
    TORCH_CHECK_DTYPE(output_state, kFloat);
    TORCH_CHECK_DTYPE(weights, kHalf);
    TORCH_CHECK(weights.size(0) >= num_active, "weights too short");

    TORCH_CHECK_DTYPE(a_had, kHalf);
    TORCH_CHECK_DIM(a_had, 2);
    TORCH_CHECK(a_had.size(0) == 4 * num_active, "a_had must be (4*num_active, H)");
    TORCH_CHECK(a_had.size(1) == size_h, "a_had width");
    TORCH_CHECK_DTYPE(c_up_raw, kHalf);
    const int size_i = (int) c_up_raw.size(1);
    TORCH_CHECK(c_up_raw.size(0) == 4 * num_active, "c_up_raw must be (4*num_active, I)");
    TORCH_CHECK(d_in.size(0) == 2 * num_active && d_in.size(1) == size_i, "d_in shape");
    TORCH_CHECK(c_down_raw.size(0) == 2 * num_active && c_down_raw.size(1) == size_h, "c_down_raw shape");
    TORCH_CHECK(up_trellis_ptrs.size(0) == 4 * num_active, "up tables must be slot-major (4*num_active)");
    TORCH_CHECK(down_trellis_ptrs.size(0) == 2 * num_active, "down tables must be slot-major (2*num_active)");

    const half* x = (const half*) hidden_state.data_ptr();
    float* out = (float*) output_state.data_ptr();
    const half* w = (const half*) weights.data_ptr();
    const uintptr_t* up_tr = (const uintptr_t*) up_trellis_ptrs.data_ptr();
    const uintptr_t* up_suh = (const uintptr_t*) up_suh_ptrs.data_ptr();
    const uintptr_t* up_svh = (const uintptr_t*) up_svh_ptrs.data_ptr();
    const uintptr_t* dn_tr = (const uintptr_t*) down_trellis_ptrs.data_ptr();
    const uintptr_t* dn_suh = (const uintptr_t*) down_suh_ptrs.data_ptr();
    const uintptr_t* dn_svh = (const uintptr_t*) down_svh_ptrs.data_ptr();
    half* a_had_p = (half*) a_had.data_ptr();
    half* c_up_p = (half*) c_up_raw.data_ptr();
    half* d_in_p = (half*) d_in.data_ptr();
    half* c_dn_p = (half*) c_down_raw.data_ptr();

    const int na = num_active;
    const bool fixed_shape = na == 6 && size_h == 4096 && size_i == 2048;

    // The cb0 and cb2 sub-waves are independent: run cb2 on a side stream,
    // fenced by events, so the two classes overlap inside each wave
    at::cuda::CUDAStream side = at::cuda::getStreamFromPool(false, hidden_state.device().index());
    static cudaEvent_t ev_fork = nullptr, ev_join_up = nullptr, ev_join_dn = nullptr, ev_act = nullptr;
    if (!ev_fork)
    {
        cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&ev_join_up, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&ev_join_dn, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&ev_act, cudaEventDisableTiming);
    }

    if (fixed_shape && wave_flags_enabled())
    {
        // K3 chunk-flag path: one head memset + head event (orders the flag
        // zeroing against the worker streams), then all seven launches up
        // front in dependency order; all inter-stage ordering flows through
        // the flag counters. `out` carries the tail event: its completion
        // transitively proves every producer's writes (each flag consumed at
        // full target).
        //
        // "Flags-lite": measurement on this silicon killed the two obvious
        // shapes. (1) Free-running consumer GEMVs (full-RF CTAs spinning on
        // flags, ordered only by launch order or stream priorities) deadlock
        // in a hot loop: at an eligibility tie the grid scheduler happily
        // places spinning consumers before their producers (observed: 60 cb2
        // CTAs starving stage_in of every slot). (2) Programmatic dependent
        // launch fixes the placement order, but strict order costs the
        // interleave that makes the baseline fast (K3's whole grid queued
        // behind K1's spinning CTAs serialized the down wave, +30 µs).
        //
        // What is left on the table for flags is the small stages: act and
        // out keep the event structure OUT of their path — they spin
        // per-chunk on counters published by the GEMVs and run compacted
        // (6/12 CTAs), so they ride inside the GEMV windows instead of being
        // full barriers between them. The GEMV fork/join events stay exactly
        // as in the default path (that preserves the placement interleave),
        // except the up-join now feeds act's *completion* event only into
        // the down launches.
        constexpr int N_UP = 6 * 32;          // up_flags: (e, chunk_i), pad 32
        constexpr int N_DN = 6 * 32;          // dn_flags: (e, 128-chunk of H)
        constexpr int N_DBG = 32;             // starved-consumer debug block
        static unsigned* g_flags = nullptr;
        static cudaStream_t s_act = nullptr, s_out = nullptr;
        if (!g_flags)
        {
            cuda_check(cudaMalloc(&g_flags,
                                  (N_UP + N_DN + N_DBG) * sizeof(unsigned)));
            cuda_check(cudaMemset(g_flags, 0,
                                  (N_UP + N_DN + N_DBG) * sizeof(unsigned)));
            if (wave_flags_debug())
                fprintf(stderr, "EXL3_WAVE_FLAGS g_flags=%p\n", (void*) g_flags);
            cudaStreamCreateWithFlags(&s_act, cudaStreamNonBlocking);
            cudaStreamCreateWithFlags(&s_out, cudaStreamNonBlocking);
        }
        unsigned* up_f = g_flags;
        unsigned* dn_f = g_flags + N_UP;
        unsigned* dbg = wave_flags_debug() ? dn_f + N_DN : nullptr;

        // 1: flag reset + staging on the main stream, then the fork
        cudaMemsetAsync(g_flags, 0, (N_UP + N_DN) * sizeof(unsigned), stream);
        {
            const int tasks = 4 * na * (size_h / 128);
            const int blocks = CEIL_DIVIDE(tasks, 4);
            decode_wave_stage_in_kernel<<<blocks, 128, 0, stream>>>
                (x, up_suh, a_had_p, 4 * na, size_h, nullptr);
        }
        cudaEventRecord(ev_fork, stream);
        cudaStreamWaitEvent(side.stream(), ev_fork, 0);
        cudaStreamWaitEvent(s_act, ev_fork, 0);

        // 2: up wave exactly as the default path, publishing per-chunk flags
        decode_wave_gemv_kernel<2, 0, 4096, 2048, 12, 0, 1>
            <<<2 * na * (size_i / 64), 512, 0, stream>>>
            (up_tr, a_had_p, c_up_p, 0, 2 * na, size_h, size_i,
             nullptr, 0, 0, up_f, na, 32, 1, dbg, 0);
        decode_wave_gemv_kernel<2, 2, 4096, 2048, 12, 12, 1>
            <<<2 * na * (size_i / 32), 512, 0, side.stream()>>>
            (up_tr, a_had_p + (size_t) 2 * na * size_h, c_up_p + (size_t) 2 * na * size_i,
             2 * na, 2 * na, size_h, size_i,
             nullptr, 0, 0, up_f, na, 32, 2, dbg, 1);

        // 3: activation as a compact spinner (6 CTAs): placed early, its
        // warps consume (e, chunk) pairs as both up classes deliver them, so
        // the act barrier and the up-join event leave the critical path
        {
            decode_wave_act_stage_kernel<<<na, 512, 0, s_act>>>
                (c_up_p, d_in_p, up_svh, dn_suh, na, size_i, act_limit,
                 up_f, 12, nullptr, dbg);
        }
        cudaEventRecord(ev_act, s_act);
        cudaStreamWaitEvent(stream, ev_act, 0);
        cudaStreamWaitEvent(side.stream(), ev_act, 0);
        cudaStreamWaitEvent(s_out, ev_act, 0);

        // 4: down wave as the default path, publishing per-chunk flags
        decode_wave_gemv_kernel<1, 0, 2048, 4096, 6, 0, 1>
            <<<na * (size_h / 64), 512, 0, stream>>>
            (dn_tr, d_in_p, c_dn_p, 0, na, size_i, size_h,
             nullptr, 0, 0, dn_f, na, 32, 1, dbg, 3);
        decode_wave_gemv_kernel<3, 2, 2048, 4096, 6, 6, 1>
            <<<na * (size_h / 32), 512, 0, side.stream()>>>
            (dn_tr, d_in_p + (size_t) na * size_i, c_dn_p + (size_t) na * size_h,
             na, na, size_i, size_h,
             nullptr, 0, 0, dn_f, na, 32, 2, dbg, 4);

        // 5: output scatter as a compact spinner (12 CTAs) riding the down
        // wave; carries the tail event
        {
            const int smem = 16 * 128 * sizeof(float);
            decode_wave_out_kernel<<<2 * na, 512, smem, s_out>>>
                (c_dn_p, out, dn_svh, w, na, size_h, dn_f, 6, dbg);
        }
        cudaEventRecord(ev_join_dn, s_out);
        cudaStreamWaitEvent(stream, ev_join_dn, 0);

        cuda_check(cudaPeekAtLastError());
        return;
    }

    // 1: input staging, 4*na slots
    {
        const int tasks = 4 * na * (size_h / 128);
        const int blocks = CEIL_DIVIDE(tasks, 4);
        decode_wave_stage_in_kernel<<<blocks, 128, 0, stream>>>
            (x, up_suh, a_had_p, 4 * na, size_h, nullptr);
    }
    cudaEventRecord(ev_fork, stream);
    cudaStreamWaitEvent(side.stream(), ev_fork, 0);

    // 2: up wave — cb0 slots [0, 2na) on the main stream, cb2 [2na, 4na) on the side
    {
        const int blocks_cb0 = 2 * na * (size_i / 64);
        const int blocks_cb2 = 2 * na * (size_i / 32);
        if (fixed_shape)
        {
            decode_wave_gemv_kernel<2, 0, 4096, 2048, 12, 0><<<blocks_cb0, 512, 0, stream>>>
                (up_tr, a_had_p, c_up_p, 0, 2 * na, size_h, size_i,
                 nullptr, 0, 0, nullptr, 1, 0, 0, nullptr, 0);
            decode_wave_gemv_kernel<2, 2, 4096, 2048, 12, 12><<<blocks_cb2, 512, 0, side.stream()>>>
                (up_tr, a_had_p + (size_t) 2 * na * size_h, c_up_p + (size_t) 2 * na * size_i,
                 2 * na, 2 * na, size_h, size_i,
                 nullptr, 0, 0, nullptr, 1, 0, 0, nullptr, 0);
        }
        else
        {
            decode_wave_gemv_kernel<2, 0><<<blocks_cb0, 512, 0, stream>>>
                (up_tr, a_had_p, c_up_p, 0, 2 * na, size_h, size_i,
                 nullptr, 0, 0, nullptr, 1, 0, 0, nullptr, 0);
            decode_wave_gemv_kernel<2, 2><<<blocks_cb2, 512, 0, side.stream()>>>
                (up_tr, a_had_p + (size_t) 2 * na * size_h, c_up_p + (size_t) 2 * na * size_i,
                 2 * na, 2 * na, size_h, size_i,
                 nullptr, 0, 0, nullptr, 1, 0, 0, nullptr, 0);
        }
    }
    cudaEventRecord(ev_join_up, side.stream());
    cudaStreamWaitEvent(stream, ev_join_up, 0);

    // 3: activation + down staging
    {
        const int tasks = na * (size_i / 128);
        const int blocks = CEIL_DIVIDE(tasks, 4);
        decode_wave_act_stage_kernel<<<blocks, 128, 0, stream>>>
            (c_up_p, d_in_p, up_svh, dn_suh, na, size_i, act_limit,
             nullptr, 0, nullptr, nullptr);
    }
    cudaEventRecord(ev_act, stream);
    cudaStreamWaitEvent(side.stream(), ev_act, 0);

    // 4: down wave — base K1 cb0 slots [0, na) (main), delta K3 cb2 [na, 2na) (side).
    // The 1 bpw instance packs 4 tiles per warp load, so its column groups are 64 wide
    {
        const int blocks_base = na * (size_h / 64);
        const int blocks_delta = na * (size_h / 32);
        if (fixed_shape)
        {
            decode_wave_gemv_kernel<1, 0, 2048, 4096, 6, 0><<<blocks_base, 512, 0, stream>>>
                (dn_tr, d_in_p, c_dn_p, 0, na, size_i, size_h,
                 nullptr, 0, 0, nullptr, 1, 0, 0, nullptr, 0);
            decode_wave_gemv_kernel<3, 2, 2048, 4096, 6, 6><<<blocks_delta, 512, 0, side.stream()>>>
                (dn_tr, d_in_p + (size_t) na * size_i, c_dn_p + (size_t) na * size_h,
                 na, na, size_i, size_h,
                 nullptr, 0, 0, nullptr, 1, 0, 0, nullptr, 0);
        }
        else
        {
            decode_wave_gemv_kernel<1, 0><<<blocks_base, 512, 0, stream>>>
                (dn_tr, d_in_p, c_dn_p, 0, na, size_i, size_h,
                 nullptr, 0, 0, nullptr, 1, 0, 0, nullptr, 0);
            decode_wave_gemv_kernel<3, 2><<<blocks_delta, 512, 0, side.stream()>>>
                (dn_tr, d_in_p + (size_t) na * size_i, c_dn_p + (size_t) na * size_h,
                 na, na, size_i, size_h,
                 nullptr, 0, 0, nullptr, 1, 0, 0, nullptr, 0);
        }
    }
    cudaEventRecord(ev_join_dn, side.stream());
    cudaStreamWaitEvent(stream, ev_join_dn, 0);

    // 5: output hadamard + weighted atomic scatter
    {
        const int tasks = na * (size_h / 128);
        const int blocks = CEIL_DIVIDE(tasks, 4);
        const int smem = 4 * 128 * sizeof(float);
        decode_wave_out_kernel<<<blocks, 128, smem, stream>>>
            (c_dn_p, out, dn_svh, w, na, size_h, nullptr, 0, nullptr);
    }

    cuda_check(cudaPeekAtLastError());
}
