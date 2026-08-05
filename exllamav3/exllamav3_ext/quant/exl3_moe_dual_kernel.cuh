#pragma once

// Dual-plan (base + delta) variant of the fused MoE FFN kernel, for the
// fleet's pack-v3 serving format: every expert has a base stream (plan
// Kg1/Ku1/Kd1, codebook cb_a) and MAY have a delta stream (Kg2/Ku2/Kd2,
// cb_b) that refines it. Streams are summed pre-activation per the unified
// dispatch semantics; experts whose delta gate-trellis pointer is null run
// the plain single-plan path at no extra cost.
//
// All six Ks and both codebooks are template parameters: the serving plans
// are mixed-K, and the runtime-K dispatch of the generic kernel measures
// ~2.6x slower at M=1 (track-2.1 verdict), so the dual kernel compiles the
// exact serving configuration instead.
//
// Phase structure and group/ticket scheduling are identical to
// exl3_moe_kernel (same barrier count per expert; phases widen, they do not
// multiply). Second-stream staging is required because every stream carries
// its own suh/svh transform pair.

#include <cuda_bf16.h>
#include <stdio.h>
#include <stdlib.h>

#include "exl3_moe_common.cuh"
#include "../util.h"
#include "../util.cuh"
#include "exl3_kernel_map.cuh"
#include "hadamard_inner.cuh"
#include "exl3_gemm_inner.cuh"
#include "exl3_devctx.cuh"
#include "../ptx.cuh"

#define EXL3_MOE_DUAL_KERNEL_ARGS                    \
    const half* __restrict__ hidden_state,           \
    half* __restrict__ temp_state_g,                 \
    half* __restrict__ temp_state_u,                 \
    half* __restrict__ temp_state_g2,                \
    half* __restrict__ temp_state_u2,                \
    half* __restrict__ temp_intermediate_g,          \
    half* __restrict__ temp_intermediate_u,          \
    half* __restrict__ temp_intermediate_g2,         \
    half* __restrict__ temp_intermediate_u2,         \
    float* __restrict__ output_state,                \
                                                     \
    const uint16_t** __restrict__ gate_trellis,      \
    const half** __restrict__ gate_suh,              \
    const half** __restrict__ gate_svh,              \
    const uint16_t** __restrict__ up_trellis,        \
    const half** __restrict__ up_suh,                \
    const half** __restrict__ up_svh,                \
    const uint16_t** __restrict__ down_trellis,      \
    const half** __restrict__ down_suh,              \
    const half** __restrict__ down_svh,              \
                                                     \
    const uint16_t** __restrict__ gate2_trellis,     \
    const half** __restrict__ gate2_suh,             \
    const half** __restrict__ gate2_svh,             \
    const uint16_t** __restrict__ up2_trellis,       \
    const half** __restrict__ up2_suh,               \
    const half** __restrict__ up2_svh,               \
    const uint16_t** __restrict__ down2_trellis,     \
    const half** __restrict__ down2_suh,             \
    const half** __restrict__ down2_svh,             \
                                                     \
    const int64_t* __restrict__ expert_count,        \
    const int64_t* __restrict__ token_sorted,        \
    const half* __restrict__ weight_sorted,          \
                                                     \
    const int hidden_dim,                            \
    const int intermediate_dim,                      \
    const int num_experts,                           \
    const int num_experts_per_tok,                   \
    const int max_tokens_per_expert,                 \
    const int concurrency,                           \
    const float act_limit,                           \
    const int act_function,                          \
                                                     \
    int* __restrict__ locks

template <int KK, int CBB, int TN>
__device__ __forceinline__
void exl3_moe_dual_gemm_loop
(
    const half* in_addr,
    half* out_addr,
    const uint16_t* trellis,
    int token_count,
    const int k_dim,
    const int n_dim,
    int* locks
)
{
    int size_m = token_count;
    while (size_m > 0)
    {
        exl3_gemm_kernel_inner
            <KK, false, CBB, MOE_TILESIZE_M, MOE_TILESIZE_K, TN, MOE_SH_STAGES, MOE_FRAG_STAGES, false>
            (in_addr, trellis, out_addr, MIN(size_m, 16), k_dim, n_dim, locks, nullptr);
        in_addr += 16 * k_dim;
        out_addr += 16 * n_dim;
        size_m -= 16;
    }
}

template<int Kg1, int Ku1, int Kd1, int cb_a, int Kg2, int Ku2, int Kd2, int cb_b, int MOE_TILESIZE_N>
__global__ __launch_bounds__(EXL3_GEMM_BASE_THREADS * MOE_TILESIZE_K / 16)
void exl3_moe_dual_kernel(EXL3_MOE_DUAL_KERNEL_ARGS)
{
    const int group_idx = blockIdx.z;
    const int block_idx = blockIdx.x;
    const int group_size = gridDim.x;
    const int num_groups = gridDim.z;
    const int block_threads = EXL3_GEMM_BASE_THREADS * MOE_TILESIZE_K / 16;
    const int group_threads = group_size * block_threads;
    const int warp_id = threadIdx.x / 32;
    const int warps_per_group = group_threads / 32;
    const int warps_per_block = block_threads / 32;
    const int warp_idx0 = block_idx * warps_per_block + warp_id;

    // Buffers for group
    temp_state_g += group_idx * max_tokens_per_expert * hidden_dim;
    temp_state_u += group_idx * max_tokens_per_expert * hidden_dim;
    temp_state_g2 += group_idx * max_tokens_per_expert * hidden_dim;
    temp_state_u2 += group_idx * max_tokens_per_expert * hidden_dim;
    temp_intermediate_g += group_idx * max_tokens_per_expert * intermediate_dim;
    temp_intermediate_u += group_idx * max_tokens_per_expert * intermediate_dim;
    temp_intermediate_g2 += group_idx * max_tokens_per_expert * intermediate_dim;
    temp_intermediate_u2 += group_idx * max_tokens_per_expert * intermediate_dim;

    int* barrier_counters_sense = locks + BARRIER_LOCKS_OFFSET;
    int* sched = locks + MOE_SCHED_OFFSET;
    locks += group_idx * MAX(hidden_dim, intermediate_dim) / 128;

    int ticket = group_idx;

    int start = 0;
    int end = 0;
    int expert_idx = 0;
    int expert_idx_assign = 0;
    for (; expert_idx < num_experts; ++expert_idx)
    {
        start = end;
        end += expert_count[expert_idx];
        int token_count = end - start;

        if (token_count == 0) continue;
        if (token_count > max_tokens_per_expert) continue;
        if (expert_idx_assign++ != ticket) continue;

        // Base stream weights
        const uint16_t* exp_gate_trellis = gate_trellis[expert_idx];
        const half* exp_gate_suh = gate_suh[expert_idx];
        const half* exp_gate_svh = gate_svh[expert_idx];
        const uint16_t* exp_up_trellis = up_trellis[expert_idx];
        const half* exp_up_suh = up_suh[expert_idx];
        const half* exp_up_svh = up_svh[expert_idx];
        const uint16_t* exp_down_trellis = down_trellis[expert_idx];
        const half* exp_down_suh = down_suh[expert_idx];
        const half* exp_down_svh = down_svh[expert_idx];

        // Delta stream weights; a null gate trellis marks an unpromoted expert
        // (uniform branch across the group: every thread reads the same entry)
        const uint16_t* exp_gate2_trellis = gate2_trellis[expert_idx];
        const bool has_delta = exp_gate2_trellis != nullptr;

        // Gather + per-stream input hadamard for g, u
        auto had_gather_gu_in = [&]()
        {
            const int warps_per_token = hidden_dim / 128;
            const int total_warps = token_count * warps_per_token;
            const int64_t* top_x = token_sorted + start;
            const half* exp_gate2_suh = has_delta ? gate2_suh[expert_idx] : nullptr;
            const half* exp_up2_suh = has_delta ? up2_suh[expert_idx] : nullptr;
            for (int warp_idx = warp_idx0; warp_idx < total_warps; warp_idx += warps_per_group)
            {
                int token_idx = top_x[warp_idx / warps_per_token];
                int token_off = warp_idx % warps_per_token;
                const half* in_ptr = hidden_state + token_idx * hidden_dim + token_off * 128;
                had_hf_r_128_inner<true, false>
                    (in_ptr, temp_state_g + 128 * warp_idx, exp_gate_suh + 128 * token_off, 0.088388347648f);
                had_hf_r_128_inner<true, false>
                    (in_ptr, temp_state_u + 128 * warp_idx, exp_up_suh + 128 * token_off, 0.088388347648f);
                if (has_delta)
                {
                    had_hf_r_128_inner<true, false>
                        (in_ptr, temp_state_g2 + 128 * warp_idx, exp_gate2_suh + 128 * token_off, 0.088388347648f);
                    had_hf_r_128_inner<true, false>
                        (in_ptr, temp_state_u2 + 128 * warp_idx, exp_up2_suh + 128 * token_off, 0.088388347648f);
                }
            }
            group_barrier(group_idx, group_size, barrier_counters_sense);
        };

        had_gather_gu_in();

        // g, u GEMMs (both streams)
        exl3_moe_dual_gemm_loop<Kg1, cb_a, MOE_TILESIZE_N>
            (temp_state_g, temp_intermediate_g, exp_gate_trellis, token_count, hidden_dim, intermediate_dim, locks);
        exl3_moe_dual_gemm_loop<Ku1, cb_a, MOE_TILESIZE_N>
            (temp_state_u, temp_intermediate_u, exp_up_trellis, token_count, hidden_dim, intermediate_dim, locks);
        if (has_delta)
        {
            exl3_moe_dual_gemm_loop<Kg2, cb_b, MOE_TILESIZE_N>
                (temp_state_g2, temp_intermediate_g2, exp_gate2_trellis, token_count, hidden_dim, intermediate_dim, locks);
            exl3_moe_dual_gemm_loop<Ku2, cb_b, MOE_TILESIZE_N>
                (temp_state_u2, temp_intermediate_u2, up2_trellis[expert_idx], token_count, hidden_dim, intermediate_dim, locks);
        }
        group_barrier(group_idx, group_size, barrier_counters_sense);

        // Output hadamard g/u (+stream sum) + activation + per-down-stream staging
        auto had_guad = [&]()
        {
            const int warps_per_token = intermediate_dim / 128;
            const int total_warps = token_count * warps_per_token;
            const half* exp_gate2_svh = has_delta ? gate2_svh[expert_idx] : nullptr;
            const half* exp_up2_svh = has_delta ? up2_svh[expert_idx] : nullptr;
            const half* exp_down2_suh = has_delta ? down2_suh[expert_idx] : nullptr;
            for (int warp_idx = warp_idx0; warp_idx < total_warps; warp_idx += warps_per_group)
            {
                int token_off = warp_idx % warps_per_token;
                if (has_delta)
                    had_hf_r_128_guad_dual_inner
                    (
                        temp_intermediate_g + 128 * warp_idx,
                        temp_intermediate_u + 128 * warp_idx,
                        temp_intermediate_g2 + 128 * warp_idx,
                        temp_intermediate_u2 + 128 * warp_idx,
                        temp_intermediate_g + 128 * warp_idx,
                        temp_intermediate_g2 + 128 * warp_idx,
                        exp_gate_svh + 128 * token_off,
                        exp_up_svh + 128 * token_off,
                        exp_gate2_svh + 128 * token_off,
                        exp_up2_svh + 128 * token_off,
                        exp_down_suh + 128 * token_off,
                        exp_down2_suh + 128 * token_off,
                        0.088388347648f,
                        act_limit,
                        act_function
                    );
                else
                    had_hf_r_128_guad_inner
                    (
                        temp_intermediate_g + 128 * warp_idx,
                        temp_intermediate_u + 128 * warp_idx,
                        temp_intermediate_g + 128 * warp_idx,
                        exp_gate_svh + 128 * token_off,
                        exp_up_svh + 128 * token_off,
                        exp_down_suh + 128 * token_off,
                        0.088388347648f,
                        act_limit,
                        act_function
                    );
            }
            group_barrier(group_idx, group_size, barrier_counters_sense);
        };

        had_guad();

        // d GEMMs (both streams)
        exl3_moe_dual_gemm_loop<Kd1, cb_a, MOE_TILESIZE_N>
            (temp_intermediate_g, temp_state_g, exp_down_trellis, token_count, intermediate_dim, hidden_dim, locks);
        if (has_delta)
        {
            exl3_moe_dual_gemm_loop<Kd2, cb_b, MOE_TILESIZE_N>
                (temp_intermediate_g2, temp_state_g2, down2_trellis[expert_idx], token_count, intermediate_dim, hidden_dim, locks);
        }
        group_barrier(group_idx, group_size, barrier_counters_sense);

        // Output hadamard for d + scatter add (single atomic pass for both streams)
        auto had_d_out = [&]()
        {
            const int warps_per_token = hidden_dim / 128;
            const int total_warps = token_count * warps_per_token;
            const int64_t* top_x = token_sorted + start;
            const half* weights = weight_sorted + start;
            const half* exp_down2_svh = has_delta ? down2_svh[expert_idx] : nullptr;
            for (int warp_idx = warp_idx0; warp_idx < total_warps; warp_idx += warps_per_group)
            {
                int token_idx = top_x[warp_idx / warps_per_token];
                half weight = weights[warp_idx / warps_per_token];
                int token_off = warp_idx % warps_per_token;
                float* out_ptr = output_state + token_idx * hidden_dim + token_off * 128;
                if (has_delta)
                    had_hf_r_128_d_dual_inner
                    (
                        temp_state_g + 128 * warp_idx,
                        temp_state_g2 + 128 * warp_idx,
                        out_ptr,
                        exp_down_svh + 128 * token_off,
                        exp_down2_svh + 128 * token_off,
                        0.088388347648f * __half2float(weight)
                    );
                else
                    had_hf_r_128_d_inner
                    (
                        temp_state_g + 128 * warp_idx,
                        out_ptr,
                        exp_down_svh + 128 * token_off,
                        0.088388347648f * __half2float(weight)
                    );
            }
        };

        had_d_out();

        if (block_idx == 0 && threadIdx.x == 0)
            sched[2 + group_idx] = num_groups + atomicAdd(&sched[0], 1);
        group_barrier(group_idx, group_size, barrier_counters_sense);
        ticket = sched[2 + group_idx];
    }

    if (block_idx == 0 && threadIdx.x == 0)
    {
        cuda::atomic_ref<int, cuda::thread_scope_device> next_ticket(sched[0]);
        cuda::atomic_ref<int, cuda::thread_scope_device> retired_groups(sched[1]);
        int retired = retired_groups.fetch_add(1, cuda::memory_order_acq_rel);
        if (retired == num_groups - 1)
        {
            next_ticket.store(0, cuda::memory_order_relaxed);
            retired_groups.store(0, cuda::memory_order_relaxed);
        }
    }
}
