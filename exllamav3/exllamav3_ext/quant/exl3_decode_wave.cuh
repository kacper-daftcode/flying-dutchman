#pragma once

#include <ATen/Tensor.h>

// Decode-wave path for the pack-v3 serving pair (track 3.0 verdict): the
// whole MoE layer as four plain (non-cooperative) launches —
//   [stage-in] -> [up wave] -> [act + stage-down] -> [down wave + scatter]
// with a flat (slot x column-group) work queue inside each wave and no
// grid.sync / group barriers / ticket scheduling anywhere. The wave GEMV
// core is the exl3_gemv_kernel main loop (warp k-split, register prefetch
// ring, in-warp shuffle extraction, fp16 MMA with fp32 fold) with the
// hadamard stages lifted out into the neighbouring kernels.
//
// Batched M<=8 (row-guarded): the caller expands the decode batch into
// num_active = M*top_k (token, expert) instances and hands them all to ONE
// launch set (not M sequential M=1 waves — that serialised the GPU and lost
// batching). Each instance is an independent M=1 GEMV over its own token
// row; the only per-instance state is which token row it reads (stage-in)
// and scatters into (output). DS4 has 256 experts / top-6 so at M<=8 the
// <=48 picks barely overlap — the expand is near-optimal and needs no dedup,
// and its launch shape is fixed for a given M (cudagraph-safe). At M=1 the
// row tables are all zero and the na==6 fast path is unchanged.
//
// hidden_state / output_state carry M rows. up_slot_row / dn_expert_row give
// the token row each up-slot / expert-instance belongs to (int32; built by
// the caller as repeat_interleave(arange(M), top_k)). base down stream is a
// real 1 bpw (K1) register-form extraction.
void exl3_decode_wave_dual
(
    const at::Tensor& hidden_state,     // (M, H) fp16
    const at::Tensor& output_state,     // (M, H) fp32, zero-initialized
    const at::Tensor& weights,          // (num_active,) fp16 routing weights

    // Per-instance token-row maps (row-guard):
    const at::Tensor& up_slot_row,       // (4*num_active,) int32: token row per up-slot
    const at::Tensor& dn_expert_row,     // (num_active,) int32: token row per expert-instance

    // Compacted per-active-expert pointer tables, slot-major layouts:
    // ups: [gb(0..n), ub(0..n), gd(0..n), ud(0..n)] -> 4*num_active slots
    const at::Tensor& up_trellis_ptrs,   // (4*num_active,) int64
    const at::Tensor& up_suh_ptrs,       // (4*num_active,) int64
    const at::Tensor& up_svh_ptrs,       // (4*num_active,) int64
    // downs: [db(0..n), dd(0..n)] -> 2*num_active slots
    const at::Tensor& down_trellis_ptrs, // (2*num_active,) int64
    const at::Tensor& down_suh_ptrs,     // (2*num_active,) int64
    const at::Tensor& down_svh_ptrs,     // (2*num_active,) int64

    // Scratch, caller-allocated:
    const at::Tensor& a_had,            // (4*num_active, H) fp16
    const at::Tensor& c_up_raw,         // (4*num_active, I) fp16
    const at::Tensor& d_in,             // (2*num_active, I) fp16
    const at::Tensor& c_down_raw,       // (2*num_active, H) fp16

    const float act_limit,
    const int num_active
);
