#pragma once

#include <ATen/Tensor.h>

// Decode-wave path for the pack-v3 serving pair at M=1 (track 3.0 verdict):
// the whole MoE layer as four plain (non-cooperative) launches —
//   [stage-in] -> [up wave] -> [act + stage-down] -> [down wave + scatter]
// with a flat (slot x column-group) work queue inside each wave and no
// grid.sync / group barriers / ticket scheduling anywhere. The wave GEMV
// core is the exl3_gemv_kernel main loop (warp k-split, register prefetch
// ring, in-warp shuffle extraction, fp16 MMA with fp32 fold) with the
// hadamard stages lifted out into the neighbouring kernels.
//
// v0 scope: M = 1, active experts pre-compacted by the caller, base down
// stream runs a K2 stand-in instance (no 1 bpw register-form extraction
// yet — v1 item before serving integration).
void exl3_decode_wave_dual
(
    const at::Tensor& hidden_state,     // (1, H) fp16
    const at::Tensor& output_state,     // (1, H) fp32, zero-initialized
    const at::Tensor& weights,          // (num_active,) fp16 routing weights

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
