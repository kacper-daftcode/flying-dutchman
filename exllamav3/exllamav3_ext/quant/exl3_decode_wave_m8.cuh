#pragma once

#include <ATen/Tensor.h>

// Decode-wave path at M <= 8 on the M=8-native SASS canons (charter
// 2026-08-09, F2 track A; lab-validated architecture: DESIGN 5s).
// Same five-launch layer shape as exl3_decode_wave_dual, with the four
// wave GEMVs replaced by cuLaunchKernel of the m8 cubins (decode once
// per weight, HMMA over 8 activation rows) and the three stage kernels
// generalized over rows:
//   row_map (6, 8) int32: [expert-in-group][row] = token index into the
//     hidden/output tensors, or -1 for an empty row. stage-in writes
//     zeros for empty rows (work buffers never need pre-zeroing between
//     groups/layers); the scatter stage skips them.
//   row_weights (6, 8) fp16: per (expert, row) routing weight, 0 at -1.
// The caller (glue) partitions the step's active-expert union into
// groups of 6 and calls this once per group; output_state accumulates
// across groups via the atomic scatter and is zeroed once per step by
// the caller. Fixed shape: num_active = 6, H = 4096, I = 2048.
void exl3_decode_wave_dual_m8
(
    const at::Tensor& hidden_state,      // (T, H) fp16, T >= max(row_map)+1
    const at::Tensor& output_state,      // (T, H) fp32 (NOT zeroed here)
    const at::Tensor& row_map,           // (6, 8) int32
    const at::Tensor& row_weights,       // (6, 8) fp16

    // Slot-major pointer tables for the SIX experts of this group:
    const at::Tensor& up_trellis_ptrs,   // (24,) int64 [gb, ub, gd, ud]
    const at::Tensor& up_suh_ptrs,       // (24,) int64
    const at::Tensor& up_svh_ptrs,       // (24,) int64
    const at::Tensor& down_trellis_ptrs, // (12,) int64 [db, dd]
    const at::Tensor& down_suh_ptrs,     // (12,) int64
    const at::Tensor& down_svh_ptrs,     // (12,) int64

    // Scratch, caller-allocated once and reused across groups/layers:
    const at::Tensor& a_had,             // (24, 8, H) fp16
    const at::Tensor& c_up_raw,          // (24, 8, I) fp16
    const at::Tensor& d_in,              // (12, 8, I) fp16
    const at::Tensor& c_down_raw,        // (12, 8, H) fp16

    const float act_limit,
    const int num_active
);

// Lazy loader probe for the m8 cubin set, per geometry ([N] F-B2):
// size_h 4096 -> DS4 dual set {uni_m8,ucb2_m8,k1_m8,dn3_m8}.cubin;
// size_h 6144 -> GLM BASE-ONLY set {uni_m8_k6144,k1_m8_n6144}.cubin
// (ucb2/dn3 absent by contract; the launcher skips the delta side
// stream and the glue keeps the delta buffer quadrants zeroed).
// Reads VLLM_MOE_W2_EXL3_WAVE_M8_CUBIN_DIR on first call per geometry;
// caches the verdict. False (never throws) when the env is unset, a
// file is missing or a module/entry fails to load -- the caller
// degrades to the existing routes (AFRAG loader pattern).
bool exl3_wave_m8_available(int64_t size_h = 4096);
bool exl3_wave_m8_guarded(int64_t size_h = 4096);
