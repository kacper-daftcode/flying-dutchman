#pragma once

#include <ATen/Tensor.h>

// Decode-wave path at M <= 16 on the M=16-native SASS canons (tor C
// charter 2026-08-24 [O], F-C2; lab-validated: DESIGN 5u/5u'). GLM
// BASE-ONLY by contract (H = 6144, serving pair (2,2,1)cb0 — no delta
// canons exist for m16): single-stream five-launch layer shape, the two
// wave GEMVs are cuLaunchKernel of the m16 cubins (decode once per
// weight, HMMA over 16 activation rows — the full m16n8k16 tile).
//
// A-side buffers use the INTERLEAVED m16 layout (kernel ABI, DESIGN
// 5u): d_a16[slot][r%8][k/2][r/8][k%2] half — row pairs (r, r+8) of
// one k-pair are adjacent 4 B, so the canons' A-stage fetches
// {a01,a89}/{a23,a1011} with two LDGSTS.E.64 (the flat +8*K*2 offset
// does not fit the 12-bit LDGSTS immediate). The stage kernels here
// WRITE that layout (hadamard inner into an smem scratch, then paired
// uint2 stores); c_up/c_down stay flat [slot][16][dim] (canon outputs).
//
//   row_map (6, 16) int32: [expert-in-group][row] = token index or -1
//     (empty row; stage-in writes zeros, scatter skips). Rows must be
//     PREFIX-PACKED from row 0 (the m16g guard tests row 0 only).
//   row_weights (6, 16) fp16: routing weight per (expert, row), 0 at -1.
// The caller partitions the step's expert union into groups of 6 and
// calls once per group; output_state accumulates across groups (atomic
// scatter), zeroed once per step by the caller.
void exl3_decode_wave_dual_m16
(
    const at::Tensor& hidden_state,      // (T, H) fp16, T >= max(row_map)+1
    const at::Tensor& output_state,      // (T, H) fp32 (NOT zeroed here)
    const at::Tensor& row_map,           // (6, 16) int32
    const at::Tensor& row_weights,       // (6, 16) fp16

    // Slot-major pointer tables for the SIX experts of this group
    // (same ptab rows as the m8 route; base-only aliases apply):
    const at::Tensor& up_trellis_ptrs,   // (24,) int64 [gb, ub, gd, ud]
    const at::Tensor& up_suh_ptrs,       // (24,) int64
    const at::Tensor& up_svh_ptrs,       // (24,) int64
    const at::Tensor& down_trellis_ptrs, // (12,) int64 [db, dd]
    const at::Tensor& down_suh_ptrs,     // (12,) int64
    const at::Tensor& down_svh_ptrs,     // (12,) int64

    // Scratch, caller-allocated ZEROED once and reused across groups /
    // layers (delta quadrants of c_up / upper halves of d_in, c_down
    // must stay zero — base-only contract):
    const at::Tensor& a_had16,           // (12, 16, H) fp16 INTERLEAVED
    const at::Tensor& c_up_raw,          // (24, 16, I) fp16 flat
    const at::Tensor& d_in16,            // (12, 16, I) fp16 INTERLEAVED
    const at::Tensor& c_down_raw,        // (12, 16, H) fp16 flat

    const float act_limit,
    const int num_active
);

// Lazy loader probe for the m16 cubin set (H = 6144 GLM base-only:
// {uni_m16[g]_k6144, k1_m16[g]_n6144}.cubin, guarded set preferred).
// Reads VLLM_MOE_W2_EXL3_WAVE_M8_CUBIN_DIR (same directory family as
// m8) on first call; caches the verdict; false never throws — the
// caller degrades to the m8/mgemm routes.
bool exl3_wave_m16_available(int64_t size_h = 6144);
bool exl3_wave_m16_guarded(int64_t size_h = 6144);
