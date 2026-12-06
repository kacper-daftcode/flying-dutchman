#pragma once

#include <ATen/Tensor.h>

// Prefill-native m16x4 route (tor D, DESIGN 5v''/5v'''/5w): expert-major
// driver over the x4 canon pair (uni_m16x4d_k6144 + k1_m16x4_n6144) —
// 64 rows/slot (4 slabs x 16), groups of 6 experts, 5 phases per group
// (stage_in ABI-ROT -> uni -> act ABI-ROT-k1 -> k1 -> weighted atomic
// scatter). GLM base-only (H=6144, I=2048), plan (2,2,1) 3INST.

bool exl3_wave_x4_available(int64_t size_h);

void exl3_decode_wave_x4_layer
(
    const at::Tensor& hidden_state,      // (T, H) half
    const at::Tensor& output_state,      // (T, H) float
    const at::Tensor& row_map,           // (6G, 64) int32, -1 = pusty
    const at::Tensor& row_weights,       // (6G, 64) half
    const at::Tensor& up_tr_g,           // (G, 12) int64 device ptrs
    const at::Tensor& up_suh_g,          // (G, 12)
    const at::Tensor& up_svh_g,          // (G, 12)
    const at::Tensor& dn_tr_g,           // (G, 6)
    const at::Tensor& dn_suh_g,          // (G, 6)
    const at::Tensor& dn_svh_g,          // (G, 6)
    const at::Tensor& a16x4,             // (12,4,384,256) half scratch
    const at::Tensor& c_up,              // (12,64,2048) half scratch
    const at::Tensor& di16x4,            // (6,4,128,256) half scratch
    const at::Tensor& c_down,            // (6,64,6144) half scratch
    const double act_limit
);

// MUL1 (cb2) base-only variant, K per layer (K = bits in 3..6): the same
// driver over uk{K}_m16x4_k6144 + dk{K}_m16x4_n6144 (entries
// exl3_wave_uk{K}cb2 / exl3_wave_dk{K}cb2) from
// VLLM_MOE_W2_EXL3_WAVE_WIDE_CUBIN_DIR (fallback: the M8 directory).
// Same arguments and ABIs as exl3_decode_wave_x4_layer.
bool exl3_wave_x4_mul1_available(int64_t bits, int64_t size_h);

void exl3_decode_wave_x4_layer_mul1
(
    const at::Tensor& hidden_state,      // (T, H) half
    const at::Tensor& output_state,      // (T, H) float
    const at::Tensor& row_map,           // (6G, 64) int32, -1 = empty
    const at::Tensor& row_weights,       // (6G, 64) half
    const at::Tensor& up_tr_g,           // (G, 12) int64 device ptrs
    const at::Tensor& up_suh_g,          // (G, 12)
    const at::Tensor& up_svh_g,          // (G, 12)
    const at::Tensor& dn_tr_g,           // (G, 6)
    const at::Tensor& dn_suh_g,          // (G, 6)
    const at::Tensor& dn_svh_g,          // (G, 6)
    const at::Tensor& a16x4,             // (12,4,384,256) half scratch
    const at::Tensor& c_up,              // (12,64,2048) half scratch
    const at::Tensor& di16x4,            // (6,4,128,256) half scratch
    const at::Tensor& c_down,            // (6,64,6144) half scratch
    const double act_limit,
    const int64_t bits
);
