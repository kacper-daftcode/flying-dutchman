#pragma once

#include <ATen/Tensor.h>
#include <string>

// PREFILL route for MUL1 (cb2) base-only packs, K per layer: the column-split
// "x4c" canons (64 token rows per expert slot) in ONE wide launch set per
// chunk of slots. A port of the test launcher kit/layer_wide_x4_wrap.cu of
// the GLM-5.3 kernel line (agent prefill-k3) into the extension; the stage
// arithmetic is the fork's (hadamard_inner.cuh), nothing existing changes.
//
//   1 stage_in   2c slots x 4 slabs x 8 row pairs x H/128      -> a16x4  (2c, 4, H/16, 256)
//   2 up canon   grid 2c * (I/128) x 512 threads                -> c_up   (2c, 64, I)
//   3 act        c x 4 x 8 x I/128                              -> di16x4 (c, 4, I/16, 256)
//   4 down canon grid c * (H/128) x 512 threads                 -> c_down (c, 64, H)
//   5 out        c x 64 x H/128, atomic scatter (ADDS)          -> out    (T, H)
//
// SLOTS (expert-major): expert slot s = one expert x at most 64 token rows;
// it owns up slots 2s (gate) and 2s+1 (up) and down slot s. row_map (n, 64)
// int32 = token row or -1 (anywhere: staged as zeros, skipped by the
// scatter); row_weights (n, 64) half. An expert with more than 64 rows
// takes further slots.
// TABLES (device addresses, int64): up_tr / up_suh / up_svh (2n,) with
// 2s = gate, 2s+1 = up; dn_tr / dn_suh / dn_svh (n,).
// A LAYOUT: plain [slot][slab 4][slice][lane 32][16 B] on both sides (the
// rotation of the K-split x4 canons is gone).
// CANONS, by name, from VLLM_MOE_W2_EXL3_WAVE_WIDE_CUBIN_DIR (fallback
// VLLM_MOE_W2_EXL3_WAVE_M8_CUBIN_DIR), K = bits in 3..6, H = 6144:
//   I = 256  (TP8 slice)   uk{K}_m16x4c_k6144_n256.cubin  dk{K}_m16x4c_k256_n6144.cubin
//   I = 512  (TP4 slice)   uk{K}_m16x4c_k6144_n512.cubin  dk{K}_m16x4c_k512_n6144.cubin
//   I = 2048 (whole)       uk{K}_m16x4c_k6144.cubin       dk{K}_m16x4c_n6144.cubin
//   entries exl3_wave_uk{K}cb2 / exl3_wave_dk{K}cb2; exact grids, no guard.
//   TP4/TP8 slices also accept the gen_glm54_exl3_sass.py naming fallback
//   (glm54_moe_x4c_{u,d}k{K}_*_{l2ef,l2norm}.cubin, entry == stem).
// EAGER ONLY in serving (the tables are built from the routing on the host
// side of the caller); every launch is still fixed by (n, chunk).
// The output is NOT zeroed here: the caller passes a zeroed (or partially
// accumulated) buffer, so a layer can be issued in several calls.

// True when the x4c canon pair of (bits, geometry) is loaded.
bool exl3_wave_x4c_available(int64_t bits, int64_t size_h, int64_t size_i);

// One line per probed set (diagnostics).
std::string exl3_wave_x4c_describe();

void exl3_decode_wave_x4c_layer
(
    const at::Tensor& hidden_state,      // (T, H) half
    const at::Tensor& output_state,      // (T, H) float32, accumulated into
    const at::Tensor& row_map,           // (n, 64) int32
    const at::Tensor& row_weights,       // (n, 64) half
    const at::Tensor& up_tr,             // (2n,) int64
    const at::Tensor& up_suh,            // (2n,) int64
    const at::Tensor& up_svh,            // (2n,) int64
    const at::Tensor& dn_tr,             // (n,) int64
    const at::Tensor& dn_suh,            // (n,) int64
    const at::Tensor& dn_svh,            // (n,) int64
    const at::Tensor& a16x4,             // (2c, 4, H/16, 256) half scratch
    const at::Tensor& c_up,              // (2c, 64, I) half scratch
    const at::Tensor& di16x4,            // (c, 4, I/16, 256) half scratch
    const at::Tensor& c_down,            // (c, 64, H) half scratch
    int64_t bits,                        // K of this layer: 3..6
    int64_t chunk,                       // slots per launch set (<= c); 0 = all n
    double act_limit
);

// The same for a layer with TWO K: the gate / up canon of the set of `bits`,
// the down canon of the set of `bits_down` (both x4c pairs must be loaded).
void exl3_decode_wave_x4c_layer_k2
(
    const at::Tensor& hidden_state,      // (T, H) half
    const at::Tensor& output_state,      // (T, H) float32, accumulated into
    const at::Tensor& row_map,           // (n, 64) int32
    const at::Tensor& row_weights,       // (n, 64) half
    const at::Tensor& up_tr,             // (2n,) int64
    const at::Tensor& up_suh,            // (2n,) int64
    const at::Tensor& up_svh,            // (2n,) int64
    const at::Tensor& dn_tr,             // (n,) int64
    const at::Tensor& dn_suh,            // (n,) int64
    const at::Tensor& dn_svh,            // (n,) int64
    const at::Tensor& a16x4,             // (2c, 4, H/16, 256) half scratch
    const at::Tensor& c_up,              // (2c, 64, I) half scratch
    const at::Tensor& di16x4,            // (c, 4, I/16, 256) half scratch
    const at::Tensor& c_down,            // (c, 64, H) half scratch
    int64_t bits,                        // K of gate and up: 3..6
    int64_t bits_down,                   // K of down: 3..6
    int64_t chunk,                       // slots per launch set (<= c); 0 = all n
    double act_limit
);
