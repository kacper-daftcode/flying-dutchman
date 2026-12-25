#pragma once

#include <ATen/Tensor.h>
#include <string>
#include <vector>

// WIDE-GRID decode-wave route for MUL1 (cb2) base-only packs, K per layer.
//
// The group-of-6 launchers (exl3_decode_wave_dual_m8 / _m16) run a layer as
// G groups x five launches; on a 256-expert top-8 model that is up to 43
// groups per layer call and the launch + stage latency per group (~40 us
// measured) outweighs the canons from 4 token rows on. The M8 decode-wave
// canons are slot-agnostic (slot = CTAID / GROUPS, pointer = d_tr[slot],
// A / C offset = slot * stride), so ONE launch can cover every routed
// expert of the step. This file adds that launch shape next to the
// existing launchers; nothing of theirs is changed.
//
//   0 [build]    one small CTA: routing (T, k) -> slot tables (optional)
//   1 stage_in   2n slots x 8 rows x H/128 tasks      -> a_had  (2n, 8, H)
//                (+ T x H/128 tasks zeroing the output when asked)
//   2 up canon   grid 2n * (I/32) x 512 threads       -> c_up   (2n, 8, I)
//   3 act        n x 8 x I/128 tasks                  -> d_in   (n, 8, I)
//   4 down canon grid n * (H/32) x 512|256 threads    -> c_down (n, 8, H)
//   5 out        n x 8 x H/128 tasks, atomic scatter  -> out    (T, H)
//
// SLOTS (expert-major): expert slot s owns up slots 2s (gate) and 2s+1
// (up) and down slot s. A slot carries one expert and at most 8 token
// rows, prefix-packed from row 0 (the canon guards test row 0 only); an
// expert routed by more than 8 rows of the step takes further slots (its
// trellis is decoded once per slot). row_map (n, 8) int32 = token row or
// -1; row_weights (n, 8) FLOAT32 (the scatter multiplies in fp32 anyway).
//
// SLOT TABLES: one int64 buffer of 9 * n_cap device addresses,
//   [0, 2n)  up trellis   [2n, 4n) up suh   [4n, 6n) up svh    (2s = gate, 2s+1 = up)
//   [6n, 7n) down trellis [7n, 8n) down suh [8n, 9n) down svh  (n = n_cap = row_map.size(0))
// built either by the caller or by exl3_wave_wide_build_slots from the
// per-layer pointer table ptab (9, E) int64 with rows
//   0 g.trellis 1 u.trellis 2 g.suh 3 u.suh 4 g.svh 5 u.svh 6 d.trellis 7 d.suh 8 d.svh.
//
// GEOMETRIES (H = 6144): whole experts I = 2048 (gate/up 6144 -> 2048,
// down 2048 -> 6144), the TP4 rank slice I = 512 (gate/up 6144 -> 512,
// down 512 -> 6144, 256-thread down CTAs), and the TP8 rank slice I = 256
// (gate/up 6144 -> 256, down 256 -> 6144, 256-thread down CTAs). The trellis
// is the checkpoint's tensor as stored (gate/up: [H/16][I/16][16K] int16,
// down: [I/16][H/16][16K]); a rank slice is the contiguous copy of its
// I-range. Planes must be 8-byte aligned at K <= 4 and 16-byte aligned at
// K = 5 / 6.
//
// CANONS, by name, from VLLM_MOE_W2_EXL3_WAVE_WIDE_CUBIN_DIR (fallback:
// VLLM_MOE_W2_EXL3_WAVE_M8_CUBIN_DIR), K = bits in 3..6:
//   gate/up  uk{K}_m8[w]_k6144[_n512|_n256].cubin  entry exl3_wave_uk{K}cb2
//   down     dk{K}_m8[g][_k512|_k256]_n6144.cubin  entry exl3_wave_dk{K}cb2
// Guarded TP4/TP8 slices also accept the gen_glm54_exl3_sass.py naming
// fallback (glm54_moe_{u,d}k{K}_m8g_*_{l2ef,l2norm}.cubin, entry == stem).
// ([w] / [g] = the guarded canons: gate/up guard expert-major (expert =
// up slot >> 1), down guard div192.) Loaded lazily per (K, geometry,
// guarded); a missing file or entry makes that set unavailable (never
// throws) and the caller keeps its other routes.
//
// CUDA GRAPHS: every launch has a fixed grid given (n_slots, T), reads its
// tables and scratch by address and takes no host decision from device
// data - legal inside stream capture. With guarded = true empty slots
// (row 0 == -1) leave in the canon prologue and are skipped by the stage
// kernels, so a captured grid is sized for the worst case of its token
// count (exl3_wave_wide_slot_cap) and costs only the guard exits of the
// slots that stay empty. With guarded = false every launched slot is
// decoded: n_slots must then be the exact live count.

// True when the canon pair of (bits, geometry, guarded) is loaded.
bool exl3_wave_wide_available(int64_t bits, int64_t size_h, int64_t size_i,
                              bool guarded);

// One line per probed set: "k3 i2048 guarded: loaded <dir>" (diagnostics).
std::string exl3_wave_wide_describe();

// Worst-case number of expert slots of a step with `tokens` rows and
// `topk` experts per row when at most `reach` distinct experts can carry
// a nonzero weight (reach = experts this rank serves). Each expert takes
// ceil(rows / 8) slots:  cap = U + (tokens * topk - U) / 8,
// U = min(tokens * topk, reach).
int64_t exl3_wave_wide_slot_cap(int64_t tokens, int64_t topk, int64_t reach);

// Device-side slot builder: ONE launch of one CTA, no host sync, fixed
// shapes (capture-safe). Assignments with weight 0 or an id outside
// [0, E) are dropped (that is how non-owned / masked pairs vanish).
// Experts ascending, an expert's rows in ascending token order, 8 per
// slot; slots beyond the live count are written empty (row -1, weight 0)
// with the pointers of expert `anchor`. Duplicate (token, expert) pairs
// add their weights.
// n_live (2,) int32 receives [live slots, 1 if live > n_cap] - written on
// the device, to be read by diagnostics only. With n_cap >=
// exl3_wave_wide_slot_cap(T, k, reach) the overflow cannot happen; if it
// does (a caller that passes a smaller capacity), slots beyond n_cap are
// DROPPED, never written out of bounds.
void exl3_wave_wide_build_slots
(
    const at::Tensor& topk_ids,          // (T, k) int64 | int32
    const at::Tensor& topk_weights,      // (T, k) float32 | half
    const at::Tensor& ptab,              // (9, E) int64
    const at::Tensor& row_map,           // (n_cap, 8) int32      out
    const at::Tensor& row_weights,       // (n_cap, 8) float32    out
    const at::Tensor& slot_tabs,         // (9 * n_cap,) int64    out
    const at::Tensor& n_live,            // (2,) int32            out
    int64_t anchor
);

// The layer: launches 1-5 over the first n_slots slots of the tables.
void exl3_decode_wave_wide
(
    const at::Tensor& hidden_state,      // (T, H) half
    const at::Tensor& output_state,      // (T, H) float32; zeroed here iff zero_output
    const at::Tensor& row_map,           // (n_cap, 8) int32
    const at::Tensor& row_weights,       // (n_cap, 8) float32
    const at::Tensor& slot_tabs,         // (9 * n_cap,) int64
    const at::Tensor& a_had,             // (>= 2 n_slots, 8, H) half scratch
    const at::Tensor& c_up,              // (>= 2 n_slots, 8, I) half scratch
    const at::Tensor& d_in,              // (>= n_slots, 8, I) half scratch
    const at::Tensor& c_down,            // (>= n_slots, 8, H) half scratch
    int64_t bits,                        // K of this layer: 3..6
    int64_t n_slots,                     // slots launched (<= n_cap)
    bool guarded,                        // guarded canons: empty slots exit
    bool zero_output,
    double act_limit
);

// Builder + layer in one call (six launches): the serving entry point.
// Always the guarded canons, n_slots = n_cap = row_map.size(0).
void exl3_decode_wave_wide_topk
(
    const at::Tensor& hidden_state,      // (T, H) half
    const at::Tensor& output_state,      // (T, H) float32
    const at::Tensor& topk_ids,          // (T, k) int64 | int32
    const at::Tensor& topk_weights,      // (T, k) float32 | half
    const at::Tensor& ptab,              // (9, E) int64
    const at::Tensor& row_map,           // (n_cap, 8) int32      work
    const at::Tensor& row_weights,       // (n_cap, 8) float32    work
    const at::Tensor& slot_tabs,         // (9 * n_cap,) int64    work
    const at::Tensor& n_live,            // (2,) int32            work
    const at::Tensor& a_had,
    const at::Tensor& c_up,
    const at::Tensor& d_in,
    const at::Tensor& c_down,
    int64_t bits,
    int64_t anchor,
    bool zero_output,
    double act_limit
);

// The serving entry point for a layer with TWO K: gate / up at `bits`, down
// at `bits_down`. The same six launches; the gate / up canon of the set of
// `bits`, the down canon of the set of `bits_down` (both pairs must be in
// the cubin directory). bits_down == bits is exl3_decode_wave_wide_topk.
void exl3_decode_wave_wide_topk_k2
(
    const at::Tensor& hidden_state,      // (T, H) half
    const at::Tensor& output_state,      // (T, H) float32
    const at::Tensor& topk_ids,          // (T, k) int64 | int32
    const at::Tensor& topk_weights,      // (T, k) float32 | half
    const at::Tensor& ptab,              // (9, E) int64
    const at::Tensor& row_map,           // (n_cap, 8) int32      work
    const at::Tensor& row_weights,       // (n_cap, 8) float32    work
    const at::Tensor& slot_tabs,         // (9 * n_cap,) int64    work
    const at::Tensor& n_live,            // (2,) int32            work
    const at::Tensor& a_had,
    const at::Tensor& c_up,
    const at::Tensor& d_in,
    const at::Tensor& c_down,
    int64_t bits,                        // K of gate and up: 3..6
    int64_t bits_down,                   // K of down: 3..6
    int64_t anchor,
    bool zero_output,
    double act_limit
);

// Measurement loop around the SAME launch code (eager only; CUDA events).
// iters layer calls; call i uses table set i % S:
//   topk_ids given (not None): slot tables are rebuilt on the device every
//     call from ptab_sets (S, 9, E)            [six launches per call]
//   topk_ids None: prebuilt slot tables slot_tab_sets (S, 9 * n_cap)
//                                                [five launches per call]
// phases: bit mask 1 stage_in, 2 up canon, 4 act, 8 down canon, 16 out,
// 32 builder. window_every > 0 adds per-phase events on every
// window_every-th call. Returns [total_ms, n_windows, build_ms, in_ms,
// up_ms, act_ms, down_ms, out_ms] (phase sums over the windowed calls).
std::vector<double> exl3_decode_wave_wide_bench
(
    const at::Tensor& hidden_state,
    const at::Tensor& output_state,
    const c10::optional<at::Tensor>& topk_ids,
    const c10::optional<at::Tensor>& topk_weights,
    const c10::optional<at::Tensor>& ptab_sets,      // (S, 9, E) int64
    const c10::optional<at::Tensor>& slot_tab_sets,  // (S, 9 * n_cap) int64
    const at::Tensor& row_map,
    const at::Tensor& row_weights,
    const at::Tensor& slot_tabs,
    const at::Tensor& n_live,
    const at::Tensor& a_had,
    const at::Tensor& c_up,
    const at::Tensor& d_in,
    const at::Tensor& c_down,
    int64_t bits,
    int64_t n_slots,
    bool guarded,
    bool zero_output,
    double act_limit,
    int64_t anchor,
    int64_t iters,
    int64_t window_every,
    int64_t phases
);
