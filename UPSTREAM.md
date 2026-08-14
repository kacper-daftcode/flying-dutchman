# UPSTREAM.md — the base ledger

Flying Dutchman is a hard fork of
[exllamav3](https://github.com/turboderp-org/exllamav3) — the second ship of
the Black Pearl fleet (see the vLLM fork's `UPSTREAM.md` for the fleet's
doctrine). This file is the single source of truth for the base we sail on,
backports between jumps, and the jump log. Append-only.

## Current base

| | |
|---|---|
| **base tag** | `v1.4.2` (turboderp-org/exllamav3, merged 2026-08-14 on user directive) |
| **in-tree delta vs base** | run `python3 dutchman/tools/base_delta.py` for the live report |
| **compiled ext delta** | **FLIPPED 2026-08-04** (kernel campaign, track 1): `exllamav3_ext` now differs from the upstream `v1.3.0` wheel — install this fork from source / our wheels; upstream wheels are no longer drop-in. First change: `force_num_sms=-1` autotune poisoning fix in `exl3_gemm`/`exl3_mgemm` (silent 26x single-B degradation when callers follow the `force_shape_idx=-1` auto convention; upstream PR planned). `base_delta.py` reports the live ext drift |
| **serving pin context** | the fleet's serving containers pinned exllamav3 `v1.2.1`; session-O assessed `v1.2.1 → v1.3.0` as kernel-identical in the window (conversion-side gains: non-finite-H fallbacks). Adopting `v1.3.0` for serving is a recipes-level bump on the Black Pearl side |

## The jump policy

- A **jump** = `git merge <new exllamav3 release tag>` + re-run of the
  conversion/pack validation (`dutchman/tools/srpoc/`) + a ledger row.
  Upstream releases are small and frequent; jump when a release carries
  quantizer/kernel/architecture support we use (DS-arch, MoE), skip pure
  app-layer releases.
- Between jumps: security fixes always; small targeted fixes
  (`git cherry-pick -x` + ledger row).
- **Format experiments land here, in-tree** — rungs, shared-domain SR,
  delta-pack construction, w2-heavy allocation. That is the point of the
  fork: the conversion/format layer stops living as scripts around a stock
  install.

## Jump log

| date | from → to | reason | notes |
|---|---|---|---|
| 2026-08-01 | — → v1.3.0 | fork creation on the newest release | conversion adopts the v1.3.0 Hessian robustness immediately; kernels unchanged vs the v1.2.1 serving pin |
| 2026-08-14 | v1.3.0 → v1.4.2 | user directive (charter §1.2 killed inbound jumps as doctrine — this is an explicit owner-ordered adoption); carries DeepseekV4 architecture support (DSA/compressor, MTP/DSpark), fused reconstruct prefill path, autotune rework, RAW FP8 loading, quantizer worker-thread inference_mode | 2 doc-only conflicts (README, env_vars); our ext delta re-verified on the new base: `force_num_sms<=0` poisoning fix NOT fixed upstream (outbound PR still applies), tune-cache anchor + decode-wave/m8/moe_dual/cb0 units untouched; MGEMM host API grew optional `size_n_list`/`c_ptrs` args (Python callers unaffected); validation verdict in the row below |

## Backport ledger

| date | upstream commit | what | why |
|---|---|---|---|
| _(none yet)_ | | | |

## Division of labor with Black Pearl (the vLLM fork)

| lives HERE (exllamav3 side) | lives in Black Pearl (vLLM side) |
|---|---|
| quantizer / conversion / pack building (`dutchman/tools/srpoc/`) | serving runtime: EXL3 base tier, Δ-pool, gate, replay (`exl3-*` branches → BP) |
| future trellis-format & kernel work (SR 2-pass, ΔK rungs, allocation) | recipes, bench system, quality certification |
| GEMM micro-bench harness (`bench_gemm.py`) | e2e decode/prefill benchmarks |
