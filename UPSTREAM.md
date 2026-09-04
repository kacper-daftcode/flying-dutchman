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
| **in-tree delta vs base** | run `python3 fd/tools/base_delta.py` for the live report |
| **compiled ext delta** | **FLIPPED 2026-08-04** (kernel campaign, track 1): `exllamav3_ext` now differs from the upstream `v1.3.0` wheel — install this fork from source / our wheels; upstream wheels are no longer drop-in. First change: `force_num_sms=-1` autotune poisoning fix in `exl3_gemm`/`exl3_mgemm` (silent 26x single-B degradation when callers follow the `force_shape_idx=-1` auto convention; upstream PR planned). `base_delta.py` reports the live ext drift |
| **serving pin context** | the fleet's serving containers pinned exllamav3 `v1.2.1`; session-O assessed `v1.2.1 → v1.3.0` as kernel-identical in the window (conversion-side gains: non-finite-H fallbacks). Adopting `v1.3.0` for serving is a recipes-level bump on the Black Pearl side |

## The jump policy

- A **jump** = `git merge <new exllamav3 release tag>` + re-run of the
  conversion/pack validation (`fd/tools/` + `internal/rigs/`) + a ledger row.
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
| 2026-08-14 | v1.3.0 → v1.4.2 | user directive (charter §1.2 killed inbound jumps as doctrine — this is an explicit owner-ordered adoption); carries DeepseekV4 architecture support (DSA/compressor, MTP/DSpark), fused reconstruct prefill path, autotune rework, RAW FP8 loading, quantizer worker-thread inference_mode | 2 doc-only conflicts (README, env_vars); our ext delta re-verified on the new base: `force_num_sms<=0` poisoning fix NOT fixed upstream (outbound PR still applies), tune-cache anchor + decode-wave/m8/moe_dual/cb0 units untouched; quantizer core (`exl3_lib/`) untouched by the window — pack bit-identity carries over (C2-class revalidation not required). **Two adoption fixes:** (1) v1.4.2 grew `exl3_mgemm` by two positional args with pybind-invisible C++ defaults — 16-arg fleet ABI overload added in `bindings.cpp` (lab, srpoc bench and Black Pearl glue keep working across /fd JIT rebuilds); (2) upstream's bszm autotune-key clamp at 24 bucketed all batched shapes ≥24 into one record — measured +51%/+19% mgemm regressions at M=4/8 on the canonical DS4 layer step; fork restores exact keys. **Validation (GPU 1 PRO6000 @1680, c-fd-validate):** conformance cpu PASS + ext PASS (exhaustive 65536/65536 × 3 codebooks), real-pack 0731 gate PASS (16/16, chain rel 0.0), lab parity 37/37 PASS incl. decode-wave M=1/4/8 and the real-pack serving dispatch, perfgate PASS: wave M1/M4/M8 +0.09%/−9.7%/−10.3%, layer 6×mgemm M1..64 +0.7–1.4% (with the curated tune cache; canary clean), prefill M=2048 ~−6%. Artifacts: `results/kernels/{parity-v142-jump-C,bench-cold-v142-*}.json` + curated cache `coop-autotune-cache-c-v142-exactkeys.bin` (fleet ledger, D0.5) |
| 2026-09-04 | v1.4.2 → v1.4.6 **assessed, NOT taken** | housekeeping review (user request): upstream shipped v1.4.3–v1.4.6 (105 commits, 167 files, +18.1k/−1.8k) | **What is in it:** architectures (GlmMoeDsa = GLM 5.2, Glm5Next, Qwen4Exp = Qwen3.8-Flash-Next with NGramEmbedding/PLE, KDA mode, QSA sparse attention, DSA-on-MLA NoPE), loader disk streaming + slab allocation, CPU page-cache tier under TP, vision quantization defaults, the new qbench/optimizer pipeline (measure.py/optimize.py deprecated), convert.py robustness (dropped-tensor guard, parallel race fix). **What touches the layers we ship:** ext `quant/` only `exl3_gemm_kernel.cuh` (+46: `fd11c82` — expert-range filtering with `num_tokens > 1` now position-preserving masking instead of the TORCH_CHECK refusal; Black Pearl passes `-1, -1` and pre-filters owned experts itself, so nothing consumes it), `quantize*.cu` + `comp_units/quantize_tiles_inst_k*` (tile_len 160 / D=160 VQ for n-gram tables), `bindings.cpp` +25. **Still NOT fixed upstream:** `force_num_sms<=0` autotune poisoning (outbound PR still applies) and the bszm key clamp at 24 (fork keeps exact keys). **Quantizer:** scalar `quantize_exl3` core untouched → fleet pack bytes unaffected (C2 trivially holds); `quantize_exl3_batch` gained a pinned `_WeightStager` + tile_len 160 → the RNG-exact batch path (`FD_RNG_EXACT_BATCH`, Sinter's K223 pipeline) would need a C1-class re-cert on adoption. **Mechanics:** `git merge-tree main v1.4.6` = 1 conflict (README.md, ours). **Cost of adopting:** every consumer's flag-exact JIT cache invalidates (`/planes/torchext`, the line's `torchext-o` → recompiles at next boot), conformance + parity + perfgate re-run, Sinter C1. **Verdict:** no layer-1..4 item FD or its consumers use today; re-assess at the next pack epoch (§13.1 rebuild) or when a consumer needs an upstream feature; `fd11c82` is the only candidate for a targeted backport if Black Pearl ever wants batched mgemm under expert-range filtering |

## Backport ledger

| date | upstream commit | what | why |
|---|---|---|---|
| _(none yet)_ | | | |

## Division of labor with Black Pearl (the vLLM fork)

| lives HERE (exllamav3 side) | lives in Black Pearl (vLLM side) |
|---|---|
| quantizer / conversion / pack building (`fd/tools/` + `internal/rigs/`) | serving runtime: EXL3 base tier, Δ-pool, gate, replay (`exl3-*` branches → BP) |
| future trellis-format & kernel work (SR 2-pass, ΔK rungs, allocation) | recipes, bench system, quality certification |
| GEMM micro-bench harness (`bench_gemm.py`) | e2e decode/prefill benchmarks |
