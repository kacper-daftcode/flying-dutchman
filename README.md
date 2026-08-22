# Flying Dutchman

**Progressive trellis quantization for serving frontier MoE models on
consumer GPUs.** A hard fork of
[exllamav3](https://github.com/turboderp-org/exllamav3) that turns its
EXL3 (QTIP-derived) trellis quantization into a two-stream, promotable
pack format — with the specification, a CPU reference, serving kernels
and a full checkpoint-to-packs toolchain.

*The ship that never makes port; the cargo is the point.*

## The problem

Frontier mixture-of-experts models are hundreds of gigabytes of expert
weights. On consumer hardware you can either quantize hard (2-bit-class:
everything resident, quality suffers) or quantize gently (4-bit-class:
quality holds, nothing fits). Static middle grounds don't exist: a
single-rate format forces you to pick one point on that curve for the
whole model, forever.

But expert usage is not uniform — routing mass concentrates, and which
experts are hot changes with the workload. What you actually want is a
format where **residency is a runtime decision, not a conversion-time
one**: keep every expert cheap and resident, and spend your remaining
VRAM raising the precision of exactly the experts that are currently
earning it.

## The idea: base + promotable delta

Every routed-expert projection is quantized **twice**, into two
independent trellis streams:

- **base** — a low-bit plan (production profile: 2,2,1 bits for
  gate/up/down ≈ **1.67 bpw**) that is always resident and always
  decodable on its own;
- **delta** — a trellis quantization of the *residual*
  `W − reconstruct(base)`, with its own signs, scales and code path
  (production profile: 2,2,3 ≈ 2.3 bpw), stored separately and
  **SHA-bound** to the exact base file it was fit against.

A promoted expert decodes both streams and sums them **pre-activation**:
`W ≈ reconstruct(base) + reconstruct(delta)` — ≈ **4.0 bpw** total,
4-bit-class quality. A non-promoted expert serves the base alone.
Promotion and eviction are pure data movement: no requantization, no
recompute, fixed shapes (CUDA-graph-safe). The serving engine decides
*which* experts hold a delta right now — by routing heat, by a
confidence gate on the base's own logits, by replay on miss; that policy
layer deliberately lives with the engine, not in the format.

### Why a trellis, and why an independent residual

Trellis-coded quantization (QTIP) sits close to the theoretical
rate-distortion wall for Gaussian sources — at 2 bits the published gap
is a few percent (MSE 0.069 vs the 0.063 bound), so there is nothing
left to win inside a single pass. We measured the two-pass construction
against a direct 4-bit pass and it costs a small double-packing tax
(low-teens percent in block error) — that tax is the price of
progressivity, and the alternatives are worse:

- *bit-plane slicing* doesn't apply — trellis code bits have no MSB
  order;
- *embedded/nested codes* (successive-refinement style, one Viterbi
  optimizing both rates) were built and measured: the masked base's
  quality floor makes them a net loss at serving-relevant operating
  points;
- *joint constructions* that soften the base toward the pair win only
  when the delta is guaranteed resident — useful for permanently-hot
  experts (the heat-aware builder supports it), wrong as the default.

The residual of a trellis base is, empirically, Gaussian again — so the
delta reuses the same computed Gaussian codebooks, and the format stays
LUT-free: codes are *computed* in a couple of ALU instructions
(`3INST`, `MCG`, `MUL1` multipliers), never loaded from tables.

### What this buys in practice

- **2-bit-class decode cost, 4-bit-class quality where it matters** —
  base and delta of the production profile decode in the same kernel
  families; a promoted expert reads both plans fused in one launch set.
- **Per-projection, per-expert, per-layer rate allocation** — rungs are
  first-class (`k1/k2/k3…` streams may coexist in one pack); the D3
  allocator plans them under a GB budget, down-projection-heavy, driven
  by measured sensitivity curves and expert-importance scores.
- **Bit-exact reproducibility discipline** — packs carry full
  provenance (master checkpoint, capture hashes, quantizer commit,
  build GPU SKU), deltas are cryptographically bound to their base, and
  correctness is defined by a CPU oracle, not by "the GPU we built on"
  (the quantizer is measurably SKU-sensitive at the bit level; the
  serving decode is not allowed to be).

## What ships (four layers)

| layer | what | where | stability |
|---|---|---|---|
| 1 — format | pack container, key schema, codebooks, SHA-binding law, manifests | [`fd/format/SPEC.md`](fd/format/SPEC.md) | frozen, versioned |
| 2 — reference | CPU oracle + exhaustive golden vectors (65 536 windows per codebook) + conformance runner + backend/pack gates | [`fd/ref/`](fd/ref/) | stable, additive |
| 3 — kernels | serving kernels (in-tree, see below) + the lab: bench with a drift canary, parity gates with tolerance classes, 3% perf gate, SASS diff | [`fd/kernels/`](fd/kernels/) | free behind gates |
| 4 — toolchain | capture → build → validate → allocate, per model family | [`fd/tools/`](fd/tools/) | stable CLIs |

### Kernels

CUDA kernel sources live in-tree in `exllamav3/exllamav3_ext/` (the
extension builds exactly like upstream). The fork's serving path:

- **decode-wave** — the whole MoE layer step as four plain launches
  (stage-in → up wave → activation + stage-down → down wave + scatter)
  over a flat work queue: no grid-wide barriers, no ticket scheduling.
  The GEMV decodes 1/2/3-bpw trellis codes in register form and folds
  fp16 MMA into fp32. Measured ~2.7× a six-call batched-GEMM layer step
  at M=1 on RTX PRO 6000 (Blackwell) class hardware; batched M≤8 runs
  as row-guarded (token, expert) instances in one launch set.
- **dual-plan decode** — base and delta streams of a promoted expert
  decode in the same kernel (per-stream codebooks, sum before the
  activation); the same idea fused across the FFN for prefill
  (`exl3_moe_dual`).
- **hand-SASS canon route** — an optional performance line for SM120
  (M=8-native kernels that decode each weight once and MMA over 8
  rows), loaded as cubins behind the same API; built with the public
  `cubit` assembler and `blackwell-isa` tables.
- upstream-facing fixes (autotune poisoning, autotune key/cache
  behavior) are kept minimal and documented in `UPSTREAM.md`.

The definition of done for any kernel change: parity green (including
real-pack gates), perf gate green (3% threshold against a baseline, with
a canary that invalidates runs perturbed by co-tenants), and a reviewed
hot-loop assembler diff.

### Correctness model

`fd/ref/exl3_cpu_ref.py` is the normative implementation. The law has
two classes:

- **decode/reconstruct is bit-exact** — every backend must match the
  oracle bit-for-bit on all finite values (NaN-class equality), proven
  against exhaustive per-codebook window tables, not samples;
- **the float dequant chain is banded** against an fp64 anchor (fp32
  chains ~2e-6 relative; reduced-precision consumer chains graded by
  their own contract).

Two gate runners show the pattern: validate a real pack set on silicon
(`test_ref_vs_pack_0731.py`) and certify an independent backend
implementation against the oracle (`test_ref_vs_k223.py`).

## From checkpoint to packs

```
capture Hessians + activations      fd/tools/rigs/<family>_capture.py
        │
build the base packs                fd/tools/build_base_pack.py   (per-projection rungs)
        │
build the SHA-bound delta packs     fd/tools/build_delta_pack.py  (independent residual)
        │
validate reconstruction             fd/tools/validate_base_pack.py, fd/ref/
        │
plan residency under a budget       fd/tools/d3_alloc_plan.py, d3_heataware_pack.py
```

Family rigs (capture + quality grids against official baselines + pack
builders) exist for DeepSeek-V4-Flash, GLM-5.2 (FP8 master), Kimi-K3
(mxfp4 master, latent-space experts), Moonlight-16B and Qwen3.6 —
`fd/tools/README.md` has the index. Quantization policy: packs are built
from the **fullest official checkpoint available** (BF16/FP8 master),
not from secondary 4-bit exports — re-quantizing an export stacks two
quantization errors.

## Serving integrations

Flying Dutchman owns the format, the reference, the kernels and the
toolchain. Serving *policy* — delta pools, confidence gates, replay,
paging, prefetch — belongs to the engines that consume it: a CUDA/SM120
vLLM-based server (Black Pearl) and a Metal/Apple-Silicon engine
(Sinter) are the first two, with the CPU oracle as the shared
correctness gate between all of them.

## Relationship to upstream

- Hard fork of exllamav3, pinned to an upstream release tag
  (currently **v1.4.2**); `python3 fd/tools/base_delta.py` prints the
  live delta against the base at any time.
- The compiled extension **diverges from upstream wheels**
  (since 2026-08-04): install this fork from source. Bug fixes that
  belong upstream are offered back as PRs.
- Everything upstream is MIT and stays MIT (`LICENSE`); attribution and
  the fork's own contributions are spelled out in `NOTICE` and
  `UPSTREAM.md`.

## Install

```bash
git clone <this repo> && cd flying-dutchman
pip install -e .        # compiles exllamav3_ext for your torch/CUDA, as upstream
```

Python tooling runs with `PYTHONPATH=fd/tools:fd/ref:fd/tools/rigs`.
Conversion for architectures upstream supports also works through the
stock `convert.py`.

## Repo layout

```
exllamav3/…          upstream tree at the pinned base + in-tree kernel work
fd/                  the product: format / ref / kernels / tools
internal/            development kitchen (campaign docs, resolved research
                     probes, fleet launchers) — not part of releases
AGENTS.md            working contract for contributors/agents
UPSTREAM.md          base ledger: pinned tag, jump log, ext-divergence notice
```
