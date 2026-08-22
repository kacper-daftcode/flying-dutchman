# FD pack format — specification (pack-v3)

Status: **normative** for pack-v3, the format both first consumers serve
today. Bit-level decode semantics are defined by the layer-2 CPU oracle
(`fd/ref/exl3_cpu_ref.py`) and its committed golden vectors; where prose
and oracle disagree, the oracle wins. Changes to this document are
versioned (pack-v3 → pack-v4, …) and go through the governance annex
process; the spec never forces requantization of existing artifacts.

## 1. Scope and model

A **pack set** stores the routed-expert projections of one transformer
layer per file, quantized with the EXL3 bitshift-trellis scheme
(QTIP-derived; 16×16 tiles, L=16 states, computed Gaussian codebooks —
no lookup tables). Two streams exist per layer:

- **base** — the always-resident low-bit plan;
- **delta** — an independently quantized residual, SHA-bound to its
  exact base file, promotable/evictable at runtime.

Reconstruction of a promoted projection is

```
W ≈ reconstruct(base) + reconstruct(delta)
```

with the sum taken **pre-activation** (before the gated non-linearity of
the MLP). Non-promoted experts serve `reconstruct(base)` alone. The delta
is a *fresh residual quantization* (its own regularization: sign vectors,
scales and trellis fit on `W − reconstruct(base)`), not a bit-plane
refinement of the base code.

Everything else of the model (attention, routers, shared experts, norms)
is out of scope: it serves from master precision on the consumer side.

## 2. Container

- One safetensors file per layer and stream:
  `<prefix>-l{L}.safetensors` (base) and
  `<prefix>-delta-l{L}.safetensors` (delta), with `{L}` a zero-padded
  transformer layer index.
- Headers are **canonical**: JSON keys sorted in code-point order, header
  padded so the data section starts 8-byte aligned
  (`fd/tools/canonical_safetensors.py` verifies or rewrites atomically).
  Canonical headers make the file SHA-256 a usable secondary fingerprint;
  the primary identity is always per-tensor bytes.
- Every pack file is accompanied by a JSON manifest
  (`<file>.manifest.json`) — see §5.

## 3. Key schema and tensors

Base stream keys, per routed expert `E` and projection
`proj ∈ {w1 (gate), w3 (up), w2 (down)}`:

```
e{E}.{proj}.k{K}.trellis    int16, packed trellis codes
e{E}.{proj}.k{K}.suh        fp16, input-side sign/scale vector (per channel)
e{E}.{proj}.k{K}.svh        fp16, output-side sign/scale vector (per channel)
```

Delta stream keys are identical with `dk{K}` in place of `k{K}`.

- `K` is the bitrate in bits per weight for that tensor (rung). A pack MAY
  carry several rungs of the same projection (e.g. `k1`, `k2`, `k3` of
  `w2`); the serving profile chooses which rung is resident.
- The trellis tensor stores `256·K/16` int16 words per 16×16 weight tile,
  in the quantizer's `(in, out)` orientation after the Hadamard pair,
  with the tile/lane permutation of the reference implementation. Window
  extraction, the fragment map and the packing order are defined by the
  oracle (`unpack windows`/`decode_tile`) and covered exhaustively by the
  goldens.
- `suh`/`svh` fold the random signs and per-channel RMS scales of the
  incoherence processing; the dequant chain applies a **blockwise 128-point
  Sylvester Hadamard** on both sides:
  `W = diag(suh)·H₁₂₈ᵀ·decode(trellis)·H₁₂₈·diag(svh)` (per 128-block,
  with the oracle's normalization).

## 4. Codebooks

Codes are computed, not stored. Three codebooks are first-class; each
tensor's codebook is recorded in the manifest, and a serving stack selects
the decoder **per stream**:

| id | name | decode of a 16-bit window word `w` |
|---|---|---|
| 0 | `3inst` | 3-instruction arithmetic decode (reference in the oracle) |
| 1 | `mcg`   | `v = (w · 0xCBAC1FED) & 0xFFFFFFFF`, then the shared epilogue |
| 2 | `mul1`  | `v = (w · 0x83DCD12D) & 0xFFFFFFFF`, byte-sum epilogue `+0x6400` |

All three target the same `codebook_scale = 1.24371088` fit of N(0, 1).
Decode is **bit-exact** territory: implementations must reproduce the
oracle's fp16 outputs exactly (NaN-class equality; the quantizer never
emits codes decoding to non-finite values, but backends must agree
bit-for-bit on all finite ones). The exhaustive 65 536-window tables per
codebook in `fd/ref/golden/` are the conformance surface.

A pack set MAY mix codebooks across streams (e.g. base `3inst` + delta
`mul1`); consumers must not assume one global codebook.

## 5. Manifests and provenance

Every pack file carries a manifest with at least:

- geometry: `layer`, expert list, per-projection rungs present
  (`kd13`/`kd2`-style fields for deltas), codebook per stream;
- **binding**: a delta manifest carries `base_pack_sha256` — the SHA-256
  of the exact base file it was fit against. Consumers MUST verify the
  pairing before serving base+Δ; a rebuilt or repaired base layer
  invalidates its delta.
- `file_sha256` of the emitted file itself (computed on the canonical
  form);
- **provenance** (required for new builds): `master` (source repo/path,
  config SHA, dtype), `capture` (SHA-256 per Hessian/activation input),
  `quantizer_sha` (toolchain commit), build `image` and GPU `sku`. The
  quantization pipeline is bitwise SKU-sensitive: per-layer repairs must
  be built on the recorded SKU or the delta must be rebuilt.
- optional QA fields: per-tensor proxy error, residual relatives,
  block-level validation cells.

## 6. Serving profiles (informative)

The production profile of the first consumers:

- base `3inst`, per-projection rungs `(w1, w3, w2) = (2, 2, 1)` ≈ 1.67 bpw
  resident;
- delta `mul1`, rungs `(2, 2, 3)`; promoted expert ≈ 4.0 bpw total;
- decode cost class of the base is preserved: promotion adds the delta
  stream decode, it never re-quantizes.

Profiles are a consumer choice; the format only fixes the container, the
key schema, the codebook semantics and the SHA binding.

## 7. Conformance

An implementation claims pack-v3 support when, against `fd/ref/`:

1. codebook decode is bit-exact on the exhaustive 65 536-window table of
   every codebook it serves;
2. tile reconstruction is bit-exact on the committed tile goldens and on
   randomized K∈{1..4} tensors;
3. the float dequant chain stays within the fp64-anchor band declared for
   its precision class (fp32 chains: ~2e-6 relative; half-input chains
   are graded per consumer contract);
4. for base+Δ serving: the pre-activation sum semantics and the SHA
   binding check of §5.
