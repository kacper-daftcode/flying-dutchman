# GLM-5.2 + Kimi-K3 EXL3 packs — internal sync note for Sinter (2026-08-08, K3 added 2026-08-10)

Fleet → Sinter distribution of the first §13.1-policy pack sets:
GLM-5.2 (full FP8 master, cell verdict PASS — charter annex 13.1a,
v1.9 after the concurrent-v1.8 merge) and Kimi-K3 (official mxfp4
master — the export-as-master exception of 13.1). Both carry the
v1.8-directive base profile: base 3INST (2,2,1) + Δ MUL1 (2,2,3) —
directly consumable by the Sinter 2-pass track. Numbers live in the
fleet ledger per D0.5; this note is the artifact contract: what
exists, how it is laid out, how to verify a copy byte-for-byte.

PRE-PUBLICATION NOTE: this file names fleet-internal hosts/paths — it
is on the §8.1 cut list for the public release.

## 1. Inventory

| artifact | where (fleet rtx box) | size |
|---|---|---|
| base packs (75 layers) | `/workspace/moet-serve-glm52/exl3-packs-glm52/exl3-l{03..77}.safetensors` + `.manifest.json` | ~283 GB (w13@K2 + w2@K1/K2/K3 rungs) |
| delta packs (75 layers) | `.../exl3-packs-glm52/delta/exl3-delta-l{03..77}.safetensors` + `.manifest.json` | ~198 GB |
| checksums | `.../exl3-packs-glm52/SHA256SUMS` (all 300 files, sha256) | — |
| capture (optional) | `/workspace/glm52-capture/` (H_layer{00..74}.pt, x_layer{00..74}.pt, mapping.json, stats.json, capture-manifest.json) | 32 GB |
| master | `zai-org/GLM-5.2-FP8` (HF; local mirror `/workspace/glm-5.2-fp8`) | 704 GB |

Layer numbering: file names use TRANSFORMER indices (GLM: 78 layers,
first 3 dense ⇒ MoE = l03..l77). Capture files use MoE ordinals with
`mapping.json` translating (ordinal = transformer − 3).

## 2. Format contract (pack-v3, unchanged from DS4 0731)

- Base streams: keys `e{E}.{w1|w3|w2}.k{K}.{trellis|suh|svh}`,
  **3INST codebook**, serving K-mix: w1/w3 @K2, w2 @K1 (+K2/K3 rungs
  present in base files for flexibility).
- Delta streams: keys `e{E}.{w1|w3|w2}.dk{K}.{trellis|suh|svh}`,
  **MUL1 codebook**, production allocation base (2,2,1) + Δ (2,2,3)
  (`--base-w2k 1 --kd13 2 --kd2 3`); independent-residual
  construction; decode = reconstruct(base) + reconstruct(delta),
  sum pre-SwiGLU (charter layer-1 semantics).
- **SHA binding (ABI rule)**: every delta manifest carries
  `base_pack_sha256` of its exact base file — verify before pairing;
  a repaired/rebuilt base layer invalidates its delta.
- dtypes: trellis int16 (packed), suh/svh fp16.
- Tensor orientation: quantizer form (in, out) after the Hadamard
  pair — identical to K223/0731 conventions; conformance vectors in
  `dutchman/ref/` cover both codebooks exhaustively (charter step 2).
- Expert projections quantized: routed w1=gate/w3=up/w2=down
  ([2048×6144]/[2048×6144]/[6144×2048] per expert, 256 experts,
  75 layers). Shared expert, attention, router: NOT in packs (serve
  from master precision).
- GLM SwiGLU has **no clamp** (do not reuse DS4's SWIGLU_LIMIT in any
  H2 recompute).

## 3. Provenance (charter §12.3 fields, in every manifest)

`provenance = {master(repo, config_sha256, dtype), capture(sha256 per
H/x file), quantizer_sha, image, sku}`. Build SKU = **RTX PRO 6000
Blackwell** (all six lanes; single-SKU rule) — layer repairs must
match it or trigger a delta rebuild. `quantizer_sha =
9b3d4a45d166d9c0ad40445c48ea121765c14073` (fd main; backfilled field —
marker inside explains; fixed forward by FD_SHA env, commit f1dce74).

## 4. Fetch + verify

From a host with fleet-box access (pattern; ~480 GB, plan the window):

```bash
rsync -a --info=progress2 \
  rtx:/workspace/moet-serve-glm52/exl3-packs-glm52/ ./glm52-packs/
cd glm52-packs && sha256sum -c SHA256SUMS   # 300 files, all OK expected
```

Alternatively the fleet can push to an agreed staging path on fin-02
once ~0.5 TB is free there — request via a ledger row (the box-wide
coordination ledger remains the ops channel, D0.5).

Spot-check pairing before use (per layer): `base_pack_sha256` in
`delta/exl3-delta-l{NN}.manifest.json` == `sha256sum
exl3-l{NN}.safetensors`.

## 4a. Kimi-K3 pack set (2026-08-10)

| artifact | where (fleet rtx box) | size |
|---|---|---|
| base packs (92 layers) | `/workspace/moet-serve-k3-exl3/exl3-l{01..92}.safetensors` + `.manifest.json` | ~1.1 TB (w13@K2 + w2@K1/K2/K3 rungs) |
| delta packs (92 layers) | `.../moet-serve-k3-exl3/delta/exl3-delta-l{01..92}.safetensors` + `.manifest.json` | ~743 GB |
| checksums | `.../moet-serve-k3-exl3/SHA256SUMS` (368 files) | — |
| capture | `/workspace/k3-capture/` (H/x per MoE ordinal, LATENT space 3584; mapping.json: ordinal = layer − 1) | 54 GB |

K3 deltas vs the GLM contract (everything else identical):

- experts live in LATENT space: w1/w3 = 3584→3072, w2 = 3072→3584,
  **896 routed experts** per layer, MoE layers l01..l92 (layer 0 dense);
  the latent down/up projections and `routed_expert_norm` around the
  experts stay master-precision (serving side).
- activation = **SiTU with BOTH transforms** (beta=4.0,
  linear_beta=25.0: gate' = β·tanh(g/β)·sigmoid(g), up' =
  λ·tanh(u/λ)) — any H2 recompute must reproduce both; parameters are
  recorded in every manifest (`provenance.situ`).
- master = official Kimi-K3 mxfp4 (compressed-tensors, g32); dequant
  reference = `kimi-k3-analysis/dequant_subset6.py` (byte-equal in our
  loaders).
- build SKU = **RTX PRO 6000 Blackwell SERVER Edition** (fin-01,
  8 lanes, single SKU) — note this differs from the GLM set's
  Workstation Edition; per-layer repairs must match the set's SKU.
- quantizer_sha = a15a482 (FD main; via FD_SHA env — no backfill
  needed this time).
- in-flight validation: every delta manifest carries block_rel cells
  every 128 experts (sweep: p50 0.0764 / max 0.1042 over 644 cells)
  and per-tensor resid_rel; base manifests carry per-tensor proxy_err
  (p50 0.0236 / p99 0.1628).

## 5. Cell verdict pointer

Charter annex 13.1a (v1.9): shipped packs measure **1.85× below the
official NVFP4** (block rel-RMS geomean, 4.0 vs 4.5 bpw, offline
methodology of the Qwen3.6 cell). Full tables:
fleet ledger + `exl3-sr-poc/results/glm52_grid_L{5,40,74}.json`.
HF publication is deferred until the FD public release (user
directive 2026-08-08); until then this internal channel is the only
distribution.
