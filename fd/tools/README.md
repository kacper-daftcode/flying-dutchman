# fd/tools — layer 4: the conversion toolchain

First-party conversion/pack tooling. CLIs are stable; internals are free.
Flat imports: run everything with `PYTHONPATH` pointing at this directory
(consumers of the conformance layer add `fd/ref` too).

| file | role |
|---|---|
| `exl3_import.py` | stub-import of the exllamav3 quantizer + JIT extension inside a serving/tooling container (`EXL3_REPO=<repo root>`) |
| `sr_poc.py` | shared library: loaders, metrics, quantizer argument helpers. Results home defaults to the `/poc/results` mount; override with `FD_RESULTS` |
| `build_base_pack.py` | base packs (3INST convention, per-projection rungs, resumable) |
| `build_delta_pack.py` | residual delta packs, SHA-bound to their exact base pack (independent-residual construction — the pack-v3 law) |
| `d4_joint_ldlq.py` | joint-LDLQ base+Δ construction (single LDLQ loop, separated feedback cascades, λ dial) — the construction behind joint-built hot-expert packs |
| `d3_heataware_pack.py` | heat-aware packs: per-projection allocation × per-expert construction (independent vs joint) driven by routing heat |
| `d3_alloc_plan.py` | the D3 budget allocator: per-projection/per-expert/per-layer rung planning under a GB budget, with an operating-mode axis; emits a versioned `alloc-plan.json` |
| `reap_score.py` | expert-importance scorer (frequency vs gate-weighted contribution), allocator input |
| `validate_base_pack.py` | pack → reconstruction parity checks |
| `canonical_safetensors.py` | canonical safetensors headers (sorted keys, 8-aligned data): verify / atomic canonicalize / selftest — makes the file SHA a usable secondary fingerprint |
| `p5_defense.py` | winning-token defense-curve driver (paired argmax scoring of base rungs vs an exact reference over any OpenAI-compatible endpoint): defense / coverage / silent-flip / fire-rate per confidence threshold |
| `base_delta.py` | the fork's standing audit: in-tree delta vs the pinned upstream base tag (reads the tag from `UPSTREAM.md`) |

## rigs/ — model-family capture, comparison and pack rigs

Everything a family needs to go from checkpoint to packs: Hessian +
activation capture, quality grids against official baselines, and the
family pack builders. Paths follow the mount conventions (`/model`,
`/capture`, `/corpus`, results under `FD_RESULTS`) and are overridable
per file.

| family | files |
|---|---|
| DeepSeek-V4-Flash | `capture_hidden.py` (capture via the checkpoint's reference impl, reconstructed from its sourceless bytecode) |
| GLM-5.2 | `glm52_capture.py`, `glm52_grid.py`, `glm_loader.py`, `build_glm_{base,delta}_pack.py` (FP8 master, 75 MoE layers) |
| GLM-5.4 | `glm54_config.py` (`GlmLoopForConditionalGeneration` config parser, 78 -> 106 loop schedule, TP1/TP4/TP8 SM120 EXL3 cubin geometry contract) |
| Kimi-K3 | `k3_capture.py` (latent-space H, mxfp4 dequant byte-parity smoke), `k3_loader.py`, `build_k3_{base,delta}_pack.py` (896 routed experts, SiTU activation) |
| Moonlight-16B | `moonlight_capture.py`, `moonlight_grid.py` (BF16 master + fp4cast comparator) |
| Qwen3.6-35B | `qwen36_capture.py`, `qwen36_grid.py` (real modelopt-NVFP4 baseline) |
| Qwen3.8-2.4T-A95B | `qwen38_capture.py` (sliding shard window — the ~2.5 TB FP8 master is never resident; skeleton extraction + resumable hidden-state snapshots), `qwen38_loader.py`, `build_qwen38_{base,delta}_pack.py` (512 experts/layer, 92 layers) |
| generic studies | `alloc_grid.py` (per-projection K-mix quality grid — the allocator's curve input), `lookahead_study.py` (routing-lookahead recall for prefetch design) |

The fleet's container launchers stay out of the product tree
(`internal/launch/`); every tool here runs in any environment that
provides the documented mounts.
