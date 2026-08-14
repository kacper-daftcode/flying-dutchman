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
| `base_delta.py` | the fork's standing audit: in-tree delta vs the pinned upstream base tag (reads the tag from `UPSTREAM.md`) |

Model-family capture rigs, comparison grids and the fleet's container
launchers are not part of the product tree; the toolchain here consumes
their outputs through the documented mount conventions (`/model`,
`/capture`, `/poc/results`) or explicit CLI paths.
