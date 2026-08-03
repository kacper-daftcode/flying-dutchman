# Flying Dutchman

*The ship that never makes port — she doesn't have to; the cargo is the point.*

Flying Dutchman is a **hard fork of
[exllamav3](https://github.com/turboderp-org/exllamav3)** and the second ship
of the Black Pearl fleet: where [Black Pearl](../black-pearl) forks vLLM to
*serve* frontier MoE models on consumer Blackwell (SM120), this fork owns the
**quantization / conversion / pack-format layer** those deployments are built
from — EXL3 trellis quantization driven at 2-bit-class rungs with residual
delta packs.

What lives here today:

- **`dutchman/tools/srpoc/`** — the 2-pass (base + Δ) trellis-format
  toolchain, promoted from research scripts to first-party code (full
  index: `dutchman/tools/srpoc/README.md`):
  - root: pack builders (`build_base_pack.py`, `build_delta_pack.py`,
    `d3_heataware_pack.py`, SHA-bound manifests), the **D3 allocator**
    (`d3_alloc_plan.py` — budget planner with an operating-mode axis:
    fleet / static / stream), `exl3_import.py` (quantizer + JIT ext
    inside serving containers), quality drivers (`sr_poc.py`,
    `p5_defense.py`, `reap_score.py`),
  - `rigs/` — model-family capture + comparison rigs (DS4, Moonlight,
    Qwen3.6 incl. the official-NVFP4 baseline),
  - `probes/` — resolved one-shot studies (D1/D4 verdicts, alloc grid,
    routing lookahead),
  - `bench/` — GEMM decode timing, sustained-H2D envelope,
  - `launch/` — container launchers.
- The base tree itself — untouched at the pinned release for now. Format and
  kernel experiments (shared-domain SR, w2-heavy per-projection allocation,
  sparse-Δ slots) land **in-tree** as they graduate from the fleet's research
  line.

## The fork doctrine

Same as the fleet's (details: `UPSTREAM.md`):

- base = a pinned upstream release tag (**currently `v1.3.0`**); every
  upstream release is a jump candidate; between jumps only security fixes
  and ledgered cherry-picks;
- our delta is auditable at all times: `python3 dutchman/tools/base_delta.py`;
- `exllamav3_ext` is bit-identical to upstream **until the first kernel
  change** — the guard reports ext drift loudly, because it flips
  distribution from "compatible with upstream wheels" to "install this fork".

The fleet's serving containers pinned exllamav3 `v1.2.1`; `v1.2.1 → v1.3.0`
is kernel-identical (upstream changed the conversion side — non-finite-H
fallbacks — which is exactly what we want for pack rebuilds).

## Install

```bash
git clone <this repo> && cd flying-dutchman
pip install -e .    # compiles exllamav3_ext for your torch/CUDA, as upstream
```

Conversion follows upstream's `convert.py`; the delta-pack workflow is
documented in `dutchman/tools/srpoc/README.md`.

## License

MIT, same as upstream (see `LICENSE`). exllamav3 is by turboderp and
contributors; this fork's additions are the `dutchman/` tree and any in-tree
format/kernel work, offered back upstream where they fit. Provenance:
`NOTICE`.
