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
- **`dutchman/ref/`** — the layer-2 CPU oracle + conformance vectors
  (charter step 2): the environment-independent definition of decode
  correctness every backend certifies against.
- **`dutchman/kernels/lab/`** — the kernel campaign harness (bench,
  parity gates, perfgate, sassdiff).
- In-tree kernel work in `exllamav3_ext` (the 2026-08-04 regime flip:
  fork wheels / source installs, upstream wheels are not drop-in): the
  autotune poisoning fix, the decode-wave serving path (M=1 and the
  row-guarded M≤8 batch), the M=8-native SASS canon route, dual-plan
  MoE (`exl3_moe_dual`).

## The fork doctrine

Same as the fleet's (details: `UPSTREAM.md`):

- base = a pinned upstream release tag (**currently `v1.4.2`**); every
  upstream release is a jump candidate; between jumps only security fixes
  and ledgered cherry-picks;
- our delta is auditable at all times: `python3 dutchman/tools/base_delta.py`;
- `exllamav3_ext` **differs from upstream since 2026-08-04** (the regime
  flip announced in `UPSTREAM.md`): install this fork from source / our
  wheels; the guard reports the live ext drift.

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
