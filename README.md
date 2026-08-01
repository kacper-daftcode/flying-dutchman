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
  toolchain, promoted from research scripts to first-party code:
  - `build_delta_pack.py` — builds residual **ΔK packs** against a quantized
    base (the fleet's serving delta-tier feeds from these; SHA-bound to the
    base pack),
  - `sr_poc.py` — quality A/B on real DS4 experts (direct K1–K4 vs
    shared-domain SR vs independent-residual; real H + activations),
  - `exl3_import.py` — stub-import of the exllamav3 quantizer + JIT ext
    inside serving containers,
  - `bench_gemm.py` — decode-shape GEMM timing (K4 vs K2+K2 pair) and
    pack→GEMM storage-path correctness,
  - `p5_defense.py`, launch scripts — validation drivers.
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
