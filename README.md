# Flying Dutchman

*The ship that never makes port — she doesn't have to; the cargo is the point.*

Flying Dutchman is a **hard fork of
[exllamav3](https://github.com/turboderp-org/exllamav3)** and the second ship
of the Black Pearl fleet: where [Black Pearl](../black-pearl) forks vLLM to
*serve* frontier MoE models on consumer Blackwell (SM120), this fork owns the
**quantization / conversion / pack-format layer** those deployments are built
from — EXL3 trellis quantization driven at 2-bit-class rungs with residual
delta packs.

What lives here:

- **`fd/`** — the product (publishable in full; map: `fd/README.md`):
  - `fd/format/` — the pack-format specification (layer 1),
  - `fd/ref/` — the CPU oracle + exhaustive conformance vectors
    (layer 2): the environment-independent definition of decode
    correctness every backend certifies against,
  - `fd/kernels/` — the kernel layer map and the lab harness (bench,
    parity gates, perfgate, sassdiff); CUDA kernel sources live in-tree
    in `exllamav3/exllamav3_ext`,
  - `fd/tools/` — the conversion toolchain (layer 4): pack builders
    with SHA-bound manifests, the D3 budget allocator, validators,
    `exl3_import.py` (quantizer + JIT ext inside containers).
- **`internal/`** — fleet-internal campaign space (docs/charters,
  consumer gates, model-family rigs, resolved probes, benches,
  launchers). Removed wholesale at publication; see
  `internal/README.md`.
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
- our delta is auditable at all times: `python3 fd/tools/base_delta.py`;
- `exllamav3_ext` **differs from upstream since 2026-08-04** (the regime
  flip announced in `UPSTREAM.md`): install this fork from source / our
  wheels; the guard reports the live ext drift.

## Install

```bash
git clone <this repo> && cd flying-dutchman
pip install -e .    # compiles exllamav3_ext for your torch/CUDA, as upstream
```

Conversion follows upstream's `convert.py`; the delta-pack workflow is
documented in `fd/tools/README.md`.

## License

MIT, same as upstream (see `LICENSE`). exllamav3 is by turboderp and
contributors; this fork’s additions are the `fd/` tree and the in-tree
format/kernel work, offered back upstream where they fit. Provenance:
`NOTICE`.
