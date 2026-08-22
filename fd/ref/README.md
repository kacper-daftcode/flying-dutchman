# fd/ref — layer 2: the CPU oracle + conformance vectors

The quantization pipeline is bitwise GPU-SKU-sensitive, so this layer is
the **only environment-independent definition of correctness** the format
has: every backend (CUDA C++, hand-SASS, Metal, anything else) certifies
against the CPU oracle and the committed goldens — never against another
GPU.

| file | role |
|---|---|
| `exl3_cpu_ref.py` | the normative oracle: window extraction (generic-K mirror of the extension's dequant), all three codebooks (3INST/MCG/MUL1, single-rounding half semantics), fragment map, Sylvester H₁₂₈ dequant chain (fp32 mirror + fp64 anchor) |
| `make_goldens.py` | emits `golden/`: exhaustive 65 536-window codebook tables + seeded tile/chain vectors |
| `check_conformance.py` | `--impl cpu` (oracle vs the committed goldens, no GPU); `--impl ext` (the compiled extension vs the oracle on silicon: random tensors K1–4 × all codebooks + an exhaustive window sweep) |
| `golden/` | the committed conformance surface (see `fd/format/SPEC.md` §7) |
| `test_ref_vs_pack_0731.py` | pack-set gate: oracle vs the compiled extension on REAL base (3INST) + delta (MUL1) pack tensors — the pattern for validating any pack set on silicon |
| `test_ref_vs_k223.py` | consumer-reference gate: an independent scalar C implementation (through a shared library, no GPU) vs the oracle on a real single-pass sidecar + the exhaustive MUL1 goldens — the pattern for certifying a new backend |

Tolerance classes (the layer-2 law):

- **decode / reconstruct: BIT-EXACT**, with NaN-class equality (any NaN
  == any NaN; codes decoding to non-finite values are never emitted by
  the quantizer, but backends must agree on the finite ones
  bit-for-bit).
- **dequant float chain: band vs the fp64 anchor** — fp32
  implementations are expected within ~2e-6 of each other (matmul
  reduction order differs per backend); the anchor relative error is
  reported. Half-input production chains are graded per consumer
  contract (half-epsilon class), pinned conservatively in the consumer's
  own gate.

The two gate runners take their artifacts (pack sets, sidecars,
reference libraries) as CLI paths — the directory itself stays
artifact-free, and everything except `--impl ext`/the pack gate runs
anywhere numpy does.
