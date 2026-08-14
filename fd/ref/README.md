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

Consumer gates — runners that certify a *specific consumer's artifacts*
(real pack sets, sidecars) against this oracle — live with their owners,
not here; this directory stays artifact-free and runs anywhere numpy
does.
