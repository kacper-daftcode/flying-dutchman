# dutchman/ref — layer 2: the CPU oracle + conformance vectors

Charter step 2 (fd-product-charter §3 layer 2, §7 step 2), fleet side.
After the SKU finding (charter §12.3: the quantizer pipeline is bitwise
GPU-SKU-sensitive), this layer is the **only environment-independent
definition of correctness** the product has — every backend (CUDA ext,
hand-SASS, Metal) certifies against it, not against another GPU.

| file | role |
|---|---|
| `exl3_cpu_ref.py` | the normative oracle: window extraction (generic-K mirror of `exl3_dq.cuh`), all three codebooks (3INST/MCG/MUL1, single-rounding half semantics), fragment map, Sylvester H₁₂₈ dequant chain (fp32 mirror + fp64 anchor) |
| `make_goldens.py` | emits `golden/`: exhaustive 65 536-window codebook tables + seeded tile/chain vectors |
| `check_conformance.py` | `--impl cpu` (oracle vs committed goldens, no GPU); `--impl ext` (ext vs oracle on silicon: random tensors K1–4 × all codebooks + **exhaustive** window sweep via byte-aligned K=8 chain tiles) |
| `test_ref_vs_pack_0731.py` | the fleet half of the step-2 gate: oracle vs ext on REAL 0731 base (3INST) + delta (MUL1) tensors |
| `test_ref_vs_k223.py` | the Sinter half of the step-2 gate: oracle vs the Sinter scalar reference (`exl3_ref.c` through a shared library, no GPU) on the REAL K223 sidecar + the mul1 goldens |

Tolerance classes (the layer-2 law):

- **decode / reconstruct: BIT-EXACT**, with NaN-class equality (any NaN
  == any NaN; codes decoding to inf/NaN are never emitted by the
  quantizer, but backends must agree on the finite ones bit-for-bit).
- **dequant float chain: band vs the fp64 anchor** — fp32
  implementations are expected within ~2e-6 of each other (matmul
  reduction order differs per backend); the anchor rel is reported.

The K223 half of the step-2 gate is `test_ref_vs_k223.py`: the Sinter
scalar reference certifies against the same oracle and goldens on the
real K223 sidecar (SNTEXL3, Mul1-only per the D0.1 support matrix) —
CPU-only, so it runs on the consumer's own hardware. Note its chain
cell is graded per consumer (the Sinter production path quantizes the
input transform to binary16, so its band vs the float64 anchor is
half-epsilon class, not the fleet's fp32 2e-6 class). Verdict JSONs go
to the owner ledgers per D0.5.
