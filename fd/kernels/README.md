# fd/kernels — layer 3: the kernel layer

The product's kernel work is gated, not frozen: anything may change as
long as layer-2 conformance and the perf gates stay green.

## Where the code lives

| line | where | notes |
|---|---|---|
| CUDA C++ (reference, portable) | in-tree: `exllamav3/exllamav3_ext/` | builds with the extension exactly like upstream (setup.py / torch JIT). Fork-owned kernels: the decode-wave serving path (`quant/exl3_decode_wave.cu` — M=1 and the row-guarded M≤8 batch), dual-plan MoE (`quant/exl3_moe_dual*.cu` + `comp_units/`), 3INST instances for the fused MoE, autotune fixes (`quant/coop_autotune.cu`, `quant/exl3_gemm.cu`); the canon launchers of the hand-SASS line (below): the M=8-native route (`quant/exl3_decode_wave_m8.cu`, per-geometry cubin sets — H=4096 dual set, H=6144 base-only set), the M=16-native launcher (`quant/exl3_decode_wave_m16.cu`, verify windows T in [9,16]) and the prefill-native m16x4 layer route (`quant/exl3_decode_wave_x4.cu`, expert-major groups of 6 experts × 64 rows for chunks above the graph envelope) — the M16/x4 routes exist for the H=6144 base-only geometry today |
| hand-SASS (SM120 performance path) | built with the public `cubit` assembler × `blackwell-isa` tables; served behind the same API as the C++ line | per-cubin toolchain versions are pinned in the consumer's manifest; sassdiff review is part of the definition of done |
| Metal | lives with the Metal consumer today; extraction into this tree is a planned step | support matrix: MUL1 in production; 3INST semantics certified against the layer-2 goldens, production decode is an open task |

## The lab (`fd/kernels/lab/`)

`bench_kernels.py` (canonical-shape microbench with a floor canary),
`parity_kernels.py` (correctness gates with tolerance classes),
`perfgate.py` (3% regression gate against a baseline JSON, append-only
perf ledger), `sassdiff.sh`, `ncu.sh`, `nsys.sh`.

## Standalone benches (`fd/kernels/bench/`)

Pre-lab measurement tools, still useful on their own: `bench_gemm.py`
(decode-shape GEMM timing + pack→GEMM storage-path parity),
`bench_mgemm_decode.py` (per-plan serving-unit timing at decode shapes),
`bench_h2d.py` (sustained host-to-device bandwidth under concurrent
compute — the paging envelope).

A kernel change is DONE only when: parity is green (including real-pack
gates), perfgate is green, the hot-loop assembler diff was reviewed, and
before/after numbers are recorded in the commit message.
