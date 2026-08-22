# EXL3 kernel lab

The kernel campaign harness: microbenchmarks, correctness gates and a
perf-regression gate for every kernel line (CUDA C++ ext, hand-SASS
variants behind the same API). Code lives here; measurement artifacts
live outside the repo (results-store mount or any `--output` path — the
"code here, numbers private" contract).

The frozen canonical decode matrix (top-6 MoE layer step, `H=4096`,
`I=2048`):

- decode: `M=1`;
- batch: `M={4,8,16,64}`;
- prefill: `M=2048`;
- base plans: `(2,2,1)` and `(2,2,2)`, codebook `3INST`;
- delta plan: `(2,2,3)`, codebook `MUL1`.

Every publishable run uses CUDA events, at least 100 warmups and 500
measured iterations. `--quick` exists only for harness development and
marks its JSON as non-canonical.

Every benchmark run brackets itself with a zero-work mgemm floor canary
(k=n=256, one expert). Start/end drift above 20% marks the JSON
`canary.clean = false` — the box changed under the run (co-tenant,
clocks) — and `perfgate.py` refuses such files. This failure mode has
silently doubled a baseline before; the canary is not optional.

## Running

The harness runs inside any environment with torch + the fork's
extension importable; imports resolve with `PYTHONPATH` pointing at
`fd/tools` (the `exl3_import` stub-loader builds the extension from the
repo via `EXL3_REPO=<repo root>`).

```bash
python3 fd/kernels/lab/bench_kernels.py \
  --mode cold --rotation-sets 4 --kernels layer,wave \
  --output <results>/baseline-cold-<sha>.json

python3 fd/kernels/lab/parity_kernels.py \
  --base-pack <base-pack-dir> --delta-pack <delta-pack-dir> \
  --capture <capture-dir> --output <results>/parity-<sha>.json

python3 fd/kernels/lab/perfgate.py \
  --baseline <results>/baseline-<old>.json \
  --candidate <results>/baseline-<new>.json \
  --ledger <results>/perf-ledger.jsonl
```

(The fleet's operational recipe — images, mounts, box paths — lives in
`internal/docs/kernel-lab-operations.md`.)

## Result contract

Benchmark JSON schema v2 makes cache residency explicit. Top-level `mode` is
`hot` (one weight set) or `cold` (round-robin over `rotation.sets` independent
weight replicas). Every record includes its resident bytes per set, total
rotation working set, bytes touched between reuse of one set and, when CUDA
reports L2 size, both corresponding L2 ratios.
Cold layer and wave records with four sets model serving: a deep MoE stack
does not reuse a layer's weights while they remain in L2. Small standalone
GEMM records may need more than four replicas to exceed L2; the recorded
ratio is authoritative. The harness retains every backing tensor and verifies
that raw pointer tables are disjoint across replicas; pointer tables alone do
not own CUDA allocations. Decode-wave runs before any sustained M=2048 record
so its latency is not measured in the power/thermal state left by a long
prefill.

Cold rotation controls L2 residency, not GPU boost. Serving-grade numbers must
also use the same clock regime on both sides: either a sustained run or a host
clock lock (`nvidia-smi -i <physical GPU> -lgc <MHz>`). Always restore defaults
with `nvidia-smi -i <physical GPU> -rgc` during teardown. Short 500-iteration
bursts can boost far above the sustained power-cap clock; do not compare those
regimes.

The remaining contract is unchanged: repository SHA, GPU identity,
peak-bandwidth assumption, warmup/iteration counts and one record per
kernel/shape. Each record carries `kernel`, `shape`, `us`, `GB_s_eff`,
`pct_peak`, `cache` and `launch_cfg`. `perfgate.py` accepts legacy schema-v1
hot baselines, rejects hot-vs-cold comparisons and requires identical cold
rotation contracts before applying the 3% regression threshold.

A kernel change is done only when:

1. parity is green, including real-pack and guard tests;
2. `perfgate.py` is green;
3. the hot-loop assembler diff and instruction count were reviewed;
4. before/after numbers are recorded in the commit message.
