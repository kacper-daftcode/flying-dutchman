# EXL3 kernel lab

Tor 0 of `dutchman/docs/kernel-campaign.md`. Code lives in this fork;
measurement artifacts live under
`vllm-moet/internal/exl3-sr-poc/results/kernels/`.

The frozen DS4 matrix is:

- decode: `M=1`, top-6, `H=4096`, `I=2048`;
- batch: `M={4,8,16,64}`;
- prefill: `M=2048`;
- base plans: `(2,2,1)` and `(2,2,2)`, codebook `3INST`;
- delta plan: `(2,2,3)`, codebook `MUL1`.

Every publishable run uses CUDA events, at least 100 warmups and 500 measured
iterations. `--quick` exists only for harness development and marks its JSON
as non-canonical.

Every benchmark run brackets itself with a zero-work mgemm floor canary
(k=n=256, one expert, ~8 µs on PRO6000). Start/end drift above 20% marks the
JSON `canary.clean = false` — the box changed under the run (co-tenant,
clocks) — and `perfgate.py` refuses such files. The 2026-08-03 overnight
baseline was silently doubled by exactly this failure mode.

## Container

From the fork root, start the validated image with the 0731 artifacts:

```bash
NAME=s-kernel-campaign GPU=5 KERNEL_LAB=1 \
MODEL=/root/models/ds4-flash-0731 \
CAPTURE=/workspace/exl3-ab/capture-0731 \
  bash dutchman/tools/srpoc/launch/run_container.sh
```

Typical in-container commands:

```bash
# Serving-realistic baseline: four layer-weight replicas total ~300 MiB,
# safely above the 126 MiB L2 on RTX PRO 6000 Blackwell.
python3 /fd/dutchman/kernels/lab/bench_kernels.py \
  --mode cold --rotation-sets 4 --kernels layer,wave \
  --output /poc/results/kernels/baseline-cold-<sha>.json

# Hot-loop microkernel diagnostics remain explicit and comparable to v1.
python3 /fd/dutchman/kernels/lab/bench_kernels.py \
  --mode hot --output /poc/results/kernels/baseline-hot-<sha>.json

python3 /fd/dutchman/kernels/lab/parity_kernels.py \
  --base-pack /basepack --delta-pack /delta-pack --capture /capture \
  --output /poc/results/kernels/parity-<sha>.json

python3 /fd/dutchman/kernels/lab/perfgate.py \
  --baseline /poc/results/kernels/baseline-<old>.json \
  --candidate /poc/results/kernels/baseline-<new>.json \
  --ledger /poc/results/kernels/perf-ledger.jsonl
```

## Result contract

Benchmark JSON schema v2 makes cache residency explicit. Top-level `mode` is
`hot` (one weight set) or `cold` (round-robin over `rotation.sets` independent
weight replicas). Every record includes its resident bytes per set, total
rotation working set, bytes touched between reuse of one set and, when CUDA
reports L2 size, both corresponding L2 ratios.
Cold layer and wave records with four sets model serving: 43 layers do not
reuse a layer's weights while they remain in L2. Small standalone GEMM records
may need more than four replicas to exceed L2; the recorded ratio is
authoritative. The harness retains every backing tensor and verifies that raw
pointer tables are disjoint across replicas; pointer tables alone do not own
CUDA allocations. Decode-wave runs before any sustained M=2048 record so its
latency is not measured in the power/thermal state left by a long prefill.

Cold rotation controls L2 residency, not GPU boost. Serving-grade numbers must
also use the same clock regime on both sides: either a sustained run or a host
clock lock (`nvidia-smi -i <physical GPU> -lgc <MHz>`). Always restore defaults
with `nvidia-smi -i <physical GPU> -rgc` during teardown. Short 500-iteration
bursts on PRO6000 can run near 3090 MHz while sustained serving under the
300 W cap settles near 1680 MHz; do not compare those regimes.

The remaining contract is unchanged: repository SHA, GPU identity,
peak-bandwidth assumption, warmup/iteration counts and one record per
kernel/shape. Each record carries `kernel`, `shape`, `us`, `GB_s_eff`,
`pct_peak`, `cache` and `launch_cfg`. `perfgate.py` accepts legacy schema-v1
hot baselines, rejects hot-vs-cold comparisons and requires identical cold
rotation contracts before applying the 3% regression threshold.

A kernel change is done only when:

1. parity is green, including real 0731 packs and guard tests;
2. `perfgate.py` is green;
3. the hot-loop SASS diff and instruction count were reviewed;
4. before/after numbers are recorded in the commit message.
