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
python3 /fd/dutchman/kernels/lab/bench_kernels.py \
  --output /poc/results/kernels/baseline-<sha>.json

python3 /fd/dutchman/kernels/lab/parity_kernels.py \
  --base-pack /basepack --delta-pack /delta-pack --capture /capture \
  --output /poc/results/kernels/parity-<sha>.json

python3 /fd/dutchman/kernels/lab/perfgate.py \
  --baseline /poc/results/kernels/baseline-<old>.json \
  --candidate /poc/results/kernels/baseline-<new>.json \
  --ledger /poc/results/kernels/perf-ledger.jsonl
```

## Result contract

Benchmark JSON schema v1 contains repository SHA, GPU identity, peak-bandwidth
assumption, warmup/iteration counts and one record per kernel/shape. Each
record carries `kernel`, `shape`, `us`, `GB_s_eff`, `pct_peak` and
`launch_cfg`. The performance gate rejects a canonical regression above 3%.

A kernel change is done only when:

1. parity is green, including real 0731 packs and guard tests;
2. `perfgate.py` is green;
3. the hot-loop SASS diff and instruction count were reviewed;
4. before/after numbers are recorded in the commit message.
