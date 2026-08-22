# Kernel lab — fleet operations (moved out of fd/kernels/lab/README.md, annex v1.10)

The generic harness contract lives in `fd/kernels/lab/README.md`; this
note keeps the fleet-specific operational recipe (image names, box paths,
result mounts) out of the product tree.

## Container

From the fork root, start the validated serving image with the 0731
artifacts (sleeper pattern; work happens via `docker exec`):

```bash
NAME=s-kernel-campaign GPU=5 KERNEL_LAB=1 \
MODEL=/root/models/ds4-flash-0731 \
CAPTURE=/workspace/exl3-ab/capture-0731 \
  bash internal/launch/run_container.sh
```

The launcher mounts the fork at `/fd`, the private results store at
`/poc` (results home `/poc/results` — `sr_poc.RESULTS`, overridable via
`FD_RESULTS`), real packs at `/basepack` + `/delta-pack`, and sets
`PYTHONPATH=/fd/fd/tools:/fd/fd/ref:/fd/fd/tools/rigs`.

Typical in-container commands:

```bash
# Serving-realistic baseline: four layer-weight replicas total ~300 MiB,
# safely above the 126 MiB L2 on RTX PRO 6000 Blackwell.
python3 /fd/fd/kernels/lab/bench_kernels.py \
  --mode cold --rotation-sets 4 --kernels layer,wave \
  --output /poc/results/kernels/baseline-cold-<sha>.json

python3 /fd/fd/kernels/lab/bench_kernels.py \
  --mode hot --output /poc/results/kernels/baseline-hot-<sha>.json

python3 /fd/fd/kernels/lab/parity_kernels.py \
  --base-pack /basepack --delta-pack /delta-pack --capture /capture \
  --output /poc/results/kernels/parity-<sha>.json

python3 /fd/fd/kernels/lab/perfgate.py \
  --baseline /poc/results/kernels/baseline-<old>.json \
  --candidate /poc/results/kernels/baseline-<new>.json \
  --ledger /poc/results/kernels/perf-ledger.jsonl
```

Results and the perf ledger live in vLLM-Moet
`internal/exl3-sr-poc/results/kernels/` (mounted at `/poc/results`) —
code in the fork, numbers in the fleet ledger (D0.5).

Clock regime on the fleet boxes: serving-grade comparisons use a host
clock lock (`nvidia-smi -i <GPU> -lgc 1680`) matched on both sides of a
gate, with mandatory teardown (`-rgc`). Curated autotune caches for the
canonical shapes are kept as `.bin` artifacts next to the results
(restore = copy to `torch_extensions/exllamav3-autotune/coop_autotune_v1.bin`
inside the container).
