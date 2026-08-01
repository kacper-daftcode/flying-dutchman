# EXL3-SR PoC — 2-pass (base + Δ) trellis format vs direct EXL3

Session [M], 2026-07-30. Design doc: canvas
`exl3-deep-dive-2pass-format-2026-07-30` + `EXL3_BASE_TIER_FEASIBILITY.md`
(residual delta tier section). Probes P1-P4 from the design.

- `exl3_import.py` — stub-import of exllamav3 quantizer + JIT ext (v2 pattern)
- `sr_poc.py` — quality A/B on real DS4 experts (L21, E0/37/128; real H + x):
  direct K1-K4 vs shared-domain SR (greedy / ICM lambda sweeps) vs
  independent-residual (07-28 probe construction); weight/H-proxy/real-x/block
  metrics; results -> `results/sr_poc_L21.json`
- `bench_gemm.py` — decode timing K4 single call vs K2+K2 pair + storage-path
  correctness (pack -> gemm vs reconstruct reference)
- `run_container.sh` — GPU 5 sleeper container (v024 image + header fix)

Run:

    bash run_container.sh
    docker exec m-exl3-sr-poc python3 -c "from exl3_import import load_exl3; load_exl3()"   # JIT build
    docker exec m-exl3-sr-poc python3 /poc/sr_poc.py
    docker exec m-exl3-sr-poc python3 /poc/bench_gemm.py
