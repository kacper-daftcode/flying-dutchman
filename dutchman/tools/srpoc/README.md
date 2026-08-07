# dutchman/tools/srpoc — the EXL3 2-pass format toolchain

First-party conversion/pack/measurement tooling of the Flying Dutchman
fork. The directory name is historical ("EXL3-SR PoC", session [M]
2026-07-30) and is kept because half the fleet's docs and ledgers
reference it; the contents stopped being a PoC on 2026-08-01 when the
toolchain was promoted from vLLM-Moet `internal/exl3-sr-poc/` to this
repo (the internal copy is frozen).

Layout — importable libs and first-party tools at the root, leaf
scripts grouped by role. Everything runs with `PYTHONPATH` pointing at
THIS directory (subdir scripts too — they import the root libs):

## root — libs + first-party tools

| file | role |
|---|---|
| `exl3_import.py` | stub-import of the exllamav3 quantizer + JIT ext inside serving containers (`EXL3_REPO=/fd`) |
| `sr_poc.py` | shared lib (metrics, loaders, quant args, `RESULTS=/poc/results`) + the original direct-vs-SR-vs-indep A/B |
| `build_base_pack.py` | serving base packs (3INST convention, per-projection K, resumable) |
| `build_delta_pack.py` | residual ΔK packs, SHA-bound to a base pack (MUL1 indep — the pack-v3 law) |
| `validate_base_pack.py` | pack → reconstruction parity checks |
| `canonical_safetensors.py` | canonical safetensors header form (sorted keys, 8-aligned): verify / atomic canonicalize / selftest — makes file SHA a usable secondary fingerprint (charter §12.4 finding #1) |
| `d3_heataware_pack.py` | heat-aware packs (per-projection alloc, indep/joint construction) — modes 2/3/5 product |
| `d3_alloc_plan.py` | D3 allocator v1: budget planner with the operating MODE axis (fleet / static / stream), emits versioned `alloc-plan.json` |
| `reap_score.py` | expert importance scorer (freq vs reap_sum; allocator input) |
| `p5_defense.py` | P5 defense-curve validation driver |

## rigs/ — model-family capture + comparison rigs

| file | role |
|---|---|
| `capture_hidden.py` | DS4-Flash H+x capture via the checkpoint's reference impl (reconstructed from bytecode — see docstring) |
| `moonlight_capture.py` / `moonlight_grid.py` | Moonlight-16B-A3B: BF16-master rig + fp4cast comparator (item-14) |
| `qwen36_capture.py` / `qwen36_grid.py` | Qwen3.6-35B-A3B: rig + REAL NVFP4 (modelopt) baseline (R_QWEN36_NVFP4 verdict) |

## probes/ — resolved one-shot studies (kept for provenance/re-runs)

| file | verdict |
|---|---|
| `d1_residual_stats.py` | residual is Gaussian → D1 falsified (2026-08-01) |
| `d4_nested_probe.py` | embedded-code Design B → NO-GO |
| `d4_joint_ldlq.py` | joint-LDLQ frontier (λ dial); pivot verdict in `dutchman/docs/d4-*.md` |
| `alloc_grid.py` | per-projection K-mix quality grid (feeds the allocator curves) |
| `lookahead_study.py` | FloE-style routing lookahead: recall@24 = 0.918 (mode-5 prefetch signal) |

## bench/

| file | role |
|---|---|
| `bench_gemm.py` | decode-shape GEMM timing (K4 vs K2+K2) + pack→GEMM storage-path parity |
| `bench_h2d.py` | sustained H2D under concurrent compute (mode-5 envelope: 5090 pinned 56.4 GB/s at slot size) |

## launch/

| file | role |
|---|---|
| `run_container.sh` | DS4 toolchain sleeper (v024 image + JIT header fix; fork mounted at `/fd`) |
| `run_qwen36_container.sh` | Qwen3.6 grid sleeper |
| `p5_native_launch.sh` | native-anchor serve for P5 |

## Run pattern

    bash launch/run_container.sh                      # sleeper on $GPU
    docker exec m-exl3-sr-poc python3 -c "from exl3_import import load_exl3; load_exl3()"   # JIT build
    docker exec m-exl3-sr-poc python3 /fd/dutchman/tools/srpoc/<tool>.py ...

Experiment RESULTS live in vLLM-Moet `internal/exl3-sr-poc/results/`
(mounted at `/poc/results`) — code here, numbers there, per the fork
contract (AGENTS.md).
