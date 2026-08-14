# internal/ — fleet-internal campaign space

**Not part of the product.** Everything here may name fleet hosts, boxes,
container/image names, GPU claims, private result stores and consumer
artifacts — which is exactly why the publication cut removes this
directory wholesale (fresh public history from a tag; charter §8.5 and
annex v1.10). The inverse law holds for `fd/`: nothing there may depend
on anything here. `internal/` imports from `fd/` (tools, ref) — never the
reverse.

| dir | contents |
|---|---|
| `docs/` | the product charter (governing document, annex-versioned), kernel-campaign plan, allocator/probe specs, consumer briefs, pack-sync notes, lab operations |
| `gates/` | consumer halves of the layer-2 gate: `test_ref_vs_pack_0731.py` (fleet packs on silicon), `test_ref_vs_k223.py` (the Metal consumer's scalar reference vs the oracle on its real sidecar) |
| `rigs/` | model-family capture + comparison rigs and family pack builders (DS4-Flash, GLM-5.2, Kimi-K3, Moonlight, Qwen3.6) with fleet path defaults |
| `probes/` | resolved one-shot studies kept for provenance/re-runs (D1 residual stats, D4 nested-code, alloc grid, routing lookahead, RNG parity probes) |
| `bench/` | fleet benches predating the kernel lab (GEMM decode timing, H2D envelope) |
| `launch/` | container launchers (fleet images, mounts, GPU env); they set `PYTHONPATH=/fd/fd/tools:/fd/fd/ref:/fd/internal/rigs` |
| `tools/` | fleet validation drivers (P5 defense-curve protocol) |

Experiment RESULTS never live in this repo at all — they stay in the
fleet's private ledger system (vLLM-Moet `internal/`), per the D0.5
contract ("code here, numbers private").

Provenance note: until 2026-08-14 this content lived under `dutchman/`
(`dutchman/tools/srpoc/`, `dutchman/ref/`, `dutchman/docs/`,
`dutchman/kernels/lab/`); the split into `fd/` + `internal/` is charter
annex v1.10. Older ledger/handoff entries reference the historical paths.
