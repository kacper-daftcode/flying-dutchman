# internal/ — the agents' kitchen (not part of the product)

Only the **work kitchen** lives here: campaign documents, resolved
research probes and the fleet's operational launchers. Everything
*useful to the world* — builders, capture rigs, comparison grids,
validators, conformance gates, benches — is product and lives under
`fd/` (user correction of 2026-08-14, charter annex v1.11).

This directory may name fleet hosts, boxes, container/image names, GPU
claims, private result stores and consumer artifacts — which is exactly
why the publication cut removes it wholesale (fresh public history from
a tag; charter §8.5, annexes v1.10/v1.11). The inverse law holds for
`fd/`: nothing there may depend on anything here. `internal/` imports
from `fd/` — never the reverse.

| dir | contents |
|---|---|
| `docs/` | the product charter (governing document, annex-versioned), kernel-campaign plan, allocator/probe design notes with fleet numbers, consumer briefs, pack-sync notes (hosts/paths), lab operations |
| `probes/` | resolved one-shot studies kept for provenance/re-runs, tied to charter certification cells (D1 residual stats, D4 nested-code, RNG/pack-reproduction parity probes, graph-capture scraps) |
| `launch/` | container launchers (fleet images, mounts, GPU env); they set `PYTHONPATH=/fd/fd/tools:/fd/fd/ref:/fd/fd/tools/rigs` |

Experiment RESULTS never live in this repo at all — they stay in the
fleet's private ledger system (vLLM-Moet `internal/`), per the D0.5
contract ("code here, numbers private").

Provenance: until 2026-08-14 everything fork-specific lived under
`dutchman/`; annex v1.10 split it into `fd/` + `internal/`, annex v1.11
narrowed `internal/` to the kitchen. Older ledger/handoff entries
reference the historical paths.
