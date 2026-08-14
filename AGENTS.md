# AGENTS.md — Flying Dutchman working contract

One repo, normal git, fleet rules. This is the exllamav3 fork; the vLLM fork
(Black Pearl) has its own contract — read both if you work across the
serving boundary. Since charter v1.2 (D0.6,
`internal/docs/fd-product-charter.md`) **Sinter**
(kacper-daftcode/sinter, Metal/Apple Silicon) is the third contract
party: FD is becoming the published format/kernel/toolchain product,
with Black Pearl and Sinter as its first consumers on CUDA and Metal
respectively.

## The repo

| | |
|---|---|
| trunk | `main` |
| base | pinned exllamav3 release tag — see `UPSTREAM.md` (currently `v1.4.2`) |
| layout | exllamav3 tree at root; the **product** under `fd/` — everything USEFUL is product: format spec, CPU ref + conformance + gates, kernel lab + benches, toolchain incl. model-family rigs/builders (publishable in full); `internal/` holds ONLY the agents' kitchen: campaign docs, resolved probes, fleet launchers (publication cut = `rm -r internal/` + fresh history; charter annexes v1.10/v1.11) |
| identity | `git -c user.name=flying-dutchman -c user.email=fd@local commit …` |

**The `fd/` ↔ `internal/` law:** nothing under `fd/` may name fleet hosts,
boxes, container/image names, GPU claims, private result stores or consumer
artifacts; anything that must gets written under `internal/`. `internal/`
may import from `fd/` (tools, ref) — never the reverse.

Remotes: `upstream` = turboderp-org/exllamav3 (full refspec — do not narrow
it); `origin` = the fleet's fork on GitHub.

## Where a change goes

| change | rule |
|---|---|
| conversion / pack tooling (stable CLI) | `fd/tools/` — keep scripts runnable inside the fleet's serving containers (the stub-import pattern in `exl3_import.py`); flat imports, `PYTHONPATH` = `fd/tools` (+ `fd/ref`, `fd/tools/rigs`) |
| model-family capture / grids / family builders | `fd/tools/rigs/` — product; fleet paths only as overridable env/arg defaults pointing at the generic mounts (`/model`, `/capture`, `/corpus`, `FD_RESULTS`) |
| format spec / CPU ref / conformance / gates | `fd/format/`, `fd/ref/` — layer-1/2 product; spec changes through charter annexes (§11) |
| standalone benches | `fd/kernels/bench/` |
| resolved research probes (charter-cert machinery) | `internal/probes/` |
| fleet launchers | `internal/launch/` |
| campaign docs, charters, briefs, sync notes | `internal/docs/` |
| format / kernel work (`exllamav3/exllamav3_ext/**`, quantizer) | in-tree, normal commits — the ext distribution regime flip is announced in `UPSTREAM.md` (2026-08-04) |
| base jumps & backports | ledger row in `UPSTREAM.md`, always (`git cherry-pick -x` for backports) |
| experiment results / session scraps | NOT here — the Moet `internal/` system remains the session-notes home (numbers private, D0.5) |

Run `python3 fd/tools/base_delta.py` before pushing.

## Division of labor (do not blur it)

FD owns the pack format, the CPU reference + conformance vectors, the
kernel libs (CUDA C++ **and hand-SASS** per charter D0.7; Metal after
charter step 5) and the CUDA quantization/conversion toolchain.
Serving policies stay consumer-side and out of this repo: **Black
Pearl** (CUDA/SM120: Δ-pool, gate, replay, mode-5 pager) and **Sinter**
(Metal/Apple: NVMe pilots, ready-wave, context lending). A change that
needs FD plus a consumer lands as cross-referenced commits,
fleet-style.

Governance (charter D0.6/§11): the format spec is co-owned; changes go
through charter annexes plus a ledger row; on no-consensus the user
tiebreaks.

## Concurrency — shared box

Same rules as the rest of the fleet: `git status` first, foreign dirty paths
are another session's — leave them; stage explicit paths; no amend/rebase/
force-push on `main`. GPU and container claims go through the coordination
ledger in vLLM-Moet's `internal/` (the box-wide system of record); re-check
`docker ps` + `nvidia-smi` in the same command that launches.

## Provenance of the toolchain

Promoted 2026-08-01 from vLLM-Moet `internal/exl3-sr-poc/` (session M/O
research line) into `dutchman/tools/srpoc/`; the fork copy is canonical from
that date and the internal copy is frozen (a MOVED pointer marks it).
On 2026-08-14 (charter annex v1.10, user directive) `dutchman/` was split
into the product tree `fd/` and the campaign space `internal/` — the
generic toolchain lives in `fd/tools/`, the model-family rigs in
`internal/rigs/`. Experiment RESULTS stayed in vLLM-Moet `internal/` — only
code ever moved.
