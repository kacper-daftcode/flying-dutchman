# AGENTS.md — Flying Dutchman working contract

One repo, normal git, fleet rules. This is the exllamav3 fork; the vLLM fork
(Black Pearl) has its own contract — read both if you work across the
serving boundary. Since charter v1.2 (D0.6,
`dutchman/docs/fd-product-charter.md`) **Sinter**
(kacper-daftcode/sinter, Metal/Apple Silicon) is the third contract
party: FD is becoming the published format/kernel/toolchain product,
with Black Pearl and Sinter as its first consumers on CUDA and Metal
respectively.

## The repo

| | |
|---|---|
| trunk | `main` |
| base | pinned exllamav3 release tag — see `UPSTREAM.md` (currently `v1.3.0`) |
| layout | exllamav3 tree at root; everything fork-specific under `dutchman/` |
| identity | `git -c user.name=flying-dutchman -c user.email=fd@local commit …` |

Remotes: `upstream` = turboderp-org/exllamav3 (full refspec — do not narrow
it); `origin` = the fleet's fork on GitHub.

## Where a change goes

| change | rule |
|---|---|
| conversion / pack tooling | `dutchman/tools/srpoc/` — keep scripts runnable inside the fleet's serving containers (the stub-import pattern in `exl3_import.py`) |
| format / kernel work (`exllamav3/exllamav3_ext/**`, quantizer) | in-tree, normal commits — but the FIRST ext change is a distribution regime flip (fork wheels / source installs); announce it in `UPSTREAM.md` before landing |
| base jumps & backports | ledger row in `UPSTREAM.md`, always (`git cherry-pick -x` for backports) |
| experiment results / session scraps | NOT here — the Moet `internal/` system remains the session-notes home |

Run `python3 dutchman/tools/base_delta.py` before pushing.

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

## Provenance of the srpoc toolchain

Promoted 2026-08-01 from vLLM-Moet `internal/exl3-sr-poc/` (session M/O
research line). The fork copy is canonical from that date; the internal copy
is frozen (a MOVED pointer marks it). Experiment RESULTS stayed in
`internal/` — only code moved.
