# fd/ — the Flying Dutchman product tree

Everything under this directory is publishable in full: no fleet hosts,
container or image names, GPU claims, private result stores or consumer
artifacts (that is the layout law — see `AGENTS.md`; anything of that kind
lives under `internal/`, which a public release removes wholesale).

The product is a progressive trellis-quantization stack for MoE serving:
a **resident low-bit base** plus a **residual delta** that can be promoted
and evicted at runtime, giving ~4 bpw quality on promoted experts at
2-bit-class decode cost. It ships in four layers:

| layer | contents | where | stability regime |
|---|---|---|---|
| 1 — format | pack container, key schema, manifests, base+Δ semantics | `fd/format/` | frozen + versioned; changes = new spec version |
| 2 — reference | CPU oracle, exhaustive golden vectors, conformance runner, tolerance classes | `fd/ref/` | stable; extended additively |
| 3 — kernels | kernel-layer map + the lab harness (bench / parity / perfgate / sassdiff); CUDA sources live in-tree in `exllamav3/exllamav3_ext` | `fd/kernels/` | free to evolve behind conformance + perf gates |
| 4 — toolchain | quantization drivers, pack builders, validators, budget allocator | `fd/tools/` | stable CLIs, free internals |

Layer 2 is the only cross-platform definition of correctness: the
quantization pipeline is bitwise GPU-SKU-sensitive, so every backend
(CUDA C++, hand-SASS, Metal) certifies against the CPU oracle and the
committed goldens, never against another GPU.

Start points:

- format specification: `fd/format/SPEC.md`
- verify an implementation: `fd/ref/README.md`
- build packs from a checkpoint: `fd/tools/README.md`
- benchmark / gate a kernel change: `fd/kernels/README.md`
