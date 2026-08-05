"""Graph-replay puzzle probe for exl3_decode_wave (campaign priority 2, [B]).

The decode wave step runs five flat launches in a fork/join across a pooled
side stream fenced by four static events (cb0 on the main stream, cb2 on the
side stream). A wave-only graph replayed in a tight loop measures much slower
than eager (the [T] "133.5 vs 78.8 us" puzzle). This probe reproduces and
resolves it on synthetic packs (timing only; parity lives in parity_kernels.py):

  VERDICT ([B] 2026-08-05): NOT a serving regression, and NOT the side stream
  or events. The gap is a tight-relaunch microbench artifact amplified by GPU
  clock boost.
    * default vs iters: graph/eager = 2.19x @500 iters, 1.02x @5k, 0.996x @40k
      (sustained). Sustained is the serving regime -> graph == eager.
    * clock-locked (nvidia-smi -lgc): @3090 MHz graph/eager 2.19x reappears,
      @1680 MHz it is 0.97x (gone). The illusion tracks boost residency.
    * nsys per-node trace: overlap is PRESERVED under graph and intra-step gaps
      shrink (graph GPU-span < eager). A mega-graph (16 steps / launch, the
      serving structure of one big per-token graph) costs ~eager per step.
    * a single-stream diagnostic build (temporary EXL3_WAVE_SINGLE_STREAM knob,
      since reverted) was WORSE under graph (115 vs 87 us) -> events not to blame.

Self-contained on purpose: it does NOT import the lab harness (that tree is
[A]'s during the A/B split). Only exl3_import (stable, on PYTHONPATH) is shared.
Run inside the b-kernel-graph container.
"""
from __future__ import annotations

import argparse
import json
from typing import Any, Callable

import torch

from exl3_import import load_exl3

DEVICE = "cuda:0"
HIDDEN = 4096
INTERMEDIATE = 2048
TOP_K = 6

# (name, k, n, bits) for each projection. Slot layout is dictated by the
# kernel: up tables are slot-major [base_gate, base_up, delta_gate, delta_up]
# (cb0 on the first 2*na slots, cb2 on the last 2*na); down tables are
# [base_down, delta_down] (base K1 cb0, delta K3 cb2).
BASE_UP = [("base_gate", HIDDEN, INTERMEDIATE, 2), ("base_up", HIDDEN, INTERMEDIATE, 2)]
DELTA_UP = [("delta_gate", HIDDEN, INTERMEDIATE, 2), ("delta_up", HIDDEN, INTERMEDIATE, 2)]
BASE_DOWN = [("base_down", INTERMEDIATE, HIDDEN, 1)]
DELTA_DOWN = [("delta_down", INTERMEDIATE, HIDDEN, 3)]


def _proj(k: int, n: int, bits: int, experts: int) -> dict[str, list[torch.Tensor]]:
    trellis = [
        torch.randint(-(1 << 15), 1 << 15, (k // 16, n // 16, bits * 16),
                      dtype=torch.int16, device=DEVICE)
        for _ in range(experts)
    ]
    suh = [(torch.randn(k, device=DEVICE) * 0.1).half() for _ in range(experts)]
    svh = [(torch.randn(n, device=DEVICE) * 0.1).half() for _ in range(experts)]
    return {"trellis": trellis, "suh": suh, "svh": svh}


def _tables(projs: list[dict[str, list[torch.Tensor]]]) -> tuple[torch.Tensor, ...]:
    return tuple(
        torch.tensor([t.data_ptr() for p in projs for t in p[attr]],
                     dtype=torch.int64, device=DEVICE)
        for attr in ("trellis", "suh", "svh")
    )


class WaveStep:
    """One M=1 dual-plan serving step over six active experts (synthetic)."""

    def __init__(self, ext: Any) -> None:
        self.ext = ext
        self.na = TOP_K
        specs_up = BASE_UP + DELTA_UP          # 4 classes -> 4*na up slots
        specs_dn = BASE_DOWN + DELTA_DOWN      # 2 classes -> 2*na down slots
        up = [_proj(k, n, b, TOP_K) for (_, k, n, b) in specs_up]
        dn = [_proj(k, n, b, TOP_K) for (_, k, n, b) in specs_dn]
        self._keep = up + dn
        self.up_tables = _tables(up)
        self.down_tables = _tables(dn)
        self.hidden = (torch.randn(1, HIDDEN, device=DEVICE) * 0.05).half()
        self.output = torch.zeros(1, HIDDEN, dtype=torch.float, device=DEVICE)
        self.weights = torch.full((TOP_K,), 1.0 / TOP_K, dtype=torch.half, device=DEVICE)
        self.a_had = torch.empty(4 * TOP_K, HIDDEN, dtype=torch.half, device=DEVICE)
        self.c_up = torch.empty(4 * TOP_K, INTERMEDIATE, dtype=torch.half, device=DEVICE)
        self.d_in = torch.empty(2 * TOP_K, INTERMEDIATE, dtype=torch.half, device=DEVICE)
        self.c_down = torch.empty(2 * TOP_K, HIDDEN, dtype=torch.half, device=DEVICE)

    def __call__(self) -> None:
        self.output.zero_()
        self.ext.exl3_decode_wave_dual(
            self.hidden, self.output, self.weights,
            *self.up_tables, *self.down_tables,
            self.a_had, self.c_up, self.d_in, self.c_down,
            10.0, self.na,
        )


def time_us(fn: Callable[[], Any], warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000.0 / iters


def build_graph(step: WaveStep) -> torch.cuda.CUDAGraph:
    graph = torch.cuda.CUDAGraph()
    step()                       # eager warmup before capture (campaign idiom)
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        step()
    torch.cuda.synchronize()
    return graph


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--output", default=None)
    ap.add_argument("--nsys", action="store_true",
                    help="emit NVTX ranges and a short fixed-iteration schedule")
    ap.add_argument("--diag", action="store_true",
                    help="CPU-issue-rate + mega-graph decomposition of the graph gap")
    ap.add_argument("--spin", choices=("eager", "graph"), default=None,
                    help="run one mode in a long loop (for external clock sampling)")
    ap.add_argument("--seconds", type=float, default=8.0)
    args = ap.parse_args()

    _, ext = load_exl3()
    torch.cuda.init()
    step = WaveStep(ext)

    if args.spin:
        import time
        for _ in range(100):
            step()
        torch.cuda.synchronize()
        if args.spin == "graph":
            g = build_graph(step)
            fn = g.replay
        else:
            fn = step
        t_end = time.perf_counter() + args.seconds
        n = 0
        while time.perf_counter() < t_end:
            for _ in range(200):
                fn()
            torch.cuda.synchronize()
            n += 200
        print(f"spin {args.spin}: {n} iters over ~{args.seconds}s")
        return

    if args.diag:
        import time
        us_eager = time_us(step, args.warmup, args.iters)
        g1 = build_graph(step)
        us_graph = time_us(g1.replay, args.warmup, args.iters)

        # CPU issue rate: time the replay loop with NO per-iter sync. If graph
        # replay is CPU-bound, cpu_per_iter ~ wall period; the GPU-drain tail
        # (measured by the extra time to the final sync) is then small.
        for _ in range(args.warmup):
            g1.replay()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(args.iters):
            g1.replay()
        t_issue = (time.perf_counter() - t0) * 1e6 / args.iters
        torch.cuda.synchronize()
        t_wall = (time.perf_counter() - t0) * 1e6 / args.iters

        # Mega-graph: capture R steps in ONE graph so a single launch drives R
        # steps. If the penalty is per-launch, us_mega collapses toward GPU span.
        R = 16
        step()
        torch.cuda.synchronize()
        gR = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gR):
            for _ in range(R):
                step()
        torch.cuda.synchronize()
        us_mega = time_us(gR.replay, 20, 100) / R

        print(json.dumps({
            "eager_us": round(us_eager, 2),
            "graph_us": round(us_graph, 2),
            "graph_cpu_issue_us": round(t_issue, 2),
            "graph_wall_us": round(t_wall, 2),
            "mega_graph_us_per_step": round(us_mega, 2),
            "mega_R": R,
        }, indent=2))
        return

    if args.nsys:
        # Tight back-to-back loops (no per-iter NVTX): the inter-step cadence is
        # exactly what the timing loop sees. graphNodeId separates eager vs graph
        # in the trace; one phase-level range each is only for eyeballing.
        for _ in range(30):
            step()
        torch.cuda.synchronize()
        with torch.cuda.nvtx.range("eager_phase"):
            for _ in range(100):
                step()
        torch.cuda.synchronize()
        graph = build_graph(step)
        for _ in range(30):
            graph.replay()
        torch.cuda.synchronize()
        with torch.cuda.nvtx.range("graph_phase"):
            for _ in range(100):
                graph.replay()
        torch.cuda.synchronize()
        print("nsys schedule done")
        return

    us_eager = time_us(step, args.warmup, args.iters)
    out_eager = step.output.detach().clone()

    graph = build_graph(step)
    us_graph = time_us(graph.replay, args.warmup, args.iters)
    out_graph = step.output.detach().clone()

    finite = bool(torch.isfinite(out_graph).all())
    max_abs_diff = (out_eager - out_graph).abs().max().item()
    ceil_eager = 1e6 / (us_eager * 43)
    ceil_graph = 1e6 / (us_graph * 43)

    result = {
        "eager_us": round(us_eager, 2),
        "graph_us": round(us_graph, 2),
        "graph_over_eager": round(us_graph / us_eager, 3),
        "moe_only_tok_s_eager": round(ceil_eager, 1),
        "moe_only_tok_s_graph": round(ceil_graph, 1),
        "output_finite": finite,
        "eager_vs_graph_max_abs_diff": max_abs_diff,
        "warmup": args.warmup,
        "iters": args.iters,
    }
    print(json.dumps(result, indent=2))
    if args.output:
        with open(args.output, "w") as f:
            json.dump(result, f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
