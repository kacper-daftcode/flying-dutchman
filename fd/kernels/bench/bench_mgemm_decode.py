"""[R] 2026-08-03: decode-path decomposition for the exl3 kernels —
"why is this slow" with numbers. All at M=1 on synthetic packed
streams (timing does not care about trellis contents), DS4 geometry
H=4096, I=2048, top-6, serving call pattern cloned from
moe_w2_exl3.py (6 mgemm per MoE layer per token: g/u/d x base 3INST
+ delta MUL1).

Measures:
  1. exl3_gemm single-B @m=1 (dense path; upstream routes m<=8 to the
     QTIP-style gemv when eligible) vs exl3_mgemm bszm=1 — the
     gemv-vs-cooperative-mgemm gap on identical work;
  2. exl3_mgemm bszm=6 per projection/plan — the serving unit;
  3. overhead floor: bszm=1 at k=n=256 (work ~0) — cooperative launch
     + barrier train cost;
  4. the full 6-call layer step (with the torch SwiGLU between) raw
     vs inside a CUDA graph replay — how much of the launch tax the
     serving graphs already amortize;
  5. effective bandwidth vs the ~1.79 TB/s DRAM peak (PRO6000).

Run (container, PYTHONPATH=/fd/fd/tools:/fd/fd/ref, EXL3_REPO=/fd):
    python3 /fd/fd/kernels/bench/bench_mgemm_decode.py
"""
from __future__ import annotations

import json
import os

import torch

from exl3_import import load_exl3

DEV = "cuda:0"
H, I, TOPK = 4096, 2048, 6
MUL1 = 0x83DCD12D
RESULTS = "/poc/results"


def synth_pack(k: int, n: int, K: int) -> torch.Tensor:
    # ATen-side check wants kShort; the kernel reinterprets as uint16
    return torch.randint(-(1 << 15), 1 << 15, (k // 16, n // 16, K * 16),
                         dtype=torch.int16, device=DEV)


def time_us(fn, warmup=100, iters=500) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0, t1 = torch.cuda.Event(True), torch.cuda.Event(True)
    t0.record()
    for _ in range(iters):
        fn()
    t1.record()
    torch.cuda.synchronize()
    return t0.elapsed_time(t1) * 1000.0 / iters


class Proj:
    """One projection x one plan: E expert streams + pointer tables."""

    def __init__(self, ext, k, n, K, E=TOPK):
        self.k, self.n, self.K = k, n, K
        self.tr = [synth_pack(k, n, K) for _ in range(E)]
        self.suh = [(torch.randn(k, device=DEV) * 0.1).half() for _ in range(E)]
        self.svh = [(torch.randn(n, device=DEV) * 0.1).half() for _ in range(E)]
        ptr = lambda lst: torch.tensor([t.data_ptr() for t in lst],
                                       dtype=torch.int64, device=DEV)
        self.tabs = (ptr(self.tr), ptr(self.suh), ptr(self.svh))
        self.ext = ext

    def mgemm(self, A, C, A_had, idx, wts, mults):
        self.ext.exl3_mgemm(A, self.tabs[0], C, self.tabs[1], A_had,
                            self.tabs[2], idx, wts, self.K, -1,
                            mults[0], mults[1], -1, -1, 0, 1)


def main():
    torch.set_grad_enabled(False)
    Q, ext = load_exl3()
    name = torch.cuda.get_device_name(0)
    print(f"device: {name}")
    out = dict(device=name, geometry=dict(H=H, I=I, topk=TOPK), rows={})

    def bw(k, n, K, us, streams=1):
        return k * n * K / 8 * streams / (us * 1e-6) / 1e9

    # 1. dense single-B path (routes to gemv for m<=8 when eligible)
    A1 = (torch.randn(1, H, device=DEV) * 0.05).half()
    Ah1 = torch.empty_like(A1)
    C1h = torch.empty(1, I, device=DEV, dtype=torch.half)
    for K in (2, 4):
        tr = synth_pack(H, I, K)
        suh = (torch.randn(H, device=DEV) * 0.1).half()
        svh = (torch.randn(I, device=DEV) * 0.1).half()
        for shape in (-1, 2, 4):
            us = time_us(lambda: ext.exl3_gemm(A1, tr, C1h, suh, Ah1, svh,
                                               shape, False, False, -1))
            tag = "auto" if shape == -1 else f"shape{shape}"
            out["rows"][f"gemm_single_k{K}_{tag}"] = round(us, 2)
            print(f"exl3_gemm  single-B m=1 K{K} {tag:<7} "
                  f"(w13 4096x2048): {us:7.2f} us "
                  f"({bw(H, I, K, us):5.0f} GB/s eff)")

    # 2. mgemm: the serving unit (bszm=6) + bszm=1 for the gap vs gemm
    g = Proj(ext, H, I, 2)                    # w1/w3 base K2
    d = Proj(ext, I, H, 1)                    # w2 base K1 (1.67 track)
    gd = Proj(ext, H, I, 2)                   # delta w1/w3 K2
    dd = Proj(ext, I, H, 3)                   # delta w2 K3 (2,2,3)
    A = (torch.randn(1, 1, H, device=DEV) * 0.05).half()
    h = (torch.randn(1, 1, I, device=DEV) * 0.05).half()
    idx6 = torch.arange(TOPK, dtype=torch.int64, device=DEV).view(1, -1)
    idx1 = idx6[:, :1].contiguous()
    wts6 = torch.full((1, TOPK), 1.0 / TOPK, device=DEV).half()
    wts1 = wts6[:, :1].contiguous()

    def bufs(proj, bszm):
        Cb = torch.zeros(bszm, 1, proj.n, device=DEV, dtype=torch.float)
        Ahb = torch.empty(bszm, 1, proj.k, device=DEV, dtype=torch.half)
        return Cb, Ahb

    for tag, proj, X, K in (("g_base_k2", g, A, 2), ("d_base_k1", d, h, 1),
                            ("g_delta_k2", gd, A, 2), ("d_delta_k3", dd, h, 3)):
        mults = (0, 0) if "base" in tag else (0, MUL1)
        for bszm, idx, wts in ((1, idx1, wts1), (TOPK, idx6, wts6)):
            Cb, Ahb = bufs(proj, bszm)
            us = time_us(lambda: proj.mgemm(X, Cb, Ahb, idx, wts, mults))
            out["rows"][f"mgemm_{tag}_e{bszm}"] = round(us, 2)
            print(f"exl3_mgemm {tag:<12} bszm={bszm}: {us:7.2f} us "
                  f"({bw(proj.k, proj.n, K, us, bszm):5.0f} GB/s eff)")

    # 3. overhead floor: near-zero work
    tiny = Proj(ext, 256, 256, 2, E=1)
    At = (torch.randn(1, 1, 256, device=DEV) * 0.05).half()
    Ct, Aht = bufs(tiny, 1)
    us_floor = time_us(lambda: tiny.mgemm(At, Ct, Aht, idx1, wts1, (0, 0)))
    out["rows"]["mgemm_floor_256"] = round(us_floor, 2)
    print(f"mgemm overhead floor (k=n=256, bszm=1): {us_floor:7.2f} us")

    # 4. full serving layer step: 6 calls + SwiGLU glue, raw vs graphed
    Cg, Ahg = bufs(g, TOPK)
    Cu, Ahu = bufs(g, TOPK)
    Cd, Ahd = bufs(d, TOPK)
    Cg2, _ = bufs(gd, TOPK)
    Cu2, _ = bufs(gd, TOPK)
    Cd2, Ahd2 = bufs(dd, TOPK)

    def layer_step():
        g.mgemm(A, Cg, Ahg, idx6, None, (0, 0))
        g.mgemm(A, Cu, Ahu, idx6, None, (0, 0))
        gd.mgemm(A, Cg2, Ahg, idx6, None, (0, MUL1))
        gd.mgemm(A, Cu2, Ahu, idx6, None, (0, MUL1))
        hh = (torch.nn.functional.silu(Cg[:1, 0] + Cg2[:1, 0])
              * (Cu[:1, 0] + Cu2[:1, 0])).half().view(1, 1, I)
        d.mgemm(hh, Cd, Ahd, idx6, wts6, (0, 0))
        dd.mgemm(hh, Cd2, Ahd2, idx6, wts6, (0, MUL1))

    us_step = time_us(layer_step, warmup=50, iters=200)
    out["rows"]["layer_step_6call_raw"] = round(us_step, 2)
    print(f"layer step (6 mgemm + glue) RAW: {us_step:7.2f} us "
          f"-> {1e6 / (us_step * 43):5.1f} tok/s MoE-only ceiling (43L)")

    graph = torch.cuda.CUDAGraph()
    layer_step()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        layer_step()
    us_graph = time_us(graph.replay, warmup=50, iters=200)
    out["rows"]["layer_step_6call_graph"] = round(us_graph, 2)
    print(f"layer step (6 mgemm + glue) GRAPH: {us_graph:7.2f} us "
          f"-> {1e6 / (us_graph * 43):5.1f} tok/s MoE-only ceiling (43L)")

    # 5. multi-token batching INSIDE one mgemm (kernel supports it in
    #    v1.3.0: num_tokens groups the final reduction; -1 indices are
    #    skipped) vs the serving per-token loop — the C>1 unlock number
    for m in (4, 8, 16):
        bszm = m * TOPK
        Am = (torch.randn(bszm, 1, H, device=DEV) * 0.05).half()
        Cm = torch.zeros(bszm, 1, I, device=DEV, dtype=torch.float)
        Ahm = torch.empty(bszm, 1, H, device=DEV, dtype=torch.half)
        idxm = torch.arange(bszm, dtype=torch.int64, device=DEV) % TOPK
        idxm = idxm.view(1, -1)
        wtsm = torch.full((1, bszm), 1.0 / TOPK, device=DEV).half()

        def one_batched():
            ext.exl3_mgemm(Am, g.tabs[0], Cm, g.tabs[1], Ahm, g.tabs[2],
                           idxm, wtsm, 2, -1, 0, 0, -1, -1, 0, m)

        us_b = time_us(one_batched, warmup=50, iters=200)
        C6, Ah6 = bufs(g, TOPK)

        def loop_seq():
            for _ in range(m):
                g.mgemm(A, C6, Ah6, idx6, wts6, (0, 0))

        us_l = time_us(loop_seq, warmup=50, iters=200)
        out["rows"][f"batch_m{m}_one_call"] = round(us_b, 2)
        out["rows"][f"batch_m{m}_token_loop"] = round(us_l, 2)
        print(f"m={m:>2} g-proj K2: one mgemm (bszm={bszm:>2}, "
              f"num_tokens={m}) {us_b:7.2f} us vs per-token loop "
              f"{us_l:7.2f} us -> {us_l / us_b:4.1f}x")

    os.makedirs(RESULTS, exist_ok=True)
    path = f"{RESULTS}/bench_mgemm_decode.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
