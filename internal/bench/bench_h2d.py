"""[R] 2026-08-03: sustained H2D bandwidth microbench — the missing
number for the mode-5 (expert streaming, VRAM < base) envelope in
dutchman/docs/d3-allocator-spec.md v1.2. Catalog PCIe numbers lie
twice: pageable copies go through a bounce buffer, and a busy GPU
steals copy-engine/SM bandwidth. Measured here:

  1. idle H2D, pageable vs pinned, at pack-slot granularities
     (6.04 MiB = stream slot base(2,2,2); 7.04 MiB = delta slot) and
     large chunks (64/256 MiB) as the ceiling;
  2. H2D (pinned, slot-sized, side stream) CONCURRENT with a
     compute-saturating bf16 GEMM loop on the main stream — the
     number the mode-5 pager actually gets, plus the GEMM slowdown
     it inflicts.

Run on the streaming target class (5090):
    CUDA_VISIBLE_DEVICES=7 python3 bench_h2d.py \
        --out /workspace/vllm-moet/internal/exl3-sr-poc/results/bench_h2d_5090.json
"""
from __future__ import annotations

import argparse
import json
import time

import torch

DEV = "cuda:0"
SIZES_MIB = (6.04, 7.04, 64.0, 256.0)


def bench_copy(size_bytes: int, pinned: bool, seconds: float = 1.5,
               stream: torch.cuda.Stream | None = None) -> float:
    """-> GB/s (decimal) sustained over `seconds` of back-to-back copies."""
    n_bufs = max(2, int(min(2 * 2**30, 8 * size_bytes) // size_bytes))
    host = [torch.empty(size_bytes, dtype=torch.uint8, pin_memory=pinned)
            for _ in range(n_bufs)]
    dst = torch.empty(size_bytes, dtype=torch.uint8, device=DEV)
    ctx = torch.cuda.stream(stream) if stream else torch.cuda.stream(
        torch.cuda.current_stream())
    with ctx:
        for h in host:                       # warmup
            dst.copy_(h, non_blocking=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        copied = 0
        i = 0
        while time.perf_counter() - t0 < seconds:
            dst.copy_(host[i % n_bufs], non_blocking=True)
            copied += size_bytes
            i += 1
            if i % 64 == 0:
                torch.cuda.synchronize()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    return copied / dt / 1e9


def gemm_rate(n: int, seconds: float) -> tuple[float, int]:
    """bf16 GEMM loop on the current stream -> (TFLOP/s, iters)."""
    a = torch.randn(n, n, dtype=torch.bfloat16, device=DEV)
    b = torch.randn(n, n, dtype=torch.bfloat16, device=DEV)
    c = torch.empty_like(a)
    for _ in range(3):
        torch.mm(a, b, out=c)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    it = 0
    while time.perf_counter() - t0 < seconds:
        torch.mm(a, b, out=c)
        it += 1
        if it % 16 == 0:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return 2 * n**3 * it / dt / 1e12, it


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gemm-n", type=int, default=8192)
    ap.add_argument("--out", default="bench_h2d.json")
    args = ap.parse_args()
    name = torch.cuda.get_device_name(0)
    print(f"device: {name}")
    res = dict(device=name, sizes_mib=SIZES_MIB)

    for pinned in (False, True):
        tag = "pinned" if pinned else "pageable"
        res[f"idle_{tag}_gbps"] = {}
        for mib in SIZES_MIB:
            g = bench_copy(int(mib * 2**20), pinned)
            res[f"idle_{tag}_gbps"][str(mib)] = round(g, 2)
            print(f"idle {tag:<9} {mib:>7.2f} MiB: {g:6.2f} GB/s")

    # concurrent: GEMM on main stream, pinned slot copies on side stream
    side = torch.cuda.Stream()
    tflops_solo, _ = gemm_rate(args.gemm_n, 2.0)
    print(f"gemm solo: {tflops_solo:.1f} TFLOP/s (n={args.gemm_n})")
    res["gemm_solo_tflops"] = round(tflops_solo, 1)
    res["concurrent"] = {}
    for mib in SIZES_MIB[:2]:
        size = int(mib * 2**20)
        host = [torch.empty(size, dtype=torch.uint8, pin_memory=True)
                for _ in range(8)]
        dst = torch.empty(size, dtype=torch.uint8, device=DEV)
        stop = [False]
        copied = [0]

        import threading

        def copier():
            i = 0
            with torch.cuda.stream(side):
                while not stop[0]:
                    dst.copy_(host[i % 8], non_blocking=True)
                    copied[0] += size
                    i += 1
                    if i % 64 == 0:
                        side.synchronize()
                side.synchronize()

        th = threading.Thread(target=copier)
        t0 = time.perf_counter()
        th.start()
        tflops_load, _ = gemm_rate(args.gemm_n, 3.0)
        stop[0] = True
        th.join()
        dt = time.perf_counter() - t0
        gbps = copied[0] / dt / 1e9
        res["concurrent"][str(mib)] = dict(
            h2d_gbps=round(gbps, 2), gemm_tflops=round(tflops_load, 1),
            gemm_slowdown=round(1 - tflops_load / tflops_solo, 3))
        print(f"concurrent {mib:.2f} MiB: H2D {gbps:6.2f} GB/s | "
              f"gemm {tflops_load:.1f} TFLOP/s "
              f"({100 * (1 - tflops_load / tflops_solo):.1f}% slower)")

    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
