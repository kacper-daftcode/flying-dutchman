"""Decode-path timing: one fused exl3_gemm at K4 vs the SR pair (K2 base +
K2 delta = two calls + add) on a DS4 w13-shaped tensor [4096, 2048].

Also validates the full storage path: pack_trellis -> exl3_gemm output vs a
manual reconstruct-hgemm reference (had_r_128 + fp16 matmul + had_r_128).
"""
from __future__ import annotations

import json
import os
import time

import torch

from exl3_import import load_exl3
from sr_poc import load_expert_weights, qa_base, SharedDomain, DEV

RESULTS = "/poc/results"
LAYER = 21
EXPERT = 0


def pack_stream(Q, enc: torch.Tensor, K: int) -> torch.Tensor:
    return Q.pack_trellis(enc.to(DEV), {"K": K})


def time_call(fn, warmup=200, iters=1000) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = torch.cuda.Event(True)
    t1 = torch.cuda.Event(True)
    t0.record()
    for _ in range(iters):
        fn()
    t1.record()
    torch.cuda.synchronize()
    return t0.elapsed_time(t1) * 1000.0 / iters   # microseconds


def main():
    torch.set_grad_enabled(False)
    Q, ext = load_exl3()

    W = load_expert_weights(LAYER, EXPERT)["w1"]           # (4096, 2048) f32
    k, n = W.shape
    cap = torch.load(f"/capture/H_layer{LAYER:02d}.pt", map_location="cpu",
                     weights_only=False)
    H_data = {"H": cap["H"].clone().to(DEV), "count": cap["count"],
              "finalized": False}

    # direct K4 stream
    sd4 = SharedDomain(Q, W, H_data, 4, 42)
    wq4, enc4 = sd4.ldlq(sd4.W_reg, 4)
    tr4 = pack_stream(Q, enc4, 4)
    suh4 = sd4.su_f.flatten().half().contiguous()
    svh4 = sd4.sv_f.flatten().half().contiguous()

    # SR pair (K2 base + K2 delta, shared domain, delta scale folded into svh)
    sd2 = SharedDomain(Q, W, H_data, 2, 43)
    wqb, encb = sd2.ldlq(sd2.W_reg, 2)
    wqd, encd, s_d = sd2.quant_delta(sd2.W_reg - wqb, 2)
    trb = pack_stream(Q, encb, 2)
    trd = pack_stream(Q, encd, 2)
    suh2 = sd2.su_f.flatten().half().contiguous()
    svh2 = sd2.sv_f.flatten().half().contiguous()
    svh2d = (sd2.sv_f.flatten() / s_d).half().contiguous()

    # correctness: gemm vs manual reconstruct reference at K4, M=8
    M = 8
    A = (torch.randn(M, k, device=DEV) * 0.05).half()
    C = torch.empty(M, n, device=DEV, dtype=torch.half)
    Ah = torch.empty_like(A)
    ext.exl3_gemm(A, tr4, C, suh4, Ah, svh4, -1, False, True, -1)
    w_inner = torch.empty(k, n, device=DEV, dtype=torch.half)
    ext.reconstruct(w_inner, tr4, 4, False, True)
    xh = torch.empty_like(A)
    ext.had_r_128(A, xh, suh4, None, 1.0)
    y_ref = (xh @ w_inner)
    ext.had_r_128(y_ref, y_ref, None, svh4, 1.0)
    rel = ((C.float() - y_ref.float()).square().sum()
           / y_ref.float().square().sum().clamp_min(1e-30)).sqrt().item()
    # also confirm reconstruct matches the quantizer's own dequant values
    rel_rec = ((w_inner.float() - wq4).square().mean().sqrt()
               / wq4.square().mean().sqrt()).item()
    print(f"correctness: gemm-vs-reference rel={rel:.5f}, "
          f"reconstruct-vs-ldlq rel={rel_rec:.5f}")

    out = dict(shape=[k, n], correctness_gemm_rel=rel,
               correctness_reconstruct_rel=rel_rec, rows=[])
    for M in (1, 4, 8, 16):
        A = (torch.randn(M, k, device=DEV) * 0.05).half()
        Ah = torch.empty_like(A)
        C1 = torch.empty(M, n, device=DEV, dtype=torch.half)
        C2 = torch.empty(M, n, device=DEV, dtype=torch.half)

        def call_k4():
            ext.exl3_gemm(A, tr4, C1, suh4, Ah, svh4, -1, False, True, -1)

        def call_sr():
            ext.exl3_gemm(A, trb, C1, suh2, Ah, svh2, -1, False, True, -1)
            ext.exl3_gemm(A, trd, C2, suh2, Ah, svh2d, -1, False, True, -1)
            C1.add_(C2)

        us4 = time_call(call_k4)
        ussr = time_call(call_sr)
        gb4 = (k * n * 4 / 8) / (us4 * 1e-6) / 1e9
        gbsr = (k * n * 4 / 8) / (ussr * 1e-6) / 1e9
        row = dict(M=M, us_k4=round(us4, 2), us_sr=round(ussr, 2),
                   ratio=round(ussr / us4, 3), gbps_k4=round(gb4, 1),
                   gbps_sr_total=round(gbsr, 1))
        out["rows"].append(row)
        print(row)

    os.makedirs(RESULTS, exist_ok=True)
    with open(f"{RESULTS}/bench_gemm.json", "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", f"{RESULTS}/bench_gemm.json")


if __name__ == "__main__":
    main()
