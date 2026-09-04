"""Batch-vs-scalar quantizer A/B — byte parity + wall clock ([Y] 2026-08-07).

Question (user): the fleet's pack builders call scalar quantize_exl3 per
tensor; is that optimal? The batch path (quantize_exl3_batch) amortizes the
scale search and the LDLQ recursion across tensors, but v1.3.0's batch RNG
diverges from the scalar path for seeded tensors. Sinter's RNG-exact port
(FD_RNG_EXACT_BATCH=1, charter step 1 / section 12.2) claims byte-identity
with the scalar path — if that holds on the FLEET's quant args (3INST base,
per-tensor det_seed, apply_out_scales, sigma_reg=0.025), the builders can
switch to batch and keep identical pack bytes.

Cells:
  P1 parity: per tensor, trellis/suh/svh bitwise-equal scalar vs batch(+flag)
  P2 clock:  quant-only wall time per arm (weight loading / Hessian build
             excluded — identical in both arms), plus per-call breakdown.

Arms mirror build_base_pack.build_layer exactly: same qa_3inst args, same
det_seed, same job set (w1/w3 @K2 shared layer Hessian; w2 @K1/K2/K3
per-expert Hessian from real SwiGLU intermediates, 8192 tokens). Batch-arm
grouping: one shared-H call for all w1/w3 (list order e0.w1, e0.w3, e1.w1,
… so the layer Hessian finalizes under the same seed as the scalar loop),
then one stacked call per K for w2 (each per-expert Hessian finalizes in
the K1 call under that tensor's seed, as in the scalar loop).

Run (container, PYTHONPATH=/fd/fd/tools:/fd/fd/ref:/fd/fd/tools/rigs):
  python3 batch_parity_ab.py --layer 0 --experts 16 [--out /poc/results/batch_ab]
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

from exl3_import import load_exl3
from sr_poc import SWIGLU_LIMIT, load_expert_weights
from build_base_pack import H2_TOKENS, W13_KS, W2_KS, det_seed, qa_3inst

DEV = "cuda:0"


def load_layer_inputs(layer: int):
    cap = torch.load(f"/capture/H_layer{layer:02d}.pt", map_location="cpu",
                     weights_only=False)
    x_all = torch.load(f"/capture/x_layer{layer:02d}.pt", map_location="cpu",
                       weights_only=False).to(DEV).float()
    return cap["H"], cap["count"], x_all[:H2_TOKENS]


def h2_for(W: dict, xs: torch.Tensor) -> dict:
    h = F.silu(torch.clamp(xs @ W["w1"], max=SWIGLU_LIMIT)) * \
        torch.clamp(xs @ W["w3"], min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
    H2 = {"H": (h.T @ h), "count": h.shape[0], "finalized": False}
    del h
    return H2


def pack_cpu(pk: dict, perr: float) -> dict:
    return {"trellis": pk["trellis"].to("cpu", torch.int16),
            "suh": pk["suh"].cpu(), "svh": pk["svh"].cpu(),
            "perr": float(perr)}


def warmup(Q) -> None:
    """One throwaway quant so one-time CUDA/ext init lands outside both arms."""
    w = torch.randn(2048, 4096, device=DEV)
    x = torch.randn(512, 2048, device=DEV)
    H = {"H": (x.T @ x), "count": 512, "finalized": False}
    Q.quantize_exl3(w, H, {"K": 1, "devices": [DEV], "seed": 0,
                           "sigma_reg": 0.025, "apply_out_scales": True}, False)
    torch.cuda.synchronize()


def scalar_arm(Q, layer: int, experts: list[int], H13_sum, count, xs):
    H13 = {"H": H13_sum.clone().to(DEV), "count": count, "finalized": False}
    out, t_quant = {}, 0.0
    for e in experts:
        W = load_expert_weights(layer, e)
        H2 = h2_for(W, xs)
        jobs = ([("w1", K, H13) for K in W13_KS]
                + [("w3", K, H13) for K in W13_KS]
                + [("w2", K, H2) for K in W2_KS])
        for proj, K, H_data in jobs:
            seed = det_seed(layer, e, proj, K)
            torch.cuda.synchronize()
            t0 = time.time()
            wq, perr, pk = Q.quantize_exl3(
                W[proj].clone(), H_data, qa_3inst(K, seed), False)
            torch.cuda.synchronize()
            t_quant += time.time() - t0
            out[f"e{e}.{proj}.k{K}"] = pack_cpu(pk, perr)
            del wq, pk
        del W, H2
        torch.cuda.empty_cache()
    return out, t_quant


def batch_arm(Q, layer: int, experts: list[int], H13_sum, count, xs):
    os.environ["FD_RNG_EXACT_BATCH"] = "1"
    H13 = {"H": H13_sum.clone().to(DEV), "count": count, "finalized": False}
    Ws = {e: load_expert_weights(layer, e) for e in experts}
    H2s = {e: h2_for(Ws[e], xs) for e in experts}
    out, t_quant, calls = {}, 0.0, []

    def run(names, weights, hdatas, qas, tag):
        nonlocal t_quant
        torch.cuda.synchronize()
        t0 = time.time()
        res = Q.quantize_exl3_batch(weights, hdatas, qas)
        torch.cuda.synchronize()
        dt = time.time() - t0
        t_quant += dt
        calls.append({"call": tag, "tensors": len(names),
                      "seconds": round(dt, 3)})
        for nm, (perr, pk) in zip(names, res):
            out[nm] = pack_cpu(pk, perr)

    names, weights, hdatas, qas = [], [], [], []
    for e in experts:
        for proj in ("w1", "w3"):
            for K in W13_KS:
                names.append(f"e{e}.{proj}.k{K}")
                weights.append(Ws[e][proj].clone())
                hdatas.append(H13)
                qas.append(qa_3inst(K, det_seed(layer, e, proj, K)))
    run(names, weights, hdatas, qas, "w13.k2.sharedH")

    for K in W2_KS:
        names, weights, hdatas, qas = [], [], [], []
        for e in experts:
            names.append(f"e{e}.w2.k{K}")
            weights.append(Ws[e]["w2"].clone())
            hdatas.append(H2s[e])
            qas.append(qa_3inst(K, det_seed(layer, e, "w2", K)))
        run(names, weights, hdatas, qas, f"w2.k{K}.stacked")

    del Ws, H2s
    torch.cuda.empty_cache()
    return out, t_quant, calls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--experts", type=int, default=16)
    ap.add_argument("--out", default="/poc/results/batch_ab")
    args = ap.parse_args()
    torch.set_grad_enabled(False)

    Q, _ext = load_exl3()
    experts = list(range(args.experts))
    H13_sum, count, xs = load_layer_inputs(args.layer)
    warmup(Q)

    t0 = time.time()
    scalar, t_scalar = scalar_arm(Q, args.layer, experts, H13_sum, count, xs)
    t1 = time.time()
    batch, t_batch, calls = batch_arm(Q, args.layer, experts, H13_sum, count, xs)
    t2 = time.time()

    mismatches = []
    for nm in scalar:
        for f in ("trellis", "suh", "svh"):
            a, b = scalar[nm][f], batch[nm][f]
            if a.shape != b.shape:
                mismatches.append({"tensor": nm, "field": f, "bad": "shape"})
            elif not torch.equal(a, b):
                mismatches.append({"tensor": nm, "field": f,
                                   "bad": int((a != b).sum())})
    max_perr_delta = max(abs(scalar[nm]["perr"] - batch[nm]["perr"])
                         for nm in scalar)

    verdict = {
        "layer": args.layer, "experts": args.experts,
        "tensors": len(scalar),
        "parity": "PASS" if not mismatches else "FAIL",
        "mismatches": mismatches[:20],
        "max_perr_delta": max_perr_delta,
        "t_quant_scalar_s": round(t_scalar, 2),
        "t_quant_batch_s": round(t_batch, 2),
        "speedup_quant": round(t_scalar / t_batch, 2) if t_batch else None,
        "t_arm_scalar_s": round(t1 - t0, 2),
        "t_arm_batch_s": round(t2 - t1, 2),
        "batch_calls": calls,
        "gpu": torch.cuda.get_device_name(0),
        "fd_sha": os.environ.get("FD_SHA", "unknown"),
        "note": "arms mirror build_base_pack; quant-only timings exclude "
                "weight load + Hessian build (identical in both arms)",
    }
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out,
                        f"batch_ab_L{args.layer:02d}_E{args.experts}.json")
    with open(path, "w") as f:
        json.dump(verdict, f, indent=1)
    print(json.dumps(verdict, indent=1))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
