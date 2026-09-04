"""Allocation grid — plan item 8 ([P] Lane B, 2026-08-01).

Per-projection (w1,w3,w2) K mixes for the resident BASE and the
independent-residual DELTA (the shipped pack-v3 construction: base =
full quantize_exl3 at Kb; delta = full quantize_exl3 of (W - base) in
its own domain), measured against FP4-exact ground truth on real DS4
experts (L{POC_LAYER}, real H + captured x — same rig as sr_poc.py).

Decides at once (PLAN_GATE_DELTA_2026-07-31.md item 8):
  - ΔK1 cheap-slot rung        b222_d111  lives if block <= ~0.12
  - w2-heavy delta             b222_d113  (FloE corroboration)
  - 1.67-bpw small base        b113_d222 / b113_d223  live if
                               promoted block <= ~0.08-0.09
  - FloE (gate,up,down) base   b213_d222  (measure-first; serving w13
                               is one fused GEMM -> surgery if it wins)

Anchors for continuity: direct-k2/k4 per tensor and the b222_d222
reference, which must reproduce the M-doc / [Q] block geomean ~0.0602.

Run (inside the probe container,
PYTHONPATH=/fd/fd/tools:/fd/fd/ref:/fd/fd/tools/rigs):
    python3 /fd/fd/tools/rigs/alloc_grid.py --experts 0,37,128
Results -> /poc/results/alloc_grid_L{layer}.json (internal/, per the
fleet contract: code in the fork, results in Moet internal/).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F

from exl3_import import load_exl3
from sr_poc import (RESULTS, SWIGLU_LIMIT, X_EVAL_ROWS, h_proxy,
                    load_expert_weights, qa_base, rel_rms, swiglu_block,
                    y_rel)

DEV = "cuda:0"
SEED0 = 7500

# (tag, base (K_w1,K_w3,K_w2), delta (K_w1,K_w3,K_w2) | None)
GRID = [
    ("b222_d222", (2, 2, 2), (2, 2, 2)),   # reference (pack-v3 today)
    ("b222_d111", (2, 2, 2), (1, 1, 1)),   # cheap-slot rung (3.0 avg)
    ("b222_d113", (2, 2, 2), (1, 1, 3)),   # w2-heavy delta (3.67)
    ("b113_d222", (1, 1, 3), (2, 2, 2)),   # 1.67 base track (3.67)
    ("b113_d223", (1, 1, 3), (2, 2, 3)),   # 1.67 base, w2-heavy Δ (4.0)
    ("b213_d222", (2, 1, 3), (2, 2, 2)),   # FloE gate/up/down base (4.0)
    # (2,2,1) = the EXISTING pack W2K=1 rung (w13_k is hardcoded 2 in
    # the serving loader; only w2_k follows VLLM_MOE_W2_EXL3_W2K) —
    # same 1.67 avg as (1,1,3) but servable with NO loader surgery,
    # and it starves w2 instead of the grid-measured most-sensitive
    # w3. Added 08-01 after the loader check ([P] round 2).
    ("b221_d222", (2, 2, 1), (2, 2, 2)),   # 1.67 alt track (3.67)
    ("b221_d223", (2, 2, 1), (2, 2, 3)),   # 1.67 alt, w2-heavy Δ (4.0)
]
ANCHOR_KS = (2, 4)          # direct-K anchors emitted per tensor
TENSORS = ("w1", "w3", "w2")


def geomean(vals):
    return math.exp(sum(math.log(max(v, 1e-12)) for v in vals) / len(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int,
                    default=int(os.environ.get("POC_LAYER", "21")))
    ap.add_argument("--experts", type=str,
                    default=os.environ.get("POC_EXPERTS", "0,37,128"))
    args = ap.parse_args()
    layer = args.layer
    experts = [int(e) for e in args.experts.split(",")]

    torch.set_grad_enabled(False)
    Q, _ext = load_exl3()
    os.makedirs(RESULTS, exist_ok=True)

    cap = torch.load(f"/capture/H_layer{layer:02d}.pt", map_location="cpu",
                     weights_only=False)
    H13_sum, count = cap["H"], cap["count"]
    H13_orig = (H13_sum / count).to(DEV)
    x_all = torch.load(f"/capture/x_layer{layer:02d}.pt", map_location="cpu",
                       weights_only=False).to(DEV).float()
    xs = x_all[:X_EVAL_ROWS]
    print(f"layer {layer}: H count={count}, x={tuple(x_all.shape)}")

    rows: list[dict] = []
    block_rows: list[dict] = []

    for expert in experts:
        print(f"== expert {expert}")
        Wt = load_expert_weights(layer, expert)
        w1, w2, w3 = Wt["w1"], Wt["w2"], Wt["w3"]
        W = {"w1": w1, "w3": w3, "w2": w2}

        # exact intermediate activations -> w2 Hessian + eval rows
        h_all = []
        for i in range(0, x_all.shape[0], 8192):
            xb = x_all[i:i + 8192]
            g = torch.clamp(xb @ w1, max=SWIGLU_LIMIT)
            u = torch.clamp(xb @ w3, min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
            h_all.append(F.silu(g) * u)
        h_all = torch.cat(h_all)
        H2_sum = h_all.T @ h_all
        H2_orig = (H2_sum / h_all.shape[0]).to(DEV)
        hs = h_all[:X_EVAL_ROWS]
        H_data = {
            "w1": {"H": H13_sum.clone().to(DEV), "count": count,
                   "finalized": False},
            "w3": {"H": H13_sum.clone().to(DEV), "count": count,
                   "finalized": False},
            "w2": {"H": H2_sum.clone().to(DEV), "count": h_all.shape[0],
                   "finalized": False},
        }
        H_orig = {"w1": H13_orig, "w3": H13_orig, "w2": H2_orig}
        X_ev = {"w1": xs, "w3": xs, "w2": hs}
        del h_all

        def emit_row(tensor, variant, Wq, kind, Kb, Kd=None, t=None):
            E = Wq - W[tensor]
            rows.append(dict(
                layer=layer, expert=expert, tensor=tensor, variant=variant,
                kind=kind, Kb=Kb, Kd=Kd,
                wrel=rel_rms(E, W[tensor]),
                hprox=h_proxy(E, W[tensor], H_orig[tensor]),
                yrel=y_rel(E, W[tensor], X_ev[tensor]),
                t_quant_s=round(t, 2) if t else None))
            print(f"  L{layer}/E{expert}/{tensor} {variant:<12} {kind:<9} "
                  f"wrel={rows[-1]['wrel']:.4f} yrel={rows[-1]['yrel']:.4f}")

        # ---- base cache: (tensor, K) -> reconstruction (also anchors)
        base_ks = {t: set() for t in TENSORS}
        for _tag, bks, _dks in GRID:
            for t, K in zip(TENSORS, bks):
                base_ks[t].add(K)
        for t in TENSORS:
            base_ks[t].update(ANCHOR_KS)
        base = {}
        seed = SEED0 + 10000 * expert
        for t in TENSORS:
            for K in sorted(base_ks[t]):
                t0 = time.time()
                wq, _perr, _pk = Q.quantize_exl3(
                    W[t].clone(), H_data[t], qa_base(K, seed + K), True)
                base[(t, K)] = wq
                emit_row(t, f"direct-k{K}", wq, "base", K,
                         t=time.time() - t0)

        # ---- delta cache: (tensor, Kb, Kd) -> combined reconstruction
        comb = {}
        for _tag, bks, dks in GRID:
            if dks is None:
                continue
            for t, Kb, Kd in zip(TENSORS, bks, dks):
                key = (t, Kb, Kd)
                if key in comb:
                    continue
                t0 = time.time()
                resid = (W[t] - base[(t, Kb)]).contiguous()
                dq, _perr, _pk = Q.quantize_exl3(
                    resid, H_data[t],
                    qa_base(Kd, seed + 31 * Kb + 7 * Kd), True)
                comb[key] = base[(t, Kb)] + dq
                emit_row(t, f"b{Kb}+d{Kd}", comb[key], "combined", Kb, Kd,
                         t=time.time() - t0)
                del dq, resid

        # ---- block eval
        y0 = swiglu_block(xs, w1, w3, w2)

        def emit_block(cfg, r1, r3, r2, kind, bpw_base, bpw_prom):
            yb = swiglu_block(xs, r1.float(), r3.float(), r2.float())
            block_rows.append(dict(
                layer=layer, expert=expert, config=cfg, kind=kind,
                bpw_base=round(bpw_base, 3), bpw_promoted=round(bpw_prom, 3),
                block_rel=rel_rms(yb - y0, y0)))
            print(f"  block {cfg:<12} {kind:<9} "
                  f"rel={block_rows[-1]['block_rel']:.4f}")

        for K in ANCHOR_KS:
            emit_block(f"direct-k{K}", base[("w1", K)], base[("w3", K)],
                       base[("w2", K)], "anchor", K, K)
        seen_bases = set()
        for tag, bks, dks in GRID:
            btag = "b" + "".join(map(str, bks))
            if btag not in seen_bases:
                seen_bases.add(btag)
                emit_block(btag, base[("w1", bks[0])], base[("w3", bks[1])],
                           base[("w2", bks[2])], "base-solo",
                           sum(bks) / 3, sum(bks) / 3)
            if dks is None:
                continue
            emit_block(tag,
                       comb[("w1", bks[0], dks[0])],
                       comb[("w3", bks[1], dks[1])],
                       comb[("w2", bks[2], dks[2])], "combined",
                       sum(bks) / 3, (sum(bks) + sum(dks)) / 3)

        del Wt, w1, w2, w3, W, base, comb, H_data, H2_sum, H2_orig, hs
        torch.cuda.empty_cache()

    out = dict(layer=layer, experts=experts, x_rows=int(x_all.shape[0]),
               eval_rows=X_EVAL_ROWS, grid=[list(g) for g in GRID],
               rows=rows, block=block_rows)
    path = f"{RESULTS}/alloc_grid_L{layer}.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", path)

    print("\n==== block geomean over experts ====")
    for cfg in sorted({b["config"] for b in block_rows}):
        sub = [b for b in block_rows if b["config"] == cfg]
        vals = [b["block_rel"] for b in sub]
        print(f"{cfg:<12} {sub[0]['kind']:<9} bpw {sub[0]['bpw_base']:.2f}"
              f"->{sub[0]['bpw_promoted']:.2f}  block={geomean(vals):.4f}"
              f"   (n={len(vals)})")


if __name__ == "__main__":
    main()
