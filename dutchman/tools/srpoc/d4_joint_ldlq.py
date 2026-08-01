"""Joint-feedback two-stage LDLQ probe (the D4 pivot).

d4_nested_probe measured that the honest two-stage penalty at TILE level is
only ~+2.4% (ext k2+k2 vs ext k4) — the +13.2% block-level penalty of
sr22-indep must therefore live in LDLQ SEQUENCING: the base pass propagates
base-only error feedback, and the delta pass then quantizes a residual whose
H-shaped structure the base feedback already distorted.

This probe tests the untested variant: ONE LDLQ sweep where every 16-row
block is quantized in two stages (base K2, then residual K2 at a fixed
per-tensor scale) and the error feedback uses the COMBINED reconstruction —
exactly how direct K4 gets its clean feedback, but emitting two independent
streams in the UNCHANGED pack-v3 format (no kernel, no format change).

Arms per tensor (full pipeline, sr_poc metrics):
  direct-k2 / direct-k4     Q.quantize_exl3 anchors (as sr_poc)
  sr22-indep                base LDLQ pass + independent delta (sr_poc P2 op)
  sr22-joint                this probe: joint-feedback two-stage LDLQ
For joint: also base-alone metrics (the standalone base plane still serves
the gate economics — its solo quality must not collapse).

Block metric = full SwiGLU expert (w1,w3,w2) vs FP4-exact, 4096 real rows,
directly comparable to M_EXL3_SR_POC (direct K4 0.0530 / indep 0.0600).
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
from sr_poc import (
    SEED0,
    SWIGLU_LIMIT,
    SharedDomain,
    load_expert_weights,
    qa_base,
    rel_rms,
    swiglu_block,
)

DEV = "cuda:0"
RESULTS = os.environ.get("POC_RESULTS", "/poc/results")
X_EVAL_ROWS = 4096


def _qa_cb(qa: dict, K: int, cb: str) -> dict:
    out = {k: v for k, v in qa.items() if k not in ("mcg", "mul1")}
    out["K"] = K
    if cb == "mul1":
        out["mul1"] = True
    elif cb == "mcg":
        out["mcg"] = True
    else:
        assert cb == "3inst", cb
    return out


def joint_ldlq(Q, sd: SharedDomain, Kb: int, Kd: int, s_delta: float,
               lam: float = 0.0, collect: bool = False,
               base_cb: str = "mul1", delta_cb: str = "mul1"):
    """One LDLQ sweep, two-stage per 16-row block, SPLIT error feedback.

    Two parallel error cascades over the same sweep:
      comp_b propagates the BASE-only error, comp_c the COMBINED error.
    The base stage quantizes against lam*comp_b + (1-lam)*comp_c, the delta
    stage always against the combined-compensated target.
      lam=0: pure joint feedback (base plane couples to the delta),
      lam=1: base stream is EXACTLY the independent base (today's plane),
             delta still inherits single-sweep combined coupling ("J2").
    Returns (base_q, combo_q) in the regularized domain.
    """
    W = sd.W_reg
    Lm = sd.L
    qa_b = _qa_cb(sd.qa, Kb, base_cb)
    qa_d = _qa_cb(sd.qa, Kd, delta_cb)
    device = W.device
    size_k, size_n = W.shape
    tiles_n = size_n // 16
    buf_size_k = 128
    perm = Q.tensor_core_perm(device)
    perm_i = Q.tensor_core_perm_i(device)

    prod_b = torch.zeros((size_k, size_n), dtype=torch.float, device=device)
    prod_c = torch.zeros((size_k, size_n), dtype=torch.float, device=device)
    base_q = torch.zeros_like(W)
    combo_q = torch.zeros_like(W)
    enc_b = enc_d = None
    if collect:
        enc_b = torch.zeros((size_k // 16, tiles_n, 256), dtype=torch.short,
                            device=device)
        enc_d = torch.zeros_like(enc_b)

    for j in range(size_k, 0, -buf_size_k):
        i = j - buf_size_k
        b_weight = W[i:j]
        b_base = base_q[i:j]
        b_combo = combo_q[i:j]
        b_L = Lm[i:j]
        bp_b = prod_b[i:j]
        bp_c = prod_c[i:j]
        for bj in range(buf_size_k, 0, -16):
            bi = bj - 16
            bb_L = b_L[bj:, i + bi:i + bj]
            comp_b = bp_b[bi:bj]
            comp_b.addmm_(bb_L.T, b_weight[bj:] - b_base[bj:],
                          alpha=1.0, beta=1.0)
            comp_c = bp_c[bi:bj]
            comp_c.addmm_(bb_L.T, b_weight[bj:] - b_combo[bj:],
                          alpha=1.0, beta=1.0)
            rows_b = b_weight[bi:bj] + (lam * comp_b + (1.0 - lam) * comp_c)
            rows_c = b_weight[bi:bj] + comp_c
            tiles_b = rows_b.reshape(16, tiles_n, 16).permute(1, 0, 2) \
                            .reshape(tiles_n, 256)[:, perm].contiguous()
            tiles_c = rows_c.reshape(16, tiles_n, 16).permute(1, 0, 2) \
                            .reshape(tiles_n, 256)[:, perm].contiguous()
            qb, ib = Q.quantize_tiles(tiles_b, qa_b)
            qd, idd = Q.quantize_tiles((tiles_c - qb) * s_delta, qa_d)
            qc = qb + qd / s_delta
            if collect:
                enc_b[(i + bi) // 16] = ib
                enc_d[(i + bi) // 16] = idd
            for dst, src in ((base_q, qb), (combo_q, qc)):
                t = src[:, perm_i].reshape(tiles_n, 16, 16) \
                    .permute(1, 0, 2).reshape(16, size_n)
                dst[i + bi:i + bj] = t
        prod_b.addmm_(b_L.T, b_weight - b_base, alpha=1.0, beta=1.0)
        prod_c.addmm_(b_L.T, b_weight - b_combo, alpha=1.0, beta=1.0)
    if collect:
        return base_q, combo_q, enc_b, enc_d
    return base_q, combo_q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=21)
    ap.add_argument("--experts", type=str, default="0,37,128")
    args = ap.parse_args()
    experts = [int(e) for e in args.experts.split(",")]

    torch.set_grad_enabled(False)
    Q, _ext = load_exl3()
    os.makedirs(RESULTS, exist_ok=True)

    cap = torch.load(f"/capture/H_layer{args.layer:02d}.pt", map_location="cpu",
                     weights_only=False)
    x_all = torch.load(f"/capture/x_layer{args.layer:02d}.pt",
                       map_location="cpu", weights_only=False).to(DEV).float()
    xs = x_all[:X_EVAL_ROWS]

    rows, block_rows = [], []
    for expert in experts:
        print(f"== expert {expert}", flush=True)
        Wt = load_expert_weights(args.layer, expert)
        w1, w2, w3 = Wt["w1"], Wt["w2"], Wt["w3"]

        h_all = []
        for i in range(0, x_all.shape[0], 8192):
            xb = x_all[i:i + 8192]
            g = torch.clamp(xb @ w1, max=SWIGLU_LIMIT)
            u = torch.clamp(xb @ w3, min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
            h_all.append(F.silu(g) * u)
        h_all = torch.cat(h_all)
        H2_sum = h_all.T @ h_all
        n_h = h_all.shape[0]
        hs = h_all[:X_EVAL_ROWS]
        del h_all

        H13 = {"H": cap["H"].clone().to(DEV), "count": cap["count"],
               "finalized": False}
        H2 = {"H": H2_sum, "count": n_h, "finalized": False}

        recon: dict = {}
        seed = SEED0 + 10000 * expert
        for name, W, Hd, ev in (("w1", w1, H13, xs), ("w3", w3, H13, xs),
                                ("w2", w2, H2, hs)):
            def emit(variant, Wq, t=None):
                rows.append(dict(layer=args.layer, expert=expert, tensor=name,
                                 variant=variant,
                                 wrel=round(rel_rms(Wq - W, W), 5),
                                 yrel=round(rel_rms(ev @ (Wq - W), ev @ W), 5),
                                 t_s=round(t, 1) if t else None))
                recon[(expert, name, variant)] = Wq.half()
                print(f"  L{args.layer}/E{expert}/{name} {variant:<12} "
                      f"wrel={rows[-1]['wrel']:.4f} yrel={rows[-1]['yrel']:.4f}",
                      flush=True)

            # anchors
            for K in (2, 4):
                t0 = time.time()
                wq, _p, _k = Q.quantize_exl3(W.clone(), Hd, qa_base(K, seed), True)
                emit(f"direct-k{K}", wq, time.time() - t0)
                del wq

            # sr22-indep (sr_poc P2 construction)
            t0 = time.time()
            sd = SharedDomain(Q, W, Hd, 2, seed + 102)
            wq_b, _ = sd.ldlq(sd.W_reg, 2)
            base_orig = sd.dereg(wq_b)
            emit("indep-base", base_orig)
            wq_d, _p, _k = Q.quantize_exl3(
                (W - base_orig).contiguous(), Hd, qa_base(2, seed + 300), True)
            emit("sr22-indep", base_orig + wq_d, time.time() - t0)
            resid_std = (sd.W_reg - wq_b).square().mean().sqrt().item()
            del wq_b, wq_d, base_orig, sd

            # sr22-joint family (this probe): lam=0 pure joint, lam=1 = "J2"
            for lam in (0.0, 0.5, 1.0):
                t0 = time.time()
                sd = SharedDomain(Q, W, Hd, 2, seed + 102)
                s_delta = Q.codebook_scale / max(resid_std, 1e-12)
                bq, cq = joint_ldlq(Q, sd, 2, 2, s_delta, lam=lam)
                tag = f"l{lam:.1f}"
                emit(f"joint-base-{tag}", sd.dereg(bq))
                emit(f"sr22-joint-{tag}", sd.dereg(cq), time.time() - t0)
                del bq, cq, sd
                torch.cuda.empty_cache()

        # block metric
        y0 = swiglu_block(xs, w1, w3, w2)
        for cfg in sorted({v for (_e, _t, v) in recon
                           if (expert, "w1", v) in recon
                           and (expert, "w3", v) in recon
                           and (expert, "w2", v) in recon}):
            yb = swiglu_block(xs,
                              recon[(expert, "w1", cfg)].float(),
                              recon[(expert, "w3", cfg)].float(),
                              recon[(expert, "w2", cfg)].float())
            block_rows.append(dict(expert=expert, config=cfg,
                                   block_rel=round(rel_rms(yb - y0, y0), 5)))
            print(f"  block {cfg:<12} rel={block_rows[-1]['block_rel']:.4f}",
                  flush=True)
        del recon, Wt, w1, w2, w3, H2_sum, H13, H2
        torch.cuda.empty_cache()

    out = dict(layer=args.layer, experts=experts, rows=rows, block=block_rows)
    path = f"{RESULTS}/d4_joint_L{args.layer}.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", path, flush=True)

    def geo(vals):
        return math.exp(sum(math.log(max(v, 1e-12)) for v in vals) / len(vals))

    print("\n==== block geomean over experts ====")
    for cfg in sorted({b["config"] for b in block_rows}):
        vals = [b["block_rel"] for b in block_rows if b["config"] == cfg]
        print(f"{cfg:<14} block={geo(vals):.4f} (n={len(vals)})")


if __name__ == "__main__":
    main()
