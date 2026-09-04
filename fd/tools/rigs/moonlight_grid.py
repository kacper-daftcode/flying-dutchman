"""Item-14 step 2 ([P] 2026-08-03): the FP8/full-precision-master
experiment — calibrated trellis base+Δ vs an FP4-CAST of the SAME
master, on Moonlight-16B-A3B (BF16 master; DS4 is FP4-native so this
claim is unmeasurable there — the generalization the write-up needs).

Ground truth = the BF16 expert weights. Variants per expert:
  fp4cast      DS4-format cast: e2m1 grid, e8m0 scale per 32 along K
               (≈4.25 bpw incl. scales) — the comparator
  direct-k2/k4 EXL3 anchors
  b222_d222    today's shipped allocation (4.0 promoted)
  b221_d223    the 1.67-base track allocation (4.0 promoted)
Metrics: per-tensor wrel/yrel + full SwiGLU block rel-RMS (real x from
the Moonlight capture; per-expert H2 from real intermediates), geomean
over experts. Thesis (QTIP-class): trellis base+Δ at ~4.0 bpw <=
fp4cast error at fewer effective bytes.

Run (container: /model = Moonlight, /capture = moonlight capture,
/poc = results store, PYTHONPATH=/fd/fd/tools:/fd/fd/ref:/fd/fd/tools/rigs,
EXL3_REPO=/fd):
    python3 moonlight_grid.py --layer 13 --experts 0,21,42
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F
from safetensors import safe_open

from exl3_import import load_exl3
from sr_poc import RESULTS, h_proxy, qa_base, rel_rms, y_rel

from build_base_pack import qa_3inst

DEV = "cuda:0"
SEED0 = 33000
SWIGLU_LIMIT = None          # Moonlight: no clamp in the HF impl
X_EVAL_ROWS = 4096
GRID = [
    ("b222_d222", (2, 2, 2), (2, 2, 2)),
    ("b221_d223", (2, 2, 1), (2, 2, 3)),
]
ANCHOR_KS = (2, 4)
TENSORS = ("w1", "w3", "w2")
_IDX = None


def load_expert_weights_ml(layer_t: int, expert: int):
    """HF bf16 experts -> quantizer-form (in, out) f32."""
    global _IDX
    if _IDX is None:
        _IDX = json.load(open("/model/model.safetensors.index.json"))
    wm = _IDX["weight_map"]
    name = {"w1": "gate_proj", "w3": "up_proj", "w2": "down_proj"}
    out = {}
    for wn, hf in name.items():
        key = f"model.layers.{layer_t}.mlp.experts.{expert}.{hf}.weight"
        with safe_open(f"/model/{wm[key]}", framework="pt",
                       device="cpu") as f:
            out[wn] = f.get_tensor(key).float().T.contiguous().to(DEV)
    return out


E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def fp4cast(W: torch.Tensor) -> torch.Tensor:
    """DS4-checkpoint-format cast: per-32 block along K (dim 0 in
    quantizer form = in_features), e8m0 scale = 2^ceil(log2(amax/6)),
    values snapped to the signed e2m1 grid."""
    k, n = W.shape
    Wb = W.view(k // 32, 32, n)
    amax = Wb.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
    e = torch.ceil(torch.log2(amax / 6.0))
    sc = torch.pow(2.0, e)
    grid = E2M1.to(W.device)
    q = (Wb / sc).unsqueeze(-1)                        # [K/32,32,N,1]
    j = (q.abs() - grid.view(1, 1, 1, -1)).abs().argmin(dim=-1)
    vals = grid[j] * q.squeeze(-1).sign()
    return (vals * sc).view(k, n)


def swiglu_block(x, w1, w3, w2):
    g = (x @ w1).float()
    u = (x @ w3).float()
    h = F.silu(g) * u
    return h @ w2


def geomean(vals):
    return math.exp(sum(math.log(max(v, 1e-12)) for v in vals) / len(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=13,
                    help="MoE ordinal (mapping.json translates)")
    ap.add_argument("--experts", type=str, default="0,21,42")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    Q, _ext = load_exl3()
    os.makedirs(RESULTS, exist_ok=True)
    mapping = json.load(open("/capture/mapping.json"))[
        "moe_ordinal_to_transformer_layer"]
    layer_t = int(mapping[str(args.layer)])
    experts = [int(e) for e in args.experts.split(",")]

    cap = torch.load(f"/capture/H_layer{args.layer:02d}.pt",
                     map_location="cpu", weights_only=False)
    H13_sum, count = cap["H"], cap["count"]
    H13_orig = (H13_sum / count).to(DEV)
    x_all = torch.load(f"/capture/x_layer{args.layer:02d}.pt",
                       map_location="cpu", weights_only=False) \
        .to(DEV).float()
    xs = x_all[:X_EVAL_ROWS]
    print(f"MoE ordinal {args.layer} = transformer layer {layer_t}; "
          f"H count={count}, x={tuple(x_all.shape)}")

    rows, block_rows = [], []
    for e in experts:
        W = load_expert_weights_ml(layer_t, e)
        h_all = F.silu(x_all @ W["w1"]) * (x_all @ W["w3"])
        H2_sum = h_all.T @ h_all
        H2_orig = (H2_sum / h_all.shape[0]).to(DEV)
        hs = h_all[:X_EVAL_ROWS]
        H_data = {"w1": {"H": H13_sum.clone().to(DEV), "count": count,
                         "finalized": False},
                  "w3": {"H": H13_sum.clone().to(DEV), "count": count,
                         "finalized": False},
                  "w2": {"H": H2_sum.clone(), "count": h_all.shape[0],
                         "finalized": False}}
        H_orig = {"w1": H13_orig, "w3": H13_orig, "w2": H2_orig}
        X_ev = {"w1": xs, "w3": xs, "w2": hs}
        del h_all

        def emit(t, variant, Wq, Kb, Kd=None):
            E_ = Wq - W[t]
            rows.append(dict(layer=args.layer, expert=e, tensor=t,
                             variant=variant, Kb=Kb, Kd=Kd,
                             wrel=rel_rms(E_, W[t]),
                             hprox=h_proxy(E_, W[t], H_orig[t]),
                             yrel=y_rel(E_, W[t], X_ev[t])))
            print(f"  L{args.layer}/E{e}/{t} {variant:<10} "
                  f"wrel={rows[-1]['wrel']:.4f} "
                  f"yrel={rows[-1]['yrel']:.4f}")

        recon = {}
        # fp4 cast comparator
        for t in TENSORS:
            wq = fp4cast(W[t])
            recon[(t, "fp4cast")] = wq
            emit(t, "fp4cast", wq, 4)
        # base cache (3INST, serving convention) + anchors
        base_ks = {t: set(ANCHOR_KS) for t in TENSORS}
        for _tag, bks, dks in GRID:
            for t, K in zip(TENSORS, bks):
                base_ks[t].add(K)
        base = {}
        seed = SEED0 + 1000 * e
        for t in TENSORS:
            for K in sorted(base_ks[t]):
                wq, perr, _pk = Q.quantize_exl3(
                    W[t].clone(), H_data[t], qa_3inst(K, seed + K), True)
                base[(t, K)] = wq
                recon[(t, f"direct-k{K}")] = wq
                emit(t, f"direct-k{K}", wq, K)
        # deltas (MUL1, independent residual)
        for tag, bks, dks in GRID:
            for t, Kb, Kd in zip(TENSORS, bks, dks):
                key = (t, f"b{Kb}+d{Kd}")
                if key not in recon:
                    resid = (W[t] - base[(t, Kb)]).contiguous()
                    dq, perr, _pk = Q.quantize_exl3(
                        resid, H_data[t],
                        qa_base(Kd, seed + 31 * Kb + 7 * Kd), True)
                    recon[key] = base[(t, Kb)] + dq
                    emit(t, f"b{Kb}+d{Kd}", recon[key], Kb, Kd)

        y0 = swiglu_block(xs, W["w1"], W["w3"], W["w2"])

        def emit_block(cfg, keyset, bpw):
            yb = swiglu_block(xs, *(recon[k].float() for k in keyset))
            block_rows.append(dict(layer=args.layer, expert=e, config=cfg,
                                   bpw=bpw,
                                   block_rel=rel_rms(yb - y0, y0)))
            print(f"  block {cfg:<12} rel={block_rows[-1]['block_rel']:.4f}")

        emit_block("fp4cast", [("w1", "fp4cast"), ("w3", "fp4cast"),
                               ("w2", "fp4cast")], 4.25)
        for K in ANCHOR_KS:
            emit_block(f"direct-k{K}",
                       [("w1", f"direct-k{K}"), ("w3", f"direct-k{K}"),
                        ("w2", f"direct-k{K}")], float(K))
        for tag, bks, dks in GRID:
            emit_block(tag, [
                ("w1", f"b{bks[0]}+d{dks[0]}"),
                ("w3", f"b{bks[1]}+d{dks[1]}"),
                ("w2", f"b{bks[2]}+d{dks[2]}")],
                (sum(bks) + sum(dks)) / 3)
        del W, recon, base, H_data, H2_sum, H2_orig, hs
        torch.cuda.empty_cache()

    out = dict(layer=args.layer, layer_transformer=layer_t,
               experts=experts, rows=rows, block=block_rows)
    path = f"{RESULTS}/moonlight_grid_L{args.layer}.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", path)
    print("\n==== block geomean over experts ====")
    for cfg in ("fp4cast", "direct-k4", "b222_d222", "b221_d223",
                "direct-k2"):
        vals = [b["block_rel"] for b in block_rows if b["config"] == cfg]
        if vals:
            print(f"{cfg:<12} block={geomean(vals):.4f} (n={len(vals)})")


if __name__ == "__main__":
    main()
