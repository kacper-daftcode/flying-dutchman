"""Faza-3 item 6 step-0 ([P] 2026-08-03): FloE-style parameter-free
routing lookahead, measured OFFLINE from the capture.

Predictor: layer l+1's routed set predicted from layer l's MoE input
(the FloE trick: current hidden x the NEXT layer's router — no learned
parts). Truth: the same router applied to the real h_{l+1}. Captures
are row-aligned across layers (same tokens), so recall is exact.

Selection mirrors the 0731 gate: top-k of (W_{l+1} h + bias); the
sqrtsoftplus score transform is monotone, so set selection from raw
logits+bias is identical. Metrics per layer pair: recall@k (pred top-k
vs true top-k) and prefetch-recall (true top-k inside pred top-{2k,4k,
8k}) — the numbers that decide whether background Δ-prefetch from the
lookahead is worth building (HOBBIT warning: decay with depth).

Run (container: /model = checkpoint, /capture = captures):
    python3 lookahead_study.py --out /poc/results/lookahead_0731.json
"""
from __future__ import annotations

import argparse
import json

import torch

DEV = "cuda:0"


def load_router(idx, layer: int):
    from safetensors import safe_open
    wm = idx["weight_map"]
    out = {}
    for part in ("weight", "bias"):
        key = f"layers.{layer}.ffn.gate.{part}"
        if key not in wm:
            # 0731 layers 0-2 are hash-MoE ([Q] discovery): learned gate
            # bias absent; selection there is token-hash-driven, so the
            # hidden-state lookahead is expected to degrade — measured,
            # not skipped.
            out[part] = None
            continue
        with safe_open(f"/model/{wm[key]}", framework="pt",
                       device="cpu") as f:
            out[part] = f.get_tensor(key).float().to(DEV)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topk", type=int, default=6)
    ap.add_argument("--rows", type=int, default=16384)
    ap.add_argument("--out", default="/poc/results/lookahead_0731.json")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    idx = json.load(open("/model/model.safetensors.index.json"))
    n_layers = 43
    k = args.topk
    cands = (k, 2 * k, 4 * k, 8 * k)

    res = []
    x_next = None
    for l in range(n_layers - 1):
        x_cur = (x_next if x_next is not None else
                 torch.load(f"/capture/x_layer{l:02d}.pt",
                            map_location="cpu",
                            weights_only=False)[:args.rows].to(DEV).float())
        x_next = torch.load(f"/capture/x_layer{l + 1:02d}.pt",
                            map_location="cpu",
                            weights_only=False)[:args.rows].to(DEV).float()
        r = load_router(idx, l + 1)
        b = r["bias"] if r["bias"] is not None else 0.0
        z_pred = x_cur @ r["weight"].T + b
        z_true = x_next @ r["weight"].T + b
        true_k = z_true.topk(k, dim=-1).indices              # [N, k]
        row = dict(layer_pair=f"{l}->{l+1}")
        for c in cands:
            pred_c = z_pred.topk(c, dim=-1).indices          # [N, c]
            # recall: fraction of true top-k found in pred top-c
            hit = (true_k.unsqueeze(-1) == pred_c.unsqueeze(1)).any(-1)
            row[f"recall@{c}"] = round(float(hit.float().mean()), 4)
        res.append(row)
        print(row, flush=True)

    agg = {f"recall@{c}": round(
        sum(r[f"recall@{c}"] for r in res) / len(res), 4) for c in cands}
    print("MEAN over layer pairs:", agg)
    with open(args.out, "w") as f:
        json.dump(dict(topk=k, rows=args.rows, pairs=res, mean=agg), f,
                  indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
