"""REAP-style expert importance vs routing frequency (read-in 2026-08-01).

REAP (Cerebras, arXiv:2510.13999) scores expert j by its mean realized
contribution when it actually fires: S_j = mean_{x in X_j} g_j(x)*||f_j(x)||_2
(gate weight times expert-output norm). The paper's evidence: pure routing
FREQUENCY mis-ranks the importance tail badly (50% pruning by frequency
collapses SWE-bench to 0.000 on Kimi-K2/Qwen3-480B; REAP stays ~baseline).

Our use is allocation, not pruning: the heat-aware pack picks which experts
get the joint construction, the delta pool picks who is promotable, and the
planned "pack diet" picks who can live off-pack. For CACHE residency the
right signal stays frequency (miss cost = latency); for QUALITY allocation
the right signal is contribution mass — reap_sum ~ freq * mean contribution.

This probe computes, per layer, per expert: routing frequency, REAP-mean,
REAP-sum (all from the captured activations + FP4-exact expert weights),
and the OVERLAP of top-k sets (frequency vs reap_sum) at hot-set sizes —
the cheap go/no-go from the read-in: divergence >10-15% justifies
rebuilding hot-sets on reap_sum.

Container contract as sr_poc (/model, /capture); results -> $POC_RESULTS.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

from exl3_import import load_exl3  # noqa: F401  (keeps import pattern uniform)
from sr_poc import SWIGLU_LIMIT, load_ckpt_tensor, load_expert_weights

DEV = "cuda:0"
RESULTS = os.environ.get("POC_RESULTS", "/poc/results")
MAX_ROWS_PER_EXPERT = 4096
HOT_SIZES = (48, 96, 128)


def router_topk(layer: int, x_all: torch.Tensor):
    gw = load_ckpt_tensor(f"layers.{layer}.ffn.gate.weight").float().to(DEV)
    try:
        gb = load_ckpt_tensor(f"layers.{layer}.ffn.gate.bias").float().to(DEV)
    except KeyError:
        gb = torch.zeros(gw.shape[0], device=DEV)
    with open("/model/config.json") as f:
        cfg = json.load(f)
    topk = int(cfg.get("moe_topk") or cfg.get("num_experts_per_tok") or 6)
    n_group = int(cfg.get("n_group") or cfg.get("n_groups") or 1)
    topk_group = int(cfg.get("topk_group") or cfg.get("topk_groups") or n_group)
    n_exp = gw.shape[0]
    scores = torch.sigmoid(x_all @ gw.T)
    sel = scores + gb
    if n_group > 1:
        gsz = n_exp // n_group
        gsel = sel.view(-1, n_group, gsz)
        gscore = gsel.topk(min(2, gsz), dim=2).values.sum(dim=2)
        keep = torch.zeros_like(gscore, dtype=torch.bool)
        keep.scatter_(1, gscore.topk(topk_group, dim=1).indices, True)
        sel = torch.where(keep.unsqueeze(2), gsel,
                          torch.full_like(gsel, float("-inf"))).view(-1, n_exp)
    top_idx = sel.topk(topk, dim=1).indices                      # (rows, k)
    g_raw = scores.gather(1, top_idx)                            # sigmoid
    g = g_raw / g_raw.sum(dim=1, keepdim=True).clamp_min(1e-12)  # normalized
    return top_idx, g, n_exp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=str, default="21")
    args = ap.parse_args()
    if "-" in args.layers:
        a, b = args.layers.split("-")
        layers = list(range(int(a), int(b) + 1))
    else:
        layers = [int(x) for x in args.layers.split(",")]

    torch.set_grad_enabled(False)
    os.makedirs(RESULTS, exist_ok=True)

    for L in layers:
        t0 = time.time()
        x_all = torch.load(f"/capture/x_layer{L:02d}.pt", map_location="cpu",
                           weights_only=False).to(DEV).float()
        top_idx, g, n_exp = router_topk(L, x_all)
        rows_total = top_idx.shape[0]
        freq = torch.bincount(top_idx.flatten(), minlength=n_exp).float() \
            / (rows_total * top_idx.shape[1])

        reap_mean = torch.zeros(n_exp)
        reap_sum = torch.zeros(n_exp)
        for E in range(n_exp):
            mask = (top_idx == E)
            rows = mask.any(dim=1).nonzero(as_tuple=True)[0]
            if rows.numel() == 0:
                continue
            g_e = g[rows][mask[rows]]                    # (n_rows,)
            if rows.numel() > MAX_ROWS_PER_EXPERT:
                pick = torch.randperm(
                    rows.numel(), device=rows.device)[:MAX_ROWS_PER_EXPERT]
                sub_rows, sub_g = rows[pick], g_e[pick]
            else:
                sub_rows, sub_g = rows, g_e
            Wt = load_expert_weights(L, E)
            xb = x_all[sub_rows]
            gg = torch.clamp(xb @ Wt["w1"], max=SWIGLU_LIMIT)
            uu = torch.clamp(xb @ Wt["w3"], min=-SWIGLU_LIMIT,
                             max=SWIGLU_LIMIT)
            y = (F.silu(gg) * uu) @ Wt["w2"]
            contrib = sub_g * y.norm(dim=1)              # g * ||f||
            m = contrib.mean().item()
            reap_mean[E] = m
            # sum over ALL firings, estimated from the sample mean
            reap_sum[E] = m * rows.numel() / rows_total
            del Wt, xb, gg, uu, y
            if E % 32 == 0:
                torch.cuda.empty_cache()
                print(f"L{L} E{E}/{n_exp} elapsed={time.time()-t0:.0f}s",
                      flush=True)

        overlaps = {}
        of = torch.argsort(freq, descending=True)
        orsum = torch.argsort(reap_sum, descending=True)
        for k in HOT_SIZES:
            a = set(of[:k].tolist())
            b = set(orsum[:k].tolist())
            overlaps[str(k)] = round(len(a & b) / k, 4)
        out = dict(layer=L, rows=rows_total,
                   freq=[round(v, 6) for v in freq.tolist()],
                   reap_mean=[round(v, 5) for v in reap_mean.tolist()],
                   reap_sum=[round(v, 6) for v in reap_sum.tolist()],
                   overlap_freq_vs_reapsum=overlaps)
        path = f"{RESULTS}/reap_score_L{L:02d}.json"
        with open(path, "w") as f:
            json.dump(out, f)
        print(f"L{L}: overlap(freq vs reap_sum) "
              + " ".join(f"top{k}={v}" for k, v in overlaps.items())
              + f"  [{time.time()-t0:.0f}s] -> {path}", flush=True)


if __name__ == "__main__":
    main()
