"""D1 step-0 probe: characterize the pass-2 SOURCE of the 2-pass EXL3 format.

For each (layer, expert, tensor, Kb) this measures the residual
R = W_reg - LDLQ(W_reg @ Kb) in the regularized (trellis) domain — the exact
input the Δ pass quantizes — and answers the questions that gate programme
items D1 (residual-shaped codebook), D4 (nested/embedded code) and D5
(low-rank tier-0.5):

  shape    moments (std / skew / excess kurtosis), 201-bin histogram, and
           Jensen-Shannon distance of the empirical marginal vs best-fit
           Gaussian / Laplace / uniform — is the Gaussian codebook the wrong
           shape, and which analytic family is closest?
  scale    s0 = codebook_scale / rms(R): the normalization quant_delta would
           apply (context for codebook retuning).
  cond     std(R) binned by |base codeword| deciles — if the ratio
           max/min bin-std is large, a nested code must modulate its fine
           term by the base value (conditional scale); if ~1, iid Δ suffices.
  memory   lag-1/2/4 autocorrelation of R along k — does the trellis leave
           exploitable sequence memory for the Δ-pass Viterbi?
  lowrank  singular-value energy of R (regularized domain) and of the
           original-domain error E = dereg(base) - W at ranks
           {8,16,32,64,128,256} — the D5 kill-or-fund number.
  channels per-out/in-channel energy concentration of E (top 1% / 5% share)
           — plan item 15, sparse/structured-Δ feasibility.

Ground truth, capture inputs and the quantizer driver mirror sr_poc.py
(same container contract: /model, /capture, /poc; results to $POC_RESULTS).
Runs the exllamav3 quantizer of the tree mounted at $EXL3_REPO — with the
Flying Dutchman fork mounted, that is the v1.3.0 conversion path.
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
    rel_rms,
)

DEV = "cuda:0"
RESULTS = os.environ.get("POC_RESULTS", "/poc/results")
HIST_BINS = 201
HIST_SIGMAS = 5.0
RANKS = (8, 16, 32, 64, 128, 256)


# ----------------------------------------------------------------------------
# shape statistics

def _hist(x: torch.Tensor, lo: float, hi: float, bins: int) -> torch.Tensor:
    h = torch.histc(x, bins=bins, min=lo, max=hi)
    return h / h.sum().clamp_min(1)


def _js(p: torch.Tensor, q: torch.Tensor) -> float:
    eps = 1e-12
    p = p + eps
    q = q + eps
    p = p / p.sum()
    q = q / q.sum()
    m = (p + q) / 2
    kl = lambda a, b: (a * (a / b).log()).sum()
    return math.sqrt(max(((kl(p, m) + kl(q, m)) / 2).item(), 0.0))


def _ref_hists(std: float, lo: float, hi: float, bins: int, dev) -> dict:
    """Analytic reference densities integrated per bin, matched by std."""
    edges = torch.linspace(lo, hi, bins + 1, device=dev, dtype=torch.float64)

    def gauss_cdf(x):
        return 0.5 * (1 + torch.erf(x / (std * math.sqrt(2))))

    def laplace_cdf(x):
        b = std / math.sqrt(2)
        return torch.where(x < 0, 0.5 * (x / b).exp(),
                           1 - 0.5 * (-x / b).exp())

    def uniform_cdf(x):
        a = std * math.sqrt(3)
        return ((x + a) / (2 * a)).clamp(0, 1)

    out = {}
    for name, cdf in (("gauss", gauss_cdf), ("laplace", laplace_cdf),
                      ("uniform", uniform_cdf)):
        c = cdf(edges)
        out[name] = (c[1:] - c[:-1]).float()
    return out


def shape_stats(R: torch.Tensor) -> dict:
    x = R.flatten().float()
    std = x.std().item()
    mean = x.mean().item()
    z = (x - mean) / max(std, 1e-12)
    skew = (z**3).mean().item()
    ex_kurt = (z**4).mean().item() - 3.0
    lo, hi = -HIST_SIGMAS * std, HIST_SIGMAS * std
    h = _hist(x, lo, hi, HIST_BINS)
    refs = _ref_hists(std, lo, hi, HIST_BINS, x.device)
    js = {f"js_{k}": round(_js(h, v.to(h.device)), 5) for k, v in refs.items()}
    return dict(
        std=std, mean=mean, skew=round(skew, 4), ex_kurt=round(ex_kurt, 4),
        hist_lo=lo, hist_hi=hi, hist=[round(v, 7) for v in h.tolist()],
        **js,
    )


def conditional_stats(R: torch.Tensor, base_q: torch.Tensor) -> dict:
    """std(R) within deciles of |base codeword|."""
    a = base_q.flatten().abs()
    r = R.flatten()
    qs = torch.quantile(
        a[:: max(1, a.numel() // 1_000_000)].float(),
        torch.linspace(0, 1, 11, device=a.device))
    stds = []
    for i in range(10):
        m = (a >= qs[i]) & (a <= qs[i + 1] if i == 9 else a < qs[i + 1])
        stds.append(r[m].std().item() if m.any() else float("nan"))
    finite = [s for s in stds if math.isfinite(s)]
    return dict(
        decile_stds=[round(s, 6) for s in stds],
        cond_ratio=round(max(finite) / max(min(finite), 1e-12), 3),
    )


def memory_stats(R: torch.Tensor) -> dict:
    out = {}
    for lag in (1, 2, 4):
        a = R[:-lag, :].flatten().float()
        b = R[lag:, :].flatten().float()
        a = a - a.mean()
        b = b - b.mean()
        out[f"acorr_k{lag}"] = round(
            ((a * b).mean() / (a.std() * b.std()).clamp_min(1e-12)).item(), 5)
    return out


def lowrank_stats(M: torch.Tensor) -> dict:
    sv = torch.linalg.svdvals(M.float())
    e = sv.square()
    tot = e.sum()
    cum = e.cumsum(0) / tot.clamp_min(1e-30)
    return {f"r{r}": round(cum[min(r, cum.numel()) - 1].item(), 5)
            for r in RANKS}


def channel_stats(E: torch.Tensor) -> dict:
    out = {}
    for name, dim in (("out", 0), ("in", 1)):
        en = E.square().sum(dim=dim)          # energy per channel
        en, _ = en.sort(descending=True)
        tot = en.sum().clamp_min(1e-30)
        n = en.numel()
        out[f"{name}_top1pct"] = round((en[: max(1, n // 100)].sum() / tot).item(), 5)
        out[f"{name}_top5pct"] = round((en[: max(1, n // 20)].sum() / tot).item(), 5)
    return out


# ----------------------------------------------------------------------------

def probe_tensor(Q, name: str, W: torch.Tensor, H_data: dict, seed: int,
                 layer: int, expert: int, rungs: list[int]) -> list[dict]:
    rows = []
    for Kb in rungs:
        t0 = time.time()
        sd = SharedDomain(Q, W, H_data, Kb, seed + 100 + Kb)
        wq_b, _ = sd.ldlq(sd.W_reg, Kb)
        R = (sd.W_reg - wq_b).contiguous()
        E_orig = sd.dereg(wq_b) - W

        row = dict(
            layer=layer, expert=expert, tensor=name, Kb=Kb,
            k=W.shape[0], n=W.shape[1],
            base_wrel=rel_rms(E_orig, W),
            s0_delta_scale=round(
                (Q.codebook_scale / R.square().mean().sqrt().clamp_min(1e-12))
                .item(), 5),
            shape=shape_stats(R),
            cond=conditional_stats(R, wq_b),
            memory=memory_stats(R),
            lowrank_reg=lowrank_stats(R),
            lowrank_orig=lowrank_stats(E_orig),
            channels_orig=channel_stats(E_orig),
            t_s=round(time.time() - t0, 1),
        )
        rows.append(row)
        s = row["shape"]
        print(f"  L{layer}/E{expert}/{name} K{Kb}: base_wrel={row['base_wrel']:.4f} "
              f"kurt={s['ex_kurt']:+.3f} jsG={s['js_gauss']:.4f} "
              f"jsU={s['js_uniform']:.4f} jsL={s['js_laplace']:.4f} "
              f"cond={row['cond']['cond_ratio']:.2f} "
              f"ac1={row['memory']['acorr_k1']:+.4f} "
              f"LR128(reg)={row['lowrank_reg']['r128']:.3f} "
              f"LR128(orig)={row['lowrank_orig']['r128']:.3f} "
              f"[{row['t_s']}s]",
              flush=True)
        del sd, wq_b, R, E_orig
        torch.cuda.empty_cache()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=21)
    ap.add_argument("--experts", type=str, default="0,37,128")
    ap.add_argument("--rungs", type=str, default="1,2,3")
    args = ap.parse_args()
    layer = args.layer
    experts = [int(e) for e in args.experts.split(",")]
    rungs = [int(r) for r in args.rungs.split(",")]

    torch.set_grad_enabled(False)
    Q, _ext = load_exl3()
    os.makedirs(RESULTS, exist_ok=True)

    cap = torch.load(f"/capture/H_layer{layer:02d}.pt", map_location="cpu",
                     weights_only=False)
    H13_sum, count = cap["H"], cap["count"]
    x_all = torch.load(f"/capture/x_layer{layer:02d}.pt", map_location="cpu",
                       weights_only=False).to(DEV).float()
    print(f"layer {layer}: H count={count}, x={tuple(x_all.shape)}", flush=True)

    rows: list[dict] = []
    for expert in experts:
        print(f"== expert {expert}", flush=True)
        Wt = load_expert_weights(layer, expert)
        w1, w2, w3 = Wt["w1"], Wt["w2"], Wt["w3"]

        # w2 Hessian from exact intermediate activations (sr_poc convention)
        h_all = []
        for i in range(0, x_all.shape[0], 8192):
            xb = x_all[i:i + 8192]
            g = torch.clamp(xb @ w1, max=SWIGLU_LIMIT)
            u = torch.clamp(xb @ w3, min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
            h_all.append(F.silu(g) * u)
        h_all = torch.cat(h_all)
        H2_sum = h_all.T @ h_all
        n_h = h_all.shape[0]
        del h_all

        H13_data = {"H": H13_sum.clone().to(DEV), "count": count,
                    "finalized": False}
        H2_data = {"H": H2_sum, "count": n_h, "finalized": False}

        seed = SEED0 + 10000 * expert
        rows += probe_tensor(Q, "w1", w1, H13_data, seed + 1, layer, expert, rungs)
        rows += probe_tensor(Q, "w3", w3, H13_data, seed + 2, layer, expert, rungs)
        rows += probe_tensor(Q, "w2", w2, H2_data, seed + 3, layer, expert, rungs)
        del Wt, w1, w2, w3, H2_sum, H13_data, H2_data
        torch.cuda.empty_cache()

    out = dict(layer=layer, experts=experts, rungs=rungs, rows=rows)
    path = f"{RESULTS}/d1_residual_stats_L{layer}.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", path, flush=True)

    # verdict-oriented aggregate (geomean over tensors/experts per rung)
    def geo(vals):
        vals = [max(v, 1e-12) for v in vals]
        return math.exp(sum(map(math.log, vals)) / len(vals))

    print("\n==== aggregate per rung (geomean) ====")
    for Kb in rungs:
        rs = [r for r in rows if r["Kb"] == Kb]
        print(f"K{Kb}: jsG={geo([r['shape']['js_gauss'] for r in rs]):.4f} "
              f"jsU={geo([r['shape']['js_uniform'] for r in rs]):.4f} "
              f"jsL={geo([r['shape']['js_laplace'] for r in rs]):.4f} "
              f"kurt(med)={sorted(r['shape']['ex_kurt'] for r in rs)[len(rs)//2]:+.3f} "
              f"cond={geo([r['cond']['cond_ratio'] for r in rs]):.2f} "
              f"ac1(med)={sorted(r['memory']['acorr_k1'] for r in rs)[len(rs)//2]:+.4f} "
              f"LR128reg={geo([r['lowrank_reg']['r128'] for r in rs]):.3f} "
              f"LR128orig={geo([r['lowrank_orig']['r128'] for r in rs]):.3f} "
              f"top1%out={geo([r['channels_orig']['out_top1pct'] for r in rs]):.3f}")


if __name__ == "__main__":
    main()
