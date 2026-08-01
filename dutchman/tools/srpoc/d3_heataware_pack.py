"""D3 heat-aware trial pack: joint-lam0 planes for the routed-hot experts.

Builds, for ONE layer, the mixed pack that banks the joint-LDLQ finding
(sr22-joint lam=0: block +4.5% vs direct K4, versus +13.4% for today's
independent construction) exactly where its trade-off is free: experts hot
enough that their delta is permanently resident, so base-solo quality does
not matter. Cold experts keep the independent construction (base-solo
optimal — they serve base-only most of the time).

Heat comes from the real captured activations routed through the layer's
gate (sigmoid scoring + selection bias, group-aware when config.json
declares groups; top-k per row) — the same 25 549 rows the Hessians were
captured from.

For each hot expert this script measures BOTH constructions (independent
and joint-lam0; block metric on 4096 held-out rows) and emits the joint
sections in the UNCHANGED pack-v3 ABI:
  e{E}.{wn}.k2.{trellis|suh|svh}    replacement base plane (joint-encoded)
  e{E}.{wn}.dk2.{trellis|suh|svh}   its delta; shared-domain scale folds
                                    into the sidecar: suh_d = su/s_delta
                                    (the dereg map is linear)
plus a manifest binding the standing base pack SHA, the hot set, per-expert
routing mass and metrics. NOTE the serve caveat recorded in the manifest:
these sections are MUL1-coded while the standing base pack is 3INST —
current dispatch selects the codebook per STREAM, so serving a mixed layer
needs either a whole-layer mul1 base rebuild or per-expert codebook select.

Summary printed at the end: token-weighted block error of the layer in the
realistic residency scenario (hot = combined, cold = base-only), pack-v3
vs heat-aware, plus the eviction-risk number (joint base-solo).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from exl3_import import load_exl3
from sr_poc import (
    SEED0,
    SWIGLU_LIMIT,
    SharedDomain,
    load_ckpt_tensor,
    load_expert_weights,
    qa_base,
    rel_rms,
    swiglu_block,
)
from d4_joint_ldlq import joint_ldlq

DEV = "cuda:0"
RESULTS = os.environ.get("POC_RESULTS", "/poc/results")
BASEPACK = os.environ.get("BASEPACK", "/basepack")
X_EVAL_ROWS = 4096


def sha256_file(path: str, chunk=1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def expert_freqs(layer: int, x_all: torch.Tensor) -> torch.Tensor:
    """Empirical routed mass per expert from the captured activations."""
    gw = load_ckpt_tensor(f"layers.{layer}.ffn.gate.weight").float().to(DEV)
    gb = load_ckpt_tensor(f"layers.{layer}.ffn.gate.bias").float().to(DEV)
    with open("/model/config.json") as f:
        cfg = json.load(f)
    topk = int(cfg.get("moe_topk") or cfg.get("num_experts_per_tok") or 6)
    n_group = int(cfg.get("n_group") or cfg.get("n_groups") or 1)
    topk_group = int(cfg.get("topk_group") or cfg.get("topk_groups") or n_group)
    n_exp = gw.shape[0]
    counts = torch.zeros(n_exp, dtype=torch.long, device=DEV)
    for i in range(0, x_all.shape[0], 8192):
        xb = x_all[i:i + 8192]
        scores = torch.sigmoid(xb @ gw.T)
        sel = scores + gb                      # selection scores (DSv3 style)
        if n_group > 1:
            gsz = n_exp // n_group
            gsel = sel.view(-1, n_group, gsz)
            gscore = gsel.topk(min(2, gsz), dim=2).values.sum(dim=2)
            keep = torch.zeros_like(gscore, dtype=torch.bool)
            keep.scatter_(1, gscore.topk(topk_group, dim=1).indices, True)
            sel = torch.where(keep.unsqueeze(2), gsel,
                              torch.full_like(gsel, float("-inf"))) \
                .view(-1, n_exp)
        top = sel.topk(topk, dim=1).indices
        counts += torch.bincount(top.flatten(), minlength=n_exp)
    f = counts.float() / counts.sum().clamp_min(1)
    print(f"router: topk={topk} n_group={n_group} topk_group={topk_group} "
          f"experts={n_exp}; top-8 mass={f.sort(descending=True).values[:8].sum():.3f}",
          flush=True)
    return f.cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=21)
    ap.add_argument("--coverage", type=float, default=0.95)
    ap.add_argument("--max-hot", type=int, default=96)
    ap.add_argument("--cold-sample", type=int, default=8)
    ap.add_argument("--lam", type=float, default=0.0)
    args = ap.parse_args()
    L = args.layer

    torch.set_grad_enabled(False)
    Q, _ext = load_exl3()
    os.makedirs(RESULTS, exist_ok=True)
    out_dir = os.path.join(RESULTS, "heat-pack")
    os.makedirs(out_dir, exist_ok=True)

    cap = torch.load(f"/capture/H_layer{L:02d}.pt", map_location="cpu",
                     weights_only=False)
    x_all = torch.load(f"/capture/x_layer{L:02d}.pt", map_location="cpu",
                       weights_only=False).to(DEV).float()
    xs = x_all[:X_EVAL_ROWS]

    freqs = expert_freqs(L, x_all)
    order = torch.argsort(freqs, descending=True)
    cum = torch.cumsum(freqs[order], 0)
    n_hot = min(int((cum < args.coverage).sum().item()) + 1, args.max_hot)
    hot = order[:n_hot].tolist()
    hot_mass = freqs[order[:n_hot]].sum().item()
    cold = order[n_hot:].tolist()
    cold_sample = cold[:: max(1, len(cold) // args.cold_sample)][:args.cold_sample]
    print(f"hot set: {n_hot} experts = {hot_mass:.4f} of routed mass "
          f"(coverage target {args.coverage}); cold sample {cold_sample}",
          flush=True)

    base_file = f"{BASEPACK}/exl3-l{L:02d}.safetensors"
    base_sha = sha256_file(base_file) if os.path.exists(base_file) else None

    out_tensors: dict[str, torch.Tensor] = {}
    per_expert: dict[str, dict] = {}
    t_start = time.time()

    def quantize_expert(E: int, emit: bool):
        Wt = load_expert_weights(L, E)
        h = []
        for i in range(0, x_all.shape[0], 8192):
            xb = x_all[i:i + 8192]
            g = torch.clamp(xb @ Wt["w1"], max=SWIGLU_LIMIT)
            u = torch.clamp(xb @ Wt["w3"], min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
            h.append(F.silu(g) * u)
        h = torch.cat(h)
        H2_sum = h.T @ h
        n_h = h.shape[0]
        del h
        rec: dict = {}
        seed = SEED0 + 10000 * E
        for wn in ("w1", "w3", "w2"):
            W = Wt[wn]
            Hd = {"H": cap["H"].clone().to(DEV), "count": cap["count"],
                  "finalized": False} if wn != "w2" else \
                 {"H": H2_sum.clone(), "count": n_h, "finalized": False}
            # independent arm (pack-v3 construction, metrics only)
            sd = SharedDomain(Q, W, Hd, 2, seed + 102)
            wq_b, _ = sd.ldlq(sd.W_reg, 2)
            base_orig = sd.dereg(wq_b)
            resid_std = (sd.W_reg - wq_b).square().mean().sqrt().item()
            wq_d, _p, _k = Q.quantize_exl3(
                (W - base_orig).contiguous(), Hd,
                qa_base(2, seed + 300), True)
            rec[(wn, "indep_base")] = base_orig.half()
            rec[(wn, "indep_comb")] = (base_orig + wq_d).half()
            del wq_b, wq_d, base_orig, sd
            # joint arm
            sd = SharedDomain(Q, W, Hd, 2, seed + 102)
            s_delta = Q.codebook_scale / max(resid_std, 1e-12)
            bq, cq, enc_b, enc_d = joint_ldlq(Q, sd, 2, 2, s_delta,
                                              lam=args.lam, collect=True)
            rec[(wn, "joint_base")] = sd.dereg(bq).half()
            rec[(wn, "joint_comb")] = sd.dereg(cq).half()
            if emit:
                qa2 = dict(sd.qa); qa2["K"] = 2
                suh = sd.su_f.flatten().half().cpu()
                svh = sd.sv_f.flatten().half().cpu()
                out_tensors[f"e{E}.{wn}.k2.trellis"] = \
                    Q.pack_trellis(enc_b, qa2).cpu()
                out_tensors[f"e{E}.{wn}.k2.suh"] = suh
                out_tensors[f"e{E}.{wn}.k2.svh"] = svh
                out_tensors[f"e{E}.{wn}.dk2.trellis"] = \
                    Q.pack_trellis(enc_d, qa2).cpu()
                out_tensors[f"e{E}.{wn}.dk2.suh"] = \
                    (sd.su_f.flatten() / s_delta).half().cpu()
                # own storage: safetensors rejects shared tensors across keys
                out_tensors[f"e{E}.{wn}.dk2.svh"] = svh.clone()
            del bq, cq, enc_b, enc_d, sd, Hd
        # block metrics
        y0 = swiglu_block(xs, Wt["w1"], Wt["w3"], Wt["w2"])
        met = {}
        for cfgn in ("indep_base", "indep_comb", "joint_base", "joint_comb"):
            yb = swiglu_block(xs, rec[("w1", cfgn)].float(),
                              rec[("w3", cfgn)].float(),
                              rec[("w2", cfgn)].float())
            met[cfgn] = round(rel_rms(yb - y0, y0), 5)
        per_expert[str(E)] = dict(freq=round(freqs[E].item(), 6), **met)
        del Wt, rec, H2_sum
        torch.cuda.empty_cache()
        return met

    for i, E in enumerate(hot):
        met = quantize_expert(E, emit=True)
        print(f"[hot {i+1}/{n_hot}] E{E} f={freqs[E]:.4f} "
              f"indep={met['indep_comb']:.4f} joint={met['joint_comb']:.4f} "
              f"jbase={met['joint_base']:.4f} "
              f"elapsed={time.time()-t_start:.0f}s", flush=True)
    for i, E in enumerate(cold_sample):
        met = quantize_expert(E, emit=False)
        print(f"[cold {i+1}/{len(cold_sample)}] E{E} f={freqs[E]:.5f} "
              f"indep={met['indep_comb']:.4f} ibase={met['indep_base']:.4f}",
              flush=True)

    # metrics first (a pack-save failure must not cost the measurements)
    with open(os.path.join(out_dir, f"d3_heat_L{L:02d}_metrics.json"),
              "w") as f:
        json.dump(dict(layer=L, lam=args.lam, hot=hot,
                       hot_mass=round(hot_mass, 5),
                       cold_sample=cold_sample, per_expert=per_expert), f,
                  indent=1)

    # emit pack + manifest
    out_st = os.path.join(out_dir, f"exl3-heat-l{L:02d}.safetensors")
    save_file(out_tensors, out_st)
    manifest = dict(
        layer=L, lam=args.lam, hot=hot, hot_mass=round(hot_mass, 5),
        coverage_target=args.coverage,
        base_pack=os.path.basename(base_file), base_pack_sha256=base_sha,
        construction="joint-feedback two-stage LDLQ (sr22-joint), "
                     "hot experts only; cold stay on the standing "
                     "independent pack-v3 build",
        base_codebook="mul1", delta_codebook="mul1",
        serve_caveat="standing base pack is 3INST; mixed-layer serving "
                     "needs whole-layer mul1 base rebuild or per-expert "
                     "codebook select in dispatch",
        per_expert=per_expert,
        file_sha256=None, built_s=round(time.time() - t_start, 1))
    manifest["file_sha256"] = sha256_file(out_st)
    with open(os.path.join(out_dir, f"exl3-heat-l{L:02d}.manifest.json"),
              "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"pack: {os.path.getsize(out_st)/2**20:.0f} MiB -> {out_st}",
          flush=True)

    # token-weighted scenario summary (hot = combined resident, cold = base)
    hot_f = sum(per_expert[str(E)]["freq"] for E in hot)
    w_indep = sum(per_expert[str(E)]["freq"] * per_expert[str(E)]["indep_comb"]
                  for E in hot) / hot_f
    w_joint = sum(per_expert[str(E)]["freq"] * per_expert[str(E)]["joint_comb"]
                  for E in hot) / hot_f
    jb = [per_expert[str(E)]["joint_base"] for E in hot]
    cold_base = [per_expert[str(E)]["indep_base"] for E in cold_sample]
    print("\n==== token-weighted (hot mass) ====")
    print(f"hot experts {n_hot} = {hot_mass:.3f} mass")
    print(f"indep_comb weighted = {w_indep:.4f}")
    print(f"joint_comb weighted = {w_joint:.4f}  "
          f"(gain {100*(w_indep-w_joint)/w_indep:+.1f}%)")
    print(f"joint_base solo (eviction risk): mean={sum(jb)/len(jb):.4f} "
          f"max={max(jb):.4f}")
    print(f"cold sample indep_base mean = {sum(cold_base)/len(cold_base):.4f}")


if __name__ == "__main__":
    main()
