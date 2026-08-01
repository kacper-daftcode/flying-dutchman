"""D3 heat-aware pack builder: joint-lam0 planes for the routed-hot experts.

Banks the joint-LDLQ finding (sr22-joint lam=0: block +4.5% vs direct K4 vs
+13.4% for the independent construction; measured L21 token-weighted gain
+10.3% on the hot mass) exactly where its trade-off is free: experts hot
enough that their delta is permanently resident (pin them — joint base-solo
is ~0.38, worse than a cold indep base).

Heat comes from the real captured activations routed through the layer's
gate (sigmoid scoring + selection bias, group-aware when config.json
declares groups). Emission is the UNCHANGED pack-v3 ABI:
  e{E}.{wn}.k2.{trellis|suh|svh}    replacement base plane (joint-encoded,
                                    **3INST** — same codebook as the standing
                                    base pack, so mixed layers serve today)
  e{E}.{wn}.dk2.{trellis|suh|svh}   its delta (**MUL1**, like the standing
                                    delta packs); the shared-domain scale
                                    folds into the sidecar (suh_d = su/s —
                                    the dereg map is linear)
Overlay policy (manifest): hot experts read BOTH sections from this pack
(their standing base AND standing delta sections are superseded together —
the old delta was built against the old base dequant); cold experts stay
fully on the standing packs.

This is the PRODUCTION builder: joint only (the base pass runs just to set
s_delta), block validation on every Nth hot expert, multi-layer with resume
by manifest. The dual-measurement TRIAL variant (indep vs joint per expert,
the L21 result above) lives in git history (fork commit 92f6778).
"""
from __future__ import annotations

import argparse
import hashlib
import json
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
OUT_DIR = os.environ.get("HEATPACK_OUT",
                         os.path.join(RESULTS, "heat-pack"))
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
    gw = load_ckpt_tensor(f"layers.{layer}.ffn.gate.weight").float().to(DEV)
    try:
        gb = load_ckpt_tensor(f"layers.{layer}.ffn.gate.bias").float().to(DEV)
    except KeyError:
        # DS4-Flash: layers 0-2 route without the selection-bias correction
        gb = torch.zeros(gw.shape[0], device=DEV)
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
        sel = scores + gb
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
    return (counts.float() / counts.sum().clamp_min(1)).cpu()


def build_layer(Q, L: int, args) -> None:
    man_path = os.path.join(OUT_DIR, f"exl3-heat-l{L:02d}.manifest.json")
    if os.path.exists(man_path) and not args.force:
        print(f"L{L}: manifest exists, skip (resume)", flush=True)
        return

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
    print(f"L{L}: hot {n_hot} experts = {hot_mass:.4f} mass", flush=True)

    base_file = f"{BASEPACK}/exl3-l{L:02d}.safetensors"
    base_sha = sha256_file(base_file) if os.path.exists(base_file) else None

    out_tensors: dict[str, torch.Tensor] = {}
    per_expert: dict[str, dict] = {}
    t0 = time.time()

    for i, E in enumerate(hot):
        Wt = load_expert_weights(L, E)
        h = []
        for j in range(0, x_all.shape[0], 8192):
            xb = x_all[j:j + 8192]
            g = torch.clamp(xb @ Wt["w1"], max=SWIGLU_LIMIT)
            u = torch.clamp(xb @ Wt["w3"], min=-SWIGLU_LIMIT,
                            max=SWIGLU_LIMIT)
            h.append(F.silu(g) * u)
        h = torch.cat(h)
        H2_sum = h.T @ h
        n_h = h.shape[0]
        del h
        validate = (i % args.validate_every == 0)
        rec: dict = {}
        seed = SEED0 + 10000 * E
        for wn in ("w1", "w3", "w2"):
            W = Wt[wn]
            Hd = {"H": cap["H"].clone().to(DEV), "count": cap["count"],
                  "finalized": False} if wn != "w2" else \
                 {"H": H2_sum.clone(), "count": n_h, "finalized": False}
            # 3INST-consistent qa: the base stream encodes 3INST, so the
            # regularization g_scale must be searched with the same code
            qa3 = qa_base(2, seed + 102)
            qa3.pop("mul1", None)
            sd = SharedDomain(Q, W, Hd, 2, seed + 102, qa=qa3)
            wq_b, _ = sd.ldlq(sd.W_reg, 2)
            resid_std = (sd.W_reg - wq_b).square().mean().sqrt().item()
            del wq_b
            s_delta = Q.codebook_scale / max(resid_std, 1e-12)
            bq, cq, enc_b, enc_d = joint_ldlq(
                Q, sd, 2, 2, s_delta, lam=args.lam, collect=True,
                base_cb="3inst", delta_cb="mul1")
            if validate:
                rec[wn] = sd.dereg(cq).half()
            qa_b = dict(sd.qa); qa_b["K"] = 2
            suh = sd.su_f.flatten().half().cpu()
            svh = sd.sv_f.flatten().half().cpu()
            out_tensors[f"e{E}.{wn}.k2.trellis"] = \
                Q.pack_trellis(enc_b, qa_b).cpu()
            out_tensors[f"e{E}.{wn}.k2.suh"] = suh
            out_tensors[f"e{E}.{wn}.k2.svh"] = svh
            out_tensors[f"e{E}.{wn}.dk2.trellis"] = \
                Q.pack_trellis(enc_d, qa_b).cpu()
            out_tensors[f"e{E}.{wn}.dk2.suh"] = \
                (sd.su_f.flatten() / s_delta).half().cpu()
            out_tensors[f"e{E}.{wn}.dk2.svh"] = svh.clone()
            del bq, cq, enc_b, enc_d, sd, Hd
        per_expert[str(E)] = dict(freq=round(freqs[E].item(), 6))
        if validate:
            y0 = swiglu_block(xs, Wt["w1"], Wt["w3"], Wt["w2"])
            yb = swiglu_block(xs, rec["w1"].float(), rec["w3"].float(),
                              rec["w2"].float())
            b = round(rel_rms(yb - y0, y0), 5)
            per_expert[str(E)]["joint_comb"] = b
            print(f"L{L} [{i+1}/{n_hot}] E{E} f={freqs[E]:.4f} "
                  f"joint={b:.4f} elapsed={time.time()-t0:.0f}s", flush=True)
        elif i % 8 == 0:
            print(f"L{L} [{i+1}/{n_hot}] elapsed={time.time()-t0:.0f}s",
                  flush=True)
        del Wt, rec, H2_sum
        if i % 16 == 0:
            torch.cuda.empty_cache()

    out_st = os.path.join(OUT_DIR, f"exl3-heat-l{L:02d}.safetensors")
    save_file(out_tensors, out_st)
    manifest = dict(
        layer=L, lam=args.lam, hot=hot, hot_mass=round(hot_mass, 5),
        coverage_target=args.coverage, max_hot=args.max_hot,
        base_pack=os.path.basename(base_file), base_pack_sha256=base_sha,
        construction="joint-feedback two-stage LDLQ (sr22-joint)",
        base_codebook="3inst", delta_codebook="mul1",
        overlay_policy="hot experts read base AND delta from THIS pack "
                       "(their standing base+delta sections are superseded "
                       "together); cold experts stay on the standing packs",
        pin_policy="joint experts must stay delta-resident (base-solo "
                   "~0.38 block rel); pool manager should pin the hot set",
        per_expert=per_expert,
        file_sha256=sha256_file(out_st),
        built_s=round(time.time() - t0, 1))
    with open(man_path, "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"L{L} DONE: {os.path.getsize(out_st)/2**20:.0f} MiB, "
          f"{manifest['built_s']}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=str, default="21",
                    help="np. '21' albo '0-12' albo '3,7,9'")
    ap.add_argument("--coverage", type=float, default=0.95)
    ap.add_argument("--max-hot", type=int, default=96)
    ap.add_argument("--lam", type=float, default=0.0)
    ap.add_argument("--validate-every", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if "-" in args.layers:
        a, b = args.layers.split("-")
        layers = list(range(int(a), int(b) + 1))
    else:
        layers = [int(x) for x in args.layers.split(",")]

    torch.set_grad_enabled(False)
    Q, _ext = load_exl3()
    os.makedirs(OUT_DIR, exist_ok=True)
    for L in layers:
        build_layer(Q, L, args)
    print("ALL-LAYERS-DONE", flush=True)


if __name__ == "__main__":
    main()
