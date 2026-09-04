"""[R] 2026-08-03: calibrated trellis base+Δ vs the REAL NVIDIA NVFP4
release — Qwen3.6-35B-A3B (user directive: item-14's comparator was a
naive cast; official NVFP4 checkpoints go through modelopt, a stronger
baseline).

Arms per expert (ground truth = BF16 master weights):
  nvfp4-real   dequant of nvidia/Qwen3.6-35B-A3B-NVFP4 expert tensors
               (W4A16_NVFP4: e2m1 + e4m3 scale per 16 + fp32 tensor
               scale = amax/2688; ≈4.5 bpw incl. scales)
  nvfp4-cast   OUR amax encode of the master into the same format —
               isolates modelopt calibration from the format itself
  mx-cast      item-14's comparator (e2m1 + e8m0 per 32, ≈4.25 bpw)
               for continuity with the Moonlight grid
  direct-k2/k4 EXL3 anchors (3INST, serving convention)
  b222_d222 / b221_d223   4.0-bpw base+Δ allocations (MUL1 Δ, indep)

Weight-space sanity per tensor: nvfp4-real vs nvfp4-cast distance and
per-input-channel |ratio| (AWQ-folding detector; probe on L5/E0 showed
none: ratio ~0.98, wrel 0.0951 vs our cast 0.0950).

Metrics: per-tensor wrel/hprox/yrel + full SwiGLU block rel-RMS on
real captured x (per-expert H2 from real intermediates), geomean over
experts. Results -> /poc/results/qwen36_grid_L{N}.json.

Run (container, see run_qwen36_container.sh; /model = master,
/nvfp4 = NVFP4 checkpoint, /capture = qwen36 capture,
PYTHONPATH=/fd/fd/tools:/fd/fd/ref:/fd/fd/tools/rigs, EXL3_REPO=/fd):
    python3 qwen36_grid.py --layer 20 --experts 0,100,200
"""
from __future__ import annotations

import argparse
import json
import math
import os

import torch
import torch.nn.functional as F
from safetensors import safe_open

from exl3_import import load_exl3
from sr_poc import RESULTS, h_proxy, qa_base, rel_rms, y_rel

from build_base_pack import qa_3inst

DEV = "cuda:0"
SEED0 = 44000
X_EVAL_ROWS = 4096
I_DIM = 512                     # moe_intermediate_size
GRID = [
    ("b222_d222", (2, 2, 2), (2, 2, 2)),
    ("b221_d223", (2, 2, 1), (2, 2, 3)),
]
ANCHOR_KS = (2, 4)
TENSORS = ("w1", "w3", "w2")
_MIDX = _NIDX = None

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _wm(root):
    return json.load(open(f"{root}/model.safetensors.index.json"))["weight_map"]


def _get(root, wm, key):
    with safe_open(f"{root}/{wm[key]}", framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def load_expert_weights_master(layer_t: int, expert: int):
    """Fused bf16 experts -> quantizer-form (in, out) f32.
    gate_up_proj [E, 2I, H] (out-first; gate = rows :I), down [E, H, I]."""
    global _MIDX
    if _MIDX is None:
        _MIDX = _wm("/model")
    pre = f"model.language_model.layers.{layer_t}.mlp.experts"
    gu = _get("/model", _MIDX, f"{pre}.gate_up_proj")[expert]
    dn = _get("/model", _MIDX, f"{pre}.down_proj")[expert]
    return {"w1": gu[:I_DIM].float().T.contiguous().to(DEV),
            "w3": gu[I_DIM:].float().T.contiguous().to(DEV),
            "w2": dn.float().T.contiguous().to(DEV)}


def dequant_nvfp4(w: torch.Tensor, s: torch.Tensor, s2: torch.Tensor):
    """modelopt layout: w [out, in/2] u8 (low nibble = even k), s [out,
    in/16] e4m3, s2 fp32 scalar. True weight = e2m1 * e4m3 * s2."""
    lo, hi = w & 0xF, w >> 4
    nib = torch.stack([lo, hi], -1).view(w.shape[0], -1)
    val = E2M1[(nib & 7).long()] * torch.where(nib & 8 > 0, -1.0, 1.0)
    return val * s.float().repeat_interleave(16, dim=1) * s2.float()


def load_expert_weights_nvfp4(layer_t: int, expert: int):
    """NVFP4 per-expert tensors -> quantizer-form (in, out) f32."""
    global _NIDX
    if _NIDX is None:
        _NIDX = _wm("/nvfp4")
    name = {"w1": "gate_proj", "w3": "up_proj", "w2": "down_proj"}
    pre = f"model.language_model.layers.{layer_t}.mlp.experts.{expert}"
    out = {}
    for wn, hf in name.items():
        W = dequant_nvfp4(_get("/nvfp4", _NIDX, f"{pre}.{hf}.weight"),
                          _get("/nvfp4", _NIDX, f"{pre}.{hf}.weight_scale"),
                          _get("/nvfp4", _NIDX, f"{pre}.{hf}.weight_scale_2"))
        out[wn] = W.T.contiguous().to(DEV)
    return out


def nvfp4cast(W: torch.Tensor) -> torch.Tensor:
    """Our amax encode into the NVFP4 format (block-16 along the input
    dim = dim 0 in quantizer form; e4m3 block scales, s2 = amax/2688)."""
    k, n = W.shape
    Wt = W.T.contiguous()                            # [out, in]
    s2 = Wt.abs().amax() / (6.0 * 448.0)
    Wb = Wt.view(n, k // 16, 16)
    sb = (Wb.abs().amax(-1) / 6.0 / s2).to(torch.float8_e4m3fn)
    scale = sb.float().clamp_min(1e-12) * s2
    grid = E2M1.to(W.device)
    q = Wb / scale.unsqueeze(-1)
    j = (q.abs().unsqueeze(-1) - grid.view(1, 1, 1, -1)).abs().argmin(-1)
    return (grid[j] * q.sign() * scale.unsqueeze(-1)).view(n, k).T.contiguous()


def mxcast(W: torch.Tensor) -> torch.Tensor:
    """Item-14 comparator: per-32 block along K (dim 0 in quantizer
    form), e8m0 scale = 2^ceil(log2(amax/6)), snapped to signed e2m1."""
    k, n = W.shape
    Wb = W.view(k // 32, 32, n)
    amax = Wb.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
    sc = torch.pow(2.0, torch.ceil(torch.log2(amax / 6.0)))
    grid = E2M1.to(W.device)
    q = (Wb / sc).unsqueeze(-1)
    j = (q.abs() - grid.view(1, 1, 1, -1)).abs().argmin(dim=-1)
    return (grid[j] * q.squeeze(-1).sign() * sc).view(k, n)


def swiglu_block(x, w1, w3, w2):
    g = (x @ w1).float()
    u = (x @ w3).float()
    return (F.silu(g) * u) @ w2


def geomean(vals):
    return math.exp(sum(math.log(max(v, 1e-12)) for v in vals) / len(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=20,
                    help="MoE ordinal == transformer layer (all 40 are MoE)")
    ap.add_argument("--experts", type=str, default="0,100,200")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    Q, _ext = load_exl3()
    os.makedirs(RESULTS, exist_ok=True)
    layer_t = args.layer
    experts = [int(e) for e in args.experts.split(",")]

    cap = torch.load(f"/capture/H_layer{args.layer:02d}.pt",
                     map_location="cpu", weights_only=False)
    H13_sum, count = cap["H"], cap["count"]
    H13_orig = (H13_sum / count).to(DEV)
    x_all = torch.load(f"/capture/x_layer{args.layer:02d}.pt",
                       map_location="cpu", weights_only=False) \
        .to(DEV).float()
    xs = x_all[:X_EVAL_ROWS]
    print(f"L{args.layer}: H count={count}, x={tuple(x_all.shape)}")

    rows, block_rows, sanity = [], [], []
    for e in experts:
        W = load_expert_weights_master(layer_t, e)
        Wnv = load_expert_weights_nvfp4(layer_t, e)
        h_all = F.silu(x_all @ W["w1"]) * (x_all @ W["w3"])
        H2_sum = h_all.T @ h_all
        hs = h_all[:X_EVAL_ROWS]
        H_data = {"w1": {"H": H13_sum.clone().to(DEV), "count": count,
                         "finalized": False},
                  "w3": {"H": H13_sum.clone().to(DEV), "count": count,
                         "finalized": False},
                  "w2": {"H": H2_sum.clone(), "count": h_all.shape[0],
                         "finalized": False}}
        H_orig = {"w1": H13_orig, "w3": H13_orig,
                  "w2": (H2_sum / h_all.shape[0]).to(DEV)}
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
        for t in TENSORS:
            recon[(t, "nvfp4-real")] = Wnv[t]
            emit(t, "nvfp4-real", Wnv[t], 4)
            wq = nvfp4cast(W[t])
            recon[(t, "nvfp4-cast")] = wq
            emit(t, "nvfp4-cast", wq, 4)
            # calibration-vs-format decomposition + AWQ-folding detector
            ratio = (Wnv[t].abs().median(dim=1).values
                     / W[t].abs().median(dim=1).values.clamp_min(1e-9))
            sanity.append(dict(
                layer=args.layer, expert=e, tensor=t,
                real_vs_cast=rel_rms(Wnv[t] - wq, W[t]),
                chan_ratio_med=float(ratio.median()),
                chan_ratio_min=float(ratio.min()),
                chan_ratio_max=float(ratio.max())))
            wq = mxcast(W[t])
            recon[(t, "mx-cast")] = wq
            emit(t, "mx-cast", wq, 4)
        # EXL3: base cache (3INST, serving convention) + anchors
        base_ks = {t: set(ANCHOR_KS) for t in TENSORS}
        for _tag, bks, _dks in GRID:
            for t, K in zip(TENSORS, bks):
                base_ks[t].add(K)
        base = {}
        seed = SEED0 + 1000 * e
        for t in TENSORS:
            for K in sorted(base_ks[t]):
                wq, _perr, _pk = Q.quantize_exl3(
                    W[t].clone(), H_data[t], qa_3inst(K, seed + K), True)
                base[(t, K)] = wq
                recon[(t, f"direct-k{K}")] = wq
                emit(t, f"direct-k{K}", wq, K)
        # deltas (MUL1, independent residual)
        for _tag, bks, dks in GRID:
            for t, Kb, Kd in zip(TENSORS, bks, dks):
                key = (t, f"b{Kb}+d{Kd}")
                if key not in recon:
                    resid = (W[t] - base[(t, Kb)]).contiguous()
                    dq, _perr, _pk = Q.quantize_exl3(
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

        for cfg, bpw in (("nvfp4-real", 4.5), ("nvfp4-cast", 4.5),
                         ("mx-cast", 4.25)):
            emit_block(cfg, [("w1", cfg), ("w3", cfg), ("w2", cfg)], bpw)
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
        del W, Wnv, recon, base, H_data, H2_sum, hs
        torch.cuda.empty_cache()

    out = dict(layer=args.layer, experts=experts, rows=rows,
               block=block_rows, nvfp4_sanity=sanity)
    path = f"{RESULTS}/qwen36_grid_L{args.layer}.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", path)
    print("\n==== block geomean over experts ====")
    for cfg in ("nvfp4-real", "nvfp4-cast", "mx-cast", "direct-k4",
                "b222_d222", "b221_d223", "direct-k2"):
        vals = [b["block_rel"] for b in block_rows if b["config"] == cfg]
        if vals:
            print(f"{cfg:<12} block={geomean(vals):.4f} (n={len(vals)})")


if __name__ == "__main__":
    main()
