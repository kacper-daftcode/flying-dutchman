"""[X] 2026-08-08: charter 13.1 certification cell for GLM-5.2 — the
SHIPPED EXL3 base+Δ packs (built from the official FP8 master) vs the
REAL NVIDIA NVFP4 release, on real captured activations.

Mirrors the [R] Qwen3.6 methodology (qwen36_grid.py): per-expert
block rel-RMS on real x, geomean over experts, offline. Two deltas vs
[R]: (1) the EXL3 arm is reconstructed FROM THE PRODUCTION PACK FILES
(base 3INST (2,2,1) + Δ MUL1 (2,2,3), SHA-bound pair) — the cell
certifies the actual artifact, not an in-process requant; (2) GLM
SwiGLU has no clamp (glm_loader semantics).

Arms (ground truth = FP8-master dequant):
  exl3-packs   reconstruct(base) + reconstruct(delta) from /basepack +
               /delta files; 4.0 bpw (w13 2+2, w2 1+3)
  nvfp4-real   dequant of the official GLM-5.2-NVFP4 expert tensors
               (modelopt W4A16: e2m1 + e4m3/16 + fp32 s2; ~4.5 bpw)
  nvfp4-cast   our amax encode of the master into the same format —
               isolates modelopt calibration from the format

Run (container, run_container.sh pattern; /model = GLM-5.2-FP8 master,
/nvfp4 = GLM-5.2-NVFP4, /capture = glm52-capture, /basepack = packs,
/delta = packs delta/, /poc RW,
PYTHONPATH=/fd/fd/tools:/fd/fd/ref:/fd/fd/tools/rigs, EXL3_REPO=/fd):
    python3 glm52_grid.py --layer 40 --experts 0,100,200
Layer = transformer index (MoE 3..77); capture ordinal = layer - 3.
"""
from __future__ import annotations

import argparse
import json
import math
import os

import torch
from safetensors import safe_open

from exl3_import import load_exl3
from glm_loader import load_expert_weights as load_master
from glm_loader import swiglu_h
from sr_poc import RESULTS, h_proxy, rel_rms, y_rel

DEV = "cuda:0"
X_EVAL_ROWS = 4096
TENSORS = ("w1", "w3", "w2")
BASE_K = {"w1": 2, "w3": 2, "w2": 1}
DELTA_K = {"w1": 2, "w3": 2, "w2": 3}
NV_NAME = {"w1": "gate_proj", "w3": "up_proj", "w2": "down_proj"}

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])

_NIDX = None


def _wm(root):
    return json.load(open(f"{root}/model.safetensors.index.json"))["weight_map"]


def _get(root, wm, key):
    with safe_open(f"{root}/{wm[key]}", framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def dequant_nvfp4(w: torch.Tensor, s: torch.Tensor, s2: torch.Tensor):
    """modelopt W4A16: w [out, in/2] u8 (low nibble = even k),
    s [out, in/16] e4m3, s2 fp32 scalar."""
    lo, hi = w & 0xF, w >> 4
    nib = torch.stack([lo, hi], -1).view(w.shape[0], -1)
    val = E2M1[(nib & 7).long()] * torch.where(nib & 8 > 0, -1.0, 1.0)
    return val * s.float().repeat_interleave(16, dim=1) * s2.float()


def load_nvfp4(layer_t: int, expert: int):
    global _NIDX
    if _NIDX is None:
        _NIDX = _wm("/nvfp4")
    pre = f"model.layers.{layer_t}.mlp.experts.{expert}"
    out = {}
    for wn, hf in NV_NAME.items():
        out[wn] = dequant_nvfp4(
            _get("/nvfp4", _NIDX, f"{pre}.{hf}.weight"),
            _get("/nvfp4", _NIDX, f"{pre}.{hf}.weight_scale"),
            _get("/nvfp4", _NIDX, f"{pre}.{hf}.weight_scale_2"),
        ).T.contiguous().to(DEV)
    return out


def nvfp4cast(W: torch.Tensor) -> torch.Tensor:
    """Our amax encode into the NVFP4 format (same as [R])."""
    k, n = W.shape
    Wt = W.T.contiguous()
    s2 = Wt.abs().amax() / (6.0 * 448.0)
    Wb = Wt.view(n, k // 16, 16)
    sb = (Wb.abs().amax(-1) / 6.0 / s2).to(torch.float8_e4m3fn)
    scale = sb.float().clamp_min(1e-12) * s2
    grid = E2M1.to(W.device)
    q = Wb / scale.unsqueeze(-1)
    j = (q.abs().unsqueeze(-1) - grid.view(1, 1, 1, -1)).abs().argmin(-1)
    return (grid[j] * q.sign() * scale.unsqueeze(-1)).view(n, k).T.contiguous()


def dequant_stream(Q, ext, f, key: str, K: int, mul1: bool) -> torch.Tensor:
    """One EXL3 stream (trellis+suh+svh) -> quantizer-form f32 weight."""
    tr = f.get_tensor(f"{key}.trellis").to(DEV)
    suh = f.get_tensor(f"{key}.suh").to(DEV)
    svh = f.get_tensor(f"{key}.svh").to(DEV)
    w = torch.empty(tr.shape[0] * 16, tr.shape[1] * 16, dtype=torch.half,
                    device=DEV)
    ext.reconstruct(w, tr, K, False, mul1)
    wb = Q.preapply_had_l(w.float(), Q.had_k) * suh.float().unsqueeze(1)
    wb = Q.preapply_had_r(wb, Q.had_n) * svh.float().unsqueeze(0)
    return wb


def load_packs(Q, ext, fb, fd, expert: int):
    """Production reconstruction: base 3INST + Δ MUL1 (pack-v3 law)."""
    out = {}
    for wn in TENSORS:
        kb, kd = BASE_K[wn], DELTA_K[wn]
        base = dequant_stream(Q, ext, fb, f"e{expert}.{wn}.k{kb}", kb,
                              mul1=False)
        delta = dequant_stream(Q, ext, fd, f"e{expert}.{wn}.dk{kd}", kd,
                               mul1=True)
        out[wn] = base + delta
    return out


def swiglu_block(x, w1, w3, w2):
    return swiglu_h(x, w1, w3) @ w2


def geomean(vals):
    return math.exp(sum(math.log(max(v, 1e-12)) for v in vals) / len(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, required=True,
                    help="transformer index (MoE: 3..77)")
    ap.add_argument("--experts", type=str, default="0,100,200")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    Q, ext = load_exl3()
    os.makedirs(RESULTS, exist_ok=True)
    L = args.layer
    o = L - 3                       # capture/pack ordinal offset (3 dense)
    experts = [int(e) for e in args.experts.split(",")]

    cap = torch.load(f"/capture/H_layer{o:02d}.pt", map_location="cpu",
                     weights_only=False)
    H13_sum, count = cap["H"], cap["count"]
    H13_orig = (H13_sum / count).to(DEV)
    x_all = torch.load(f"/capture/x_layer{o:02d}.pt", map_location="cpu",
                       weights_only=False).to(DEV).float()
    xs = x_all[:X_EVAL_ROWS]
    print(f"L{L} (ord {o}): H count={count}, x={tuple(x_all.shape)}")

    base_file = f"/basepack/exl3-l{L:02d}.safetensors"
    delta_file = f"/delta/exl3-delta-l{L:02d}.safetensors"
    man = json.load(open(f"/delta/exl3-delta-l{L:02d}.manifest.json"))
    assert man["base_codebook"] == "3inst" and man["delta_codebook"] == "mul1"
    assert (man["base_w2k"], man["kd13"], man["kd2"]) == (1, 2, 3)

    rows, block_rows, sanity = [], [], []
    with safe_open(base_file, framework="pt") as fb, \
            safe_open(delta_file, framework="pt") as fd:
        for e in experts:
            W = load_master(L, e)
            arms = {
                "exl3-packs": load_packs(Q, ext, fb, fd, e),
                "nvfp4-real": load_nvfp4(L, e),
                "nvfp4-cast": {t: nvfp4cast(W[t]) for t in TENSORS},
            }
            h_all = swiglu_h(x_all, W["w1"], W["w3"])
            hs = h_all[:X_EVAL_ROWS]
            H2_orig = (h_all.T @ h_all / h_all.shape[0]).to(DEV)
            H_orig = {"w1": H13_orig, "w3": H13_orig, "w2": H2_orig}
            X_ev = {"w1": xs, "w3": xs, "w2": hs}
            del h_all

            for variant, Wv in arms.items():
                for t in TENSORS:
                    E_ = Wv[t] - W[t]
                    rows.append(dict(
                        layer=L, expert=e, tensor=t, variant=variant,
                        wrel=rel_rms(E_, W[t]),
                        hprox=h_proxy(E_, W[t], H_orig[t]),
                        yrel=y_rel(E_, W[t], X_ev[t])))
                    print(f"  L{L}/E{e}/{t} {variant:<11} "
                          f"wrel={rows[-1]['wrel']:.4f} "
                          f"yrel={rows[-1]['yrel']:.4f}")

            ratio = (arms["nvfp4-real"]["w1"].abs().median(dim=1).values
                     / W["w1"].abs().median(dim=1).values.clamp_min(1e-9))
            sanity.append(dict(
                layer=L, expert=e, tensor="w1",
                real_vs_cast=rel_rms(
                    arms["nvfp4-real"]["w1"] - arms["nvfp4-cast"]["w1"],
                    W["w1"]),
                chan_ratio_med=float(ratio.median()),
                chan_ratio_min=float(ratio.min()),
                chan_ratio_max=float(ratio.max())))

            y0 = swiglu_block(xs, W["w1"], W["w3"], W["w2"])
            for variant, bpw in (("exl3-packs", 4.0), ("nvfp4-real", 4.5),
                                 ("nvfp4-cast", 4.5)):
                Wv = arms[variant]
                yb = swiglu_block(xs, Wv["w1"], Wv["w3"], Wv["w2"])
                block_rows.append(dict(layer=L, expert=e, config=variant,
                                       bpw=bpw,
                                       block_rel=rel_rms(yb - y0, y0)))
                print(f"  block {variant:<11} "
                      f"rel={block_rows[-1]['block_rel']:.4f}")
            del W, arms
            torch.cuda.empty_cache()

    out = dict(layer=L, experts=experts, rows=rows, block=block_rows,
               nvfp4_sanity=sanity,
               packs=dict(base=os.path.basename(base_file),
                          delta=os.path.basename(delta_file),
                          base_sha256=man["base_pack_sha256"]))
    path = f"{RESULTS}/glm52_grid_L{L}.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", path)
    print("\n==== block geomean over experts ====")
    for cfg in ("exl3-packs", "nvfp4-real", "nvfp4-cast"):
        vals = [b["block_rel"] for b in block_rows if b["config"] == cfg]
        if vals:
            print(f"{cfg:<11} block={geomean(vals):.4f} (n={len(vals)})")


if __name__ == "__main__":
    main()
