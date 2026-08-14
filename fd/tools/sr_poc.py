"""EXL3-SR proof of concept: 2-pass (base + residual delta) trellis
quantization on top of exllamav3, benchmarked against direct single-stream
EXL3 at equal total bitrate.

Variants per tensor (all reuse exllamav3's own regularize/LDLQ/Viterbi):
  direct-K            quantize_exl3 at K in {1,2,3,4}         (anchor)
  sr-greedy (Kb,Kd)   base = LDLQ(W_reg @ Kb); delta = LDLQ(residual @ Kd)
                      in the SHARED transform domain (one su/sv/g_scale)
  sr-icm    (Kb,Kd)   alternating re-quantization (coordinate descent):
                      base <- LDLQ(W_reg - lam*delta); delta <- LDLQ(resid)
                      lam = 1.0 joint-optimal, lam < 1 protects base-alone
  sr-indep  (Kb,Kd)   delta quantized as its OWN EXL3 tensor in the ORIGINAL
                      domain (fresh regularize/sv/g_scale) = the 07-28
                      residual_probe construction (P2 comparison point)

Metrics vs FP4-dequant ground truth (DS4 checkpoint = QAT, FP4 is exact):
  wrel   weight-domain rel-RMS |W^ - W| / |W|
  hprox  H-weighted functional proxy tr(E^T H E) / tr(W^T H W), pristine H
  yrel   real-activation output rel-RMS on captured x (or generated h for w2)
  block  full SwiGLU expert block rel-RMS (w1,w3,w2 at a config vs exact)

Runs inside the v024 serving container (see run_container.sh): /model =
DS4 checkpoint, /capture = exl3-ab real-activation H+x, /poc = this dir.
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

# ----------------------------------------------------------------------------
# config

LAYER = int(os.environ.get("POC_LAYER", "21"))
EXPERTS = [int(e) for e in os.environ.get("POC_EXPERTS", "0,37,128").split(",")]
DEV = "cuda:0"
SEED0 = 1234
SWIGLU_LIMIT = 10.0
X_EVAL_ROWS = 4096          # rows of real x used for functional metrics
# Results home: the fleet's containers mount the private results store at
# /poc (code here, numbers there — the fork contract); override for any
# other environment.
RESULTS = os.environ.get("FD_RESULTS", "/poc/results")

E2M1 = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float32)

# ----------------------------------------------------------------------------
# checkpoint FP4 dequant (layout verified against moe_w2_planes.py:
# packed pairs low-nibble = even k; scale = 2^(u8 - 127) per 32-block along K)

_ST = {}

def _shard_file(key: str) -> str:
    global _ST
    if not _ST:
        with open("/model/model.safetensors.index.json") as f:
            _ST = json.load(f)["weight_map"]
    return "/model/" + _ST[key]


def load_ckpt_tensor(key: str) -> torch.Tensor:
    from safetensors import safe_open
    with safe_open(_shard_file(key), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def dequant_fp4(w_packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """[N, K/2] fp4x2/u8 + [N, K/32] e8m0/u8 -> [N, K] f32 on DEV."""
    w = w_packed.view(torch.uint8).to(DEV)
    s = scale.view(torch.uint8).to(DEV)
    n, kh = w.shape
    lo = w & 0xF
    hi = w >> 4
    nib = torch.stack((lo, hi), dim=-1).reshape(n, kh * 2)
    vals = E2M1.to(DEV)[nib.long()]
    sc = torch.pow(2.0, s.float() - 127.0)
    vals = vals.view(n, -1, 32) * sc.unsqueeze(-1)
    return vals.view(n, kh * 2).contiguous()


def load_expert_weights(layer: int, expert: int) -> dict[str, torch.Tensor]:
    """Returns quantizer-form (k_in, n_out) f32 ground-truth weights."""
    out = {}
    for wn in ("w1", "w2", "w3"):
        w = load_ckpt_tensor(f"layers.{layer}.ffn.experts.{expert}.{wn}.weight")
        s = load_ckpt_tensor(f"layers.{layer}.ffn.experts.{expert}.{wn}.scale")
        out[wn] = dequant_fp4(w, s).T.contiguous()  # ckpt [out,in] -> (in,out)
    return out


# ----------------------------------------------------------------------------
# metrics

def rel_rms(e: torch.Tensor, ref: torch.Tensor) -> float:
    return (e.square().sum() / ref.square().sum()).sqrt().item()


def h_proxy(E: torch.Tensor, W: torch.Tensor, H: torch.Tensor) -> float:
    num = (E * (H @ E)).sum()
    den = (W * (H @ W)).sum()
    return (num / den.clamp_min(1e-30)).sqrt().item()   # report as rel-RMS-like


def y_rel(E: torch.Tensor, W: torch.Tensor, xs: torch.Tensor) -> float:
    return rel_rms(xs @ E, xs @ W)


def swiglu_block(x: torch.Tensor, w1, w3, w2) -> torch.Tensor:
    g = (x @ w1).float()
    u = (x @ w3).float()
    g = torch.clamp(g, max=SWIGLU_LIMIT)
    u = torch.clamp(u, min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
    h = F.silu(g) * u
    return h @ w2


# ----------------------------------------------------------------------------
# quantization drivers

def qa_base(K: int, seed: int) -> dict:
    return {
        "K": K, "devices": [DEV], "seed": seed, "sigma_reg": 0.025,
        "apply_out_scales": True, "mul1": True,
    }


def bytes_for(K: int, k: int, n: int, own_sidecars: bool) -> tuple[int, int]:
    trellis = k * n * K // 8
    sidecar = (k + n) * 2 if own_sidecars else 0
    return trellis, sidecar


class SharedDomain:
    """One regularize() per tensor; base/delta streams live in its domain."""

    def __init__(self, Q, W: torch.Tensor, H_data: dict, K_reg: int, seed: int,
                 qa: dict | None = None):
        self.Q = Q
        # qa override: the g_scale search inside regularize() quantizes with
        # THIS qa's codebook — callers encoding the base with a different
        # codebook (e.g. 3INST to match the standing base pack) must pass a
        # consistent qa or the scale is tuned for the wrong code.
        qa = qa or qa_base(K_reg, seed)
        torch.manual_seed(seed)
        q_fb, _H, L, su, diag = Q.finalize_capture_H(H_data, qa, False)
        assert not q_fb, "H finalization fell back (no activations?)"
        self.L = L.to(DEV)
        sv = (torch.randn(W.shape[1], device=DEV).sign() + 1e-5) \
            .sign().float().unsqueeze(0)
        su = su.to(DEV)
        diag = diag.to(DEV) if diag is not None else None
        self.qa = qa
        _aos, self.W_reg, self.g_scale, self.su_f, self.sv_f = Q.regularize(
            W.clone(), su, sv, qa, False, diag, None)

    def ldlq(self, target: torch.Tensor, K: int):
        qa = dict(self.qa)
        qa["K"] = K
        wq, enc = self.Q.ldlq(target.contiguous(), self.L, qa)
        return wq, enc

    def quant_delta(self, resid: torch.Tensor, K: int):
        """Scale-normalize residual to codebook RMS, search fine scale, LDLQ."""
        Q = self.Q
        s0 = Q.codebook_scale / resid.square().mean().sqrt().clamp_min(1e-12)
        qa = dict(self.qa)
        qa["K"] = K
        g, _ = Q.g_scale_gss(resid * s0, False, qa)
        s = (s0 * g).item()
        wq_s, enc = self.ldlq(resid * s, K)
        return wq_s / s, enc, s

    def dereg(self, x_reg: torch.Tensor) -> torch.Tensor:
        Q = self.Q
        y = Q.preapply_had_l(x_reg, Q.had_k)
        y = y * self.su_f
        y = Q.preapply_had_r(y, Q.had_n)
        y = y * self.sv_f
        return y


def run_tensor(Q, name: str, W: torch.Tensor, H_data: dict, H_orig, xs,
               seed: int, rows: list, layer: int, expert: int,
               recon_store: dict):
    """All variants for one tensor; stores fp16 reconstructions for block eval."""
    k, n = W.shape

    def emit(variant, Wq, Kb, Kd=None, lam=None, sweeps=None, own_sc=True,
             t=None, extra_bytes=0):
        E = Wq - W
        tb, sb = bytes_for(Kb, k, n, True)
        if Kd:
            tb2, sb2 = bytes_for(Kd, k, n, own_sc)
            tb, sb = tb + tb2, sb + sb2
        rows.append(dict(
            layer=layer, expert=expert, tensor=name, variant=variant,
            Kb=Kb, Kd=Kd, lam=lam, sweeps=sweeps,
            wrel=rel_rms(E, W), hprox=h_proxy(E, W, H_orig),
            yrel=y_rel(E, W, xs),
            bytes_trellis=tb, bytes_sidecar=sb + extra_bytes,
            t_quant_s=round(t, 2) if t else None))
        recon_store[(expert, name, variant)] = Wq.half()
        print(f"  L{layer}/E{expert}/{name} {variant:<22} wrel={rows[-1]['wrel']:.4f} "
              f"hprox={rows[-1]['hprox']:.4f} yrel={rows[-1]['yrel']:.4f}")

    # ---- direct anchors (upstream quantize_exl3 end to end)
    for K in (1, 2, 3, 4):
        t0 = time.time()
        wq, _perr, _pk = Q.quantize_exl3(
            W.clone(), H_data, qa_base(K, seed + K), True)
        emit(f"direct-k{K}", wq, K, t=time.time() - t0)
        del wq

    # ---- shared-domain SR
    for (Kb, Kd) in ((2, 2), (1, 1)):
        sd = SharedDomain(Q, W, H_data, Kb, seed + 100 + Kb)
        t0 = time.time()
        wq_b, _ = sd.ldlq(sd.W_reg, Kb)
        base_orig = sd.dereg(wq_b)
        emit(f"sr{Kb}{Kd}-base-only", base_orig, Kb, t=time.time() - t0)

        wq_d, _, _s = sd.quant_delta(sd.W_reg - wq_b, Kd)
        emit(f"sr{Kb}{Kd}-greedy", sd.dereg(wq_b + wq_d), Kb, Kd,
             lam=0.0, sweeps=1, own_sc=False, extra_bytes=4,
             t=time.time() - t0)

        for lam, sweeps in ((1.0, 2), (1.0, 3), (0.5, 2)):
            t0 = time.time()
            b, d = wq_b, wq_d
            for _ in range(sweeps - 1):
                b, _ = sd.ldlq(sd.W_reg - lam * d, Kb)
                d, _, _s = sd.quant_delta(sd.W_reg - b, Kd)
            emit(f"sr{Kb}{Kd}-icm-l{lam}-s{sweeps}", sd.dereg(b + d), Kb, Kd,
                 lam=lam, sweeps=sweeps, own_sc=False, extra_bytes=4,
                 t=time.time() - t0)
            emit(f"sr{Kb}{Kd}-icm-l{lam}-s{sweeps}-base", sd.dereg(b), Kb,
                 t=0.0)
            del b, d
        del sd, wq_b, wq_d

    # ---- independent-domain residual (the 07-28 residual_probe construction)
    sd = SharedDomain(Q, W, H_data, 2, seed + 102)
    wq_b, _ = sd.ldlq(sd.W_reg, 2)
    base_orig = sd.dereg(wq_b)
    t0 = time.time()
    wq_d_orig, _perr, _pk = Q.quantize_exl3(
        (W - base_orig).contiguous(), H_data, qa_base(2, seed + 300), True)
    emit("sr22-indep", base_orig + wq_d_orig, 2, 2, lam=0.0, sweeps=1,
         own_sc=True, t=time.time() - t0)
    del sd, wq_b, base_orig, wq_d_orig
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=LAYER)
    ap.add_argument("--experts", type=str, default=",".join(map(str, EXPERTS)))
    args = ap.parse_args()
    layer = args.layer
    experts = [int(e) for e in args.experts.split(",")]

    torch.set_grad_enabled(False)
    Q, ext = load_exl3()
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
        Wt = load_expert_weights(layer, expert)   # (in,out) f32
        w1, w2, w3 = Wt["w1"], Wt["w2"], Wt["w3"]

        # exact intermediate activations for this expert -> w2 Hessian + evals
        h_all = []
        for i in range(0, x_all.shape[0], 8192):
            xb = x_all[i:i + 8192]
            g = torch.clamp(xb @ w1, max=SWIGLU_LIMIT)
            u = torch.clamp(xb @ w3, min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
            h_all.append(F.silu(g) * u)
        h_all = torch.cat(h_all)
        H2_sum = h_all.T @ h_all
        H2_orig = H2_sum / h_all.shape[0]
        hs = h_all[:X_EVAL_ROWS]

        # fresh H_data dicts per expert (finalize mutates them)
        H13_data = {"H": H13_sum.clone().to(DEV), "count": count,
                    "finalized": False}
        H2_data = {"H": H2_sum.clone(), "count": h_all.shape[0],
                   "finalized": False}
        del h_all

        recon: dict = {}
        seed = SEED0 + 10000 * expert
        run_tensor(Q, "w1", w1, H13_data, H13_orig, xs, seed + 1, rows,
                   layer, expert, recon)
        run_tensor(Q, "w3", w3, H13_data, H13_orig, xs, seed + 2, rows,
                   layer, expert, recon)
        run_tensor(Q, "w2", w2, H2_data, H2_orig, hs, seed + 3, rows,
                   layer, expert, recon)

        # ---- full-block eval on shared configs
        y0 = swiglu_block(xs, w1, w3, w2)
        for cfg in sorted({v for (_e, _t, v) in recon
                           if (expert, "w1", v) in recon
                           and (expert, "w3", v) in recon
                           and (expert, "w2", v) in recon}):
            yb = swiglu_block(xs,
                              recon[(expert, "w1", cfg)].float(),
                              recon[(expert, "w3", cfg)].float(),
                              recon[(expert, "w2", cfg)].float())
            block_rows.append(dict(layer=layer, expert=expert, config=cfg,
                                   block_rel=rel_rms(yb - y0, y0)))
            print(f"  block {cfg:<22} rel={block_rows[-1]['block_rel']:.4f}")
        del recon, Wt, w1, w2, w3, H2_sum, H2_orig, hs, H13_data, H2_data
        torch.cuda.empty_cache()

    out = dict(layer=layer, experts=experts, x_rows=int(x_all.shape[0]),
               eval_rows=X_EVAL_ROWS, rows=rows, block=block_rows)
    path = f"{RESULTS}/sr_poc_L{layer}.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", path)

    # aggregate (geomean over experts, per tensor-class)
    def geomean(vals):
        return math.exp(sum(math.log(max(v, 1e-12)) for v in vals) / len(vals))

    print("\n==== geomean over experts (w13 = w1&w3 pooled) ====")
    variants = sorted({r["variant"] for r in rows})
    for v in variants:
        w13 = [r["yrel"] for r in rows if r["variant"] == v
               and r["tensor"] in ("w1", "w3")]
        w2v = [r["yrel"] for r in rows if r["variant"] == v
               and r["tensor"] == "w2"]
        if w13 and w2v:
            print(f"{v:<26} yrel w13={geomean(w13):.4f}  w2={geomean(w2v):.4f}")
    print("\n==== block geomean ====")
    for cfg in sorted({b["config"] for b in block_rows}):
        vals = [b["block_rel"] for b in block_rows if b["config"] == cfg]
        print(f"{cfg:<26} block={geomean(vals):.4f}   (n={len(vals)})")


if __name__ == "__main__":
    main()
