"""D4 R-D probe: embedded (nested) trellis code vs independent two-stage EXL3.

Implements Design B from internal/docs/d4-nested-code-probe-spec.md at the
tile level, in torch (conversion side only — no ext changes):

  window   16-bit bitshift window, K=4 bits/step, per-step nibble
           [b1 b0 r1 r0]: base bits at nibble positions 3:2 (mask 0xCCCC),
           refinement bits at 1:0. The base decoder sees the masked window
           (8 effective bits, i.e. an L_eff=8 code — the embedding handicap
           this probe must price), the full decoder sees all 16.
  code     v_base(w) = mul1(w & 0xCCCC);  v_full(w) = v_base(w) + a*mcg(w)
           (mul1/mcg formulas ported bit-faithfully from codebook.cuh,
           fp16 rounding emulated).
  encoder  ONE Viterbi over the 2^(16-K) overlap states (same state space
           the ext kernel uses) with the two-level cost
           cost = lam*(s - v_base)^2 + (1-lam)*(s - v_full)^2.

Arms (all on the same sampled, tensor-core-permuted tiles of the SAME
regularized tensor):
  ext-k2 / ext-k3 / ext-k4      ext.quantize_tiles, mul1 (tail-biting anchors)
  ext-2stage (k2+k2)            base ext-k2, residual rms-normalized + fine
                                scale grid, ext-k2 — the current pack-v3 op
  torch-k2 / torch-k4           this file's Viterbi, single stream (parity
                                check vs ext; free-init caveat)
  torch-2stage (k2+k2)          both stages in this framework — the fair
                                baseline for the nested arm
  nested (lam x alpha grid)     Design B; reports D_full and D_base

GO (from the spec): some (lam, alpha) with D_full <= 1.03 x torch-k4 AND
D_base <= 1.03 x torch-k2. Results JSON -> $POC_RESULTS.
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
from sr_poc import SEED0, SWIGLU_LIMIT, SharedDomain, load_expert_weights

DEV = "cuda:0"
RESULTS = os.environ.get("POC_RESULTS", "/poc/results")
MASK_BASE = 0xCCCC
L = 16


# ----------------------------------------------------------------------------
# codebook tables (bit-faithful ports of codebook.cuh, fp16 rounding kept)

def _halves_sum(x: torch.Tensor) -> torch.Tensor:
    """(x & 0x8fff8fff) ^ 0x3b603b60 -> fp16(lo) + fp16(hi), rounded in fp16."""
    y = (x & 0x8FFF8FFF) ^ 0x3B603B60
    lo = (y & 0xFFFF).to(torch.int16).view(torch.float16)
    hi = ((y >> 16) & 0xFFFF).to(torch.int16).view(torch.float16)
    return (lo + hi).float()


def code_table(cb: str, device) -> torch.Tensor:
    """Value table over all 2^16 window indices for one computed codebook."""
    idx = torch.arange(65536, dtype=torch.int64, device=device)
    if cb == "3inst":
        x = (idx * 89226354 + 64248484) & 0xFFFFFFFF
        return _halves_sum(x)
    if cb == "mcg":
        x = (idx * 0xCBAC1FED) & 0xFFFFFFFF
        return _halves_sum(x)
    if cb == "mul1":
        x = (idx * 0x83DCD12D) & 0xFFFFFFFF
        b = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + ((x >> 24) & 0xFF)
        h = (b + 0x6400).to(torch.int16).view(torch.float16)

        def h16(bits: int) -> torch.Tensor:
            signed = bits - 0x10000 if bits >= 0x8000 else bits
            return torch.tensor([signed], dtype=torch.int16) \
                .view(torch.float16).to(h.device)

        k_inv = h16(0x1EEE)
        k_bias = h16(0xC931)
        return (h * k_inv + k_bias).float()
    raise ValueError(cb)


# ----------------------------------------------------------------------------
# Viterbi over overlap states (2^(L-K) states, 2^K edges), free initial state

class Trellis:
    def __init__(self, K: int, device):
        self.K = K
        self.n_over = 1 << (L - K)          # overlap states
        self.n_top = 1 << K                 # edge choices
        o = torch.arange(self.n_over, dtype=torch.int64, device=device)
        t = torch.arange(self.n_top, dtype=torch.int64, device=device)
        # windows grouped by NEW overlap state: w = (t << (L-K)) | o_new
        self.w_of = (t.view(1, -1) << (L - K)) | o.view(-1, 1)   # (n_over, n_top)
        self.prev_of = self.w_of >> K                            # o_prev per (o_new, t)

    def encode_lam(self, tiles: torch.Tensor, v_base: torch.Tensor,
                   v_full: torch.Tensor, lam: float,
                   batch: int = 512) -> torch.Tensor:
        """Returns chosen windows (B, 256) int64. Chunks over tiles to bound
        the (batch, 256, n_over) backtrack buffer."""
        outs = [self._encode_chunk(tiles[i:i + batch], v_base, v_full, lam)
                for i in range(0, tiles.shape[0], batch)]
        return torch.cat(outs, dim=0)

    def _encode_chunk(self, tiles: torch.Tensor, v_base: torch.Tensor,
                      v_full: torch.Tensor, lam: float) -> torch.Tensor:
        B, T = tiles.shape
        assert T == 256
        dev = tiles.device
        n_over, n_top = self.n_over, self.n_top
        w_of = self.w_of              # (n_over, n_top)
        prev_of = self.prev_of        # (n_over, n_top)
        cost = torch.zeros(B, n_over, device=dev)
        bt = torch.empty(B, T, n_over, dtype=torch.uint8, device=dev)

        vb = v_base.view(1, -1)
        vf = v_full.view(1, -1)
        for t in range(T):
            s = tiles[:, t].view(B, 1)
            err = lam * (s - vb).square() + (1.0 - lam) * (s - vf).square()
            # candidate costs grouped by new state: (B, n_over, n_top)
            cand = cost[:, prev_of.view(-1)].view(B, n_over, n_top) \
                + err[:, w_of.view(-1)].view(B, n_over, n_top)
            cost, arg = cand.min(dim=2)
            bt[:, t] = arg.to(torch.uint8)

        # traceback
        o = cost.argmin(dim=1)                       # (B,)
        wins = torch.empty(B, T, dtype=torch.int64, device=dev)
        bidx = torch.arange(B, device=dev)
        for t in range(T - 1, -1, -1):
            tt = bt[bidx, t, o].to(torch.int64)
            w = (tt << (L - self.K)) | o
            wins[:, t] = w
            o = w >> self.K
        return wins


def rel(recon: torch.Tensor, tiles: torch.Tensor) -> float:
    return ((recon - tiles).square().sum() / tiles.square().sum()).sqrt().item()


# ----------------------------------------------------------------------------

def sample_tiles(W_reg: torch.Tensor, perm: torch.Tensor, n_tiles: int,
                 gen: torch.Generator) -> torch.Tensor:
    k, n = W_reg.shape
    tk, tn = k // 16, n // 16
    w4 = W_reg.view(tk, 16, tn, 16)
    ik = torch.randint(tk, (n_tiles,), generator=gen, device=W_reg.device)
    in_ = torch.randint(tn, (n_tiles,), generator=gen, device=W_reg.device)
    tiles = w4[ik, :, in_, :].reshape(n_tiles, 256)
    return tiles[:, perm].contiguous().float()


def ext_quant(Q, tiles: torch.Tensor, K: int) -> torch.Tensor:
    qa = {"K": K, "devices": [DEV], "mul1": True}
    qt, _ = Q.quantize_tiles(tiles.contiguous(), qa)
    return qt


def ext_two_stage(Q, tiles: torch.Tensor, Kb: int, Kd: int) -> torch.Tensor:
    base = ext_quant(Q, tiles, Kb)
    resid = tiles - base
    s0 = (Q.codebook_scale / resid.square().mean().sqrt().clamp_min(1e-12)).item()
    best = None
    for g in (0.7, 0.85, 1.0, 1.15, 1.3):
        s = s0 * g
        d = ext_quant(Q, resid * s, Kd) / s
        r = rel(base + d, tiles)
        if best is None or r < best[0]:
            best = (r, base + d)
    return best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=21)
    ap.add_argument("--expert", type=int, default=0)
    ap.add_argument("--tensors", type=str, default="w1,w2")
    ap.add_argument("--tiles", type=int, default=2048)
    ap.add_argument("--lams", type=str, default="0,0.25,0.5,0.75,1.0")
    ap.add_argument("--alphas", type=str, default="0.20,0.28,0.36,0.45")
    args = ap.parse_args()
    lams = [float(x) for x in args.lams.split(",")]
    alphas = [float(x) for x in args.alphas.split(",")]

    torch.set_grad_enabled(False)
    Q, _ext = load_exl3()
    os.makedirs(RESULTS, exist_ok=True)

    cap = torch.load(f"/capture/H_layer{args.layer:02d}.pt", map_location="cpu",
                     weights_only=False)
    x_all = torch.load(f"/capture/x_layer{args.layer:02d}.pt",
                       map_location="cpu", weights_only=False).to(DEV).float()

    perm = Q.tensor_core_perm(torch.device(DEV))
    tbl_mul1 = code_table("mul1", DEV)
    tbl_mcg = code_table("mcg", DEV)
    idx = torch.arange(65536, dtype=torch.int64, device=DEV)
    v_base_tbl = tbl_mul1[idx & MASK_BASE]      # L_eff=8 masked base code
    tr4 = Trellis(4, DEV)
    tr2 = Trellis(2, DEV)

    Wt = load_expert_weights(args.layer, args.expert)
    out_rows = []

    for name in args.tensors.split(","):
        W = Wt[name]
        if name == "w2":
            h = []
            for i in range(0, x_all.shape[0], 8192):
                xb = x_all[i:i + 8192]
                g = torch.clamp(xb @ Wt["w1"], max=SWIGLU_LIMIT)
                u = torch.clamp(xb @ Wt["w3"], min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
                h.append(F.silu(g) * u)
            h = torch.cat(h)
            H_data = {"H": h.T @ h, "count": h.shape[0], "finalized": False}
            del h
        else:
            H_data = {"H": cap["H"].clone().to(DEV), "count": cap["count"],
                      "finalized": False}
        sd = SharedDomain(Q, W, H_data, 2, SEED0 + 555)
        gen = torch.Generator(device=DEV).manual_seed(SEED0)
        tiles = sample_tiles(sd.W_reg, perm, args.tiles, gen)
        del sd

        res = dict(tensor=name, layer=args.layer, expert=args.expert,
                   n_tiles=args.tiles)

        # anchors
        for K in (2, 3, 4):
            res[f"ext_k{K}"] = round(rel(ext_quant(Q, tiles, K), tiles), 5)
        res["ext_2stage"] = round(rel(ext_two_stage(Q, tiles, 2, 2), tiles), 5)

        # torch controls (free-init framework)
        t0 = time.time()
        w2s = tr2.encode_lam(tiles, tbl_mul1, tbl_mul1, 0.0)
        res["torch_k2"] = round(rel(tbl_mul1[w2s], tiles), 5)
        w4s = tr4.encode_lam(tiles, tbl_mul1, tbl_mul1, 0.0)
        res["torch_k4"] = round(rel(tbl_mul1[w4s], tiles), 5)
        base_t = tbl_mul1[w2s]
        resid = tiles - base_t
        s0 = (Q.codebook_scale / resid.square().mean().sqrt()).item()
        best = None
        for g in (0.7, 0.85, 1.0, 1.15, 1.3):
            wd = tr2.encode_lam(resid * (s0 * g), tbl_mul1, tbl_mul1, 0.0)
            r = rel(base_t + tbl_mul1[wd] / (s0 * g), tiles)
            best = r if best is None or r < best else best
        res["torch_2stage"] = round(best, 5)
        res["t_controls_s"] = round(time.time() - t0, 1)

        # nested grid
        nested = []
        for a in alphas:
            v_full = v_base_tbl + a * tbl_mcg
            for lam in lams:
                t0 = time.time()
                wn = tr4.encode_lam(tiles, v_base_tbl, v_full, lam)
                d_full = rel(v_full[wn], tiles)
                d_base = rel(v_base_tbl[wn], tiles)
                nested.append(dict(alpha=a, lam=lam,
                                   d_full=round(d_full, 5),
                                   d_base=round(d_base, 5),
                                   t_s=round(time.time() - t0, 1)))
                print(f"  {name} nested a={a} lam={lam}: "
                      f"full={d_full:.4f} base={d_base:.4f}", flush=True)
        res["nested"] = nested

        print(f"== {name}: ext k2/k4={res['ext_k2']}/{res['ext_k4']} "
              f"2stage(ext/torch)={res['ext_2stage']}/{res['torch_2stage']} "
              f"torch k2/k4={res['torch_k2']}/{res['torch_k4']}", flush=True)
        out_rows.append(res)
        torch.cuda.empty_cache()

    path = f"{RESULTS}/d4_nested_L{args.layer}_e{args.expert}.json"
    with open(path, "w") as f:
        json.dump(dict(rows=out_rows, lams=lams, alphas=alphas), f, indent=1)
    print("wrote", path, flush=True)

    # GO/NO-GO summary
    for res in out_rows:
        k2, k4 = res["torch_k2"], res["torch_k4"]
        ok = [n for n in res["nested"]
              if n["d_full"] <= 1.03 * k4 and n["d_base"] <= 1.03 * k2]
        best_full = min(res["nested"], key=lambda n: n["d_full"])
        print(f"{res['tensor']}: GO-points={len(ok)} "
              f"(kryterium: full<={1.03 * k4:.4f} i base<={1.03 * k2:.4f}); "
              f"best_full={best_full['d_full']} @ a={best_full['alpha']} "
              f"lam={best_full['lam']} (base tam: {best_full['d_base']})")


if __name__ == "__main__":
    main()
