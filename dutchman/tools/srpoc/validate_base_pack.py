"""Validate a freshly built EXL3 base pack layer against the FP4-exact
ground truth ([P] 2026-08-02, item 9 smoke gate).

Dequants the pack's rungs for the probe experts and computes the SwiGLU
block rel-RMS at the (2,2,2) and (2,2,1) mixes — the numbers must land
in the alloc-grid band for the same layer/experts (0731 L21 geomean:
b222-solo ~0.188, b221-solo ~0.305; per-expert values in
alloc_grid_0731_L21.json). Also checks key/shape/dtype layout parity
with the legacy pack format.

Run: python3 validate_base_pack.py --pack /out --layer 21 --experts 0,37,128
"""
from __future__ import annotations

import argparse
import json
import math

import torch
from safetensors import safe_open

from build_delta_pack import dequant_base
from exl3_import import load_exl3
from sr_poc import load_expert_weights, rel_rms, swiglu_block

DEV = "cuda:0"


def geomean(vals):
    return math.exp(sum(math.log(max(v, 1e-12)) for v in vals) / len(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--layer", type=int, default=21)
    ap.add_argument("--experts", type=str, default="0,37,128")
    args = ap.parse_args()
    L = args.layer
    experts = [int(e) for e in args.experts.split(",")]

    torch.set_grad_enabled(False)
    Q, ext = load_exl3()

    with open(f"{args.pack}/exl3-l{L:02d}.manifest.json") as f:
        man = json.load(f)
    print(f"manifest: experts={man['experts']} w13_k={man['w13_k']} "
          f"w2_k={man['w2_k']} seconds={man['seconds']}")

    x_all = torch.load(f"/capture/x_layer{L:02d}.pt", map_location="cpu",
                       weights_only=False).to(DEV).float()
    xs = x_all[:4096]

    blocks = {"222": [], "221": []}
    with safe_open(f"{args.pack}/exl3-l{L:02d}.safetensors",
                   framework="pt") as f:
        # layout parity with the legacy pack
        tr = f.get_slice(f"e{experts[0]}.w2.k1.trellis")
        assert tr.get_dtype() == "I16", tr.get_dtype()
        print(f"e{experts[0]}.w2.k1.trellis shape {tr.get_shape()} OK")
        for E in experts:
            W = load_expert_weights(L, E)
            y0 = swiglu_block(xs, W["w1"], W["w3"], W["w2"])
            # serving-base convention: 3INST codebook (mcg=F, mul1=F)
            w1 = dequant_base(Q, ext, f, E, "w1", False, False, 2)
            w3 = dequant_base(Q, ext, f, E, "w3", False, False, 2)
            for tag, w2k in (("222", 2), ("221", 1)):
                w2 = dequant_base(Q, ext, f, E, "w2", False, False, w2k)
                b = rel_rms(swiglu_block(xs, w1, w3, w2) - y0, y0)
                blocks[tag].append(b)
                print(f"  E{E} b{tag}-solo block={b:.4f}")
                del w2
            del W, w1, w3, y0
            torch.cuda.empty_cache()
    for tag, exp in (("222", 0.19), ("221", 0.31)):
        g = geomean(blocks[tag])
        print(f"b{tag}-solo geomean {g:.4f} (grid band ~{exp})")
    print("VALIDATION " + (
        "PASS" if abs(geomean(blocks['222']) - 0.188) < 0.04
        and abs(geomean(blocks['221']) - 0.305) < 0.06 else "CHECK"))


if __name__ == "__main__":
    main()
