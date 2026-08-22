"""Qwen3.8-2.4T-A95B delta-pack builder (2026-08-16) — build_delta_pack
recipe on the Qwen3.8 master: independent residual quantization of
(W_master - dequant(base)) with the same calibrated Hessians as the base
pack; delta streams are MUL1 (qa_base), keys e{E}.{wn}.dk{K}.*, manifest
SHA-bound to the exact base pack file (pack-v3 ABI rule).

Production allocation (v1.8 directive, same as DS4/GLM):
    base (2,2,1) + delta (2,2,3)  ->  --base-w2k 1 --kd13 2 --kd2 3

Qwen3.8 deltas vs the GLM builder: FP8 master via qwen38_loader, 512
experts (seed family widened so (layer, expert, proj) never collides),
ordinal == transformer layer, SwiGLU without clamp, charter-12.3
provenance in the manifest.

Run (container: /basepack = qwen38 base pack (ro), /model = shard window
(ro), /capture = qwen38 capture (ro), /out = delta dir):
    python3 build_qwen38_delta_pack.py --layer 0 --base-w2k 1 --kd13 2 --kd2 3
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from build_delta_pack import detect_codebook, dequant_base, sha256_file
from exl3_import import load_exl3
from qwen38_loader import (capture_ordinal, load_expert_weights, n_experts,
                           provenance, swiglu_block, swiglu_h)
from sr_poc import qa_base, rel_rms

DEV = "cuda:0"
BASEPACK = "/basepack"
OUT = "/out"


def delta_seed(layer: int, expert: int, wn: str) -> int:
    # 512 experts: 8*E spans 0..4088 < 10000, so layers never collide
    # (the GLM family's 1000-stride collided at E >= 250).
    return 900000 + 10000 * layer + 8 * expert + ("w1", "w3", "w2").index(wn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, required=True,
                    help="transformer index (0..91)")
    ap.add_argument("--kd", type=int, default=2)
    ap.add_argument("--kd13", type=int, default=None)
    ap.add_argument("--kd2", type=int, default=None)
    ap.add_argument("--base-w2k", type=int, default=1)
    ap.add_argument("--experts", type=str, default="all")
    ap.add_argument("--validate-every", type=int, default=128)
    args = ap.parse_args()
    L, Kd = args.layer, args.kd
    kd13 = args.kd13 if args.kd13 is not None else Kd
    kd2 = args.kd2 if args.kd2 is not None else Kd
    base_w2k = args.base_w2k
    E_all = n_experts(L)
    experts = list(range(E_all)) if args.experts == "all" \
        else [int(e) for e in args.experts.split(",")]

    torch.set_grad_enabled(False)
    Q, ext = load_exl3()
    os.makedirs(OUT, exist_ok=True)

    base_file = f"{BASEPACK}/exl3-l{L:02d}.safetensors"
    base_sha = sha256_file(base_file)
    print(f"base pack {base_file} sha256={base_sha[:16]}…")

    o = capture_ordinal(L)
    cap = torch.load(f"/capture/H_layer{o:02d}.pt", map_location="cpu",
                     weights_only=False)
    H13_sum, count = cap["H"], cap["count"]
    x_all = torch.load(f"/capture/x_layer{o:02d}.pt", map_location="cpu",
                       weights_only=False).to(DEV).float()

    out_tensors: dict[str, torch.Tensor] = {}
    base_variant = "k2" if base_w2k == 2 else f"w13k2+w2k{base_w2k}"
    manifest = dict(layer=L, moe_ordinal=o, kd=Kd, kd13=kd13, kd2=kd2,
                    base_w2k=base_w2k,
                    base_pack=os.path.basename(base_file),
                    base_pack_sha256=base_sha, base_variant=base_variant,
                    construction="independent-residual (PoC 2026-07-30, "
                                 "session M: beats shared-domain; ICM none)",
                    source="Qwen/Qwen3.8-2.4T-A95B-FP8 fp8-block dequant",
                    swiglu="qwen3.8 (no clamp)",
                    codebook=None, base_codebook=None, delta_codebook="mul1",
                    provenance=provenance(),
                    tensors={}, validation={})

    t_start = time.time()
    with safe_open(base_file, framework="pt") as f:
        W0 = load_expert_weights(L, experts[0])
        mcg, mul1 = detect_codebook(Q, ext, f, W0["w1"], experts[0])
        manifest["codebook"] = "mcg" if mcg else ("mul1" if mul1 else "3inst")
        manifest["base_codebook"] = manifest["codebook"]
        del W0

        for ei, E in enumerate(experts):
            Wt = load_expert_weights(L, E)
            h = []
            for i in range(0, x_all.shape[0], 8192):
                h.append(swiglu_h(x_all[i:i + 8192], Wt["w1"], Wt["w3"]))
            h = torch.cat(h)
            H2_data = {"H": h.T @ h, "count": h.shape[0], "finalized": False}
            H13_data = {"H": H13_sum.clone().to(DEV), "count": count,
                        "finalized": False}

            recon = {}
            for wn in ("w1", "w3", "w2"):
                kb = 2 if wn in ("w1", "w3") else base_w2k
                kd = kd13 if wn in ("w1", "w3") else kd2
                Wb = dequant_base(Q, ext, f, E, wn, mcg, mul1, k_base=kb)
                resid = (Wt[wn] - Wb).contiguous()
                # quantize_exl3 transforms its input IN PLACE — metrics on
                # `resid` must be taken up front.
                resid_rel = rel_rms(resid, Wt[wn])
                Hd = H13_data if wn in ("w1", "w3") else H2_data
                seed = delta_seed(L, E, wn)
                wq_d, perr, pk = Q.quantize_exl3(
                    resid, Hd, qa_base(kd, seed), True)
                for sub, t in pk.items():
                    if sub in ("trellis", "suh", "svh"):
                        out_tensors[f"e{E}.{wn}.dk{kd}.{sub}"] = \
                            t.contiguous().cpu()
                manifest["tensors"][f"e{E}.{wn}"] = dict(
                    proxy_err=float(perr), resid_rel=float(resid_rel))
                recon[wn] = (Wb + wq_d).half()
                del Wb, resid, wq_d

            if ei % args.validate_every == 0:
                xs = x_all[:2048]
                y0 = swiglu_block(xs, Wt["w1"], Wt["w3"], Wt["w2"])
                yb = swiglu_block(xs, recon["w1"].float(),
                                  recon["w3"].float(), recon["w2"].float())
                b = rel_rms(yb - y0, y0)
                manifest["validation"][f"e{E}"] = dict(block_rel=float(b))
                print(f"[{ei+1}/{len(experts)}] E{E} "
                      f"block(b-w2k{base_w2k}+d{kd13}{kd13}{kd2}) "
                      f"rel={b:.4f}  elapsed={time.time()-t_start:.0f}s")
            elif ei % 32 == 0:
                print(f"[{ei+1}/{len(experts)}] E{E} "
                      f"elapsed={time.time()-t_start:.0f}s", flush=True)
            del Wt, recon, h, H2_data, H13_data
            if ei % 16 == 0:
                torch.cuda.empty_cache()

    out_st = f"{OUT}/exl3-delta-l{L:02d}.safetensors"
    save_file(out_tensors, out_st)
    manifest["file_sha256"] = sha256_file(out_st)
    manifest["built_s"] = round(time.time() - t_start, 1)
    with open(f"{OUT}/exl3-delta-l{L:02d}.manifest.json", "w") as fo:
        json.dump(manifest, fo, indent=1)
    sz = os.path.getsize(out_st) / 2**20
    print(f"DONE layer {L}: {len(experts)} experts, {sz:.0f} MiB, "
          f"{manifest['built_s']}s -> {out_st}")


if __name__ == "__main__":
    main()
