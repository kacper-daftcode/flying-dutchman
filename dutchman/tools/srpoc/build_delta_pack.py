"""Delta-pack builder (pack v3 smoke): per-expert EXL3 residual tensors on
top of the existing base pack, using the PoC-winning construction —
INDEPENDENT residual quantization (fresh regularize/sv/g_scale per tensor,
own sidecars) of (W_fp4 - dequant(base)) with the same calibrated Hessians
as the base pack (per-layer real H for w13; per-expert generated H for w2).

Output: exl3-delta-l{L}.safetensors with keys e{E}.{w1|w2|w3}.dk{K}.{trellis|
suh|svh} + a manifest binding the delta to the exact base pack build (SHA256)
— the ABI rule from the design doc.

Runs in the m-delta-pack container: /basepack = exl3-packs-ds4 (ro),
/model = checkpoint (ro), /capture = H+x (ro), /out = delta pack dir,
/poc = this dir.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from exl3_import import load_exl3
from sr_poc import (DEV, SWIGLU_LIMIT, dequant_fp4, load_ckpt_tensor,
                    load_expert_weights, qa_base, rel_rms, swiglu_block)

BASEPACK = "/basepack"
OUT = "/out"


def sha256_file(path: str, chunk=1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def detect_codebook(Q, ext, f, W_fp4: torch.Tensor, expert: int) -> tuple[bool, bool]:
    """Base pack stores no mcg/mul1 markers; detect by reconstruction error
    (correct codebook -> ~0.29 rel at K2, wrong -> ~1.0+)."""
    tr = f.get_tensor(f"e{expert}.w1.k2.trellis").to(DEV)
    suh = f.get_tensor(f"e{expert}.w1.k2.suh").to(DEV)
    svh = f.get_tensor(f"e{expert}.w1.k2.svh").to(DEV)
    best = None
    for mcg, mul1 in ((False, False), (True, False), (False, True)):
        w = torch.empty(tr.shape[0] * 16, tr.shape[1] * 16, dtype=torch.half,
                        device=DEV)
        ext.reconstruct(w, tr, 2, mcg, mul1)
        wb = Q.preapply_had_l(w.float(), Q.had_k) * suh.float().unsqueeze(1)
        wb = Q.preapply_had_r(wb, Q.had_n) * svh.float().unsqueeze(0)
        err = rel_rms(wb - W_fp4, W_fp4)
        print(f"  codebook probe mcg={mcg} mul1={mul1}: rel={err:.4f}")
        if best is None or err < best[0]:
            best = (err, mcg, mul1)
    assert best[0] < 0.5, f"no codebook reconstructs the base pack (best {best[0]:.3f})"
    return best[1], best[2]


def dequant_base(Q, ext, f, expert: int, wn: str, mcg: bool, mul1: bool,
                 k_base: int = 2) -> torch.Tensor:
    tr = f.get_tensor(f"e{expert}.{wn}.k{k_base}.trellis").to(DEV)
    suh = f.get_tensor(f"e{expert}.{wn}.k{k_base}.suh").to(DEV)
    svh = f.get_tensor(f"e{expert}.{wn}.k{k_base}.svh").to(DEV)
    w = torch.empty(tr.shape[0] * 16, tr.shape[1] * 16, dtype=torch.half,
                    device=DEV)
    ext.reconstruct(w, tr, k_base, mcg, mul1)
    wb = Q.preapply_had_l(w.float(), Q.had_k) * suh.float().unsqueeze(1)
    wb = Q.preapply_had_r(wb, Q.had_n) * svh.float().unsqueeze(0)
    return wb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=21)
    ap.add_argument("--kd", type=int, default=2)
    # [P] 2026-08-02, item 9 (1.67 track): per-projection delta K and the
    # base w2 rung. The winning allocation (P_ALLOC_GRID rounds 2-3) is
    # base (2,2,1) + delta (2,2,3): --base-w2k 1 --kd13 2 --kd2 3.
    # Defaults reproduce the legacy uniform behavior exactly.
    ap.add_argument("--kd13", type=int, default=None,
                    help="delta K for w1/w3 (default: --kd)")
    ap.add_argument("--kd2", type=int, default=None,
                    help="delta K for w2 (default: --kd)")
    ap.add_argument("--base-w2k", type=int, default=2,
                    help="base pack rung for w2 dequant (w13 is always k2)")
    ap.add_argument("--experts", type=str, default="all")
    ap.add_argument("--validate-every", type=int, default=64)
    args = ap.parse_args()
    L, Kd = args.layer, args.kd
    kd13 = args.kd13 if args.kd13 is not None else Kd
    kd2 = args.kd2 if args.kd2 is not None else Kd
    base_w2k = args.base_w2k
    experts = list(range(256)) if args.experts == "all" \
        else [int(e) for e in args.experts.split(",")]

    torch.set_grad_enabled(False)
    Q, ext = load_exl3()
    os.makedirs(OUT, exist_ok=True)

    base_file = f"{BASEPACK}/exl3-l{L:02d}.safetensors"
    base_sha = sha256_file(base_file)
    print(f"base pack {base_file} sha256={base_sha[:16]}…")

    cap = torch.load(f"/capture/H_layer{L:02d}.pt", map_location="cpu",
                     weights_only=False)
    H13_sum, count = cap["H"], cap["count"]
    x_all = torch.load(f"/capture/x_layer{L:02d}.pt", map_location="cpu",
                       weights_only=False).to(DEV).float()

    out_tensors: dict[str, torch.Tensor] = {}
    base_variant = "k2" if base_w2k == 2 else f"w13k2+w2k{base_w2k}"
    manifest = dict(layer=L, kd=Kd, kd13=kd13, kd2=kd2, base_w2k=base_w2k,
                    base_pack=os.path.basename(base_file),
                    base_pack_sha256=base_sha, base_variant=base_variant,
                    construction="independent-residual (PoC 2026-07-30, "
                                 "session M: beats shared-domain; ICM none)",
                    # codebook == base_codebook (detected from the base pack,
                    # used for base dequant here); the DELTA streams are
                    # quantized with MUL1 (qa_base sets mul1=True) — runtime
                    # mgemm must select cb by stream (parity-test lesson).
                    codebook=None, base_codebook=None, delta_codebook="mul1",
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
            # per-expert H2 from exact w1/w3 (same recipe as the base pack)
            h = []
            for i in range(0, x_all.shape[0], 8192):
                xb = x_all[i:i + 8192]
                g = torch.clamp(xb @ Wt["w1"], max=SWIGLU_LIMIT)
                u = torch.clamp(xb @ Wt["w3"], min=-SWIGLU_LIMIT,
                                max=SWIGLU_LIMIT)
                h.append(F.silu(g) * u)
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
                # NOTE: quantize_exl3 transforms its input IN PLACE
                # (regularize) — metrics on `resid` must be taken up front.
                resid_rel = rel_rms(resid, Wt[wn])
                Hd = H13_data if wn in ("w1", "w3") else H2_data
                seed = 77000 + 1000 * L + 4 * E + ("w1", "w3", "w2").index(wn)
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
                xs, hs = x_all[:2048], None
                y0 = swiglu_block(xs, Wt["w1"], Wt["w3"], Wt["w2"])
                yb = swiglu_block(xs, recon["w1"].float(),
                                  recon["w3"].float(), recon["w2"].float())
                b = rel_rms(yb - y0, y0)
                manifest["validation"][f"e{E}"] = dict(block_rel=float(b))
                print(f"[{ei+1}/{len(experts)}] E{E} "
                      f"block(b-w2k{base_w2k}+d{kd13}{kd13}{kd2}) "
                      f"rel={b:.4f}  elapsed={time.time()-t_start:.0f}s")
            elif ei % 8 == 0:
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
