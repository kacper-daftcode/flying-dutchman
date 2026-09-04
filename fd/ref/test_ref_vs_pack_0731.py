"""Layer-2 fleet gate: CPU oracle vs ext on the REAL 0731 packs
([Y] 2026-08-07, charter step 2 — the "zielone na packach 0731" half;
the K223 half runs on the Sinter side against the same oracle).

Per sampled tensor (base 3INST rungs + delta MUL1 rungs):
  decode : oracle reconstruct vs ext.reconstruct        BIT-EXACT/NaN-class
  chain  : oracle fp32 dequant vs GPU fp32 dequant      rel <= 2e-6
           (both are fp32 implementations of the same chain; the oracle
           float64 anchor rel is reported for documentation)

Run (container with /basepack + /delta-pack mounted,
PYTHONPATH=/fd/fd/tools:/fd/fd/ref, EXL3_REPO=/fd):
  python3 test_ref_vs_pack_0731.py --layer 0 --experts 0,1 \
      [--out /poc/results/layer2]
"""
from __future__ import annotations

import argparse
import json
import os
import re

import sys
from pathlib import Path

# exl3_cpu_ref is same-dir; the ext stub-loader lives in fd/tools.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import numpy as np
import torch
from safetensors import safe_open

from exl3_cpu_ref import bit_exact_nanclass, dequant, rel_band, reconstruct
from exl3_import import load_exl3

DEV = "cuda:0"
CHAIN_GATE = 2e-6


def gpu_dequant(Q, ext, tr, suh, svh, K, cb):
    trd = tr.to(DEV)
    w = torch.empty(trd.shape[0] * 16, trd.shape[1] * 16, dtype=torch.half,
                    device=DEV)
    ext.reconstruct(w, trd, K, cb == 1, cb == 2)
    wb = Q.preapply_had_l(w.float(), Q.had_k) * suh.to(DEV).float().unsqueeze(1)
    wb = Q.preapply_had_r(wb, Q.had_n) * svh.to(DEV).float().unsqueeze(0)
    return w.cpu().numpy(), wb.cpu().numpy()


def tensor_cases(f, experts, cb, max_per_expert=None):
    """Yield (name, K, cb) for every e{E}.*.k*[.trellis] of the experts."""
    pat = re.compile(r"^e(\d+)\.(\w+)\.(?:kd|dk|k)(\d+)\.trellis$")
    for key in sorted(f.keys()):
        m = pat.match(key)
        if not m or int(m.group(1)) not in experts:
            continue
        yield key[:-len(".trellis")], int(m.group(3)), cb


def run_pack(Q, ext, path, experts, cb, results, tag):
    with safe_open(path, framework="pt") as f:
        for base, K, cb_ in tensor_cases(f, experts, cb):
            tr = f.get_tensor(f"{base}.trellis")
            suh = f.get_tensor(f"{base}.suh")
            svh = f.get_tensor(f"{base}.svh")
            w_gpu, wb_gpu = gpu_dequant(Q, ext, tr, suh, svh, K, cb_)
            w_cpu = reconstruct(tr.numpy(), K, cb_)
            dec = bit_exact_nanclass(w_cpu, w_gpu)
            wb32 = dequant(tr.numpy(), suh.numpy(), svh.numpy(), K, cb_,
                           dtype=np.float32)
            wb64 = dequant(tr.numpy(), suh.numpy(), svh.numpy(), K, cb_,
                           dtype=np.float64)
            rel_gpu = rel_band(wb_gpu.astype(np.float64), wb64)
            rel_x = rel_band(wb32.astype(np.float64),
                             wb_gpu.astype(np.float64))
            ok = dec["pass"] and rel_x <= CHAIN_GATE
            results.append({
                "pack": tag, "tensor": base, "K": K, "cb": cb_,
                "decode": dec, "chain_rel_cpu32_vs_gpu32": rel_x,
                "chain_rel_gpu32_vs_anchor64": rel_gpu, "pass": ok})
            print(f"[{tag}] {base} k{K} cb{cb_}: decode "
                  f"{'PASS' if dec['pass'] else 'FAIL'} "
                  f"({dec['mismatch']} bad/{dec['total']}), chain rel "
                  f"{rel_x:.2e} (anchor {rel_gpu:.2e}) -> "
                  f"{'PASS' if ok else 'FAIL'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--experts", default="0,1")
    ap.add_argument("--base-dir", default="/basepack")
    ap.add_argument("--delta-dir", default="/delta-pack")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    experts = [int(e) for e in args.experts.split(",")]
    Q, ext = load_exl3()

    results = []
    base = f"{args.base_dir}/exl3-l{args.layer:02d}.safetensors"
    run_pack(Q, ext, base, experts, 0, results, "base-3inst")
    for cand in (f"exl3-delta-l{args.layer:02d}.safetensors",
                 f"exl3-l{args.layer:02d}.safetensors"):
        delta = f"{args.delta_dir}/{cand}"
        if os.path.exists(delta):
            run_pack(Q, ext, delta, experts, 2, results, "delta-mul1")
            break
    else:
        print(f"WARN: no delta pack for layer {args.layer} in "
              f"{args.delta_dir}", flush=True)

    overall = all(r["pass"] for r in results)
    summary = {"layer": args.layer, "experts": experts,
               "tensors": len(results), "pass": overall,
               "chain_gate": CHAIN_GATE,
               "worst_chain_rel": max(
                   (r["chain_rel_cpu32_vs_gpu32"] for r in results),
                   default=None),
               "results": results}
    print(json.dumps({k: v for k, v in summary.items()
                      if k != "results"}, indent=1))
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        with open(f"{args.out}/pack0731_L{args.layer:02d}.json", "w") as f:
            json.dump(summary, f, indent=1)
    raise SystemExit(0 if overall else 1)


if __name__ == "__main__":
    main()
