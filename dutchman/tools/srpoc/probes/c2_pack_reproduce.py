"""C2 (charter §12.2): does the current FD checkout byte-reproduce the
EXISTING 0731 base pack? ([Y] 2026-08-07)

Unlike batch_parity_ab.py (in-process scalar-vs-batch A/B), this cell
compares the scalar rebuild against the SHIPPED artifact
(/basepack/exl3-l{NN}.safetensors + manifest): default path, flag unset.
A PASS closes C2 for real and additionally certifies that the [P]
builder reconstruction (build_base_pack.py, 2026-08-02) reproduces packs
built by the original lost script. A FAIL is the documentation the cell
exists for (env/version drift between the original build and today's
checkout).

Run (srpoc container + /basepack mount, both probe files in the CWD):
  python3 c2_pack_reproduce.py --layer 0 --experts 8
"""
from __future__ import annotations

import argparse
import json
import os

import torch
from safetensors import safe_open

from exl3_import import load_exl3
from batch_parity_ab import load_layer_inputs, scalar_arm, warmup
from build_base_pack import W13_KS, W2_KS, det_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--experts", type=int, default=8)
    ap.add_argument("--pack-dir", default="/basepack")
    ap.add_argument("--out", default="/poc/results/batch_ab")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    os.environ.pop("FD_RNG_EXACT_BATCH", None)   # default path (C2 = flag off)

    pack_path = os.path.join(args.pack_dir,
                             f"exl3-l{args.layer:02d}.safetensors")
    man_path = os.path.join(args.pack_dir,
                            f"exl3-l{args.layer:02d}.manifest.json")
    with open(man_path) as f:
        manifest = json.load(f)

    Q, _ext = load_exl3()
    experts = list(range(args.experts))
    H13_sum, count, xs = load_layer_inputs(args.layer)
    warmup(Q)
    rebuilt, t_quant = scalar_arm(Q, args.layer, experts, H13_sum, count, xs)

    mismatches, seed_mismatches, checked = [], [], 0
    with safe_open(pack_path, framework="pt", device="cpu") as pf:
        for e in experts:
            for proj, Ks in (("w1", W13_KS), ("w3", W13_KS), ("w2", W2_KS)):
                for K in Ks:
                    base = f"e{e}.{proj}.k{K}"
                    m_seed = manifest["meta"].get(base, {}).get("seed")
                    if m_seed != det_seed(args.layer, e, proj, K):
                        seed_mismatches.append(base)
                    for field in ("trellis", "suh", "svh"):
                        ref = pf.get_tensor(f"{base}.{field}")
                        got = rebuilt[base][field]
                        checked += 1
                        if ref.shape != got.shape:
                            mismatches.append({"tensor": base, "field": field,
                                               "bad": "shape"})
                        elif not torch.equal(ref, got):
                            mismatches.append({"tensor": base, "field": field,
                                               "bad": int((ref != got).sum())})

    verdict = {
        "cell": "C2",
        "layer": args.layer, "experts": args.experts,
        "fields_checked": checked,
        "parity_vs_shipped_pack": "PASS" if not mismatches else "FAIL",
        "mismatches": mismatches[:20],
        "seed_mismatches": seed_mismatches[:10],
        "pack": pack_path,
        "pack_source": manifest.get("source"),
        "t_quant_s": round(t_quant, 2),
        "gpu": torch.cuda.get_device_name(0),
        "fd_sha": os.environ.get("FD_SHA", "unknown"),
        "note": "scalar rebuild, FD_RNG_EXACT_BATCH unset (default); "
                "compares against the shipped 0731 artifact bytes",
    }
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out,
                        f"c2_L{args.layer:02d}_E{args.experts}.json")
    with open(path, "w") as f:
        json.dump(verdict, f, indent=1)
    print(json.dumps(verdict, indent=1))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
