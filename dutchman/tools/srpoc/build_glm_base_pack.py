"""GLM-5.2 EXL3 serving base pack builder ([X] 2026-08-07) — the DS4
build_base_pack recipe on the GLM master: per routed expert quantize
    w1 @ K2, w3 @ K2   (shared per-layer Hessian from /capture)
    w2 @ K1, K2, K3    (per-expert Hessian from real SwiGLU intermediates,
                        8192 captured tokens)
into keys e{E}.{proj}.k{K}.{trellis|suh|svh} — 3INST base codebook
(pack-v3 law: 3INST base + MUL1 delta).

GLM deltas vs the DS4 builder:
  - master = official FP8 (charter 13.1), block-128 dequant via glm_loader
  - checkpoint keys model.layers.{L}.mlp.experts.{E}.{gate,up,down}_proj
  - SwiGLU has NO clamp (glm_loader.swiglu_h)
  - capture files are MoE-ordinal-numbered (mapping.json)
  - manifests carry charter-12.3 provenance (master+capture+quantizer+
    image+SKU) — the SKU-pinning lesson

Run (container: /model = GLM-5.2-FP8 master, /capture = glm52-capture,
/out = pack dir, PYTHONPATH=/poc, EXL3_REPO=/fd):
    python3 build_glm_base_pack.py --layers 3-27 --out /out
Layer numbers are TRANSFORMER indices (MoE: 3..77).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import torch
from safetensors.torch import save_file

from build_base_pack import W2_KS, W13_KS, det_seed, parse_layers, qa_3inst
from exl3_import import load_exl3
from glm_loader import (capture_ordinal, load_expert_weights, n_experts,
                        provenance, swiglu_h)

DEV = "cuda:0"
H2_TOKENS = 8192


def build_layer(Q, layer: int, out_dir: str) -> None:
    t_start = time.time()
    o = capture_ordinal(layer)
    cap = torch.load(f"/capture/H_layer{o:02d}.pt", map_location="cpu",
                     weights_only=False)
    H13_sum, count = cap["H"], cap["count"]
    x_all = torch.load(f"/capture/x_layer{o:02d}.pt", map_location="cpu",
                       weights_only=False).to(DEV).float()
    xs = x_all[:H2_TOKENS]
    E = n_experts(layer)

    # One shared, finalized Hessian dict for ALL w1/w3 of the layer
    # (finalized on first use, L reused — the sr_poc direct-anchor idiom).
    H13_data = {"H": H13_sum.clone().to(DEV), "count": count,
                "finalized": False}

    tensors: dict[str, torch.Tensor] = {}
    meta: dict[str, dict] = {}

    for e in range(E):
        W = load_expert_weights(layer, e)
        h = swiglu_h(xs, W["w1"], W["w3"])          # GLM: no clamp
        H2_data = {"H": (h.T @ h), "count": h.shape[0], "finalized": False}
        del h

        jobs = ([("w1", K, H13_data) for K in W13_KS]
                + [("w3", K, H13_data) for K in W13_KS]
                + [("w2", K, H2_data) for K in W2_KS])
        for proj, K, H_data in jobs:
            seed = det_seed(layer, e, proj, K)
            wq, perr, pk = Q.quantize_exl3(
                W[proj].clone(), H_data, qa_3inst(K, seed), False)
            base = f"e{e}.{proj}.k{K}"
            tensors[f"{base}.trellis"] = pk["trellis"].to("cpu", torch.int16)
            tensors[f"{base}.suh"] = pk["suh"].cpu()
            tensors[f"{base}.svh"] = pk["svh"].cpu()
            meta[base] = {"proxy_err": float(perr), "seed": seed}
            del wq, pk
        del W, H2_data
        if (e + 1) % 16 == 0:
            el = (time.time() - t_start) / 60
            eta = el / (e + 1) * (E - e - 1)
            print(f"[L{layer:02d}] {e + 1}/{E} experts {el:.1f}min "
                  f"ETA {eta:.0f}min", flush=True)
        torch.cuda.empty_cache()

    path = os.path.join(out_dir, f"exl3-l{layer:02d}.safetensors")
    save_file(tensors, path)
    cap_sha = {}
    for tag in (f"H_layer{o:02d}.pt", f"x_layer{o:02d}.pt"):
        hh = hashlib.sha256()
        with open(f"/capture/{tag}", "rb") as f:
            for b in iter(lambda: f.read(1 << 22), b""):
                hh.update(b)
        cap_sha[tag] = hh.hexdigest()
    manifest = {
        "layer": layer, "moe_ordinal": o, "experts": E,
        "w13_k": list(W13_KS), "w2_k": list(W2_KS),
        "h13": "capture/H_layer (per-layer, real x)",
        "h2": f"per-expert, real x through real w1/w3, {H2_TOKENS} tokens, "
              "glm swiglu (no clamp)",
        "source": "zai-org/GLM-5.2-FP8 fp8-block dequant",
        "codebook": "3inst",
        "provenance": provenance(dict(capture_sha256=cap_sha)),
        "seconds": round(time.time() - t_start, 1),
        "meta": meta,
    }
    with open(os.path.join(out_dir, f"exl3-l{layer:02d}.manifest.json"),
              "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"[L{layer:02d}] DONE {time.time() - t_start:.0f}s -> {path}",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", required=True,
                    help="transformer indices, e.g. 3-27 or 40")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    Q, _ext = load_exl3()
    os.makedirs(args.out, exist_ok=True)
    for layer in parse_layers(args.layers):
        done = os.path.join(args.out, f"exl3-l{layer:02d}.manifest.json")
        if os.path.exists(done):
            print(f"[L{layer:02d}] manifest exists, skip", flush=True)
            continue
        build_layer(Q, layer, args.out)


if __name__ == "__main__":
    main()
