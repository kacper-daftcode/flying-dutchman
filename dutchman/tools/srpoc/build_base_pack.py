"""Rebuild the EXL3 serving base pack (exl3-l{NN}.safetensors + manifest)
— reconstruction of the lost exl3-ab pack builder ([P] 2026-08-02; the
original ran as __main__ and left no .pyc; format recovered from the
old pack files + moe_w2_cubit.py's loader + quantize_exl3's out_tensors).

Per layer: for every routed expert quantize
    w1 @ K2, w3 @ K2   (shared layer Hessian from /capture, finalized once)
    w2 @ K1, K2, K3    (per-expert Hessian from real SwiGLU intermediates,
                        8192 captured tokens — the old manifest's recipe)
and write keys  e{E}.{proj}.k{K}.{trellis|suh|svh}  (fp16 suh/svh,
int16 packed trellis) + a manifest carrying per-tensor proxy_err and
the deterministic seed. Matches the old pack byte-layout; only the
`source` field differs (ds4-flash-0731).

Run (container: /model = checkpoint, /capture = capture-0731,
/out = pack dir, PYTHONPATH=/fd/dutchman/tools/srpoc, EXL3_REPO=/fd):
    python3 build_base_pack.py --layers 0-14 --out /out
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from exl3_import import load_exl3
from sr_poc import SWIGLU_LIMIT, load_expert_weights

DEV = "cuda:0"
H2_TOKENS = 8192          # old manifest: "8192 tokens" for the w2 Hessian
W13_KS = (2,)
W2_KS = (1, 2, 3)


def qa_3inst(K: int, seed: int) -> dict:
    """Serving-base quant args: the pack-v3 convention is a 3INST-codebook
    BASE + MUL1 delta (moe_w2_cubit guards it; the unified dispatch decodes
    the base stream with mults slot 0). sr_poc's qa_base sets mul1=True and
    must NOT be used for base tensors — [Q] hit the same trap on the
    heat-aware packs ("3INST base resolves the codebook caveat")."""
    return {"K": K, "devices": [DEV], "seed": seed, "sigma_reg": 0.025,
            "apply_out_scales": True}


def det_seed(layer: int, expert: int, proj: str, K: int) -> int:
    pid = {"w1": 1, "w3": 3, "w2": 2}[proj]
    return (layer * 1000003 + expert * 1009 + pid * 101 + K) & 0x7FFFFFFF


def parse_layers(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def n_experts(layer: int) -> int:
    with open("/model/model.safetensors.index.json") as f:
        wm = json.load(f)["weight_map"]
    pref = f"layers.{layer}.ffn.experts."
    return 1 + max(int(k[len(pref):].split(".")[0])
                   for k in wm if k.startswith(pref))


def build_layer(Q, layer: int, out_dir: str) -> None:
    t_start = time.time()
    cap = torch.load(f"/capture/H_layer{layer:02d}.pt", map_location="cpu",
                     weights_only=False)
    H13_sum, count = cap["H"], cap["count"]
    x_all = torch.load(f"/capture/x_layer{layer:02d}.pt", map_location="cpu",
                       weights_only=False).to(DEV).float()
    xs = x_all[:H2_TOKENS]
    E = n_experts(layer)

    # One shared, finalized Hessian dict for ALL w1/w3 of the layer (same
    # input distribution; quantize_exl3 finalizes it on first use and
    # reuses L afterwards — the sr_poc direct-anchor idiom, applied
    # across experts).
    H13_data = {"H": H13_sum.clone().to(DEV), "count": count,
                "finalized": False}

    tensors: dict[str, torch.Tensor] = {}
    meta: dict[str, dict] = {}

    for e in range(E):
        W = load_expert_weights(layer, e)
        h = F.silu(torch.clamp(xs @ W["w1"], max=SWIGLU_LIMIT)) * \
            torch.clamp(xs @ W["w3"], min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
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
            tensors[f"{base}.trellis"] = pk["trellis"].to("cpu",
                                                          torch.int16)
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
    manifest = {
        "layer": layer, "experts": E,
        "w13_k": list(W13_KS), "w2_k": list(W2_KS),
        "h13": "capture/H_layer (per-layer, real x)",
        "h2": f"per-expert, real x through real w1/w3, {H2_TOKENS} tokens, "
              f"swiglu_limit={SWIGLU_LIMIT}",
        "source": "ds4-flash-0731 FP4 dequant",
        "codebook": "3inst",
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
    ap.add_argument("--layers", required=True, help="e.g. 0-14 or 21")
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
