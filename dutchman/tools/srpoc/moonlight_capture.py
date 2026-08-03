"""Item-14 step 1 ([P] 2026-08-03): capture per-MoE-layer H + x samples
for Moonlight-16B-A3B (DeepseekV3 arch, n_group=1) via HF forward
hooks — the full-precision-master analogue of the DS4 capture rig.

Corpus mirrors capture_hidden: internal corpus_coding.json + internal
*.md docs, chunked to <=2048 tokens, prefill-only. Output format is
sr_poc-compatible: H_layer{NN}.pt {"H": sum xx^T fp32, "count": N},
x_layer{NN}.pt fp16 [cap, H] — NN = MoE ordinal (transformer layer
NN + first_k_dense_replace).

Run (container: /model = Moonlight, /corpus = vllm-moet/internal ro,
/capture = output rw):
    python3 moonlight_capture.py [--max-chunks N] [--sample-cap 24576]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import torch

DEV = "cuda:0"


def build_corpus(tok, max_chunks: int) -> list[torch.Tensor]:
    texts = list(json.load(open("/corpus/corpus_coding.json")))
    for p in sorted(glob.glob("/corpus/*.md")):
        try:
            texts.append(open(p).read())
        except OSError:
            pass
    chunks = []
    for t in texts:
        ids = tok(t, return_tensors="pt",
                  add_special_tokens=False).input_ids[0]
        for i in range(0, len(ids), 2048):
            c = ids[i:i + 2048]
            if len(c) >= 64:
                chunks.append(c)
    return chunks[:max_chunks] if max_chunks else chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-chunks", type=int, default=0)
    ap.add_argument("--sample-cap", type=int, default=24576)
    ap.add_argument("--out", default="/capture")
    args = ap.parse_args()
    torch.set_grad_enabled(False)

    # the checkpoint's remote modeling code targets an older transformers;
    # shim the removed import_utils symbols it references (fx/tpu probes
    # are feature gates — False is the safe answer on this rig)
    import transformers.utils.import_utils as _iu
    import transformers.utils as _u
    for _name in ("is_torch_fx_available", "is_torch_tpu_available"):
        for _mod in (_iu, _u):
            if not hasattr(_mod, _name):
                setattr(_mod, _name, lambda *a, **k: False)

    from transformers import (AutoConfig, AutoModelForCausalLM,
                              AutoTokenizer)
    tok = AutoTokenizer.from_pretrained("/model", trust_remote_code=True)
    cfg = AutoConfig.from_pretrained("/model", trust_remote_code=True)
    raw = json.load(open("/model/config.json"))
    if raw.get("rope_scaling") is None:
        # newer transformers INJECT a normalized rope_scaling dict
        # ({"rope_type": ...}); the checkpoint's remote code branches on
        # its mere presence and then requires legacy keys — restore the
        # raw None so plain RoPE is used (max_pos 8192, no scaling).
        cfg.rope_scaling = None
    elif isinstance(cfg.rope_scaling, dict) and "type" not in cfg.rope_scaling:
        cfg.rope_scaling["type"] = cfg.rope_scaling.get("rope_type", "yarn")
    model = AutoModelForCausalLM.from_pretrained(
        "/model", config=cfg, torch_dtype=torch.float32,
        trust_remote_code=True, attn_implementation="eager").to(DEV)
    model.eval()

    moe_layers = [(li, l) for li, l in enumerate(model.model.layers)
                  if "MoE" in type(l.mlp).__name__]
    print(f"MoE layers: {len(moe_layers)} "
          f"(transformer idx {moe_layers[0][0]}..{moe_layers[-1][0]})")
    H_dim = model.config.hidden_size
    n = len(moe_layers)
    Hs = [torch.zeros(H_dim, H_dim, dtype=torch.float32, device=DEV)
          for _ in range(n)]
    counts = [0] * n
    xs: list[list[torch.Tensor]] = [[] for _ in range(n)]
    stored = [0] * n

    def mk_hook(ord_i):
        def hook(module, inputs):
            x = inputs[0].reshape(-1, H_dim)
            xf = x.float()
            Hs[ord_i] += xf.T @ xf
            counts[ord_i] += x.shape[0]
            room = args.sample_cap - stored[ord_i]
            if room > 0:
                take = x[:room].to(torch.float16).cpu()
                xs[ord_i].append(take)
                stored[ord_i] += take.shape[0]
        return hook

    handles = [l.mlp.register_forward_pre_hook(mk_hook(i))
               for i, (_li, l) in enumerate(moe_layers)]

    chunks = build_corpus(tok, args.max_chunks)
    total = sum(len(c) for c in chunks)
    print(f"{len(chunks)} chunks, {total} tokens")
    t0 = time.time()
    for i, c in enumerate(chunks):
        # prefill-only; use_cache=False sidesteps the remote code's
        # legacy DynamicCache path (removed in newer transformers)
        model(c.unsqueeze(0).to(DEV), use_cache=False)
        if (i + 1) % 20 == 0:
            print(f"[{i + 1}/{len(chunks)}] {time.time() - t0:.0f}s",
                  flush=True)
    for h in handles:
        h.remove()

    os.makedirs(args.out, exist_ok=True)
    for i in range(n):
        torch.save({"H": Hs[i].cpu(), "count": counts[i]},
                   f"{args.out}/H_layer{i:02d}.pt")
        torch.save(torch.cat(xs[i]), f"{args.out}/x_layer{i:02d}.pt")
    with open(f"{args.out}/mapping.json", "w") as f:
        json.dump(dict(moe_ordinal_to_transformer_layer={
            i: li for i, (li, _l) in enumerate(moe_layers)},
            tokens=total, chunks=len(chunks)), f, indent=1)
    print(f"wrote {n} layers -> {args.out}")


if __name__ == "__main__":
    main()
