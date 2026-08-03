"""[R] 2026-08-03: per-MoE-layer H + x capture for Qwen3.6-35B-A3B
(qwen3_5_moe, native transformers >= 5.9 — no remote-code shims), the
third weight family for the calibrated-trellis-vs-FP4 comparison and
the first with an OFFICIAL NVIDIA NVFP4 (modelopt) release to compare
against (see qwen36_grid.py).

Runs on the HOST (the serving image's transformers predates
qwen3_5_moe); bf16 eager prefill — the checkpoint's native dtype, and
H/x statistics accumulate in fp32 like the production 0731 capture.
Corpus mirrors moonlight_capture: internal corpus_coding.json +
internal *.md, chunked to <=2048 tokens, prefill-only. Output is
sr_poc-compatible: H_layer{NN}.pt {"H": sum xx^T fp32, "count": N},
x_layer{NN}.pt fp16 [cap, H]. All 40 layers are MoE, so MoE ordinal ==
transformer layer index (mapping.json still emitted).

Run (bare-host process = GPU claim per ledger protocol):
    CUDA_VISIBLE_DEVICES=5 python3 qwen36_capture.py \
        --model /root/models/qwen36-35b-a3b \
        --corpus-dir /workspace/vllm-moet/internal \
        --out /root/qwen36-capture [--max-chunks 100]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import torch

DEV = "cuda:0"


def build_corpus(tok, corpus_dir: str, max_chunks: int) -> list[torch.Tensor]:
    texts = list(json.load(open(f"{corpus_dir}/corpus_coding.json")))
    for p in sorted(glob.glob(f"{corpus_dir}/*.md")):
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
    ap.add_argument("--model", default="/root/models/qwen36-35b-a3b")
    ap.add_argument("--corpus-dir", default="/workspace/vllm-moet/internal")
    ap.add_argument("--max-chunks", type=int, default=0)
    ap.add_argument("--sample-cap", type=int, default=24576)
    ap.add_argument("--out", default="/root/qwen36-capture")
    args = ap.parse_args()
    torch.set_grad_enabled(False)

    import transformers
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    cls = getattr(transformers, "Qwen3_5MoeForConditionalGeneration", None) \
        or transformers.AutoModelForCausalLM
    model = cls.from_pretrained(args.model, dtype=torch.bfloat16,
                                device_map={"": DEV})
    model.eval()

    core = model.model
    core = getattr(core, "language_model", core)
    moe_layers = [(li, l) for li, l in enumerate(core.layers)
                  if hasattr(l.mlp, "experts")]
    print(f"MoE layers: {len(moe_layers)} "
          f"(transformer idx {moe_layers[0][0]}..{moe_layers[-1][0]})")
    H_dim = model.config.text_config.hidden_size \
        if hasattr(model.config, "text_config") else model.config.hidden_size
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

    chunks = build_corpus(tok, args.corpus_dir, args.max_chunks)
    total = sum(len(c) for c in chunks)
    print(f"{len(chunks)} chunks, {total} tokens")
    t0 = time.time()
    for i, c in enumerate(chunks):
        model(input_ids=c.unsqueeze(0).to(DEV), use_cache=False)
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
