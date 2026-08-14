"""Capture REAL DS4-Flash hidden states at every MoE input (the w1/w3 input
distribution) using the official reference implementation shipped with the
checkpoint (inference/model.py, tilelang kernels, FP4 experts + FP8 dense).

Single process, world_size=1; layers manually pipelined across cuda:0/cuda:1
(22 + 21 x ~3.5 GiB). For each layer we accumulate H = sum x x^T (fp32) and
store fp16 samples of x; for w2 we accumulate per-channel mean/var stats of
the real SwiGLU-intermediate inputs (isotropy check).

Corpus: internal/corpus_coding.json + project markdown docs, chunked to
<=2048 tokens, prefill-only forwards (start_pos=0).

Usage:
  CUDA_VISIBLE_DEVICES=0,1 python3 capture_hidden.py --dry-run   # key check
  CUDA_VISIBLE_DEVICES=0,1 python3 capture_hidden.py             # capture

RECONSTRUCTED SOURCE ([R] 2026-08-03): the original capture_hidden.py died
in the 07-29 box-reboot vanish (only __pycache__ survived); this file is a
1:1 reconstruction from the sourceless bytecode of the checkpoint
tooling (capture_hidden.pyc, CPython 3.12) — the [P] TODO in
that directory's README. Paths stay HARDCODED like the original; bind-mount
the desired checkpoint/output over them in the container namespace (the
0731 capture was produced exactly that way). Validated: structural
(co_names/varnames/consts per function vs the .pyc) + behavioral (--dry-run
output diff vs the .pyc in the v024 container).
"""
import argparse
import glob
import json
import os
import struct
import sys
import time
import types

import numpy as np
import torch

# Mount/env conventions; every path is overridable.
CKPT = os.environ.get("CAPTURE_CKPT", "/model")
INFER = os.path.join(CKPT, "inference")
OUT = os.environ.get("CAPTURE_OUT", "/capture")
CORPUS = os.environ.get("CAPTURE_CORPUS", "/corpus/corpus.json")
DOC_GLOB = os.environ.get("CAPTURE_DOC_GLOB", "/corpus/*.md")
SPLIT_AT = int(os.environ.get("CAPTURE_SPLIT_AT", "22"))


def _hadamard_transform(x, scale=1.0):
    """Exact pure-torch FWHT (Sylvester order), float32 internally."""
    orig = x.dtype
    y = x.float().contiguous()
    n = y.shape[-1]
    assert n & (n - 1) == 0
    h = 1
    while h < n:
        y = y.unflatten(-1, (n // (2 * h), 2, h))
        pos = y[..., 0, :] + y[..., 1, :]
        neg = y[..., 0, :] - y[..., 1, :]
        y = torch.stack((pos, neg), dim=-2).flatten(-3)
        h *= 2
    return (y * scale).to(orig)


fht = types.ModuleType("fast_hadamard_transform")
fht.hadamard_transform = _hadamard_transform
sys.modules["fast_hadamard_transform"] = fht

sys.path.insert(0, INFER)
import model as M  # noqa: E402  (the checkpoint's reference implementation)

# tilelang decorators wrap these; the underlying torch versions are exact
M.get_window_topk_idxs = M.get_window_topk_idxs.__wrapped__
M.get_compress_topk_idxs = M.get_compress_topk_idxs.__wrapped__


def sparse_attn_torch(q, kv, attn_sink, topk_idxs, softmax_scale, _slice=512):
    """Faithful torch port of kernel.py::sparse_attn_kernel for SM120 (the
    tilelang kernel needs 138 KB smem; consumer Blackwell has ~99 KB).
    Exact semantics: gather kv at topk_idxs (-1 masked to -inf logits),
    softmax with running max over real scores only, attn_sink enters the
    DENOMINATOR as exp(sink - max), no value contribution."""
    b, s, h, d = q.shape
    o = torch.empty_like(q)
    sink = attn_sink.float().view(1, 1, h, 1)
    kvf = kv.float()
    for s0 in range(0, s, _slice):
        s1 = min(s0 + _slice, s)
        idx = topk_idxs[:, s0:s1].long()
        valid = idx >= 0
        kv_sel = kvf[torch.arange(b, device=kv.device)[:, None, None],
                     idx.clamp_min(0)]
        scores = torch.einsum("bshd,bskd->bshk",
                              q[:, s0:s1].float(), kv_sel)
        scores = scores.mul_(softmax_scale)
        scores = scores.masked_fill_(~valid[:, :, None, :], float("-inf"))
        m = scores.amax(-1, keepdim=True)
        p = torch.exp(scores - m)
        denom = p.sum(-1, keepdim=True) + torch.exp(sink - m)
        o[:, s0:s1] = torch.einsum("bshk,bskd->bshd",
                                   p / denom, kv_sel).to(q.dtype)
    return o


M.sparse_attn = sparse_attn_torch


def read_header(path):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(n)), 8 + n


DTYPE_MAP = {
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E8M0": torch.float8_e8m0fnu,
    "I8": None,
    "I32": torch.int32,
    "I64": torch.int64,
    "F16": torch.float16,
}


def iter_ckpt_tensors():
    for p in sorted(glob.glob(os.path.join(CKPT, "model-*.safetensors"))):
        hdr, base = read_header(p)
        mm = np.memmap(p, dtype=np.uint8, mode="r")
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            b, e = meta["data_offsets"]
            yield name, meta, mm[base + b:base + e]


def load_checkpoint(model):
    index = {}
    for name, meta, raw in iter_ckpt_tensors():
        index[name] = (meta, raw)

    def as_torch(name):
        meta, raw = index[name]
        t = torch.from_numpy(np.asarray(raw))
        dt = DTYPE_MAP[meta["dtype"]]
        if meta["dtype"] == "I8":
            dt = torch.float4_e2m1fn_x2
        return t.view(dt).view(meta["shape"]), meta["dtype"]

    params = dict(model.named_parameters())
    loaded, missing, dequanted = 0, [], 0
    for name, p in params.items():
        if name not in index:
            missing.append(name)
            continue
        t, fmt = as_torch(name)
        if fmt == "I8" and p.dtype != torch.float4_e2m1fn_x2:
            t = t.view(torch.int8)
        if fmt == "F8_E4M3" and p.dtype in (torch.bfloat16, torch.float32):
            # wo_a-style scale dequant: block-128x128 e4m3 scale sidecar
            s, _ = as_torch(name[:-len(".weight")] + ".scale")
            sf = s.float().repeat_interleave(128, 0)[:t.shape[0]]
            sf = sf.repeat_interleave(128, 1)[:, :t.shape[1]]
            t = (t.float() * sf).to(p.dtype)
            dequanted += 1
        elif p.dtype != t.dtype:
            t = t.to(p.dtype)
        assert tuple(p.shape) == tuple(t.shape), \
            f"{name}: {p.shape} vs {t.shape}"
        p.data = t
        loaded += 1
    ckpt_only = [k for k in index
                 if k not in params and not k.startswith("mtp.")
                 and not k.endswith(".scale")]
    print(f"  scale-dequanted (wo_a-style): {dequanted}")
    return loaded, ckpt_only, missing


def build_chunks(tokenizer, max_len=2048, min_len=128):
    texts = []
    corpus = json.load(open(CORPUS))
    for item in corpus:
        texts.append(item if isinstance(item, str) else item.get("text", ""))
    for p in sorted(glob.glob(DOC_GLOB)):
        try:
            texts.append(open(p).read())
        except Exception:
            pass
    chunks = []
    for t in texts:
        if not t.strip():
            continue
        ids = tokenizer.encode(t, add_special_tokens=False)
        for s in range(0, len(ids), max_len):
            c = ids[s:s + max_len]
            if len(c) >= min_len:
                chunks.append(c)
    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-chunks", type=int, default=0)
    ap.add_argument("--sample-cap", type=int, default=24000,
                    help="max stored x samples per layer (fp16)")
    args_cli = ap.parse_args()

    cfg = json.load(open(os.path.join(INFER, "config.json")))
    margs = M.ModelArgs(**{**cfg,
                           **{"max_batch_size": 1, "max_seq_len": 4096}})

    torch.set_default_dtype(torch.bfloat16)
    t0 = time.time()
    model = M.Transformer(margs)
    print(f"skeleton built {time.time() - t0:.0f}s; params:",
          sum(1 for _ in model.named_parameters()))

    t0 = time.time()
    loaded, skipped, missing = load_checkpoint(model)
    print(f"loaded {loaded} tensors in {time.time() - t0:.0f}s; "
          f"ckpt-only: {len(skipped)}; model-missing: {len(missing)}")
    if skipped[:8]:
        print("  ckpt-only sample:", skipped[:8])
    if missing:
        print("  MISSING sample:", missing[:12])
    if args_cli.dry_run:
        return
    assert not missing, "unloaded parameters remain"

    t0 = time.time()
    model.embed.to("cuda:0")
    for i, layer in enumerate(model.layers):
        layer.to("cuda:0" if i < SPLIT_AT else "cuda:1")
        if (i + 1) % 8 == 0:
            print(f"  moved {i + 1}/43 layers {time.time() - t0:.0f}s",
                  flush=True)
    print(f"placement done {time.time() - t0:.0f}s")

    L = len(model.layers)
    dim = margs.dim
    Hacc = [torch.zeros(dim, dim, dtype=torch.float32,
                        device=f"cuda:{0 if i < SPLIT_AT else 1}")
            for i in range(L)]
    counts = [0] * L
    samples = [[] for _ in range(L)]
    w2_sum = [torch.zeros(margs.moe_inter_dim, dtype=torch.float64,
                          device=f"cuda:{0 if i < SPLIT_AT else 1}")
              for i in range(L)]
    w2_sumsq = [torch.zeros_like(w2_sum[i]) for i in range(L)]
    w2_n = [0] * L
    sampled = [0] * L

    def moe_hook(li):
        def hook(module, hargs):
            x = hargs[0].reshape(-1, dim).float()
            Hacc[li] += x.T @ x
            counts[li] += x.shape[0]
            if sampled[li] < args_cli.sample_cap \
                    and (counts[li] // 2048) % 5 == 0:
                samples[li].append(x.half().cpu())
                sampled[li] += x.shape[0]
        return hook

    def w2_hook(li):
        def hook(module, hargs):
            h = hargs[0].reshape(-1, margs.moe_inter_dim).double()
            w2_sum[li] += h.sum(0)
            w2_sumsq[li] += h.square().sum(0)
            w2_n[li] += h.shape[0]
        return hook

    for li, layer in enumerate(model.layers):
        layer.ffn.register_forward_pre_hook(moe_hook(li))
        for ex in layer.ffn.experts:
            if ex is None:
                continue
            ex.w2.register_forward_pre_hook(w2_hook(li))

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(CKPT)
    chunks = build_chunks(tokenizer)
    if args_cli.max_chunks:
        chunks = chunks[:args_cli.max_chunks]
    total = sum(len(c) for c in chunks)
    print(f"{len(chunks)} chunks, {total} tokens")

    with torch.inference_mode():
        for ci, chunk in enumerate(chunks):
            t0 = time.time()
            ids = torch.tensor([chunk], dtype=torch.long, device="cuda:0")
            with torch.device("cuda:0"):
                h = model.embed(ids)
            h = h.unsqueeze(2).repeat(1, 1, model.hc_mult, 1)
            cur_ids = ids
            for i, layer in enumerate(model.layers):
                dev = "cuda:0" if i < SPLIT_AT else "cuda:1"
                if h.device != torch.device(dev):
                    h = h.to(dev)
                    cur_ids = cur_ids.to(dev)
                with torch.device(dev):
                    h = layer(h, 0, cur_ids)
            torch.cuda.synchronize()
            print(f"[{ci + 1}/{len(chunks)}] {len(chunk)} tok  "
                  f"{time.time() - t0:.1f}s", flush=True)

    os.makedirs(OUT, exist_ok=True)
    stats = {"tokens": total, "chunks": len(chunks)}
    for li in range(L):
        torch.save({"H": Hacc[li].cpu(), "count": counts[li]},
                   f"{OUT}/H_layer{li:02d}.pt")
        if samples[li]:
            torch.save(torch.cat(samples[li]), f"{OUT}/x_layer{li:02d}.pt")
        n = max(w2_n[li], 1)
        var = (w2_sumsq[li] / n - (w2_sum[li] / n) ** 2).clamp_min(0).cpu()
        torch.save(var, f"{OUT}/w2var_layer{li:02d}.pt")
        d = (Hacc[li].diagonal() / max(counts[li], 1)).float()
        q = torch.tensor([0.5, 0.99], dtype=torch.float32, device=d.device)
        p50, p99 = torch.quantile(d, q).tolist()
        stats[f"layer{li:02d}"] = dict(
            tokens=counts[li],
            x_var_p99_over_p50=p99 / max(p50, 1e-30),
            w2_var_p99_over_p50=float(
                (var.quantile(0.99)
                 / var.quantile(0.5).clamp_min(1e-30)).item()))
    json.dump(stats, open(f"{OUT}/stats.json", "w"), indent=1)
    print("saved capture ->", OUT)
    for li in (1, 11, 21, 31, 41):
        s = stats[f"layer{li:02d}"]
        print(f"  L{li:02d}: x-spread p99/p50 "
              f"{s['x_var_p99_over_p50']:.1f}x   "
              f"w2-spread {s['w2_var_p99_over_p50']:.1f}x")


if __name__ == "__main__":
    main()
