"""GLM-5.2 capture rig ([X] 2026-08-07): per-MoE-layer H = sum x x^T (fp32)
+ fp16 x samples from the OFFICIAL FP8 master (charter 13.1: full-precision
master, not the NVFP4 export), layer-streaming — the 750 GB checkpoint is
never resident. Output is moonlight/sr_poc-compatible: H_layer{NN}.pt
{"H","count"}, x_layer{NN}.pt, mapping.json — NN = MoE ordinal, transformer
layer = ordinal + first_k_dense_replace (3).

How it streams: the HF glm_moe_dsa modeling (transformers >= 5.11) supplies
exact semantics; we materialize ONE GlmMoeDsaDecoderLayer at a time on GPU
(FP8 block-128x128 dequant -> bf16, experts fused to gate_up_proj/down_proj
exactly like the HF loader), push the whole corpus through it, and carry
hidden states between layers on CPU. DSA IndexShare is honored by threading
each chunk's topk_indices from the last "full" indexer layer into the
"shared" layers that follow (config.indexer_types).

Semantics guards (footguns from the handoff):
  - GLM SwiGLU has NO clamp — do not import DS4's SWIGLU_LIMIT here.
  - chunks are <= 2048 tokens and index_topk = 2048, so DSA covers every
    position (effectively dense); the indexer still runs faithfully.
  - fp8 dequant rule is structural: a tensor is dequanted iff its
    `.weight_scale_inv` sibling exists in the checkpoint (no name lists).
  - `indexer.weights_proj` is cast to fp32 after load, mirroring
    _keep_in_fp32_modules of the HF loader.

Run (venv with transformers >= 5.11, e.g. /workspace/venvs/glmrig):
  python3 glm52_capture.py --dry-run          # layer-0+MoE smoke, no corpus
  python3 glm52_capture.py                    # full capture
  python3 glm52_capture.py --layers-check     # key-coverage audit only
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import socket
import struct
import subprocess
import time

import torch

MODEL = os.environ.get("GLM_MODEL", "/workspace/glm-5.2-fp8")
OUT = os.environ.get("GLM_CAPTURE_OUT", "/workspace/glm52-capture")
CORPUS_DIR = os.environ.get("CORPUS_DIR", "/workspace/vllm-moet/internal")
DEV = os.environ.get("GLM_DEV", "cuda:0")
CHUNK = 2048
MIN_CHUNK = 64
BLOCK = 128  # fp8 weight block size (config.quantization_config)


# ---------------------------------------------------------------------------
# checkpoint access: header scan (no index.json dependency), lazy tensor reads

def read_header(path: str) -> tuple[dict, int]:
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(n)), 8 + n


ST_DTYPE = {
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F16": torch.float16,
    "F8_E4M3": torch.float8_e4m3fn,
    "I64": torch.int64,
    "I32": torch.int32,
}


class Ckpt:
    """key -> (shard, dtype, shape, byte range); tensors read via np.memmap."""

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self.tab: dict[str, tuple[str, str, list[int], int, int]] = {}
        self.shards = sorted(glob.glob(os.path.join(model_dir,
                                                    "model-*.safetensors")))
        for p in self.shards:
            hdr, base = read_header(p)
            for name, meta in hdr.items():
                if name == "__metadata__":
                    continue
                b, e = meta["data_offsets"]
                self.tab[name] = (p, meta["dtype"], meta["shape"],
                                  base + b, base + e)

    def has(self, key: str) -> bool:
        return key in self.tab

    def get(self, key: str) -> torch.Tensor:
        import numpy as np
        path, dt, shape, b, e = self.tab[key]
        mm = np.memmap(path, dtype=np.uint8, mode="r")
        t = torch.from_numpy(np.asarray(mm[b:e]))
        return t.view(ST_DTYPE[dt]).view(shape)

    def keys_for_layer(self, li: int) -> list[str]:
        pref = f"model.layers.{li}."
        return [k for k in self.tab if k.startswith(pref)]


def dequant_maybe(ck: Ckpt, key: str, dev: str) -> torch.Tensor:
    """FP8 block dequant iff `.weight_scale_inv` sibling exists; the result
    mirrors the HF fp8 loader: w_bf16 = w_fp8 * scale_inv (block 128x128)."""
    w = ck.get(key)
    scale_key = key[: -len(".weight")] + ".weight_scale_inv"
    if w.dtype == torch.float8_e4m3fn:
        assert ck.has(scale_key), f"fp8 tensor without scale: {key}"
        s = ck.get(scale_key).to(dev)
        w = w.to(dev).float()
        n, k = w.shape
        sf = s.float().repeat_interleave(BLOCK, 0)[:n]
        sf = sf.repeat_interleave(BLOCK, 1)[:, :k]
        return (w * sf).to(torch.bfloat16)
    return w.to(dev)


# ---------------------------------------------------------------------------
# layer materialization (meta skeleton -> GPU, HF-identical fusion)

def load_layer(config, ck: Ckpt, li: int, dev: str):
    from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import (
        GlmMoeDsaDecoderLayer)
    with torch.device("meta"):
        layer = GlmMoeDsaDecoderLayer(config, li)
    layer.to_empty(device=dev)

    pref = f"model.layers.{li}."
    want = dict(layer.state_dict())
    got: dict[str, torch.Tensor] = {}
    used: set[str] = set()

    is_moe = config.mlp_layer_types[li] == "sparse"
    if is_moe:
        E = config.num_local_experts
        inter, hid = config.moe_intermediate_size, config.hidden_size
        gu = torch.empty(E, 2 * inter, hid, dtype=torch.bfloat16, device=dev)
        dn = torch.empty(E, hid, inter, dtype=torch.bfloat16, device=dev)
        for e in range(E):
            ep = f"{pref}mlp.experts.{e}."
            g = dequant_maybe(ck, ep + "gate_proj.weight", dev)
            u = dequant_maybe(ck, ep + "up_proj.weight", dev)
            d = dequant_maybe(ck, ep + "down_proj.weight", dev)
            gu[e, :inter].copy_(g)
            gu[e, inter:].copy_(u)
            dn[e].copy_(d)
            for w in ("gate_proj", "up_proj", "down_proj"):
                used.add(ep + w + ".weight")
                used.add(ep + w + ".weight_scale_inv")
        got["mlp.experts.gate_up_proj"] = gu
        got["mlp.experts.down_proj"] = dn

    for key in ck.keys_for_layer(li):
        rel = key[len(pref):]
        if rel.startswith("mlp.experts.") and is_moe:
            continue  # fused above
        if key in used or rel.endswith(".weight_scale_inv"):
            continue
        if rel not in want:
            continue  # e.g. quantizer leftovers not in the module
        # keep checkpoint dtypes (bf16 norms/router, fp32 e_score buffer) —
        # matches from_pretrained(torch_dtype=bf16); assign=True adopts them
        got[rel] = dequant_maybe(ck, key, dev) if rel.endswith(".weight") \
            else ck.get(key).to(dev)

    missing = [k for k in want if k not in got]
    unexpected = [k for k in got if k not in want]
    layer.load_state_dict(got, strict=False, assign=True)
    # mirror HF _keep_in_fp32_modules
    attn = layer.self_attn
    if getattr(attn, "indexer", None) is not None:
        attn.indexer.weights_proj.float()
    return layer, missing, unexpected


# ---------------------------------------------------------------------------
# corpus (mirrors moonlight_capture / capture_hidden)

def build_chunks(tok, max_chunks: int) -> list[torch.Tensor]:
    texts = list(json.load(open(os.path.join(CORPUS_DIR,
                                             "corpus_coding.json"))))
    for p in sorted(glob.glob(os.path.join(CORPUS_DIR, "*.md"))):
        try:
            texts.append(open(p).read())
        except OSError:
            pass
    chunks = []
    for t in texts:
        if not isinstance(t, str):
            t = t.get("text", "")
        if not t.strip():
            continue
        ids = tok(t, return_tensors="pt",
                  add_special_tokens=False).input_ids[0]
        for i in range(0, len(ids), CHUNK):
            c = ids[i:i + CHUNK]
            if len(c) >= MIN_CHUNK:
                chunks.append(c)
    return chunks[:max_chunks] if max_chunks else chunks


# ---------------------------------------------------------------------------

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--max-chunks", type=int, default=0)
    ap.add_argument("--sample-cap", type=int, default=24576)
    ap.add_argument("--dry-run", action="store_true",
                    help="materialize --dry-layers, synthetic forward, "
                         "key-coverage report; no corpus, no writes")
    ap.add_argument("--dry-layers", default="",
                    help="comma list for --dry-run (default: 0,<first MoE>); "
                         "pick 'full'-indexer layers (no prev topk in smoke)")
    ap.add_argument("--layers-check", action="store_true",
                    help="key-coverage audit of every layer, no GPU compute")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    # bf16 default so the meta skeleton (and to_empty) allocates expert
    # params in bf16, not fp32 — halves the transient VRAM per layer
    torch.set_default_dtype(torch.bfloat16)

    from transformers import AutoConfig, AutoTokenizer
    from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import (
        GlmMoeDsaRotaryEmbedding)
    config = AutoConfig.from_pretrained(args.model)
    config._attn_implementation = "sdpa"
    L = config.num_hidden_layers          # 78 (layer 78 = MTP, ignored)
    H = config.hidden_size
    moe_idx = [i for i in range(L) if config.mlp_layer_types[i] == "sparse"]
    ord_of = {li: o for o, li in enumerate(moe_idx)}
    print(f"layers {L}, MoE {len(moe_idx)} "
          f"(transformer {moe_idx[0]}..{moe_idx[-1]}), "
          f"indexer full@{[i for i in range(L) if config.indexer_types[i] == 'full'][:8]}...")

    t0 = time.time()
    ck = Ckpt(args.model)
    print(f"ckpt: {len(ck.shards)} shards, {len(ck.tab)} tensors "
          f"({time.time() - t0:.1f}s)")

    if args.layers_check:
        bad = 0
        for li in range(L):
            keys = ck.keys_for_layer(li)
            if not keys:
                print(f"L{li:02d}: NO KEYS (shard not downloaded?)")
                bad += 1
        print("layers-check:", "OK" if not bad else f"{bad} incomplete")
        return

    if args.dry_run:
        dry = ([int(x) for x in args.dry_layers.split(",")]
               if args.dry_layers else [0, moe_idx[0]])
        for li in dry:
            t0 = time.time()
            layer, missing, unexpected = load_layer(config, ck, li, DEV)
            rot = GlmMoeDsaRotaryEmbedding(config).to(DEV)
            x = torch.randn(1, 128, H, dtype=torch.bfloat16, device=DEV)
            pids = torch.arange(128, device=DEV).unsqueeze(0)
            pe = rot(x, pids)
            out, topk = layer(x, attention_mask=None, position_ids=pids,
                              position_embeddings=pe, use_cache=False,
                              prev_topk_indices=None)
            print(f"L{li:02d} ({'moe' if li in ord_of else 'dense'}): "
                  f"load+fwd {time.time() - t0:.1f}s, out {tuple(out.shape)} "
                  f"finite={bool(out.isfinite().all())}, "
                  f"topk={None if topk is None else tuple(topk.shape)}, "
                  f"missing={missing}, unexpected={unexpected[:4]}")
            del layer
            torch.cuda.empty_cache()
        print("dry-run OK")
        return

    tok = AutoTokenizer.from_pretrained(args.model)
    chunks = build_chunks(tok, args.max_chunks)
    total = sum(len(c) for c in chunks)
    print(f"{len(chunks)} chunks, {total} tokens")

    # embed once
    emb_w = ck.get("model.embed_tokens.weight").to(DEV)
    hs = [torch.nn.functional.embedding(c.unsqueeze(0).to(DEV), emb_w)
          .to("cpu", torch.bfloat16) for c in chunks]
    del emb_w
    torch.cuda.empty_cache()

    rot = GlmMoeDsaRotaryEmbedding(config).to(DEV)
    os.makedirs(args.out, exist_ok=True)
    topk_state: list[torch.Tensor | None] = [None] * len(chunks)
    stats = {}

    cap = {"H": None, "count": 0, "xs": [], "stored": 0}

    def moe_hook(module, inputs):
        x = inputs[0].reshape(-1, H)
        xf = x.float()
        cap["H"] += xf.T @ xf
        cap["count"] += x.shape[0]
        room = args.sample_cap - cap["stored"]
        if room > 0:
            take = x[:room].to(torch.float16).cpu()
            cap["xs"].append(take)
            cap["stored"] += take.shape[0]

    t_all = time.time()
    for li in range(L):
        t0 = time.time()
        layer, missing, unexpected = load_layer(config, ck, li, DEV)
        assert not missing, f"L{li}: missing params {missing}"
        is_moe = li in ord_of
        if is_moe:
            cap["H"] = torch.zeros(H, H, dtype=torch.float32, device=DEV)
            cap["count"], cap["xs"], cap["stored"] = 0, [], 0
            hook = layer.mlp.register_forward_pre_hook(moe_hook)
        t_load = time.time() - t0

        for ci in range(len(chunks)):
            h = hs[ci].to(DEV)
            S = h.shape[1]
            pids = torch.arange(S, device=DEV).unsqueeze(0)
            pe = rot(h, pids)
            prev = topk_state[ci]
            h, topk = layer(h, attention_mask=None, position_ids=pids,
                            position_embeddings=pe, use_cache=False,
                            prev_topk_indices=None if prev is None
                            else prev.to(DEV))
            hs[ci] = h.to("cpu", torch.bfloat16)
            if topk is not None:
                topk_state[ci] = topk.to("cpu")

        if is_moe:
            hook.remove()
            o = ord_of[li]
            torch.save({"H": cap["H"].cpu(), "count": cap["count"]},
                       f"{args.out}/H_layer{o:02d}.pt")
            torch.save(torch.cat(cap["xs"]), f"{args.out}/x_layer{o:02d}.pt")
            d = (cap["H"].diagonal() / max(cap["count"], 1))
            q = torch.tensor([0.5, 0.99], dtype=d.dtype, device=d.device)
            p50, p99 = torch.quantile(d, q).tolist()
            stats[f"layer{o:02d}"] = dict(
                transformer_layer=li, tokens=cap["count"],
                x_var_p99_over_p50=p99 / max(p50, 1e-30))
            cap["H"] = None
        del layer
        torch.cuda.empty_cache()
        print(f"[L{li:02d}{' moe' if is_moe else ''}] load {t_load:.0f}s "
              f"fwd {time.time() - t0 - t_load:.0f}s "
              f"elapsed {(time.time() - t_all) / 60:.1f}min", flush=True)

    mapping = dict(moe_ordinal_to_transformer_layer=
                   {o: li for li, o in ord_of.items()},
                   tokens=total, chunks=len(chunks))
    json.dump(mapping, open(f"{args.out}/mapping.json", "w"), indent=1)
    json.dump(stats, open(f"{args.out}/stats.json", "w"), indent=1)

    fd_sha = subprocess.run(
        ["git", "-C", os.path.dirname(os.path.abspath(__file__)),
         "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    manifest = dict(
        master=dict(path=os.path.abspath(args.model),
                    repo="zai-org/GLM-5.2-FP8", dtype="fp8_e4m3_block128",
                    config_sha256=sha256_file(
                        os.path.join(args.model, "config.json")),
                    shards=len(ck.shards)),
        corpus=dict(dir=CORPUS_DIR, chunk=CHUNK, min_chunk=MIN_CHUNK,
                    chunks=len(chunks), tokens=total),
        rig=dict(file="glm52_capture.py", fd_sha=fd_sha,
                 transformers=__import__("transformers").__version__,
                 torch=torch.__version__),
        env=dict(host=socket.gethostname(),
                 gpu=torch.cuda.get_device_name(DEV)),
        date=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    json.dump(manifest, open(f"{args.out}/capture-manifest.json", "w"),
              indent=1)
    print(f"wrote {len(moe_idx)} layers -> {args.out} "
          f"({(time.time() - t_all) / 60:.0f} min)")


if __name__ == "__main__":
    main()
