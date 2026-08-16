"""Qwen3.8-2.4T-A95B capture rig (2026-08-16): per-MoE-layer H = sum x x^T
(fp32) + fp16 x samples from the official FP8 master, with a SLIDING
SHARD WINDOW — the ~2.5 TB checkpoint is never resident (the box cannot
hold it); expert shards are downloaded per layer, consumed, and deleted.

Output is sr_poc-compatible: H_layer{NN}.pt {"H","count"}, x_layer{NN}.pt,
mapping.json — NN = MoE ordinal = transformer layer (every Qwen3.8 layer
is MoE).

How it streams (the GLM-5.2 rig pattern + the window):
  - HF `qwen3_5_moe` modeling (transformers >= 5.14) supplies exact
    semantics; ONE Qwen3_5MoeDecoderLayer at a time is materialized on
    GPU (FP8 block-128 dequant -> bf16, per-expert checkpoint tensors
    fused to the module's experts.gate_up_proj/down_proj exactly like
    the HF loader), the whole corpus is pushed through it, hidden
    states are carried between layers on CPU.
  - the WINDOW manager downloads a layer's shards on demand
    (`hf download <repo> <shard...>`), prefetches the next layer in the
    background, and deletes shards once no unprocessed layer needs them.
    Top-level shards (embeddings, final norm, lm_head) are downloaded
    first, their payload extracted, then treated like any other shard.
  - non-expert tensors of every layer are extracted into
    skeleton/skel-l{NN}.safetensors (original dtypes) so serving and
    re-runs never need the full master again. The MTP module is NOT
    captured or extracted by default (its shards are never fetched).
  - hidden states are snapshotted every --hs-snapshot-every layers;
    --resume restarts from the newest snapshot instead of layer 0.

Semantics guards:
  - Qwen3.8 SwiGLU has NO clamp; gate is the FIRST half of the fused
    gate_up projection (verified against Qwen3_5MoeExperts.forward).
  - chunks are independent documents: DeltaNet runs its full in-chunk
    scan with zero initial state, no cache is carried across chunks.
  - fp8 dequant rule is structural: a tensor is dequanted iff its
    `.weight_scale_inv` sibling exists in the checkpoint.
  - flash-linear-attention / causal-conv1d availability changes the
    DeltaNet execution path (not the definition); the path in use is
    recorded in the capture manifest.

Run (venv with transformers >= 5.14):
  python3 qwen38_capture.py --dry-run            # L0 (DeltaNet) + L3 (attn) smoke
  python3 qwen38_capture.py                      # full 92-layer capture
  python3 qwen38_capture.py --resume             # continue from newest snapshot
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import shutil
import socket
import struct
import subprocess
import time

import torch

MODEL = os.environ.get("Q38_MODEL", "/model")            # window dir
OUT = os.environ.get("Q38_CAPTURE_OUT", "/capture")
CORPUS_DIR = os.environ.get("CORPUS_DIR", "/corpus")
SKELETON = os.environ.get("Q38_SKELETON", "")            # default: <out>/../skeleton
REPO = os.environ.get("Q38_REPO", "Qwen/Qwen3.8-2.4T-A95B-FP8")
DEV = os.environ.get("Q38_DEV", "cuda:0")
CHUNK = 2048
MIN_CHUNK = 64
BLOCK = 128


# ---------------------------------------------------------------------------
# checkpoint access (header scan of PRESENT shards; window-aware)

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
    """key -> (shard, dtype, shape, byte range) over the shards currently
    present in the window dir; refresh() rescans after window changes."""

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self.tab: dict[str, tuple[str, str, list[int], int, int]] = {}
        self.scanned: set[str] = set()
        self.refresh()

    def refresh(self):
        present = set(glob.glob(os.path.join(self.model_dir,
                                             "model-*.safetensors")))
        gone = {p for p in self.scanned if p not in present}
        if gone:
            self.tab = {k: v for k, v in self.tab.items() if v[0] not in gone}
            self.scanned -= gone
        for p in sorted(present - self.scanned):
            hdr, base = read_header(p)
            for name, meta in hdr.items():
                if name == "__metadata__":
                    continue
                b, e = meta["data_offsets"]
                self.tab[name] = (p, meta["dtype"], meta["shape"],
                                  base + b, base + e)
            self.scanned.add(p)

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
# the sliding shard window

class Window:
    """Downloads shards per layer, prefetches ahead, deletes shards no
    unprocessed layer needs. Driven by the full index.json (which lists
    every tensor regardless of shard presence)."""

    def __init__(self, model_dir: str, repo: str, enabled: bool,
                 keep: bool = False):
        self.dir = model_dir
        self.repo = repo
        self.enabled = enabled
        self.keep = keep
        idx = json.load(open(os.path.join(model_dir,
                                          "model.safetensors.index.json")))
        wm = idx["weight_map"]
        self.layer_shards: dict[int, set[str]] = {}
        self.top_shards: set[str] = set()
        self.mtp_shards: set[str] = set()
        for k, sh in wm.items():
            if k.startswith("model.layers."):
                li = int(k.split(".")[2])
                self.layer_shards.setdefault(li, set()).add(sh)
            elif k.startswith("mtp."):
                self.mtp_shards.add(sh)
            else:
                self.top_shards.add(sh)
        self.mtp_shards -= self.top_shards
        self._prefetch: subprocess.Popen | None = None

    def _present(self, shard: str) -> bool:
        return os.path.exists(os.path.join(self.dir, shard))

    def _download(self, shards: list[str], wait: bool):
        if not shards:
            return None
        cmd = ["hf", "download", self.repo, *shards, "--local-dir", self.dir]
        if wait:
            for attempt in range(3):
                r = subprocess.run(cmd, capture_output=True, text=True)
                if r.returncode == 0:
                    return None
                print(f"[window] download retry {attempt + 1}: "
                      f"{r.stderr.strip()[-200:]}", flush=True)
                time.sleep(20)
            raise RuntimeError(f"download failed: {shards}")
        return subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL)

    def shards_of(self, li: int | None) -> set[str]:
        return self.top_shards if li is None else self.layer_shards[li]

    def ensure(self, li: int | None):
        if self._prefetch is not None:
            self._prefetch.wait()
            self._prefetch = None
        missing = [s for s in sorted(self.shards_of(li))
                   if not self._present(s)]
        if missing:
            if not self.enabled:
                raise RuntimeError(f"missing shards with window disabled: "
                                   f"{missing}")
            t0 = time.time()
            self._download(missing, wait=True)
            print(f"[window] L{li}: {len(missing)} shard(s) in "
                  f"{time.time() - t0:.0f}s", flush=True)

    def prefetch(self, li: int | None):
        if not self.enabled or li is None or li not in self.layer_shards:
            return
        missing = [s for s in sorted(self.layer_shards[li])
                   if not self._present(s)]
        if missing and self._prefetch is None:
            self._prefetch = self._download(missing, wait=False)

    def release_through(self, li: int):
        """Delete shards needed only by layers <= li (never top shards
        while keep=False is not yet extracted-safe — callers release top
        explicitly after skeleton extraction)."""
        if self.keep or not self.enabled:
            return
        needed: set[str] = set()
        for lj, shs in self.layer_shards.items():
            if lj > li:
                needed |= shs
        for lj in range(li + 1):
            for s in self.layer_shards.get(lj, set()):
                if s in needed or s in self.top_shards:
                    continue
                p = os.path.join(self.dir, s)
                if os.path.exists(p):
                    os.remove(p)

    def release_top(self):
        if self.keep or not self.enabled:
            return
        needed = set().union(*self.layer_shards.values())
        for s in self.top_shards - needed:
            p = os.path.join(self.dir, s)
            if os.path.exists(p):
                os.remove(p)


# ---------------------------------------------------------------------------
# layer materialization (meta skeleton -> GPU, HF-identical fusion)

def load_layer(config, ck: Ckpt, li: int, dev: str):
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeDecoderLayer)
    # The layer stays on META until load_state_dict(assign=True) adopts the
    # real tensors: to_empty() would materialize a second 52 GB copy of the
    # fused experts and OOM a 96 GB card (the HF low-mem loader pattern).
    with torch.device("meta"):
        layer = Qwen3_5MoeDecoderLayer(config, li)

    pref = f"model.layers.{li}."
    want = dict(layer.state_dict())
    got: dict[str, torch.Tensor] = {}
    used: set[str] = set()

    E = config.num_experts
    inter, hid = config.moe_intermediate_size, config.hidden_size
    gu = torch.empty(E, 2 * inter, hid, dtype=torch.bfloat16, device=dev)
    dn = torch.empty(E, hid, inter, dtype=torch.bfloat16, device=dev)
    for e in range(E):
        ep = f"{pref}mlp.experts.{e}."
        gu[e, :inter].copy_(dequant_maybe(ck, ep + "gate_proj.weight", dev))
        gu[e, inter:].copy_(dequant_maybe(ck, ep + "up_proj.weight", dev))
        dn[e].copy_(dequant_maybe(ck, ep + "down_proj.weight", dev))
        for w in ("gate_proj", "up_proj", "down_proj"):
            used.add(ep + w + ".weight")
            used.add(ep + w + ".weight_scale_inv")
    got["mlp.experts.gate_up_proj"] = gu
    got["mlp.experts.down_proj"] = dn

    for key in ck.keys_for_layer(li):
        rel = key[len(pref):]
        if rel.startswith("mlp.experts."):
            continue  # fused above
        if key in used or rel.endswith(".weight_scale_inv"):
            continue
        if rel not in want:
            continue
        got[rel] = dequant_maybe(ck, key, dev) if rel.endswith(".weight") \
            else ck.get(key).to(dev)

    missing = [k for k in want if k not in got]
    unexpected = [k for k in got if k not in want]
    assert not missing, f"L{li}: params still on meta: {missing}"
    layer.load_state_dict(got, strict=False, assign=True)
    return layer, missing, unexpected


def extract_skeleton(ck: Ckpt, li: int, skel_dir: str):
    """Non-expert tensors of layer li -> skel-l{NN}.safetensors (original
    dtypes; serving + re-runs never touch the full master again)."""
    from safetensors.torch import save_file
    path = os.path.join(skel_dir, f"skel-l{li:02d}.safetensors")
    if os.path.exists(path):
        return
    pref = f"model.layers.{li}."
    tensors = {k: ck.get(k).clone()
               for k in ck.keys_for_layer(li)
               if not k[len(pref):].startswith("mlp.experts.")}
    save_file(tensors, path)


def extract_top(ck: Ckpt, skel_dir: str):
    from safetensors.torch import save_file
    path = os.path.join(skel_dir, "skel-top.safetensors")
    if os.path.exists(path):
        return
    tensors = {k: ck.get(k).clone()
               for k in ck.tab
               if not k.startswith(("model.layers.", "mtp."))}
    save_file(tensors, path)


# ---------------------------------------------------------------------------
# corpus (fleet convention: corpus_coding.json + *.md in /corpus)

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


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--skeleton", default=SKELETON)
    ap.add_argument("--max-chunks", type=int, default=0)
    ap.add_argument("--sample-cap", type=int, default=24576)
    ap.add_argument("--no-download", action="store_true",
                    help="window disabled: every needed shard must exist")
    ap.add_argument("--keep-shards", action="store_true",
                    help="window downloads but never deletes")
    ap.add_argument("--hs-snapshot-every", type=int, default=8)
    ap.add_argument("--resume", action="store_true",
                    help="restart from the newest hidden-state snapshot")
    ap.add_argument("--dry-run", action="store_true",
                    help="materialize --dry-layers, synthetic forward, "
                         "key-coverage report; no corpus, no writes")
    ap.add_argument("--dry-layers", default="0,3",
                    help="comma list for --dry-run (0 = DeltaNet, 3 = attn)")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    torch.set_default_dtype(torch.bfloat16)

    from transformers import AutoConfig, AutoTokenizer
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeTextRotaryEmbedding)
    config = AutoConfig.from_pretrained(args.model)
    config._attn_implementation = "sdpa"
    L = config.num_hidden_layers
    H = config.hidden_size
    print(f"layers {L} (all MoE), hidden {H}, experts {config.num_experts}, "
          f"layer_types[:8]={config.layer_types[:8]}")

    skel_dir = args.skeleton or os.path.join(
        os.path.dirname(os.path.abspath(args.out.rstrip("/"))), "skeleton")
    os.makedirs(skel_dir, exist_ok=True)

    win = Window(args.model, REPO, enabled=not args.no_download,
                 keep=args.keep_shards)
    ck = Ckpt(args.model)

    try:
        import fla  # noqa: F401
        fla_path = "fla"
    except Exception:
        fla_path = "torch-fallback"

    if args.dry_run:
        rot = None
        for li in [int(x) for x in args.dry_layers.split(",")]:
            win.ensure(li)
            ck.refresh()
            t0 = time.time()
            layer, missing, unexpected = load_layer(config, ck, li, DEV)
            if rot is None:
                rot = Qwen3_5MoeTextRotaryEmbedding(config).to(DEV)
            x = torch.randn(1, 128, H, dtype=torch.bfloat16, device=DEV)
            pids = torch.arange(128, device=DEV).unsqueeze(0)
            pe = rot(x, pids)
            out = layer(x, position_embeddings=pe, attention_mask=None,
                        position_ids=pids)
            if isinstance(out, tuple):
                out = out[0]
            print(f"L{li:02d} ({config.layer_types[li]}): "
                  f"load+fwd {time.time() - t0:.1f}s, out {tuple(out.shape)} "
                  f"finite={bool(out.isfinite().all())}, "
                  f"missing={missing}, unexpected={unexpected[:4]}",
                  flush=True)
            del layer
            torch.cuda.empty_cache()
        print(f"dry-run OK (deltanet path: {fla_path})")
        return

    tok = AutoTokenizer.from_pretrained(args.model)
    chunks = build_chunks(tok, args.max_chunks)
    total = sum(len(c) for c in chunks)
    print(f"{len(chunks)} chunks, {total} tokens")
    os.makedirs(args.out, exist_ok=True)
    snap_dir = os.path.join(args.out, "hs-snapshots")
    os.makedirs(snap_dir, exist_ok=True)

    start_layer = 0
    hs: list[torch.Tensor] | None = None
    if args.resume:
        snaps = sorted(glob.glob(os.path.join(snap_dir, "hs-after-l*.pt")))
        if snaps:
            newest = snaps[-1]
            start_layer = int(newest.rsplit("l", 1)[1].split(".")[0]) + 1
            hs = torch.load(newest, weights_only=False)
            assert len(hs) == len(chunks), \
                "snapshot chunk count != corpus (corpus changed?)"
            print(f"resume: {newest} -> start at L{start_layer}")

    if hs is None:
        win.ensure(None)                      # top shards: embeddings
        ck.refresh()
        extract_top(ck, skel_dir)
        emb_w = ck.get("model.embed_tokens.weight").to(DEV)
        hs = [torch.nn.functional.embedding(c.unsqueeze(0).to(DEV), emb_w)
              .to("cpu", torch.bfloat16) for c in chunks]
        del emb_w
        torch.cuda.empty_cache()
        win.release_top()

    rot = Qwen3_5MoeTextRotaryEmbedding(config).to(DEV)
    stats_path = os.path.join(args.out, "stats.json")
    stats = json.load(open(stats_path)) if os.path.exists(stats_path) else {}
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
    for li in range(start_layer, L):
        win.ensure(li)
        ck.refresh()
        win.prefetch(li + 1)
        t0 = time.time()
        extract_skeleton(ck, li, skel_dir)
        layer, missing, unexpected = load_layer(config, ck, li, DEV)
        assert not missing, f"L{li}: missing params {missing}"
        cap["H"] = torch.zeros(H, H, dtype=torch.float32, device=DEV)
        cap["count"], cap["xs"], cap["stored"] = 0, [], 0
        hook = layer.mlp.register_forward_pre_hook(moe_hook)
        t_load = time.time() - t0

        for ci in range(len(chunks)):
            h = hs[ci].to(DEV)
            S = h.shape[1]
            pids = torch.arange(S, device=DEV).unsqueeze(0)
            pe = rot(h, pids)
            h = layer(h, position_embeddings=pe, attention_mask=None,
                      position_ids=pids)
            if isinstance(h, tuple):
                h = h[0]
            hs[ci] = h.to("cpu", torch.bfloat16)

        hook.remove()
        torch.save({"H": cap["H"].cpu(), "count": cap["count"]},
                   f"{args.out}/H_layer{li:02d}.pt")
        torch.save(torch.cat(cap["xs"]), f"{args.out}/x_layer{li:02d}.pt")
        d = (cap["H"].diagonal() / max(cap["count"], 1)).float()
        q = torch.tensor([0.5, 0.99], dtype=d.dtype, device=d.device)
        p50, p99 = torch.quantile(d, q).tolist()
        stats[f"layer{li:02d}"] = dict(
            transformer_layer=li, tokens=cap["count"],
            x_var_p99_over_p50=p99 / max(p50, 1e-30))
        json.dump(stats, open(stats_path, "w"), indent=1)
        cap["H"] = None
        del layer
        torch.cuda.empty_cache()

        if (li + 1) % args.hs_snapshot_every == 0 and li + 1 < L:
            torch.save(hs, os.path.join(snap_dir, f"hs-after-l{li:02d}.pt"))
            for old in sorted(glob.glob(
                    os.path.join(snap_dir, "hs-after-l*.pt")))[:-1]:
                os.remove(old)
        win.release_through(li)
        print(f"[L{li:02d} {config.layer_types[li]}] load {t_load:.0f}s "
              f"fwd {time.time() - t0 - t_load:.0f}s "
              f"elapsed {(time.time() - t_all) / 60:.1f}min", flush=True)

    mapping = dict(moe_ordinal_to_transformer_layer=
                   {li: li for li in range(L)},
                   tokens=total, chunks=len(chunks))
    json.dump(mapping, open(f"{args.out}/mapping.json", "w"), indent=1)

    fd_sha = subprocess.run(
        ["git", "-C", os.path.dirname(os.path.abspath(__file__)),
         "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    manifest = dict(
        master=dict(path=os.path.abspath(args.model), repo=REPO,
                    dtype="fp8_e4m3_block128",
                    config_sha256=sha256_file(
                        os.path.join(args.model, "config.json")),
                    window="sliding (shards deleted after capture)"),
        corpus=dict(dir=CORPUS_DIR, chunk=CHUNK, min_chunk=MIN_CHUNK,
                    chunks=len(chunks), tokens=total),
        rig=dict(file="qwen38_capture.py", fd_sha=fd_sha,
                 transformers=__import__("transformers").__version__,
                 torch=torch.__version__, deltanet_path=fla_path,
                 mtp_captured=False),
        env=dict(host=socket.gethostname(),
                 gpu=torch.cuda.get_device_name(DEV)),
        date=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    json.dump(manifest, open(f"{args.out}/capture-manifest.json", "w"),
              indent=1)
    print(f"wrote {L} layers -> {args.out} "
          f"({(time.time() - t_all) / 60:.0f} min)")


if __name__ == "__main__":
    main()
