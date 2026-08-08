"""Kimi-K3 capture rig ([X] 2026-08-07): per-MoE-layer LATENT Hessians
H = sum x_lat x_lat^T (fp32) + fp16 x_lat samples from the official mxfp4
master, layer-streaming — the 1.4 TB checkpoint is never resident.

K3 is a latent-MoE / SiTU / KDA+MLA hybrid (kimi_linear text model inside
the KimiK3 multimodal wrapper). The EXL3-relevant expert projections live
in LATENT space: w1/w3 (3584 -> 3072, SiTU gate/up) and w2 (3072 -> 3584);
therefore the capture tap is the OUTPUT of
`block_sparse_moe.routed_expert_down_proj` (the latent x every token
produces before routing) — the same tensor the fleet's serve hook and the
gt6 forensic hooks observe. Output format is moonlight/sr_poc-compatible
(H_layer{NN}.pt {"H","count"}, x_layer{NN}.pt, mapping.json), NN = MoE
ordinal (= transformer layer - first_k_dense_replace, K3: -1).

Semantics guards (verified in the checkpoint's modeling_kimi_linear.py):
  - SiTU activation with BOTH transforms active for K3: gate' =
    beta*tanh(g/beta)*sigmoid(g) with beta=4.0 AND up' =
    linear_beta*tanh(u/linear_beta) with linear_beta=25.0. Any H2
    computation downstream (pack builders) must reproduce both — this is
    NOT DS4's clamp and NOT GLM's plain silu*up.
  - attn-res threading: layers with layer_idx % attn_res_block_size == 0
    append their input to `block_residual` [B*S, n, H]; every layer
    consumes it. The streaming loop carries it per chunk between layers.
  - KDA layers take the LINEAR mask (None for our no-padding prefill),
    MLA layers take the causal mask; config._attn_implementation is kept
    "eager" (KimiLinearModel.__init__ force-overrides to flash_attention_2
    — we construct layers directly, so the override never runs; gt6
    fought the same override with its belt-and-braces loop).
  - mxfp4 dequant (weight_packed u8 nibble pairs + weight_scale e8m0,
    group 32 along in-features): lo nibble = even element; canonical
    reference = kimi-k3-analysis/dequant_subset6.py; --smoke checks
    byte-equivalence of our dequant against it (no fla needed).

Run host requirements (master + GPU): fla-core (KDA Triton ops),
transformers >= 4.56, the master dir with its remote-code modeling.
This box has no /k3 master — run on the K3 host or after pulling it.

  python3 k3_capture.py --smoke              # local: dequant vs canon +
                                             # SiTU expert block on real
                                             # routed dump (no fla, no GPU
                                             # master needed)
  python3 k3_capture.py --model /k3/master --out /k3/k3-capture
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

MODEL = os.environ.get("K3_MODEL", "/k3/master")
OUT = os.environ.get("K3_CAPTURE_OUT", "/k3/k3-capture")
CORPUS_DIR = os.environ.get("CORPUS_DIR", "/workspace/vllm-moet/internal")
KIT = os.environ.get("K3_KIT", "/workspace/kimi-k3-analysis")
DEV = os.environ.get("K3_DEV", "cuda:0")
CHUNK = 2048
MIN_CHUNK = 64
LM = "language_model.model."          # checkpoint prefix of the text model

E2M1 = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float32)


def dequant_mxfp4(packed: torch.Tensor, scale: torch.Tensor,
                  dev: str = "cpu") -> torch.Tensor:
    """[N, K/2] u8 (lo nibble = even k) + [N, K/32] u8 e8m0 -> [N, K] f32.
    Mirrors the canonical kimi-k3-analysis/dequant_subset6.py."""
    w = packed.view(torch.uint8).to(dev)
    s = scale.view(torch.uint8).to(dev)
    lo = (w & 0xF).long()
    hi = (w >> 4).long()
    nib = torch.stack((lo, hi), dim=-1).flatten(-2)
    sf = torch.exp2(s.float() - 127.0)
    return E2M1.to(dev)[nib] * sf.repeat_interleave(32, dim=-1)


def situ(gate: torch.Tensor, up: torch.Tensor, beta: float,
         linear_beta: float | None) -> torch.Tensor:
    """SituAndMul, both transforms (modeling_kimi_linear.py:64)."""
    g = gate.float()
    u = up.float()
    a = beta * torch.tanh(g / beta) * torch.sigmoid(g)
    if linear_beta is not None:
        u = linear_beta * torch.tanh(u / linear_beta)
    return a * u


# ---------------------------------------------------------------------------
# checkpoint access (same header-scan pattern as glm52_capture)

def read_header(path: str) -> tuple[dict, int]:
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(n)), 8 + n


ST_DTYPE = {"BF16": torch.bfloat16, "F32": torch.float32,
            "F16": torch.float16, "U8": torch.uint8, "I8": torch.int8,
            "I64": torch.int64, "I32": torch.int32}


class Ckpt:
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
        pref = f"{LM}layers.{li}."
        return [k for k in self.tab if k.startswith(pref)]


_KDL = None


def load_layer(config, ck: Ckpt, li: int, dev: str):
    """Materialize one KimiDecoderLayer on GPU: mxfp4 experts dequanted to
    bf16, everything else at checkpoint dtype (bf16/f32)."""
    global _KDL
    if _KDL is None:
        # the checkpoint's modeling uses package-relative imports — load
        # through the official remote-code machinery
        from transformers.dynamic_module_utils import \
            get_class_from_dynamic_module
        _KDL = get_class_from_dynamic_module(
            "modeling_kimi_linear.KimiDecoderLayer", ck.model_dir)
    KimiDecoderLayer = _KDL
    with torch.device("meta"):
        layer = KimiDecoderLayer(config, li)
    # NO to_empty: a K3 MoE layer is ~59 GB bf16 (896 experts) — holding
    # the to_empty allocation AND the dequanted copies OOMs a 96 GB card.
    # Params are assigned onto the meta skeleton one tensor at a time;
    # the modeling registers no value-carrying buffers (verified).
    mods = dict(layer.named_modules())
    want = dict(layer.state_dict())          # meta: names + shapes only

    def place(rel: str, t: torch.Tensor) -> None:
        mp, _, pn = rel.rpartition(".")
        mods[mp]._parameters[pn] = torch.nn.Parameter(
            t, requires_grad=False)

    pref = f"{LM}layers.{li}."
    for key in ck.keys_for_layer(li):
        rel = key[len(pref):]
        if rel.endswith(".weight_scale"):
            continue
        if rel.endswith(".weight_packed"):
            target = rel[: -len("_packed")]
            if target not in want:
                continue
            s = ck.get(key[: -len("_packed")] + "_scale")
            place(target,
                  dequant_mxfp4(ck.get(key), s, dev).to(torch.bfloat16))
            continue
        if rel not in want:
            continue
        t = ck.get(key).to(dev)
        if rel.endswith("self_attn.A_log") and t.shape != want[rel].shape:
            # checkpoint pads A_log to 128 (alignment); real per-head
            # decays are [:num_heads] and the tail is exact zeros — the
            # same slice vLLM's a_log_weight_loader takes
            n = want[rel].shape[0]
            assert t[n:].abs().max().item() == 0.0, \
                f"{key}: A_log tail beyond {n} is not zero padding"
            t = t[:n].contiguous()
        place(rel, t)

    missing = [n for n, p in layer.named_parameters() if p.is_meta]
    layer.eval()                # KimiMoEGate asserts not self.training
    return layer, missing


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


def smoke() -> None:
    """Box-side validation without the master, GPU or fla:
    (1) our mxfp4 dequant is byte-equal to the canonical
        kimi-k3-analysis/dequant_subset6.dequant on real expert tensors;
    (2) the SiTU expert block runs finite on the REAL routed layer-1 dump
        (x_lat + topk + expert weights from l1-experts-routed.pt)."""
    # dequant_subset6.py runs module-level code at import (loads /model6);
    # exec only its prelude (LEVELS + dequant) — still the canonical bytes
    src = open(os.path.join(KIT, "dequant_subset6.py")).read()
    ns: dict = {}
    exec(src[:src.index("\nwm = ")], ns)
    dequant_canon = ns["dequant"]

    dump = torch.load(os.path.join(KIT, "l1-experts-routed.pt"),
                      map_location="cpu", weights_only=False)
    ids = dump["expert_ids"]
    x = dump["x"].float()
    if x.shape[-1] == 4096:
        # the dump comes from the W2 serve (FORCE_GEOMETRY pad/slice);
        # the true latent is 3584, the padded tail must be exact zeros
        assert x[:, 3584:].abs().max().item() == 0.0, "padded tail not zero"
        x = x[:, :3584]
    print(f"dump: {len(ids)} routed experts, x {tuple(x.shape)} "
          f"(serve pad stripped)")

    e = ids[0]
    ok = 0
    for wn in ("w1", "w2", "w3"):
        p = dump[f"{e}.{wn}.weight_packed"]
        s = dump[f"{e}.{wn}.weight_scale"]
        ours = dequant_mxfp4(p, s)
        canon = dequant_canon(p, s).float()
        assert torch.equal(ours, canon), f"dequant mismatch on {wn}"
        ok += 1
    print(f"dequant vs canon: {ok}/3 byte-equal (expert {e})")

    beta, linear_beta = 4.0, 25.0             # config text_config values
    w1 = dequant_mxfp4(dump[f"{e}.w1.weight_packed"],
                       dump[f"{e}.w1.weight_scale"]).T
    w3 = dequant_mxfp4(dump[f"{e}.w3.weight_packed"],
                       dump[f"{e}.w3.weight_scale"]).T
    w2 = dequant_mxfp4(dump[f"{e}.w2.weight_packed"],
                       dump[f"{e}.w2.weight_scale"]).T
    h = situ(x @ w1, x @ w3, beta, linear_beta)
    y = h @ w2
    print(f"situ block: h {tuple(h.shape)} y {tuple(y.shape)} "
          f"finite={bool(torch.isfinite(y).all())} "
          f"h_rms={h.square().mean().sqrt():.4f}")
    print("smoke OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--max-chunks", type=int, default=0)
    ap.add_argument("--sample-cap", type=int, default=24576)
    ap.add_argument("--smoke", action="store_true",
                    help="box-side dequant+SiTU validation (no master)")
    ap.add_argument("--layers-check", action="store_true")
    ap.add_argument("--dry-layers", default="",
                    help="comma list: materialize layers on real weights, "
                         "synthetic 128-token forward, coverage report, "
                         "no corpus/writes (needs master + fla)")
    args = ap.parse_args()
    torch.set_grad_enabled(False)

    if args.smoke:
        smoke()
        return

    torch.set_default_dtype(torch.bfloat16)
    import sys
    sys.path.insert(0, args.model)            # remote-code modeling
    # API-drift shim (gt6 pattern): transformers >= 5.14 moved
    # OutputRecorder out of utils.generic; the checkpoint's modeling
    # still imports it from there
    import transformers.utils.generic as _g
    if not hasattr(_g, "OutputRecorder"):
        from transformers.utils.output_capturing import OutputRecorder as _OR
        _g.OutputRecorder = _OR
    from transformers import AutoConfig, AutoTokenizer
    from transformers.masking_utils import create_causal_mask

    cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    tcfg = cfg.text_config
    tcfg._attn_implementation = "eager"       # constructed per layer: the
    tcfg._attn_implementation_internal = "eager"  # model-level FA2 force
    L = tcfg.num_hidden_layers                # never runs here
    H = tcfg.hidden_size                      # 7168
    HL = tcfg.routed_expert_hidden_size       # 3584 (latent)
    fkd = tcfg.first_k_dense_replace          # 1
    res_blk = getattr(tcfg, "attn_res_block_size", None)
    moe_idx = [i for i in range(L)
               if tcfg.num_experts is not None and i >= fkd
               and i % getattr(tcfg, "moe_layer_freq", 1) == 0]
    ord_of = {li: o for o, li in enumerate(moe_idx)}
    print(f"layers {L}, MoE {len(moe_idx)} (first {moe_idx[0]}), "
          f"H {H}, latent {HL}, res_blk {res_blk}")

    ck = Ckpt(args.model)
    print(f"ckpt: {len(ck.shards)} shards, {len(ck.tab)} tensors")
    if args.layers_check:
        bad = [li for li in range(L) if not ck.keys_for_layer(li)]
        print("layers-check:", "OK" if not bad else f"missing {bad}")
        return

    import inspect
    from transformers.masking_utils import create_causal_mask as _ccm

    # transformers 5.14 signature: (config, inputs_embeds, attention_mask,
    # past_key_values, position_ids, ...) — no cache_position; the K3
    # modeling still uses the older API (never executed here — we drive
    # layers directly). Build the call from the live signature.
    _ccm_params = set(inspect.signature(_ccm).parameters)

    def causal_mask(cfg_, h_, cpos_, pids_):
        kw = {"config": cfg_, "attention_mask": None,
              "past_key_values": None, "position_ids": pids_,
              ("inputs_embeds" if "inputs_embeds" in _ccm_params
               else "input_embeds"): h_}
        if "cache_position" in _ccm_params:
            kw["cache_position"] = cpos_
        return _ccm(**kw)

    if args.dry_layers:
        for li in [int(x) for x in args.dry_layers.split(",")]:
            t0 = time.time()
            layer, missing = load_layer(tcfg, ck, li, DEV)
            h = torch.randn(1, 128, H, dtype=torch.bfloat16, device=DEV)
            cpos = torch.arange(128, device=DEV)
            mask = None
            if not layer.is_linear_attn:
                mask = causal_mask(tcfg, h, cpos, cpos.unsqueeze(0))
            kw = {}
            if res_blk is not None:
                kw["block_residual"] = torch.zeros(
                    128, 0, H, dtype=torch.bfloat16, device=DEV)
            out = layer(h, attention_mask=mask, past_key_values=None,
                        cache_position=cpos, **kw)
            if isinstance(out, tuple):
                out, br = out
                br_s = tuple(br.shape)
            else:
                br_s = None
            kind = "kda" if layer.is_linear_attn else "mla"
            moe = "moe" if li in ord_of else "dense"
            print(f"L{li:02d} ({kind}/{moe}): load+fwd {time.time()-t0:.1f}s"
                  f" out {tuple(out.shape)} finite="
                  f"{bool(out.isfinite().all())} bres={br_s} "
                  f"missing={missing[:4]}", flush=True)
            del layer
            torch.cuda.empty_cache()
        print("dry-layers OK")
        return

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    chunks = build_chunks(tok, args.max_chunks)
    total = sum(len(c) for c in chunks)
    print(f"{len(chunks)} chunks, {total} tokens")

    emb_w = ck.get(f"{LM}embed_tokens.weight").to(DEV)
    hs = [torch.nn.functional.embedding(c.unsqueeze(0).to(DEV), emb_w)
          .to("cpu", torch.bfloat16) for c in chunks]
    del emb_w
    torch.cuda.empty_cache()

    os.makedirs(args.out, exist_ok=True)
    # per-chunk carried state: block_residual [B*S, n, H]
    bres = [torch.zeros(c.shape[-1] if c.dim() > 1 else len(c), 0, H,
                        dtype=torch.bfloat16) for c in chunks] \
        if res_blk is not None else [None] * len(chunks)
    stats = {}
    cap = {"H": None, "count": 0, "xs": [], "stored": 0}

    def lat_hook(module, inputs, output):
        x = output.reshape(-1, HL)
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
        layer, missing = load_layer(tcfg, ck, li, DEV)
        assert not missing, f"L{li}: missing params {missing[:6]}"
        is_moe = li in ord_of
        if is_moe:
            cap["H"] = torch.zeros(HL, HL, dtype=torch.float32, device=DEV)
            cap["count"], cap["xs"], cap["stored"] = 0, [], 0
            hook = layer.block_sparse_moe.routed_expert_down_proj \
                .register_forward_hook(lat_hook)
        t_load = time.time() - t0

        for ci in range(len(chunks)):
            h = hs[ci].to(DEV)
            S = h.shape[1]
            cpos = torch.arange(S, device=DEV)
            pids = cpos.unsqueeze(0)
            mask = None
            if not layer.is_linear_attn:
                mask = causal_mask(tcfg, h, cpos, pids)
            if res_blk is not None:
                h, br = layer(h, attention_mask=mask, past_key_values=None,
                              cache_position=cpos,
                              block_residual=bres[ci].to(DEV))
                bres[ci] = br.to("cpu", torch.bfloat16)
            else:
                h = layer(h, attention_mask=mask, past_key_values=None,
                          cache_position=cpos)
            hs[ci] = h.to("cpu", torch.bfloat16)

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

    json.dump(dict(moe_ordinal_to_transformer_layer=
                   {o: li for li, o in ord_of.items()},
                   latent_dim=HL, tokens=total, chunks=len(chunks)),
              open(f"{args.out}/mapping.json", "w"), indent=1)
    json.dump(stats, open(f"{args.out}/stats.json", "w"), indent=1)

    def fsha(p):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 22), b""):
                h.update(b)
        return h.hexdigest()

    fd_sha = subprocess.run(
        ["git", "-C", os.path.dirname(os.path.abspath(__file__)),
         "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    manifest = dict(
        master=dict(path=os.path.abspath(args.model), repo="Kimi-K3 mxfp4",
                    dtype="mxfp4_g32_compressed_tensors",
                    config_sha256=fsha(os.path.join(args.model,
                                                    "config.json")),
                    shards=len(ck.shards)),
        capture_space="latent (routed_expert_down_proj output)",
        situ=dict(beta=tcfg.activation_situ_beta,
                  linear_beta=tcfg.activation_situ_linear_beta),
        corpus=dict(dir=CORPUS_DIR, chunk=CHUNK, min_chunk=MIN_CHUNK,
                    chunks=len(chunks), tokens=total),
        rig=dict(file="k3_capture.py", fd_sha=fd_sha,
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
