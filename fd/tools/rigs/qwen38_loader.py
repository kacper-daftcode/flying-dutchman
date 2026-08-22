"""Qwen3.8-2.4T-A95B expert loader for the pack builders (2026-08-16).

Master = official Qwen/Qwen3.8-2.4T-A95B-FP8 (charter 13.1 note: a BF16
base checkpoint exists upstream but is 2x the storage; the FP8 export is
the official fine-grained block-128 release and was designated master by
the owner — recorded in provenance). Expert projections are stored per
expert as fp8_e4m3 [out, in] with an f32 `.weight_scale_inv` sidecar,
block 128x128: w = w_fp8 * scale_inv — the same dequant the HF fp8
loader applies (and the same rule as the GLM-5.2 master).

Key map (checkpoint -> quantizer names): w1 = gate_proj, w3 = up_proj,
w2 = down_proj; returned in quantizer form (in, out) f32 on DEV.

Geometry: 92 MoE layers (every layer is MoE - ordinal == transformer
index), 512 routed experts, hidden 8192, expert intermediate 2048.
Activation is plain SwiGLU (silu(gate) * up, NO clamp); the shared
expert and its sigmoid gate stay master-side (not packed), as do the
router, attention/DeltaNet stacks and the MTP module.
"""
from __future__ import annotations

import json

import torch
import torch.nn.functional as F

from sr_poc import DEV, load_ckpt_tensor

BLOCK = 128
PROJ = {"w1": "gate_proj", "w3": "up_proj", "w2": "down_proj"}
REPO = "Qwen/Qwen3.8-2.4T-A95B-FP8"


def dequant_fp8_block(w8: torch.Tensor, sinv: torch.Tensor) -> torch.Tensor:
    """[N, K] fp8_e4m3 + [ceil(N/128), ceil(K/128)] f32 -> [N, K] f32 on DEV."""
    w = w8.to(DEV).float()
    n, k = w.shape
    s = sinv.to(DEV).float()
    s = s.repeat_interleave(BLOCK, 0)[:n]
    s = s.repeat_interleave(BLOCK, 1)[:, :k]
    return w * s


def load_expert_weights(layer: int, expert: int) -> dict[str, torch.Tensor]:
    """Quantizer-form (k_in, n_out) f32 ground-truth weights for one expert."""
    out = {}
    for wn, proj in PROJ.items():
        base = f"model.layers.{layer}.mlp.experts.{expert}.{proj}"
        w = load_ckpt_tensor(base + ".weight")
        s = load_ckpt_tensor(base + ".weight_scale_inv")
        out[wn] = dequant_fp8_block(w, s).T.contiguous()
    return out


def swiglu_h(x: torch.Tensor, w1: torch.Tensor,
             w3: torch.Tensor) -> torch.Tensor:
    """SwiGLU intermediates, Qwen3.8 semantics: NO clamp."""
    return F.silu((x @ w1).float()) * (x @ w3).float()


def swiglu_block(x: torch.Tensor, w1, w3, w2) -> torch.Tensor:
    return swiglu_h(x, w1, w3) @ w2


def n_experts(layer: int) -> int:
    with open("/model/model.safetensors.index.json") as f:
        wm = json.load(f)["weight_map"]
    pref = f"model.layers.{layer}.mlp.experts."
    return 1 + max(int(k[len(pref):].split(".")[0])
                   for k in wm if k.startswith(pref))


def capture_ordinal(layer: int) -> int:
    """Every Qwen3.8 layer is MoE, so ordinal == transformer index; the
    mapping.json convention is kept for tool compatibility. mapping.json
    is written at the END of a full capture run — the interleaved
    campaign builds layers as their capture lands, so fall back to the
    identity before the file exists."""
    try:
        with open("/capture/mapping.json") as f:
            m = json.load(f)["moe_ordinal_to_transformer_layer"]
        rev = {int(v): int(k) for k, v in m.items()}
        return rev[layer]
    except FileNotFoundError:
        return layer


def provenance(extra: dict | None = None) -> dict:
    """Charter 12.3/13.1 pack provenance: master + capture + quantizer +
    image + SKU. Called inside the build container."""
    import hashlib
    import os
    import subprocess

    def fsha(p):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 22), b""):
                h.update(b)
        return h.hexdigest()

    q_sha = os.environ.get("FD_SHA", "") or subprocess.run(
        ["git", "-C", os.environ.get("EXL3_REPO", "/fd"), "rev-parse",
         "HEAD"], capture_output=True, text=True).stdout.strip()
    prov = dict(
        master=dict(repo=REPO, path="/model",
                    dtype="fp8_e4m3_block128",
                    note="official FP8 release designated master by owner "
                         "directive 2026-08-16 (BF16 base exists, 2x size)",
                    config_sha256=fsha("/model/config.json")),
        capture=dict(path="/capture"),
        quantizer_sha=q_sha or "unknown",
        image=os.environ.get("MOET_IMAGE", "unknown"),
        sku=torch.cuda.get_device_name(0),
    )
    if extra:
        prov.update(extra)
    return prov
