"""GLM-5.2 expert loader for the srpoc builders ([X] 2026-08-07).

Master = official zai-org/GLM-5.2-FP8 (charter 13.1: packs come from the
full-precision official checkpoint, not the NVFP4 export). Expert
projections are stored per expert as fp8_e4m3 [out, in] with an f32
`.weight_scale_inv` sidecar, block 128x128: w = w_fp8 * scale_inv —
the same dequant the HF fp8 loader applies.

Key map (checkpoint -> quantizer names): w1 = gate_proj, w3 = up_proj,
w2 = down_proj; returned in quantizer form (in, out) f32 on DEV, like
sr_poc.load_expert_weights does for DS4.

GLM SwiGLU has NO clamp (modeling_glm_moe_dsa: silu(gate(x)) * up(x)).
The helpers here intentionally do NOT import DS4's SWIGLU_LIMIT — the
handoff footgun list calls this out explicitly.
"""
from __future__ import annotations

import json

import torch
import torch.nn.functional as F

from sr_poc import DEV, load_ckpt_tensor

BLOCK = 128
PROJ = {"w1": "gate_proj", "w3": "up_proj", "w2": "down_proj"}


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
    """SwiGLU intermediates, GLM semantics: NO clamp."""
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
    """Capture files are numbered by MoE ordinal (moonlight convention);
    /capture/mapping.json maps ordinal -> transformer layer."""
    with open("/capture/mapping.json") as f:
        m = json.load(f)["moe_ordinal_to_transformer_layer"]
    rev = {int(v): int(k) for k, v in m.items()}
    return rev[layer]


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

    # FD_SHA env wins: on a worktree mount the .git FILE points at the
    # unmounted parent repo, so in-container git cannot resolve HEAD
    # (the 2026-08-08 GLM build recorded "unknown" and needed a backfill)
    q_sha = os.environ.get("FD_SHA", "") or subprocess.run(
        ["git", "-C", os.environ.get("EXL3_REPO", "/fd"), "rev-parse",
         "HEAD"], capture_output=True, text=True).stdout.strip()
    prov = dict(
        master=dict(repo="zai-org/GLM-5.2-FP8", path="/model",
                    dtype="fp8_e4m3_block128",
                    config_sha256=fsha("/model/config.json")),
        capture=dict(path="/capture"),
        quantizer_sha=q_sha or "unknown",
        image=os.environ.get("MOET_IMAGE", "unknown"),
        sku=torch.cuda.get_device_name(0),
    )
    if extra:
        prov.update(extra)
    return prov
