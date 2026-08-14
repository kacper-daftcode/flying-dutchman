"""Kimi-K3 expert loader for the srpoc builders ([X] 2026-08-09).

Master = official Kimi-K3 mxfp4 checkpoint (compressed-tensors; the
only artifact — charter 13.1 keeps the export-as-master exception).
Expert projections live in LATENT space (routed_expert_hidden_size
3584 <-> moe_intermediate 3072) as mxfp4 g32 pairs
`.weight_packed` (u8 nibbles, low = even k) + `.weight_scale`
(u8 e8m0): w = e2m1[nib] * 2^(scale-127), group 32 along in-features —
byte-equal to the canonical dequant_subset6.py of the K3 analysis kit
(validated in k3_capture --smoke).

Key map: w1 = gate (latent->I), w3 = up (latent->I), w2 = down
(I->latent) — checkpoint names already w1/w3/w2. Quantizer form
(in, out) f32 on DEV like the DS4/GLM loaders.

K3 activation = SiTU with BOTH transforms (modeling_kimi_linear
SituAndMul, beta=4.0, linear_beta=25.0):
    h = [beta*tanh(g/beta)*sigmoid(g)] * [lb*tanh(u/lb)]
NOT DS4's clamp, NOT GLM's plain silu*up — any H2 recompute must use
situ_h below.
"""
from __future__ import annotations

import json

import torch

from sr_poc import DEV, load_ckpt_tensor

SITU_BETA = 4.0
SITU_LINEAR_BETA = 25.0
LM = "language_model.model."

E2M1 = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float32)


def dequant_mxfp4(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """[N, K/2] u8 + [N, K/32] u8 e8m0 -> [N, K] f32 on DEV."""
    w = packed.view(torch.uint8).to(DEV)
    s = scale.view(torch.uint8).to(DEV)
    lo = (w & 0xF).long()
    hi = (w >> 4).long()
    nib = torch.stack((lo, hi), dim=-1).flatten(-2)
    sf = torch.exp2(s.float() - 127.0)
    return E2M1.to(DEV)[nib] * sf.repeat_interleave(32, dim=-1)


def load_expert_weights(layer: int, expert: int) -> dict[str, torch.Tensor]:
    """Quantizer-form (k_in, n_out) f32 latent-space weights."""
    out = {}
    base = f"{LM}layers.{layer}.block_sparse_moe.experts.{expert}"
    for wn in ("w1", "w2", "w3"):
        p = load_ckpt_tensor(f"{base}.{wn}.weight_packed")
        s = load_ckpt_tensor(f"{base}.{wn}.weight_scale")
        out[wn] = dequant_mxfp4(p, s).T.contiguous()
    return out


def situ_h(x: torch.Tensor, w1: torch.Tensor,
           w3: torch.Tensor) -> torch.Tensor:
    """SiTU intermediates, K3 semantics (both transforms, fp32)."""
    g = (x @ w1).float()
    u = (x @ w3).float()
    a = SITU_BETA * torch.tanh(g / SITU_BETA) * torch.sigmoid(g)
    u = SITU_LINEAR_BETA * torch.tanh(u / SITU_LINEAR_BETA)
    return a * u


def situ_block(x: torch.Tensor, w1, w3, w2) -> torch.Tensor:
    return situ_h(x, w1, w3) @ w2


def n_experts(layer: int) -> int:
    with open("/model/model.safetensors.index.json") as f:
        wm = json.load(f)["weight_map"]
    pref = f"{LM}layers.{layer}.block_sparse_moe.experts."
    return 1 + max(int(k[len(pref):].split(".")[0])
                   for k in wm if k.startswith(pref))


def capture_ordinal(layer: int) -> int:
    with open("/capture/mapping.json") as f:
        m = json.load(f)["moe_ordinal_to_transformer_layer"]
    rev = {int(v): int(k) for k, v in m.items()}
    return rev[layer]


def provenance(extra: dict | None = None) -> dict:
    """Charter 12.3 provenance; FD_SHA env wins (worktree-in-container)."""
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
        master=dict(repo="Kimi-K3 official mxfp4", path="/model",
                    dtype="mxfp4_g32_compressed_tensors",
                    config_sha256=fsha("/model/config.json")),
        capture=dict(path="/capture"),
        quantizer_sha=q_sha or "unknown",
        image=os.environ.get("MOET_IMAGE", "unknown"),
        sku=torch.cuda.get_device_name(0),
        situ=dict(beta=SITU_BETA, linear_beta=SITU_LINEAR_BETA),
    )
    if extra:
        prov.update(extra)
    return prov
