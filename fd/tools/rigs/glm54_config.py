#!/usr/bin/env python3
"""GLM-5.4 (`GlmLoopForConditionalGeneration`) config & SM120 EXL3 geometry helper.

Provides a zero-dependency parser/validator for GLM-5.4 Hugging Face configs,
loop-schedule helpers (78 physical layers -> 106 effective loop slots), and
SM120 EXL3 wide/x4c cubin filename/grid mappings for TP1 (I=2048, geom=0),
TP4 (I=512, geom=1), and TP8 (I=256, geom=2).

Compatibility note (v1.4.2 base):
  This fork is pinned at exllamav3 v1.4.2 (see UPSTREAM.md). Full in-tree
  `GlmLoopModel` execution/conversion requires upstream v1.4.6..v1.7.6 base
  primitives not present on v1.4.2 (see `V142_COMPAT_DELTA` below); this rig
  supplies the config, loop-schedule, and TP-slice geometry contract cleanly
  without destabilizing the v1.4.2 architecture tree.

Paths follow the generic mount convention (`/model/config.json`), overridable
via `--config` or `FD_GLM54_CONFIG`.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
from pathlib import Path
from typing import Any

ARCH_STRING = "GlmLoopForConditionalGeneration"
DEFAULT_CONFIG_PATH = "/model/config.json"

# Exact gap between flying-dutchman's pinned v1.4.2 base and the v1.7.6
# GlmLoopModel / conversion stack:
V142_COMPAT_DELTA: tuple[str, ...] = (
    "Config.__init__(..., config_key='text_config') nested-config reader",
    "MLAttention DSA-on-MLA extensions (indexer_mode, index_n_heads, index_head_dim, "
    "index_topk, tp_affinity, table_scale, _lora_any, _out, _host_seqlens, tp_export/tp_import)",
    "dsa_attn MLA-latent extensions (q_pe, out_latent, _stage_packed_pool)",
    "exllamav3/architecture/glm_moe_dsa_mtp.py (GlmMoeDsaMTPModel)",
    "exllamav3/util/device_copy.py (to_device)",
    "Model.conversion_schedule() multi-pass loop capture + convert_model.py pending_H / "
    "pending_aff / --multi_bits + exllamav3/conversion/moe_affinity.py + compile.py qtensors_dir",
)

SUPPORTED_EXL3_K: tuple[int, ...] = (3, 4, 5, 6)
TP_GEOM_MAP: dict[int, tuple[int, int]] = {
    # tp -> (geom_id, size_i) for H=6144, moe_intermediate_size=2048
    1: (0, 2048),
    4: (1, 512),
    8: (2, 256),
}


@dataclasses.dataclass(frozen=True)
class Glm54Config:
    """Validated GLM-5.4 (`GlmLoopForConditionalGeneration`) text configuration."""

    architecture: str
    hidden_size: int
    num_q_heads: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    num_hidden_layers: int
    loop_prelude_layers: int
    loop_layers: int
    loop_cycles: int
    loop_coda_layers: int
    loop_swa_window: int
    index_n_heads: int
    index_head_dim: int
    index_topk: int
    indexer_types: tuple[str, ...]
    intermediate_size: int
    moe_intermediate_size: int
    num_shared_experts: int
    num_experts: int
    num_experts_per_tok: int
    routed_scaling_factor: float
    first_k_dense_replace: int
    mlp_layer_types: tuple[str, ...]
    n_group: int
    topk_group: int
    scoring_func: str
    topk_method: str
    norm_topk_prob: bool
    rms_norm_eps: float
    tie_word_embeddings: bool
    vocab_size: int
    rope_theta: float
    mrope_section: tuple[int, ...]
    num_mtp_layers: int

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def loop_start(self) -> int:
        return self.loop_prelude_layers

    @property
    def loop_end(self) -> int:
        return self.loop_prelude_layers + self.loop_layers

    @property
    def effective_layers(self) -> int:
        return (
            self.loop_prelude_layers
            + self.loop_layers * self.loop_cycles
            + self.loop_coda_layers
        )

    def loop_layer_map(self) -> list[int]:
        """Expand physical layers to effective execution slots (e.g. 78 -> 106)."""
        loop = list(range(self.loop_start, self.loop_end))
        return (
            list(range(self.loop_start))
            + loop * self.loop_cycles
            + list(range(self.loop_end, self.num_hidden_layers))
        )

    def effective_to_physical(self, slot: int) -> int:
        if not (0 <= slot < self.effective_layers):
            raise ValueError(
                f"effective slot {slot} out of range [0, {self.effective_layers})"
            )
        if slot < self.loop_prelude_layers:
            return slot
        loop_span = self.loop_layers * self.loop_cycles
        if slot < self.loop_prelude_layers + loop_span:
            return self.loop_prelude_layers + (slot - self.loop_prelude_layers) % self.loop_layers
        return (
            self.loop_prelude_layers
            + self.loop_layers
            + (slot - self.loop_prelude_layers - loop_span)
        )

    def slot_region(self, slot: int) -> str:
        if not (0 <= slot < self.effective_layers):
            raise ValueError(
                f"effective slot {slot} out of range [0, {self.effective_layers})"
            )
        if slot < self.loop_prelude_layers:
            return "prelude"
        offset = slot - self.loop_prelude_layers
        loop_span = self.loop_layers * self.loop_cycles
        if offset < loop_span:
            return f"cycle{offset // self.loop_layers}"
        return "coda"

    def is_looped(self, phys_layer: int) -> bool:
        return self.loop_start <= phys_layer < self.loop_end

    def moe_layer_indices(self) -> list[int]:
        return [
            idx
            for idx, kind in enumerate(self.mlp_layer_types[: self.num_hidden_layers])
            if kind == "sparse"
        ]

    def conversion_schedule(self) -> list[tuple[int, int, str]]:
        """Physical-layer conversion schedule `(phys_layer, cycle_instance, mode)`.

        Cycles `0 .. loop_cycles - 2` run in `'capture'` mode (Hessians + MoE
        affinities accumulated across cycles); the final cycle runs in `'full'`
        mode to merge captures and quantize once per physical layer.
        """
        steps: list[tuple[int, int, str]] = [
            (idx, 0, "full") for idx in range(self.loop_start)
        ]
        for cyc in range(self.loop_cycles):
            mode = "full" if cyc == self.loop_cycles - 1 else "capture"
            for idx in range(self.loop_start, self.loop_end):
                steps.append((idx, cyc, mode))
        for idx in range(self.loop_end, self.num_hidden_layers):
            steps.append((idx, 0, "full"))
        return steps

    def tp_slice_geometry(
        self,
        tp: int,
        *,
        bits: tuple[int, ...] = (3, 4, 5),
        l2_policy: str = "evict_first",
        x4c_struct: str = "x4c",
    ) -> dict[str, Any]:
        """Return SM120 EXL3 wide/x4c launcher geometry and cubin names for `tp`."""
        if tp not in TP_GEOM_MAP:
            raise ValueError(f"Unsupported TP={tp}; expected one of {sorted(TP_GEOM_MAP)}")
        if self.hidden_size != 6144:
            raise ValueError(f"Expected hidden_size=6144, got {self.hidden_size}")
        if self.moe_intermediate_size % tp != 0:
            raise ValueError(
                f"moe_intermediate_size={self.moe_intermediate_size} not divisible by TP={tp}"
            )
        geom, expected_i = TP_GEOM_MAP[tp]
        size_i = self.moe_intermediate_size // tp
        if size_i != expected_i:
            raise ValueError(
                f"TP={tp} slice size_i={size_i} != expected {expected_i} for geom={geom}"
            )
        pol_tag = "l2norm" if l2_policy in ("evict_normal", "l2norm") else "l2ef"
        up_suffix = "" if geom == 0 else f"_n{size_i}"
        dn_suffix = "_n6144" if geom == 0 else f"_k{size_i}_n6144"

        wide_canons: dict[int, dict[str, str]] = {}
        x4c_canons: dict[int, dict[str, str]] = {}
        for k in bits:
            if k not in SUPPORTED_EXL3_K:
                raise ValueError(f"Unsupported EXL3 K={k}; expected in {SUPPORTED_EXL3_K}")
            wide_rec = {
                "up_cubin": f"uk{k}_m8w_k6144{up_suffix}.cubin",
                "dn_cubin": f"dk{k}_m8g{dn_suffix}.cubin",
                "up_entry": f"exl3_wave_uk{k}cb2",
                "dn_entry": f"exl3_wave_dk{k}cb2",
            }
            x4c_rec = {
                "up_cubin": f"uk{k}_m16{x4c_struct}_k6144{up_suffix}.cubin",
                "dn_cubin": f"dk{k}_m16{x4c_struct}{dn_suffix}.cubin",
                "up_entry": f"exl3_wave_uk{k}cb2",
                "dn_entry": f"exl3_wave_dk{k}cb2",
            }
            if geom in (1, 2):
                wide_rec["sass_up_cubin"] = f"glm54_moe_uk{k}_m8g_k6144_n{size_i}_{pol_tag}.cubin"
                wide_rec["sass_dn_cubin"] = f"glm54_moe_dk{k}_m8g_k{size_i}_n6144_{pol_tag}.cubin"
                wide_rec["sass_up_entry"] = f"glm54_moe_uk{k}_m8g_k6144_n{size_i}_{pol_tag}"
                wide_rec["sass_dn_entry"] = f"glm54_moe_dk{k}_m8g_k{size_i}_n6144_{pol_tag}"
                if k in (3, 4):
                    x4c_rec["sass_up_cubin"] = f"glm54_moe_x4c_uk{k}_k6144_n{size_i}_{pol_tag}.cubin"
                    x4c_rec["sass_dn_cubin"] = f"glm54_moe_x4c_dk{k}_k{size_i}_n6144_{pol_tag}.cubin"
                    x4c_rec["sass_up_entry"] = f"glm54_moe_x4c_uk{k}_k6144_n{size_i}_{pol_tag}"
                    x4c_rec["sass_dn_entry"] = f"glm54_moe_x4c_dk{k}_k{size_i}_n6144_{pol_tag}"
            wide_canons[k] = wide_rec
            x4c_canons[k] = x4c_rec

        return {
            "tp": tp,
            "geom": geom,
            "H": self.hidden_size,
            "I": size_i,
            "wide": {
                "up_groups_per_slot": size_i // 32,
                "dn_groups_per_slot": self.hidden_size // 32,
                "up_block_threads": 512,
                "dn_block_threads": 256 if size_i in (256, 512) else 512,
                "canons": wide_canons,
            },
            "x4c": {
                "up_groups_per_slot": size_i // 128,
                "dn_groups_per_slot": self.hidden_size // 128,
                "up_block_threads": 512,
                "dn_block_threads": 512,
                "canons": x4c_canons,
            },
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Glm54Config":
        archs = raw.get("architectures") or []
        if len(archs) != 1 or archs[0] != ARCH_STRING:
            raise ValueError(
                f"Expected architectures=[{ARCH_STRING!r}], got {archs!r}"
            )
        tc = raw.get("text_config") if isinstance(raw.get("text_config"), dict) else raw

        def req(key: str, typ: type):
            if key not in tc:
                raise KeyError(f"Missing required config key: {key}")
            val = tc[key]
            if not isinstance(val, typ):
                raise TypeError(f"Key {key}: expected {typ.__name__}, got {type(val).__name__}")
            return val

        num_layers = req("num_hidden_layers", int)
        prelude = req("loop_prelude_layers", int)
        loop_l = req("loop_layers", int)
        cycles = int(tc.get("loop_cycles", 2))
        coda = req("loop_coda_layers", int)
        swa = int(tc.get("loop_swa_window", 128))
        if prelude < 0 or coda < 0 or loop_l < 1 or cycles < 2:
            raise ValueError(
                f"Invalid loop layout: P={prelude}, L={loop_l}, K={cycles}, C={coda}"
            )
        if prelude + loop_l + coda != num_layers:
            raise ValueError(
                f"P + L + C ({prelude + loop_l + coda}) != num_hidden_layers ({num_layers})"
            )
        if swa <= 0:
            raise ValueError(f"loop_swa_window must be > 0, got {swa}")

        indexer_types = tuple(tc.get("indexer_types") or ["full"] * num_layers)
        if (
            len(indexer_types) < num_layers
            or not all(t in ("full", "shared") for t in indexer_types)
            or indexer_types[0] != "full"
        ):
            raise ValueError(f"Unexpected indexer_types: {indexer_types[:8]}...")

        if tc.get("rope_interleave") is False:
            raise ValueError("GlmLoop requires rope_interleave=True")
        if tc.get("indexer_rope_interleave") is False:
            raise ValueError("GlmLoop requires indexer_rope_interleave=True")
        if tc.get("hidden_act", "silu") != "silu":
            raise ValueError(f"Expected hidden_act='silu', got {tc.get('hidden_act')!r}")

        first_k_dense = int(tc.get("first_k_dense_replace", 3))
        mlp_types = tuple(
            tc.get("mlp_layer_types")
            or ["dense" if i < first_k_dense else "sparse" for i in range(num_layers)]
        )
        if len(mlp_types) < num_layers or not all(t in ("dense", "sparse") for t in mlp_types):
            raise ValueError("Unexpected mlp_layer_types")

        n_group = int(tc.get("n_group", 1))
        topk_group = int(tc.get("topk_group", 1))
        if n_group != 1 or topk_group != 1:
            raise ValueError(
                f"Group-limited routing unsupported (n_group={n_group}, topk_group={topk_group})"
            )
        scoring = str(tc.get("scoring_func", "sigmoid"))
        topk_method = str(tc.get("topk_method", "noaux_tc"))
        norm_topk_prob = bool(tc.get("norm_topk_prob", True))
        if scoring != "sigmoid" or topk_method != "noaux_tc" or not norm_topk_prob:
            raise ValueError(
                f"Unexpected routing config: scoring={scoring!r}, "
                f"topk_method={topk_method!r}, norm_topk_prob={norm_topk_prob!r}"
            )

        rope_params = tc.get("rope_parameters") or {}
        rope_theta = float(
            tc.get("rope_theta", rope_params.get("rope_theta", 8000000.0))
        )
        mrope_section = tuple(int(x) for x in rope_params.get("mrope_section", ()))

        return cls(
            architecture=archs[0],
            hidden_size=req("hidden_size", int),
            num_q_heads=req("num_attention_heads", int),
            q_lora_rank=req("q_lora_rank", int),
            kv_lora_rank=req("kv_lora_rank", int),
            qk_nope_head_dim=req("qk_nope_head_dim", int),
            qk_rope_head_dim=req("qk_rope_head_dim", int),
            v_head_dim=req("v_head_dim", int),
            num_hidden_layers=num_layers,
            loop_prelude_layers=prelude,
            loop_layers=loop_l,
            loop_cycles=cycles,
            loop_coda_layers=coda,
            loop_swa_window=swa,
            index_n_heads=req("index_n_heads", int),
            index_head_dim=req("index_head_dim", int),
            index_topk=req("index_topk", int),
            indexer_types=indexer_types,
            intermediate_size=req("intermediate_size", int),
            moe_intermediate_size=req("moe_intermediate_size", int),
            num_shared_experts=int(tc.get("n_shared_experts", 1)),
            num_experts=req("n_routed_experts", int),
            num_experts_per_tok=int(tc.get("num_experts_per_tok", 8)),
            routed_scaling_factor=float(tc.get("routed_scaling_factor", 2.5)),
            first_k_dense_replace=first_k_dense,
            mlp_layer_types=mlp_types,
            n_group=n_group,
            topk_group=topk_group,
            scoring_func=scoring,
            topk_method=topk_method,
            norm_topk_prob=norm_topk_prob,
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-5)),
            tie_word_embeddings=bool(tc.get("tie_word_embeddings", raw.get("tie_word_embeddings", False))),
            vocab_size=req("vocab_size", int),
            rope_theta=rope_theta,
            mrope_section=mrope_section,
            num_mtp_layers=int(tc.get("num_nextn_predict_layers", 0)),
        )

    @classmethod
    def from_file(cls, path: str | os.PathLike[str]) -> "Glm54Config":
        p = Path(path)
        if p.is_dir():
            p = p / "config.json"
        with p.open("r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--config",
        default=os.environ.get("FD_GLM54_CONFIG", DEFAULT_CONFIG_PATH),
        help="Path to model directory or config.json (default: $FD_GLM54_CONFIG or /model/config.json)",
    )
    ap.add_argument(
        "--tp",
        type=int,
        choices=(1, 4, 8),
        default=8,
        help="Tensor-parallel slice geometry to inspect (default: 8)",
    )
    ap.add_argument("--json", action="store_true", help="Emit JSON summary")
    args = ap.parse_args()

    cfg = Glm54Config.from_file(args.config)
    geom = cfg.tp_slice_geometry(args.tp)
    sched = cfg.conversion_schedule()
    summary = {
        "architecture": cfg.architecture,
        "hidden_size": cfg.hidden_size,
        "moe_intermediate_size": cfg.moe_intermediate_size,
        "num_experts": cfg.num_experts,
        "num_experts_per_tok": cfg.num_experts_per_tok,
        "physical_layers": cfg.num_hidden_layers,
        "effective_layers": cfg.effective_layers,
        "loop_layout": {
            "prelude": cfg.loop_prelude_layers,
            "loop": cfg.loop_layers,
            "cycles": cfg.loop_cycles,
            "coda": cfg.loop_coda_layers,
            "swa_window": cfg.loop_swa_window,
        },
        "moe_layers": len(cfg.moe_layer_indices()),
        "conversion_steps": len(sched),
        "capture_steps": sum(1 for _, _, m in sched if m == "capture"),
        "full_steps": sum(1 for _, _, m in sched if m == "full"),
        "tp_geometry": geom,
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"{cfg.architecture}: H={cfg.hidden_size}, moe_inter={cfg.moe_intermediate_size}, "
            f"E={cfg.num_experts}, top-{cfg.num_experts_per_tok}, "
            f"{cfg.num_hidden_layers} physical -> {cfg.effective_layers} effective slots "
            f"({cfg.loop_prelude_layers} + {cfg.loop_cycles}*{cfg.loop_layers} + {cfg.loop_coda_layers})"
        )
        print(
            f"TP{args.tp} (geom={geom['geom']}, I={geom['I']}): "
            f"wide up={geom['wide']['up_groups_per_slot']}x{geom['wide']['up_block_threads']}t "
            f"dn={geom['wide']['dn_groups_per_slot']}x{geom['wide']['dn_block_threads']}t | "
            f"x4c up={geom['x4c']['up_groups_per_slot']}x{geom['x4c']['up_block_threads']}t "
            f"dn={geom['x4c']['dn_groups_per_slot']}x{geom['x4c']['dn_block_threads']}t"
        )
        for k, rec in geom["wide"]["canons"].items():
            print(f"  wide K={k}: {rec['up_cubin']} + {rec['dn_cubin']}")
            if "sass_up_cubin" in rec:
                print(f"         (sass fallback: {rec['sass_up_cubin']} + {rec['sass_dn_cubin']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
