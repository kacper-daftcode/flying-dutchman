#!/usr/bin/env python3
"""Canonical CUDA-event microbench for the EXL3 kernel campaign."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F

from lab_common import (
    BENCH_SCHEMA_VERSION,
    CANONICAL_M,
    DEFAULT_PEAK_GB_S,
    HIDDEN,
    INTERMEDIATE,
    MUL1_MULT,
    TOP_K,
    effective_bandwidth,
    git_dirty,
    git_sha,
    gpu_metadata,
    time_cuda_us,
    validate_timing_budget,
    write_json_atomic,
)

from exl3_import import load_exl3

DEVICE = "cuda:0"
NUM_EXPERTS = 256


class RotatingCalls:
    """Round-robin call bank used to keep weight working sets out of L2."""

    def __init__(self, calls: list[Callable[[], Any]]) -> None:
        if not calls:
            raise ValueError("rotation requires at least one call")
        self.calls = calls
        self.index = 0

    def __call__(self) -> Any:
        call = self.calls[self.index]
        self.index = (self.index + 1) % len(self.calls)
        return call()

    def prime(self) -> list[Any]:
        """Run every set once, returning launch/autotune metadata."""
        return [call() for call in self.calls]


@dataclass(frozen=True)
class Stream:
    name: str
    k: int
    n: int
    bits: int
    codebook: str

    @property
    def selectors(self) -> tuple[int, int]:
        if self.codebook == "3INST":
            return 0, 0
        if self.codebook == "MUL1":
            return 0, MUL1_MULT
        raise ValueError(f"unsupported codebook: {self.codebook}")


class PackedProjection:
    """Synthetic packed matrices plus device pointer tables."""

    def __init__(self, stream: Stream, experts: int) -> None:
        self.stream = stream
        self.trellis = [
            torch.randint(
                -(1 << 15),
                1 << 15,
                (
                    stream.k // 16,
                    stream.n // 16,
                    stream.bits * 16,
                ),
                dtype=torch.int16,
                device=DEVICE,
            )
            for _ in range(experts)
        ]
        self.suh = [
            (torch.randn(stream.k, device=DEVICE) * 0.1).half()
            for _ in range(experts)
        ]
        self.svh = [
            (torch.randn(stream.n, device=DEVICE) * 0.1).half()
            for _ in range(experts)
        ]
        self.tables = tuple(
            torch.tensor(
                [tensor.data_ptr() for tensor in tensors],
                dtype=torch.int64,
                device=DEVICE,
            )
            for tensors in (self.trellis, self.suh, self.svh)
        )

    def weight_bytes(self, assignments: int) -> int:
        stream = self.stream
        return stream.k * stream.n * stream.bits // 8 * assignments

    def resident_weight_bytes(self) -> int:
        return sum(
            tensor.numel() * tensor.element_size()
            for tensors in (self.trellis, self.suh, self.svh)
            for tensor in tensors
        )

    def resident_weight_bytes_per_expert(self) -> int:
        return sum(
            tensors[0].numel() * tensors[0].element_size()
            for tensors in (self.trellis, self.suh, self.svh)
        )

    def weight_storage_ptrs(self) -> set[int]:
        return {
            tensor.data_ptr()
            for tensors in (self.trellis, self.suh, self.svh)
            for tensor in tensors
        }


def weight_set_count(args: argparse.Namespace) -> int:
    return args.rotation_sets if args.mode == "cold" else 1


def require_disjoint_weight_sets(weight_sets: list[Any]) -> None:
    """Reject dangling/aliased pointer-table rotations.

    Pointer tables contain raw addresses and do not own their backing tensors.
    Every call object must therefore retain its tensors, and cold replicas must
    have disjoint allocations.
    """
    seen: set[int] = set()
    for index, weight_set in enumerate(weight_sets):
        pointers = weight_set.weight_storage_ptrs()
        overlap = seen & pointers
        if overlap:
            raise RuntimeError(
                f"weight rotation set {index} aliases {len(overlap)} "
                "allocation(s) from an earlier set"
            )
        seen.update(pointers)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--iters", type=int, default=500)
    parser.add_argument("--peak-gbps", type=float, default=DEFAULT_PEAK_GB_S)
    parser.add_argument(
        "--mode",
        choices=("hot", "cold"),
        default="hot",
        help="hot repeats one weight set; cold round-robins weight replicas",
    )
    parser.add_argument(
        "--rotation-sets",
        type=int,
        default=4,
        help="number of weight replicas in cold mode (default: 4)",
    )
    parser.add_argument(
        "--kernels",
        default="gemm,mgemm,layer,moe,wave",
        help="comma-separated subset: gemm,mgemm,layer,moe,wave",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="development-only M={1,4}, 5 warmups, 10 iterations",
    )
    return parser.parse_args()


def add_record(
    payload: dict[str, Any],
    output: str,
    *,
    kernel: str,
    shape: dict[str, Any],
    plan: str,
    codebook: str,
    variant: str,
    us: float,
    byte_count: int,
    peak_gb_s: float,
    launch_cfg: dict[str, Any],
    resident_weight_bytes: int | None = None,
) -> None:
    gb_s, pct_peak = effective_bandwidth(byte_count, us, peak_gb_s)
    cache = {
        "mode": payload["mode"],
        "rotation_sets": payload["rotation"]["sets"],
        "weight_sets_disjoint": True,
        "weight_bytes_per_set": (
            byte_count if resident_weight_bytes is None else resident_weight_bytes
        ),
    }
    cache["working_set_bytes"] = (
        cache["weight_bytes_per_set"] * cache["rotation_sets"]
    )
    cache["intervening_weight_bytes"] = (
        cache["weight_bytes_per_set"] * max(cache["rotation_sets"] - 1, 0)
    )
    l2_bytes = payload["gpu"].get("l2_cache_bytes")
    if l2_bytes:
        cache["working_set_over_l2"] = round(
            cache["working_set_bytes"] / l2_bytes, 3
        )
        cache["intervening_over_l2"] = round(
            cache["intervening_weight_bytes"] / l2_bytes, 3
        )
    record = {
        "kernel": kernel,
        "shape": shape,
        "plan": plan,
        "codebook": codebook,
        "variant": variant,
        "us": round(us, 4),
        "GB_s_eff": round(gb_s, 3),
        "pct_peak": round(pct_peak, 3),
        "bytes_effective": byte_count,
        "cache": cache,
        "launch_cfg": launch_cfg,
        "status": "pass",
    }
    payload["records"].append(record)
    write_json_atomic(output, payload)
    print(
        f"{kernel:<12} {variant:<22} M={shape['M']:<4} "
        f"{us:9.2f} us  {gb_s:8.1f} GB/s  {pct_peak:5.1f}%"
    )


def mgemm_floor_us(ext: Any, warmup: int, iters: int) -> float:
    """Zero-work mgemm floor (k=n=256, one expert): the in-kernel barrier
    train's fixed cost, and a co-tenancy/clock canary for the whole run."""
    stream = Stream("canary", 256, 256, 2, "3INST")
    packed = PackedProjection(stream, 1)
    a = (torch.randn(1, 1, 256, device=DEVICE) * 0.05).half()
    a_had = torch.empty_like(a)
    output = torch.empty(1, 1, 256, device=DEVICE, dtype=torch.half)
    indices = torch.zeros((1, 1), dtype=torch.int64, device=DEVICE)

    def call() -> int:
        return ext.exl3_mgemm(
            a,
            packed.tables[0],
            output,
            packed.tables[1],
            a_had,
            packed.tables[2],
            indices,
            None,
            stream.bits,
            -1,
            0,
            0,
            -1,
            -1,
            0,
            1,
        )

    call()
    return time_cuda_us(call, warmup, iters)


def bench_single_gemm(
    ext: Any,
    payload: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    for codebook in ("3INST", "MUL1"):
        stream = Stream("w13", HIDDEN, INTERMEDIATE, 2, codebook)
        packeds = [
            PackedProjection(stream, 1) for _ in range(weight_set_count(args))
        ]
        require_disjoint_weight_sets(packeds)
        a = (torch.randn(1, HIDDEN, device=DEVICE) * 0.05).half()
        a_had = torch.empty_like(a)
        output = torch.empty(1, INTERMEDIATE, device=DEVICE, dtype=torch.half)
        mcg_mult, mul1_mult = stream.selectors

        def make_call(packed: PackedProjection) -> Callable[[], int]:
            def call() -> int:
                return ext.exl3_gemm(
                    a,
                    packed.trellis[0],
                    output,
                    packed.suh[0],
                    a_had,
                    packed.svh[0],
                    -1,
                    bool(mcg_mult),
                    bool(mul1_mult),
                    -1,
                )

            return call

        rotation = RotatingCalls([make_call(packed) for packed in packeds])
        shape_indices = [int(value) for value in rotation.prime()]
        us = time_cuda_us(rotation, args.warmup, args.iters)
        add_record(
            payload,
            args.output,
            kernel="exl3_gemm",
            shape={"M": 1, "Kdim": HIDDEN, "N": INTERMEDIATE, "top_k": 1},
            plan="single-K2",
            codebook=codebook,
            variant="single-B-auto",
            us=us,
            byte_count=packeds[0].weight_bytes(1),
            peak_gb_s=args.peak_gbps,
            launch_cfg={
                "mode": "autotune",
                "shape_idx": shape_indices[0],
                "shape_indices_by_set": shape_indices,
            },
            resident_weight_bytes=packeds[0].resident_weight_bytes(),
        )
        del packeds


def bench_projection(
    ext: Any,
    payload: dict[str, Any],
    args: argparse.Namespace,
    m_values: tuple[int, ...],
    stream: Stream,
    plan: str,
    reduction: bool,
) -> None:
    packeds = [
        PackedProjection(stream, TOP_K) for _ in range(weight_set_count(args))
    ]
    require_disjoint_weight_sets(packeds)
    mcg_mult, mul1_mult = stream.selectors
    for m in m_values:
        assignments = m * TOP_K
        a = (
            torch.randn(assignments, 1, stream.k, device=DEVICE) * 0.05
        ).half()
        a_had = torch.empty_like(a)
        output_dtype = torch.float if reduction else torch.half
        output = torch.zeros(
            assignments,
            1,
            stream.n,
            dtype=output_dtype,
            device=DEVICE,
        )
        indices = (
            torch.arange(assignments, device=DEVICE, dtype=torch.int64)
            .remainder(TOP_K)
            .view(1, -1)
            .contiguous()
        )
        weights = None
        num_tokens = 1
        if reduction:
            weights = torch.full(
                (1, assignments),
                1.0 / TOP_K,
                dtype=torch.half,
                device=DEVICE,
            )
            num_tokens = m

        def make_call(packed: PackedProjection) -> Callable[[], int]:
            def call() -> int:
                return ext.exl3_mgemm(
                    a,
                    packed.tables[0],
                    output,
                    packed.tables[1],
                    a_had,
                    packed.tables[2],
                    indices,
                    weights,
                    stream.bits,
                    -1,
                    mcg_mult,
                    mul1_mult,
                    -1,
                    -1,
                    0,
                    num_tokens,
                )

            return call

        rotation = RotatingCalls([make_call(packed) for packed in packeds])
        shape_indices = [int(value) for value in rotation.prime()]
        us = time_cuda_us(rotation, args.warmup, args.iters)
        add_record(
            payload,
            args.output,
            kernel="exl3_mgemm",
            shape={
                "M": m,
                "Kdim": stream.k,
                "N": stream.n,
                "top_k": TOP_K,
                "assignments": assignments,
                "reduction": reduction,
            },
            plan=plan,
            codebook=stream.codebook,
            variant=stream.name,
            us=us,
            byte_count=packeds[0].weight_bytes(assignments),
            peak_gb_s=args.peak_gbps,
            launch_cfg={
                "mode": "autotune",
                "shape_idx": shape_indices[0],
                "shape_indices_by_set": shape_indices,
                "num_tokens": num_tokens,
            },
            resident_weight_bytes=packeds[0].resident_weight_bytes(),
        )
        del a, a_had, output, indices, weights
    del packeds


class LayerStep:
    """The six-mgemm serving unit for base(2,2,1)+delta(2,2,3)."""

    def __init__(self, ext: Any, m: int) -> None:
        self.ext = ext
        self.m = m
        self.assignments = m * TOP_K
        self.streams = {
            "g_base": PackedProjection(
                Stream("g_base", HIDDEN, INTERMEDIATE, 2, "3INST"), TOP_K
            ),
            "u_base": PackedProjection(
                Stream("u_base", HIDDEN, INTERMEDIATE, 2, "3INST"), TOP_K
            ),
            "d_base": PackedProjection(
                Stream("d_base", INTERMEDIATE, HIDDEN, 1, "3INST"), TOP_K
            ),
            "g_delta": PackedProjection(
                Stream("g_delta", HIDDEN, INTERMEDIATE, 2, "MUL1"), TOP_K
            ),
            "u_delta": PackedProjection(
                Stream("u_delta", HIDDEN, INTERMEDIATE, 2, "MUL1"), TOP_K
            ),
            "d_delta": PackedProjection(
                Stream("d_delta", INTERMEDIATE, HIDDEN, 3, "MUL1"), TOP_K
            ),
        }
        self.x = (
            torch.randn(self.assignments, 1, HIDDEN, device=DEVICE) * 0.05
        ).half()
        self.a_had = torch.empty_like(self.x)
        self.h_had = torch.empty(
            self.assignments,
            1,
            INTERMEDIATE,
            device=DEVICE,
            dtype=torch.half,
        )
        self.indices = (
            torch.arange(self.assignments, device=DEVICE, dtype=torch.int64)
            .remainder(TOP_K)
            .view(1, -1)
            .contiguous()
        )
        self.weights = torch.full(
            (1, self.assignments),
            1.0 / TOP_K,
            device=DEVICE,
            dtype=torch.half,
        )
        self.intermediate = {
            name: torch.zeros(
                self.assignments,
                1,
                INTERMEDIATE,
                device=DEVICE,
                dtype=torch.half,
            )
            for name in ("g_base", "u_base", "g_delta", "u_delta")
        }
        self.output = {
            name: torch.zeros(
                self.assignments,
                1,
                HIDDEN,
                device=DEVICE,
                dtype=torch.float,
            )
            for name in ("d_base", "d_delta")
        }

    def _mgemm(
        self,
        name: str,
        a: torch.Tensor,
        output: torch.Tensor,
        a_had: torch.Tensor,
        weights: torch.Tensor | None,
        num_tokens: int,
    ) -> int:
        packed = self.streams[name]
        stream = packed.stream
        mcg_mult, mul1_mult = stream.selectors
        return self.ext.exl3_mgemm(
            a,
            packed.tables[0],
            output,
            packed.tables[1],
            a_had,
            packed.tables[2],
            self.indices,
            weights,
            stream.bits,
            -1,
            mcg_mult,
            mul1_mult,
            -1,
            -1,
            0,
            num_tokens,
        )

    def __call__(self) -> tuple[int, ...]:
        cfg = [
            self._mgemm(
                name,
                self.x,
                self.intermediate[name],
                self.a_had,
                None,
                1,
            )
            for name in ("g_base", "u_base", "g_delta", "u_delta")
        ]
        gate = (
            self.intermediate["g_base"].float()
            + self.intermediate["g_delta"].float()
        )
        up = (
            self.intermediate["u_base"].float()
            + self.intermediate["u_delta"].float()
        )
        hidden = (F.silu(gate) * up).half()
        cfg.append(
            self._mgemm(
                "d_base",
                hidden,
                self.output["d_base"],
                self.h_had,
                self.weights,
                self.m,
            )
        )
        cfg.append(
            self._mgemm(
                "d_delta",
                hidden,
                self.output["d_delta"],
                self.h_had,
                self.weights,
                self.m,
            )
        )
        return tuple(int(value) for value in cfg)

    def weight_bytes(self) -> int:
        return sum(
            packed.weight_bytes(self.assignments)
            for packed in self.streams.values()
        )

    def resident_weight_bytes(self) -> int:
        return sum(
            packed.resident_weight_bytes() for packed in self.streams.values()
        )

    def weight_storage_ptrs(self) -> set[int]:
        return set().union(
            *(packed.weight_storage_ptrs() for packed in self.streams.values())
        )


def bench_layer(
    ext: Any,
    payload: dict[str, Any],
    args: argparse.Namespace,
    m_values: tuple[int, ...],
) -> None:
    for m in m_values:
        steps = [LayerStep(ext, m) for _ in range(weight_set_count(args))]
        require_disjoint_weight_sets(steps)
        rotation = RotatingCalls(steps)
        shape_indices_by_set = [
            list(values) for values in rotation.prime()
        ]
        us = time_cuda_us(rotation, args.warmup, args.iters)
        add_record(
            payload,
            args.output,
            kernel="layer_6mgemm",
            shape={
                "M": m,
                "H": HIDDEN,
                "I": INTERMEDIATE,
                "top_k": TOP_K,
                "assignments": m * TOP_K,
            },
            plan="base-221+delta-223",
            codebook="3INST+MUL1",
            variant="six-call-plus-SwiGLU",
            us=us,
            byte_count=steps[0].weight_bytes(),
            peak_gb_s=args.peak_gbps,
            launch_cfg={
                "mode": "autotune",
                "shape_indices": shape_indices_by_set[0],
                "shape_indices_by_set": shape_indices_by_set,
                "num_tokens_down": m,
            },
            resident_weight_bytes=steps[0].resident_weight_bytes(),
        )
        del steps, rotation
        torch.cuda.empty_cache()


class FusedMoeStep:
    """Single-plan exl3_moe step for one codebook and one (Kg, Ku, Kd) plan.

    Kg == Ku == Kd runs the compile-time-K instances; mixed plans (both
    serving plans: base 2,2,1 and delta 2,2,3) hit the runtime-K path,
    which measures ~2.2x slower at M=1 — a named track-2.2 work item.
    """

    def __init__(
        self,
        ext: Any,
        m: int,
        plan: tuple[int, int, int] = (2, 2, 3),
        codebook: str = "MUL1",
    ) -> None:
        self.ext = ext
        self.m = m
        self.plan = plan
        self.codebook = codebook
        k_gate, k_up, k_down = plan
        self.gate = PackedProjection(
            Stream("gate", HIDDEN, INTERMEDIATE, k_gate, codebook), NUM_EXPERTS
        )
        self.up = PackedProjection(
            Stream("up", HIDDEN, INTERMEDIATE, k_up, codebook), NUM_EXPERTS
        )
        self.down = PackedProjection(
            Stream("down", INTERMEDIATE, HIDDEN, k_down, codebook), NUM_EXPERTS
        )
        flat_token = torch.arange(m, device=DEVICE).repeat_interleave(TOP_K)
        rank = torch.arange(TOP_K, device=DEVICE).repeat(m)
        flat_expert = (flat_token * 17 + rank * 37).remainder(NUM_EXPERTS)
        order = flat_expert.argsort()
        self.token_sorted = flat_token[order].long()
        self.weight_sorted = torch.full(
            (m * TOP_K,),
            1.0 / TOP_K,
            dtype=torch.half,
            device=DEVICE,
        )[order]
        self.expert_count = torch.bincount(
            flat_expert,
            minlength=NUM_EXPERTS + 1,
        )
        counts = self.expert_count[:-1]
        self.num_active = int((counts > 0).sum().item())
        max_count = int(counts.max().item())
        if max_count > 128:
            raise ValueError(f"expert load {max_count} exceeds fused limit 128")
        max_tokens = 128
        self.concurrency = int(ext.exl3_moe_max_concurrency(0))
        self.hidden = (
            torch.randn(m, HIDDEN, device=DEVICE) * 0.05
        ).half()
        self.output = torch.zeros(m, HIDDEN, device=DEVICE, dtype=torch.float)
        self.temp_state_g = torch.empty(
            self.concurrency,
            max_tokens,
            HIDDEN,
            dtype=torch.half,
            device=DEVICE,
        )
        self.temp_state_u = torch.empty_like(self.temp_state_g)
        self.temp_intermediate_g = torch.empty(
            self.concurrency,
            max_tokens,
            INTERMEDIATE,
            dtype=torch.half,
            device=DEVICE,
        )
        self.temp_intermediate_u = torch.empty_like(self.temp_intermediate_g)

    def __call__(self) -> None:
        mcg = self.codebook == "MCG"
        mul1 = self.codebook == "MUL1"
        self.output.zero_()
        self.ext.exl3_moe(
            self.hidden,
            self.output,
            self.expert_count,
            self.token_sorted,
            self.weight_sorted,
            self.temp_state_g,
            self.temp_state_u,
            self.temp_intermediate_g,
            self.temp_intermediate_u,
            0,
            *self.plan,
            *self.gate.tables,
            *self.up.tables,
            *self.down.tables,
            mcg,
            mul1,
            mcg,
            mul1,
            mcg,
            mul1,
            10.0,
            self.num_active,
        )

    def weight_bytes(self) -> int:
        assignments = self.m * TOP_K
        return sum(
            packed.weight_bytes(assignments)
            for packed in (self.gate, self.up, self.down)
        )

    def resident_weight_bytes(self) -> int:
        return self.num_active * sum(
            packed.resident_weight_bytes_per_expert()
            for packed in (self.gate, self.up, self.down)
        )

    def weight_storage_ptrs(self) -> set[int]:
        return set().union(
            *(
                packed.weight_storage_ptrs()
                for packed in (self.gate, self.up, self.down)
            )
        )


MOE_PLANS = (
    ("single-223", "MUL1", (2, 2, 3)),
    ("base-221", "3INST", (2, 2, 1)),
    ("base-222", "3INST", (2, 2, 2)),
)


class DualMoeStep:
    """exl3_moe_dual serving pair: base (2,2,1) 3INST + delta (2,2,3) MUL1.

    full_promotion=True measures the worst case (every expert carries the
    delta stream); False measures the base-only path through the dual
    kernel (compile-time-K single plan, delta tables all null).
    """

    def __init__(self, ext: Any, m: int, full_promotion: bool) -> None:
        self.ext = ext
        self.m = m
        self.full_promotion = full_promotion
        self.base = {
            "gate": PackedProjection(
                Stream("gate", HIDDEN, INTERMEDIATE, 2, "3INST"), NUM_EXPERTS
            ),
            "up": PackedProjection(
                Stream("up", HIDDEN, INTERMEDIATE, 2, "3INST"), NUM_EXPERTS
            ),
            "down": PackedProjection(
                Stream("down", INTERMEDIATE, HIDDEN, 1, "3INST"), NUM_EXPERTS
            ),
        }
        self.delta = {
            "gate": PackedProjection(
                Stream("gate", HIDDEN, INTERMEDIATE, 2, "MUL1"), NUM_EXPERTS
            ),
            "up": PackedProjection(
                Stream("up", HIDDEN, INTERMEDIATE, 2, "MUL1"), NUM_EXPERTS
            ),
            "down": PackedProjection(
                Stream("down", INTERMEDIATE, HIDDEN, 3, "MUL1"), NUM_EXPERTS
            ),
        }
        if not full_promotion:
            null_table = torch.zeros(
                NUM_EXPERTS, dtype=torch.int64, device=DEVICE
            )
            self.delta_tables = tuple(null_table for _ in range(9))
        else:
            self.delta_tables = tuple(
                table
                for name in ("gate", "up", "down")
                for table in self.delta[name].tables
            )
        self.base_tables = tuple(
            table
            for name in ("gate", "up", "down")
            for table in self.base[name].tables
        )
        flat_token = torch.arange(m, device=DEVICE).repeat_interleave(TOP_K)
        rank = torch.arange(TOP_K, device=DEVICE).repeat(m)
        flat_expert = (flat_token * 17 + rank * 37).remainder(NUM_EXPERTS)
        order = flat_expert.argsort()
        self.token_sorted = flat_token[order].long().contiguous()
        self.weight_sorted = torch.full(
            (m * TOP_K,), 1.0 / TOP_K, dtype=torch.half, device=DEVICE
        )
        self.expert_count = torch.bincount(
            flat_expert, minlength=NUM_EXPERTS + 1
        )
        counts = self.expert_count[:-1]
        self.num_active = int((counts > 0).sum().item())
        if int(counts.max().item()) > 128:
            raise ValueError("expert load exceeds fused limit 128")
        self.concurrency = int(ext.exl3_moe_max_concurrency(0))
        self.hidden = (torch.randn(m, HIDDEN, device=DEVICE) * 0.05).half()
        self.output = torch.zeros(m, HIDDEN, device=DEVICE, dtype=torch.float)
        self.temp_state = tuple(
            torch.empty(
                self.concurrency, 128, HIDDEN, dtype=torch.half, device=DEVICE
            )
            for _ in range(4)
        )
        self.temp_intermediate = tuple(
            torch.empty(
                self.concurrency,
                128,
                INTERMEDIATE,
                dtype=torch.half,
                device=DEVICE,
            )
            for _ in range(4)
        )

    def __call__(self) -> None:
        self.output.zero_()
        self.ext.exl3_moe_dual(
            self.hidden,
            self.output,
            self.expert_count,
            self.token_sorted,
            self.weight_sorted,
            *self.temp_state,
            *self.temp_intermediate,
            0,
            2,
            2,
            1,
            2,
            2,
            3,
            *self.base_tables,
            *self.delta_tables,
            False,
            False,
            False,
            True,
            10.0,
            self.num_active,
        )

    def weight_bytes(self) -> int:
        assignments = self.m * TOP_K
        total = sum(
            packed.weight_bytes(assignments)
            for packed in self.base.values()
        )
        if self.full_promotion:
            total += sum(
                packed.weight_bytes(assignments)
                for packed in self.delta.values()
            )
        return total

    def resident_weight_bytes(self) -> int:
        total_per_expert = sum(
            packed.resident_weight_bytes_per_expert()
            for packed in self.base.values()
        )
        if self.full_promotion:
            total_per_expert += sum(
                packed.resident_weight_bytes_per_expert()
                for packed in self.delta.values()
            )
        return self.num_active * total_per_expert

    def weight_storage_ptrs(self) -> set[int]:
        projections = tuple(self.base.values()) + tuple(self.delta.values())
        return set().union(
            *(packed.weight_storage_ptrs() for packed in projections)
        )


def bench_moe(
    ext: Any,
    payload: dict[str, Any],
    args: argparse.Namespace,
    m_values: tuple[int, ...],
) -> None:
    sm_count = payload["gpu"]["sm_count"]
    for plan_name, codebook, plan in MOE_PLANS:
        for m in m_values:
            steps = [
                FusedMoeStep(ext, m, plan, codebook)
                for _ in range(weight_set_count(args))
            ]
            require_disjoint_weight_sets(steps)
            rotation = RotatingCalls(steps)
            rotation.prime()
            torch.cuda.synchronize()
            us = time_cuda_us(rotation, args.warmup, args.iters)
            step = steps[0]
            groups = min(step.concurrency, step.num_active, 64)
            group_size = min(sm_count // max(groups, 1), 32)
            k_gate, k_up, k_down = plan
            compile_time_k = k_gate if k_gate == k_up == k_down else 0
            add_record(
                payload,
                args.output,
                kernel="exl3_moe",
                shape={
                    "M": m,
                    "H": HIDDEN,
                    "I": INTERMEDIATE,
                    "top_k": TOP_K,
                    "num_experts": NUM_EXPERTS,
                    "num_active": step.num_active,
                },
                plan=plan_name,
                codebook=codebook,
                variant="as-is-plus-output-zero",
                us=us,
                byte_count=step.weight_bytes(),
                peak_gb_s=args.peak_gbps,
                launch_cfg={
                    "concurrency": step.concurrency,
                    "groups": groups,
                    "group_size": group_size,
                    "K_plan": list(plan),
                    "K_instance": compile_time_k,
                },
                resident_weight_bytes=step.resident_weight_bytes(),
            )
            del step, steps, rotation
            torch.cuda.empty_cache()

    for variant, full_promotion in (
        ("dual-full-promotion", True),
        ("dual-base-only", False),
    ):
        for m in m_values:
            steps = [
                DualMoeStep(ext, m, full_promotion)
                for _ in range(weight_set_count(args))
            ]
            require_disjoint_weight_sets(steps)
            rotation = RotatingCalls(steps)
            rotation.prime()
            torch.cuda.synchronize()
            us = time_cuda_us(rotation, args.warmup, args.iters)
            step = steps[0]
            groups = min(step.concurrency, step.num_active, 64)
            group_size = min(sm_count // max(groups, 1), 32)
            add_record(
                payload,
                args.output,
                kernel="exl3_moe_dual",
                shape={
                    "M": m,
                    "H": HIDDEN,
                    "I": INTERMEDIATE,
                    "top_k": TOP_K,
                    "num_experts": NUM_EXPERTS,
                    "num_active": step.num_active,
                },
                plan="b221cb0+d223cb2",
                codebook="3INST+MUL1",
                variant=variant,
                us=us,
                byte_count=step.weight_bytes(),
                peak_gb_s=args.peak_gbps,
                launch_cfg={
                    "concurrency": step.concurrency,
                    "groups": groups,
                    "group_size": group_size,
                    "K_instance": [2, 2, 1, 2, 2, 3],
                },
                resident_weight_bytes=step.resident_weight_bytes(),
            )
            del step, steps, rotation
            torch.cuda.empty_cache()


class DecodeWaveStep:
    """Dual-plan serving step over M*top_k active-expert instances. M=1 is
    the original single-token decode; M<=8 is the row-guarded batch (all
    m*k instances in one launch set, each staged from / scattered into its
    own token row via the row maps)."""

    def __init__(self, ext: Any, m: int = 1) -> None:
        self.ext = ext
        self.m = m
        self.num_active = m * TOP_K
        na = self.num_active
        self.base = {
            "gate": PackedProjection(
                Stream("gate", HIDDEN, INTERMEDIATE, 2, "3INST"), na
            ),
            "up": PackedProjection(
                Stream("up", HIDDEN, INTERMEDIATE, 2, "3INST"), na
            ),
            "down": PackedProjection(
                Stream("down", INTERMEDIATE, HIDDEN, 1, "3INST"), na
            ),
        }
        self.delta = {
            "gate": PackedProjection(
                Stream("gate", HIDDEN, INTERMEDIATE, 2, "MUL1"), na
            ),
            "up": PackedProjection(
                Stream("up", HIDDEN, INTERMEDIATE, 2, "MUL1"), na
            ),
            "down": PackedProjection(
                Stream("down", INTERMEDIATE, HIDDEN, 3, "MUL1"), na
            ),
        }
        up = (
            self.base["gate"],
            self.base["up"],
            self.delta["gate"],
            self.delta["up"],
        )
        down = (self.base["down"], self.delta["down"])

        def tables(projections: tuple[PackedProjection, ...]) -> tuple[torch.Tensor, ...]:
            return tuple(
                torch.tensor(
                    [
                        tensor.data_ptr()
                        for projection in projections
                        for tensor in getattr(projection, attribute)
                    ],
                    dtype=torch.int64,
                    device=DEVICE,
                )
                for attribute in ("trellis", "suh", "svh")
            )

        self.up_tables = tables(up)
        self.down_tables = tables(down)
        # Row-guard maps: token-major picks; up slots are [g,u,gd,ud] x na so
        # per-slot row is pick_row tiled 4x, one scatter row per expert pick.
        pick_row = torch.arange(m, device=DEVICE, dtype=torch.int32) \
            .repeat_interleave(TOP_K)
        self.up_slot_row = pick_row.repeat(4).contiguous()
        self.dn_expert_row = pick_row.contiguous()
        self.hidden = (torch.randn(m, HIDDEN, device=DEVICE) * 0.05).half()
        self.output = torch.zeros(m, HIDDEN, dtype=torch.float, device=DEVICE)
        self.weights = torch.full(
            (na,), 1.0 / TOP_K, dtype=torch.half, device=DEVICE
        )
        self.a_had = torch.empty(
            4 * na, HIDDEN, dtype=torch.half, device=DEVICE
        )
        self.c_up = torch.empty(
            4 * na, INTERMEDIATE, dtype=torch.half, device=DEVICE
        )
        self.d_in = torch.empty(
            2 * na, INTERMEDIATE, dtype=torch.half, device=DEVICE
        )
        self.c_down = torch.empty(
            2 * na, HIDDEN, dtype=torch.half, device=DEVICE
        )

    def __call__(self) -> None:
        self.output.zero_()
        self.ext.exl3_decode_wave_dual(
            self.hidden,
            self.output,
            self.weights,
            self.up_slot_row,
            self.dn_expert_row,
            *self.up_tables,
            *self.down_tables,
            self.a_had,
            self.c_up,
            self.d_in,
            self.c_down,
            10.0,
            self.num_active,
        )

    def _projections(self) -> tuple[PackedProjection, ...]:
        return tuple(self.base.values()) + tuple(self.delta.values())

    def weight_bytes(self) -> int:
        return sum(
            projection.weight_bytes(self.num_active)
            for projection in self._projections()
        )

    def resident_weight_bytes(self) -> int:
        return sum(
            projection.resident_weight_bytes()
            for projection in self._projections()
        )

    def weight_storage_ptrs(self) -> set[int]:
        return set().union(
            *(
                projection.weight_storage_ptrs()
                for projection in self._projections()
            )
        )


def bench_wave(
    ext: Any,
    payload: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    # Wave decode regime is M<=8; M=1 is the regression anchor (same na==6
    # fast path), M=4/8 the row-guarded batch. Emit one record per M.
    wave_m = (1, 4) if args.quick else (1, 4, 8)
    for m in wave_m:
        steps = [DecodeWaveStep(ext, m) for _ in range(weight_set_count(args))]
        require_disjoint_weight_sets(steps)
        rotation = RotatingCalls(steps)
        rotation.prime()
        torch.cuda.synchronize()
        us = time_cuda_us(rotation, args.warmup, args.iters)
        step = steps[0]
        add_record(
            payload,
            args.output,
            kernel="exl3_decode_wave_dual",
            shape={
                "M": m,
                "H": HIDDEN,
                "I": INTERMEDIATE,
                "top_k": TOP_K,
                "num_active": step.num_active,
            },
            plan="b221cb0+d223cb2",
            codebook="3INST+MUL1",
            variant="flat-wave-full-promotion",
            us=us,
            byte_count=step.weight_bytes(),
            peak_gb_s=args.peak_gbps,
            launch_cfg={
                "up_subwaves": [[2, 0], [2, 2]],
                "down_subwaves": [[1, 0], [3, 2]],
                "side_stream": True,
                "batched": m > 1,
            },
            resident_weight_bytes=step.resident_weight_bytes(),
        )
        del step, steps, rotation
        torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    if args.rotation_sets < 1:
        raise ValueError("--rotation-sets must be positive")
    if args.mode == "cold" and args.rotation_sets < 2:
        raise ValueError("cold mode requires --rotation-sets >= 2")
    if args.quick:
        args.warmup = min(args.warmup, 5)
        args.iters = min(args.iters, 10)
        m_values = (1, 4)
    else:
        m_values = CANONICAL_M
    validate_timing_budget(args.warmup, args.iters, args.quick)
    requested = {item.strip() for item in args.kernels.split(",") if item}
    unknown = requested - {"gemm", "mgemm", "layer", "moe", "wave"}
    if unknown:
        raise ValueError(f"unknown kernels: {sorted(unknown)}")

    torch.set_grad_enabled(False)
    torch.manual_seed(0xD07C)
    _, ext = load_exl3()
    payload: dict[str, Any] = {
        "schema_version": BENCH_SCHEMA_VERSION,
        "kind": "exl3-kernel-benchmark",
        "canonical": not args.quick,
        "mode": args.mode,
        "rotation": {
            "sets": weight_set_count(args),
            "order": "round-robin",
            "scope": "weight-replicas-per-record",
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_sha(),
        "git_dirty": git_dirty(),
        "gpu": gpu_metadata(),
        "peak_GB_s": args.peak_gbps,
        "timing": {"warmup": args.warmup, "iters": args.iters},
        "matrix": {
            "M": list(m_values),
            "H": HIDDEN,
            "I": INTERMEDIATE,
            "top_k": TOP_K,
            "base_plans": [[2, 2, 1], [2, 2, 2]],
            "delta_plan": [2, 2, 3],
        },
        "records": [],
    }
    canary_warmup = min(args.warmup, 50)
    canary_iters = min(args.iters, 200)
    payload["canary"] = {
        "shape": "mgemm k=n=256 x1expert",
        "mode": "hot-clock-sentinel",
        "warmup": canary_warmup,
        "iters": canary_iters,
        "start_us": round(mgemm_floor_us(ext, canary_warmup, canary_iters), 4),
    }
    write_json_atomic(args.output, payload)

    def canary_mid() -> None:
        # Bursty co-tenants that start and stop with the run slip past the
        # start/end bracket (observed 2026-08-04: a ghost twin bench doubled
        # every record while both endpoints read clean); sample between groups
        payload["canary"].setdefault("mid_us", []).append(
            round(mgemm_floor_us(ext, canary_warmup, canary_iters), 4)
        )
        write_json_atomic(args.output, payload)

    # Decode is the most cache/clock-sensitive record. Measure it before any
    # sustained M=2048 work leaves the card in a different power/thermal state.
    if "wave" in requested:
        bench_wave(ext, payload, args)
        canary_mid()
    if "gemm" in requested:
        bench_single_gemm(ext, payload, args)
        canary_mid()
    if "mgemm" in requested:
        streams = (
            (Stream("gate/up", HIDDEN, INTERMEDIATE, 2, "3INST"), "base-221"),
            (Stream("down", INTERMEDIATE, HIDDEN, 1, "3INST"), "base-221"),
            (Stream("down", INTERMEDIATE, HIDDEN, 2, "3INST"), "base-222"),
            (Stream("gate/up", HIDDEN, INTERMEDIATE, 2, "MUL1"), "delta-223"),
            (Stream("down", INTERMEDIATE, HIDDEN, 3, "MUL1"), "delta-223"),
        )
        for stream, plan in streams:
            bench_projection(
                ext,
                payload,
                args,
                m_values,
                stream,
                plan,
                reduction=stream.name == "down",
            )
            torch.cuda.empty_cache()
        canary_mid()
    if "layer" in requested:
        bench_layer(ext, payload, args, m_values)
        canary_mid()
    if "moe" in requested:
        bench_moe(ext, payload, args, m_values)
        canary_mid()

    canary = payload["canary"]
    canary["end_us"] = round(
        mgemm_floor_us(ext, canary_warmup, canary_iters), 4
    )
    canary["drift_pct"] = round(
        (canary["end_us"] / canary["start_us"] - 1.0) * 100.0, 2
    )
    # Drift means the box changed under the run (co-tenant, clocks): the
    # 2026-08-03 overnight baseline doubled exactly this way. Judge every
    # sample (start, mid, end) against the run minimum.
    all_us = [canary["start_us"], canary["end_us"], *canary.get("mid_us", [])]
    canary["worst_vs_min_pct"] = round(
        (max(all_us) / min(all_us) - 1.0) * 100.0, 2
    )
    canary["clean"] = canary["worst_vs_min_pct"] <= 20.0
    write_json_atomic(args.output, payload)
    print(
        f"canary floor {canary['start_us']:.2f} -> {canary['end_us']:.2f} us "
        f"({canary['drift_pct']:+.1f}%, clean={canary['clean']})"
    )
    print(f"wrote {Path(args.output)} ({len(payload['records'])} records)")


if __name__ == "__main__":
    main()
