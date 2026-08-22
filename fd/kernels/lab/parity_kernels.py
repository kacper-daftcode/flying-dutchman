#!/usr/bin/env python3
"""Correctness gates for EXL3 kernel and dispatch changes."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable

from safetensors import safe_open
import torch

from lab_common import (
    MUL1_MULT,
    SCHEMA_VERSION,
    git_dirty,
    git_sha,
    gpu_metadata,
    relative_rms,
    require_dense,
    require_distinct,
    write_json_atomic,
)

from exl3_import import load_exl3

DEVICE = "cuda:0"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-pack", default="/basepack")
    parser.add_argument("--delta-pack", default="/delta-pack")
    parser.add_argument("--capture", default="/capture")
    parser.add_argument("--layer", type=int, default=21)
    parser.add_argument("--expert", type=int, default=0)
    parser.add_argument("--rows", type=int, default=8)
    parser.add_argument("--reference-rel", type=float, default=2e-3)
    parser.add_argument("--geometry-rel", type=float, default=2e-3)
    parser.add_argument("--accumulation-rel", type=float, default=2e-2)
    parser.add_argument(
        "--dispatch-test",
        default="/wt/tools/test_moe_w2_exl3_delta.py",
    )
    parser.add_argument("--skip-dispatch-test", action="store_true")
    parser.add_argument("--output", required=True)
    return parser.parse_args()


class Gate:
    def __init__(self, payload: dict[str, Any], output: str) -> None:
        self.payload = payload
        self.output = output
        self.failed = False

    def check(
        self,
        name: str,
        gate_class: str,
        passed: bool,
        **metrics: Any,
    ) -> None:
        status = "pass" if passed else "fail"
        self.payload["tests"].append(
            {
                "name": name,
                "class": gate_class,
                "status": status,
                "metrics": metrics,
            }
        )
        self.failed |= not passed
        write_json_atomic(self.output, self.payload)
        detail = " ".join(f"{key}={value}" for key, value in metrics.items())
        print(f"{status.upper():4}  {gate_class:<14} {name} {detail}")

    def traps(
        self,
        name: str,
        gate_class: str,
        fn: Callable[[], None],
    ) -> None:
        try:
            fn()
        except ValueError as exc:
            self.check(name, gate_class, True, error=str(exc))
        else:
            self.check(name, gate_class, False, error="guard accepted input")


def load_tensor(path: Path, key: str) -> torch.Tensor:
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        return handle.get_tensor(key).to(DEVICE).contiguous()


def load_stream(
    path: Path,
    prefix: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return tuple(
        load_tensor(path, f"{prefix}.{part}")
        for part in ("trellis", "suh", "svh")
    )


def manual_reference(
    ext: Any,
    a: torch.Tensor,
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    bits: int,
    mcg: bool,
    mul1: bool,
) -> torch.Tensor:
    k = a.shape[1]
    n = svh.numel()
    reconstructed = torch.empty(k, n, dtype=torch.half, device=DEVICE)
    ext.reconstruct(reconstructed, trellis, bits, mcg, mul1)
    a_had = torch.empty_like(a)
    ext.had_r_128(a, a_had, suh, None, 1.0)
    output = a_had @ reconstructed
    ext.had_r_128(output, output, None, svh, 1.0)
    return output


def run_gemm(
    ext: Any,
    a: torch.Tensor,
    stream: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    bits: int,
    mcg: bool,
    mul1: bool,
    output_dtype: torch.dtype = torch.half,
    shape_idx: int = -1,
) -> tuple[torch.Tensor, int]:
    trellis, suh, svh = stream
    require_dense(a, "A")
    output = torch.empty(
        a.shape[0],
        svh.numel(),
        dtype=output_dtype,
        device=DEVICE,
    )
    a_had = torch.empty_like(a)
    require_distinct(a, a_had, "A", "A_had")
    selected = int(
        ext.exl3_gemm(
            a,
            trellis,
            output,
            suh,
            a_had,
            svh,
            shape_idx,
            mcg,
            mul1,
            -1,
        )
    )
    torch.cuda.synchronize()
    return output, selected


def run_mgemm(
    ext: Any,
    a: torch.Tensor,
    stream: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    bits: int,
    mcg_mult: int,
    mul1_mult: int,
) -> torch.Tensor:
    trellis, suh, svh = stream
    a3 = a.unsqueeze(0).contiguous()
    output = torch.empty(
        1,
        a.shape[0],
        svh.numel(),
        dtype=torch.half,
        device=DEVICE,
    )
    a_had = torch.empty_like(a3)
    tables = tuple(
        torch.tensor([tensor.data_ptr()], dtype=torch.int64, device=DEVICE)
        for tensor in (trellis, suh, svh)
    )
    indices = torch.zeros((1, 1), dtype=torch.int64, device=DEVICE)
    ext.exl3_mgemm(
        a3,
        tables[0],
        output,
        tables[1],
        a_had,
        tables[2],
        indices,
        None,
        bits,
        -1,
        mcg_mult,
        mul1_mult,
        -1,
        -1,
        0,
        1,
    )
    torch.cuda.synchronize()
    return output[0]


def validate_stream(
    gate: Gate,
    ext: Any,
    args: argparse.Namespace,
    name: str,
    a: torch.Tensor,
    stream: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    bits: int,
    codebook: str,
) -> None:
    mcg = codebook == "MCG"
    mul1 = codebook == "MUL1"
    mcg_mult = 1 if mcg else 0
    mul1_mult = MUL1_MULT if mul1 else 0
    reference = manual_reference(ext, a, *stream, bits, mcg, mul1)
    output, auto_shape = run_gemm(
        ext,
        a,
        stream,
        bits,
        mcg,
        mul1,
    )
    rel = relative_rms(output, reference)
    finite = bool(torch.isfinite(output).all())
    gate.check(
        f"{name}: gemm vs reconstruct/hadamard/hgemm/hadamard",
        "reference",
        finite and rel <= args.reference_rel,
        rel=rel,
        limit=args.reference_rel,
        finite=finite,
        auto_shape=auto_shape,
    )

    repeat, _ = run_gemm(ext, a, stream, bits, mcg, mul1)
    exact = bool(torch.equal(output, repeat))
    gate.check(
        f"{name}: repeat determinism",
        "bit-exact",
        exact,
        differing=int(torch.count_nonzero(output != repeat).item()),
    )

    mgemm = run_mgemm(
        ext,
        a,
        stream,
        bits,
        mcg_mult,
        mul1_mult,
    )
    mgemm_rel = relative_rms(mgemm, output)
    gate.check(
        f"{name}: mgemm dispatch vs gemm",
        "geometry",
        mgemm_rel <= args.geometry_rel,
        rel=mgemm_rel,
        limit=args.geometry_rel,
    )

    compatible = [
        shape
        for shape in range(1, int(ext.exl3_gemm_num_kernel_shapes()) + 1)
        if ext.exl3_gemm_shape_compat(
            shape,
            a.shape[0],
            a.shape[1],
            stream[2].numel(),
            bits,
        )
    ]
    forced_metrics: dict[str, float] = {}
    forced_pass = True
    for shape in compatible:
        forced, _ = run_gemm(
            ext,
            a,
            stream,
            bits,
            mcg,
            mul1,
            shape_idx=shape,
        )
        forced_rel = relative_rms(forced, output)
        forced_metrics[str(shape)] = forced_rel
        forced_pass &= forced_rel <= args.geometry_rel
    gate.check(
        f"{name}: compatible launch geometries",
        "geometry",
        forced_pass,
        rel_by_shape=forced_metrics,
        limit=args.geometry_rel,
    )

    fp32, _ = run_gemm(
        ext,
        a,
        stream,
        bits,
        mcg,
        mul1,
        output_dtype=torch.float,
    )
    accumulation_rel = relative_rms(fp32, reference)
    gate.check(
        f"{name}: accumulation band vs reference",
        "accumulation",
        bool(torch.isfinite(fp32).all())
        and accumulation_rel <= args.accumulation_rel,
        rel=accumulation_rel,
        limit=args.accumulation_rel,
    )


def guard_tests(gate: Gate) -> None:
    contiguous = torch.randn(4, 32, device=DEVICE)
    noncontiguous = torch.randn(4, 64, device=DEVICE)[:, ::2]
    stride_zero = contiguous[:1].expand(4, -1)
    gate.traps(
        "noncontiguous input",
        "guard",
        lambda: require_dense(noncontiguous, "A"),
    )
    gate.traps(
        "stride-0 input",
        "guard",
        lambda: require_dense(stride_zero, "A"),
    )
    gate.traps(
        "A/A_had alias",
        "guard",
        lambda: require_distinct(contiguous, contiguous, "A", "A_had"),
    )


FUSED_EXPERTS = (0, 31, 64, 97, 130, 163, 196, 255)
FUSED_TOP_K = 6
ACT_LIMIT = 10.0


def fused_moe_reference(
    ext: Any,
    x: torch.Tensor,
    streams: dict[str, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]],
    flat_token: torch.Tensor,
    flat_expert: torch.Tensor,
    weight: float,
) -> torch.Tensor:
    """Slot-by-slot gemm chain with the kernel's SwiGLU-limit semantics:
    min(silu(g), L) * clamp(u, -L, L)."""
    hidden = x.shape[1]
    reference = torch.zeros(x.shape[0], hidden, dtype=torch.float, device=DEVICE)
    for slot in range(flat_token.numel()):
        token = int(flat_token[slot])
        expert = int(flat_expert[slot])
        row = x[token : token + 1]

        def chain(kind: str, inp: torch.Tensor) -> torch.Tensor:
            trellis, suh, svh = streams[kind][expert]
            out = torch.empty(1, svh.numel(), dtype=torch.half, device=DEVICE)
            a_had = torch.empty_like(inp)
            ext.exl3_gemm(inp, trellis, out, suh, a_had, svh, -1, False, False, 0)
            return out

        g = chain("w1", row).float()
        u = chain("w3", row).float()
        act = torch.clamp(torch.nn.functional.silu(g), max=ACT_LIMIT)
        act = act * torch.clamp(u, -ACT_LIMIT, ACT_LIMIT)
        d = chain("w2", act.half()).float()
        reference[token] += d[0] * weight
    return reference


def fused_moe_tests(
    gate: Gate,
    ext: Any,
    args: argparse.Namespace,
    base_path: Path,
    base_w2k: int,
    a_hidden: torch.Tensor,
) -> None:
    """exl3_moe (fused FFN) vs the gemm chain on real base-pack experts."""
    streams: dict[str, list] = {"w1": [], "w3": [], "w2": [], "w2k2": []}
    for expert in FUSED_EXPERTS:
        streams["w1"].append(load_stream(base_path, f"e{expert}.w1.k2"))
        streams["w3"].append(load_stream(base_path, f"e{expert}.w3.k2"))
        streams["w2"].append(load_stream(base_path, f"e{expert}.w2.k{base_w2k}"))
        streams["w2k2"].append(load_stream(base_path, f"e{expert}.w2.k2"))

    num_experts = len(FUSED_EXPERTS)
    tokens = a_hidden.shape[0]
    hidden = a_hidden.shape[1]
    intermediate = streams["w1"][0][2].numel()

    flat_token = torch.arange(tokens, device=DEVICE).repeat_interleave(FUSED_TOP_K)
    rank = torch.arange(FUSED_TOP_K, device=DEVICE).repeat(tokens)
    flat_expert = (flat_token * 5 + rank * 3).remainder(num_experts)
    order = flat_expert.argsort()
    token_sorted = flat_token[order].long().contiguous()
    weight = 1.0 / FUSED_TOP_K
    weight_sorted = torch.full(
        (tokens * FUSED_TOP_K,), weight, dtype=torch.half, device=DEVICE
    )
    expert_count = torch.bincount(flat_expert, minlength=num_experts + 1)
    num_active = int((expert_count[:-1] > 0).sum().item())

    concurrency = int(ext.exl3_moe_max_concurrency(0))
    temp_state_g = torch.empty(
        concurrency, 128, hidden, dtype=torch.half, device=DEVICE
    )
    temp_state_u = torch.empty_like(temp_state_g)
    temp_intermediate_g = torch.empty(
        concurrency, 128, intermediate, dtype=torch.half, device=DEVICE
    )
    temp_intermediate_u = torch.empty_like(temp_intermediate_g)

    for plan_name, down_kind, plan in (
        (f"base-22{base_w2k} (runtime-K path)", "w2", (2, 2, base_w2k)),
        ("base-222 (compile-K path)", "w2k2", (2, 2, 2)),
    ):
        tables = {}
        for kind in ("w1", "w3", down_kind):
            tables[kind] = tuple(
                torch.tensor(
                    [stream[part].data_ptr() for stream in streams[kind]],
                    dtype=torch.int64,
                    device=DEVICE,
                )
                for part in range(3)
            )
        output = torch.zeros(tokens, hidden, dtype=torch.float, device=DEVICE)

        def run() -> None:
            output.zero_()
            ext.exl3_moe(
                a_hidden,
                output,
                expert_count,
                token_sorted,
                weight_sorted,
                temp_state_g,
                temp_state_u,
                temp_intermediate_g,
                temp_intermediate_u,
                0,
                *plan,
                *tables["w1"],
                *tables["w3"],
                *tables[down_kind],
                False,
                False,
                False,
                False,
                False,
                False,
                ACT_LIMIT,
                num_active,
            )
            torch.cuda.synchronize()

        run()
        first = output.clone()
        reference = fused_moe_reference(
            ext,
            a_hidden,
            {"w1": streams["w1"], "w3": streams["w3"], "w2": streams[down_kind]},
            flat_token,
            flat_expert,
            weight,
        )
        rel = relative_rms(first, reference)
        finite = bool(torch.isfinite(first).all())
        gate.check(
            f"fused exl3_moe cb0 {plan_name}: vs per-slot gemm chain",
            "accumulation",
            finite and rel <= args.accumulation_rel,
            rel=rel,
            limit=args.accumulation_rel,
            finite=finite,
            num_active=num_active,
        )
        run()
        # The ticket scheduler assigns experts to groups dynamically, so the
        # cross-expert fp32 accumulation order races between runs: repeats are
        # NOT bit-exact by design (measured ~4e-8 rel). Serving replay loses
        # bitwise determinism vs the fixed-order mgemm path — a named track-2.5
        # integration concern.
        repeat_rel = relative_rms(output, first)
        gate.check(
            f"fused exl3_moe cb0 {plan_name}: repeat band (ticket scheduler)",
            "repeat-band",
            repeat_rel <= 1e-6,
            rel=repeat_rel,
            limit=1e-6,
            differing=int(torch.count_nonzero(first != output).item()),
        )


def dual_moe_tests(
    gate: Gate,
    ext: Any,
    args: argparse.Namespace,
    base_path: Path,
    delta_path: Path,
    manifest: dict,
    a_hidden: torch.Tensor,
) -> None:
    """exl3_moe_dual (base+delta pre-activation sum) vs the chain on real
    0731 packs, with mixed promotion: even experts carry the delta stream,
    odd experts have null delta entries and must match single-plan."""
    dk13 = int(manifest.get("kd13", manifest.get("kd")))
    dk2 = int(manifest.get("kd2", manifest.get("kd")))
    base_w2k = int(manifest.get("base_w2k", 2))
    if (base_w2k, dk13, dk2) != (1, 2, 3):
        gate.check(
            "dual exl3_moe: serving plan pair",
            "real-pack",
            False,
            error=f"pack plans (2,2,{base_w2k})+({dk13},{dk13},{dk2}) have no "
            "compiled dual instance",
        )
        return

    base_streams: dict[str, list] = {"w1": [], "w3": [], "w2": []}
    delta_streams: dict[str, list] = {"w1": [], "w3": [], "w2": []}
    for expert in FUSED_EXPERTS:
        base_streams["w1"].append(load_stream(base_path, f"e{expert}.w1.k2"))
        base_streams["w3"].append(load_stream(base_path, f"e{expert}.w3.k2"))
        base_streams["w2"].append(load_stream(base_path, f"e{expert}.w2.k1"))
        delta_streams["w1"].append(load_stream(delta_path, f"e{expert}.w1.dk2"))
        delta_streams["w3"].append(load_stream(delta_path, f"e{expert}.w3.dk2"))
        delta_streams["w2"].append(load_stream(delta_path, f"e{expert}.w2.dk3"))

    num_experts = len(FUSED_EXPERTS)
    promoted = [index % 2 == 0 for index in range(num_experts)]
    tokens = a_hidden.shape[0]
    hidden = a_hidden.shape[1]
    intermediate = base_streams["w1"][0][2].numel()

    flat_token = torch.arange(tokens, device=DEVICE).repeat_interleave(FUSED_TOP_K)
    rank = torch.arange(FUSED_TOP_K, device=DEVICE).repeat(tokens)
    flat_expert = (flat_token * 5 + rank * 3).remainder(num_experts)
    order = flat_expert.argsort()
    token_sorted = flat_token[order].long().contiguous()
    weight = 1.0 / FUSED_TOP_K
    weight_sorted = torch.full(
        (tokens * FUSED_TOP_K,), weight, dtype=torch.half, device=DEVICE
    )
    expert_count = torch.bincount(flat_expert, minlength=num_experts + 1)
    num_active = int((expert_count[:-1] > 0).sum().item())

    def tables(streams: dict[str, list], masked: bool):
        result = []
        for kind in ("w1", "w3", "w2"):
            for part in range(3):
                values = [
                    0
                    if masked and not promoted[index]
                    else streams[kind][index][part].data_ptr()
                    for index in range(num_experts)
                ]
                result.append(
                    torch.tensor(values, dtype=torch.int64, device=DEVICE)
                )
        return result

    base_tables = tables(base_streams, masked=False)
    delta_tables = tables(delta_streams, masked=True)

    concurrency = int(ext.exl3_moe_max_concurrency(0))
    temp_state = [
        torch.empty(concurrency, 128, hidden, dtype=torch.half, device=DEVICE)
        for _ in range(4)
    ]
    temp_intermediate = [
        torch.empty(
            concurrency, 128, intermediate, dtype=torch.half, device=DEVICE
        )
        for _ in range(4)
    ]
    output = torch.zeros(tokens, hidden, dtype=torch.float, device=DEVICE)

    def run() -> None:
        output.zero_()
        ext.exl3_moe_dual(
            a_hidden,
            output,
            expert_count,
            token_sorted,
            weight_sorted,
            *temp_state,
            *temp_intermediate,
            0,
            2,
            2,
            1,
            2,
            2,
            3,
            *base_tables,
            *delta_tables,
            False,
            False,
            False,
            True,
            ACT_LIMIT,
            num_active,
        )
        torch.cuda.synchronize()

    run()
    first = output.clone()

    reference = torch.zeros(tokens, hidden, dtype=torch.float, device=DEVICE)
    for slot in range(flat_token.numel()):
        token = int(flat_token[slot])
        expert = int(flat_expert[slot])
        row = a_hidden[token : token + 1]

        def chain(streams, kind: str, mul1: bool, inp: torch.Tensor):
            trellis, suh, svh = streams[kind][expert]
            out = torch.empty(1, svh.numel(), dtype=torch.half, device=DEVICE)
            a_had = torch.empty_like(inp)
            ext.exl3_gemm(inp, trellis, out, suh, a_had, svh, -1, False, mul1, 0)
            return out.float()

        g = chain(base_streams, "w1", False, row)
        u = chain(base_streams, "w3", False, row)
        if promoted[expert]:
            g = g + chain(delta_streams, "w1", True, row)
            u = u + chain(delta_streams, "w3", True, row)
        act = torch.clamp(torch.nn.functional.silu(g), max=ACT_LIMIT)
        act = (act * torch.clamp(u, -ACT_LIMIT, ACT_LIMIT)).half()
        d = chain(base_streams, "w2", False, act)
        if promoted[expert]:
            d = d + chain(delta_streams, "w2", True, act)
        reference[token] += d[0] * weight

    rel = relative_rms(first, reference)
    finite = bool(torch.isfinite(first).all())
    gate.check(
        "dual exl3_moe b221cb0+d223cb2: mixed promotion vs chain",
        "accumulation",
        finite and rel <= args.accumulation_rel,
        rel=rel,
        limit=args.accumulation_rel,
        finite=finite,
        promoted=sum(promoted),
        num_active=num_active,
    )
    run()
    repeat_rel = relative_rms(output, first)
    gate.check(
        "dual exl3_moe b221cb0+d223cb2: repeat band (ticket scheduler)",
        "repeat-band",
        repeat_rel <= 1e-6,
        rel=repeat_rel,
        limit=1e-6,
    )


def decode_wave_tests(
    gate: Gate,
    ext: Any,
    args: argparse.Namespace,
    base_path: Path,
    delta_path: Path,
    a_hidden: torch.Tensor,
) -> None:
    """exl3_decode_wave_dual vs the chain on real 0731 packs (M=1). Covers
    the wave GEMV core incl. the 1 bpw register extraction (real K1 down)."""
    hidden = a_hidden.shape[1]
    x = a_hidden[:1].contiguous()
    num_active = len(FUSED_EXPERTS)

    base_streams: dict[str, list] = {"w1": [], "w3": [], "w2": []}
    delta_streams: dict[str, list] = {"w1": [], "w3": [], "w2": []}
    for expert in FUSED_EXPERTS:
        base_streams["w1"].append(load_stream(base_path, f"e{expert}.w1.k2"))
        base_streams["w3"].append(load_stream(base_path, f"e{expert}.w3.k2"))
        base_streams["w2"].append(load_stream(base_path, f"e{expert}.w2.k1"))
        delta_streams["w1"].append(load_stream(delta_path, f"e{expert}.w1.dk2"))
        delta_streams["w3"].append(load_stream(delta_path, f"e{expert}.w3.dk2"))
        delta_streams["w2"].append(load_stream(delta_path, f"e{expert}.w2.dk3"))
    intermediate = base_streams["w1"][0][2].numel()

    up_slots = (
        base_streams["w1"] + base_streams["w3"]
        + delta_streams["w1"] + delta_streams["w3"]
    )
    down_slots = base_streams["w2"] + delta_streams["w2"]

    def table(slots, part):
        return torch.tensor(
            [s[part].data_ptr() for s in slots], dtype=torch.int64, device=DEVICE
        )

    weights = torch.full(
        (num_active,), 1.0 / FUSED_TOP_K, dtype=torch.half, device=DEVICE
    )
    # M=1 row maps: every slot / expert stages from and scatters into row 0
    # (exact regression of the pre-batch kernel).
    up_slot_row = torch.zeros(4 * num_active, dtype=torch.int32, device=DEVICE)
    dn_expert_row = torch.zeros(num_active, dtype=torch.int32, device=DEVICE)
    a_had = torch.empty(4 * num_active, hidden, dtype=torch.half, device=DEVICE)
    c_up = torch.empty(
        4 * num_active, intermediate, dtype=torch.half, device=DEVICE
    )
    d_in = torch.empty(
        2 * num_active, intermediate, dtype=torch.half, device=DEVICE
    )
    c_down = torch.empty(2 * num_active, hidden, dtype=torch.half, device=DEVICE)
    output = torch.zeros(1, hidden, dtype=torch.float, device=DEVICE)

    def run() -> None:
        output.zero_()
        ext.exl3_decode_wave_dual(
            x,
            output,
            weights,
            up_slot_row,
            dn_expert_row,
            table(up_slots, 0),
            table(up_slots, 1),
            table(up_slots, 2),
            table(down_slots, 0),
            table(down_slots, 1),
            table(down_slots, 2),
            a_had,
            c_up,
            d_in,
            c_down,
            ACT_LIMIT,
            num_active,
        )
        torch.cuda.synchronize()

    run()
    first = output.clone()

    reference = torch.zeros(1, hidden, dtype=torch.float, device=DEVICE)
    for index in range(num_active):

        def chain(streams, kind: str, mul1: bool, inp: torch.Tensor):
            trellis, suh, svh = streams[kind][index]
            out = torch.empty(1, svh.numel(), dtype=torch.half, device=DEVICE)
            a_had_ = torch.empty_like(inp)
            ext.exl3_gemm(inp, trellis, out, suh, a_had_, svh, -1, False, mul1, 0)
            return out.float()

        g = chain(base_streams, "w1", False, x) + chain(delta_streams, "w1", True, x)
        u = chain(base_streams, "w3", False, x) + chain(delta_streams, "w3", True, x)
        act = torch.clamp(torch.nn.functional.silu(g), max=ACT_LIMIT)
        act = (act * torch.clamp(u, -ACT_LIMIT, ACT_LIMIT)).half()
        d = chain(base_streams, "w2", False, act) + chain(
            delta_streams, "w2", True, act
        )
        reference += d / FUSED_TOP_K

    rel = relative_rms(first, reference)
    finite = bool(torch.isfinite(first).all())
    gate.check(
        "decode-wave dual (real K1 down): vs chain",
        "accumulation",
        finite and rel <= args.accumulation_rel,
        rel=rel,
        limit=args.accumulation_rel,
        finite=finite,
        num_active=num_active,
    )
    run()
    repeat_rel = relative_rms(output, first)
    gate.check(
        "decode-wave dual: repeat band (atomic scatter)",
        "repeat-band",
        repeat_rel <= 1e-6,
        rel=repeat_rel,
        limit=1e-6,
    )

    # ---- row-guarded batch M<=8: same experts, DISTINCT token rows ----
    # The m*num_active picks are expanded token-major into one launch set;
    # each token's picks must stage from and scatter into that token's row.
    # Distinct x rows make a row-map bug (wrong read or wrong scatter) fail.
    def wave_reference(x_row: torch.Tensor) -> torch.Tensor:
        acc = torch.zeros(1, hidden, dtype=torch.float, device=DEVICE)
        for index in range(num_active):

            def chain(streams, kind: str, mul1: bool, inp: torch.Tensor):
                trellis, suh, svh = streams[kind][index]
                out = torch.empty(1, svh.numel(), dtype=torch.half, device=DEVICE)
                a_had_ = torch.empty_like(inp)
                ext.exl3_gemm(inp, trellis, out, suh, a_had_, svh, -1, False,
                              mul1, 0)
                return out.float()

            g = (chain(base_streams, "w1", False, x_row)
                 + chain(delta_streams, "w1", True, x_row))
            u = (chain(base_streams, "w3", False, x_row)
                 + chain(delta_streams, "w3", True, x_row))
            act = torch.clamp(torch.nn.functional.silu(g), max=ACT_LIMIT)
            act = (act * torch.clamp(u, -ACT_LIMIT, ACT_LIMIT)).half()
            d = (chain(base_streams, "w2", False, act)
                 + chain(delta_streams, "w2", True, act))
            acc += d / FUSED_TOP_K
        return acc

    for mb in (4, 8):
        if a_hidden.shape[0] < mb:
            continue
        xb = a_hidden[:mb].contiguous()
        na_b = mb * num_active
        # token-major tiling: token t reuses the same FUSED_EXPERTS set
        up_slots_b = (base_streams["w1"] * mb + base_streams["w3"] * mb
                      + delta_streams["w1"] * mb + delta_streams["w3"] * mb)
        down_slots_b = base_streams["w2"] * mb + delta_streams["w2"] * mb
        weights_b = torch.full(
            (na_b,), 1.0 / FUSED_TOP_K, dtype=torch.half, device=DEVICE
        )
        pick_row = torch.arange(mb, device=DEVICE, dtype=torch.int32) \
            .repeat_interleave(num_active)
        up_slot_row_b = pick_row.repeat(4).contiguous()
        dn_expert_row_b = pick_row.contiguous()
        a_had_b = torch.empty(4 * na_b, hidden, dtype=torch.half, device=DEVICE)
        c_up_b = torch.empty(4 * na_b, intermediate, dtype=torch.half,
                             device=DEVICE)
        d_in_b = torch.empty(2 * na_b, intermediate, dtype=torch.half,
                             device=DEVICE)
        c_down_b = torch.empty(2 * na_b, hidden, dtype=torch.half, device=DEVICE)
        output_b = torch.zeros(mb, hidden, dtype=torch.float, device=DEVICE)

        def run_b() -> None:
            output_b.zero_()
            ext.exl3_decode_wave_dual(
                xb, output_b, weights_b, up_slot_row_b, dn_expert_row_b,
                table(up_slots_b, 0), table(up_slots_b, 1), table(up_slots_b, 2),
                table(down_slots_b, 0), table(down_slots_b, 1),
                table(down_slots_b, 2),
                a_had_b, c_up_b, d_in_b, c_down_b, ACT_LIMIT, na_b)
            torch.cuda.synchronize()

        run_b()
        first_b = output_b.clone()
        reference_b = torch.cat([wave_reference(xb[t:t + 1]) for t in range(mb)])
        rel_b = relative_rms(first_b, reference_b)
        finite_b = bool(torch.isfinite(first_b).all())
        gate.check(
            f"decode-wave batched M={mb} (row-guarded): vs per-token chain",
            "accumulation",
            finite_b and rel_b <= args.accumulation_rel,
            rel=rel_b,
            limit=args.accumulation_rel,
            finite=finite_b,
            num_active=na_b,
        )
        run_b()
        repeat_b = relative_rms(output_b, first_b)
        gate.check(
            f"decode-wave batched M={mb}: repeat band (atomic scatter)",
            "repeat-band",
            repeat_b <= 1e-6,
            rel=repeat_b,
            limit=1e-6,
        )


def run_dispatch_test(gate: Gate, path: str) -> None:
    result = subprocess.run(
        [sys.executable, path],
        capture_output=True,
        text=True,
    )
    combined = (result.stdout + "\n" + result.stderr).strip()
    gate.check(
        "real 0731 full-block serving dispatch",
        "real-pack",
        result.returncode == 0 and "ALL PASS" in combined,
        returncode=result.returncode,
        tail=combined.splitlines()[-12:],
    )


def main() -> None:
    args = parse_args()
    torch.set_grad_enabled(False)
    torch.manual_seed(0xA11CE)
    _, ext = load_exl3()
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": "exl3-kernel-parity",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_sha(),
        "git_dirty": git_dirty(),
        "gpu": gpu_metadata(),
        "layer": args.layer,
        "expert": args.expert,
        "tests": [],
    }
    write_json_atomic(args.output, payload)
    gate = Gate(payload, args.output)
    guard_tests(gate)

    base_path = Path(args.base_pack) / f"exl3-l{args.layer:02d}.safetensors"
    delta_path = (
        Path(args.delta_pack)
        / f"exl3-delta-l{args.layer:02d}.safetensors"
    )
    manifest_path = (
        Path(args.delta_pack)
        / f"exl3-delta-l{args.layer:02d}.manifest.json"
    )
    with manifest_path.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    dk13 = int(manifest.get("kd13", manifest.get("kd")))
    dk2 = int(manifest.get("kd2", manifest.get("kd")))
    base_w2k = int(manifest.get("base_w2k", 2))

    capture = torch.load(
        Path(args.capture) / f"x_layer{args.layer:02d}.pt",
        map_location="cpu",
        weights_only=False,
    )
    a_hidden = capture[-args.rows :].to(DEVICE).half().contiguous()
    a_intermediate = (
        torch.randn(args.rows, 2048, device=DEVICE) * 0.05
    ).half()
    expert = args.expert
    streams = (
        (
            "base-w1-k2-cb0",
            a_hidden,
            load_stream(base_path, f"e{expert}.w1.k2"),
            2,
            "3INST",
        ),
        (
            f"base-w2-k{base_w2k}-cb0",
            a_intermediate,
            load_stream(base_path, f"e{expert}.w2.k{base_w2k}"),
            base_w2k,
            "3INST",
        ),
        (
            f"delta-w1-k{dk13}-mul1",
            a_hidden,
            load_stream(delta_path, f"e{expert}.w1.dk{dk13}"),
            dk13,
            "MUL1",
        ),
        (
            f"delta-w2-k{dk2}-mul1",
            a_intermediate,
            load_stream(delta_path, f"e{expert}.w2.dk{dk2}"),
            dk2,
            "MUL1",
        ),
    )
    for name, a, stream, bits, codebook in streams:
        validate_stream(gate, ext, args, name, a, stream, bits, codebook)

    fused_moe_tests(gate, ext, args, base_path, base_w2k, a_hidden)
    dual_moe_tests(gate, ext, args, base_path, delta_path, manifest, a_hidden)
    decode_wave_tests(gate, ext, args, base_path, delta_path, a_hidden)

    if not args.skip_dispatch_test:
        if Path(args.dispatch_test).is_file():
            run_dispatch_test(gate, args.dispatch_test)
        else:
            gate.check(
                "real 0731 full-block serving dispatch",
                "real-pack",
                False,
                error=f"missing dispatch test: {args.dispatch_test}",
            )

    payload["status"] = "fail" if gate.failed else "pass"
    write_json_atomic(args.output, payload)
    print(f"{payload['status'].upper()}: wrote {args.output}")
    raise SystemExit(1 if gate.failed else 0)


if __name__ == "__main__":
    main()
