"""Shared contracts for the EXL3 kernel campaign harness."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Callable

import torch

# Parity artifacts keep their v1 contract. Benchmark artifacts have a
# separate version because v2 makes cache residency an explicit part of the
# measurement contract (hot loop vs rotating cold weight sets).
SCHEMA_VERSION = 1
BENCH_SCHEMA_VERSION = 2
HIDDEN = 4096
INTERMEDIATE = 2048
TOP_K = 6
CANONICAL_M = (1, 4, 8, 16, 64, 2048)
BASE_PLANS = ((2, 2, 1), (2, 2, 2))
DELTA_PLAN = (2, 2, 3)
MIN_WARMUP = 100
MIN_ITERS = 500
DEFAULT_PEAK_GB_S = 1792.0
MUL1_MULT = 0x83DCD12D


def repo_root() -> Path:
    """Return the Flying Dutchman checkout root."""
    return Path(__file__).resolve().parents[3]


def git_sha() -> str:
    result = subprocess.run(
        ["git", "-C", str(repo_root()), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def git_dirty() -> bool:
    result = subprocess.run(
        ["git", "-C", str(repo_root()), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    )
    return bool(result.stdout.strip())


def gpu_metadata(device: int = 0) -> dict[str, Any]:
    props = torch.cuda.get_device_properties(device)
    meta: dict[str, Any] = {
        "index": device,
        "name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "sm_count": props.multi_processor_count,
        "memory_bytes": props.total_memory,
    }
    l2_cache_size = getattr(props, "L2_cache_size", None)
    if l2_cache_size is not None:
        meta["l2_cache_bytes"] = int(l2_cache_size)
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                str(device),
                "--query-gpu=uuid,driver_version",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        uuid, driver = (part.strip() for part in result.stdout.split(",", 1))
        meta.update(uuid=uuid, driver=driver)
    except (FileNotFoundError, subprocess.CalledProcessError, ValueError):
        pass
    return meta


def validate_timing_budget(warmup: int, iters: int, quick: bool) -> None:
    if quick:
        return
    if warmup < MIN_WARMUP or iters < MIN_ITERS:
        raise ValueError(
            f"canonical runs require warmup>={MIN_WARMUP} and "
            f"iters>={MIN_ITERS}"
        )


def time_cuda_us(
    fn: Callable[[], Any],
    warmup: int,
    iters: int,
) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000.0 / iters


def effective_bandwidth(
    byte_count: int,
    us: float,
    peak_gb_s: float,
) -> tuple[float, float]:
    gb_s = byte_count / (us * 1e-6) / 1e9
    return gb_s, gb_s / peak_gb_s * 100.0


def require_dense(tensor: torch.Tensor, name: str) -> None:
    if not tensor.is_contiguous() or any(stride == 0 for stride in tensor.stride()):
        raise ValueError(f"{name} must be dense and contiguous")


def require_distinct(
    left: torch.Tensor,
    right: torch.Tensor,
    left_name: str,
    right_name: str,
) -> None:
    if left.untyped_storage().data_ptr() == right.untyped_storage().data_ptr():
        raise ValueError(f"{left_name} must not alias {right_name}")


def relative_rms(actual: torch.Tensor, expected: torch.Tensor) -> float:
    a = actual.float()
    e = expected.float()
    return (
        (a - e).square().mean().sqrt()
        / e.square().mean().sqrt().clamp_min(1e-30)
    ).item()


def write_json_atomic(path: str | os.PathLike[str], payload: Any) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=output.parent,
        prefix=f".{output.name}.",
        delete=False,
    ) as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        temp_name = handle.name
    os.replace(temp_name, output)


def record_key(record: dict[str, Any]) -> str:
    identity = {
        "kernel": record["kernel"],
        "shape": record["shape"],
        "plan": record.get("plan"),
        "codebook": record.get("codebook"),
        "variant": record.get("variant"),
    }
    return json.dumps(identity, sort_keys=True, separators=(",", ":"))
