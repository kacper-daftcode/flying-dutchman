#!/usr/bin/env python3
"""Compare kernel benchmark JSON against the last green baseline."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
from typing import Any

from lab_common import record_key

SUPPORTED_SCHEMA_VERSIONS = {1, 2}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--threshold-pct", type=float, default=3.0)
    parser.add_argument("--ledger")
    parser.add_argument("--allow-noncanonical", action="store_true")
    parser.add_argument("--allow-gpu-mismatch", action="store_true")
    return parser.parse_args()


def load(path: str, allow_noncanonical: bool = False) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("schema_version") not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(f"{path}: unsupported schema_version")
    if payload.get("kind") != "exl3-kernel-benchmark":
        raise ValueError(f"{path}: not an EXL3 kernel benchmark")
    if payload["schema_version"] == 1:
        payload.setdefault("mode", "hot")
        payload.setdefault(
            "rotation",
            {
                "sets": 1,
                "order": "round-robin",
                "scope": "weight-replicas-per-record",
            },
        )
    else:
        mode = payload.get("mode")
        if mode not in {"hot", "cold"}:
            raise ValueError(f"{path}: schema v2 requires mode hot or cold")
        rotation = payload.get("rotation", {})
        sets = rotation.get("sets")
        if not isinstance(sets, int) or sets < 1:
            raise ValueError(f"{path}: invalid rotation.sets")
        if (
            rotation.get("order") != "round-robin"
            or rotation.get("scope") != "weight-replicas-per-record"
        ):
            raise ValueError(f"{path}: unsupported rotation contract")
        if mode == "hot" and sets != 1:
            raise ValueError(f"{path}: hot mode requires one weight set")
        if mode == "cold" and sets < 2:
            raise ValueError(f"{path}: cold mode requires at least two weight sets")
        for record in payload.get("records", []):
            cache = record.get("cache", {})
            if (
                cache.get("mode") != mode
                or cache.get("rotation_sets") != sets
                or cache.get("weight_sets_disjoint") is not True
            ):
                raise ValueError(
                    f"{path}: record cache contract differs from top level"
                )
    canary = payload.get("canary")
    if (
        canary is not None
        and not canary.get("clean", True)
        and not allow_noncanonical
    ):
        raise ValueError(
            f"{path}: canary drift {canary.get('drift_pct')}% — the run was "
            "contaminated (co-tenant/clocks); re-measure it"
        )
    return payload


def append_ledger(path: str, entry: dict[str, Any]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(entry, sort_keys=True, separators=(",", ":")) + "\n"
    descriptor = os.open(output, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        os.write(descriptor, line.encode())
        os.fsync(descriptor)
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def main() -> None:
    args = parse_args()
    baseline = load(args.baseline, args.allow_noncanonical)
    candidate = load(args.candidate, args.allow_noncanonical)
    if not args.allow_noncanonical:
        if not baseline.get("canonical") or not candidate.get("canonical"):
            raise ValueError("performance gates require canonical benchmark runs")
    if baseline["mode"] != candidate["mode"]:
        raise ValueError(
            f"cache-mode mismatch: baseline={baseline['mode']} "
            f"candidate={candidate['mode']}"
        )
    if (
        baseline["mode"] == "cold"
        and baseline["rotation"] != candidate["rotation"]
    ):
        raise ValueError(
            "cold rotation contract mismatch; compare the same set count, "
            "order and scope"
        )

    base_gpu = baseline.get("gpu", {})
    candidate_gpu = candidate.get("gpu", {})
    gpu_fields = ("name", "compute_capability")
    gpu_match = all(base_gpu.get(key) == candidate_gpu.get(key) for key in gpu_fields)
    if not gpu_match and not args.allow_gpu_mismatch:
        raise ValueError(
            "GPU class mismatch; pass --allow-gpu-mismatch only for an "
            "explicit cross-device comparison"
        )

    base_records = {
        record_key(record): record
        for record in baseline["records"]
        if record.get("status") == "pass"
    }
    candidate_records = {
        record_key(record): record
        for record in candidate["records"]
        if record.get("status") == "pass"
    }
    comparisons: list[dict[str, Any]] = []
    failed = False
    for key, base in sorted(base_records.items()):
        current = candidate_records.get(key)
        if current is None:
            comparisons.append(
                {
                    "key": key,
                    "status": "missing",
                    "baseline_us": base["us"],
                }
            )
            failed = True
            continue
        delta_pct = (float(current["us"]) / float(base["us"]) - 1.0) * 100.0
        status = "fail" if delta_pct > args.threshold_pct else "pass"
        failed |= status == "fail"
        comparisons.append(
            {
                "key": key,
                "status": status,
                "baseline_us": base["us"],
                "candidate_us": current["us"],
                "delta_pct": round(delta_pct, 4),
                "baseline_launch_cfg": base.get("launch_cfg"),
                "candidate_launch_cfg": current.get("launch_cfg"),
            }
        )

    new_keys = sorted(candidate_records.keys() - base_records.keys())
    entry = {
        "kind": "exl3-kernel-perfgate",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "fail" if failed else "pass",
        "threshold_pct": args.threshold_pct,
        "mode": baseline["mode"],
        "rotation": baseline["rotation"],
        "baseline": {
            "path": str(Path(args.baseline).resolve()),
            "git_sha": baseline.get("git_sha"),
            "gpu": base_gpu,
        },
        "candidate": {
            "path": str(Path(args.candidate).resolve()),
            "git_sha": candidate.get("git_sha"),
            "gpu": candidate_gpu,
        },
        "comparisons": comparisons,
        "new_records": new_keys,
    }
    for comparison in comparisons:
        delta = comparison.get("delta_pct")
        delta_text = "" if delta is None else f" delta={delta:+.2f}%"
        print(
            f"{comparison['status'].upper():7} "
            f"{comparison['key']}{delta_text}"
        )
    if new_keys:
        print(f"NEW: {len(new_keys)} candidate record(s) without a baseline")
    print(
        f"{entry['status'].upper()}: {len(comparisons)} compared, "
        f"threshold={args.threshold_pct:.2f}%"
    )
    if args.ledger:
        append_ledger(args.ledger, entry)
        print(f"appended {args.ledger}")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
