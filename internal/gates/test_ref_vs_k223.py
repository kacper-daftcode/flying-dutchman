"""Layer-2 K223 gate: the Sinter scalar reference vs the CPU oracle on the
REAL K223 sidecar (charter step 2 — the "green on K223" half; the 0731
half is test_ref_vs_pack_0731.py on the fleet side, same oracle/goldens).

The Sinter EXL3 implementation is Mul1-only by the declared support matrix
(charter D0.1). Its scalar format reference (exl3_ref.c, dependency-free
C) is certified through a shared library against the same oracle and the
same committed goldens the fleet half uses:

  0a codebook  C mul1 decode vs golden/codebook_mul1.npz      BIT-EXACT
               (all 65536 states — settles rounding semantics: the C
               reference rounds fmaf through f32 to f16, the oracle
               single-rounds an exact f64 to f16; exhaustive equality
               proves the two schedules agree on every code)
  0b tiles     C reconstruct vs golden/tiles_k{1..4}_mul1     BIT-EXACT
  0c chain     C linear (m=8, seeded X) vs X @ golden ref64   band
  0d..0f       the same three cells for the 3INST (cb0) codebook —
               run when the reference library exports the cb0 surface
               (charter v1.8 base profile; older libraries skip)
  1  decode    C reconstruct vs oracle reconstruct on every
               sampled real K223 tensor (K2 gate/up, K3 down) BIT-EXACT
  2  chain     C linear f32 (the production half-input H128
               path) vs the oracle float64 anchor X @ W64     band
               (the W-level fp32-chain rel vs the anchor is
               reported as documentation, like the fleet half)

The chain band is deliberately NOT the fleet's 2e-6 fp32-same-chain gate:
the Sinter production path quantizes the input transform to binary16
(Xh = half(H128(half(X*suh))/sqrt(128))), so its distance to the exact
dequant anchor is half-epsilon class, not fp32-noise class. Layer-2 law
grades the float chain per consumer; the default gate here is pinned
conservatively above the measured class.

Run (no GPU; the sidecar and the reference library are explicit inputs):
  cc -O2 -fPIC -shared -o /tmp/libsinter_exl3_ref.dylib \
      "$SINTER/engine/vendor/glm52_runtime/exl3_ref.c"
  python3 test_ref_vs_k223.py \
      --sidecar "$DATA/sidecar.exl3.base" \
      --ref-lib /tmp/libsinter_exl3_ref.dylib \
      --layers all --experts-per-layer 2 [--out RESULTS_DIR]
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import struct
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import sys
from pathlib import Path

_FD_REF = Path(__file__).resolve().parents[2] / "fd" / "ref"
sys.path.insert(0, str(_FD_REF))

from exl3_cpu_ref import (bit_exact_nanclass, dequant, hadamard_128,
                          rel_band, reconstruct)

HERE = os.path.dirname(os.path.abspath(__file__))
GOLDEN = str(_FD_REF / "golden")

MUL1_ORACLE_CB = 2      # exl3_cpu_ref codebook id
MUL1_SIDECAR_CB = 1     # SNTEXL3 InfExl3Codebook value
SEED = 0x2223
CHAIN_GATE_DEFAULT = 5e-3
M_ROWS = 8

HEADER = struct.Struct("<8s12IQQQQQ32s")
INDEX_DTYPE = np.dtype([
    ("record_offset", "<u8"), ("record_bytes", "<u8"),
    ("layer", "<u4"), ("expert", "<u4"),
    ("k", "u1", (3,)), ("codebook", "u1"), ("flags", "<u4")])
PROJECTIONS = ("gate", "up", "down")


# ---------------------------------------------------------------------------
# SNTEXL3 v1 (exl3_sidecar.h is normative for this layout)

def _align16(offset: int) -> int:
    return (offset + 15) & ~15


class Sidecar:
    def __init__(self, path: str):
        self.path = path
        with open(path, "rb") as f:
            head = f.read(HEADER.size)
        (magic, version, header_bytes, index_entry_bytes, record_alignment,
         projection_count, codebook, d, i, e, first_dense, n_sparse, flags,
         record_count, index_offset, index_bytes, data_offset, file_bytes,
         _reserved) = HEADER.unpack(head)
        if magic != b"SNTEXL3\0" or version != 1:
            raise ValueError(f"not an SNTEXL3 v1 sidecar: {path}")
        if (header_bytes != 128 or index_entry_bytes != 32
                or projection_count != 3 or codebook != MUL1_SIDECAR_CB):
            raise ValueError("unsupported sidecar header fields")
        if os.path.getsize(path) != file_bytes:
            raise ValueError("file_bytes does not match the file")
        self.d, self.i, self.e = d, i, e
        self.first_dense, self.n_sparse = first_dense, n_sparse
        self.record_count = record_count
        raw = np.memmap(path, mode="r", dtype=np.uint8)
        self.raw = raw
        self.index = raw[index_offset:index_offset + index_bytes] \
            .view(INDEX_DTYPE)
        if len(self.index) != record_count:
            raise ValueError("index size does not match record_count")
        by_key = {}
        for pos, entry in enumerate(self.index):
            by_key[(int(entry["layer"]), int(entry["expert"]))] = pos
        self.by_key = by_key

    def layers(self) -> list[int]:
        return sorted({int(x) for x in self.index["layer"]})

    def components(self, layer: int, expert: int):
        """-> dict projection -> (K, in_f, out_f, suh f16, svh f16,
        trellis int16 [R, C, 16K])."""
        entry = self.index[self.by_key[(layer, expert)]]
        if int(entry["codebook"]) != MUL1_SIDECAR_CB:
            raise ValueError("non-Mul1 record")
        base = int(entry["record_offset"])
        out = {}
        offset = 0
        for pi, name in enumerate(PROJECTIONS):
            in_f, out_f = ((self.d, self.i) if name != "down"
                           else (self.i, self.d))
            K = int(entry["k"][pi])
            offset = _align16(offset)
            suh = self.raw[base + offset:base + offset + in_f * 2] \
                .view("<u2").view(np.float16)
            offset = _align16(offset + in_f * 2)
            svh = self.raw[base + offset:base + offset + out_f * 2] \
                .view("<u2").view(np.float16)
            offset = _align16(offset + out_f * 2)
            words = (in_f // 16) * (out_f // 16) * 16 * K
            trellis = np.ascontiguousarray(
                self.raw[base + offset:base + offset + words * 2]
                .view("<i2")).reshape(in_f // 16, out_f // 16, 16 * K)
            offset += words * 2
            out[name] = (K, in_f, out_f, np.ascontiguousarray(suh),
                         np.ascontiguousarray(svh), trellis)
        if _align16(offset) != int(entry["record_bytes"]):
            raise ValueError(
                f"derived record size {_align16(offset)} != index "
                f"record_bytes {int(entry['record_bytes'])}")
        return out


# ---------------------------------------------------------------------------
# Sinter scalar reference (exl3_ref.c) through ctypes

class SinterRef:
    def __init__(self, lib_path: str):
        lib = ctypes.CDLL(lib_path)
        u16p = ctypes.POINTER(ctypes.c_uint16)
        f32p = ctypes.POINTER(ctypes.c_float)
        self.lib = lib
        self.u16p = u16p
        self.f32p = f32p
        self._decode = {}
        self._reconstruct = {}
        self._linear = {}
        for cb_name in ("mul1", "3inst"):
            try:
                decode = getattr(lib, f"inf_exl3_ref_{cb_name}_f16")
                reconstruct = getattr(
                    lib, f"inf_exl3_ref_reconstruct_{cb_name}_f16")
                linear = getattr(lib, f"inf_exl3_ref_linear_{cb_name}_f32")
            except AttributeError:
                continue
            decode.restype = ctypes.c_uint16
            decode.argtypes = [ctypes.c_uint16]
            reconstruct.restype = ctypes.c_int
            reconstruct.argtypes = [
                u16p, ctypes.c_size_t, u16p, ctypes.c_size_t,
                ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint]
            linear.restype = ctypes.c_int
            linear.argtypes = [
                f32p, ctypes.c_size_t, u16p, ctypes.c_size_t,
                ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
                u16p, ctypes.c_size_t, ctypes.c_uint,
                u16p, ctypes.c_size_t, u16p, ctypes.c_size_t]
            self._decode[cb_name] = decode
            self._reconstruct[cb_name] = reconstruct
            self._linear[cb_name] = linear
        if "mul1" not in self._decode:
            raise RuntimeError(f"{lib_path} exports no Mul1 reference")

    def codebooks(self):
        return sorted(self._decode)

    def _u16(self, array: np.ndarray):
        return array.ctypes.data_as(self.u16p)

    def decode_table(self, cb_name: str = "mul1") -> np.ndarray:
        out = np.empty(65536, dtype=np.uint16)
        fn = self._decode[cb_name]
        for state in range(65536):
            out[state] = fn(state)
        return out

    def mul1_table(self) -> np.ndarray:
        return self.decode_table("mul1")

    def reconstruct(self, trellis: np.ndarray, K: int,
                    cb_name: str = "mul1") -> np.ndarray:
        R, C, S = trellis.shape
        assert S == 16 * K
        k, n = R * 16, C * 16
        words = np.ascontiguousarray(trellis.reshape(-1)).view(np.uint16)
        out = np.empty(k * n, dtype=np.uint16)
        ok = self._reconstruct[cb_name](
            self._u16(out), out.size, self._u16(words), words.size, k, n, K)
        if not ok:
            raise RuntimeError(
                f"inf_exl3_ref_reconstruct_{cb_name}_f16 rejected")
        return out.reshape(k, n).view(np.float16)

    def linear(self, x16: np.ndarray, trellis: np.ndarray, K: int,
               suh: np.ndarray, svh: np.ndarray,
               cb_name: str = "mul1") -> np.ndarray:
        m, k = x16.shape
        R, C, S = trellis.shape
        assert S == 16 * K and R * 16 == k
        n = C * 16
        words = np.ascontiguousarray(trellis.reshape(-1)).view(np.uint16)
        xin = np.ascontiguousarray(x16).view(np.uint16)
        suh16 = np.ascontiguousarray(suh).view(np.uint16)
        svh16 = np.ascontiguousarray(svh).view(np.uint16)
        out = np.empty(m * n, dtype=np.float32)
        ok = self._linear[cb_name](
            out.ctypes.data_as(self.f32p), out.size,
            self._u16(xin), xin.size, m, k, n,
            self._u16(words), words.size, K,
            self._u16(suh16), suh16.size, self._u16(svh16), svh16.size)
        if not ok:
            raise RuntimeError(f"inf_exl3_ref_linear_{cb_name}_f32 rejected")
        return out.reshape(m, n)


# ---------------------------------------------------------------------------
# oracle chain on an already-reconstructed W (op order identical to dequant)

def chain_from_w(w16: np.ndarray, suh: np.ndarray, svh: np.ndarray,
                 dtype) -> np.ndarray:
    w = w16.astype(dtype)
    had = hadamard_128(dtype)
    k, n = w.shape
    w = (had @ w.reshape(-1, 128, n)).reshape(k, n)
    w = w * suh.astype(dtype)[:, None]
    w = (w.reshape(k, -1, 128) @ had).reshape(k, n)
    w = w * svh.astype(dtype)[None, :]
    return w


def seeded_x(layer: int, expert: int, proj: int, k: int) -> np.ndarray:
    rng = np.random.default_rng((SEED, layer, expert, proj))
    return rng.uniform(-1.0, 1.0, size=(M_ROWS, k)).astype(np.float16)


# ---------------------------------------------------------------------------
# golden cells (0a/0b/0c)

def golden_cells(ref: SinterRef, chain_gate: float) -> dict:
    cells = {}
    for cb_name in ref.codebooks():
        z = np.load(os.path.join(GOLDEN, f"codebook_{cb_name}.npz"))
        table = ref.decode_table(cb_name)
        cells[f"codebook_{cb_name}_exhaustive"] = bit_exact_nanclass(
            table.view(np.float16), z["bits"].view(np.float16))
        for K in (1, 2, 3, 4):
            z = np.load(os.path.join(GOLDEN, f"tiles_k{K}_{cb_name}.npz"))
            got = ref.reconstruct(z["trellis"], K, cb_name)
            cells[f"tiles_k{K}_{cb_name}"] = bit_exact_nanclass(
                got, z["bits"].view(np.float16))
            z = np.load(os.path.join(GOLDEN, f"chain_k{K}_{cb_name}.npz"))
            x = seeded_x(0, 0, K, z["ref64"].shape[0])
            y_ours = ref.linear(x, z["trellis"], K, z["suh"], z["svh"],
                                cb_name)
            y64 = x.astype(np.float64) @ z["ref64"]
            rel = rel_band(y_ours.astype(np.float64), y64)
            cells[f"chain_k{K}_{cb_name}"] = {
                "rel_linear_vs_anchor64": rel,
                "golden_rel32": float(z["rel32"]),
                "pass": bool(rel <= chain_gate)}
    return cells


# ---------------------------------------------------------------------------
# per-record worker

_G: dict = {}


def _worker_init(sidecar_path: str, ref_lib: str, chain_gate: float,
                 self_check: bool):
    _G["sidecar"] = Sidecar(sidecar_path)
    _G["ref"] = SinterRef(ref_lib)
    _G["chain_gate"] = chain_gate
    _G["self_check"] = self_check


def _run_record(job) -> list[dict]:
    layer, expert = job
    sidecar: Sidecar = _G["sidecar"]
    ref: SinterRef = _G["ref"]
    chain_gate: float = _G["chain_gate"]
    results = []
    comps = sidecar.components(layer, expert)
    for pi, name in enumerate(PROJECTIONS):
        K, in_f, out_f, suh, svh, trellis = comps[name]
        w_ours = ref.reconstruct(trellis, K)
        w_or = reconstruct(trellis, K, MUL1_ORACLE_CB)
        dec = bit_exact_nanclass(w_ours, w_or)
        w64 = chain_from_w(w_or, suh, svh, np.float64)
        if _G["self_check"]:
            direct = dequant(trellis, suh, svh, K, MUL1_ORACLE_CB,
                             dtype=np.float64)
            assert np.array_equal(w64, direct), "chain_from_w drift"
            _G["self_check"] = False
        w32 = chain_from_w(w_or, suh, svh, np.float32)
        rel_w32 = rel_band(w32.astype(np.float64), w64)
        x = seeded_x(layer, expert, pi, in_f)
        y_ours = ref.linear(x, trellis, K, suh, svh)
        y64 = x.astype(np.float64) @ w64
        rel_ours = rel_band(y_ours.astype(np.float64), y64)
        ok = dec["pass"] and rel_ours <= chain_gate
        results.append({
            "layer": layer, "expert": expert, "projection": name,
            "K": K, "shape": [in_f, out_f], "decode": dec,
            "chain_rel_linear_vs_anchor64": rel_ours,
            "chain_rel_w32_vs_anchor64": rel_w32, "pass": ok})
        print(f"[L{layer:02d} e{expert:03d}] {name} k{K}: decode "
              f"{'PASS' if dec['pass'] else 'FAIL'} "
              f"({dec['mismatch']} bad/{dec['total']}), chain rel "
              f"{rel_ours:.2e} (w32 {rel_w32:.2e}) -> "
              f"{'PASS' if ok else 'FAIL'}", flush=True)
    return results


# ---------------------------------------------------------------------------

def pick_experts(layers: list[int], per_layer: int, e: int) -> list:
    jobs = []
    for layer in layers:
        rng = np.random.default_rng((SEED, layer))
        chosen = sorted(int(x) for x in
                        rng.choice(e, size=per_layer, replace=False))
        jobs.extend((layer, expert) for expert in chosen)
    return jobs


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sidecar", required=True)
    ap.add_argument("--ref-lib", required=True)
    ap.add_argument("--manifest", default=None,
                    help="optional sidecar manifest JSON, recorded by hash")
    ap.add_argument("--layers", default="all")
    ap.add_argument("--experts-per-layer", type=int, default=2)
    ap.add_argument("--experts", default=None,
                    help="explicit expert csv overriding the seeded pick")
    ap.add_argument("--chain-gate", type=float, default=CHAIN_GATE_DEFAULT)
    ap.add_argument("--jobs", type=int,
                    default=max(1, min(8, (os.cpu_count() or 2) // 2)))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    sidecar = Sidecar(args.sidecar)
    ref = SinterRef(args.ref_lib)

    layers = sidecar.layers() if args.layers == "all" \
        else [int(x) for x in args.layers.split(",")]
    if args.experts is not None:
        experts = [int(x) for x in args.experts.split(",")]
        jobs = [(layer, expert) for layer in layers for expert in experts]
    else:
        jobs = pick_experts(layers, args.experts_per_layer, sidecar.e)

    cells0 = golden_cells(ref, args.chain_gate)
    for name, verdict in cells0.items():
        print(f"[golden] {name}: "
              f"{'PASS' if verdict['pass'] else 'FAIL'} {verdict}",
              flush=True)

    results = []
    if args.jobs > 1:
        with ProcessPoolExecutor(
                max_workers=args.jobs, initializer=_worker_init,
                initargs=(args.sidecar, args.ref_lib, args.chain_gate,
                          False)) as pool:
            for chunk in pool.map(_run_record, jobs):
                results.extend(chunk)
    else:
        _worker_init(args.sidecar, args.ref_lib, args.chain_gate, True)
        for job in jobs:
            results.extend(_run_record(job))

    overall = (all(v["pass"] for v in cells0.values())
               and all(r["pass"] for r in results)
               and bool(results))
    summary = {
        "gate": "k223-layer2-conformance",
        "sidecar": os.path.abspath(args.sidecar),
        "sidecar_bytes": os.path.getsize(args.sidecar),
        "manifest": ({"path": os.path.abspath(args.manifest),
                      "sha256": file_sha256(args.manifest)}
                     if args.manifest else None),
        "ref_lib": os.path.abspath(args.ref_lib),
        "geometry": {"d": sidecar.d, "i": sidecar.i, "e": sidecar.e,
                     "first_dense": sidecar.first_dense,
                     "n_sparse": sidecar.n_sparse,
                     "records": int(sidecar.record_count)},
        "layers": layers, "records_sampled": len(jobs),
        "tensors": len(results),
        "chain_gate": args.chain_gate, "m_rows": M_ROWS, "seed": SEED,
        "golden_cells": cells0,
        "worst_chain_rel": max((r["chain_rel_linear_vs_anchor64"]
                                for r in results), default=None),
        "worst_w32_rel": max((r["chain_rel_w32_vs_anchor64"]
                              for r in results), default=None),
        "decode_mismatch_total": sum(r["decode"]["mismatch"]
                                     for r in results),
        "pass": overall,
        "results": results,
    }
    print(json.dumps({k: v for k, v in summary.items()
                      if k != "results"}, indent=1))
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "k223_layer2_conformance.json"),
                  "w") as f:
            json.dump(summary, f, indent=1)
    raise SystemExit(0 if overall else 1)


if __name__ == "__main__":
    main()
