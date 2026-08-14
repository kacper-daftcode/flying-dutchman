"""Layer-2 conformance runner ([Y] 2026-08-07, charter step 2).

Modes:
  --impl cpu   verify the oracle against the committed goldens
               (self-consistency after any oracle refactor; no GPU)
  --impl ext   verify ext.reconstruct against the oracle on silicon:
               (a) random tensors per (K in 1..4) x (cb in 0..2),
                   BIT-EXACT with NaN-class equality;
               (b) EXHAUSTIVE codebook sweep: K=8 tiles are byte-aligned
                   (window t = stream bytes (t-1, t)), so chained tiles
                   place every one of the 65536 windows at least once
                   per codebook — decode equality is checked per window
                   value against the oracle table.

Run (ext mode inside the srpoc container, PYTHONPATH includes this dir):
  python3 check_conformance.py --impl ext [--out /poc/results/layer2]
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from exl3_cpu_ref import (CB_NAMES, DECODERS, FRAG_COL, FRAG_ROW,
                          bit_exact_nanclass, reconstruct, tile_windows,
                          trellis_to_u32)

HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------
# exhaustive K=8 chain-tile construction

def stream_to_trellis_tile(stream: np.ndarray) -> np.ndarray:
    """MSB-first stream bytes [256] -> packed tile int16 [128] (K=8)."""
    vals = stream.reshape(64, 4)
    u32 = (vals[:, 0].astype(np.uint32) << 24) \
        | (vals[:, 1].astype(np.uint32) << 16) \
        | (vals[:, 2].astype(np.uint32) << 8) \
        | vals[:, 3].astype(np.uint32)
    u16 = np.empty(128, dtype=np.uint16)
    u16[0::2] = (u32 & 0xFFFF).astype(np.uint16)
    u16[1::2] = (u32 >> 16).astype(np.uint16)
    return u16.view(np.int16)


def build_exhaustive_tiles() -> tuple[np.ndarray, np.ndarray]:
    """Greedy chained walks covering all 65536 windows with K=8 tiles.
    Returns (trellis [R, 8, 128] int16, windows_per_tile [T, 256])."""
    missing = [set(range(256)) for _ in range(256)]   # hi -> {lo}
    n_missing = 65536
    tiles = []
    wins = []
    while n_missing > 0:
        hi = next(h for h in range(256) if missing[h])
        S = np.empty(256, dtype=np.uint8)
        S[0] = hi
        cur = hi
        for i in range(1, 256):
            m = missing[cur]
            lo = next(iter(m)) if m else 0
            if lo in m:
                m.discard(lo)
                n_missing -= 1
            S[i] = lo
            cur = lo
        # ring wrap pair (S[255], S[0]) may cover one more
        if S[0] in missing[cur]:
            missing[cur].discard(int(S[0]))
            n_missing -= 1
        tiles.append(stream_to_trellis_tile(S))
        w = np.empty(256, dtype=np.uint32)
        w[0] = (int(S[255]) << 8) | int(S[0])
        w[1:] = (S[:-1].astype(np.uint32) << 8) | S[1:].astype(np.uint32)
        wins.append(w)
    T = len(tiles)
    pad = (-T) % 8
    for _ in range(pad):
        tiles.append(np.zeros(128, dtype=np.int16))
        wins.append(None)
    trellis = np.stack(tiles).reshape(-1, 8, 128)
    return trellis, wins[:T]


# ---------------------------------------------------------------------------

def check_cpu(out):
    gd = os.path.join(HERE, "golden")
    verdicts = {}
    for cb, name in CB_NAMES.items():
        z = np.load(f"{gd}/codebook_{name}.npz")
        got = DECODERS[cb](z["win"]).view(np.uint16)
        v = bit_exact_nanclass(got.view(np.float16),
                               z["bits"].view(np.float16))
        verdicts[f"codebook_{name}"] = v
    for fn in sorted(os.listdir(gd)):
        if fn.startswith("tiles_"):
            z = np.load(f"{gd}/{fn}")
            K = int(fn.split("_")[1][1:])
            cb = {"3inst": 0, "mcg": 1, "mul1": 2}[
                fn.split("_")[2].split(".")[0]]
            got = reconstruct(z["trellis"], K, cb)
            verdicts[fn] = bit_exact_nanclass(
                got, z["bits"].view(np.float16))
    return verdicts


def check_ext(out):
    import torch
    try:
        from exl3_import import load_exl3
    except ImportError:  # standalone run: the loader lives in fd/tools
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
        from exl3_import import load_exl3
    _Q, ext = load_exl3()
    dev = "cuda:0"
    rng = np.random.default_rng(0x0807)
    verdicts = {}

    def ext_reconstruct(trellis_np, K, cb):
        tr = torch.from_numpy(trellis_np).to(dev)
        w = torch.empty(tr.shape[0] * 16, tr.shape[1] * 16,
                        dtype=torch.half, device=dev)
        ext.reconstruct(w, tr, K, cb == 1, cb == 2)
        return w.cpu().numpy()

    # (a) random tensors, all K x cb
    for K in (1, 2, 3, 4):
        for cb, name in CB_NAMES.items():
            trellis = rng.integers(-32768, 32768, size=(8, 16, 16 * K),
                                   dtype=np.int16)
            got = ext_reconstruct(trellis, K, cb)
            ref = reconstruct(trellis, K, cb)
            verdicts[f"random_k{K}_{name}"] = bit_exact_nanclass(got, ref)

    # (b) exhaustive codebook sweep via K=8 chain tiles
    trellis, wins = build_exhaustive_tiles()
    n_tiles = len(wins)
    # self-check: intended windows == oracle extraction
    for i in (0, n_tiles // 2, n_tiles - 1):
        w_or = tile_windows(
            trellis_to_u32(trellis.reshape(-1, 128)[i]), 8)
        assert np.array_equal(w_or, wins[i]), f"chain self-check tile {i}"
    for cb, name in CB_NAMES.items():
        got = ext_reconstruct(trellis, 8, cb)
        seen = np.zeros(65536, dtype=bool)
        bad = 0
        table = DECODERS[cb](np.arange(65536, dtype=np.uint16))
        tb = table.view(np.uint16)
        for i in range(n_tiles):
            r, c = divmod(i, 8)
            tile = got[r * 16:(r + 1) * 16, c * 16:(c + 1) * 16]
            vals = tile[FRAG_ROW, FRAG_COL].view(np.uint16)
            w = wins[i]
            ok = (vals == tb[w]) | (np.isnan(tile[FRAG_ROW, FRAG_COL])
                                    & np.isnan(table[w]))
            bad += int((~ok).sum())
            seen[w] = True
        verdicts[f"exhaustive_{name}"] = {
            "windows_covered": int(seen.sum()), "of": 65536,
            "mismatch": bad, "pass": bool(bad == 0 and seen.all())}
    return verdicts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", choices=("cpu", "ext"), required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    verdicts = check_cpu(args.out) if args.impl == "cpu" \
        else check_ext(args.out)
    overall = all(v["pass"] for v in verdicts.values())
    result = {"impl": args.impl, "pass": overall, "checks": verdicts}
    print(json.dumps(result, indent=1))
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        with open(f"{args.out}/conformance_{args.impl}.json", "w") as f:
            json.dump(result, f, indent=1)
    raise SystemExit(0 if overall else 1)


if __name__ == "__main__":
    main()
