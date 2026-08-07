"""EXL3 CPU reference (oracle) — charter layer 2, fleet side ([Y] 2026-08-07).

Pure-numpy, GPU-free reimplementation of the EXL3 trellis decode and the
pack dequant chain, mirroring the ext bit-for-bit where the ext is
bitwise-defined and float64-anchored where it is not:

  * window extraction  — generic-K mirror of exl3_dq.cuh::dq() semantics:
    weight t of a 256-weight tile reads the 16-bit window ending at bit
    (t+257)*K of the tile's MSB-first uint32 bit ring (256*K bits).
    Verified symbolically against the aligned fast paths (K=1/2/4) and,
    on silicon, against ext.reconstruct (check_conformance.py).
  * codebooks          — codebook.cuh constants:
      cb0 3INST: v=(w*89226354+64248484)&M32; v=(v&0x8fff8fff)^0x3b603b60;
                 weight = fp16(lo16) + fp16(hi16)             (half add, RN)
      cb1 MCG:   v=(w*0xCBAC1FED)&M32; same lop3 + half add
      cb2 MUL1:  v=(w*0x83DCD12D)&M32; s=bytesum(v)+0x6400;
                 weight = hfma(bits16(s), 0x1eee, 0xc931)     (half FMA)
    Half add/FMA are emulated with a single rounding (float64 exact
    intermediate -> fp16 RN), which is the IEEE semantics of __hadd/__hfma.
  * fragment map       — tensor-core layout of reconstruct.cu: weight
    t = p*8+j of a tile lands at row 2*(p&3) + (j&1) + 8*((j>>1)&1),
    col (p>>2) + 8*(j>>2). Identical to the validated wave-lab map.
  * dequant chain      — build_delta_pack.dequant_base semantics:
    W = had_l(reconstruct) * suh[:,None]; W = had_r(W) * svh[None,:]
    with H_128 = Sylvester (H[i,j] = (-1)^popcount(i&j)) scaled 1/sqrt(128)
    (exllamav3 get_hadamard(128) resolves to the Sylvester chain from
    hadamard_1.txt). float32 mode mirrors the torch chain; float64 mode
    is the reference anchor.

Tolerance classes (charter layer 2, from the kernel-lab parity culture):
  decode/reconstruct   : BIT-EXACT (NaN-class equality: any NaN == any NaN
                         — half add of two decoded halves can produce
                         inf/NaN for codes the quantizer never emits;
                         payload bits are backend-specific)
  dequant float chain  : band vs the float64 anchor (report rel; gate
                         per consumer, fp32 implementations expected
                         within ~2e-6 of each other)
"""
from __future__ import annotations

import math

import numpy as np

M32 = np.uint64(0xFFFFFFFF)

CB_NAMES = {0: "3inst", 1: "mcg", 2: "mul1"}
CB_IDS = {v: k for k, v in CB_NAMES.items()}


# ---------------------------------------------------------------------------
# codebook decode: uint16 window -> fp16 weight (vectorized)

def _lop3_half_add(v: np.ndarray) -> np.ndarray:
    """(v & 0x8fff8fff) ^ 0x3b603b60, then fp16(lo16) + fp16(hi16) (RN)."""
    v = (v & np.uint32(0x8FFF8FFF)) ^ np.uint32(0x3B603B60)
    lo = (v & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16)
    hi = (v >> np.uint32(16)).astype(np.uint16).view(np.float16)
    # numpy adds fp16 via float32 with one final rounding == __hadd
    return lo + hi


def decode_cb0(w: np.ndarray) -> np.ndarray:
    """3INST: LCG mult+add, lop3 mask, half add."""
    v = (w.astype(np.uint64) * np.uint64(89226354) + np.uint64(64248484)) & M32
    return _lop3_half_add(v.astype(np.uint32))


def decode_cb1(w: np.ndarray) -> np.ndarray:
    """MCG: multiply-only hash, lop3 mask, half add."""
    v = (w.astype(np.uint64) * np.uint64(0xCBAC1FED)) & M32
    return _lop3_half_add(v.astype(np.uint32))


def decode_cb2(w: np.ndarray) -> np.ndarray:
    """MUL1: multiply hash, byte-sum + 0x6400 bit-trick, half FMA."""
    v = (w.astype(np.uint64) * np.uint64(0x83DCD12D)) & M32
    v = v.astype(np.uint32)
    s = ((v & np.uint32(0xFF))
         + ((v >> np.uint32(8)) & np.uint32(0xFF))
         + ((v >> np.uint32(16)) & np.uint32(0xFF))
         + ((v >> np.uint32(24)) & np.uint32(0xFF))
         + np.uint32(0x6400)).astype(np.uint16)
    h = s.view(np.float16).astype(np.float64)
    k_inv = np.float64(np.array(0x1EEE, dtype=np.uint16).view(np.float16)[()])
    k_bias = np.float64(np.array(0xC931, dtype=np.uint16).view(np.float16)[()])
    # exact product+sum in float64, single rounding to fp16 == __hfma
    return (h * k_inv + k_bias).astype(np.float16)


DECODERS = {0: decode_cb0, 1: decode_cb1, 2: decode_cb2}


# ---------------------------------------------------------------------------
# tile geometry

def _frag_map() -> tuple[np.ndarray, np.ndarray]:
    """t (0..255) -> (row, col) inside the 16x16 tile (reconstruct.cu map)."""
    t = np.arange(256)
    p, j = t // 8, t % 8
    row = 2 * (p & 3) + (j & 1) + 8 * ((j >> 1) & 1)
    col = (p >> 2) + 8 * (j >> 2)
    return row, col


FRAG_ROW, FRAG_COL = _frag_map()


def tile_windows(u32: np.ndarray, K: int) -> np.ndarray:
    """One packed tile (8*K uint32, memory order) -> 256 uint16 windows.

    Mirror of exl3_dq.cuh::dq(): window of weight t ends at bit
    b1=(t+257)*K of the MSB-first uint32 ring; extraction is
    funnelshift_r(ptr[i1 % ring], ptr[i0 % ring], (i1+1)*32 - b1) & 0xffff.
    """
    ring = 8 * K
    t = np.arange(256, dtype=np.int64)
    b1 = (t + 257) * K
    b0 = b1 - 16
    i0 = b0 // 32
    i1 = (b1 - 1) // 32
    s0 = ((i1 + 1) * 32 - b1).astype(np.uint64)
    a = u32[(i0 % ring)].astype(np.uint64)
    b = u32[(i1 % ring)].astype(np.uint64)
    return (((a << np.uint64(32)) | b) >> s0).astype(np.uint32) \
        & np.uint32(0xFFFF)


def trellis_to_u32(trellis_tile: np.ndarray) -> np.ndarray:
    """Packed tile int16/uint16 [16*K] (memory order) -> uint32 [8*K]."""
    u16 = trellis_tile.astype(np.int16).view(np.uint16).astype(np.uint32)
    return u16[0::2] | (u16[1::2] << np.uint32(16))


def decode_tile(trellis_tile: np.ndarray, K: int, cb: int) -> np.ndarray:
    """Packed tile [16*K] int16 -> fp16 tile [16, 16] (k rows, n cols)."""
    win = tile_windows(trellis_to_u32(trellis_tile), K)
    wts = DECODERS[cb](win)
    tile = np.zeros((16, 16), dtype=np.float16)
    tile[FRAG_ROW, FRAG_COL] = wts
    return tile


def reconstruct(trellis: np.ndarray, K: int, cb: int) -> np.ndarray:
    """Mirror of ext.reconstruct: trellis int16 [R, C, 16*K] ->
    fp16 [R*16, C*16]."""
    R, C, S = trellis.shape
    assert S == 16 * K, (S, K)
    out = np.zeros((R * 16, C * 16), dtype=np.float16)
    for r in range(R):
        for c in range(C):
            out[r * 16:(r + 1) * 16, c * 16:(c + 1) * 16] = \
                decode_tile(trellis[r, c], K, cb)
    return out


# ---------------------------------------------------------------------------
# dequant chain (pack tensor -> weight matrix)

def hadamard_128(dtype=np.float64) -> np.ndarray:
    """Sylvester H_128 (exllamav3 get_hadamard(128)), scaled 1/sqrt(128).
    float32 dtype reproduces the torch chain's constants bit-for-bit."""
    i = np.arange(128)
    pop = np.array([bin(x).count("1") for x in range(128)])
    signs = 1.0 - 2.0 * (pop[(i[:, None] & i[None, :])] % 2)
    if dtype == np.float32:
        return (signs.astype(np.float32)
                * np.float32(1.0 / math.sqrt(128)))
    return signs.astype(np.float64) / math.sqrt(128.0)


def dequant(trellis: np.ndarray, suh: np.ndarray, svh: np.ndarray,
            K: int, cb: int, dtype=np.float64) -> np.ndarray:
    """Mirror of build_delta_pack.dequant_base:
    reconstruct -> had_l*suh -> had_r*svh. dtype float64 = anchor,
    float32 = mirror of the torch fp32 chain."""
    w = reconstruct(trellis, K, cb).astype(dtype)
    had = hadamard_128(dtype)
    k, n = w.shape
    w = (had @ w.reshape(-1, 128, n)).reshape(k, n)
    w = w * suh.astype(dtype)[:, None]
    w = (w.reshape(k, -1, 128) @ had).reshape(k, n)
    w = w * svh.astype(dtype)[None, :]
    return w


# ---------------------------------------------------------------------------
# comparison helpers (tolerance classes)

def bits16(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x, dtype=np.float16).view(np.uint16)


def bit_exact_nanclass(a: np.ndarray, b: np.ndarray) -> dict:
    """BIT-EXACT with NaN-class equality. Returns verdict dict."""
    ba, bb = bits16(a), bits16(b)
    same = ba == bb
    nan_a = np.isnan(a)
    nan_b = np.isnan(b)
    nan_ok = nan_a & nan_b
    bad = ~(same | nan_ok)
    return {"total": int(a.size), "exact": int(same.sum()),
            "nan_class": int((nan_ok & ~same).sum()),
            "mismatch": int(bad.sum()),
            "pass": bool(bad.sum() == 0),
            "nan_count": int(nan_a.sum())}


def rel_band(a: np.ndarray, ref: np.ndarray) -> float:
    num = float(np.square(a - ref).sum())
    den = float(np.square(ref).sum())
    return math.sqrt(num / max(den, 1e-300))
