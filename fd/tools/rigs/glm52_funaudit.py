"""GLM-5.2 per-expert functional damage table vs the FP8 master
([H] 2026-08-22) — contract `fd-master-proxy-functional-audit-v1`
(quality-ladder-spec §1), report schema mirroring the reference
implementation (`exl3_fd_master_proxy_audit.py audit-functional`,
funct-b-20260813) so tables join per (layer, expert):

    per expert, per candidate C:
      fun_C = sqrt( Sum_{gate,up} tr(D H D^T) / Sum_{gate,up} tr(W H W^T) )
      w_C   = sqrt( Sum_{gate,up,down} |D|_F^2 / Sum |W|_F^2 )
    D = reconstruct(C) - dequant(master FP8), W = dequant(master FP8),
    H = E[xx^T] from the epoch capture (sum form; normalization cancels).

Candidates here: the base pack alone (serving mix w13@K2 + w2@K<base-w2k>)
plus base+delta for every --delta name=/dir; delta rungs (kd13/kd2) come
from each delta manifest. No NVFP4 anchor on this host — `floor_*` fields
are emitted only when --nvfp4 is given; anchor rows join from the
reference audit (identical master + identical capture H digests).

Numerics: dequant chains f32 (decode is bit-exact by the layer-2 law),
quadratic forms f32 GEMM with TF32 disabled + f64 reductions — parity
with the CPU reference audit expected to GEMM noise (~1e-5 rel).

Per-layer mode emits funaudit-l{L}.json (lane-shardable); --merge
combines them into the final report.json.

Run (container: /model, /capture, /basepack ro + delta dirs;
PYTHONPATH=/fd/fd/tools:/fd/fd/ref:/fd/fd/tools/rigs, EXL3_REPO=/fd):
    python3 glm52_funaudit.py --layer 40 \
        --delta dual=/deltapack --delta dlite=/dlitepack --out /out
    python3 glm52_funaudit.py --merge /out --report /out/report.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import torch
from safetensors import safe_open

from build_delta_pack import detect_codebook, sha256_file
from exl3_import import load_exl3
from glm_loader import capture_ordinal, load_expert_weights, n_experts, provenance
from sr_poc import DEV

BASEPACK = "/basepack"

CONTRACT = "fd-master-proxy-functional-audit-v1"
INTERPRETATION = (
    "gate/up scored as tr(D H D^T) over the epoch-capture input Hessian "
    "(the trellis quantizer's own objective); down_proj weight-space only; "
    "NOT end-to-end quality. dlite = trial light delta rung "
    "(quality-ladder-rung-request 2026-08-22); NVFP4 anchor rows join from "
    "the reference audit via identical master + capture digests."
)


def dequant_stream(Q, ext, f, key: str, K: int, mcg: bool, mul1: bool):
    """Full dequant chain for one trellis stream (base `k{K}` or delta
    `dk{K}` keys) — byte-identical recipe to build_delta_pack.dequant_base;
    returns quantizer-form (in, out) f32."""
    tr = f.get_tensor(f"{key}.trellis").to(DEV)
    suh = f.get_tensor(f"{key}.suh").to(DEV)
    svh = f.get_tensor(f"{key}.svh").to(DEV)
    w = torch.empty(tr.shape[0] * 16, tr.shape[1] * 16, dtype=torch.half,
                    device=DEV)
    ext.reconstruct(w, tr, K, mcg, mul1)
    wb = Q.preapply_had_l(w.float(), Q.had_k) * suh.float().unsqueeze(1)
    wb = Q.preapply_had_r(wb, Q.had_n) * svh.float().unsqueeze(0)
    return wb


def quad(H: torch.Tensor, M: torch.Tensor) -> float:
    """tr(M^T H M) with M in quantizer form (in, out); f64 reduction.
    Equals the reference audit's tr(D H D^T) on HF-form (out, in)."""
    return float((M.double() * (H @ M).double()).sum())


def sq(M: torch.Tensor) -> float:
    return float((M.double() ** 2).sum())


def rel(num: float, den: float) -> float:
    return (num / max(den, 1e-30)) ** 0.5


def percentile(values: list[float], q: float) -> float:
    v = sorted(values)
    if not v:
        return 0.0
    idx = q * (len(v) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (idx - lo)


def audit_layer(args) -> None:
    L = args.layer
    E_all = n_experts(L)
    experts = list(range(E_all)) if args.experts == "all" \
        else [int(e) for e in args.experts.split(",")]
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    Q, ext = load_exl3()
    os.makedirs(args.out, exist_ok=True)

    base_file = f"{BASEPACK}/exl3-l{L:02d}.safetensors"
    base_sha = sha256_file(base_file)

    deltas = {}
    for spec in args.delta:
        name, path = spec.split("=", 1)
        dfile = f"{path}/exl3-delta-l{L:02d}.safetensors"
        with open(f"{path}/exl3-delta-l{L:02d}.manifest.json") as fm:
            man = json.load(fm)
        assert man["base_pack_sha256"] == base_sha, \
            f"{name}: delta is SHA-bound to a different base ({dfile})"
        deltas[name] = dict(file=os.path.basename(dfile),
                            sha256=sha256_file(dfile),
                            kd13=man["kd13"], kd2=man["kd2"],
                            codebook=man.get("delta_codebook", "mul1"),
                            _path=dfile)

    o = capture_ordinal(L)
    h_file = f"/capture/H_layer{o:02d}.pt"
    cap = torch.load(h_file, map_location="cpu", weights_only=False)
    H = cap["H"].to(DEV).float()
    candidates = ["base"] + list(deltas)

    layer_report = dict(
        moe_ordinal=o,
        base_pack=os.path.basename(base_file), base_pack_sha256=base_sha,
        base_variant=f"w13k2+w2k{args.base_w2k}",
        deltas={n: {k: v for k, v in d.items() if k != "_path"}
                for n, d in deltas.items()},
        summary={}, per_expert=[],
    )
    prov = dict(
        master_index_sha256=sha256_file(
            "/model/model.safetensors.index.json"),
        hessians={os.path.basename(h_file): dict(
            sha256=sha256_file(h_file), count=int(cap.get("count", 0)))},
        torch=torch.__version__,
        build=provenance(),
    )

    t0 = time.time()
    fun_acc = {n: [0.0, 0.0] for n in candidates}
    w_acc = {n: [0.0, 0.0] for n in candidates}
    dfs = {n: safe_open(d["_path"], framework="pt")
           for n, d in deltas.items()}
    with safe_open(base_file, framework="pt") as f:
        W0 = load_expert_weights(L, experts[0])
        mcg, mul1 = detect_codebook(Q, ext, f, W0["w1"], experts[0])
        layer_report["base_codebook"] = \
            "mcg" if mcg else ("mul1" if mul1 else "3inst")
        del W0

        for ei, E in enumerate(experts):
            Wt = load_expert_weights(L, E)
            fun_sums = {n: [0.0, 0.0] for n in candidates}
            w_sums = {n: [0.0, 0.0] for n in candidates}
            for wn in ("w1", "w3", "w2"):
                kb = 2 if wn in ("w1", "w3") else args.base_w2k
                Wb = dequant_stream(Q, ext, f, f"e{E}.{wn}.k{kb}",
                                    kb, mcg, mul1)
                w_ref = Wt[wn]
                ref_sq = sq(w_ref)
                functional = wn in ("w1", "w3")
                if functional:
                    ref_h = quad(H, w_ref)
                cands = {"base": Wb}
                for name, d in deltas.items():
                    dmul1 = d["codebook"] == "mul1"
                    dmcg = d["codebook"] == "mcg"
                    kd = d["kd13"] if functional else d["kd2"]
                    Wd = dequant_stream(Q, ext, dfs[name],
                                        f"e{E}.{wn}.dk{kd}",
                                        kd, dmcg, dmul1)
                    cands[name] = Wb + Wd
                    del Wd
                for name, cand in cands.items():
                    delta = cand - w_ref
                    diff_sq = sq(delta)
                    w_sums[name][0] += diff_sq
                    w_sums[name][1] += ref_sq
                    w_acc[name][0] += diff_sq
                    w_acc[name][1] += ref_sq
                    if functional:
                        err_h = quad(H, delta)
                        fun_sums[name][0] += err_h
                        fun_sums[name][1] += ref_h
                        fun_acc[name][0] += err_h
                        fun_acc[name][1] += ref_h
                del Wb, cands
            row = {"expert": E}
            for name in candidates:
                row[f"fun_{name}"] = rel(*fun_sums[name])
                row[f"w_{name}"] = rel(*w_sums[name])
            layer_report["per_expert"].append(row)
            del Wt
            if ei % 32 == 0:
                torch.cuda.empty_cache()
                print(f"[{ei+1}/{len(experts)}] E{E} " + " ".join(
                    f"fun_{n}={row[f'fun_{n}']:.4f}" for n in candidates)
                    + f" elapsed={time.time()-t0:.0f}s", flush=True)

    summary = {"experts": len(layer_report["per_expert"])}
    for name in candidates:
        summary[f"fun_{name}"] = rel(*fun_acc[name])
        summary[f"w_{name}"] = rel(*w_acc[name])
        vals = [r[f"fun_{name}"] for r in layer_report["per_expert"]]
        summary[f"fun_{name}_p50"] = percentile(vals, 0.50)
        summary[f"fun_{name}_p95"] = percentile(vals, 0.95)
    layer_report["summary"] = summary

    out = f"{args.out}/funaudit-l{L:02d}.json"
    with open(out, "w") as fo:
        json.dump(dict(contract=CONTRACT, proxy_only=True,
                       interpretation=INTERPRETATION, provenance=prov,
                       layers={str(L): layer_report}),
                  fo, indent=1, sort_keys=True)
        fo.write("\n")
    print(f"DONE layer {L}: {len(layer_report['per_expert'])} experts, "
          f"{time.time()-t0:.0f}s "
          f"fun_base={summary['fun_base']:.4f} " + " ".join(
              f"fun_{n}={summary[f'fun_{n}']:.4f}" for n in deltas)
          + f" -> {out}", flush=True)


def merge(args) -> None:
    files = sorted(glob.glob(f"{args.merge}/funaudit-l*.json"))
    layers = {}
    hessians = {}
    header = None
    for p in files:
        with open(p) as f:
            r = json.load(f)
        layers.update(r["layers"])
        hessians.update(r["provenance"]["hessians"])
        if header is None:
            header = r
    prov = dict(header["provenance"], hessians=hessians)
    report = dict(contract=header["contract"], proxy_only=True,
                  interpretation=header["interpretation"],
                  provenance=prov, n_layers=len(layers), layers=layers)
    with open(args.report, "w") as fo:
        json.dump(report, fo, indent=1, sort_keys=True)
        fo.write("\n")
    print(f"merged {len(layers)} layers -> {args.report}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int)
    ap.add_argument("--base-w2k", type=int, default=1)
    ap.add_argument("--delta", action="append", default=[],
                    help="name=/mounted/delta/dir (repeatable)")
    ap.add_argument("--experts", type=str, default="all")
    ap.add_argument("--out", type=str, default="/out")
    ap.add_argument("--merge", type=str,
                    help="dir with funaudit-l*.json to merge")
    ap.add_argument("--report", type=str, default="report.json")
    args = ap.parse_args()
    if args.merge:
        merge(args)
    else:
        assert args.layer is not None, "--layer or --merge required"
        audit_layer(args)


if __name__ == "__main__":
    main()
