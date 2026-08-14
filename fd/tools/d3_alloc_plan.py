"""[R] 2026-08-03: D3 allocator v1 — the budget planner from
dutchman/docs/d3-allocator-spec.md v1.2, with the OPERATING MODE as a
first-class axis (user correction: gate+pool is not the only mode).

Emits a versioned `alloc-plan.json` consumed by the pack builders
(they embed `alloc_plan_sha` in manifests) and by the serving side
(pin/off-pack lists). Decisions per (layer x expert) follow the spec:
rung/construction/residency/guardrail; hash layers (0..2 on
DS4-Flash-0731) are exempt from heat logic (quasi-uniform routing).

Modes
  fleet   gate+Δ-pool production: pack law stays (base (2,2,1) +
          Δ(2,2,3) indep — serve verdict 08-03); planner decides the
          POOL PIN list (top reap_sum under --pin-gb), the DIET
          (off-pack tail under --diet-frac / --diet-miss-mass, NVMe
          fallback) and the super-expert guardrail.
  static  fixed budget, no pool: DIRECT mixed-rung per expert (no
          base+Δ — the 2-pass penalty buys nothing without paging);
          greedy marginal quality-per-byte upgrades under --budget-gb.
  stream  VRAM < base (mode 5): pin-set under --vram-gb − --reserve-gb
          (fleet artifacts resident: base+Δ), the rest STREAMED at
          --stream-k; two-currency report (GiB resident + GB/s PCIe),
          prefetch stall estimate from the measured lookahead recalls.

Quality model: measured 0731 alloc-grid block rel-RMS geomeans
(L5/L21/L38 x E{0,37,128}, results/alloc_grid_0731_L*.json); K3 is
interpolated from the old-DS4 L21 curve (x1.226 family factor) and
flagged. It is a RANKING device, not an absolute predictor.

Run (host or container; CPU-only):
    python3 d3_alloc_plan.py --mode fleet  --pin-gb 23
    python3 d3_alloc_plan.py --mode static --budget-gb 40
    python3 d3_alloc_plan.py --mode stream --vram-gb 32 --reserve-gb 10 \
        --pcie-gbps 50 --target-tok-s 20
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os

# ── measured curves (block rel-RMS; geomean 9 cells 0731) ──────────
CURVES = {
    "direct-k4": 0.0648, "b221_d223": 0.0748, "b222_d222": 0.0753,
    "direct-k2": 0.2538, "b222": 0.2538, "b221": 0.4033,
    "direct-k3": 0.1285,   # INTERPOLATED: old-DS4 L21 0.1048 x 1.226
}
CURVE_SRC = ("alloc_grid_0731_L{5,21,38}.json geomean; direct-k3 "
             "interpolated from sr_poc_L21 (flagged)")
LOOKAHEAD_MEAN = {6: 0.679, 12: 0.8375, 24: 0.9183, 48: 0.963}

# static-mode candidates: (tag, avg bpw, quality) — bytes from geometry
STATIC_LADDER = [("b221", 5 / 3, CURVES["b221"]),
                 ("direct-k2", 2.0, CURVES["direct-k2"]),
                 ("direct-k3", 3.0, CURVES["direct-k3"]),
                 ("direct-k4", 4.0, CURVES["direct-k4"])]


def slot_bytes(bits_w1w3w2: tuple[int, int, int], h: int, i: int) -> int:
    """pack-v3 slot: trellis bits + fp16 suh/svh sidecars per tensor."""
    return h * i * sum(bits_w1w3w2) // 8 + 3 * (h + i) * 2


def load_reap(reap_dir: str, layers: int, hash_layers: int):
    """-> {layer: {"freq": [...], "reap_sum": [...], "reap_mean": [...]}}
    (heat layers only) + sha over the input files."""
    heat, sha = {}, hashlib.sha256()
    for path in sorted(glob.glob(f"{reap_dir}/reap_score_L*.json")):
        with open(path, "rb") as f:
            raw = f.read()
        sha.update(os.path.basename(path).encode() + raw)
        d = json.loads(raw)
        if hash_layers <= d["layer"] < layers:
            heat[d["layer"]] = d
    missing = [L for L in range(hash_layers, layers) if L not in heat]
    if missing:
        raise SystemExit(f"reap files missing for layers {missing}")
    return heat, sha.hexdigest()[:16]


def norm(v):
    s = sum(v)
    return [x / s for x in v]


def super_experts(heat, pct: float):
    """global top pct by reap_mean (activation-contribution proxy) ->
    {layer: set(expert)} — the guardrail set."""
    pool = [(d["reap_mean"][e], L, e) for L, d in heat.items()
            for e in range(len(d["reap_mean"]))]
    pool.sort(reverse=True)
    take = max(1, int(len(pool) * pct))
    out: dict[int, set] = {}
    for _v, L, e in pool[:take]:
        out.setdefault(L, set()).add(e)
    return out


def plan_fleet(args, heat, geom):
    h, i = geom["hidden"], geom["inter"]
    delta_slot = slot_bytes((2, 2, 3), h, i)
    sup = super_experts(heat, args.super_pct)
    # pool pins: global greedy by per-layer-normalized reap_sum
    cand = [(w, L, e) for L, d in heat.items()
            for e, w in enumerate(norm(d["reap_sum"]))]
    cand.sort(reverse=True)
    budget = int(args.pin_gb * 2**30)
    pins: dict[int, list] = {}
    used = 0
    for w, L, e in cand:
        if used + delta_slot > budget:
            break
        pins.setdefault(L, []).append(e)
        used += delta_slot
    # diet: per-layer tail by reap_sum, capped by count AND miss mass
    diet, diet_mass = {}, {}
    for L, d in heat.items():
        order = sorted(range(len(d["reap_sum"])),
                       key=lambda e: d["reap_sum"][e])
        fnorm = norm(d["freq"])
        cut, mass = [], 0.0
        for e in order:
            if len(cut) >= int(len(order) * args.diet_frac):
                break
            if mass + fnorm[e] > args.diet_miss_mass:
                break
            if e in sup.get(L, ()) or e in pins.get(L, []):
                continue
            cut.append(e)
            mass += fnorm[e]
        diet[L], diet_mass[L] = sorted(cut), mass
    layers = {str(L): dict(
        construction="indep", base=[2, 2, 1], delta=[2, 2, 3],
        pins=sorted(pins.get(L, [])), off_pack=diet[L],
        super=sorted(sup.get(L, ()))) for L in heat}
    n_off = sum(len(v) for v in diet.values())
    return layers, dict(
        pack_law="base(2,2,1)+delta(2,2,3) indep (serve verdict 08-03)",
        pinned_slots=sum(len(v) for v in pins.values()),
        pinned_gib=round(used / 2**30, 2),
        off_pack_experts=n_off,
        off_pack_gib=round(n_off * (slot_bytes((2, 2, 1), h, i)
                                    + delta_slot) / 2**30, 2),
        max_layer_miss_mass=round(max(diet_mass.values()), 5),
        hash_layers="in-pack uniform, no diet/pins")


def plan_static(args, heat, geom, hash_layers):
    h, i = geom["hidden"], geom["inter"]
    ladder = [(tag, int(h * i * bpw * 3 / 8) + 3 * (h + i) * 2, q)
              for tag, bpw, q in STATIC_LADDER]
    sup = super_experts(heat, args.super_pct)
    # weights: per-layer-normalized reap_sum; hash layers uniform
    n_e = geom["experts"]
    w = {L: norm(d["reap_sum"]) for L, d in heat.items()}
    for L in range(hash_layers):
        w[L] = [1.0 / n_e] * n_e
    level = {L: [0] * n_e for L in w}          # index into ladder
    used = sum(ladder[0][1] for _ in range(n_e)) * len(w)
    budget = int(args.budget_gb * 2**30)
    if used > budget:
        raise SystemExit(f"budget {args.budget_gb} GiB below the "
                         f"all-{ladder[0][0]} floor {used / 2**30:.1f} GiB")
    # guardrail first, then greedy marginal quality-per-byte
    for L, es in sup.items():
        for e in es:
            used += ladder[-1][1] - ladder[level[L][e]][1]
            level[L][e] = len(ladder) - 1
    heap = [(-(w[L][e] * (ladder[lv][2] - ladder[lv + 1][2])
               / (ladder[lv + 1][1] - ladder[lv][1])), L, e)
            for L in w for e, lv in enumerate(level[L])
            if lv < len(ladder) - 1]
    import heapq
    heapq.heapify(heap)
    while heap:
        _gain, L, e = heapq.heappop(heap)
        lv = level[L][e]
        if lv >= len(ladder) - 1:
            continue
        cost = ladder[lv + 1][1] - ladder[lv][1]
        if used + cost > budget:
            continue
        used += cost
        level[L][e] = lv + 1
        if lv + 1 < len(ladder) - 1:
            g = (w[L][e] * (ladder[lv + 1][2] - ladder[lv + 2][2])
                 / (ladder[lv + 2][1] - ladder[lv + 1][1]))
            heapq.heappush(heap, (-g, L, e))
    q_index = (sum(w[L][e] * ladder[level[L][e]][2]
                   for L in w for e in range(n_e))
               / sum(sum(w[L]) for L in w))
    hist: dict[str, int] = {}
    for L in w:
        for lv in level[L]:
            hist[ladder[lv][0]] = hist.get(ladder[lv][0], 0) + 1
    layers = {str(L): dict(
        construction="direct",
        rungs=[ladder[lv][0] for lv in level[L]],
        super=sorted(sup.get(L, ()))) for L in w}
    return layers, dict(
        note="direct mixed-rung, NO base+delta (mode-2: the 2-pass "
             "penalty buys nothing without paging)",
        used_gib=round(used / 2**30, 2), rung_histogram=hist,
        weighted_quality_index=round(q_index, 4),
        anchors=dict(all_b221=CURVES["b221"], all_k2=CURVES["direct-k2"],
                     all_k4=CURVES["direct-k4"]))


def plan_stream(args, heat, geom, hash_layers):
    h, i = geom["hidden"], geom["inter"]
    n_e, topk = geom["experts"], geom["topk"]
    pin_slot = slot_bytes((2, 2, 1), h, i) + slot_bytes((2, 2, 3), h, i)
    stream_k = {1: (2, 2, 1), 2: (2, 2, 2), 3: (3, 3, 3)}[args.stream_k]
    stream_slot = slot_bytes(stream_k, h, i)
    budget = int((args.vram_gb - args.reserve_gb) * 2**30)
    cand = [(w, L, e) for L, d in heat.items()
            for e, w in enumerate(norm(d["reap_sum"]))]
    cand.sort(reverse=True)
    pins: dict[int, set] = {}
    used = 0
    for _w, L, e in cand:
        if used + pin_slot > budget:
            break
        pins.setdefault(L, set()).add(e)
        used += pin_slot
    # streamed routing-event share per layer (freq mass outside pins);
    # unpinned_share also scales the prefetch cost — predicted hot
    # experts are mostly pinned, only the unpinned tail is fetched
    stream_events, unpinned_share = {}, {}
    for L, d in heat.items():
        fnorm = norm(d["freq"])
        unpinned_share[L] = sum(fnorm[e] for e in range(n_e)
                                if e not in pins.get(L, ()))
        stream_events[L] = topk * unpinned_share[L]
    for L in range(hash_layers):      # deterministic tid2eid routing:
        stream_events[L] = topk       # upper bound; prefetch is exact
    bytes_tok = sum(ev * stream_slot for ev in stream_events.values())
    pcie = args.pcie_gbps * 1e9
    xfer_ms = bytes_tok / pcie * 1e3
    depth = args.prefetch_depth
    recall = LOOKAHEAD_MEAN.get(depth)
    heat_events = sum(ev for L, ev in stream_events.items()
                      if L >= hash_layers)
    stall_ms = (heat_events * (1 - recall)) * stream_slot / pcie * 1e3
    prefetch_bytes = sum(
        depth * unpinned_share[L] * stream_slot for L in heat) \
        + hash_layers * topk * stream_slot
    tok_time_ms = 1e3 / args.target_tok_s
    layers = {str(L): dict(
        pins=sorted(pins.get(L, ())),
        stream_k=list(stream_k),
        pinned_mass=round(sum(norm(heat[L]["reap_sum"])[e]
                              for e in pins.get(L, ())), 4)
        if L in heat else None) for L in list(heat) + list(range(hash_layers))}
    return layers, dict(
        note="mode-5: inverted residency; pins hold fleet artifacts "
             "(base+delta; joint-lambda0 build optional), the rest "
             "streams base-only",
        pin_cfg="b221+d223 resident", pinned_slots=sum(
            len(v) for v in pins.values()),
        pinned_gib=round(used / 2**30, 2),
        stream_cfg=f"base{stream_k} {stream_slot / 2**20:.2f} MiB/slot",
        streamed_bytes_per_token_mib=round(bytes_tok / 2**20, 1),
        transfer_ms_per_token=round(xfer_ms, 2),
        prefetch_depth=depth, lookahead_recall=recall,
        stall_upper_ms_per_token=round(stall_ms, 2),
        prefetch_bw_utilization=round(
            (prefetch_bytes / pcie * 1e3) / tok_time_ms, 2),
        hash_layers="streamed; tid2eid routing is exact lookahead",
        assumption=f"PCIe sustained {args.pcie_gbps} GB/s — measure "
                   "with bench_h2d.py before trusting the envelope")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("fleet", "static", "stream"),
                    required=True)
    ap.add_argument("--reap-dir",
                    default="/workspace/vllm-moet/internal/exl3-sr-poc/results")
    ap.add_argument("--out", default=None)
    ap.add_argument("--hidden", type=int, default=4096)
    ap.add_argument("--inter", type=int, default=2048)
    ap.add_argument("--experts", type=int, default=256)
    ap.add_argument("--layers", type=int, default=43)
    ap.add_argument("--hash-layers", type=int, default=3)
    ap.add_argument("--topk", type=int, default=6)
    ap.add_argument("--super-pct", type=float, default=0.005)
    # fleet
    ap.add_argument("--pin-gb", type=float, default=23.0)
    ap.add_argument("--diet-frac", type=float, default=0.15)
    ap.add_argument("--diet-miss-mass", type=float, default=0.005)
    # static
    ap.add_argument("--budget-gb", type=float, default=40.0)
    # stream
    ap.add_argument("--vram-gb", type=float, default=32.0)
    ap.add_argument("--reserve-gb", type=float, default=10.0)
    ap.add_argument("--pcie-gbps", type=float, default=50.0)
    ap.add_argument("--stream-k", type=int, default=2, choices=(1, 2, 3))
    ap.add_argument("--prefetch-depth", type=int, default=24,
                    choices=sorted(LOOKAHEAD_MEAN))
    ap.add_argument("--target-tok-s", type=float, default=20.0)
    args = ap.parse_args()

    geom = dict(hidden=args.hidden, inter=args.inter,
                experts=args.experts, topk=args.topk)
    heat, reap_sha = load_reap(args.reap_dir, args.layers,
                               args.hash_layers)
    fn = {"fleet": plan_fleet, "static": plan_static,
          "stream": plan_stream}[args.mode]
    layers, summary = (fn(args, heat, geom) if args.mode == "fleet"
                       else fn(args, heat, geom, args.hash_layers))

    plan = dict(version="d3-alloc-plan/1", mode=args.mode,
                geometry=dict(**geom, layers=args.layers,
                              hash_layers=args.hash_layers),
                inputs=dict(reap_sha=reap_sha, curves=CURVE_SRC),
                args={k: v for k, v in vars(args).items()
                      if k not in ("out", "reap_dir")},
                summary=summary, layers=layers)
    blob = json.dumps(plan, indent=1)
    plan_sha = hashlib.sha256(blob.encode()).hexdigest()[:16]
    plan["alloc_plan_sha"] = plan_sha
    out = args.out or f"{args.reap_dir}/alloc_plan_{args.mode}.json"
    with open(out, "w") as f:
        json.dump(plan, f, indent=1)
    print(f"mode={args.mode} sha={plan_sha} -> {out}")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
