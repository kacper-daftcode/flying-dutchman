# D3 — spec alokatora budżetowego packów (szkic v1.1, 2026-08-02)

Cel: zastąpić ręczne mixy (W2K 1.67/2.35, uniform hot-sety) jednym
offline'owym plannerem, który pod budżet GB rozdziela **cztery decyzje**
per (warstwa × ekspert × projekcja) i emituje manifesty konsumowane przez
buildery (`build_delta_pack.py`, `d3_heataware_pack.py`) oraz plan
rezydencji dla servingu.

## Wejścia (wszystkie już istnieją albo mają gotowy generator)

| wejście | źródło | status |
|---|---|---|
| `freq[L][E]` — masa routingu | `reap_score.py` (realny router: sqrt(softplus)+bias; hash-warstwy: histogram `tid2eid[tokeny korpusu]` — bez modelu) | scorer gotowy |
| `reap_sum[L][E]` — wkład (gate×‖f‖) | `reap_score.py`; do alokacji JAKOŚCI (paper REAP: częstość zawala ogon) | scorer gotowy |
| `reap_mean[L][E]` + norma aktywacji | j.w.; guardrail super-ekspertów (top 0,5 pct) | scorer gotowy |
| wrażliwość projekcji | w2-heavy: FloE + nasz sweep (w2 ≈ 2× wrażliwsze) | zmierzone |
| krzywe rungów | sr_poc: K1 0.417 / K2 0.207 / K3 0.105 / K4 0.053 (block) | zmierzone |
| zysk konstrukcji joint | +9…11%/ekspert przy delcie rezydentnej; koszt: baza-solo ~0.38 | zmierzone (L21) |
| heat online | KPI serwera (pool-heat) — korekta driftu vs korpus | istnieje |

## Decyzje i ich reguły

1. **Rung K bazy** per (L, E, proj): budżet → w2 dostaje wyższy rung przed
   w13 (w2-heavy); eksperci wg reap_sum malejąco. Punkt startowy dla 0731:
   prawo re-zweryfikowane przez [P] — baza **(2,2,1)**, delta **(2,2,3)**
   (w1,w3,w2); builder heat-packów przyjmuje to per projekcję
   (`--alloc-base/--alloc-delta`, manifest niesie `alloc_base/alloc_delta`).
   *Werdykt reap 08-01 (40 warstw): overlap top-96 freq↔reap_sum 83–95%;
   unia dodaje 5–12 E/warstwę o masie 1.0–2.5% (~0.1–0.2% ważonej jakości)
   → reap_sum służy jako KRYTERIUM RANKINGU, bez osobnego fix-setu.*
2. **Konstrukcja** per (L, E): `joint-λ0` ⟺ ekspert w zbiorze
   pin-rezydentnym (delta zawsze w puli); inaczej `indep`. Zbiór
   pin-rezydentny ≤ pojemność puli − margines dynamiczny.
   *WERDYKT SERVE-SIDE 08-03 (parowane A/B, komórka certowa 0731):
   overlay joint-λ0 jest jakościowo NEUTRALNY przy gate+Δ-pool(need) —
   GSM8K-200 192/200==baseline @23G, 191 vs 192 @6G/873 slotów, GPQA-40
   31 vs 32 (wszystkie p=1). Gate+pula pokrywają gorące ścieżki zanim
   joint-baza ma co poprawiać. Konstrukcja joint zostaje w spec TYLKO
   dla reżimów bez puli (brak host-RAM/NVMe, cold-start, architektura
   bez Δ-pool) — dla konfiguracji produkcyjnych alokator ma wybierać
   `indep` (tańszy build). Pełny werdykt:
   exl3-heat-pack-ds4/VERDICT-2026-08-03.md.*
3. **Rezydencja packa** („dieta"): dolne ~10–25% wg reap_sum poza packiem
   (fallback NVMe); ryzyko = latencja, nie jakość. Prób: masa trafień w
   wycięty ogon musi być ≤ ułamka % (mierzalna online).
4. **Guardrail super-ekspertów**: top 0,5 pct normy aktywacji → zawsze
   najwyższy dostępny tier (nie podlega diecie ani degradacji rungu).

Przypadki specjalne: **hash-warstwy** (L < num_hash_layers; DS4-Flash: 3)
— routing po `tid2eid[token_id]`, rozkład quasi-jednostajny: bez heat-aware
i bez diety (chyba że histogram tokenów pokaże skos); uniform rung.

## Wyjścia

- `alloc-plan.json`: per warstwa — rungi, hot-set (konstrukcja joint),
  lista off-pack, lista pinów, super-eksperci; wersjonowane, z SHA wejść.
- Manifesty builderów odziedziczą plan (pole `alloc_plan_sha`).
- Plan rezydencji dla servingu: pin-list per warstwa (zarządca puli),
  off-pack fallback map.

## Drabina walidacji

1. Offline: block rel-RMS ważony tokenami per warstwa (jak trial L21).
2. Boot + parity (`test_moe_w2_exl3_delta.py` + overlay smoke).
3. A/B na żywym serwie wg protokołu P6 (parowane GSM8K/GPQA vs kotwice),
   z KPI: fire-rate bramki, miss-mass diety, udział replayów.

## Otwarte (świadomie)

- Elastyczność między budżetem puli a dietą (wspólna waluta GB — jedna
  krzywa Pareto zamiast dwóch osobnych gałek).
- Aktualizacja planu przy driftach workloadu (re-plan z KPI heat vs koszt
  przebudowy packa — packi per warstwa są wznawialne, więc re-plan może
  być przyrostowy).
- 0731: plan liczony od zera na nowych capture'ach — **capture-0731 jest**
  (130 plików, [P], `exl3-ab/capture-0731/`); config zweryfikowany:
  `expert_dtype=fp4` (dequant bez zmian), hash=3, sqrtsoftplus. Czeka na
  packi bazowe 0731 ([P]/[I]); rekonstrukcja źródła capture'a do forka
  nadal otwarta (TODO [P]).
