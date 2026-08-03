# D3 — spec alokatora budżetowego packów (szkic v1.2, 2026-08-03)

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

## Tryb pracy jako oś alokatora (v1.2, [R] 2026-08-03)

Korekta usera: gate+Δ-pool NIE jest jedynym trybem pracy — werdykt
serve-side 08-03 (joint neutralny) dotyczy wyłącznie tego trybu.
Planner dostaje **tryb jako wejście**, bo tryb zmienia funkcję celu:

| tryb | rezydencja | właściwy format | reguły specjalne |
|---|---|---|---|
| 1. flota gate+Δ-pool (produkcja) | baza + Δ dosuwana (need) | baza indep + ΔK w puli | dieta dozwolona (fallback NVMe); joint NIE (neutralny, droższy build) |
| 2. statyczny budżet bez puli (konsumencki VRAM, brak host-RAM/NVMe, deploy bez Δ-poola) | wszystko co w packu | **direct mixed-rung per heat** (K4/K3/K2/K1.67) — bez base+Δ: unika kary 2-passu (+12–14%, 3 rodziny wag) i kosztu dual-GEMM | dieta ZABRONIONA (brak fallbacku); guardraile ostrzejsze; heat-aware rungi = jedyna dźwignia jakości |
| 3. dystrybucja/ekosystem exl3, budżety elastyczne | baza zawsze; Δ-sidecary wedle VRAM konsumenta | pack-v3: baza + Δ SHA-bound; **joint-λ0 dla hot-setu** (+9–11%/ekspert przy Δ typowo rezydentnej), indep dla zimnych (obrona bazy-solo) | jedyny tryb z produkcyjnym sensem jointa; wymaga toru D2-ext u konsumenta (fuzja dwuplanowego dekodu) |
| 4. cold-start floty | okno zimnej puli | jak tryb 1 | pokryty warm-start seedem ([Q] 08-03, 89.9% WARM) — joint zbędny |
| 5. **VRAM < baza: streaming ekspertów** (frontier MoE na 1 karcie konsumenckiej; klasa FloE/HOBBIT) | odwrócona: pin-set + bufor strumienia; BAZA stronicowana | pin-set: joint-λ0 + Δ rezydentna (jak tryb 3); strumień: baza-only na niskim K (defense 90.5%); Δ dociągana przy headroomie pasma | budżet DWUWALUTOWY (GB rezydencji + GB/s PCIe); decyzje: pin-set, K-strumienia per zimny ekspert (K1.67 ≈ 2.4× mniej bajtów/fetch niż K4), głębokość prefetchu; **prefetch lookahead = mechanizm krytyczny** (step-0: recall@24 0.918); gate-replay w formie fetch-Δ→replay (latencja fetchu w pętli fire'a) |

Konsekwencje: (a) odbudowa heat-packów na 0731 jest przypięta do
trybów 2/3/5 (produkt statyczny/ekosystemowy/streamingowy), nie do
produkcji floty; kasacja DEPRECATED packów wg oryginalnego kryterium.
(b) Zmierzony koszt własności progresywnej: base+Δ vs direct przy
tych samych bitach = +12–14% block (DS4/Moonlight/Qwen3.6) — w trybie
2 to czysta strata, w trybach 1/3/5 kupuje
promowalność/elastyczność/adaptację pasma. (c) Wyjście plannera
niesie pole `mode`; buildery wybierają direct vs base+Δ per tryb,
nie per przyzwyczajenie.

Koperta trybu 5 (DS4-0731, baza 109 GB ≈ 9.7 MiB/ekspert, 43L×top-8):
bez cache ~3.3 GB/token → sufit ~17 tok/s na PCIe5 x16 (~55–60 GB/s
efektywnie) — nierealne bez ciepła; pin-set 16–20 GB (reszta 32 GB
5090 po atencji+KV) przy koncentracji hot-96 ≈ 83.5% masy (L21) tnie
strumień do ~0.5–1 GB/token → kilkanaście ms/token do ukrycia
prefetchem; realistycznie O(20–40) tok/s. Klocki istnieją: sloty
2.1×/GiB vs FP4, heat/reap → pin-set, lookahead 0.918, Δ-pool jako
gotowy pager (slot-take/H2D/MRU) do odwrócenia na bazę. Do zbudowania
(strona BP): pager bazy, wątek prefetchu (sized „worth a session");
caveat C>1: batch mnoży bajty strumienia (unia ekspertów batcha) —
i tak dispatch-bound dziś.

**H2D ZMIERZONE ([R] 08-03, `bench_h2d.py`, results/bench_h2d_*.json):**
5090: pinned **56.4–56.5 GB/s sustained na slot-size (6–7 MiB)**, bez
degradacji pod pełnym GEMM-em (kara compute tylko ~3%; copy engine
niezależny); pageable na slot-size 48 GB/s (−15% — pager MUSI używać
pinned pool). PRO6000 identycznie (56–57 GB/s; kara GEMM ~6%).
Wniosek do koperty: 673 MiB/token → **12.5 ms/token** transferu;
prefetch@24 przy 20 tok/s = 0.88 budżetu PCIe (plan
`alloc_plan_stream.json` re-emitowany z 56.4).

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
