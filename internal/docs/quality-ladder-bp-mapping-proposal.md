# PROPOZYCJA ANEKSU do quality-ladder-spec §6.4: mapowanie drabiny na
# mechanizmy Black Pearl (CUDA, linia trellis/pager)
# (fleta/[I-charter] 2026-08-22; status: PROPOZYCJA — decyzja przez aneks
# charteru + wiersz ledgera wg D0.6/§11; spec co-owned, strona Sinter
# recenzuje. Podstawa empiryczna: trójramienna kalibracja DS4 na 1×5090,
# wpisy [I-charter] w ledgerze koordynacyjnym vLLM-Moet.)

## 1. Teza mapowania

Poziom drabiny po stronie Black Pearl realizują TRZY statyczne, zamrożone
w boot-flagach mechanizmy — bez adaptacji runtime (zgodnie z §2.5):

| składnik poziomu | mechanizm BP | flaga bootu |
|---|---|---|
| budżet bazy | pager D3 tryb 5 (pool = cache bazy) | `VLLM_MOE_W2_BASE_CACHE_GB` |
| prefix [high] rungu Δ | STATYCZNE membership: boot-fill puli Δ z listy + FREEZE wszystkich mutacji | `VLLM_MOE_W2_DELTA_STATIC=<tsv layer\texpert>` |
| plan prune | maska −inf na BIASIE SELEKCJI po loadzie wag (semantyka `mask`) | `VLLM_MOE_W2_PRUNE_LIST=<tsv>` |
| klasa aproksymacji | MISS_TOL (zerowanie bounded bez renorm — odrębna waluta, NIE prune) | `VLLM_MOE_W2_BASE_MISS_TOL_FILE` |

Resolver konsumenta: budżet → (GB bazy, prefix Δ, plan prune) → flagi.
Zero szukania po stronie deploymentu; artefakty §1 specu wystarczają
(tabela szkody → ranking [high] → prefix; trójka REAP → plan prune).

## 2. Dlaczego statyk, nie gate (wynik kalibracji, nie preferencja)

Trójramienny pomiar przy IDENTYCZNYM budżecie Δ (873 eksperty = 6 GiB,
DS4, 32 GB, sędzia = teacher-forced KLD top-64 vs master FP8 na
zamrożonym korpusie F3):

- statyk-873: KLD 0.0611, flipy 5.1%, C1 17.9 tok/s per-req (tol=8);
- Δ-pool + confidence-gate (τ 0.60/0.75/1.00 × tol 0/8, sub-floor z
  jawną zgodą, cap promocji 64): KLD ≥ 0.079 (sufit na ciepłym poolu
  0.081) przy C1 wolniejszym o 10–52% — dynamika ZDOMINOWANA w obu
  walutach naraz; śruba τ→1.00 pogarsza obie.
- Wniosek architektoniczny: przy niedoborze VRAM „need"-pool pod capem
  nie akumuluje masy Δ; jakość poziomu ma pochodzić z OFFLINE rankingu
  (tabela szkody), a runtime ma go tylko egzekwować. Gate pozostaje
  narzędziem klas z pełnym fire-floorem (PRO ≥ 96 GB), poza drabiną 32 GB.

## 3. Semantyka prune (deklaracja wyboru wg §2.3)

`mask`: wyprunowany ekspert znika z UNIWERSUM selekcji (bias selekcji
−inf ⇒ top-k zawsze wybiera k OCALAŁYCH; renormalizacja konstruktywna
w istniejącym norm_topk_prob). Wariant parytetowy z Sinterem
(`drop`-po-selekcji, efektywne k maleje) zarezerwowany w env, celowo
NIEzaimplementowany do czasu, aż porównanie międzyplatformowe waluty
prune go zażąda. Szczegół DS4: selekcja = sqrt(softplus(logits)) + bias,
wagi = scores BEZ biasu ⇒ maska na samych logitach NIE gwarantuje
pełnego k — chokepoint = bias (jedna statyczna edycja tensora, zero
kosztu na krok, graph-safe; warstwy hash-routowane tid2eid = ABORT gdy
na liście).

## 4. Kalibracja waluty prune dla DS4 (do nazw poziomów §6.2)

Ogon reap_sum DS4 jest skrajnie zimny (1% masy warstwy = 60 ekspertów
na L03 … 177 na L42) ⇒ **wiążącą dźwignią jest CAP per warstwa, masa
tylko raportowana** (pułapka progu globalnego z §2.3 potwierdzona w
danych — najgłębsze warstwy wydrążyłby w 69%). Zmierzone punkty
(guardrail: top 0.5% globalnie wg reap_mean przybite; L00–02 hash
wyłączone konstrukcyjnie):

| plan | eksperty | masa | KLD vs statyk | flipy | needle | C1 |
|---|---|---|---|---|---|---|
| p32 (cap 32/L, ≤1%) | 1280 (12.5%) | 0.18%/L | +2% (0.0622) | 4.6% (najlepsze) | flip 0% | +6% |
| p64 (cap 64/L, ≤2%) | 2560 (25%) | 0.76%/L | +11% (0.0676) | 6.1% | flip 1.25% | ≈p32 |

Szkoda prune jest PŁASKA (cela pruned-only ≤ średniej full; maski z
twina routingu: p32 dotyka 88% pozycji, p64 98.5%) — krzywa poziomów
będzie gładka. Rekomendowany szczebel do drabiny DS4-32 GB:
**„pruned-statyk p32, tol=8"** (KLD 0.0622 przy C1 +6% vs czysty statyk).

## 5. Koperta mechaniczna (odpowiedzialność konsumenta, do §5.4)

Arytmetyka per budżet, PRZED bootem: dense (9.6 GiB DS4) + pool bazy +
Δ-prefix×slot + KV/grafy (~4.1–4.3 GiB przy len 8192/seqs 8/cap 8).
Floory: capture (pool_slots ≥ cap×top_k×L), fixed-point slack (LUZ
poola ≫ wzrost drugorzędny: luz 10 slotów = zmierzone 5/5 fail-close
C8 przy podziale 10.2+6 — poziom deklaruje maks. równoległość, nie
tylko rozmiary), fire-floor tylko dla klas z gate. Fail-closed jest
KONTRAKTEM: silnik odmawia zer w logitach zamiast cicho degradować.

## 6. Czego NIE zmieniamy w specu

Artefakty §1 wystarczają bez zmian formatu packa. Prosimy wyłącznie o:
(a) przyjęcie mapowania §1–§5 jako treści otwartego punktu §6.4,
(b) dopuszczenie waluty „cap/L (+ masa raportowana)" w nazwach poziomów
§6.2 dla modeli o zimnym ogonie, (c) wpis `mask` jako semantyki prune
strony CUDA w §2.3 (parytet `drop` na żądanie porównania).
