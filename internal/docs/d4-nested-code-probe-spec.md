# D4 — spec sondy zagnieżdżonego kodu (ROZSTRZYGNIĘTE 2026-08-01)

> **Werdykt (sonda [Q], runda 2 — d4_nested_probe.py + d4_joint_ldlq.py):**
> **Design B = NO-GO.** Parytet portu potwierdzony; kod złożony osiąga K4
> przy λ=0, ale zamaskowana baza (L_eff=8) ma podłogę +14% vs pełne K2
> i żaden λ nie daje punktu GO (λ=0,25 → +59% na pełnym odczycie).
> Ważniejsze odkrycie po drodze: uczciwy 2-stage na poziomie kafelka to
> tylko +2,4% vs K4 — kara +13,2% żyje w sekwencjonowaniu LDLQ, nie w
> upakowaniu. Pivot **joint-LDLQ** (jedna pętla, dwustopniowo per blok,
> rozdzielone kaskady sprzężenia, dial λ) zmierzył frontier:
> λ=0 combined **0,0555 (+4,5% vs K4)** przy bazie-solo 0,374;
> λ=1 (baza nietknięta) 0,0657 — gorzej niż indep 0,0602. Rekomendacja:
> pack-v3 zostaje formatem; opcja **packów heat-aware** (gorące eksperty
> joint-λ0, zimne indep) przechodzi do D3/alokatora. Szczegóły niżej —
> reszta dokumentu zachowana jako zapis projektu i wyników.

Cel: rozstrzygnąć, czy kod osadzony na bitshift trellisie odzyskuje karę
2-passu (+13,2% block rel-RMS sr22-indep vs direct K4), zachowując
(a) samodzielną jakość bazy, (b) fizyczny rozdział bitów na dwa packi
(baza rezydentna / Δ promowane), (c) budżet dekodu klasy quintal (+6–11%).

Kontekst i liczby: canvas `flying-dutchman-exl3-qtip-research`,
`internal/M_EXL3_SR_POC_2026-07-30.md`.

**Wynik D1 krok-0 (2026-08-01, `d1_residual_stats.py`, 27 komórek L21):
residuum passu bazowego jest GAUSSOWSKIE** (JS→Gauss 0.003–0.005 vs
uniform 0.216; kurtoza ~0; cond_ratio ~1.1; autokorelacja ~0; low-rank
r128 ≈ 19% energii). Konsekwencje: D1 (kształt kodebooka) sfalsyfikowane,
D5/sparse-Δ zabite, a kara +13,2% to **dwukrotnie płacona strata
upakowania** dwóch niezależnych kodów skończonego wymiaru — dokładnie to,
co eliminuje kod osadzony. **D4 jest główną dźwignią jakości formatu**,
a pytanie o α ma odpowiedź z danych: stała per rung (bez modulacji
wartością bazy).

## Konstrukcja kandydująca — Design B „jedno okno, bity rozplecione"

Jeden strumień logiczny K4 (4 bity/krok, V=1), fizycznie rozdzielony:

```
krok t:  b_t b_t r_t r_t          (2 bity bazy + 2 bity rafinacji)
pack bazy:   ...b_t b_t...        (2 bpw, rezydentny)
pack Δ:      ...r_t r_t...        (2 bpw, promowany)

okno stanu (L=16): W_t = interleave(bity bazy, bity rafinacji)
wartość bazowa:    v_c = f_c(W_t & MASK_BASE)     (bity rafinacji = 0)
wartość pełna:     v   = v_c + α · f_f(W_t)
```

- `f_c`, `f_f` — kody obliczane w stylu QTIP (LCG/XOR hash → ~Gauss);
  `f_f` haszuje PEŁNE okno, więc rafinacja re-losuje wartość wewnątrz
  komórki bazowej; `α` skaluje ją do rozmiaru komórki (wynik D1 krok-0:
  kształt + `cond_ratio` decydują, czy α jest stałą per rung, czy
  modulowaną wartością bazy `α(v_c)`).
- **Enkoder = jeden standardowy Viterbi K4** (stan 2^16, 16 krawędzi/krok
  — dzisiejsze bufory `temp_costs/temp_edges` pasują bez zmian), z kosztem
  dwupoziomowym: `cost = λ·(s − v_c)² + (1−λ)·(s − v)²`. λ chroni
  samodzielną bazę (defense!); λ=0 odtwarza czysty K4, λ=1 czysty K2.
  Brak produktu stanów — to była pułapka wariantu „dwa niezależne okna"
  (stan 2^16×2^8 zabija enkoder); tu unikamy jej konstrukcyjnie.
- Tail-biting: maska działa per krok, więc własność tail-bitingu bazy
  dziedziczy się z pełnego strumienia (do potwierdzenia w sondzie).
- Dekod bazy: LDG tylko z packu bazy + rozplot bitów do okna (co drugi
  slot) + hash `f_c`. Dekod pełny: LDG z obu packów + złożenie okna
  (funnel-shift/BFI/PRMT) + dwa hasze + HFMA2.

## Sonda R-D (konwersja; torch, bez dotykania ext)

1. `f_c`/`f_f` wektorowo w torch (LCG jak 1MAD/3INST; stałe do przemiału
   po D1 — być może wariant o płaskim kształcie dla `f_f`).
2. Viterbi K4 z λ-kosztem na L21, E{0,37,128}, w1/w3/w2 (struktura pętli
   i metryki — reuse sr_poc; realne H i x).
3. Krzywa λ ∈ {0, 0.25, 0.5, 0.75, 1}: (a) baza-solo vs direct K2,
   (b) pełny vs direct K4, (c) oba vs sr22-indep (obecny format).
4. **Kryterium GO**: istnieje λ z bazą ≤ +3% vs K2 ORAZ pełnym ≤ +3% vs
   K4 (dziś: +13,2%). Kryterium NO-GO: żaden λ nie schodzi poniżej +8%
   przy akceptowalnej bazie.

## Sonda budżetu dekodu (cubit, równoległa — właściciel: user/quintal)

Sekwencja pełnego dekodu na kwadrat QMMA do mikro-sondy stylem
`gen/gen_moe_w4q_probe.py`:

```
LDG.64 okno_b (pack bazy)   LDG.64 okno_r (pack Δ)       [2 odczyty vs 1]
BFI/PRMT ×2-3               złożenie przeplotu okna       [do wyceny]
IMAD (LCG f_c) + LOP3       hash bazy
IMAD (LCG f_f) + LOP3       hash pełny
HFMA2                       v = v_c + α·f_f
```

Cel: ≤ +15% kosztu kernela vs pojedynczy dekod (precedens quintal:
+6–11% za funnel-extract + magic-/5 + PRMT). Pytania do recenzji:

1. Rozplot/przeplot okna: ile realnie instrukcji na krok przy V=1?
   (alternatywa: przeplot BAJTOWY zamiast bitowego — okno składane PRMT-em
   w jednym ruchu, kosztem grubszej granulacji maski `f_c`).
2. V=1 (jakość, więcej kroków) vs V=2 (mniej kroków, 32-bit okno)?
3. α: stała per rung / bajt per kafelek 16×16 w sidecarze / funkcja v_c?
4. Czy dekod bazy z rozplotem zmieści się w budżecie ISSUE dzisiejszego
   K2-mgemm (baza ma być NIE wolniejsza niż dziś — to ścieżka gorąca)?

## Co jawnie poza zakresem sondy

Pakowanie produkcyjne, mgemm produkcyjny (D2 niesie fuzję niezależnie),
zmiany w exllamav3_ext (tor ekosystemowy — osobna decyzja po wyniku),
QAT (D6).
