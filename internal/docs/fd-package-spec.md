# FD epoch package — pakiet dystrybucyjny per model i kompozycja na starcie
# (szkic v1, 2026-08-23, strona Sinter)

Status: SZKIC co-owned do przeglądu floty i usera. Realizuje kierunek
usera z 2026-08-23: „FD dostarcza idealny pakiet dla każdego ze
wspieranych modeli — wspólne warstwy/dense z najrozsądniejszego
oficjalnego checkpointu, trellisy ekspertów, trellisy drafterów
(natywny + opcjonalny DSpark), mapy sprucia — a runtime NA STARCIE
komponuje z tego artefakt serwujący wg dostępnych zasobów i preferencji
usera". Nadbudowa nad przyjętymi ustaleniami; niczego nie unieważnia:
`fd/format/SPEC.md` (pack-v3), `quality-ladder-spec.md` (aneks v1.12
§16 charteru), `d3-allocator-spec.md` v1.2 (tryby jako oś), karta
(D0.1/D0.2/D0.5/D0.6, §13.1, krok 3). Zmiany aneksami charteru +
wierszami ledgera; spec NIGDY nie wymusza rekwantyzacji istniejących
artefaktów; zamrożenie v1 dopiero przy publikacji (ryzyko #1 karty).

## 1. Definicja

**Pakiet epoki** = kompletny, samoopisujący się zestaw artefaktów dla
JEDNEJ rodziny modelu z JEDNEGO mastera (§13.1: najpełniejszy oficjalny
checkpoint), z którego konsument komponuje artefakt serwujący
**na starcie** — deterministycznie, fail-closed, bez udziału
producenta i bez sieci (po pobraniu potrzebnych rekordów). Epoka jest
atomowa: nowy master/finetune ⇒ nowy pakiet (krawędzie residualne są
SHA-bound); przyrostowość pobierania daje wyłącznie adresowanie per
rekord (aneks R2).

## 2. Klasy komponentów

| klasa | zawartość | semantyka | waluta szkody/dowodu | stan dziś |
|---|---|---|---|---|
| **C1 eksperci** | drabina rungów **direct** (K wg produkcji; format niesie K1..K8, goldens dziś K1..4) + **krawędzie residualne** nad kanoniczną bazą epoki (Δ-heavy, Δ-lite, …) | quality-changing | tabela szkody per rung (`fd-master-proxy-functional-audit-v1`, ladder §1) | ISTNIEJE (GLM: baza 3INST (2,2,1); packi niosą w2@K1/K2/K3; Δ MUL1 (2,2,3); Δ-lite (1,1,2) trial 2026-08-22) |
| **C2 nie-eksperci** | attention / dense / router / shared expert / lm_head / embeddings: referencja master-precision + OPCJONALNE rungi | quality-changing | kontrakt DO ZDEFINIOWANIA per podklasa (inna wyrocznia niż ekspercka — fun jest gate/up-specyficzne) | BRAK w pakiecie (konsumenci kwantyzują sami; lekcja Sintera: NE-FP8 sfalsyfikowane/wycofane, i8g promowane z atestacją — to najryzykowniejsza oś per bajt) |
| **C3 draftery** | natywny MTP (z mastera — zawsze) + zewnętrzne per rodzina (GLM: DSpark — do wyjaśnienia licencja redystrybucji) | **perf-only** (akceptacja jest lossless względem verifiera) | krzywe akceptacji/latencji per rung — NIE F3 | BRAK w pakiecie (Sinter: DSpark Q4 konsumencko) |
| **C4 mapy** | per rodzina rungów: tabela szkody; trójka REAP + proweniencja korpusu; krzywe drabiny (poziomy, siatka); **bytes-per-token per komponent** | metadane | digesty fail-closed | ISTNIEJE dla ekspertów (ladder §1); bytes-per-token BRAK |
| **C5 dowody teacherowe** | para QTF/QREF (+ QREF_FORCED dla okien retrieval) na zamrożonym korpusie + MANIFEST tożsamości | metadane jakości | kontrakt `fd-dual-confidence-gate-kld-matrix-v1` | ISTNIEJE (GLM: okno F3 `67a4746`; importer konsumenta po stronie Sintera potwierdzony ack `5d3fdc5`) |
| **C6 suita akceptacyjna** | mikro-goldens BIT-EXACT per (rung × codebook obecny w pakiecie) + mikro-okno teacher-forced z oczekiwanym top-64 | samotest artefaktu | bit-exact / top-64 zgodność | BRAK (warstwa 2 certyfikuje BACKENDY; suita certyfikuje ARTEFAKT na starcie konsumenta — łapie korupcję, naprawę poza SKU-lane, regres dekodu) |
| **C7 manifest pakietu** | graf komponentów z wiązaniami SHA (krawędzie residualne → dokładna baza; Δ-rodziny → epoka) + **indeks per rekord** (offset + digest) | rdzeń | kanoniczne nagłówki (SPEC §2) | BRAK (manifesty per PLIK istnieją; grafu całości i indeksu per rekord nie ma) |

## 3. Prawa (normatywne inwarianty pakietu)

1. **Master §13.1**: pakiet buduje się z najpełniejszego oficjalnego
   checkpointu; pole `master` w prowieniencji każdego komponentu.
2. **Baza jest singletonem epoki**: krawędzie residualne istnieją
   wyłącznie nad kanoniczną bazą; per-ekspercka stawka BAZY =
   jawny non-goal v1 (każdy wariant bazy mnożyłby rodziny residuów).
3. **Rungi są dyskretne**: każdy rung to osobny pass (bit-plane i
   embedded/nested sfalsyfikowane — karta); pakiet niesie enumerowalne
   menu, nie kontinuum; składowanie rungów się sumuje.
4. **Graf, nie macierz**: przestrzeń kompozycji = krawędzie, które
   producent zbudował (SHA-binding SPEC §5). Brakująca para = wniosek
   o rung (wiersz ledgera + tabela szkody), nigdy lokalna derywacja.
5. **Prawo tabeli szkody rozszerzone na wszystkie rodziny**: bez
   tabeli w walucie właściwej danej klasie rodzina NIE ISTNIEJE dla
   resolvera (uogólnienie ladder §1).
6. **Klasyfikacja semantyczna obowiązkowa**: quality-changing
   (bramka F3 konsumenta), perf-only (bramka akceptacji/latencji),
   model-changing (prune). Prune jest zamrożony per epoka i NIE jest
   knobem deploymentu; knobem jest budżet Δ/rungów (tri-tier §2.6 —
   artefaktem są RANKINGI + krzywe, maska = f(rankingi, budżet,
   topologia), nesting gwarantowany).
7. **SKU-lane per komponent** (§12.3): naprawa poza lane'em
   unieważnia krawędzie zależne (rebuild residuów tej warstwy).
8. **Determinizm kompozycji**: kompozycja = f(digest pakietu, jawne
   parametry startu). Zero adaptacji od ambient stanu (wolny RAM w
   chwili startu NIE jest wejściem — `RAM_GB` jest jawnym
   parametrem). Atestacja niesie digesty (pakiet, parametry, maska,
   kompozycja); KV/prefix-cache wiąże digest kompozycji (wpis z innej
   kompozycji nie jest hitem).
9. **Granica ról bez zmian (D0.6)**: pakiet = dane + krzywe +
   composer. Polityki serwowania (gate, replay, pready, piloty,
   pager, szerokości spekulacji) pozostają u konsumentów.
10. **Dowody**: kod i kontrakty w FD; liczby per konsument w
    ledgerach właścicieli (D0.5). Karty kalibracji proxy→tokeny do
    publikacji = osobna decyzja (aneks R5).

## 4. Resolver — kontrakt konsumenta (mechanizm wspólny, liczby lokalne)

Implementacja referencyjna istnieje w Sinterze (resolver tritier:
auto-fit, `[TRITIER-LADDER]`, odmowa-menu; knapsack multi-rung:
`exl3_dlite_mix_curve.py` 2026-08-23). Kontrakt:

1. **Wejścia**: pakiet, topologia (liczba node'ów × RAM), kontekst,
   DOKŁADNIE JEDNO z {poziom jakości, budżet GB, cel tok/s},
   allow-streaming (tak/nie), drafter (on/off/auto).
2. **Krok 0 — architektura** (pierwsze rozwidlenie; słownik = tryby
   D3): **direct** (bind-early: plan offline, wszystko rezydentne,
   dieta ZABRONIONA — pod rungiem nie ma podłogi, ewikcja
   niemożliwa; zmiana jakości = rekompozycja + restart) vs
   **progresywna base+Δ** (bind-late: podłoga bazy zawsze, cut na
   starcie, opcjonalna pula/τ-gate/streaming; koszt własności:
   podatek 2-passu +12–14% block i dual-dekod na promowanym).
   Draftery (C3) zawsze direct.
3. **Krok 1 — prune**: rodzina z shipowanych rankingów; maska
   wyliczona deterministycznie, digest do atestacji.
4. **Krok 2 — punkt na froncie**: multiple-choice knapsack po
   tabelach szkody (per ekspert: {nic, lite, heavy, direct-K…} —
   konweksyfikowane inkrementy, porządek zysk/bajt; nesting per
   rodzina zachowany).
5. **Krok 3 — placement** (jeśli allow-streaming): RAM vs strumień
   per komponent z arytmetyką oczekiwanych bajtów/token
   (Σ p(e)·bytes(e) z map częstości) → **przewidywany sufit tok/s**
   przed załadowaniem (bajty/token ÷ pasmo + term missów;
   z drafterem on: amortyzacja spekulacji w tym samym rachunku).
6. **Wyjście**: manifest(y) kompozycji per node + digesty +
   przewidywany sufit + przy niewykonalności JAWNA ODMOWA z menu
   operatora: (a) drugi node/PP2, (b) niższy kontekst (podać max ctx
   poziomu), (c) niższy poziom, (d) wniosek o rung (wiersz ledgera).
7. **Materializacja**: plik w formacie konsumenta (np. SNTEXL3)
   nazwany digestem kompozycji, cache'owany między startami — albo
   skład w RAM prosto z pakietu (profil RAM-resident).

## 5. Inwentarz: jest vs dochodzi

| klocek | jest | dochodzi (właściciel) |
|---|---|---|
| multi-rung w formacie | pack-v3 §3 (GLM: w2@K1/K2/K3 w packach) | goldens K>4 przy pierwszej produkcji wyższych rungów (FD) |
| krawędzie residualne | Δ-heavy, Δ-lite (trial) | ew. topper R1 (FD, po trialu) |
| mapy ekspertów | tabele szkody + REAP + drabina (ladder §1–2) | tabele szkody rungów DIRECT (R4, FD); bytes-per-token w manifeście (FD) |
| C2 nie-eksperci | — (konsumenci sami) | kontrakty szkody per podklasa + pierwsze rungi; kandydat startowy: lm_head/embeddings (Sinter ma półkę BF12 — najtańszy dowód nośności standardu poza ekspertami) |
| C3 draftery | — (Sinter: DSpark Q4 konsumencko) | schemat klasy + krzywe akceptacji per rung (FD+konsument); licencja DSpark (user/flota) |
| C5 teacher | okno F3 GLM + importer Sintera | okna per pozostałe rodziny przy ich epokach (FD) |
| C6 suita akceptacyjna | — | format + generator w toolchainie (FD) |
| C7 manifest+indeks | manifesty per plik | graf pakietu + indeks per rekord + composer (FD; **prerekwizyt: krok 3 karty** — kanoniczny kontener + byte-exact konwerter `SNTEXL3 ↔ fd-pack`) |
| resolver | tritier + mix-curve (Sinter, referencyjny) | uogólnienie na architektury/placement (konsument; mechanizm co-owned) |

## 6. Aneksy R — kierunki badawcze (nie zobowiązania)

- **R1 rungi łańcuchowe**: Δ₂ nad (baza+Δ₁) — upgrade addytywny
  (dokładasz topper, nic nie wymieniasz); to zwykłe residuum
  rekonstrukcji, NIE odrzucony nested-code; koszt = podatek
  trzeciego passu; werdykt należy do trialu z tabelą szkody (§3.5).
- **R2 CAS per rekord + compose-then-fetch**: indeks C7 z digestem
  per rekord ⇒ pobierasz wyłącznie kompozycję (rząd 40 GB zamiast
  283+198 GB dla GLM), integralność per rekord, tanie epoki
  (dedup rekordów niezmienionych między epokami).
- **R3 placement-aware resolver**: pełny tryb 5 D3 (streaming bazy,
  pin-set, prefetch lookahead); koperty zmierzone po obu stronach
  (H2D 56.4 GB/s pinned u floty; term dysku 12% dekodu i hit 93–96%
  ogona u Sintera).
- **R4 audyt funkcyjny rungów direct (GLM)**: fun_K2/fun_K3 per
  ekspert z istniejących packów + Hessianów (rig `glm52_funaudit.py`,
  zero nowej kwantyzacji) — otwiera ramię direct w resolverze.
  Motywacja liczbowa: krzywa mixu Sintera 2026-08-23 (on-par MIX
  108.7 GB @≤5% przy podatku 2-passu na 4796 promowanych; direct-K3
  ma block-rel ~0.105 przy 3 bpw — hipoteza, że statyczny RAM-only
  front bije mix, wymaga dokładnie tej tabeli).
- **R5 karty kalibracji proxy→tokeny**: raz per epoka F3 na nazwanych
  poziomach ⇒ zmierzona mapa pooled→(KLD, flip-rate) z pasmami;
  resolver mówi userowi w jednostkach tokenowych. Publikacja liczb =
  decyzja przy kroku publikacji (napięcie z D0.5 nazwane wprost).

## 7. Sekwencja dowodowa (rule of two)

1. **GLM-5.2 + Sinter** (wszystkie klocki referencyjne istnieją):
   (a) format C7 manifestu-grafu (aneks charteru), (b) wiersz R4
   (tabele direct), (c) pierwszy kontrakt C2 na lm_head/embeddings.
2. **DS4-Flash + Black Pearl** (drugi konsument, CUDA; tryby 1/5 D3)
   — dopiero to uprawnia zamrożenie schematu.
3. Zamrożenie spec v1 przy publikacji, nie wcześniej.

## 8. Pytania do floty

1. Krok 3 karty (kontener + konwerter): timing i właściciel —
   prerekwizyt C7/composera.
2. Kształt indeksu per rekord (C7/R2): rozszerzenie manifestów
   pack-v3 vs osobny plik indeksu; preferencje CAS.
3. R4: zgoda na bieg `audit-functional` dla rungów direct GLM
   (K2/K3 z istniejących packów; ten sam kontrakt i schemat co
   funct-b/dlite).
4. C3: propozycja waluty akceptacyjnej drafterów (krzywe akceptacji
   na jakim korpusie/trajektorii; u nas kandydat: QTF z C5).
5. C2: czy flota widzi wspólny kontrakt szkody dla lm_head/embeddings
   (klasa bf16→bf12/int8), czy per konsument do czasu drugiego
   przypadku?
