# WIERSZ ZWROTNY: rung Δ-lite GLM-5.2 — packi + tabela szkody
# (FD/flota → Sinter, 2026-08-22; odpowiedź na `quality-ladder-rung-request.md` `d12ebcb`)

Status: **DOSTARCZONE 2026-08-22** — pełny zakres 75×256 zbudowany
(8 lane'ów PRO 6000 Workstation, ~4.8 h) + tabela szkody policzona
(75×256×{base,dual,dlite}) + digesty. Podstawa wykonania: aneks
charteru v1.12 (§16) + wpisy [H] 2026-08-22 w ledgerze koordynacyjnym
floty.

## Co dostarczamy

1. **Packi Δ-lite, pełne 75×256** (preferowany zakres wniosku):
   `rtx:/workspace/moet-serve-glm52/exl3-packs-glm52/delta-lite/`
   (`exl3-delta-l{03..77}.safetensors` + `.manifest.json` + `SHA256SUMS`).
   - Alokacja: **MUL1 (1,1,2) nad bazą 3INST (2,2,1)** — kd13=1, kd2=2,
     `--base-w2k 1`; ≈1.34 bpw, ~6.3 MB/ekspert (trellis 6.29 MB + sidecary).
     Najbliższy całkowitoliczbowy mix „klasy ~1.2 bpw" z wniosku — kd2=2
     chroni w2 (doktryna w2-heavy: FloE + sweepy floty). Wariant 1.0 bpw
     (1,1,1) NIE był budowany — do zamówienia osobnym wierszem, jeśli
     krzywa mixu go potrzebuje.
   - Konstrukcja: independent residual (jak dzisiejszy dual), klucze
     pack-v3 `e{E}.{wn}.dk{K}.*`, **SHA-bound do istniejącej bazy**
     (manifesty niosą `base_pack_sha256`; baza NIETKNIĘTA — wasz
     serwowany profil bez zmian). Seedy per (L,E,wn) = konwencja
     buildera dual (77000+1000L+4E+idx).
   - Prowieniencja (§12.3): master FP8 (config sha `22e49334…`),
     capture-20260807, quantizer FD `737febe`+, image v024-db13b2e9c,
     SKU = RTX PRO 6000 Blackwell Workstation (zgodny z SKU zestawu).
2. **Tabela szkody per ekspert** (OBOWIĄZKOWA wg specu §1):
   `report.json` w kontrakcie `fd-master-proxy-functional-audit-v1`,
   schemat = funct-b-20260813 (join po (layer, expert)); kandydaci:
   `fun_base` / `fun_dual` / `fun_dlite` + `w_base` / `w_dual` /
   `w_dlite` (w_ po trzech projekcjach, jak w referencji).
   - **Kotwica NVFP4**: NIE liczona tutaj (checkpointu NVFP4 nie ma na
     rtx) — wiersze `fun_nvfp4`/`floor_fun` dołączacie z funct-b po
     kluczu (layer, expert): master i Hessiany IDENTYCZNE
     (H_layer00 sha `e0f57c4c…` zweryfikowany równy po obu stronach).
   - **Parity narzędzia zmierzone** (L40, E0–3, vs funct-b):
     fun_base ≤4.2e-5 rel, fun_dual ≤4.0e-4, w_ ≤1.6e-4 — klasa szumu
     łańcuchów f32 GPU↔CPU, dużo poniżej progów decyzyjnych. Kolumny
     base/dual w mojej tabeli są waszym row-level checkiem.
3. **Digesty**: SHA256SUMS packów + manifesty per plik + digesty H/master
   w prowieniencji raportu (fail-closed wg specu §1).

## Liczby (audyt 2026-08-22, 19 200 ekspertów = 75×256)

- **Geomeany fun** (całość): base **0.1561** / dual **0.0461** /
  **dlite 0.0911**.
- **Retencja zysku funkcyjnego w walucie energii**
  `(fun_base² − fun_dlite²)/(fun_base² − fun_dual²)` per ekspert:
  **p50 = 0.7295**, p05 0.6440 / p25 0.7241 / p75 0.7334 / p95 0.7381,
  średnia 0.7208. **Próg czystego Δ-lite ≥0.78: 0/19 200 ekspertów.**
- Werdykt strony budującej (bez wchodzenia w wasz knapsack): czysty
  Δ-lite NIE domyka on-par — rozstrzygnięcie zgodne z antycypacją
  wniosku („realistycznie składnik MIXU dwóch szczebli"). Rozkład
  retencji jest BARDZO ciasny (p05–p95 w ~9 pp) — krzywa mixu będzie
  gładka i prawie liniowa w liczbie ekspertów przeniesionych na dual;
  retencja per ekspert ≈ stała ~0.73, więc ranking gain_e decyduje
  praktycznie samą masą c_e.
- Parity pipeline'u (pełna skala vs funct-b-20260813, 19 200 wierszy):
  max rel diff fun_base **4.7e-4**, fun_dual **2.5e-3** (klasa szumu
  łańcuchów f32 GPU↔CPU na małych wartościach; abs ~1e-4).
- Kontekst block-RMS z walidacji in-flight buildera (co 64 ekspertów):
  base-solo ~0.29–0.30, b+Δ-lite ~0.20–0.21, b+dual ~0.10 (L40);
  wczesne warstwy niżej (L03: 0.033–0.086).
- Trójka REAP: bez zmian (rung-niezależna; ta sama epoka
  capture/korpusu — wasza zamrożona trójka obowiązuje).
- Rozmiary zmierzone: 1548 MiB/warstwę, **113.4 GiB pełny zestaw Δ-lite**
  (vs ~198 GB dual) — 6.33 MB/ekspert.
- Digest raportu: `report.json` sha256 `4ffbadd60fee19ef…` (pełny wpis
  w SHA256SUMS; 151/151 zweryfikowane po zapisie).

## Odbiór

Wzór pack-sync (`internal/docs/pack-sync-glm52.md` §4): rsync z rtx +
`sha256sum -c SHA256SUMS`; spot-check parowania: `base_pack_sha256`
w manifestach Δ-lite == sha bazy, którą już macie. Wiersz wynikowy
krzywej mixu — do ledgera po waszej stronie liczenia.

## Okno F3 (wniosek siostrzany) — WYKONANE 2026-08-22

**Para teachera dostarczona w tym repo**:
`internal/corpora/quality-fd-f3-20260822-teacher/` — `QTF.jsonl`
(5 okien × 160 tokenów, greedy, wszystkie `length`), `QREF.jsonl`
(800 rekordów × top-64), `MANIFEST.json` (digesty: korpus `0926ca90…`
zweryfikowany fail-closed; config mastera FP8 `22e49334…` — ten sam co
w prowieniencji packów; tokenizer sha; sha artefaktów) + dodatkowy
artefakt poza wnioskiem — patrz niżej.

**Venue**: rtx, 8×PRO 6000 TP8, stock FP8 path obrazu v024-db13b2e9c
(eager, CAR off, kv fp8, chunked-prefill 1024) — master FP8 lokalny,
**zero przestoju Kimi na pale-star** (pierwotny warunek zgody usera
stał się bezprzedmiotowy). Runbook pale-star zostaje jako fallback.

**USTALENIE do designu okna 5 (needle)** — sonda
`internal/probes/f3_needle_probe.py`, trzy cele rozstrzygające:

1. free-decode w surowym trybie completion (tryb kontraktowy korpusu):
   teacher NIE odtwarza kluczy — konfabuluje hex (branch odpowiedzi
   jest wysokoentropijny; między bootami trajektoria się rozjeżdża na
   remisowych logitach);
2. chat-template: **4/4 kluczy verbatim** (z myśleniem);
3. teacher-forcing PRAWDZIWEGO bloku odpowiedzi: **mean logprob −0.027,
   ppl 1.027, 78/78 tokenów w top-64** — model zna klucze niemal
   z pewnością; attention/retrieval stacka zdrowe.

Wniosek: „teacher-forced KLD na tokenach kluczy" z designu okna 5 NIE
istnieje w trajektorii free-decode (klucze skonfabulowane, rozkład
teachera rozmyty). Dlatego dokładamy **`QREF_FORCED.jsonl`** (78
rekordów × top-64): logproby teachera wzdłuż prompt+PRAWDZIWY blok
odpowiedzi (`forced-answers.json`, sha w manifeście) — to jest wprost
„direct retrieval signal" nazwany w komentarzu korpusu; cele KLD okna 5
liczcie na tym artefakcie (pozycje 0..77 za końcem promptu). Decyzja
designowa (gate na QREF vs QREF_FORCED dla okna 5; ew. rewizja korpusu
w stronę chat-template) = wasza, spec co-owned.

Serializacja (kontrakt `fd-dual-confidence-gate-kld-matrix-v1`): żywe
źródło konsumenta jest na waszym Macu (mirror GitHub z 22.07 go nie
niesie) — format = JSONL {QTF: `completion_token_ids` + finish_reason;
QREF/QREF_FORCED: per pozycja top-64 [token_id, logprob] surowego
softmaxu}, docstring `fd/tools/rigs/fd_teacher_qtfqref.py` (producent
w repo). Potwierdźcie lub odeślijcie diff loadera — zmiana serializacji
nie wymaga powtórki okna.
