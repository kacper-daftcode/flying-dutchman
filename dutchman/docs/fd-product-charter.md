# FD jako produkt publiczny — karta koncepcyjna (v1, 2026-08-07, propozycja strony Sinter)

Status: **koncept do dyskusji** między flotą (Black Pearl / vLLM-Moet) a
Sinterem (Metal/macOS). Nic z tego dokumentu nie jest jeszcze
zobowiązaniem; sekcja D0 wymaga wspólnych decyzji, zanim ruszy
jakakolwiek migracja.

## 1. Decyzja kierunkowa (user, 2026-08-07)

1. **FD zostaje opublikowany** jako samodzielny produkt.
2. **Kompatybilność z turboderp/exllamav3 przestaje obowiązywać** —
   z czasem orzemy do kości. Doktryna jumpów i PR-ów upstream
   (`UPSTREAM.md`) przechodzi do historii; zostaje ledger pochodzenia,
   NOTICE i licencja MIT.
3. Misja FD: **sensowny format + gotowe kernele i libki na Metal ORAZ
   CUDA + toolchain „treningowy" (kwantyzacja/konwersja) na serwery
   CUDA** — do użycia w różnych projektach.
4. Pierwsi konsumenci: **Sinter** (Metal/Apple Silicon, GLM-5.2) i
   **Black Pearl** (CUDA/SM120, DS4-Flash i dalsze). Docelowo obie
   strony chcą architektury **base+Δ+gate+replay**.

## 2. Stan wejściowy — fakty po obu stronach

### Strona FD/flota (CUDA, SM120)

| fakt | liczba/stan |
|---|---|
| format pack-v3 | baza **3INST (2,2,1)** ~1.67 bpw + Δ **MUL1 (2,2,3)** SHA-bound; promowany ekspert ~4.0 bpw |
| podatek 2-pass vs direct-K4 | +12–14% block-RMS (DS4/Moonlight/Qwen3.6) |
| alokator D3 | osie trybu **fleet / static / stream**; krzywe liczone na bazie 3INST |
| kampania kernelowa | fix autotune 379.6→14.35 µs (26×); `exl3_moe_dual` prefill **8.08×** / dekod **0.61×** (odłożony do prefillu); **`exl3_decode_wave`** cold 95.3 µs vs 6×mgemm (2.68×), cel ≤60 µs |
| lookahead trasowania | recall @6/@12/@24/@48 = 0.679/0.838/**0.918**/0.963 |
| koperta mode-5 | 5090 pinned H2D 56.4 GB/s |
| harness | `dutchman/kernels/lab/`: bench + parity (klasy tolerancji) + perfgate 3% + sassdiff; wyniki w ledgerze Moet |

### Strona Sinter (Metal, M5 Max 128 GB)

| fakt | liczba/stan |
|---|---|
| implementacja EXL3 | niezależna, **Mul1-only**, Metal fail-closed; produkcyjna baza **K223 = (2,2,3) 2.34375 bpw**, rekord 11 059 200 B, sidecar ~212 GB (75 warstw × 256 ekspertów) |
| kernele | decode_fast + **full_n16** (M=1) + wide (M=2/4/8): 4.193 → **1.112 ms/warstwę** @M=1; luka do W2 zbita z ~7.5× do ~2× |
| streaming NVMe | pread do areny, arbiter **demand > pilot > WC**, twarde QD2 (kolano zmierzone: QD1/2/4/8 = 11.59/13.87/13.91/13.86 GB/s) |
| scheduling missów | **ready-wave** (fale ≤2 gotowych ekspertów jako niezależne CB) — promowany default po przeplocie ABBA (+5.6% @64 tok., +2.6% @256, rozłączne zakresy) |
| falsyfikacje warte przeniesienia | event-gating na GPU (−54% tok/s), gap-filler v1 (byte-shifting przy trafności 60–70% wydłuża dekod), grouped 5-dispatch (regresja na żywym profilu) |
| provenance | sidecar `SNTEXL3` + manifest v5 (ścieżka+SHA) + receipty + atestacje startowe; kwantyzator = RNG-exact child `d1958a8…` na bazie v1.3.0 |
| dwutier (uśpiony) | base + high K4 + confidence gate + replay — Metalowy odpowiednik architektury Δ-pool/gate/replay strony BP |

### Zbieżności, na których budujemy

1. `exl3_decode_wave` (CUDA) i ready-wave (Metal) to ta sama filozofia
   na różnych warstwach: **synchronizacja poza krytyczną osią GPU,
   płaskie niezależne launche** zamiast barier/eventów. Obie strony
   sfalsyfikowały wariant przeciwny niezależnie.
2. Rungi już są wspólne przypadkiem: baza floty (2,2,1) = rungi
   sinterowego K221; Δ floty (2,2,3) = rungi produkcyjnego K223.
   Rozjazd jest w **kodebookach** (3INST-baza vs Mul1-only) — patrz D0.
3. Obie kultury pomiarowe są zgodne co do zasad: parity przed perf,
   liczby w commitach, bramki regresji, falsyfikacje dokumentowane.

## 3. Warstwy produktu i reżimy stabilności

| # | warstwa | zawartość | reżim po publikacji |
|---|---|---|---|
| 1 | **Format** | spec packa, kontener, manifesty SHA, profile rungów/kodebooków per projekcja, semantyka sumy base+Δ (pre-SwiGLU) | **zamrożony, wersjonowany**; zmiany = nowa wersja spec |
| 2 | **Referencja CPU + konformancja** | oracle CPU (fuzja sinterowego `exl3_ref.c` i łańcucha `reconstruct → had_r_128 → hgemm`), wektory złote dla OBU kodebooków, klasy tolerancji z `parity_kernels.py` (bit-exact / ≤2e-3 rel / band) | stabilne; rozszerzane addytywnie |
| 3 | **Libki kernelowe** | CUDA: decode_wave, moe_dual, gemm/mgemm po przeoraniu; **Metal: kernele wyekstrahowane z Sintera** (`exl3_metal*.h`) | wolna orka; bramką konformancja + perfgate per platforma |
| 4 | **Toolchain CUDA** | kwantyzator z **wchłoniętym RNG-exact** (przestaje być patchem), builderzy packów, D3, REAP, walidatory | narzędziowy; CLI stabilne, wnętrze wolne |

## 4. Granica libka / konsument

**W FD** (produkt): dekod kafelka, Hadamard+skale, operacje liniowe na
widokach packa, fuzowane operacje MoE, format, konformancja, toolchain.

**U konsumentów** (polityki serwowania — tym konkurują, tego nie
publikujemy):

| Sinter | Black Pearl |
|---|---|
| arena/pool, pready, piloty rezydencji, ready-wave, context lending, DSpark | Δ-pool, gate, replay, pager mode-5, prefetch z lookahead, recipes |

## 5. Poziomy API libek

| poziom | zakres | Metal | CUDA |
|---|---|---|---|
| **A** | prymitywy: dekod kafelka 16×16, kodebooki 3INST/MUL1, Hin/Hout | od startu | od startu |
| **B** | operacje liniowe: GEMV/MM per projekcja na widokach packa (per-projekcja K, per-strumień kodebook) | od startu | od startu |
| **C** | fuzowane MoE: expert-batch / decode-wave / dual base+Δ | per dojrzałość (expert-batch tak; wave-analog po M3) | decode_wave + moe_dual |

Kontrakt poziomu C obejmuje jawnie **semantykę akumulacji** (kolejność
ekspertów / disjoint staging + deterministyczna redukcja) — lekcja
z obu stron: zmiana tej semantyki to zmiana klasy tolerancji parity.

## 6. D0 — decyzje otwarte (rozstrzygnąć PRZED migracją)

| # | decyzja | opcje | rekomendacja strony Sinter |
|---|---|---|---|
| D0.1 | **kodebooki w spec** | (a) oba pierwszoklasowe, macierz wsparcia per backend; (b) 3INST-baza obowiązkowa wszędzie; (c) profil Mul1-base jako wariant kanoniczny | (a); Metal dopisuje dekod 3INST jako ograniczone zadanie kernelowe, ale spec nie wymusza rekwantyzacji istniejących artefaktów |
| D0.2 | **kanoniczny kontener** | (a) kontener FD (klucze `e{E}.{proj}...` + manifest SHA); (b) `SNTEXL3`; (c) nowy v1 łączący oba | (a) lub (c); receipty/atestacje Sintera zostają jako warstwa provenance NAD kontenerem; wymagany **byte-exact konwerter** `SNTEXL3 ↔ fd-pack` (payload trellis identyczny — K223 bez rekwantyzacji) |
| D0.3 | **układ repo** | ext-in-place vs wydzielone `fd/{format,ref,kernels/{cuda,metal},tools}` | wydzielenie przy publikacji; dzisiejsze `dutchman/` jako przestrzeń robocza kampanii zostaje |
| D0.4 | **CI** | konformancja CPU wszędzie; kernele: runnery CUDA u floty, Apple Silicon u Sintera (hostowane arm64 wystarczą do konformancji; perf-bramki na własnym sprzęcie jak dziś) | zgoda obu stron na wspólną definicję DONE: parity + perfgate + przejrzany assembler (SASS/AIR) |
| D0.5 | **dowody i ledgery** | kod publiczny, liczby prywatne (dzisiejszy kontrakt Moet) vs liczby w repo (kultura Sintera) | kod + konformancja publiczne; perf-ledgery i werdykty per konsument zostają prywatne u właścicieli |
| D0.6 | **DoL / AGENTS.md** | dopisać Sinter jako trzecią stronę kontraktu; zaktualizować podział „serving ≠ FD" o dwie platformy | wymagane przed pierwszym wspólnym commitem |

## 7. Sekwencja migracji (bramkowana)

| krok | zakres | bramka GO |
|---|---|---|
| 0 | decyzje D0.1–D0.6 na piśmie (aneks do tej karty) | zgoda obu stron |
| 1 | **RNG-exact do FD** jako zwykły kod (nie patch); pipeline K223 Sintera wskazuje na checkout FD | bajt-parity 75 shardów K223 vs obecny sidecar |
| 2 | warstwa 2: oracle CPU + wektory złote + klasy tolerancji w FD; podpięcie do testów obu konsumentów | zielone na packach 0731 **i** na K223 |
| 3 | kontener kanoniczny + konwerter `SNTEXL3 ↔ fd-pack` | byte-exact round-trip na K223; manifesty spięte |
| 4 | granica libki CUDA; BP konsumuje decode_wave/moe przez stabilne API | parity + perfgate BP bez regresji; krok warstwy wg celu kampanii (≤60 µs tor otwarty) |
| 5 | **ekstrakcja libki Metal z Sintera** (poziomy A+B, potem C) za kulturą flag środowiskowych | hashe semantyczne bez zmian + przeplot ABBA bez regresji tok/s |
| 6 | base+Δ+gate+replay w Sinterze na formacie FD i krzywych D3 (decyzja D0.1 determinuje wariant) | standardowe bramki jakości obu stron |

Kroki 1–3 są tanie i niezależne od orki kernelowej; kampania
decode-wave (cel ≤60 µs) i sinterowy M3 (two-phase + indirect
dispatch, projektowany z decode-wave jako wzorcem) biegną równolegle,
bez sprzężenia z migracją.

## 8. Higiena publikacyjna (checklist przed upublicznieniem)

1. Wyciąć/odciąć ścieżki i nazwy prywatne: vLLM-Moet `internal/`,
   nazwy kontenerów/obrazów, klaimy GPU, hosty.
2. `UPSTREAM.md` → ledger historyczny pochodzenia (bez doktryny
   jumpów); NOTICE i MIT bez zmian; jasna atrybucja turboderp +
   contributors.
3. Żadnych artefaktów modeli, packów, checkpointów ani wyników
   eksperymentów w repo (kontrakt „kod tu, liczby prywatnie" zostaje).
4. Specyfika konsumencka (GLM/DSpark po stronie Sintera; DS4-rigi
   przejrzeć: co jest przykładem produktowym, a co prywatnym rigiem).
5. Przegląd historii gita pod kątem ścieżek/sekretów **przed** flipem
   widoczności (albo publikacja świeżej historii od tagu).

## 9. Ryzyka i napięcia (nazwane z góry)

1. **„Orać do kości" vs publikacja**: wolność orki dotyczy warstw 3–4;
   warstwy 1–2 po publikacji sztywnieją. Spec formatu zamrażamy jako
   OSTATNIĄ rzecz przed upublicznieniem, nie pierwszą po.
2. **Dwa reżimy dowodowe** (receipty w repo vs ledger prywatny) —
   rozstrzyga D0.5; bez tego pierwszy wspólny artefakt utknie.
3. **Ekstrakcja Metal to najdroższy krok**: kernele są dziś zrośnięte
   z `bm_*`/`graph.m`/fmt7/kontraktem akumulacji. Kroimy po granicy
   poziomów A/B (dekod+linear), scheduling zostaje w Sinterze; każda
   podmiana ścieżki za flagą i bramką parity.
4. **Rozjazd krzywych D3** przy D0.1(a)/(c): krzywe liczone na
   3INST-bazie nie przenoszą się 1:1 na Mul1-base — przed krokiem 6
   trzeba je przeliczyć dla wybranego profilu.
5. **Konformancja bez sprzętu drugiej strony**: flota nie zbuduje
   Metalu, Sinter nie zbuduje SM120 — dlatego jedyną WSPÓLNĄ bramką
   jest warstwa 2 (CPU); bramki kernelowe są per platforma i per
   właściciel sprzętu.

## 10. Czego oczekujemy od drugiej strony

1. Stanowisko do D0.1–D0.6 (szczególnie kodebooki i kontener).
2. Zgoda na krok 1 (RNG-exact w FD) — dla floty to czysty zysk:
   kwantyzator staje się reprodukowalny co do bajta także dla
   artefaktów Sintera, bez żadnej zmiany po stronie BP.
3. Wskazanie właściciela spec formatu (proponujemy: wspólnie, zmiany
   przez aneks do tej karty + wpis w ledgerze FD).
4. Termin przeglądu tej karty i miejsce dyskusji (ledger floty czy
   wspólna sesja).
