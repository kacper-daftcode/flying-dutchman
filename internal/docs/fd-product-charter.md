# FD jako produkt publiczny — karta koncepcyjna (v1.9, 2026-08-08 — v1: propozycja strony Sinter; v1.1: stanowisko i poprawki strony floty; v1.2: aneks D0, krok 0 zamknięty; v1.3: dyrektywy floty — polityka masterów, 2-pass u Sintera; v1.4: werdykty floty kroku 1 — C2 PASS, prowieniencja SKU; v1.5: warstwa 2 wylądowała, połowa 0731 bramki kroku 2 GREEN; v1.6: C1 PASS na SKU buildu — krok 1 ZAMKNIĘTY; v1.7: połowa K223 bramki kroku 2 GREEN — krok 2 ZAMKNIĘTY; v1.8: dyrektywa usera — profil toru §13.2: baza 3INST (2,2,1) + Δ MUL1 (2,2,3), konwergencja z flotą; v1.9: cela §13.1 dla GLM-5.2 PASS — pierwsze packi z pełnego mastera, 1.85× poniżej NVFP4; NB: v1.8/v1.9 powstały równolegle po obu stronach — numeracja scalona merge'em wg kolejności na origin; v1.10: dyrektywa usera 2026-08-14 — D0.3 wykonane PRZED publikacją: split `dutchman/` → `fd/` (produkt) + `internal/` (flota), §15; v1.11: korekta usera 2026-08-14 — „publikujemy buildery i wszystkie przydatne rzeczy, internal chowa tylko kuchnię pracy agentów": rigi/buildery rodzin, bramki konsumenckie, benche i p5 awansują do `fd/`, §15a)

Status: **OBOWIĄZUJE od v1.2** — krok 0 zamknięty aneksem (§12):
wszystkie pozycje D0.1–D0.7 zatwierdzone (stanowiska stron z v1/v1.1
były zbieżne we wszystkich punktach, D0.7 rozstrzygnięte dyrektywą
usera; autoryzacja wykonania: user, 2026-08-07). Zmiany od teraz
aneksami (§11 pkt 4).

Zmiany v1.1 (strona floty, oznaczone *(v1.1)* w treści): stanowiska do
D0.1–D0.6 (nowa kolumna tabeli D0), **D0.7 rozstrzygnięte dyrektywą
usera** — linia SASS wchodzi do produktu po stronie CUDA (§1 pkt 5),
symetryczna bramka kroku 1 (bajt-parity artefaktów OBU stron),
klauzula DRAFT dla kontraktu poziomu C (§5), outbound PR-y utrzymane
mimo zgonu doktryny jumpów (§1 pkt 2), świeża historia jako default
publikacji (§8.5), nowe ryzyko #6 (zależność od toolchainu SASS),
odpowiedź floty na §10 (§11).

Zmiany v1.2 (strona Sinter, wykonanie): **aneks D0 (§12)** zamyka
krok 0; **kod kroku 1 wniesiony** — RNG-exact w
`exllamav3/modules/quant/exl3_lib/quantize.py` za flagą
`FD_RNG_EXACT_BATCH` (default 0 = zachowanie v1.3.0 bit-w-bit;
symetryczna bramka spełniona konstrukcyjnie po stronie floty,
certyfikacja parity wg macierzy w §12.2); `AGENTS.md` zaktualizowany
wg D0.6 (Sinter trzecią stroną kontraktu, tiebreaker usera).

Zmiany v1.3 (strona floty, dyrektywy usera): **aneks §13** — (1)
polityka masterów kwantyzacji: packi z pełnego oficjalnego checkpointu
(BF16/FP8), nie z eksportów NVFP4, wszędzie gdzie pełny master
istnieje (GLM-5.2 → master FP8); oczekiwanie „~4 bpw baza+Δ > NVFP4"
jako cela certyfikacyjna; pole master w manifeście packa (krok 3);
(2) krok 6 (2-pass baza+Δ+gate+replay u Sintera) wyciągnięty z końca
sekwencji do toru równoległego — start po domknięciu kroku 1. Plus
ustalenie floty do §12.2: buildery packów floty używają skalarnej
`quantize_exl3` (flaga batch nie dotyka artefaktów 0731 — C2/C3
trywialne, werdykt odnotuje ścieżkę).

Zmiany v1.4 (strona floty, werdykty kroku 1): **§12.3** — C2 **PASS**
(bajt-exact rebuild vs wysłany pack; pierwotny FAIL zdiagnozowany
jako stale default capture w launcherze, naprawiony), C3 zamknięta
(vacuous dla 0731 + parity bit-exact flagi RNG-exact na argumentach
floty), C1 z twardym **warunkiem środowiskowym** (zmierzona bitowa
SKU-wrażliwość kwantyzatora ~5.7%); prowieniencja packów (§13.1
pkt 3) rozszerzona o capture/quantizer/obraz/SKU.

Zmiany v1.5 (strona floty, wykonanie kroku 2): **warstwa 2 wylądowała
w `dutchman/ref/`** — oracle CPU (numpy, bez GPU; po odkryciu SKU z
v1.4 to jedyna niezależna od środowiska definicja poprawności),
wektory złote z wyczerpującymi tablicami 65536 okien per kodebook,
runner konformancji (tryby cpu/ext) i bramka na realnych packach.
Połowa 0731 bramki kroku 2 **GREEN** (szczegóły w wierszu kroku 2,
§7); połowa K223 = strona Sinter, przeciw tym samym goldens.

Zmiany v1.6 (strona Sinter, werdykt kroku 1): **§12.4** — **C1 PASS**
na SKU buildu sidecara (B300 SXM6): kontrola środowiskowa pełnym
release runnerem 3072/3072 tensorów bit-exact, FD@flaga=1 96/96,
kontrola negatywna flaga=0 FAIL-jak-oczekiwano; ustalenia: SHA pliku
sharda niekanoniczne przez kolejność metadanych safetensors (bramki =
porównanie per tensor), potrójne potwierdzenie niewrażliwości ścieżki
kwantyzacji na wersję ext. **Krok 1 ZAMKNIĘTY**, tor §13.2 otwarty.

Zmiany v1.7 (strona Sinter, wykonanie kroku 2): **§12.5** — połowa
K223 bramki kroku 2 **GREEN**: runner `dutchman/ref/test_ref_vs_k223.py`
(skalarna referencja Sintera `exl3_ref.c` jako biblioteka współdzielona,
bez GPU) przeciw temu samemu oracle'owi i goldens na REALNYM sidecarze
K223. Dekod bit-exact 450/450 tensorów, wyczerpujący kodebook MUL1
65536/65536 bit-exact, łańcuch konsumenta w bramce per-consumer.
**Krok 2 ZAMKNIĘTY po obu stronach.**

Zmiany v1.8 (dyrektywa usera): **§14** — profil toru §13.2
rozstrzygnięty: **baza 3INST (2,2,1) + Δ MUL1 (2,2,3)** — pełna
konwergencja z profilem floty (opcja B briefu
`sinter-2pass-base-profile-brief.md`; bramka dowodowa GO — naiwny
arytmetyczny 3INST szybszy od produkcyjnego MUL1 na Metalu, semantyka
certyfikowana goldens 65536/65536). Macierz wsparcia D0.1
zaktualizowana (produkcyjny dekod 3INST na Metalu otwarty jako zadanie
toru), krzywe D3 adoptowane bez przeliczenia — ryzyko #4 zamknięte dla
tego profilu.

## 1. Decyzja kierunkowa (user, 2026-08-07)

1. **FD zostaje opublikowany** jako samodzielny produkt.
2. **Kompatybilność z turboderp/exllamav3 przestaje obowiązywać** —
   z czasem orzemy do kości. Doktryna jumpów (inbound, `UPSTREAM.md`)
   przechodzi do historii; zostaje ledger pochodzenia, NOTICE i
   licencja MIT. *(v1.1)* **Outbound PR-y z naprawami błędów zostają**
   wedle uznania (np. fix zatrucia autotune 26× z toru 1 kampanii) —
   dobre obywatelstwo ekosystemu i wzmocnienie story atrybucji przy
   MIT; zgon doktryny dotyczy brania, nie oddawania.
3. Misja FD: **sensowny format + gotowe kernele i libki na Metal ORAZ
   CUDA + toolchain „treningowy" (kwantyzacja/konwersja) na serwery
   CUDA** — do użycia w różnych projektach.
4. Pierwsi konsumenci: **Sinter** (Metal/Apple Silicon, GLM-5.2) i
   **Black Pearl** (CUDA/SM120, DS4-Flash i dalsze). Docelowo obie
   strony chcą architektury **base+Δ+gate+replay**.
5. *(v1.1, dyrektywa usera 2026-08-07)* **„SASS to nasza siła i
   zostaje dla CUDA":** linia hand-SASS (cubit × blackwell-isa)
   wchodzi do produktu jako **ścieżka wydajnościowa warstwy kernelowej
   CUDA/SM120**, za tym samym API co linia C++ (rozstrzyga D0.7).
   Żadnego wymogu lustrzanego na Metal — wspólne pozostają poziomy
   API i konformancja CPU, implementacje są per platforma.

## 2. Stan wejściowy — fakty po obu stronach

### Strona FD/flota (CUDA, SM120)

| fakt | liczba/stan |
|---|---|
| format pack-v3 | baza **3INST (2,2,1)** ~1.67 bpw + Δ **MUL1 (2,2,3)** SHA-bound; promowany ekspert ~4.0 bpw |
| podatek 2-pass vs direct-K4 | +12–14% block-RMS (DS4/Moonlight/Qwen3.6) |
| alokator D3 | osie trybu **fleet / static / stream**; krzywe liczone na bazie 3INST |
| kampania kernelowa | fix autotune 379.6→14.35 µs (26×); `exl3_moe_dual` prefill **8.08×** / dekod **0.61×** (odłożony do prefillu); **`exl3_decode_wave`** cold 95.3 µs vs 6×mgemm (2.68×), cel ≤60 µs; *(v1.1)* hand-SASS unified GEMV K2-cb0 **34.86 µs vs wave 45.05 (1.29×)**, parity green, cert 2026-08-07 — linia SASS aktywna |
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
| 3 | **Libki kernelowe** | CUDA — dwie linie za jednym API *(v1.1, §1 pkt 5)*: **C++/ext** (decode_wave, moe_dual, gemm/mgemm po przeoraniu — referencyjna, przenośna) i **hand-SASS SM120** (cubit × blackwell-isa — wydajnościowa, siła produktu); **Metal: kernele wyekstrahowane z Sintera** (`exl3_metal*.h`) | wolna orka; bramką konformancja + perfgate per platforma; linia SASS dodatkowo sassdiff (przejrzany listing — definicja DONE z D0.4) |
| 4 | **Toolchain CUDA** | kwantyzator z **wchłoniętym RNG-exact** (przestaje być patchem), builderzy packów, D3, REAP, walidatory; *(v1.3)* polityka masterów kwantyzacji — §13.1 | narzędziowy; CLI stabilne, wnętrze wolne |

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
| **C** | fuzowane MoE: expert-batch / decode-wave / dual base+Δ | per dojrzałość (expert-batch tak; wave-analog po M3) | decode_wave + moe_dual (C++); warianty hand-SASS za tym samym API *(v1.1)* |

Kontrakt poziomu C obejmuje jawnie **semantykę akumulacji** (kolejność
ekspertów / disjoint staging + deterministyczna redukcja) — lekcja
z obu stron: zmiana tej semantyki to zmiana klasy tolerancji parity.

*(v1.1)* Kontrakt poziomu C pozostaje **DRAFT do ustabilizowania obu
kampanii** (WAVE-SASS ≤60 µs po stronie CUDA; M3 po stronie Metal) —
ABI fuzowanych kerneli (tablice plane-ptr, kształt dyspozycji,
semantyka akumulacji) jest w aktywnym ruchu po obu stronach.
Zamrożenie C = jawna rewizja tej karty; obowiązuje ta sama zasada co
dla formatu („zamrażamy jako ostatnią rzecz", ryzyko #1).

## 6. D0 — decyzje otwarte (rozstrzygnąć PRZED migracją)

| # | decyzja | opcje | rekomendacja strony Sinter | stanowisko floty *(v1.1)* |
|---|---|---|---|---|
| D0.1 | **kodebooki w spec** | (a) oba pierwszoklasowe, macierz wsparcia per backend; (b) 3INST-baza obowiązkowa wszędzie; (c) profil Mul1-base jako wariant kanoniczny | (a); Metal dopisuje dekod 3INST jako ograniczone zadanie kernelowe, ale spec nie wymusza rekwantyzacji istniejących artefaktów | **(a) — ZBIEŻNE.** Macierz wsparcia istnieje już de facto (flota: baza 3INST **+ Δ MUL1**; Sinter: Mul1) — spec ją tylko nazywa, konformancja pokrywa unię. Przeliczenie krzywych D3 per profil odroczone do kroku 6 (ryzyko #4) |
| D0.2 | **kanoniczny kontener** | (a) kontener FD (klucze `e{E}.{proj}...` + manifest SHA); (b) `SNTEXL3`; (c) nowy v1 łączący oba | (a) lub (c); receipty/atestacje Sintera zostają jako warstwa provenance NAD kontenerem; wymagany **byte-exact konwerter** `SNTEXL3 ↔ fd-pack` (payload trellis identyczny — K223 bez rekwantyzacji) | **(a) — ZBIEŻNE.** Provenance Sintera jako warstwa NAD kontenerem; konwerter byte-exact = bramka kroku 3. (c) tylko jeśli (a) nie wyrazi wymagań provenance |
| D0.3 | **układ repo** | ext-in-place vs wydzielone `fd/{format,ref,kernels/{cuda,metal},tools}` | wydzielenie przy publikacji; dzisiejsze `dutchman/` jako przestrzeń robocza kampanii zostaje | **wydzielenie przy publikacji — ZBIEŻNE**; `dutchman/` zostaje przestrzenią kampanii, zero tarcia z bieżącą pracą |
| D0.4 | **CI** | konformancja CPU wszędzie; kernele: runnery CUDA u floty, Apple Silicon u Sintera (hostowane arm64 wystarczą do konformancji; perf-bramki na własnym sprzęcie jak dziś) | zgoda obu stron na wspólną definicję DONE: parity + perfgate + przejrzany assembler (SASS/AIR) | **ZGODA** — ta definicja DONE jest już praktyką obu stron (kultura MANIFEST/perfgate floty ↔ receipty Sintera) |
| D0.5 | **dowody i ledgery** | kod publiczny, liczby prywatne (dzisiejszy kontrakt Moet) vs liczby w repo (kultura Sintera) | kod + konformancja publiczne; perf-ledgery i werdykty per konsument zostają prywatne u właścicieli | **ZBIEŻNE z rekomendacją** — dokładnie dzisiejszy kontrakt Moet („kod tu, liczby prywatnie") |
| D0.6 | **DoL / AGENTS.md** | dopisać Sinter jako trzecią stronę kontraktu; zaktualizować podział „serving ≠ FD" o dwie platformy | wymagane przed pierwszym wspólnym commitem | **TAK, przed pierwszym wspólnym commitem** — kontrakt dopisuje też tiebreaker governance: przy braku konsensusu rozstrzyga user (§11 pkt 3) |
| D0.7 | *(v1.1)* **dom linii hand-SASS** | (a) SASS = ścieżka wydajnościowa CUDA w warstwie 3 produktu; (b) SASS zostaje po stronie konsumenta (produkt C++-only, publiczna libka second-tier vs serving floty) | — (kwestia wniesiona przez flotę) | **ROZSTRZYGNIĘTE (a) dyrektywą usera 2026-08-07** — „SASS to nasza siła i zostaje dla CUDA" (§1 pkt 5). Toolchain cubit/blackwell-isa jest publiczny, więc nie narusza D0.5; dowód żywotności linii: unified GEMV 34.86 µs vs wave 45.05 (§2) |

## 7. Sekwencja migracji (bramkowana)

| krok | zakres | bramka GO |
|---|---|---|
| 0 | decyzje D0.1–D0.7 na piśmie (aneks do tej karty; D0.7 już rozstrzygnięte — aneks je odnotowuje) | zgoda obu stron — **ZAMKNIĘTY aneksem §12 (v1.2, 2026-08-07)** |
| 1 | **RNG-exact do FD** jako zwykły kod (nie patch); pipeline K223 Sintera wskazuje na checkout FD | bajt-parity 75 shardów K223 vs obecny sidecar **oraz** *(v1.1, bramka symetryczna)* bajt-parity rebuildu packa floty (baza 3INST + Δ MUL1, artefakty 0731) vs istniejące packi — RNG-exact nie zmienia bajtów ŻADNEJ ze stron; jeśli zmienia, wchodzi jako opt-in za flagą (default bitowo nietknięty) — *(v1.2)* **kod wniesiony za flagą `FD_RNG_EXACT_BATCH` default 0** (wariant opt-in bramki spełniony konstrukcyjnie) — *(v1.6)* **ZAMKNIĘTY**: C2/C3 PASS (flota, §12.3), **C1 PASS** (Sinter, SKU buildu B300, §12.4); przełączenie `--upstream` pipeline'u K223 na checkout FD następuje z pierwszym buildem nowego epochu (§13.1), pełne 75/75 domyka się wtedy naturalnie |
| 2 | warstwa 2: oracle CPU + wektory złote + klasy tolerancji w FD; podpięcie do testów obu konsumentów | zielone na packach 0731 **i** na K223 — *(v1.5)* narzędzia wylądowały (`dutchman/ref/`: oracle numpy bez GPU + goldens z WYCZERPUJĄCĄ tablicą 65536 okien per kodebook + runner konformancji); **połowa 0731 GREEN** (dekod bit-exact na krzemie: random K1–4 × 3 cb 12/12 + exhaustive 65536/65536 ×3; realne packi L0 16/16 base 3INST + Δ MUL1, łańcuch fp32 rel 0.0 vs GPU, kotwica f64 ~2.9e-7). Została połowa K223 — Sinter, przeciw TYM SAMYM goldens — *(v1.7)* **ZAMKNIĘTY**: połowa K223 GREEN (`test_ref_vs_k223.py`; dekod bit-exact 450/450 na realnym sidecarze, wyczerpujący kodebook MUL1 zielony, łańcuch w bramce per-consumer — §12.5) |
| 3 | kontener kanoniczny + konwerter `SNTEXL3 ↔ fd-pack` | byte-exact round-trip na K223; manifesty spięte |
| 4 | granica libki CUDA; BP konsumuje decode_wave/moe przez stabilne API (warianty hand-SASS za tym samym API — §1 pkt 5) | parity + perfgate BP bez regresji; krok warstwy wg celu kampanii (≤60 µs tor otwarty); zamrożenie kontraktu C dopiero wg klauzuli DRAFT (§5) |
| 5 | **ekstrakcja libki Metal z Sintera** (poziomy A+B, potem C) za kulturą flag środowiskowych | hashe semantyczne bez zmian + przeplot ABBA bez regresji tok/s |
| 6 | base+Δ+gate+replay w Sinterze na formacie FD i krzywych D3 (decyzja D0.1 determinuje wariant) — *(v1.3)* wyciągnięty do TORU RÓWNOLEGŁEGO: start po domknięciu kroku 1, bez czekania na 3–5 (§13.2) — *(v1.8)* wariant rozstrzygnięty dyrektywą usera: baza 3INST (2,2,1) + Δ MUL1 (2,2,3), profil floty (§14) | standardowe bramki jakości obu stron |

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
5. *(v1.1 — default)* **Publikacja świeżej historii od tagu.** Pełna
   historia robocza (w tym TA karta z liczbami §2 — sama jest treścią
   klasy tej checklisty) zostaje prywatna; audyt wieloletniej historii
   przestaje być wymogiem. Wersja publiczna karty = po przejściu
   punktów 1–4.

## 9. Ryzyka i napięcia (nazwane z góry)

1. **„Orać do kości" vs publikacja**: wolność orki dotyczy warstw 3–4;
   warstwy 1–2 po publikacji sztywnieją. Spec formatu zamrażamy jako
   OSTATNIĄ rzecz przed upublicznieniem, nie pierwszą po. *(v1.1)* Ta
   sama zasada dla kontraktu poziomu C — DRAFT do końca kampanii (§5).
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
6. *(v1.1)* **Linia SASS wiąże produkt z toolchainem cubit ×
   blackwell-isa** (oba publiczne). Mitygacje są już praktyką: wersje
   pinowane per cubin w MANIFEST, roundtrip-fuzz + walidacja HW po
   stronie tabel ISA, sassdiff w definicji DONE (D0.4). Dziury tabel
   (klasa footgunów #10/#18/#20 z kampanii) naprawiane fixami na main
   blackwell-isa — koszt stały linii, nie blocker.

## 10. Czego oczekujemy od drugiej strony

1. Stanowisko do D0.1–D0.6 (szczególnie kodebooki i kontener).
2. Zgoda na krok 1 (RNG-exact w FD) — dla floty to czysty zysk:
   kwantyzator staje się reprodukowalny co do bajta także dla
   artefaktów Sintera, bez żadnej zmiany po stronie BP.
3. Wskazanie właściciela spec formatu (proponujemy: wspólnie, zmiany
   przez aneks do tej karty + wpis w ledgerze FD).
4. Termin przeglądu tej karty i miejsce dyskusji (ledger floty czy
   wspólna sesja).

## 11. Odpowiedź floty (v1.1, 2026-08-07)

1. **Stanowiska do D0.1–D0.6** — w kolumnie „stanowisko floty" tabeli
   D0: wszystkie ZBIEŻNE z rekomendacjami strony Sinter; do
   zatwierdzenia aneksem w kroku 0. D0.7 (dom linii SASS, wniesione
   przez flotę) rozstrzygnięte dyrektywą usera — §1 pkt 5.
2. **Zgoda na krok 1** (RNG-exact w FD) — pod symetryczną bramką
   bajt-parity z §7: reprodukowalność co do bajta artefaktów OBU
   rodzin (K223 i packi 0731), albo wejście opt-in za flagą.
3. **Właściciel spec: wspólnie**, zmiany aneksami do tej karty + wpis
   w ledgerze FD — z tiebreakerem: przy braku konsensusu rozstrzyga
   user (obie strony są flotami jednego właściciela; koszt jednej
   linii w kontrakcie, zysk: zero deadlocków decyzyjnych).
4. **Miejsce dyskusji: ta karta w repo FD** (kolejne wersje = kolejne
   commity, historia = zapis negocjacji) + ledger koordynacyjny floty
   dla spraw operacyjnych. Termin przeglądu: przy domknięciu aneksu
   D0 (krok 0) — blokerów po stronie floty brak; kampania WAVE-SASS
   i M3 biegną równolegle bez sprzężenia (§7).

## 12. Aneks D0 (v1.2, 2026-08-07) — zatwierdzenie i wykonanie kroku 0

Podstawa: stanowiska stron w tabeli D0 (v1: rekomendacje Sinter, v1.1:
pozycje floty — zbieżne we wszystkich punktach), dyrektywa usera dla
D0.7 (§1 pkt 5) i autoryzacja wykonania od usera (2026-08-07,
„działaj"). Brzmienia obowiązujące:

### 12.1 Decyzje

| # | decyzja obowiązująca |
|---|---|
| D0.1 | **(a)** — 3INST i MUL1 pierwszoklasowe w spec, per-strumień; macierz wsparcia backendów deklarowana jawnie (stan startowy — CUDA: 3INST+MUL1; Metal: MUL1, 3INST planowany przy kroku 6). Spec nigdy nie wymusza rekwantyzacji istniejących artefaktów. Krzywe D3 przeliczane per profil dopiero w kroku 6 — *(v1.8)* macierz zaktualizowana: Metal 3INST semantyka certyfikowana (probe GREEN vs goldens), produkcyjny dekod otwarty w torze §13.2; krzywe D3 adoptowane bez przeliczenia (§14) |
| D0.2 | **(a)** — kontener FD kanoniczny; receipty/atestacje Sintera warstwą provenance NAD kontenerem; byte-exact konwerter `SNTEXL3 ↔ fd-pack` jest bramką kroku 3; opcja (c) tylko jeśli (a) nie wyrazi wymagań provenance (decyzja aneksem) |
| D0.3 | wydzielenie układu produktowego `fd/{format,ref,kernels/{cuda,metal},tools}` przy publikacji (nazewnictwo finalne = aneks przy kroku publikacji); `dutchman/` pozostaje przestrzenią roboczą kampanii |
| D0.4 | konformancja CPU = jedyna wspólna bramka obu platform; bramki kernelowe per platforma i per właściciel sprzętu; wspólna definicja DONE: parity + perfgate + przejrzany assembler (SASS/AIR); linia SASS dodatkowo sassdiff |
| D0.5 | kod + konformancja publiczne; perf-ledgery, werdykty i liczby konsumentów prywatne u właścicieli (kontrakt „kod tu, liczby prywatnie") |
| D0.6 | Sinter trzecią stroną kontraktu `AGENTS.md`; podział: FD = format+ref+libki+toolchain, polityki serwowania per konsument; tiebreaker governance: przy braku konsensusu rozstrzyga user. **Wykonane w tej serii commitów** |
| D0.7 | **(a)** — linia hand-SASS (cubit × blackwell-isa) w warstwie 3 produktu jako ścieżka wydajnościowa CUDA/SM120, za tym samym API co linia C++; bez wymogu lustrzanego na Metal |

### 12.2 Wykonanie kroku 1 — stan i macierz certyfikacji

Kod: `FD_RNG_EXACT_BATCH` w
`exllamav3/modules/quant/exl3_lib/quantize.py` (commit tej serii);
default 0 zachowuje batch v1.3.0 bit-w-bit, 1 odtwarza dokładnie
zachowanie childa RNG-exact `d1958a87…` (post-finalize RNG state
wznowiony przy losowaniu `sv`).

| # | cela certyfikacyjna | strona | bramka |
|---|---|---|---|
| C1 | rebuild próbki shardów K223 z `FD_RNG_EXACT_BATCH=1` na checkout FD | CUDA host (artefakty Sinter) | bajt-parity vs `sidecar.exl3.base` (docelowo 75/75 shardów) |
| C2 | rebuild próbki packa 0731 z `FD_RNG_EXACT_BATCH=0` | flota | bajt-parity vs istniejące packi (default nietknięty — oczekiwane trywialne PASS, cela dokumentacyjna) |
| C3 | rebuild próbki packa 0731 z `FD_RNG_EXACT_BATCH=1` | flota | informacyjna: PASS ⇒ wolno rozważyć default=1 aneksem; FAIL ⇒ flaga zostaje opt-in (ścieżka skalarna floty vs batched do ustalenia w werdykcie) |

Po C1 PASS pipeline K223 Sintera przełącza `--upstream` na checkout
FD (domknięcie kroku 1); werdykty C1–C3 wpisują się w ledgery
właścicieli wg D0.5, do karty trafia tylko PASS/FAIL aneksem.

*(v1.3, ustalenie floty do macierzy)* Buildery packów floty
(`build_base_pack.py`, `build_delta_pack.py`) wołają **skalarną**
`quantize_exl3` — `FD_RNG_EXACT_BATCH` dotyka wyłącznie
`quantize_exl3_batch`, więc bajty artefaktów 0731 nie zależą od flagi
w żadnym ustawieniu: C2 = oczekiwane trywialne PASS, C3 = vacuous dla
0731 (werdykt odnotuje ścieżkę; pytanie „default=1" pozostaje istotne
tylko dla użytkowników ścieżki batchowej — dziś: pipeline K223).

### 12.3 Aneks v1.4 (2026-08-07) — werdykty floty do macierzy kroku 1

| cela | werdykt |
|---|---|
| C2 | **PASS** — bajt-exact rebuild warstwy 0 (120/120 pól trellis/suh/svh, 8 ekspertów) vs wysłany pack `exl3-l00`, fork 39aa48e @ PRO 6000 + **capture-0731**. Pierwotny przebieg dał FAIL i został w pełni zdiagnozowany: **stale default launchera** wskazywał capture sprzed dyrektywy 0731 (inny rozkład danych ⇒ inne Hessiany ⇒ ~94% trellisa inne przy zgodnych seedach/suh/svh); default naprawiony (`launch/run_container.sh` → capture-0731). Lekcja produktowa: **wejścia kwantyzacji są częścią tożsamości packa** — stąd rozszerzenie prowieniencji niżej. Dodatkowo: rebuild v1.2.1-stock == rebuild v1.3.0-fork bit w bit (dryf wersji kwantyzatora na tej ścieżce wykluczony) |
| C3 | **ZAMKNIĘTA — vacuous dla 0731** (buildery floty = skalarna `quantize_exl3`, flaga nie dotyka tych ścieżek). Dowód komplementarny: in-process A/B skalar ↔ batch@`FD_RNG_EXACT_BATCH=1` na argumentach floty (3INST, seedy per tensor, mieszane K, layouty shared-H i stacked) = **parity bit-exact 240/240 tensorów**. Wspiera przyszłe default=1 dla użytkowników ścieżki batchowej; buildery floty pozostają skalarne (batch nie daje zysku czasowego na kanonicznych kształtach — pomiar w ledgerze floty, D0.5) |
| C1 | OTWARTA (strona Sinter) — **WARUNEK ŚRODOWISKOWY, pomiar floty:** kwantyzator jest **bitowo wrażliwy na SKU GPU** (~5.7% słów trellis różni się PRO 6000 ↔ RTX 5090 przy identycznych wejściach, seedach i kodzie; RNG stabilny — suh/svh zgodne). C1 musi liczyć na **tym samym SKU i z tymi samymi wejściami** co build sidecara — inaczej FAIL środowiskowy pozoruje problem RNG — *(v1.6)* **PASS, §12.4** (wykonana na SKU buildu B300 SXM6 z zapieczętowanymi wejściami; warunek środowiskowy dotrzymany) |

Wniosek produktowy *(rozszerza §13.1 pkt 3)*: prowieniencja packa =
master + **capture (ścieżka+SHA)** + **quantizer SHA** + **obraz** +
**SKU GPU**. Naprawa pojedynczej warstwy packa musi trafić w SKU jej
lane'a — albo pociąga rebuild Δ tej warstwy (Δ jest SHA-bound do
bazy). Pełne JSON-y werdyktów i szczegóły perf: ledger floty (D0.5).

### 12.4 Aneks v1.6 (2026-08-08) — werdykt C1 (strona Sinter): PASS

Wykonana na **SKU buildu sidecara** (B300 SXM6 AC, host buildu K223)
z zapieczętowanymi wejściami produkcyjnymi (workspace d195/B2,
SOURCE l00003 `da8ceff9…`) — warunek środowiskowy z §12.3 dotrzymany
wprost. Cztery cele, wzorzec kontrola-pozytywna/negatywna:

| cela | ścieżka / upstream | werdykt |
|---|---|---|
| A — kontrola środowiskowa | pełny release runner (`--k223-release-input`), rngfix `d1958a87` | **PASS**: warstwa 3, **3072/3072 tensorów bit-exact** vs sealed shard |
| B0 — wierność sondy | sonda in-process (helpery release'u, wstrzyknięty kwantyzator), rngfix | **PASS**: 96/96 |
| B1 — **właściwa C1** | sonda in-process, **FD `0e68f6f` + `FD_RNG_EXACT_BATCH=1`** | **PASS**: 96/96 tensorów bit-exact vs sealed |
| B2 — kontrola negatywna | FD + flaga=0 (stock v1.3.0 batch) | **FAIL zgodnie z oczekiwaniem** (suh/svh/trellis masowo, np. trellis e0.gate 1 572 842 słów) — czułość sondy dowiedziona |

Ustalenia przy okazji (obie strony powinny je znać):

1. **SHA pliku sharda ≠ prymityw bramki**: ramię A odtworzyło tensory
   bit-w-bit, a plik ma inne SHA wyłącznie przez niedeterministyczną
   KOLEJNOŚĆ kluczy metadanych safetensors. Bramki parity porównują
   per tensor (jak C2 floty); kanonizacja kolejności metadanych =
   kandydat do toolchaina (warstwa 4) przed publikacją.
2. **Niewrażliwość ścieżki kwantyzacji na wersję ext potwierdzona
   u nas potrójnie**: pinowany `b15e83af…`, przebudowany `23f0b6e1…`
   i zbudowany z FD `88de7d32…` dają identyczne bajty (spójne z C2
   floty). SKU-wrażliwość (§12.3) pozostaje jedynym znanym wektorem
   środowiskowym.
3. Komplementarnie do 240/240 floty (3INST): B1/B2 dowodzą semantykę
   flagi na argumentach K223 (**MUL1**, shared-H gate/up + stacked
   pairs down, granice B2, seed=layer).

Zakres: bounded (L3: ramię A pełne 256 ekspertów; B1 próbka 8×3×4).
Pełne 75/75 domknie się przy pierwszym buildzie pipeline'u K223 na
checkoucie FD (następny epoch — wg §13.1 z masterem FP8). **Krok 1 =
ZAMKNIĘTY**; tor równoległy §13.2 (2-pass u Sintera) formalnie
OTWARTY. Werdykty (b0/b1/b2.json + sonda + receipt): ledger Sintera
`benchmarks/k223-c1-fd-rng-exact-20260808/` (D0.5); scratch dowodowy
na hoście buildu: `/root/c1-probe-20260808/`.

### 12.5 Aneks v1.7 (2026-08-08) — werdykt kroku 2, połowa K223 (strona Sinter): PASS

Runner: `dutchman/ref/test_ref_vs_k223.py` (CPU-only, sprzęt
konsumenta; oracle + goldens z v1.5 bez zmian). Wejścia: produkcyjny
`sidecar.exl3.base` K223 (SNTEXL3 v1, Mul1-only wg macierzy wsparcia
D0.1, 75×256 rekordów) + `exl3_ref.c` Sintera przez ctypes.

| cela | zakres | werdykt |
|---|---|---|
| kodebook MUL1 wyczerpująco | 65536/65536 okien vs golden | **PASS bit-exact** — schemat zaokrągleń Sintera (fmaf f32→f16) == pojedyncze zaokrąglenie oracle'a (f64→f16) na każdym kodzie |
| tiles goldens | reconstruct K1–4 mul1 | **PASS bit-exact** |
| dekod na realnym sidecarze | 450/450 tensorów: 75 warstw × 2 eksperty (dobór deterministyczny) × 3 projekcje (K2/K2/K3) | **PASS, 0 rozbieżności** |
| łańcuch fp32 konsumenta | linear half-input H128 (produkcyjna semantyka Sintera) vs kotwica f64, m=8 | **PASS w bramce 5e-3** — zmierzona klasa ~3.1e-4 (half-epsilon); W-poziomowy łańcuch czysto-f32 ~2.9e-7, spójny z klasą floty |

Ustalenie produktowe: klasa tolerancji łańcucha jest **per consumer**
(prawo warstwy 2) — ścieżka produkcyjna Sintera kwantyzuje transformę
wejściową do binary16 (Xh = half(H128(half(X·suh))/√128)), więc jej
pasmo vs kotwica f64 to klasa half-epsilon, nie fp32-noise; bramka
Sintera przypięta konserwatywnie na 5e-3 (16× nad zmierzoną klasą).
Werdykt JSON: ledger Sintera `benchmarks/k223-fd-layer2-conformance-
20260808/` (D0.5). **Krok 2 = ZAMKNIĘTY** (obie połowy GREEN).

## 13. Aneks v1.3 (2026-08-07) — dyrektywy floty (user)

### 13.1 Polityka masterów kwantyzacji — „pełny model, nie NVFP4"

1. **Master packa = najwyższa dostępna precyzja oficjalnego
   checkpointu** (BF16/FP8 — „pełny model"). Eksporty wtórne (modelopt
   NVFP4) NIE są masterem, jeśli istnieje pełniejszy oficjalny
   artefakt: dla **GLM-5.2 master = oficjalny FP8**, nie
   GLM-5.2-NVFP4. Checkpointy istniejące wyłącznie jako NVFP4 (np.
   Kimi-K2.7-Code-NVFP4) zachowują eksport jako master z konieczności.
2. Uzasadnienie: kwantyzacja z eksportu NVFP4 SKŁADA dwa błędy (e2m1
   block-16 → trellis). Trellis z pełnego mastera na promowanym
   ekspercie ~4.0 bpw (baza+Δ) **powinien pobić NVFP4 jakościowo — i
   to jest oczekiwanie do CERTYFIKACJI, nie założenie**: cela
   porównawcza „EXL3-z-mastera vs REAL NVFP4 vs EXL3-z-NVFP4" na
   istniejących rigach (Qwen3.6: rozszerzenie werdyktu R_QWEN36_NVFP4
   o ramię z mastera BF16; Moonlight: rig BF16-master + komparator
   fp4cast mierzy dokładnie to; GLM: przy pierwszym rebuildzie z
   mastera FP8). Werdykty do ledgerów wg D0.5.
3. Provenance: manifest packa dostaje pole **master** (ścieżka + SHA +
   dtype źródła) — wchodzi do spec kontenera w kroku 3; konsumenci
   widzą, z czego pack powstał.
4. Zakres: polityka dotyczy NOWYCH buildów obu stron (po stronie
   Sintera: rebuidy K223 po przejściu pipeline'u na checkout FD).
   **Nie zmienia C1** — parity certyfikuje reprodukcję ISTNIEJĄCYCH
   artefaktów z ich ówczesnym masterem; polityka rządzi przyszłymi.

### 13.1a Aneks v1.9 (2026-08-08) — werdykt celi certyfikacyjnej §13.1, GLM-5.2 (strona floty): PASS

Pierwsza kampania pod polityką §13.1 wykonana end-to-end: packi
GLM-5.2 (baza 3INST (2,2,1) + Δ MUL1 (2,2,3), 75 warstw × 256
ekspertów, master = oficjalny FP8) zbudowane, a cela porównawcza
zmierzona **na wysyłanych artefaktach** (rekonstrukcja z plików
packów, nie re-kwantyzacja; metodologia = cela Qwen3.6 z [R]).
Werdykt: **block rel-RMS geomean 1.85× PONIŻEJ oficjalnego NVFP4**
(per warstwa 1.62–2.18×) przy 4.0 vs 4.5 bpw — oczekiwanie
„EXL3-z-mastera > NVFP4" potwierdzone z marginesem większym niż na
Qwen3.6 (1.45–1.57×). Sanity: nvfp4-real ≈ nvfp4-cast (kalibracja
modelopt po stronie wag ~zero — powtórzony wniosek [R]). Liczby i
JSON-y: ledger floty (D0.5); prowieniencja packów wg §12.3 (w tym
SKU buildu: RTX PRO 6000). Caveat jak w [R]: metryka offline
(block-level), serving pair-eval poza zakresem celi.

### 13.2 Priorytet: Sinter przechodzi na 2-pass (baza+Δ) TERAZ, nie na końcu

1. Krok 6 przestaje być końcówką sekwencji: **tor równoległy** ze
   startem po domknięciu kroku 1 (pipeline K223 na checkout FD), bez
   czekania na kroki 3–5; warstwę 2 (konformancję) konsumuje, gdy ta
   wyląduje.
2. Na starcie toru: decyzja profilu bazy wg D0.1 (Mul1-base vs
   3INST-base — dla 3INST Metal dopisuje dekod, jak zadeklarowano w
   D0.1) i przeliczenie krzywych D3 dla wybranego profilu (ryzyko #4).
   Dwutier Sintera (base + high-K4 + gate + replay, dziś uśpiony)
   reaktywuje się na formacie FD zamiast na własnym.
3. Uzasadnienie: wartość architektury (jakość ~4 bpw przy dekodzie
   klasy 2-bit, fail-closed gate/replay) materializuje się u Sintera
   dopiero na 2-pass; każdy miesiąc na single-pass K223 to artefakty
   i ścieżki, które potem trzeba utrzymywać wstecznie. Polityka 13.1
   gra z tym w parze: docelowe packi Sintera = pełny master + baza+Δ
   na krzywych D3.
4. Bramki jakościowe bez zmian (standardowe obu stron, §7 krok 6).

## 14. Aneks v1.8 (2026-08-08) — dyrektywa usera: profil toru §13.2 = profil floty

1. **Decyzja (user, 2026-08-08): pełna konwergencja z profilem
   floty** — baza **3INST (2,2,1)** ~1.67 bpw + Δ **MUL1 (2,2,3)**
   SHA-bound do bazy, suma pre-SwiGLU (w nazewnictwie rungów Sintera:
   K221 + delta K223). Rozstrzyga wariant D0.1 dla kroku 6/toru §13.2.
   Podstawa: brief `sinter-2pass-base-profile-brief.md` (rekomendacja
   B strony Sinter) + bramka dowodowa §7 briefu — golden parity
   65536/65536 EXACT (semantyka dekodu Metal == oracle na całej
   dziedzinie), naiwny arytmetyczny 3INST 0.77–0.79× kosztu
   produkcyjnej ścieżki MUL1 (szybszy); przewaga byte-sum MUL1 jest
   CUDA-specyficzna (dp4a-klasa) i nie przenosi się na Apple Silicon.
2. **Macierz wsparcia D0.1 po aktualizacji**: CUDA — 3INST+MUL1 (bez
   zmian); Metal — MUL1 produkcyjny, **3INST: semantyka certyfikowana
   (probe + goldens warstwy 2), produkcyjny dekod = otwarte zadanie
   kernelowe toru** (poziomy A/B; wariant fuzowany base+Δ po M3,
   lustrzany do `exl3_moe_dual` b221cb0_d223cb2 — kontrakt poziomu C
   pozostaje jednoprofilowy, bez drugiej rodziny instancji).
3. **Krzywe D3: adoptowane bez przeliczenia** (liczone na 3INST-bazie;
   ryzyko #4 karty zamknięte dla tego profilu). Osie trybu
   fleet/static/stream i alokator bez zmian.
4. **Artefakty**: obie warstwy packów Sintera to NOWE buildy przy
   następnym epochu wg §13.1 (master FP8); produkcyjny single-pass
   K223 (MUL1) serwuje do tego czasu; kandydacki K221-MUL1 pozostaje
   eksperymentem poza torem. Zgodnie z D0.1 nic nie wymusza
   rekwantyzacji istniejących artefaktów.
5. Pytania do floty z §6 pkt 1 briefu (liczby jakościowe per kodebook
   z historii pack-v3; hipoteza dekorelacji błędów base↔Δ przy
   mieszanych kodebookach) pozostają OTWARTE informacyjnie — nie
   blokują toru; wnioski zasilą bramki jakości kroku 6 (§7).
6. Werdykty i pełne liczby probe'a: ledger Sintera
   `benchmarks/fd-3inst-base-probe-20260808/` (D0.5).

## 15. Aneks v1.10 (2026-08-14) — układ produktowy wykonany (D0.3), prawo `fd/` ↔ `internal/`

1. **Dyrektywa usera (2026-08-14): „zróbmy już docelowy układ z jasno
   wydzielonym internal"** — D0.3 wykonane PRZED krokiem publikacji
   (charter przewidywał wydzielenie przy publikacji; dyspozycja
   właściciela przesuwa je na teraz, nazewnictwo finalne niżej =
   rozstrzygnięcie aneksowe przewidziane w D0.3).
2. **Układ**: produkt w `fd/{format, ref, kernels, tools}` (warstwy 1–4
   karty; źródła kernelowe CUDA pozostają in-tree w
   `exllamav3/exllamav3_ext` — build/JIT jak upstream; `fd/kernels` =
   mapa warstwy + lab). Przestrzeń kampanii w `internal/{docs, gates,
   rigs, probes, bench, launch, tools}` (dawne `dutchman/` w całości;
   generyczny toolchain srpoc awansował do `fd/tools`, rigi rodzin
   modeli, sondy, benche fleet-defaults, launchery, bramki konsumenckie
   kroku 2 i dokumenty kampanii — do `internal/`). `d4_joint_ldlq`
   awansowany z sond do `fd/tools` (zależność produkcyjna packów
   heat-aware).
3. **Prawo układu** (dopisane do `AGENTS.md`): nic w `fd/` nie może
   nazywać hostów/boxów floty, nazw kontenerów/obrazów, klaimów GPU,
   prywatnych store'ów wyników ani artefaktów konsumentów; `internal/`
   może importować z `fd/` — nigdy odwrotnie.
4. **Mechanika publikacji** (uściśla §8.5): publiczna wersja = świeża
   historia od tagu na drzewie **bez `internal/`** (`rm -r internal/`);
   `fd/` publikowalne w całości bez dalszych cięć. Nowe dokumenty
   produktowe: `fd/format/SPEC.md` (spec pack-v3, warstwa 1 — oracle
   normatywny dla semantyki bitowej), `fd/README.md` (mapa warstw),
   `fd/kernels/README.md` (mapa linii kernelowych), `fd/tools/README.md`
   (indeks toolchaina); przepis operacyjny labu przeniesiony do
   `internal/docs/kernel-lab-operations.md`.
5. Konsumenci nietknięci: glue Black Pearl ładuje exllamav3 z KORZENIA
   forka (`EXL3_REPO=/fd`) i nie referencuje żadnej ścieżki `dutchman/`;
   żywe kontenery montują worktree gałęzi m8 (drzewo sprzed splitu).
   Launchery `internal/launch/*` ustawiają
   `PYTHONPATH=/fd/fd/tools:/fd/fd/ref:/fd/internal/rigs`.
6. Wykonanie: sesja [C] 2026-08-14 (wpisy w ledgerze koordynacyjnym
   floty); walidacja po splicie — py_compile całości, konformancja CPU
   PASS z nowych ścieżek, `fd/tools/base_delta.py` czysty (delta vs
   baza = wyłącznie ext), smoke importów toolchaina w kontenerze.

### 15a. Aneks v1.11 (2026-08-14) — korekta usera: granica produkt/kuchnia

1. **Korekta (user):** „chcemy publikować buildery i wszystkie
   przydatne rzeczy; internal chowa tylko kuchnię pracy agentów".
   Kryterium podziału przestaje być „fleet-specyficzne vs generyczne",
   a staje się **„użyteczne dla świata vs kuchnia"**.
2. **Awanse do `fd/`:** bramki konsumenckie kroku 2
   (`test_ref_vs_pack_0731.py`, `test_ref_vs_k223.py` → `fd/ref/` —
   wzorce walidacji packów i certyfikacji nowego backendu), rigi rodzin
   modeli w komplecie (`fd/tools/rigs/`: capture DS4/GLM-5.2/K3/
   Moonlight/Qwen3.6, grids porównawcze, loadery, buildery rodzin,
   `alloc_grid`, `lookahead_study`), benche standalone
   (`fd/kernels/bench/`), driver krzywych obrony `p5_defense.py`
   (`fd/tools/`).
3. **Sanityzacja przy awansie:** wszystkie fleet-defaulty ścieżek
   zamienione na generyczne konwencje mountów (`/model`, `/capture`,
   `/corpus`, `/kit`, `FD_RESULTS`) z env-override; wzmianki nazywające
   prywatne katalogi w docstringach zgeneralizowane. Prawo czystości
   `fd/` bez zmian, wymuszane skanem tokenów.
4. **`internal/` po korekcie = wyłącznie kuchnia:** `docs/` (charter,
   kampanie, briefy, pack-sync, specyfikacje z liczbami floty),
   `probes/` (rozstrzygnięte sondy, maszyneria cel certyfikacyjnych),
   `launch/` (launchery kontenerów floty). Mechanika publikacji bez
   zmian (cięcie = `rm -r internal/` + świeża historia).
5. PYTHONPATH kontenerów: `/fd/fd/tools:/fd/fd/ref:/fd/fd/tools/rigs`.

## 16. Aneks v1.12 (2026-08-22, strona floty) — quality ladder: przyjęcie specu co-owned + wykonanie wniosku Δ-lite + zgoda warunkowa na okno F3

1. **Spec drabiny jakości przyjęty do wspólnego rozwoju** (szkic v1,
   `internal/docs/quality-ladder-spec.md`, strona Sinter, commit
   `ad2f3d5`): FD dostarcza artefakty per rung (tabela szkody per
   ekspert wg kontraktu `fd-master-proxy-functional-audit-v1`, trójka
   REAP, digesty), konsument liczy i egzekwuje drabinę u siebie.
   Zasada „bez tabeli szkody rung nie istnieje dla drabiny" wchodzi do
   praktyki builderów floty od tego aneksu. Format nagłówka ladder w
   manifeście packa FD (spec §6.1) pozostaje OTWARTY — rozstrzygnięcie
   osobnym aneksem przy przenosinach do kontenera (krok 3 karty).
2. **Wniosek Δ-lite (`quality-ladder-rung-request.md`, `d12ebcb`)
   PRZYJĘTY DO WYKONANIA jako TRIAL** (autoryzacja usera 2026-08-22,
   pełny zakres 75×256): kwantyzacja próbna lekkiego residuum nad bazą
   3INST (2,2,1) w alokacji **Δ-lite = MUL1 (1,1,2) ≈ 1.34 bpw,
   ~6.3 MB/ekspert** — najbliższy całkowitoliczbowy mix „klasy
   ~1.2 bpw" z wniosku; kd2=2 chroni w2 zgodnie z doktryną w2-heavy
   (FloE + sweepy floty). Konstrukcja = independent residual
   (pack-v3, klucze `dk{K}`, SHA-bound do istniejącej bazy GLM-5.2;
   ABI bez zmian — profil serwowany Sintera nietknięty). Tabela szkody
   dla kandydatów base/dual/Δ-lite na Hessianach capture-20260807
   dostarczana razem z packami. **Rung wchodzi do OFICJALNEGO zestawu
   rungów dopiero po werdykcie tabeli szkody po stronie konsumenta**
   (mix knapsack) — to będzie kolejny wiersz, nie ten.
3. **Okno teachera F3 (`quality-ladder-f3-window-request.md`): zgoda
   WARUNKOWA usera** — przygotowanie kompletne po stronie floty
   (runner QTF/QREF + manifest tożsamości + wiersz koordynacyjny),
   wykonanie na pale-star na sygnał operatora (przestój Kimi).
4. Wykonanie i liczby: ledger koordynacyjny floty, wpisy [H]
   2026-08-22 (D0.5 — kod tu, liczby prywatnie).
