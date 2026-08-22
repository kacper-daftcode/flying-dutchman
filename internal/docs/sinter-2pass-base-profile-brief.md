# Brief strony Sinter — profil bazy toru §13.2: Mul1-base vs 3INST-base (2026-08-08)

Status: **ROZSTRZYGNIĘTE dyrektywą usera 2026-08-08 — aneks v1.8
karty (§14): baza 3INST (2,2,1) + Δ MUL1 (2,2,3), pełna konwergencja
z profilem floty.** Poniżej zapis negocjacyjny: wycena obu opcji,
rekomendacja strony Sinter i bramka dowodowa (wykonana, werdykt GO —
§7). Liczby Sintera pochodzą z ledgera Sintera (D0.5); liczby floty
cytowane z karty §2.

## 1. Przedmiot decyzji

Tor §13.2 (2-pass base+Δ+gate+replay u Sintera na formacie FD) wymaga
wyboru **kodebooka BAZY**. Poza sporem: Δ pozostaje **MUL1 (2,2,3)**
(prawo pack-v3 floty; rungi = nasz produkcyjny K223), profil rungów
bazy **(2,2,1)** wspólny dla obu opcji (rungi = nasz kandydacki K221),
suma base+Δ pre-SwiGLU, master wg §13.1 (FP8).

## 2. Opcje

### A — Mul1-base

| aspekt | stan |
|---|---|
| stack Metal | bez zmian: nasze kernele są Mul1-only — stała kodebooka inlinowana w 4 produkcyjnych kernelach (`exl3_metal{,_decode_fast,_full_n16,_wide}.h`), ścieżki M1 SWAR eksploatują strukturę byte-sum MUL1 |
| artefakty | ścieżka kandydacka K221 (Mul1 (2,2,1)) istnieje end-to-end (receipt aggregate + packer + tryb `candidate-k221`) — gotowy prototyp formatu bazy |
| koszt | **krzywe D3 floty nie przenoszą się** (liczone na 3INST — ryzyko #4 karty): przeliczenie quality-grid per K-mix na rigach floty = praca i GPU-czas floty, do wyceny w ich ledgerze |
| niewiadoma | para Mul1-base+Mul1-Δ nie ma odpowiednika w pomiarach floty (podatek 2-pass +12–14% block-RMS mierzony na 3INST-base+MUL1-Δ); macierz wsparcia D0.1 zostaje asymetryczna (profil bazy per konsument) |

### B — 3INST-base

| aspekt | stan |
|---|---|
| konwergencja | wspólny profil bazy z flotą (packi 0731 = 3INST (2,2,1)): krzywe D3 od razu, porównywalność jakości pack-w-pack, jeden tor certyfikacji bazy |
| konformancja | **pre-zmitygowana**: goldens warstwy 2 pokrywają 3INST WYCZERPUJĄCO (65536/65536 okien + tiles K1–4), runner K223 (`test_ref_vs_k223.py`) rozszerza się o cele 3INST trywialnie; bramka parity Metal↔oracle gotowa od dziś (hook w `make test` Sintera) |
| koszt | dekod 3INST w Metalu, zakres realny: (i) funkcja kodebooka w 4 produkcyjnych kernelach — arytmetycznie porównywalna z MUL1 (LCG mult+add, lop3-mask, half add vs mult, byte-sum, hFMA); (ii) ścieżki M1 SWAR/halfdot są MUL1-specyficzne → dla 3INST najpierw wariant naiwny; floor wydajności = LUT 65536×f16 (infrastruktura pomiarowa LUT istnieje: `m1_lut`/`m1_small_lut` benche) |
| ryzyko | klasa wydajności dekodu 3INST na Metalu NIEZMIERZONA; baza jest ścieżką gorącą — regresja dekodu bazy uderza w każdy token (nasza luka do W2 zbita do ~2× na MUL1, 1.112 ms/warstwę @M=1 — tego nie wolno oddać) |

## 3. Asymetrie istotne dla wyboru

1. **Baza jest gorąca, Δ jest rzadka**: dekod bazy biegnie dla każdego
   eksperta zawsze; Δ tylko na promowanych. Wydajność dekodu bazy waży
   więcej niż wydajność Δ — dlatego niewiadoma perf w opcji B jest
   realnym ryzykiem, a nie detalem.
2. **Koszt opcji A jest cudzy** (przeliczenie D3 = rigi i czas floty),
   **koszt opcji B jest nasz** (kernel + probe). Governance: koszt
   cudzy wymaga zgody właściciela kosztu.
3. Żadna opcja nie wymusza rekwantyzacji istniejących artefaktów
   (D0.1); pierwszy build 2-pass to i tak nowy epoch (§13.1, FP8).
4. Dwutier Sintera (precision_pool/gate/replay) jest agnostyczny wobec
   kodebooka bazy — reaktywacja to polityka serwowania, nie format.

## 4. Rekomendacja strony Sinter

**Opcja B (3INST-base), warunkowo** — pod bramką dowodową przed
aneksem:

- **bounded probe dekodu 3INST na Metalu**: wariant naiwny w
  `decode_fast`/`full_n16` + floor LUT; parity vs goldens warstwy 2
  (cele 3INST istnieją); pomiar ms/warstwę @M=1 vs baseline Mul1
  1.112 ms.
- **kryterium GO (propozycja, do kalibracji przy probe): ≤1.3×
  Mul1 @M=1** — dekod bazy nie może skonsumować zysku architektury
  2-pass. FAIL ⇒ wraca opcja A z formalną wyceną przeliczenia D3
  po stronie floty.

Uzasadnienie: B kupuje konwergencję produktu (jeden profil bazy,
jedne krzywe, wspólna certyfikacja obu konsumentów), a jego koszt jest
lokalny, mierzalny i pre-zmitygowany konformancją warstwy 2. A
rozszczepia tożsamość produktu na dwa profile bazy i przenosi koszt na
flotę przy niewiadomej jakościowej (para Mul1+Mul1 bez pomiarów).

## 5. Elementy toru niezależne od decyzji A/B

1. Krzywe D3 dla wybranego profilu: adopcja (B) albo przeliczenie (A)
   — właścicielem tooling-u i werdyktu jest flota.
2. Semantyka sumy base+Δ (pre-SwiGLU) w naszym runtime — projektować
   RAZEM z kampanią M3 (two-phase + indirect dispatch); kontrakt
   poziomu C (DRAFT, §5 karty) dostaje z tego realne wymagania.
3. Reaktywacja dwutieru na formacie FD + projekt głowicy tras z
   wnioskami GF/lookahead (recall@24=0.918 floty; kandydat na głowicę
   tras ≥85% z handoffu E Sintera).
4. Prep §13.1 przed pierwszym buildem epochu: relacja naszego sealed
   BF16 teachera (`GLM-5.2-bf16-b4734de4`) do oficjalnego mastera FP8;
   pole `master` w prowieniencji packa (spec kontenera, krok 3).

## 6. Proponowany proces

1. Przegląd briefu przez flotę — stanowisko do kolumny aneksu
   (szczególnie: wycena przeliczenia D3 na wypadek opcji A; rationale
   historycznego wyboru 3INST-base+MUL1-Δ w pack-v3, jeśli w ledgerze
   floty są liczby jakościowe per kodebook — one mogą rozstrzygnąć
   szybciej niż probe).
2. Bounded probe (strona Sinter, jedna sesja robocza; werdykt do
   ledgera Sintera, PASS/FAIL do aneksu) — **wykonany, §7**.
3. Aneks decyzyjny karty: profil bazy + aktualizacja macierzy wsparcia
   D0.1 + otwarcie zadań D3 i zadań kernelowych wybranej opcji.

## 7. Werdykt bramki dowodowej (2026-08-08): GO — z nadwyżką

Probe wykonany tego samego dnia (ledger Sintera:
`benchmarks/fd-3inst-base-probe-20260808/`; harness = klon metodologii
benchu M1 LUT, scope surowy matmul M=1 full-N16, mediana z 7 próbek).
Warunek wstępny: tablica 3INST zbudowana na GPU porównana z golden
warstwy 2 (`codebook_3inst.npz` @ `b4b9a78`) — **65536/65536 EXACT**
(zero NaN-class): semantyka half add Metalu == pojedyncze zaokrąglenie
oracle'a na całej dziedzinie.

| kształt | koszt arith-3INST vs prod-MUL1 | koszt LUT-3INST | bramka |
|---|---|---|---|
| gate/up K2 6144×2048 | **0.79×** (szybszy) | 1.035× | GO |
| down K3 2048×6144 | **0.77×** (szybszy) | 1.036× | GO |

Ustalenie przewracające ostatni techniczny argument przeciw B:
**naiwny arytmetyczny dekod 3INST jest ~21–23% SZYBSZY od tuningowanej
produkcyjnej ścieżki MUL1 na Apple Silicon.** Przewaga MUL1 (byte-sum
= dp4a-klasa) jest CUDA-specyficzna; na Metalu byte-sum to łańcuch
4×(and/shift/add), a 3INST to mad + and + xor + darmowy bitcast half2
+ jeden half add. Zastrzeżenia zakresu (dekod-bound scope, K1
kodebook-ortogonalny, kompresja różnic w serwowaniu IO-bound) — w
receipcie ledgera.

Rekomendacja strony Sinter po bramce: **B (3INST-base) bez warunków
technicznych po stronie Metalu**. Otwarte pozostają wyłącznie pytania
z §6 pkt 1 do floty (rationale/liczby jakościowe per kodebook z
historii pack-v3; hipoteza dekorelacji błędów base↔Δ przy mieszanych
kodebookach).
