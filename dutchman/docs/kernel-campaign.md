# Kampania kernelowa FD — abordaż exl3 (v1, 2026-08-03, [R])

Dyrektywa usera: robimy poprawnie i **unbiased** — (1) bug w exl3 →
naprawa w forku + **PR do upstreamu**; (2) co naturalnie serwingowe →
po stronie Moet/BP; (3) nowy/lepszy kernel, który logicznie należy do
exl3 → **orzemy `exllamav3_ext` w forku bez skrępowania — po to jest
hardfork**. Flip reżimu dystrybucji (pierwsza zmiana ext) jest
świadomą decyzją kampanii: ogłoszenie w `UPSTREAM.md` przy pierwszym
commicie toru 1, od tego momentu ext buduje się z forka (operacyjnie
zero zmiany — serving i tak JIT-uje z forka przez `exl3_import`).

Styl: old school. Każda zmiana kernela ma liczby before/after w
commicie, parity gate na realnych packach i przejrzany SASS głównej
pętli. Plan → pomiar → cięcie.

## Stan wejściowy (zmierzone, R_EXL3_KERNEL_ANATOMY_2026-08-03)

| fakt | liczba |
|---|---|
| mgemm koszt stały (pociąg barier grid-wide, in-kernel) | 8.2 µs @ zero pracy; 14–16 µs @ bszm=1 |
| krok warstwy 6×mgemm @M=1 | 147 µs → sufit MoE-only 158 tok/s (43L) |
| CUDA-graf na kroku | −2.5% (koszt w kernelu, nie w launchu CPU) |
| pasmo efektywne @bszm=6 | 26–47% peaku DRAM |
| batched dispatch (Moet, `849d7c67b`) | 1.12–1.44× @ m=4–64; m=1 bit-exact |
| patologia single-B (K2, 3INST) | 382 µs (MUL1: 7 µs; forced: 23–51 µs) |
| fp16-acc HMMA @m=1 (+14% wg upstreamu na GA10x) | bramkowane `__CUDA_ARCH__ == 860` |
| `exl3_moe` (fuzowany FFN, bariery per-group, ticket scheduler) | build-matrix TYLKO cb1/cb2 — baza 3INST wykluczona; brak planu Δ |

Arsenał: **cubit** (assembler/disassembler SM120, auto-scheduler z
modelem latencji per pipe, round-trip bit-exact, patch nvcc-cubinów,
`--frozen` do ręcznego schedulingu; pinned w MANIFEST kernels/),
**blackwell-isa** (baza ISA: 1994 formy instrukcji + metadane
schedulingu), **kernels/ vLLM-Moet** (kultura MANIFEST + gen-sondy +
op-checki; precedens quintal `moe_w4q_mm`: dwuplanowy dekod +6–11%
kosztu), harness srpoc (parity na realnych packach 0731).

Nadrzędny cel liczbowy kampanii: krok warstwy MoE @M=1
**147 µs → ≤60 µs** (sufit MoE-only ≥ 380 tok/s), C=8 agg ≥ 3× stanu
sprzed batcha, prefill bez pętli per token end-to-end.

## Tor 0 — HARNESS: systemowe wytwarzanie i optymalizacja kerneli

Nowy katalog w forku: `dutchman/kernels/lab/` (kod w forku, WYNIKI w
vLLM-Moet `internal/exl3-sr-poc/results/kernels/` — kontrakt bez
zmian). Składniki, wszystkie uruchamialne w kontenerze v024 przez
`launch/run_container.sh`:

1. **`bench_kernels.py`** — jedyny słuszny mikrobench: CUDA-events,
   warmup ≥100 / iters ≥500, kształty KANONICZNE zamrożone w kodzie
   (decode M=1 top-6 DS4 H=4096/I=2048; batch M∈{4,8,16,64}; prefill
   chunk 2048; rungi bazy (2,2,1)/(2,2,2) i Δ (2,2,3); oba kodebooki
   3INST/MUL1). Emisja JSON: {git_sha, gpu, kernel, shape, µs,
   GB/s_eff, %peak, launch_cfg}. Jeden format dla mgemm / exl3_moe /
   wariantów SASS.
2. **`parity_kernels.py`** — bramki poprawności, w kolejności:
   (a) referencja łańcuchowa `reconstruct → had_r_128 → hgemm →
   had_r_128` (wzorzec bench_gemm), (b) klasy tolerancji: **bit-exact**
   dla zmian czysto dyspozycyjnych, **≤2e-3 rel** dla zmian geometrii
   launchu (inny podział k-slice'ów = inna kolejność sum), **band vs
   fp32** dla zmian akumulacji (H_ACC), (c) guardy: NaN scan, stride-0
   /alias trap (lekcja `.contiguous()` z 849d7c67b), niekontiguous
   wejścia, (d) test na REALNYCH packach 0731 (wzorzec
   test_moe_w2_exl3_delta: baza w13k2+w2k1 + Δ(2,2,3) + realny router).
3. **`perfgate.py`** — bramka regresji: porównanie JSON-a z baseline
   ostatniego zielonego commita; FAIL przy >3% na kształcie
   kanonicznym; historia per commit = perf-ledger (append-only).
4. **`sassdiff.sh`** — `cuobjdump -sass` / `cubit disassemble` zrzut
   głównej pętli per wariant, diff między commitami, instruction
   accounting (ISSUE slots na kafelek 16×16; budżet stylem quintal:
   dekod fuzowany ≤ +15% instrukcji vs pojedynczy strumień).
5. **`ncu.sh` / `nsys.sh`** — protokół profilowy: SpeedOfLight,
   MemoryWorkloadAnalysis, stalle schedulera (barrier,
   short_scoreboard, wait), LaunchStats; nsys na treny launchy
   (dyspozycja end-to-end).
6. **Konwencje**: liczby before/after w treści KAŻDEGO commita
   kernelowego (kultura MANIFEST.md); definicja DONE = parity green +
   perfgate green + sassdiff przejrzany; wpis do anatomii przy każdej
   zmianie sufitu.

## Tor 1 — łatki in-ext + PRy upstream (otwarcie; tu następuje flip)

| # | zmiana | walidacja | upstream |
|---|---|---|---|
| 1.1 | **H_ACC dla sm_120** (fp16-acc @m≤16 w gemm_inner; konsumencki Blackwell ma tę samą ekonomię half-rate fp32-acc co GA10x) | band vs fp32 (upstream raportował ~1% RMS, poniżej szumu kwantyzacji) + bench decode | PR |
| 1.2 | **dziura autotune (K2, cb0)**: root-cause w `select_exl3_gemm_kernel`/`coop_autotune` (dlaczego cache wybiera konfig 382 µs, gdy forced daje 23–51 µs, a klasa gemv 7–12 µs) | bench: 382 → ≤25 µs; parity bit-exact | PR + issue z liczbami |
| 1.3 | **eligibility gemv dla cb0-K2** (jeśli nie pokryte przez 1.2) | parity + bench | PR |

Serving floty tych ścieżek nie używa (mgemm) — tor 1 to głównie
higiena ekosystemu i dowód dobrej woli przed PR-ami toru 2.

## Tor 2 — `exl3_moe` pierwszorzędną ścieżką serwującą (rdzeń abordażu)

Fuzowany kernel warstwy istnieje w upstreamie i ma WŁAŚCIWĄ
architekturę (bariery per-group zamiast grid-wide, ticketowy
scheduler ekspertów, SwiGLU in-kernel, token-sorted batch przez
`expert_count`/`token_sorted`/`weight_sorted`, per-projekcyjne
K_gate/K_up/K_down i per-projekcyjne flagi kodebooka). Braki są
konkretne i policzalne:

| # | krok | szczegół | bramka GO |
|---|---|---|---|
| 2.0 | recon + baseline | pełna lektura kernel/launcher; bench AS-IS na MUL1 (mamy realne strumienie Δ!) vs 6×mgemm | liczby na stole |
| 2.1 | **cb0/3INST w build-matrix** | `comp_units/exl3_moe_inst_k{1..4}_cb0.cu` + tabele instancji (setup.py łyka przez os.walk; JIT tak samo) | parity vs mgemm na packach bazy 0731 |
| 2.2 | **dwuplanowość (D2 w ext)** | drugi zestaw ptr-tables + K per strumień + suma pre-SwiGLU (semantyka unified: gate per para) + wagi w2 per strumień; bufory temp ×2 — pilnować occupancy | koszt promowanego eksperta 2.0× → ≤1.2× w kernelu; parity unified |
| 2.3 | batch end-to-end | dyspozycja Moet sortuje po ekspertach (wzorzec FusedMoE) i woła exl3_moe raz per warstwę | C-sweep: C=8 ≥ 3× stanu sprzed 849d7c67b |
| 2.4 | graph capture | sprawdzić wsparcie `Graph*` dla exl3_moe (wzorzec exl3_gemm_gr); dodać jeśli brak | boot z graphs green |
| 2.5 | integracja | `moe_w2_exl3.py`: ścieżka exl3_moe za env-flagą → A/B protokołem P6 (parowane GSM8K/GPQA vs kotwica) → default | jakość in-band, krok ≤60 µs @M=1 |
| 2.6 | upstream PR | cb0 + poprawki batch/graph (dwuplanowość zostaje w forku — specyficzna dla pack-v3) | — |

## Tor 3 — SASS deep-dive (cubit × blackwell-isa), gdzie C++ się kończy

| # | krok | szczegół |
|---|---|---|
| 3.0 | **sonda budżetu dekodu** | wzorzec `gen_moe_w4q_probe`, ale dla trellisa: sekwencja LDG.64 okna + IMAD/LOP3 (hash 3INST/MUL1) + HFMA2 wpleciona w kwadrat HMMA — teoretyczny sufit instrukcyjny per kafelek; DECYZJA DANYMI: ile exl3_moe (CUDA C++) zostawia na stole |
| 3.1 | ręczny SASS wariant | jeśli 3.0 pokaże >20% na stole: fuzowany kernel w SASS (cubit asm + auto-scheduler jako start, `--frozen` do ręcznych poprawek schedulingu wg tabel latencji blackwell-isa). Dual-track uczciwy: **C++ w ext (ekosystem), SASS w kernels/ floty (serving)** — ten sam harness, te same bramki |
| 3.2 | patch-mode | `cubit patch` na nvcc-cubinie ext-owego exl3_moe jako TANIA droga pośrednia: ręczne poprawki gorącej pętli bez przepisywania kernela |

## Tor 4 — pętla zamykająca

Po każdym torze: re-profil komórki (P6 + C-sweep + drabinka tok/s),
aktualizacja R_EXL3_KERNEL_ANATOMY, decyzja następnego kroku danymi.
Kampania kończy się, gdy krok warstwy osiągnie budżet ALBO dane
pokażą, że wąskie gardło wyszło poza MoE-GEMM (wtedy nowa anatomia).

## Sekwencja / wysiłek / ryzyka

- Sekwencja: 0 → 1 → 2 (rdzeń) → 3 za wynikami sondy 3.0; tor 4
  wpleciony. Boot-cert batcha dyspozycji (849d7c67b) najlepiej wziąć
  jako pierwszy pomiar torem 0 (baseline e2e przed kernelami).
- Wysiłek: tor 0 = 1 sesja; tor 1 = 1–2 sesje (+PRy); tor 2 = 2–4
  sesje; tor 3 = sonda 1 sesja, SASS kernel = dni (mamy assembler,
  scheduler i precedens quintala).
- Ryzyka nazwane: koop-launch × CUDA-graphs w exl3_moe (2.4);
  occupancy przy podwójnych buforach temp (2.2); determinizm
  redukcji przy zmianie geometrii (klasy tolerancji w parity);
  dryf autotune-cache między GPU (bench zawsze raportuje launch_cfg);
  równoległe sesje na boxie — klaimy GPU przez ledger, kontenery
  `r-*` z sufiksem zadania.
