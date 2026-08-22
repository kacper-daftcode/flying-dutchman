# WNIOSEK: okno teachera FP8 na pale-star dla bramki F3 drabiny
# jakości GLM-5.2 FD dual (Sinter → FD, 2026-08-22)

Status: AKTYWNY wniosek konsumenta (Sinter, Metal/128 GB). Podstawa:
`quality-ladder-spec.md` §5.2 (werdykty tokenowe = wyłącznie
teacher-forced FP8; commit `ad2f3d5`) oraz wiersz F3 designu
base→delta po stronie Sintera (teacherem MUSI być master FP8;
referencja exact-NVFP4 jest dla jakości duala nieważna). Wykonanie
wymaga wiersza w ledgerze koordynacyjnym (vLLM-Moet `internal/`)
i zgody operatora na przestój Kimi na pale-star — ten dokument jest
treścią tego wiersza, wzorem wniosku Δ-lite
(`quality-ladder-rung-request.md`, `d12ebcb`).

## Co zamawiamy

1. **Jedno okno GPU na pale-star** (tor `fd-teacher`,
   `/root/k3-kernel-lab/fd-teacher/`; master FP8
   `/root/models/GLM-5.2-FP8`) produkujące PARĘ artefaktów teachera
   na zamrożonym korpusie F3:
   - **QTF** — zamrożona trajektoria free-decode teachera: 5 okien ×
     160 tokenów completion, greedy/temp=0 (wzór macierzy F4.2);
   - **QREF** — logity teachera wzdłuż DOKŁADNIE tej trajektorii,
     format top-64 partition per rekord (kontrakt
     `fd-dual-confidence-gate-kld-matrix-v1`; konsument
     `tools/exl3_f42_gate.py` Sintera przyjmuje zewnętrzną parę
     QTF/QREF przez env bez zmian kodu).
2. **Manifest tożsamości** obok artefaktów: digest checkpointu FP8,
   wersja/commit stacka fd-teacher, sha256 QTF/QREF, sha256 korpusu
   wejściowego (MUSI równać się digestowi niżej — inaczej para nie
   wiąże się z celami).

## Korpus (zamrożony, dołączony do tego repo)

`internal/corpora/quality-fd-f3-20260822-v1.tsv` — sha256
`0926ca909b22cfa933ef2ba1bfeba8245cd1f7b078005c15df2c3ee4e2c3e94e`,
60 311 B, format `sinter-quality-corpus-v1`
(`id<TAB>max_tokens<TAB>base64(prompt)`), 5 okien × 160 tok:

- okna 1–4 BAJT-W-BAJT z zamrożonego korpusu macierzy F4.2
  (`quality-fd-f42-20260812-v1.tsv`, sha256 `0e26829b3e84894b…`);
- okno 5 `f3-needle-retrieval` — NOWE okno needle/retrieval, którego
  brak nazwał design tri-tier/REAP §5.2 (kopiowanie rzadkiego
  identyfikatora z głębi promptu = worst-case spiczastego attention
  po prune): prompt ~3.2k tokenów, cztery jednowystąpieniowe klucze
  `sx_needle_vault{A..D}_<hex16>` na głębokościach 15/40/65/90%,
  zadanie końcowe = odzysk verbatim w kolejności; klucze
  deterministyczne (receptura w komentarzu korpusu).

## Po co (co odblokowuje)

Cele F3 per rodzina prune — `pruned-only` / `pruned+low` / `L50` /
`L85` / `L100` / `Lmax` — biegną LOKALNIE na Metalu Sintera
teacher-forced po QTF; KLD/flipy liczą się vs QREF. Okno teachera
jest JEDYNĄ zależnością fleet-side całej bramki. Werdykt F3:

1. nadaje poziomom drabiny jednostki tokenowe (dziś wszystkie linie
   resolvera drukują `metric=proxy production_eligible=0`);
2. kalibruje walutę prune (cela `pruned-only` = bramka nr 1 drabiny;
   13.7–29.8% selekcji routera idzie dziś w renormalizację);
3. daje tokenową kotwicę werdyktowi Δ-lite (wniosek `d12ebcb` —
   tabela szkody rungu wymaga progu w tokenach, nie w proxy).

## Rozmiar okna (mały)

Prefill 5 promptów ≈ 13k tokenów łącznie + 800 tokenów free-decode
+ drugi bieg po trajektorii z zapisem logitów top-64. Klasa
pojedynczych godzin z loadem modelu włącznie; artefakty wynikowe =
megabajty (QLOG 800 rekordów + tokeny QTF).

## Co po stronie Sintera już stoi

1. Korpus zamrożony; parity okien 1–4 i fail-closed load
   zweryfikowane loaderem `sinter_quality.load_corpus`.
2. Harness gotowy: `exl3_f42_gate.py` (`run`/`abba`/`verdict`/
   `selftest`), analiza kanoniczna z `sinter_quality`.
3. Membership manifesty rodzin prune z drabiną zamrożoną w nagłówku
   (builder `--ladder`): PP1 `9b1131a96159`, ≤2% `5e5e0c85b4a7`,
   ≤3% `c56477ad2b40`, ≤5% `d27e66670068`; loader C i żywa atestacja
   `[TRITIER-LADDER]` potwierdzona na sondach 2026-08-22.
4. Prereq numeryczny toru dual NAPRAWIONY (bramka null+K223 PASS
   bajt-w-bajt 2026-08-14; strict-IEEE default) — QLOG-i celi dual
   niosą pack, nie pipeline.
