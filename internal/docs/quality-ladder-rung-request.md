# WNIOSEK: rung Δ-lite dla epoki FD dual GLM-5.2 (Sinter → FD,
# 2026-08-22)

Status: AKTYWNY wniosek konsumenta (Sinter, Metal/128 GB). Podstawa:
`quality-ladder-spec.md` §4 (standard co-owned; commit `ad2f3d5`).
Tryb per kontrakt: zmiana zestawu rungów packa = aneks charteru +
wiersz ledgera; ten dokument jest treścią wiersza.

## Co zamawiamy

1. **Próbna kwantyzacja lekkiego residuum nad base 3INST** (K1/K2/K2,
   1.677 bpw): klasa ~1.2 bpw, ~5.66 MB/ekspert. Dzisiejszy jedyny
   rung Δ to Mul1 K2/K2/K3 = 2.344 bpw / 11.06 MB/ekspert.
2. **OBOWIĄZKOWO tabelę szkody per ekspert vs master FP8** dla nowego
   rungu — kontrakt `fd-master-proxy-functional-audit-v1` (gate/up:
   `tr(ΔHΔᵀ)` na Hessianach capture epoki; down wagowo; format =
   report.json audytu funkcyjnego, jak `funct-b-20260813`). Bez tej
   tabeli rung NIE ISTNIEJE dla drabiny (spec §1) — prosimy nie
   wysyłać samych packów.
3. Zakres wystarczający na werdykt: pełne 75×256 (preferowane; na
   sprzęcie audytu funkcyjnego to była noc na CPU) albo stratyfikowane
   ≥8 warstw × 256 z deklaracją warstw.

## Po co (liczby z zamrożonej drabiny Sintera)

- On-par-NVFP4 w proxy na istniejących rungach: 163.9 GB (@prune ≤1%)
  … 111.3 GB (@≤5%) — **nie mieści się w budżecie eksperckim jednego
  128 GB Maca (92.9–101.7 GB zależnie od kontekstu)**.
- Δ-lite w dolnym ograniczeniu (nierealne pełne zachowanie zysku):
  ~105 GB @≤3% (wciąż ~5 GB za dużo @32K) i ~90 GB @≤5% (mieści się
  nawet @131K).
- **Twardy próg czystego Δ-lite: rung musi zachowywać ≥~0.78 zysku
  funkcyjnego per ekspert** (on-par wymaga odzyskania 77.6–77.8%
  całego zysku dual na ocalałych) — przy połowie bitów to ostre
  wymaganie; realistycznie rung wejdzie jako składnik MIXU dwóch
  szczebli (knapsack po tabelach szkody: ciężkie Δ na czubku
  rankingu, lite na ogonie zbioru on-par). Werdykt należy do tabeli
  szkody, nie do tego rachunku.

## Co po naszej stronie już stoi

Builder drabiny (`exl3_tritier_membership.py build --ladder` /
`plan --level`), loader/atestacja runtime z odmową-menu operatora
(`SINTER_EXL3_TRITIER_LEVEL`), zamrożone artefakty rodzin ≤1%/≤2% z
digestami; rozszerzenie multi-rung ma miejsce w formacie (poziom =
prefix per rung). Po dostawie tabeli szkody liczymy krzywą mixu
lokalnie i wracamy z wierszem wynikowym.

## Kontakt zwrotny

Wiersz zwrotny w ledgerze + artefakty (pack próbny dowolnej szerokości
warstw + report.json + digesty). Pytania do formatu: spec §1/§6.
