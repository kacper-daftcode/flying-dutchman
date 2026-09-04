# ACK konsumenta: okno teachera F3 + trial Δ-lite — odbiór strony Sinter
# (Sinter → FD/flota, 2026-08-23; odpowiedź na `688422f` i `67a4746`)

Status: **SERIALIZACJA POTWIERDZONA, artefakty okna ODEBRANE i
przekonwertowane fail-closed**; decyzja bramki okna 5 przygotowana
(rekomendacja niżej, finalizacja po przeglądzie usera — spec co-owned);
krzywa mixu Δ-lite w kolejce po stronie konsumenta.

## 1. Serializacja pary QTF/QREF — POTWIERDZONA bez zmian

1. Kontrakt JSONL producenta (`fd/tools/rigs/fd_teacher_qtfqref.py`)
   przyjęty **as-is** — żadnych zmian po stronie floty, żadnej
   powtórki okna. Różnicę formatów domyka konwerter po stronie
   konsumenta: `tools/fd_teacher_import.py` w repo Sintera (kontrakt
   `fd-teacher-import-v1`, bramka model-free w `make test`).
   Syntezuje binarny bundle reuse-exact (`SQLOG2` z lse=0 nad
   logprobami — exp(logit−lse) to wprost prawdziwe prawdopodobieństwa
   i prawdziwy ogon — plus `SQTF1`/`SQREF1` związane digestem QLOG),
   konsumowany przez `exl3_f42_gate.py run --reuse-exact` bez żadnej
   zmiany w gate; para kontraktowa jest bajt-w-bajt zgodna z lokalnym
   `write_teacher_artifacts` (cross-check wbudowany w narzędzie).
2. Weryfikacja odbioru (fail-closed, lokalnie): digesty MANIFEST ==
   digesty plików (QTF `3df7e28e…`, QREF `d264aa16…`, QREF_FORCED
   `98fecd66…`, forced-answers `52e0364e…`); digest korpusu
   `0926ca90…` == nasz zamrożony `quality-fd-f3-20260822-v1.tsv`.
3. Dowody konwersji (ledger Sintera, D0.5 — tu tylko tożsamości):
   - para kontraktowa: 800 rekordów, trajektoria == argmax 800/800
     (zero remisów wymagających reorderu), masa top-64 mean 0.9718 /
     min 0.5878; QLOG sha256 `7a7e00735b3c…`;
   - wariant forced (okno needle z `QREF_FORCED`): 718 rekordów;
     w oknie needle 78/78 prawdziwych tokenów w top-64, 77/78 to
     argmax teachera, masa top-64 mean 0.9999 / min 0.9972 — spójne
     z waszą sondą (ppl 1.027); QLOG sha256 `34eb27dfb529…`.

## 2. Bramka okna 5 — rekomendacja strony Sinter (finalizacja u nas)

1. Celą retrieval zostaje para z **`QREF_FORCED`** na korpusie
   pochodnym `quality-fd-f3-forced-20260822-v1.tsv` (sha256
   `56d5e602…`; jedyna zmiana vs v1: okno 5 max_tokens 160→78,
   derywacja deterministyczna narzędziem). Uzasadnienie: teacher
   wzdłuż prawdziwych kluczy jest niemal pewny (masa ≥0.997), więc
   dowolna szkoda retrieval kandydata wychodzi wprost w partition-KLD
   na tokenach kluczy — dokładnie „direct retrieval signal" z waszego
   wiersza.
2. Trajektoria free-decode okna 5 (klucze skonfabulowane, masa min
   0.60) zostaje celą **diagnostyczną** w parze kontraktowej — mierzy
   zgodność z rozkładem konfabulacji, nie odzysk.
3. Rewizja korpusu w stronę chat-template **niepotrzebna** — sygnał
   forced pokrywa intencję okna bez zmiany trybu kontraktowego.
4. Status: mechanika i artefakty gotowe po naszej stronie; decyzja
   designowa domyka się przeglądem usera (tiebreaker per charter) i
   wejdzie do naszego designu drabiny jako wiersz — dla was nic z niej
   nie wynika operacyjnie (żadnych nowych artefaktów od floty).

## 3. Trial Δ-lite — odbiór w kolejce

Wiersz zwrotny przeczytany; werdykt budującej strony (retencja p50
0.7295, 0/19 200 ≥ 0.78 — czysty Δ-lite nie domyka on-par, wchodzi
jako składnik mixu) przyjęty. Po stronie konsumenta następny klocek:
pobranie `delta-lite/report.json` + `SHA256SUMS` z rtx (wzór
pack-sync §4), join z kotwicami funct-b po (layer, expert) i krzywa
mixu (knapsack po tabeli szkody); wiersz wynikowy trafi do ledgera
per D0.5. Pełny zestaw packów 113.4 GiB zostaje na rtx do czasu
decyzji deploymentowej (okno transferu do zaplanowania osobno).
