# Quality ladder — uwspólniony standard budżet→jakość dla packów FD
# (szkic v1, 2026-08-22)

Cel (kierunek usera 2026-08-22, sesja Sinter): odpowiednik alokatora
D3, ale na osi JAKOŚCI — gdy deployment ma budżet X GB (VRAM na Black
Pearl, RAM na Sinter), ma być wiadomo bez zgadywania: jaki poziom
jakości się mieści, ile brakuje do poziomu wyżej i jakie są opcje
(drugi node, niższy kontekst, niższy poziom, wniosek o nowy rung).
Spec jest co-owned (charter D0.6/§11): FD dostarcza artefakty per
rung, konsument liczy i egzekwuje drabinę u siebie. Zmiana formatu
packa przechodzi przez aneks charteru + wiersz ledgera.

Pierwsza implementacja referencyjna: Sinter (Metal), epoka FD dual —
builder `tools/exl3_tritier_membership.py` (`build --ladder`,
`plan`/`plan --level`), design
`docs/EXL3_FD_QUALITY_LADDER_DESIGN_2026-08-22.md` (formuły §1a,
kontrakt resolvera §2.3). Rola sygnałów zgodna z werdyktem read-inu
REAP floty i audytem funkcyjnym: freq/masa → rezydencja, `reap_sum` →
prune, zmierzony zysk funkcyjny → alokacja jakości (Ê anty-koreluje
z zyskiem promocji, Spearman med −0.35 — reap NIE jest sygnałem high).

## 1. Artefakty, które pack MUSI dostarczyć per rung

| artefakt | kontrakt | rola |
|---|---|---|
| tabela szkody per ekspert | `fd-master-proxy-functional-audit-v1`: per (warstwa, ekspert) `fun_X = sqrt(Σ_{gate,up} tr(Δ H Δᵀ) / Σ tr(W_ref H W_refᵀ))`, Δ = kandydat − dequant(master FP8), H = E[xxᵀ] z capture epoki; down_proj wagowo (poza fun) | ranking high, kotwice, krzywa poziomów |
| trójka REAP korpusu kalibracji | `count` / `.w` (Σg) / `.r` (Σ g·‖f‖₂) w formacie kanału usage | wagi częstości poolingu, sygnał prune |
| digesty całości | manifest per plik + sha w nagłówkach artefaktów drabiny | proweniencja fail-closed |

Bez tabeli szkody rung NIE ISTNIEJE dla drabiny — deployment nie ma
prawa zgadywać zysku. Kotwica NVFP4 (lub inna referencyjna kwantyzacja
odniesienia) wchodzi do tabeli jako trzeci kandydat obok base/dual.

## 2. Rachunek drabiny (kanon; implementacja referencyjna w Sinterze)

1. Waluta poolingu: `pooled² = Σ_e c_e·fun_e² / Σ_e c_e` (c = count
   z zamrożonej trójki; uniwersum = ocalali po prune).
2. Ranking high: `gain_e = c_e·(fun_base,e² − fun_dual,e²)` malejąco —
   zamrożony w artefakcie membership (sekcja `[high]`).
3. Prune: `reap_sum` rosnąco z capem per warstwa (naiwny próg globalny
   wycina całe płytkie warstwy) i sufitem masy kontrybucji; osobna
   waluta (masa %), koszt tokenowy kalibrowany w F3 konsumenta.
4. Poziomy: minimalne prefixy rankingu domykające 50%/85%/100% luki
   energii low→NVFP4 (`L50/L85/L100`) + `LMAX`; siatka pooled(k) co
   krok. Poziomy i siatka są ZAMRAŻANE w nagłówku artefaktu membership
   (digesty maski/cut nietknięte — loader konsumenta bez zmian).
5. Resolver (consumer-side): budżet→poziom (adnotacja cutu z bound
   fail-safe) i poziom→budżet (delta/base/total + fits). Poziom
   nieosiągalny ⇒ jawna odmowa z menu operatora: (a) drugi node /
   PP2, (b) niższy kontekst (podać max ctx poziomu), (c) niższy
   poziom, (d) wiersz ledgera o lżejszy rung. Zero adaptacji od
   ambient stanu — wybór poziomu jest jawnym parametrem startu
   (determinizm/ABBA po stronie konsumenta).
6. Multi-rung (rozszerzenie): poziom = prefix PER RUNG; przy >1 rungu
   wybór per ekspert to knapsack po tabelach szkody (ciężki rung na
   czubku rankingu, lekki na ogonie). Nesting per rung zostaje.

## 3. Zmierzony przykład (GLM-5.2, epoka FD dual, audyt 2026-08-13/14)

Kotwice pooled (count-weighted, 75×256 vs dequant FP8): base 0.1595 /
dual 0.0468 / NVFP4 0.0874. Minima on-par (L100) per rodzina prune:

| prune (masa:cap) | base GB | Δ on-par | total | RAM-only 128 GB? |
|---|---|---|---|---|
| ≤1%:64 | 103.0 | 60.9 (5506 exp = 42.3% ocalałych) | **163.9** | nie |
| ≤2%:32 | 88.1 | 52.8 (4777) | **140.9** | nie |
| ≤3%:32 | 80.0 | 48.7 (4405) | **128.7** | nie |
| ≤5%:32 | 68.7 | 42.6 (3853) | **111.3** | nie (budżet 92.9–101.7) |

Zweryfikowana pozycja PROFILU SERWOWANEGO Sintera (≤1% + Δ 12 GB =
1081 ekspertów, cut `4678d8498f09`): pooled 0.1338 = **44.9% luki,
1.53× błędu NVFP4 — NIE on-par**. Historyczne umocowanie: 12 GB było
jawnie „punktem startowym siatki, nie rekomendacją" (design F4 §9.3);
wyliczonym na on-par configiem był statyczny profil A tri-tier
(42.3% ocalałych ≈ 61 GB Δ, ~164 GB wag → PP2), a krzywa profilu B
mówiła wprost: 48 GB domyka 85% luki, resztę miał kupić cienki gate
F4.3. Werdykt RAM-only: na rungach base 1.677 + Δ 2.344 bpw on-par
nie mieści się na jednym 128 GB (wyjścia: PP2 2×128, rung Δ-lite,
box 192 GB).

Artefakty referencyjne (Sinter, frozen inputs capture-20260807 +
funct-b-20260813): `membership-pp1-ladder-20260822.tritier`
(`9b1131a96159`), `membership-prune2cap32-ladder-20260822.tritier`
(`5e5e0c85b4a7`).

## 4. Pierwszy wniosek do FD: rung Δ-lite (z tabelą szkody)

Prośba: kwantyzacja próbna lekkiego residuum nad base 3INST
(klasa ~1.2 bpw, ~5.66 MB/ekspert; dzisiejsze Δ = 2.344 bpw,
11.06 MB) + tabela szkody per ekspert wg §1. Rachunek brzegowy
(dolne ograniczenie przy nierealnym pełnym zachowaniu zysku):
on-par @≤3% ~105 GB (wciąż ~5 GB ponad budżet Sintera @32K),
@≤5% ~90 GB (mieści się nawet @131K). Twardy próg czystego Δ-lite:
on-par wymaga odzyskania ~78% całego zysku dual na ocalałych, więc
rung musi zachowywać ≥~0.78 zysku per ekspert — inaczej jest
składnikiem mixu (§2.6). Werdykt należy do tabeli szkody, nie do
tego rachunku.

## 5. Bramki (per deployment, zanim poziom trafi do produkcji)

1. Model-free: determinizm buildera/resolvera, nesting, fail-closed
   artefaktów (Sinter: GREEN 2026-08-22, w make test razem z nogą
   parity loadera C na manifeście z drabiną).
2. **F3 tokenowe**: teacher-forced logity mastera FP8 na zamrożonej
   trajektorii konsumenta (KLD/flipy per token) per poziom + cela
   `pruned-only` (kalibracja waluty prune; 1–2% masy = 16–23%
   selekcji do renormalizacji) + okno needle/retrieval. Lekcja
   unieważnionej macierzy F4.2 obowiązuje: referencją werdyktów
   jakości jest WYŁĄCZNIE master FP8, nigdy inna kwantyzacja.
3. Transfer gate: częstości korpusu floty vs ruch konsumenta
   (rozjazd > progu ⇒ rewizja rankingów przed promocją).
4. Perf/serwowalność per poziom po stronie konsumenta (ABBA,
   smoke/baterie — wzór PP1.4 Sintera).

## 6. Otwarte

1. Format nagłówka ladder w manifeście packa FD (dziś: nagłówek
   membership Sintera; do aneksu charteru przy przenosinach do
   formatu packa).
2. Nazwy/progi poziomów po F3 (koszt tokenowy zamiast okrągłych
   ułamków luki; waluta prune w nazwie poziomu).
3. Multi-rung knapsack: dokładny kształt rozszerzenia sekcji [high]
   (prefix per rung vs jawna lista (ekspert, rung)).
4. Black Pearl: mapowanie na Δ-pool/gate (mode-5 pager) — po ich
   stronie, spec tylko wymusza artefakty §1.
