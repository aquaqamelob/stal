# Dział: tożsamości (`stal.tozsamosci`)

Kod kolegi z repo SteelVision (`main/tozsamosci.py`), przeniesiony **bez zmian w logice** — zmienione tylko
importy (`from ..druzyny.dane import ...`). Opis poniżej to jego dokumentacja.

Wejście: folder wyniku działu drużyny (`MOT_with_team.txt` + `teams_report.json`), wynik w jego podfolderze:

```bash
python -m stal.tozsamosci.tozsamosci --res <film>/druzyny          # -> <film>/druzyny/tozsamosci/
```

Oceny człowieka (`<res>/etykiety/tozsamosci.csv`) robiło się w aplikacji Streamlit kolegi — aplikacji tu nie ma,
plik można przygotować ręcznie (format w `tozsamosci.py`, funkcja wczytująca oceny); bez niego wszystko działa.

## Tozsamosci (`tozsamosci.py`) — 28.10.2026, poziom 1

Cel docelowy: statystyki per zawodnik. Tracker gubi zawodnika na chwile i nadaje mu nowe ID; tu
kawalki torow sa laczone w tozsamosci (`gid`), gdy zawodnik pojawia sie tam, gdzie zniknal.
**Wolimy nie polaczyc niz polaczyc zle** (zle polaczenie = dwaj zawodnicy dziela statystyki).

```bash
python tozsamosci.py --res analizy/<analiza>      # wyniki w <res>/tozsamosci/
```

Bezpieczenstwo: czyta `MOT_with_team.txt` i niczego nie nadpisuje. `id` z trackera zostaje (etykiety
zdarzen sa przypiete do `od_id`/`do_id`), `teams.py` i `podania.py` bez zmian i nie uzywaja `gid`.
W aplikacji krok uruchamiany na koncu, wiec jego blad nie blokuje druzyn ani podan. Przed zapisem
sprawdzane niezmienniki (te same wiersze wejscia; kazda detekcja ma `gid`; zaden `gid` nie ma dwoch
detekcji w klatce; `gid` ma jedna druzyne; kawalki „inny” nie laczone) — naruszenie = nic nie zapisane.

Jak to dziala:
1. **Kawalki** — track ciety na zmianie druzyny A<->B (zamiana ID w trackerze, wykrywana przez
   `teams.py`) i na skoku pozycji miedzy detekcjami A/B (zamiana ID w tej samej druzynie). Pojedyncze
   detekcje „inny” w srodku tracku (np. limit 11) nie tna. U „innych” skoki pomijane — na `stal25m`
   wszystkie 25 skokow to lawka/sedzia, ktorym ramka zmienia wysokosc.
2. **Ruch kamery** — mediana przesuniecia ramek miedzy klatkami (bez wideo); pozycje w „panoramie”.
3. **Kandydaci** — ta sama druzyna, przerwa <= 2 s, oba kawalki >= 5 detekcji, podobna wysokosc ramki;
   koszt = odleglosc przewidywanych pozycji (ekstrapolacja predkosci z obu stron) / promien
   0.6 + 1.5 * przerwa[s] (w wysokosciach zawodnika). Kandydat tylko przy koszcie <= 1.
4. **Przydzial** — algorytm wegierski per druzyna.
5. **Ostroznosc** — gdy inny kandydat (dla tego konca albo poczatku) ma koszt < 2 * koszt + 0.15,
   laczenie jest `niejednoznaczne` i NIE jest robione. `tlok` = ilu innych zawodnikow stoi blizej niz
   1 wysokosc w chwili znikniecia/pojawienia sie (do przegladu w pierwszej kolejnosci).

Wyniki: `MOT_with_gid.txt` (wejscie + kolumna `gid`), `kawalki.csv`, `polaczenia.csv` (z kosztami),
`raport.json`, `podglad/` (paski i klipy dla aplikacji).

W aplikacji: zakladka **Tozsamosci** — kazde laczenie jako pasek (3 kadry przed zniknieciem w
czerwonej ramce | 3 kadry po pojawieniu sie w zielonej) i klip od ~1.5 s przed do ~1.5 s po (kadr
podaza za zawodnikiem). Ocena „ta sama osoba / rozne osoby / nie wiem” trafia do
`etykiety/tozsamosci.csv`; z niej precyzja laczen i ile odrzuconych niejednoznacznych bylo dobrych.

Wyniki 28.10 (cale mecze, aktualny `teams.py`, testy w scratchpadzie):

| mecz | A: tory >= 1 s -> tozsamosci | B: tory >= 1 s -> tozsamosci | polaczone / niejednoznaczne | polowa detekcji w torach dluzszych niz (A, B) |
|---|---|---|---|---|
| `filmik` | 10 -> 10 | 10 -> 10 | 0 / 0 | bez zmian (20 s, brak przerw) |
| `film0` | 23 -> 18 | 29 -> 22 | 12 / 0 | 193 -> 297 s, 188 -> 298 s |
| `stal25m` | 19 -> 15 | 23 -> 22 | 5 / 0 | bez zmian (~305 s) |
| `stal10minut` | 39 -> 30 | 60 -> 53 | 20 / 6 | 307 -> 425 s, 150 -> 176 s |

Obserwacje (obejrzane paski/klipy, ~10 laczen):
- Najczestszy przypadek to **rozplatanie zamian ID w trackerze miedzy druzynami**: tracker zamienia
  niebieskiego z zolto-czerwonym (np. `stal10minut` 8<->108 ok. kl. 3709-3741), `teams.py` tnie tory, a
  menedzer laczy je „na krzyz” — wyglada poprawnie.
- Pierwsze/ostatnie klatki kawalka po zamianie ID czesto pokazuja jeszcze drugiego zawodnika (miejsce
  ciecia jest przyblizone) — dlatego pasek pokazuje tez kadry 0.4 i 0.8 s dalej.
- W zbitkach (mur `stal10minut` kl. ~12000 i ~16000, zbiorka `film0` kl. ~5150-5310) laczenia sa
  niesprawdzalne nawet z bliska — tam ocena „nie wiem”, a jesli okaza sie bledne: odrzucac przy `tlok` >= 5.
- Wiekszosc przerw jest dluzsza niz 2 s (zawodnik poza kadrem): na `stal10minut` tylko 48 ze 115 koncow
  kawalkow A/B ma jakiegokolwiek kandydata w 2 s. To poziom 2 (poza kadrem) — jeszcze nie robiony.
- Wczesniejszy szacunek „~200 miejsc do sklejenia” byl zawyzony: liczyl ciecia na pojedynczych
  detekcjach „inny”, ktore teraz nie tna tracku.

**Nie zweryfikowane recznie** — precyzja laczen nieznana do czasu ocen w zakladce Tozsamosci.

### Tozsamosci: przeglad wszystkich laczen + poziom 2 (`tozsamosci.py`)

Obejrzane wszystkie 43 laczenia poziomu 1 (12 `film0`, 5 `stal25m`, 26 `stal10minut`). Poza tlokiem
(mur, zbiorki) wszystkie wygladaja poprawnie; w tloku czesc jest nierozstrzygalna nawet z bliska.
Poziom 1 **bez zmian** (te same polaczenia).

Nowe:
- **Poziom 2** — przerwy 2-30 s (zawodnik zgubiony w tloku albo chwile za kadrem). Laczy cale lancuchy
  z poziomu 1 (>= 1 s), gdy zawodnik pojawia sie blisko miejsca znikniecia: promien 1.5 + 0.5/s, max 6
  wysokosci. Kandydaci tylko sposrod lancuchow juz zakonczonych (zawodnik widoczny w tym czasie pod innym
  numerem nie moze byc tym, ktory wraca). Ta sama ostroznosc co na poziomie 1, plus: **nie laczymy w tloku
  > 3 i gdy koniec/poczatek kawalka ma koszulke rywala >= 30%** — na obrazie wszystkie watpliwe laczenia
  poziomu 2 mialy jedno z tych dwoch.
- Kolumna `obcy_kolor` — udzial koszulki rywala (`team_raw` z `teams.py`, przed wygladzeniem) w 15
  skrajnych detekcjach kawalka. Wysoki = koniec kawalka lezy juz na innym zawodniku (zamiana ID w tlumie).
- Kafelki paska nie znieksztalcaja sie przy krawedzi obrazu.

| mecz | A: tory >= 1 s -> tozsamosci | B: tory >= 1 s -> tozsamosci | poziom 2: polaczone / odrzucone |
|---|---|---|---|
| `film0` | 23 -> 15 (bylo 18) | 29 -> 19 (bylo 22) | 6 / 6 |
| `stal25m` | 19 -> 12 (bylo 15) | 23 -> 19 (bylo 22) | 6 / 2 |
| `stal10minut` | 39 -> 25 (bylo 30) | 60 -> 51 (bylo 53) | 7 / 41 |

Wszystkie 19 polaczen poziomu 2 obejrzane po zmianach — bez widocznych bledow.

### Wykrywacz murow / zbitek (`tozsamosci.py`)

Przy stalych fragmentach (mur przy rzucie wolnym, tlok w polu karnym przy roznym) tracker myli numery.
Wykrywanie bez wideo, z MOT: co 3 klatki grupa zawodnikow polaczonych odlegloscia < 0.9 wysokosci;
>= 6 osob przez >= 3 s (przerwy < 1 s wypelniane) = mur / zbitka. Wynik: `tozsamosci/mury.csv`,
`raport.json` -> `mury`. Obejrzane wszystkie wykrycia: `stal10minut` 7 (mur 6:25-6:48 z 15 osobami w
rzedzie, reszta tlok w polu karnym), `film0` 2 (2:40-3:13), `filmik` i `stal25m` 0 — bez falszywych.

Reguła: polaczenie, ktorego koniec albo poczatek lezy w murze, robimy tylko gdy na koncu i poczatku toru
nie widac koszulki rywala (`obcy_kolor` < 0.3). Pierwsza wersja blokowala wszystko w murze — oceny
uzytkownika na `stal10minut` (13 ocen): z 7 zablokowanych 4 "ta sama osoba", 3 "nie wiem" (te 3 mialy
koszulke rywala >= 30%), 0 "rozne osoby". Uwaga: regula dostrojona czesciowo na tych samych ocenach.
Teraz blokuje 3 polaczenia na `stal10minut` i 2 na `film0` (splatane, obejrzane wczesniej).

### Oceny czlowieka zmieniaja wynik

`etykiety/tozsamosci.csv` jest czytany przez `tozsamosci.py`: "ta sama osoba" wymusza polaczenie
(zawodnik odzyskuje numer), "rozne osoby" je blokuje, "nie wiem" nic. Konflikty (kawalek z dwoma
nastepnikami) rozstrzygane na korzysc czlowieka. Nowe kolumny `polaczenia.csv`: `decyzja_systemu`
(co zdecydowal program — do mierzenia zgodnosci), `status` (wynik koncowy), `powod` (dlaczego program nie
polaczyl), `zrodlo`, `ocena`. `raport.json` -> `etapy`: liczba tozsamosci >= 1 s po kolejnych krokach
(tracker, poziom 1, poziom 1+2, po ocenach). Test: oceny "ta sama osoba" dla 3 zablokowanych polaczen
-> A 19 -> 17 tozsamosci; niezmienniki przechodza.
