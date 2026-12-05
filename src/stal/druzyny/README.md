# Dział: drużyny (`stal.druzyny`)

Kod kolegi z repo SteelVision (`main/teams.py`, `ocena.py`, `dane.py`), przeniesiony **bez zmian w logice** —
zmienione tylko importy na pakietowe (`from .dane import ...`). Opis poniżej to jego dokumentacja.

W v2 wejściem jest `tory.txt` z McByte (`mot/`), wynik w `<film>/druzyny/`:

```bash
python -m stal.druzyny.teams --video film.mp4 --mot <film>/mot/tory.txt --out <film>/druzyny --preview-seconds -1
python -m stal.druzyny.ocena --video film.mp4 --res <film>/druzyny        # mozaiki A / B / inny do obejrzenia
```

Konwencja klatek się zgadza: klatka MOT 0 = klatka filmu 0 (tak samo jak `tory.txt` w v2).
Sędziowie, liniowi, bramkarze, ławka -> `team = -1` („inny”) — tak odrzucamy sędziów kolorem, po trackingu.
Ze zmianą `teams.py` uważaj: testy regresji kolegi (wzorce na materiałach z jego dysku) zostały w SteelVision.

## Druzyny (`teams.py`)

```bash
cd /home/qb/STAL/main
source .venv/bin/activate   # venv z requirements.txt (patrz "Dla zespolu")
python teams.py --video ../materialy/stal10minut/stal10minut.mp4 \
                --mot   ../materialy/stal10minut/mot_2026_07_27_18_30_25.txt \
                --out   wyniki_stal10minut
```

Najwazniejsze opcje:

| opcja | znaczenie |
|---|---|
| `--start 1800 --duration 300` | tylko fragment: 5 min od 30. minuty (numeracja klatek w wyjsciu bez zmian) |
| `--preview-seconds 60` | dlugosc wideo podgladu (0 = caly fragment, -1 = bez wideo) |
| `--preview-start 120` | od ktorej sekundy zaczac podglad (domyslnie = `--start`) |
| `--show-raw` | na podgladzie dopisuje surowa klasyfikacje, gdy rozni sie od wygladzonej |
| `--frame-offset -1` | gdy MOT numeruje klatki od 1 (domyslnie: klatka MOT 0 = klatka wideo 0) |
| `--max-frame N` | szybki test na poczatku filmu |
| `--k 6`, `--sample-frames 400`, `--window 25` | strojenie (zwykle niepotrzebne) |

## Wyjscie (`--out`)

- `MOT_with_team.txt` — MOT + 11. kolumna `team` (ten sam format co w starych wersjach, wiec stary kod posiadania/podan go czyta).
- `team_detections.csv` — `frame,id,team,team_raw,conf` (team_raw = przed wygladzeniem).
- `teams_report.json` — statystyki: udzialy, srednio na klatke, wykryte kolory druzyn, zmiany druzyny w trackach.
- `teams_preview.mp4` — wideo do oceny wzrokowej. Ramka w kolorze druzyny, szara + `?` = inny. Legenda z licznikami w rogu.

## Jak to dziala

1. **Trawa** — dominujacy odcien boiska i typowa jasnosc trawy z probki klatek; piksele trawy sa
   wycinane z cropow. Wyjatek: gdy >= 25% wycinka ma odcien trawy, ale jest wyraznie jasniejsze od
   trawy i nasycone (S >= 60), to jest koszulka w kolorze trawy (limonkowi sedziowie, bramkarz) — te
   piksele zostaja. Wczesniej taka koszulka znikala pod maska i sedzia trafial do druzyny.
2. **Cechy** — histogram koloru (Lab a/b + jasnosc) koszulki i (slabiej) spodenek.
3. **Uczenie druzyn** — KMeans (k=6) na ~8 tys. detekcji z calego filmu. Najwiekszy klaster = A,
   najwiekszy wyraznie rozny = B, klastry blisko A/B dolaczaja do nich (inne odcienie tej samej koszulki),
   reszta = inny (sedziowie, bramkarze, lawka).
4. **Klasyfikacja kazdej detekcji osobno** — najblizszy wzorzec + odrzucanie niepewnych.
5. **Wygladzanie** — glosowanie w oknie +/-25 klatek wzdluz tracku. Zamiana ID w trackerze
   daje zmiane druzyny w polowie tracku zamiast "szarej strefy".
6. **Kontrola** — max 11 na druzyne na klatke; nadmiar (najmniej pewne) -> -1.

## Wyniki testow (19.10.2026)

| film | A / B / inny na klatke | klatki z >11 w druzynie | nieprzypisane detekcje |
|---|---|---|---|
| `filmik` (zolci vs niebiescy, 20 s) | 10.0 / 9.98 / 1.9 | 0% | 8.7% (bramkarz, trener, sedzia) |
| `stal25m` (czerwoni vs biali, 5 min) | 9.8 / 10.0 / 2.8 | 0% (stara wersja: 42%) | 12.4% (2 bramkarzy, sedziowie, lawka) |
| `stal10minut` (blekitni vs zolto-czerwoni, 10 min, MOT 848 ID) | 9.8 / 9.6 / 2.2 | 0% | 10.1% (bramkarze, sedziowie, liniowi) |
| `film0` (czerwono-biali vs biali, 5 min, MOT 61 ID, limonkowi sedziowie) | 9.6 / 9.8 / 2.3 | 0% | 10.6% (sedziowie, bramkarze) |

Zmiana 19.10 (maska trawy + k=6), porownanie z poprzednia wersja: filmik, stal25m, stal10minut
99.8-99.9% detekcji bez zmian, 0 zamian A<->B. film0: limonkowi sedziowie (glowny i liniowi) z 85% na
98% "inny", bramkarz w blekitnym z 77% na 90%, klatki z 11 osobami w druzynie 17.6% -> 4.9%.
Uwaga: k=5 po zmianie maski nie wystarczalo — na stal25m sedzia w limonce dostal wlasny klaster
i zabraklo klastra na lawke rezerwowych, ktora wpadla do bialych.

`stal10minut`: MOT mocno poszatkowany (848 ID, mediana tracku = 1 klatka), ale 99.6% detekcji
lezy w trackach >= 25 klatek. 24 tracki zmieniaja druzyne — sprawdzone wzrokowo, to zamiany ID
w trackerze (glownie mur przy rzucie wolnym, klatki ~11800-12150), a nie bledy przypisania.
Jedyny podejrzany odcinek (klatki 7175-7545, B ~ 0) to zmiana kadru — druzyna B jest poza obrazem.
Wygladzanie odwraca A<->B tylko w 0.04% detekcji.

Losowe probki z kazdej klasy sprawdzone wzrokowo — bez pomylek A/B. Wynik stabilny przy zmianie
probki uczacej i k (99.8% zgodnosci).

## Ocena wyniku (`ocena.py`)

Brak recznie oznaczonych danych, wiec ocena jest polautomatyczna:

```bash
python ocena.py --video ../materialy/stal10minut/stal10minut.mp4 --res wyniki_stal10minut
```

Zapisuje do `<res>/ocena/`:
- `ocena.txt` / `ocena.json` — rozklad A/B/inny na klatke, srednie na minute, podejrzane odcinki
  (druzyna <= 2 zawodnikow przez >= 30 klatek), tracki zmieniajace druzyne.
- `mozaika_A.png`, `mozaika_B.png`, `mozaika_inny.png` — losowe wycinki; w A i B powinien byc tylko jeden kolor koszulki.
- `mozaika_zmiany.png` — wiersz = track, 4 wycinki przed i 4 po zmianie druzyny (inne koszulki = poprawnie obsluzona zamiana ID).
- `klatka_*.jpg` (rownomiernie z filmu) i `podejrzana_*.jpg` (srodek kazdego podejrzanego odcinka).

Po kazdej zmianie w `teams.py`: uruchom `teams.py` i `ocena.py` na wszystkich trzech filmach.

## Znane ograniczenia / dalsze kroki

- Bramkarze i sedziowie = -1 (tymczasowo). Bramkarza mozna pozniej przypisac do druzyny po pozycji (blizej wlasnej bramki).
- Gdy w tlumie dwa bboxy na siebie nachodza, crop miesza kolory — takie detekcje czesto trafiaja do -1.
- Koszulka w kolorze trawy, ale ciemniejsza od niej (np. ciemnozielona), dalej moze znikac pod maska.
- Bez homografii: pozycje w pikselach, metry z wysokości ramek. W v2 jest `calib.npz` — można to zastąpić
  (`stal.wspolne.homografia`), ale to zmiana logiki, więc najpierw ustalić z autorem.
