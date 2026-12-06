# stal — analiza meczu Stali Rzeszów (gałąź v3)

Jeden pakiet `stal`, **każdy dział w osobnym folderze** (kod w `src/stal/<dział>/`, wyniki w `<film>/<dział>/` na Dysku):

| dział | folder | co robi | wynik |
|---|---|---|---|
| kalibracja | `src/stal/kalibracja/` | PnLCalib + stabilizacja PTZ (obrót i zoom na klatkę; pozycja jedna albo wolnozmienna dla drona) | `calib.npz` — homografia na każdą klatkę |
| zawodnicy | `src/stal/mot/` | YOLOX-X SportsMOT + **McByte z maskami SAM/Cutie + isolated**, w kawałkach ze wznawianiem | `tory.txt` (MOT) |
| drużyny | `src/stal/druzyny/` | drużyny po kolorze: A / B / inny (sędziowie, liniowi, bramkarze) — kod kolegi (SteelVision) | `MOT_with_team.txt`, `ocena/` |
| tożsamości | `src/stal/tozsamosci/` | sklejanie przerwanych torów w tożsamości (gid) — kod kolegi | `druzyny/tozsamosci/MOT_with_gid.txt` |
| piłka | `src/stal/pilka/` | YOLO `.engine` + tor z homografią | `tor_pilki.csv` |
| film | `src/stal/film/` | linie boiska z homografii + ramki z McByte (kolor drużyny, numer = tożsamość) + **minimapa w prawym górnym rogu** | `film.mp4`, `pozycje.csv` |
| wspólne | `src/stal/wspolne/` | odczyt/zapis wideo, homografia, linie boiska i minimapa, foldery wyników | — |

Kod żyje w pakiecie, notebooki tylko go instalują (pip z gita) i wywołują.

## v3 — tylko poprawki (względem v2)

Z pełnej połowy (45 min, A100) i przeglądu kodu; nowych funkcji brak.
- **Wersja w logach**: notatnik drukuje `stal.wersja()` (commit + wersje bibliotek); jest też w `tory_info.json`
  i `kalibracja/summary.txt` — wiadomo, który kod dał który wynik.
- **Przewijanie filmu skokiem**: `Wideo` przy przewinięciu o > 250 klatek skacze (`CAP_PROP_POS_FRAMES`) zamiast
  dekodować `grab()` każdą klatkę; skok sprawdzany po znaczniku czasu klatki, niezgodność albo zmienny fps =
  powrót do `grab()` (ten sam wynik). Dotyczy głównie procesów McByte w trybie równoległym: proces od 36. minuty
  tracił ~4.4 min na przewijanie. Bit w bit te same klatki (`tests/test_wideo.py`). Wyłączenie: `STAL_BEZ_SKOKU=1`.
- **Kalibracja — pozycja kamery (dron)**: `KAL_POZYCJA = 'auto'` liczy pozycję w oknach 60 s (start z mediany
  surowych pozycji PnLCalib) i używa jej, gdy kamera odchodzi > 0.5 m od jednej pozycji **i** błąd dopasowania
  klatek spada o ≥ 5%; inaczej jedna pozycja jak w v2. Tabela: `kalibracja/pozycja_okna.csv`. Na syntetycznym
  dronie (dryf 2.3 m / 10 min) błąd na murawie 0.10 → 0.02 m; 1 m błędu pozycji to przy 1080p do ~15–27 px
  przy bliższej linii bocznej (`tests/test_kalibracja_ptz.py`). Na prawdziwym meczu niesprawdzone.
- **Kalibracja — ogniskowa ≤ 0 / NaN** z surowej kalibracji odrzucana (wcześniej `RuntimeWarning` w `log` i cicho
  zepsute starty dopasowania).
- **Teleporty** (`stal.mot.diagnoza`): mediana pozycji 0.2 s przed vs po, skok > 1 m + 9 m/s · odstęp. Stara miara
  (`teleporty_v2`, 12 m/s na 3 klatkach) liczyła głównie drgania: 729 „zdarzeń” na syntetycznych torach bez
  żadnej zamiany, nowa 0; 10 zamian ID = 20 zdarzeń (`tests/test_diagnoza.py`). Zamian z sąsiadem bliżej
  niż ~3 m nie widzi.
- **Drobne**: procesy kalibracji CPU maks. 4 (8 było zajętych w 3–15%), pasek detekcji bez wygładzania
  (pokazywał 64 it/s przy 30 kl/s).

## Uruchomienie (Colab)

1. Colab → klucz (*Secrets*) → `GITHUB_TOKEN` = token GitHuba z dostępem do odczytu tego repo
   (fine-grained, *Contents: Read-only*), włącz „Notebook access”.
2. Otwórz **`notebooks/stal_v2.ipynb`** (Colab → File → Open notebook → GitHub → gałąź `v3`; nazwa pliku
   została z v2, notatnik instaluje kod z `v3`),
   Runtime → GPU, *Run all*. Ustawienia w komórce 1 (film, fragment `START_S`/`DL_S`, które działy liczyć).
3. Wyniki: `MyDrive/stal/wyniki/<film>[_od<start>s_<dł>s]/{kalibracja,mot,film}/`.

Każdy dział pomija to, co już policzone (`NADPISZ = False`), a długie etapy zapisują się w kawałkach:
detekcja co 60 s filmu, McByte co `KAWALEK_MIN` minut. Rozłączyło → *Run all* jeszcze raz.

Wagi (cache na Dysku, za pierwszym razem pobierane same):
`MyDrive/stal/weights/pnlcalib/SV_kp`, `SV_lines` (release PnLCalib v1.0.0) i
`MyDrive/stal/weights/yolox_x_sportsmot_best_ckpt.pth.tar` (Deep-EIoU, gdown).

Zmierzone na T4, 1 minuta filmu 1080p/30 fps: detekcja 4.5 min (6.6 kl/s), McByte z maskami ~14 min (2.2 kl/s).

### Przyspieszenia bez zmiany wyniku
- **Kawałki McByte równolegle** (`MCBYTE_ROWNOLEGLE`): każdy kawałek ma świeży tracker, więc kawałki są niezależne
  i można je liczyć w osobnych procesach na jednym GPU — wynik bit w bit ten sam co po kolei (`test_v2`).
  Ile procesów: ~5 GB GPU na proces (SAM + Cutie) i co najmniej 1 rdzeń CPU na proces; `'auto'` liczy to samo.
- **Pilnowanie OOM**: McByte przy braku pamięci GPU po cichu przechodzi na samo IoU. Każde takie zdarzenie
  jest liczone (`klatek_bez_masek_oom` w `tory_info.json`) i zgłaszane — wtedy mniej procesów.
- **Pomiar**: każdy kawałek wypisuje podział czasu (odczyt filmu / maski SAM+Cutie / reszta McByte), wnętrze
  masek (sieć Cutie / SAM / Cutie na CPU — maski 1080p) i użycie GPU. Najpierw patrz tu, potem przyspieszaj.
  Pomiar A100, 1 min stal10minut: maski 91% czasu, 6.4 kl/s, 3.6 GB na proces (bez masek 88 kl/s).
- **`'auto'` liczby procesów**: pamięć GPU / 5 GB, nie więcej niż rdzeni CPU i 4. Pomiar A100: 4 procesy razem
  10.1 kl/s (1 proces 6.4) przy GPU zajętym w 93% — więcej procesów nic nie daje, wąskie gardło to sieć Cutie (~65%).
- **Cutie w fp16** (`MCBYTE_CUTIE = {'cutie_use_amp': True}`, domyślnie w notebooku): 13.6 zamiast 10.1 kl/s
  (4 procesy, A100), IDF1 0.998 względem fp32 na tych samych kawałkach. Inne opcje biblioteki (`cutie_compile`,
  `cutie_channels_last`) — sprawdź `porownaj()` przed włączeniem (osobne pliki dzięki nazwie).
- **Detekcja**: dekodowanie i resize w wątku w tle (CPU liczy partię N+1, gdy GPU liczy N), normalizacja na GPU
  — wejście sieci bit w bit to samo (`test_detektor_preproc`). Log mówi, ile % czasu GPU czekało na klatki.
- **Kontrola**: `stal.mot.mcbyte.porownaj(A, B)` = IDF1 torów B względem A. Każde ustawienie zapisuje
  `tory_<wariant>_k<kawałek>s.txt`, więc można porównać np. kawałki 30 s z 2 min (`POROWNAJ_Z` w notebooku).

Granica kawałka to jedyne miejsce, gdzie dzielenie może coś zmienić: zawodnik zgubiony tuż przed granicą
i odzyskany po niej dostaje nowe ID (pojedynczy tracker by go odzyskał). Im krótsze kawałki, tym więcej granic —
sprawdź `porownaj` przed zmianą `KAWALEK_MIN`.

## Numer klatki — jedna konwencja wszędzie

**Numer klatki filmu liczony od 0**, w każdym dziale:
- `calib.npz` ma `start_frame`: wiersz *i* = klatka `start_frame + i`. `stal.wspolne.homografia.Homografia`
  przyjmuje numer klatki filmu i sama odejmuje przesunięcie (kalibracja z fragmentu pasuje do torów z całego filmu).
- `tory.txt`: `frame,id,x,y,w,h,score,-1,-1,-1`, `frame` = klatka filmu od 0 (**nie** od 1 jak w MOTChallenge
  i nie od początku fragmentu). Opis w `tory_info.json`.
- Wszystkie działy czytają film przez `stal.wspolne.wideo.Wideo.klatki()` (przewijanie `grab()`, nie skok
  `CAP_PROP_POS_FRAMES`), więc klatka *n* jest tą samą klatką w kalibracji, MOT i filmie. Obiekt `Wideo` pamięta
  pozycję: kolejne kawałki czytają dalej zamiast przewijać od początku (wcześniej czekanie detekcji rosło z każdym
  kawałkiem: 1% -> 40% na 10. minucie), a zakładka kawałków McByte idzie z bufora w pamięci.

## Kalibracja (`stal.kalibracja`)

`kalibruj.py` to `run_calib.py` z notatnika `kalibracja_pnlcalib_vs_nbjw` (na stal10minut: kamera x=-0.5, y=55.3 m,
29 m nad murawą; skoki punktu na murawie po stabilizacji 0.02 / 0.18 m mediana / p95), plus fragment filmu
(`--start_s`, `--dl_s`) i `start_frame` w `calib.npz`. Liczy się w osobnym procesie (kod PnLCalib importuje się po
`chdir` jako `model`/`utils`), `uruchom()` przepisuje jego wyjście na żywo.

Etap 1 (sieć + surowa kalibracja, ~99% czasu) to potok (`potok.py`): wątek czytnika klatek, sieć w partiach
po `KAL_PARTIA` klatek na GPU, kalibracja w **puli procesów CPU** (rdzenie − 2, maks. 4). Procesy, nie wątek:
wątek kalibracji trzymał GIL i sieć nie nadążała wysyłać pracy na GPU (A100: 23 kl/s przy GPU 62%). PnLCalib
liczy każdą klatkę od zera, więc podział na procesy daje bit w bit ten sam wynik (sprawdzone: 3 klatki
z odtworzoną kamerą, różna kolejność i procesy). Na karcie z ≥ 30 GB kalibracja idzie w tle razem z detekcją
(`KAL_RAZEM_Z_DETEKCJA`), log w `kalibracja/kalibracja.log`. Punkty z map ciepła idą na CPU
jednym transferem na partię (wcześniej setki `.item()` na klatkę). Zapis co 60 s filmu w `kalibracja/etap1/`
— po rozłączeniu liczy tylko brakujące kawałki. Każdy kawałek wypisuje podział czasu i średnie użycie GPU.
Te same operacje i progi co w notatniku; partia 1 vs 2 na CPU dała identyczne punkty. W fp16 na GPU partia może
minimalnie zmienić wynik (inny algorytm splotu) — notebook przy `NADPISZ` porównuje z poprzednią kalibracją
w metrach na murawie (`porownaj_kalibracje`). NBJW wypadło z v2: te same wagi punktów,
gorsze surowe wyniki (p95 skoku 9.5 m vs 3.9 m), po stabilizacji identycznie.

## Zawodnicy (`stal.mot`)

- `detektor.py`: YOLOX-X SportsMOT (kod z klonu Deep-EIoU), partie po `DET_PARTIA` klatek, cache `mot/detekcje/d_*.npz`
  co 60 s; zmiana progów/modelu = cache do kosza.
- `mcbyte.py`: McByte (`trackers` 2.7.1, klatka w **RGB**), warianty `maski_isolated` (domyślny, wygrał test na
  1 min: 70 ID vs 71), `maski`, `bez_masek`. Kawałki po `KAWALEK_MIN` min z 2 s zakładki: świeży tracker
  rozgrzewa się na zakładce, a jego ID są dopasowane do poprzedniego kawałka po IoU ramek (algorytm węgierski,
  średnie IoU ≥ 0.5 w ≥ 30% klatek zakładki). `tory_info.json` mówi, ile ID przeszło przez każdą granicę.
- **Filtr duchów** (`Detekcje.filtruj`, `FILTR_DUCHOW` w notebooku): przed McByte odrzuca ramki niemożliwe dla
  człowieka — wysokość z homografii (px na metr przy stopach) poza 0.6-4.5 m albo szerokość > 3.5 m — i stopy
  dalej niż 5 m za linią boiska. Na stal10minut (1 min) YOLOX dawał prostokąty ~200x260 px na pustej trawie
  (conf do 0.7) tam, gdzie zawodnik ma 50 px: 12 z 70 ID McByte to były wyłącznie takie duchy, a filtr nie dotyka
  żadnego prawdziwego toru (sprawdzone na torach z tego przebiegu). Ramki ucięte krawędzią kadru nie są
  odrzucane jako „za małe”. Kontrola: `mot/odrzucone.jpg` (mozaika odrzuconych, czerwona ramka).
  Sędziowie i liniowi zostają w trackingu (zasłaniają zawodników) — odrzuca się ich później kolorem.
- `diagnoza.py`, `scalanie.py`: bez zmian — metryki bez ground truth i sklejanie przerwanych torów po murawie
  (działają na każdym `tory.txt`).

Deep-EIoU (Python 3.7, `mot37/`) zostaje na `main`; v2 używa tylko kodu YOLOX z jego repo.

## Drużyny i tożsamości (kod kolegi, SteelVision)

`teams.py`, `ocena.py`, `dane.py` -> `src/stal/druzyny/`, `tozsamosci.py` -> `src/stal/tozsamosci/`. Logika bez zmian,
zmienione tylko importy na pakietowe; jego dokumentacja w `README.md` każdego z tych folderów. Bez podań (nie ma
jeszcze piłki), bez aplikacji Streamlit i bez jego testów regresji (liczą na materiałach z jego dysku).
W notebooku krok 5: `teams` na `tory.txt` z McByte -> `ocena` (mozaiki A / B / inny) -> `tozsamosci`.
Sędziowie i liniowi: zostają w trackingu, w drużynach dostają `team = -1` — film rysuje ich na szaro i nie
pokazuje na minimapie.

## Film (`stal.film.sklej.renderuj`)

Cyjan = linie boiska z homografii, ramki i ID w kolorze ID (stały przez cały film), minimapa w prawym górnym rogu
(pole widzenia kamery, zawodnicy ze śladem 1 s, opcjonalnie piłka z `tor_pilki.csv`). Zapis prosto do ffmpeg
(libx264), bez pośredniego mp4v. Obok `pozycje.csv`: `frame,id,x_m,y_m,na_boisku` (stopy na murawie) —
wejście do posiadania piłki i zdarzeń.

## Testy (bez GPU)

```bash
pip install -e ".[dev]"
python tests/test_v2.py      # kalibracja ze start_frame, McByte w kawałkach + sklejanie ID, wznowienie, film
python tests/test_pilka.py
```
`test_v2`: syntetyczny film z geometrią kamery jak z kalibracji (29 m, panorama), 6 zawodników, prawdziwy McByte
(bez masek, CPU) w 4 kawałkach — każdy zawodnik ma jedno ID przez cały film, pozycje na murawie z filmu
w medianie 5 cm od prawdy.

## Piłka (`stal.pilka`, `notebooks/pilka.ipynb`)

`ball.pt` → `MyDrive/stal/ball_model/ball.pt`, `calib.npz` z działu kalibracja. Notebook bierze gałąź `v2`.

### `.engine` — raz na kartę, potem z Dysku

`MyDrive/stal/ball_model/engines/ball_<sha wag>_<GPU>_<sm>_trt<wersja>_s832x1440_b4_fp16.engine` (+ `.json`).

Domyślny tryb `caly`: cała klatka w skali treningu modelu, bez pustych pasów (`ball.pt` uczony na imgsz 1440,
film 1920x1080 -> wejście 832x1440). Tryb `kafelki` (pełna rozdzielczość, 640) zostaje dla modeli uczonych na wycinkach.
- Ta sama karta, te same wagi, ten sam TensorRT → plik z Dysku, zero budowania.
- Inna karta → buduje się jej własny plik obok (raz). Nowe `ball.pt` → nowy skrót → nowy plik.
- `tensorrt_wersja.txt` i `ultralytics_wersja.txt` w tym samym folderze przypinają wersje: każda sesja
  instaluje dokładnie tę wersję, z którą zbudowano engine (Colab sam podbija pakiety, a engine
  z innej wersji TRT się nie wczyta).
- **TensorRT 10.x, nie 11.** TRT 11 usunął flagę FP16 i Ultralytics robi wtedy FP16 przez NVIDIA ModelOpt,
  który puszcza cały model w ONNX Runtime na CPU z całą partią — przy YOLO26x-p2 zjada cały RAM (crash na T4).
  Notatnik wymusza `TRT_WERSJA = '10.16.1.11'`.
- `.json` przy engine: GPU, wersje, czas budowy, wynik kontroli „engine vs .pt” (komórka 4).

### Co homografia daje piłce (`stal/pilka/tor.py`)

| krok | z homografią | bez |
|---|---|---|
| filtr rozmiaru | ramka vs oczekiwana średnica 0.22 m w tym miejscu kadru — odrzuca głowy, buty, koszulki | brak |
| łączenie w tor | odległość na murawie [m] vs v_max·dt; ruch kamery (pan/zoom) nie rozrywa toru | piksele |
| nieruchome fałszywki | punkt karny, logo, pachołek: stoją w tym samym miejscu **boiska**, gdy piłka rusza się gdzie indziej → czarna lista | nie do odróżnienia przy ruszającej się kamerze |
| interpolacja luk | liniowo na murawie + rzut przez H klatki | liniowo w pikselach |

Ograniczenie: `x_m, y_m` to rzut na murawę — piłka w powietrzu rzutuje się dalej od kamery niż jest.
Dlatego „poza boiskiem” to tylko kara, a bramki prędkości są luźne (45 m/s).

### Testy piłki (bez GPU)

```bash
pip install -e ".[dev]"
python tests/test_pilka.py      # albo: pytest
```
Syntetyczna scena z geometrią kamery jak z kalibracji (29 m nad murawą, panoramowanie), piłka ~8 px,
okluzja 8 klatek, nieruchoma fałszywka jaśniejsza od piłki, „koszulka”, losowe plamki, 1 s bez kalibracji.
Sprawdza: wznowienie detekcji (identyczny wynik), tor (błąd < 4 px w 100% widocznych klatek),
interpolację w okluzji, czarną listę, pozycję na murawie (mediana 0.06 m) i render.

### Pliki działu piłka

```
src/stal/pilka/
  wersje.py      przypinanie wersji TensorRT/Ultralytics na Dysku
  silnik.py      .pt -> .engine (cache), kafelki/letterbox na GPU, stała partia TRT, kontrola engine vs pt
  detekcja.py    przebieg po filmie w kawałkach 60 s ze wznawianiem, pomiar czasu etapów
  homografia.py  (przeniesione do stal.wspolne.homografia, tu zostaje dla zgodności)
  tor.py         kandydaci -> tracklety -> czarna lista -> wybór ścieżki -> interpolacja
  render.py      wideo kontrolne z minimapą
notebooks/pilka.ipynb
tests/test_pilka.py
```
