# stal — analiza meczu Stali Rzeszów (gałąź v2)

Jeden pakiet `stal`, **każdy dział w osobnym folderze** (kod w `src/stal/<dział>/`, wyniki w `<film>/<dział>/` na Dysku):

| dział | folder | co robi | wynik |
|---|---|---|---|
| kalibracja | `src/stal/kalibracja/` | PnLCalib + stabilizacja PTZ (kamera stoi, obraca się i zoomuje) | `calib.npz` — homografia na każdą klatkę |
| zawodnicy | `src/stal/mot/` | YOLOX-X SportsMOT + **McByte z maskami SAM/Cutie + isolated**, w kawałkach ze wznawianiem | `tory.txt` (MOT) |
| piłka | `src/stal/pilka/` | YOLO `.engine` + tor z homografią | `tor_pilki.csv` |
| film | `src/stal/film/` | linie boiska z homografii + ramki i ID z McByte + **minimapa w prawym górnym rogu** | `film.mp4`, `pozycje.csv` |
| wspólne | `src/stal/wspolne/` | odczyt/zapis wideo, homografia, linie boiska i minimapa, foldery wyników | — |

Kod żyje w pakiecie, notebooki tylko go instalują (pip z gita) i wywołują.

## Uruchomienie (Colab)

1. Colab → klucz (*Secrets*) → `GITHUB_TOKEN` = token GitHuba z dostępem do odczytu tego repo
   (fine-grained, *Contents: Read-only*), włącz „Notebook access”.
2. Otwórz **`notebooks/stal_v2.ipynb`** (Colab → File → Open notebook → GitHub → gałąź `v2`),
   Runtime → GPU, *Run all*. Ustawienia w komórce 1 (film, fragment `START_S`/`DL_S`, które działy liczyć).
3. Wyniki: `MyDrive/stal/wyniki/<film>[_od<start>s_<dł>s]/{kalibracja,mot,film}/`.

Każdy dział pomija to, co już policzone (`NADPISZ = False`), a długie etapy zapisują się w kawałkach:
detekcja co 60 s filmu, McByte co `KAWALEK_MIN` minut. Rozłączyło → *Run all* jeszcze raz.

Wagi (cache na Dysku, za pierwszym razem pobierane same):
`MyDrive/stal/weights/pnlcalib/SV_kp`, `SV_lines` (release PnLCalib v1.0.0) i
`MyDrive/stal/weights/yolox_x_sportsmot_best_ckpt.pth.tar` (Deep-EIoU, gdown).

Orientacyjnie na T4, 1 minuta filmu 1080p/30 fps: kalibracja ~8 min, detekcja ~5 min, McByte z maskami ~19 min
(bez masek ~2 min), film ~1 min. Cały 10-minutowy film z maskami ~4 h na T4 — najpierw test na 1 minucie.

## Numer klatki — jedna konwencja wszędzie

**Numer klatki filmu liczony od 0**, w każdym dziale:
- `calib.npz` ma `start_frame`: wiersz *i* = klatka `start_frame + i`. `stal.wspolne.homografia.Homografia`
  przyjmuje numer klatki filmu i sama odejmuje przesunięcie (kalibracja z fragmentu pasuje do torów z całego filmu).
- `tory.txt`: `frame,id,x,y,w,h,score,-1,-1,-1`, `frame` = klatka filmu od 0 (**nie** od 1 jak w MOTChallenge
  i nie od początku fragmentu). Opis w `tory_info.json`.
- Wszystkie działy czytają film przez `stal.wspolne.wideo.Wideo.klatki()` (przewijanie `grab()` od początku),
  więc klatka *n* jest tą samą klatką w kalibracji, MOT i filmie.

## Kalibracja (`stal.kalibracja`)

`kalibruj.py` to `run_calib.py` z notatnika `kalibracja_pnlcalib_vs_nbjw` (na stal10minut: kamera x=-0.5, y=55.3 m,
29 m nad murawą; skoki punktu na murawie po stabilizacji 0.02 / 0.18 m mediana / p95), plus fragment filmu
(`--start_s`, `--dl_s`) i `start_frame` w `calib.npz`. Liczy się w osobnym procesie (kod PnLCalib importuje się po
`chdir` jako `model`/`utils`), `uruchom()` przepisuje jego wyjście na żywo. NBJW wypadło z v2: te same wagi punktów,
gorsze surowe wyniki (p95 skoku 9.5 m vs 3.9 m), po stabilizacji identycznie.

## Zawodnicy (`stal.mot`)

- `detektor.py`: YOLOX-X SportsMOT (kod z klonu Deep-EIoU), partie po `DET_PARTIA` klatek, cache `mot/detekcje/d_*.npz`
  co 60 s; zmiana progów/modelu = cache do kosza.
- `mcbyte.py`: McByte (`trackers` 2.7.1, klatka w **RGB**), warianty `maski_isolated` (domyślny, wygrał test na
  1 min: 70 ID vs 71), `maski`, `bez_masek`. Kawałki po `KAWALEK_MIN` min z 2 s zakładki: świeży tracker
  rozgrzewa się na zakładce, a jego ID są dopasowane do poprzedniego kawałka po IoU ramek (algorytm węgierski,
  średnie IoU ≥ 0.5 w ≥ 30% klatek zakładki). `tory_info.json` mówi, ile ID przeszło przez każdą granicę.
- `diagnoza.py`, `scalanie.py`: bez zmian — metryki bez ground truth i sklejanie przerwanych torów po murawie
  (działają na każdym `tory.txt`).

Deep-EIoU (Python 3.7, `mot37/`) zostaje na `main`; v2 używa tylko kodu YOLOX z jego repo.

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
