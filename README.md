# stal — analiza meczu Stali Rzeszów

Jeden pakiet `stal`, moduły jako podpakiety:
- **`stal.pilka`** + `notebooks/pilka.ipynb`: piłka (YOLO `.engine`) z homografią,
- **`stal.mot`** + `mot37/` + `notebooks/mot.ipynb`: zawodnicy, Deep-EIoU (Python 3.7) z pomocą homografii.

Docelowo obok: `stal.homografia` (kalibracja), `stal.interpretacja`.
Kod żyje w pakiecie, notebooki tylko go instalują (pip z gita) i wywołują.

## Uruchomienie (Colab)

1. Colab → klucz (*Secrets*) → `GITHUB_TOKEN` = token GitHuba z dostępem do odczytu tego repo
   (fine-grained, *Contents: Read-only*), włącz „Notebook access”.
2. `ball.pt` → `MyDrive/stal/ball_model/ball.pt`; `calib.npz` z notatnika kalibracji → `MyDrive/stal/0/wyniki/`.
3. Otwórz `notebooks/pilka.ipynb` (Colab → File → Open notebook → GitHub) i uruchamiaj komórki po kolei.
   Komórka 2 robi `pip install "stal @ git+https://github.com/aquaqamelob/stal.git@main"`.

We własnym kodzie:
```python
from stal.pilka.tor import sledz, Param
from stal.pilka.homografia import Homografia
```

## `.engine` — raz na kartę, potem z Dysku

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

## Co homografia daje piłce (`stal/pilka/tor.py`)

| krok | z homografią | bez |
|---|---|---|
| filtr rozmiaru | ramka vs oczekiwana średnica 0.22 m w tym miejscu kadru — odrzuca głowy, buty, koszulki | brak |
| łączenie w tor | odległość na murawie [m] vs v_max·dt; ruch kamery (pan/zoom) nie rozrywa toru | piksele |
| nieruchome fałszywki | punkt karny, logo, pachołek: stoją w tym samym miejscu **boiska**, gdy piłka rusza się gdzie indziej → czarna lista | nie do odróżnienia przy ruszającej się kamerze |
| interpolacja luk | liniowo na murawie + rzut przez H klatki | liniowo w pikselach |

Ograniczenie: `x_m, y_m` to rzut na murawę — piłka w powietrzu rzutuje się dalej od kamery niż jest.
Dlatego „poza boiskiem” to tylko kara, a bramki prędkości są luźne (45 m/s).

## Testy (bez GPU)

```bash
pip install -e ".[dev]"
python tests/test_pilka.py      # albo: pytest
```
Syntetyczna scena z geometrią kamery jak z kalibracji (29 m nad murawą, panoramowanie), piłka ~8 px,
okluzja 8 klatek, nieruchoma fałszywka jaśniejsza od piłki, „koszulka”, losowe plamki, 1 s bez kalibracji.
Sprawdza: wznowienie detekcji (identyczny wynik), tor (błąd < 4 px w 100% widocznych klatek),
interpolację w okluzji, czarną listę, pozycję na murawie (mediana 0.06 m) i render.

## Struktura

```
src/stal/pilka/
  wersje.py      przypinanie wersji TensorRT/Ultralytics na Dysku
  silnik.py      .pt -> .engine (cache), kafelki/letterbox na GPU, stała partia TRT, kontrola engine vs pt
  detekcja.py    przebieg po filmie w kawałkach 60 s ze wznawianiem, pomiar czasu etapów
  homografia.py  calib.npz: obraz <-> murawa, oczekiwana średnica piłki, kompensacja ruchu kamery
  tor.py         kandydaci -> tracklety -> czarna lista -> wybór ścieżki -> interpolacja
  render.py      wideo kontrolne z minimapą
notebooks/pilka.ipynb
tests/test_pilka.py
```

## MOT zawodników — Deep-EIoU + homografia (`notebooks/mot.ipynb`)

Ten sam zestaw co `stal-final.ipynb`: Python 3.7, torch 1.13 cu116, YOLOX-X (SportsMOT), OSNet ReID,
poprawka pustych wycinków. Link: https://colab.research.google.com/github/aquaqamelob/stal/blob/main/notebooks/mot.ipynb

**Cache na Dysku** (pierwsza sesja ~10–15 min i ~2.5 GB, kolejne ~2–3 min bez pobierania):

| co | gdzie |
|---|---|
| paczki .deb python3.7, get-pip | `MyDrive/stal/cache/mot37/apt/`, `get-pip-3.7.py` |
| koła pip (torch, zbudowane cython_bbox i torchreid) + dokładne wersje | `cache/mot37/wheels37/`, `freeze37.txt` |
| Deep-EIoU (klon + commit) | `cache/mot37/deep-eiou.tgz`, `deep-eiou_commit.txt` |
| wagi YOLOX / ReID, dodatkowy plik z gdown | `MyDrive/stal/weights/`, `cache/mot37/dodatkowy/` |

**Co robi homografia** (`mot37/stal_boisko.py`, bez zmian w plikach Deep-EIoU):

Deep-EIoU łączy tory po *ostatniej widzianej ramce* powiększonej o 70–80%. ReID wolno mu użyć tylko wtedy,
gdy ramki się nakładają. Kompensacji ruchu kamery nie ma (`multi_gmc` istnieje, ale nie jest wołane).
Zgubiony zawodnik zostaje więc w miejscu *obrazu*, gdzie zniknął, a kamera w tym czasie się przesuwa.

| flaga | co robi | symulacja z prawdziwym kodem Deep-EIoU (8 scen po 60 s) |
|---|---|---|
| `--cmc` | ramki wszystkich torów co klatkę przez G = H_t · H_{t-1}⁻¹ (przyklejone do murawy) | przejęcia cudzego ID −35% średnio (nie w każdej scenie), nowe ID +9% |
| `--poza_boiskiem` | detekcje ze stopami poza boiskiem + 3 m (ławka, trybuny) nie wchodzą do trackera | nie do oceny w symulacji |
| `--bramka` | para tor-detekcja odrzucona, gdy na murawie dalej niż 1.5 m + 9 m/s·dt | bez wpływu |
| sklejanie (`stal.mot.scalanie`) | po trackerze: koniec toru A + początek B blisko na murawie, podobny wygląd ReID, jednoznacznie | trafność sklejeń 93–100%, zawsze mniej zamian |

**Diagnoza bez ręcznych etykiet** (`stal.mot.diagnoza`): `teleporty` (ID skacze >12 m/s po murawie, czyli
przejęcie cudzego ID) i `id_wszystkich` (rozbite tory). W symulacji teleporty spadały razem z prawdziwymi
przejęciami. Porównuj A i B na tym samym fragmencie.

Testy: `DEEP_EIOU=/ścieżka/Deep-EIoU/Deep-EIoU python tests/test_mot.py` (symulacja) i `tests/test_runner.py`
(cała pętla `stal_track.py` z podstawionym detektorem).

