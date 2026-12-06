"""Generuje notebooks/stal_v2.ipynb (komorki jako zwykly Python ponizej — latwiej przegladac zmiany w gicie).

    python notebooks/_generuj.py
"""

import json
from pathlib import Path

MD, KOD = "markdown", "code"

KOMORKI = [
    (MD, """# Stal v3: kalibracja (PnLCalib) → zawodnicy (McByte, maski + isolated) → film z minimapą

**Runtime → Change runtime type → GPU** (A100/L4 najlepiej; T4 działa wolniej). Potem *Runtime → Run all*.

| dział | co robi | wynik (`MyDrive/stal/wyniki/<film>/…`) |
|---|---|---|
| `kalibracja/` | PnLCalib + stabilizacja PTZ (kamera stoi, obraca się i zoomuje) | `calib.npz` (homografia na klatkę), `summary.txt`, `parametry.png` |
| `mot/` | YOLOX-X SportsMOT (detekcja raz, cache) + McByte z maskami SAM/Cutie + isolated | `tory.txt` (MOT, **klatka filmu od 0**), `tory_info.json` |
| `druzyny/` | drużyny po kolorze (A / B / inny = sędziowie, liniowi, bramkarze) + tożsamości (sklejanie przerwanych torów) — kod kolegi | `MOT_with_team.txt`, `ocena/`, `tozsamosci/MOT_with_gid.txt` |
| `film/` | linie boiska z homografii + ramki z McByte w kolorach drużyn + minimapa w prawym górnym rogu | `film.mp4`, `pozycje.csv` (zawodnicy na murawie w metrach) |

Każdy dział zapisuje do swojego folderu i **pomija to, co już policzone** — po rozłączeniu Colaba uruchom wszystko jeszcze raz,
policzy tylko brakujące kawałki (detekcja co 60 s, McByte co `KAWALEK_MIN` min).

Orientacyjnie na **T4, 1 minuta filmu (30 fps)**: kalibracja ~8 min, detekcja ~4.5 min, McByte z maskami ~14 min, film ~1 min.\nMcByte wypisuje, gdzie idzie czas (odczyt filmu / maski SAM+Cutie / reszta) — to mówi, co przyspieszać.
Cały 10-minutowy film z maskami to ~2.5 h na T4 w jednym procesie — `MCBYTE_ROWNOLEGLE` liczy kawałki naraz."""),

    (KOD, """#@title 1. Ustawienia
FILM    = '/content/drive/MyDrive/stal/0/stal10minut.mp4'
START_S = 0        # od której sekundy filmu
DL_S    = 60       # ile sekund (0 = do końca filmu). Najpierw test na 1 minucie.
WYNIKI  = '/content/drive/MyDrive/stal/wyniki'      # tu powstanie <film>[_od..s_..s]/{kalibracja,mot,film}
WAGI    = '/content/drive/MyDrive/stal/weights'     # cache wag: pnlcalib/SV_kp, SV_lines, yolox_x_sportsmot_best_ckpt.pth.tar

ROBIC = dict(kalibracja=True, mot=True, druzyny=True, film=True)   # wyłącz dział, który już masz / którego nie potrzebujesz

# kalibracja (ustawienia, które wygrały w kalibracja_pnlcalib_vs_nbjw)
KAL_VOTE_EVERY = 5      # wolna kalibracja CPU co 5. klatkę, reszta z modelu PTZ
KAL_STRIDE     = 1      # 2 = sieć na co 2. klatce (2x szybciej, interpolacja PTZ pomiędzy — to już zmienia wynik)
KAL_PARTIA     = 8      # ile klatek naraz przez sieć (1 = jak w starym notatniku; A100/L4: 8-16, T4: 4-8)
KAL_WIDEO      = False  # True = dodatkowo kontrola_kalibracji.mp4 (czerwone surowe / cyjan stabilizowane)
KAL_RAZEM_Z_DETEKCJA = 'auto'   # kalibracja w tle, gdy liczy się detekcja (niezależne działy); 'auto' = gdy GPU >= 30 GB
KAL_POZYCJA    = 'auto' # kamera (dron) dryfuje: 'auto' = pozycja w oknach 60 s, gdy odchodzi > 0.5 m od jednej;
                        # 'stala' = jedna pozycja (jak v2); 'okna' = zawsze w oknach. Tabela: kalibracja/pozycja_okna.csv

# MOT
MCBYTE_WARIANT = 'maski_isolated'   # 'maski_isolated' (domyślny, wygrał test) | 'maski' | 'bez_masek' (10x szybszy)
KAWALEK_MIN    = 2                  # McByte liczony i zapisywany co tyle minut filmu (wznawianie)
MCBYTE_ROWNOLEGLE = 'auto'          # ile kawałków naraz (osobne procesy, TEN SAM wynik co po kolei); 'auto' = pamięć GPU / 5 GB,
                                    # nie więcej niż rdzeni CPU i 4 — na A100 4 procesy zajmują GPU w 93%, więcej nic nie daje.
                                    # Przy teście 1 min: KAWALEK_MIN = 0.25 -> 4 kawałki do równoległości
MCBYTE_CUTIE   = {'cutie_use_amp': True}   # Cutie w fp16: +35% na A100, IDF1 0.998 względem fp32 (stal10minut, 1 min)
                                    # inne: 'cutie_compile', 'cutie_channels_last' — sprawdź POROWNAJ_Z przed włączeniem
FILTR_DUCHOW   = True               # odrzuc ramki niemożliwe dla człowieka (z homografii) i spoza boiska, zanim trafią do McByte
POROWNAJ_Z     = None               # np. FOL.mot / 'tory_maski_isolated_k120s.txt' — IDF1 nowego wyniku względem starego
DET_PARTIA     = 4                  # ile klatek naraz w YOLOX (A100: 8-16)

# film
PILKA_CSV = None    # opcjonalnie tor piłki (frame, cx, cy, x_m, y_m), np. '<wyniki>/pilka/tor_pilki.csv'

NADPISZ = False     # True = licz dział od nowa, mimo że wynik już jest

REPO, GALAZ = 'aquaqamelob/stal', 'v3'"""),

    (KOD, """#@title 2. Dysk, GPU, kod `stal` z GitHuba, pakiety
from google.colab import drive
drive.mount('/content/drive')
import os, sys, subprocess, importlib
print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],
                     capture_output=True, text=True).stdout)
assert os.path.exists(FILM), f'Brak filmu: {FILM}'

try:                                   # prywatne repo: Colab -> klucz (Secrets) -> GITHUB_TOKEN
    from google.colab import userdata
    tok = userdata.get('GITHUB_TOKEN')
    url = f'git+https://x-access-token:{tok}@github.com/{REPO}.git@{GALAZ}'
except Exception:
    tok, url = None, f'git+https://github.com/{REPO}.git@{GALAZ}'
r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--force-reinstall', '--no-deps', f'stal @ {url}'],
                   capture_output=True, text=True)
if r.returncode:
    print(r.stderr.replace(tok or '@@', '***')[-1500:])
    raise SystemExit('pip install z GitHuba nie wyszedł — sprawdź sekret GITHUB_TOKEN i dostęp do repo')
if ROBIC['mot']:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'trackers[mask]>=2.7.1', 'thop', 'loguru', 'gdown'],
                   check=True)
for m in [m for m in sys.modules if m == 'stal' or m.startswith('stal.')]:
    del sys.modules[m]                 # świeży kod po aktualizacji gałęzi
importlib.invalidate_caches()

from stal import wersja
WERSJA = wersja()
print('kod:', WERSJA)                 # commit + biblioteki: który kod dał który log
from stal.wspolne.wideo import Wideo, kopia_lokalna
from stal.wspolne.foldery import Foldery
SRC = kopia_lokalna(FILM)              # odczyt z Dysku jest kilka razy wolniejszy
wid = Wideo(SRC)
F0, F1 = wid.zakres(START_S, DL_S)
FOL = Foldery.dla(WYNIKI, FILM, START_S, DL_S)
CALIB = FOL.kalibracja / 'calib.npz'
TORY = FOL.mot / 'tory.txt'
print(wid, f'| fragment: klatki {F0}..{F1 - 1} ({(F1 - F0) / wid.fps:.0f} s)')
print('wyniki:', FOL.korzen)"""),

    (MD, "## Dział 1: kalibracja kamery (PnLCalib)"),

    (KOD, """#@title 3. Kalibracja → calib.npz
from IPython.display import Image, display
KAL_W_TLE = None
if ROBIC['kalibracja'] and (NADPISZ or not CALIB.exists()):
    import shutil, torch
    from stal.kalibracja.pnlcalib import przygotuj
    from stal.kalibracja.kalibruj import uruchom
    from stal.kalibracja.potok import porownaj_kalibracje
    POPRZ = FOL.kalibracja / 'calib_poprzednia.npz'
    if CALIB.exists():
        shutil.copy(CALIB, POPRZ)                       # NADPISZ: stary wynik zostaje do porównania
    else:
        POPRZ.unlink(missing_ok=True)
    gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0
    razem = ROBIC['mot'] and (KAL_RAZEM_Z_DETEKCJA is True or (KAL_RAZEM_Z_DETEKCJA == 'auto' and gb >= 30))
    repo, w_kp, w_l = przygotuj('/content/PnLCalib', f'{WAGI}/pnlcalib')
    KAL_W_TLE = uruchom(SRC, FOL.kalibracja, repo, w_kp, w_l, start_s=START_S, dl_s=DL_S, fp16=True, pnl_refine=True,
                        vote_every=KAL_VOTE_EVERY, stride=KAL_STRIDE, wideo=KAL_WIDEO, partia=KAL_PARTIA, w_tle=razem,
                        pozycja=KAL_POZYCJA)
    if razem:
        print('kalibracja liczy się w tle — wynik po detekcji (komórka 4)')
    elif POPRZ.exists():
        print('różnica względem poprzedniej kalibracji [m na murawie]:', porownaj_kalibracje(POPRZ, CALIB))
else:
    print('kalibracja: biorę gotową' if CALIB.exists() else 'kalibracja: wyłączona i brak calib.npz (film bez linii i minimapy)')
if KAL_W_TLE is None and (FOL.kalibracja / 'summary.txt').exists():
    print((FOL.kalibracja / 'summary.txt').read_text())
if KAL_W_TLE is None and (FOL.kalibracja / 'parametry.png').exists():
    display(Image(str(FOL.kalibracja / 'parametry.png'), width=900))"""),

    (MD, "## Dział 2: zawodnicy (YOLOX-X SportsMOT + McByte)"),

    (KOD, """#@title 4. Detekcja (raz, cache co 60 s) + filtr duchów + McByte w kawałkach → tory.txt
import gc, json, torch
from IPython.display import Image, display
from stal.mot.mcbyte import wczytaj_mot, metryki, porownaj
NAZWA = (MCBYTE_WARIANT + ('_filtr' if FILTR_DUCHOW and (CALIB.exists() or KAL_W_TLE is not None) else '')
         + ''.join('_' + k.replace('cutie_', '') for k, v in sorted(MCBYTE_CUTIE.items()) if v))
TORY_W = FOL.mot / f'tory_{NAZWA}_k{60 * KAWALEK_MIN:g}s.txt'     # wynik tych ustawień
if MCBYTE_ROWNOLEGLE == 'auto':
    from stal.mot.mcbyte import auto_procesy
    MCBYTE_ROWNOLEGLE = auto_procesy(MCBYTE_WARIANT)
if ROBIC['mot'] and (NADPISZ or not TORY_W.exists()):
    from stal.mot.detektor import przygotuj as przygotuj_det, SportsYOLOX, wykryj
    from stal.mot.mcbyte import sledz
    deep, ckpt = przygotuj_det('/content/Deep-EIoU', f'{WAGI}/yolox_x_sportsmot_best_ckpt.pth.tar')
    detektor = SportsYOLOX(deep, ckpt, device='cuda', fp16=True)
    det = wykryj(SRC, FOL.mot, detektor, F0, F1, kawalek_s=60, partia=DET_PARTIA)
    del detektor; gc.collect(); torch.cuda.empty_cache()           # GPU dla SAM/Cutie
    if KAL_W_TLE is not None:                                       # filtr duchów potrzebuje kalibracji
        print('czekam na kalibrację w tle:')
        KAL_W_TLE.czekaj(); KAL_W_TLE = None
        from stal.kalibracja.potok import porownaj_kalibracje
        if (FOL.kalibracja / 'calib_poprzednia.npz').exists():
            print('różnica względem poprzedniej kalibracji [m na murawie]:',
                  porownaj_kalibracje(FOL.kalibracja / 'calib_poprzednia.npz', CALIB))
    if FILTR_DUCHOW and CALIB.exists():
        from stal.mot.detektor import mozaika_odrzuconych
        from stal.wspolne.homografia import Homografia
        det_cala = det
        det, odrz, st = det_cala.filtruj(Homografia.dla_filmu(CALIB, wid.W, wid.H),
                                         zapisz=FOL.mot / 'detekcje' / 'filtr.npz')
        print('filtr duchów:', st)
        m = mozaika_odrzuconych(SRC, det_cala, odrz, FOL.mot / 'odrzucone.jpg')
        if m:
            display(Image(m, width=1100))       # czerwona ramka na samej trawie = dobrze odrzucone
    if NADPISZ:
        for p in (FOL.mot / 'kawalki').glob(f'k_{NAZWA}_*'):
            p.unlink()
    print('McByte: procesów naraz', MCBYTE_ROWNOLEGLE)
    sledz(SRC, det, F0, F1, FOL.mot, wariant=MCBYTE_WARIANT, kawalek_s=60 * KAWALEK_MIN, zakladka_s=2.0,
          device='cuda', rownolegle=MCBYTE_ROWNOLEGLE, nazwa=NAZWA, cutie=MCBYTE_CUTIE)
elif TORY_W.exists():
    import shutil; shutil.copy(TORY_W, TORY)                       # tory.txt = wynik bieżących ustawień
    print('MOT: biorę gotowe tory', TORY_W.name)
else:
    print('MOT: wyłączony i brak', TORY_W.name)

if KAL_W_TLE is not None:                                           # MOT nie liczył się, a kalibracja w tle
    KAL_W_TLE.czekaj(); KAL_W_TLE = None
if TORY.exists():
    info = json.loads((FOL.mot / 'tory_info.json').read_text())
    print('wariant:', info['wariant'], '| kawałki:', [(k['od'], k['do'], k['przejete_z_poprzedniego']) for k in info['kawalki']])
    print('metryki zastępcze:', metryki(wczytaj_mot(TORY), wid.fps))
    if POROWNAJ_Z:
        print('zgodność z', os.path.basename(str(POROWNAJ_Z)), porownaj(wczytaj_mot(POROWNAJ_Z), wczytaj_mot(TORY)))
    if CALIB.exists():
        from stal.mot.diagnoza import diagnoza
        from stal.wspolne.homografia import Homografia
        print('z homografią:', diagnoza(str(TORY), wid.fps, Homografia.dla_filmu(CALIB, wid.W, wid.H)))"""),

    (MD, "## Dział 3: drużyny (kolor) + tożsamości"),

    (KOD, """#@title 5. Drużyny (teams.py) + ocena (mozaiki) + tożsamości → druzyny/
from stal.wspolne.proces import modul
DR = FOL.druzyny
if ROBIC['druzyny'] and TORY.exists() and (NADPISZ or not (DR / 'MOT_with_team.txt').exists()):
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'scikit-learn'], check=True)
    modul('stal.druzyny.teams', '--video', SRC, '--mot', TORY, '--out', DR, '--start', START_S,
          '--duration', DL_S, '--preview-seconds', -1)
    modul('stal.druzyny.ocena', '--video', SRC, '--res', DR)
    modul('stal.tozsamosci.tozsamosci', '--res', DR)
else:
    print('drużyny: biorę gotowe' if (DR / 'MOT_with_team.txt').exists() else 'drużyny: brak (wyłączone albo brak tory.txt)')
for m in ('mozaika_A.png', 'mozaika_B.png', 'mozaika_inny.png'):     # w A i B ma być jeden kolor koszulki
    if (DR / 'ocena' / m).exists():
        print(m); display(Image(str(DR / 'ocena' / m), width=900))"""),

    (MD, "## Dział 4: film (homografia + McByte + drużyny + minimapa)"),

    (KOD, """#@title 6. Film: linie boiska + ramki w kolorach drużyn (numer = tożsamość) + minimapa w prawym górnym rogu
from stal.film.sklej import renderuj
OUT = FOL.film / 'film.mp4'
if ROBIC['film'] and (NADPISZ or not OUT.exists()):
    renderuj(SRC, CALIB if CALIB.exists() else None, TORY if TORY.exists() else None, OUT,
             start_s=START_S, dl_s=DL_S, pilka=PILKA_CSV,
             druzyny=FOL.druzyny if (FOL.druzyny / 'MOT_with_team.txt').exists() else None)
print('Film:', OUT)"""),

    (KOD, """#@title 7. Podgląd: klatka ze środka filmu (pełny film pobierz z Dysku)
import cv2
from IPython.display import Image, display
cap = cv2.VideoCapture(str(OUT)); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
cap.set(cv2.CAP_PROP_POS_FRAMES, n // 2); ok, fr = cap.read(); cap.release()
if ok:
    cv2.imwrite('/content/podglad.jpg', fr); display(Image('/content/podglad.jpg', width=1100))"""),
]


def zbuduj():
    nb = dict(nbformat=4, nbformat_minor=0,
              metadata=dict(accelerator="GPU", colab=dict(provenance=[], gpuType="T4"),
                            kernelspec=dict(name="python3", display_name="Python 3"),
                            language_info=dict(name="python")),
              cells=[])
    for typ, src in KOMORKI:
        linie = src.splitlines(keepends=True)
        c = dict(cell_type=typ, metadata={}, source=linie)
        if typ == KOD:
            c.update(execution_count=None, outputs=[])
        nb["cells"].append(c)
    p = Path(__file__).with_name("stal_v2.ipynb")
    p.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    return p


if __name__ == "__main__":
    print(zbuduj())
