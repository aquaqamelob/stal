"""Generuje notebooks/stal_v4.ipynb (galaz v4): glowny notatnik v3 z kalibracja v4
(dystorsja obiektywu + pozycja drona + ruch kamery z obrazu + laczenie + dociaganie do bialych linii)
i klipem porownawczym. Kod kalibracji w pakiecie (stal.kalibracja.v4), bez %%writefile.

  python notebooks/_generuj_v4.py
"""
import importlib.util
import json
from pathlib import Path

TU = Path(__file__).parent
spec = importlib.util.spec_from_file_location("gen", TU / "_generuj.py")
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)
K = gen.KOMORKI
MD, KOD = gen.MD, gen.KOD
tyt = [s.splitlines()[0] for _, s in K]
assert tyt[2].startswith("#@title 2.") and tyt[6].startswith("#@title 4.") and tyt[8].startswith("#@title 5.") \
    and tyt[10].startswith("#@title 6.") and tyt[11].startswith("#@title 7."), tyt

TYTUL = (MD, """# Stal v4: kalibracja, która trzyma się linii → zawodnicy → film z minimapą

**Runtime → Change runtime type → GPU (A100)**, potem *Runtime → Run all*. Kalibracja liczy się na procesorze (wszystkie rdzenie, każdy proces na 1 wątku) — komunikat Colaba, że GPU nie jest używane, jest normalny.

Kalibracja v4 (`stal.kalibracja.v4`):
0. **dystorsja obiektywu** — jedna liczba `k1` na film, z białych linii (proste linie boiska przy brzegu kadru wyginają się w szerokim obiektywie drona); dalej wszystko w obrazie wyprostowanym, `k1` w `calib.npz` (film, minimapa, filtr duchów, piłka uwzględniają je same),
1. **pozycja drona** — gładka krzywa z surowych pozycji PnLCalib, obrót + zoom każdej klatki z punktów sieci,
2. **ruch kamery z obrazu** — obrót + zoom między sąsiednimi klatkami (cache `ruch_obrazu.npz`),
3. **łączenie** — głosowanie w czasie (awarie sieci), punkty sieci + ruch obrazu; analityczny jakobian (kilka razy szybciej niż w notatniku z 7.12),
4. **dociąganie do białych linii** — w każdej 3. klatce ~200 punktów linii: położenie białej linii wzdłuż normalnej (profil jasności, z dokładnością ułamka piksela), plus środek boiska i rzuty karne; ramki zawodników z MOT wycięte. Linie wchodzą do łączenia jako dodatkowe pomiary; 2 przebiegi (szukanie ±12 px, potem ±6 px).

Wyniki w `MyDrive/stal/wyniki_v4/` — **obecne wyniki (`wyniki_dyn`) zostają nietknięte**; z nich brany jest cache (etap 1, ruch obrazu, tory, drużyny). Komórka 7: klip z liniami obecnej kalibracji (magenta) i v4 (cyjan) naraz.""")

USTAWIENIA = (KOD, """#@title 1. Ustawienia
FILM    = '/content/drive/MyDrive/stal/myairbridge-mhCffXVlrK5/03. Jagiellonia Białystok - Stal Rzeszów U17.mp4'
START_S = 0        # 0 i 2700 = ten sam zakres co poprzednie przebiegi -> cache (etap 1, tory, drużyny)
DL_S    = 2700
WYNIKI  = '/content/drive/MyDrive/stal/wyniki_v4'    # nowy folder: wyniki_dyn zostaje bez zmian
CACHE_Z = '/content/drive/MyDrive/stal/wyniki_dyn'   # skąd cache: etap 1, ruch_obrazu.npz, tory MOT, drużyny
WAGI    = '/content/drive/MyDrive/stal/weights'

ROBIC = dict(kalibracja=True, mot=False, druzyny=False, film=True)   # tory + drużyny z wyniki_dyn (pasują do siebie)

# kalibracja v4
DYSTORSJA  = True          # dystorsja obiektywu z białych linii (False = jak w wyniki_dyn)
LINIE      = True          # dociąganie do białych linii
LINIE_R    = (12.0, 6.0)   # promień szukania linii [px] w kolejnych przebiegach
LINIE_KROK = 3             # co która klatka pomiar linii (pomiędzy: ruch obrazu)
WEZEL_S, ACC_SIGMA, MEDIANA_S = 2.0, 0.1, 3.0   # pozycja drona (jak w wyniki_dyn)
RUCH_SKALA    = 0.5
RUCH_Z_CACHE  = True       # ruch_obrazu.npz z cache, jeśli policzony dla tego samego k1
OKNO_GLOSOW_S = 8.0
PROCESY       = None       # rdzenie CPU (None = wszystkie)

# MOT (tylko gdy ROBIC['mot'])
MCBYTE_WARIANT = 'bez_masek'
KAWALEK_MIN    = 2
MCBYTE_ROWNOLEGLE = 'auto'
MCBYTE_CUTIE   = {'cutie_use_amp': True}
FILTR_DUCHOW   = True
POROWNAJ_Z     = None
DET_PARTIA     = 4

# film: fragment
FILM_OD_S, FILM_DL_S = 1200, 600     # 20:00-30:00 (20:28 awaria sieci, 22:30, ukośne widoki 24:30 / 28:32 / 29:21)
PILKA_CSV = None

# porównanie na wideo (komórka 7): magenta = obecna kalibracja z CACHE_Z, cyjan = v4
POROWNANIE = True
POR_OD_S, POR_DL_S = 1460, 120       # 24:20-26:20; zmień na fragment, w którym widziałeś odstające linie

NADPISZ = True      # kalibracja i film od nowa (tory i drużyny zostają, bo mot/druzyny wyłączone)

REPO, GALAZ = 'aquaqamelob/stal', 'v4'""")

KAL_MD = (MD, "## Dział 1: kalibracja v4")

KAL = (KOD, """#@title 3. Kalibracja v4: dystorsja → pozycja drona → ruch obrazu → łączenie → białe linie
import shutil, pickle, numpy as np
from pathlib import Path
from IPython.display import Image, display
from stal.wspolne.foldery import nazwa_fragmentu
from stal.kalibracja.v4 import kalibruj_v4
from stal.kalibracja.linie_obraz import ramki_z_torow
KAL_W_TLE = None                       # kalibracja liczy się tu, nie w tle
NF = F1 - F0

# cache z CACHE_Z: etap 1 (sieć PnLCalib), ruch obrazu, tory MOT, drużyny (filtr duchów liczy się od nowa)
stary = Path(CACHE_Z) / nazwa_fragmentu(FILM, START_S, DL_S)
for sub in ('kalibracja/etap1', 'mot', 'druzyny'):
    src, dst = stary / sub, FOL.korzen / sub
    if src.exists() and any(src.iterdir()) and not (dst.exists() and any(dst.iterdir())):
        shutil.copytree(src, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns('filtr*'))
        print('cache:', src, '->', dst)
    elif not src.exists():
        print('brak w cache:', src)
RU_stary, RU = stary / 'kalibracja' / 'ruch_obrazu.npz', FOL.kalibracja / 'ruch_obrazu.npz'
if RU_stary.exists() and not RU.exists():
    shutil.copy(RU_stary, RU)
    print('cache:', RU_stary, '->', RU)
TORY_W_ = FOL.mot / ('tory_' + MCBYTE_WARIANT + ('_filtr' if FILTR_DUCHOW else '')
                     + ''.join('_' + k.replace('cutie_', '') for k, v in sorted(MCBYTE_CUTIE.items()) if v)
                     + f'_k{60 * KAWALEK_MIN:g}s.txt')
if not TORY_W_.exists() and TORY.exists():
    shutil.copy(TORY, TORY_W_)

if ROBIC['kalibracja'] and (NADPISZ or not CALIB.exists()):
    e1 = FOL.kalibracja / 'etap1'
    kawalkow = len(range(F0, F1, int(round(60 * wid.fps))))
    if len(list(e1.glob('e1_*.pkl'))) < kawalkow:      # brak (części) etapu 1 -> sieć PnLCalib
        from stal.kalibracja.pnlcalib import przygotuj
        from stal.kalibracja.kalibruj import uruchom
        repo, w_kp, w_l = przygotuj('/content/PnLCalib', f'{WAGI}/pnlcalib')
        uruchom(SRC, FOL.kalibracja, repo, w_kp, w_l, start_s=START_S, dl_s=DL_S, fp16=True, pnl_refine=True,
                vote_every=5, stride=1, wideo=False, partia=8, pozycja='stala')
    else:
        print(f'etap 1 z cache: {len(list(e1.glob("e1_*.pkl")))} kawałków')
    recs = sorted(sum((pickle.loads(p.read_bytes()) for p in sorted(e1.glob('e1_*.pkl'))), []), key=lambda r: r['i'])
    ramki = ramki_z_torow(TORY, F0, F1) if TORY.exists() else None
    print('ramki zawodników przy pomiarze linii:', f'z torów MOT ({len(ramki)} klatek)' if ramki else 'brak')
    kalibruj_v4(recs, SRC, F0, NF, wid.W, wid.H, wid.fps, FOL.kalibracja, wezel_s=WEZEL_S, acc_sigma=ACC_SIGMA,
                mediana_s=MEDIANA_S, ruch_skala=RUCH_SKALA, ruch_cache=RUCH_Z_CACHE, okno_glosow_s=OKNO_GLOSOW_S,
                dystorsja=DYSTORSJA, linie=LINIE, linie_R=LINIE_R, linie_krok=LINIE_KROK, ramki=ramki,
                procesy=PROCESY)
else:
    print('kalibracja: biorę gotową' if CALIB.exists() else 'kalibracja: wyłączona i brak calib.npz')
if (FOL.kalibracja / 'summary.txt').exists():
    print((FOL.kalibracja / 'summary.txt').read_text())
if (FOL.kalibracja / 'pozycja_drona.png').exists():
    display(Image(str(FOL.kalibracja / 'pozycja_drona.png'), width=900))""")

FILM_KOM = (KOD, """#@title 6. Film (fragment FILM_OD_S..): linie boiska (z dystorsją) + zawodnicy w kolorach drużyn + minimapa
from stal.film.sklej import renderuj
OUT = FOL.film / f'film_{FILM_OD_S:g}s_{FILM_DL_S:g}s.mp4'
if ROBIC['film'] and (NADPISZ or not OUT.exists()):
    renderuj(SRC, CALIB if CALIB.exists() else None, TORY if TORY.exists() else None, OUT,
             start_s=FILM_OD_S, dl_s=FILM_DL_S, pilka=PILKA_CSV,
             druzyny=FOL.druzyny if (FOL.druzyny / 'MOT_with_team.txt').exists() else None)
print('Film:', OUT)""")

POROWNANIE = (KOD, """#@title 7. Porównanie: magenta = obecna kalibracja (CACHE_Z), cyjan = v4 (dystorsja + białe linie)
import cv2, matplotlib.pyplot as plt
from stal.kalibracja.v4 import klip_porownanie
from stal.wspolne.boisko import linie_boiska, rysuj_linie
from stal.wspolne.homografia import Homografia
STARA = Path(CACHE_Z) / nazwa_fragmentu(FILM, START_S, DL_S) / 'kalibracja' / 'calib.npz'
if POROWNANIE and STARA.exists() and CALIB.exists():
    KLIP = FOL.film / f'porownanie_{POR_OD_S:g}s_{POR_DL_S:g}s.mp4'
    klip_porownanie(SRC, STARA, CALIB, KLIP, od_s=POR_OD_S, dl_s=POR_DL_S,
                    napisy=('obecna (wyniki_dyn)', 'v4: dystorsja + biale linie'))
    print('klip:', KLIP)
    ha, hb = Homografia.dla_filmu(str(STARA), wid.W, wid.H), Homografia.dla_filmu(str(CALIB), wid.W, wid.H)
    S = linie_boiska(gestosc=2.0)
    fig, ax = plt.subplots(2, 2, figsize=(20, 11.5))
    for a, f in zip(ax.ravel(), wid.zakres(POR_OD_S, POR_DL_S)[0] + np.linspace(0, POR_DL_S * wid.fps - 1, 4).astype(int)):
        fr = next(wid.klatki(f, f + 1))[1]
        for h, kol in ((ha, (255, 0, 255)), (hb, (255, 255, 0))):
            if h.macierz(f) is not None:
                rysuj_linie(fr, h.macierz(f), S, kol, 2, dys=h.dys)
        a.imshow(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)); a.set_title(f'klatka {f} ({f / wid.fps // 60:02.0f}:{f / wid.fps % 60:04.1f})'); a.axis('off')
    plt.tight_layout(); plt.savefig(FOL.film / 'porownanie_klatki.jpg', dpi=80); plt.show()
else:
    print('porównanie pominięte (POROWNANIE=False albo brak', STARA if not STARA.exists() else CALIB, ')')""")

PODGLAD = (KOD, K[11][1].replace("#@title 7.", "#@title 8.", 1))
KOMORKI = [TYTUL, USTAWIENIA, K[2], KAL_MD, KAL] + list(K[5:10]) + [FILM_KOM, POROWNANIE, PODGLAD]

nb = {"cells": [], "nbformat": 4, "nbformat_minor": 0,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "A100"},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}}}
for typ, src in KOMORKI:
    c = {"cell_type": typ, "metadata": {}, "source": src.splitlines(keepends=True)}
    if typ == KOD:
        c.update(execution_count=None, outputs=[])
    nb["cells"].append(c)
out = TU / "stal_v4.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
print(out)
