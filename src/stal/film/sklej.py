"""
sklej.py — jeden film z wynikow wszystkich dzialow:

  cyjan            linie boiska z kalibracji (czy homografia siedzi na murawie)
  ramki + ID       zawodnicy z McByte; kolor = ID (staly przez caly film)
  prawy gorny rog  minimapa: pole widzenia kamery, zawodnicy (stopy przez homografie) ze sladem,
                   opcjonalnie pilka (bialy punkt)
  dol              klatka, czas, ile osob, czy jest kalibracja

Obok filmu zapisuje pozycje.csv (frame, id, x_m, y_m, na_boisku) — pozycje zawodnikow na murawie,
wejscie dla dalszej analizy (posiadanie, zdarzenia).
"""

import colorsys
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from ..wspolne.boisko import Minimapa, linie_boiska, na_boisku, odrzut, rysuj_linie
from ..wspolne.homografia import Homografia
from ..wspolne.wideo import Wideo, Zapis


def kolor_id(i):
    """Staly, dobrze rozroznialny kolor BGR dla ID (zloty podzial na kole barw)."""
    h = (int(i) * 0.6180339887) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.75, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def wczytaj_tory(sciezka):
    d = pd.read_csv(sciezka, header=None).iloc[:, :7]
    d.columns = ["frame", "id", "x", "y", "w", "h", "score"]
    d["frame"], d["id"] = d.frame.astype(int), d.id.astype(int)
    return d


def renderuj(film, calib, tory, out, start_s=0.0, dl_s=0.0, pilka=None, linie=True, minimapa=True,
             slad_s=1.0, wygladzanie=0.5, margines_m=3.0, szer_minimapy=0.3, crf=23):
    """film + calib.npz + tory.txt (McByte) -> out (mp4) i pozycje.csv obok.

    start_s / dl_s: fragment filmu (0 = od poczatku / do konca). Klatki poza kalibracja i torami
    sa po prostu bez nakladek (np. film dluzszy niz policzony fragment).
    pilka: opcjonalnie DataFrame / CSV z kolumnami frame, cx, cy (+ x_m, y_m) — np. tor_pilki.csv.
    """
    wid = Wideo(film)
    f0, f1 = wid.zakres(start_s, dl_s)
    hom = Homografia.dla_filmu(calib, wid.W, wid.H) if calib else None
    d = wczytaj_tory(tory) if tory else pd.DataFrame(columns=["frame", "id", "x", "y", "w", "h", "score"])
    d = d[(d.frame >= f0) & (d.frame < f1)]
    po_klatce = {f: g[["id", "x", "y", "w", "h"]].to_numpy() for f, g in d.groupby("frame")}

    pk = None
    if pilka is not None:
        pk = pd.read_csv(pilka) if isinstance(pilka, (str, Path)) else pilka
        pk = pk.set_index("frame")

    if hom is not None and hom.valid.any():
        fv = hom.f0 + int(np.flatnonzero(hom.valid)[0])
        mini = Minimapa(wid.W, wid.H, hom.macierz(fv, odwrotna=True), szer=szer_minimapy)
        pokr = hom.ma(np.arange(f0, f1)).mean()
        print(f"[film] kalibracja: klatki {hom.klatki[0]}..{hom.klatki[1] - 1}, pokrywa {100 * pokr:.0f}% fragmentu")
    else:
        mini = Minimapa(wid.W, wid.H, None, szer=szer_minimapy)
        print("[film] bez kalibracji: bez linii boiska, minimapa pusta")
    print(f"[film] {wid}, klatki {f0}..{f1 - 1}, tory: {d.id.nunique()} ID")

    S = linie_boiska()
    gladkie = {}
    slady = defaultdict(lambda: deque(maxlen=max(2, int(slad_s * wid.fps))))
    pozycje = []
    fs = max(0.5, wid.H / 1080 * 0.6)
    out = Path(out)
    with Zapis(out, wid.W, wid.H, wid.fps, crf=crf) as zap:
        for f, fr in tqdm(wid.klatki(f0, f1), total=f1 - f0, desc="film", mininterval=2):
            Hm = hom.macierz(f) if hom is not None else None
            Hinv = hom.macierz(f, odwrotna=True) if hom is not None else None
            rows = po_klatce.get(f, np.zeros((0, 5)))
            mm = mini.nowa() if minimapa else None

            if Hm is not None and linie:
                rysuj_linie(fr, Hm, S, (255, 255, 0), 2)
            if Hinv is not None and minimapa:
                mini.pole_widzenia(mm, Hinv)

            # zawodnicy: stopy (dol-srodek ramki) -> murawa
            if len(rows) and Hinv is not None:
                xy, w = odrzut(Hinv, np.c_[rows[:, 1] + rows[:, 3] / 2, rows[:, 2] + rows[:, 4]])
                przed = np.sign(w) == mini.wznak
            else:
                xy, przed = np.full((len(rows), 2), np.nan), np.zeros(len(rows), bool)

            for (pid, x, y, bw, bh), p, ok in zip(rows, xy, przed):
                pid = int(pid)
                kol = kolor_id(pid)
                x1, y1, x2, y2 = int(x), int(y), int(x + bw), int(y + bh)
                cv2.rectangle(fr, (x1, y1), (x2, y2), kol, 2)
                cv2.putText(fr, str(pid), (x1, max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, fs, kol, 2, cv2.LINE_AA)
                if not ok or not np.isfinite(p).all():
                    continue
                boisko = bool(na_boisku(p, margines_m)[0])
                pozycje.append((f, pid, p[0], p[1], int(boisko)))
                if not boisko or not minimapa:
                    continue
                if pid in gladkie and f - gladkie[pid][2] <= 5 and wygladzanie > 0:
                    p = wygladzanie * gladkie[pid][:2] + (1 - wygladzanie) * p
                gladkie[pid] = np.r_[p, f]
                slady[pid].append(p)
                mini.slad(mm, np.array(slady[pid]), kol)
                mini.kropka(mm, p, kol, pid)

            opis_p = ""
            if pk is not None and f in pk.index:
                r = pk.loc[f]
                r = r.iloc[0] if isinstance(r, pd.DataFrame) else r
                if np.isfinite([r.cx, r.cy]).all():
                    cv2.circle(fr, (int(r.cx), int(r.cy)), 12, (255, 255, 255), 2, cv2.LINE_AA)
                bxy = (r.x_m, r.y_m) if "x_m" in r.index else (np.nan, np.nan)
                if minimapa and np.isfinite(bxy).all() and abs(bxy[0]) < 60 and abs(bxy[1]) < 42:
                    mini.kropka(mm, bxy, (255, 255, 255), r=max(3, mini.r - 1))
                opis_p = " | pilka"

            if minimapa:
                if Hinv is None:
                    cv2.putText(mm, "brak kalibracji", (mini.pad, mini.mh - mini.pad), cv2.FONT_HERSHEY_SIMPLEX,
                                0.5 * mini.mw / 600, (255, 255, 255), 1, cv2.LINE_AA)
                mini.wklej(fr, mm)
            stopka = (f"klatka {f} | {f / wid.fps:7.2f} s | osob {len(rows)}"
                      f"{'' if Hm is not None else ' | brak kalibracji'}{opis_p}")
            cv2.putText(fr, stopka, (20, wid.H - 20), cv2.FONT_HERSHEY_SIMPLEX, fs * 1.3, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(fr, stopka, (20, wid.H - 20), cv2.FONT_HERSHEY_SIMPLEX, fs * 1.3, (255, 255, 255), 2,
                        cv2.LINE_AA)
            zap(fr)

    poz = pd.DataFrame(pozycje, columns=["frame", "id", "x_m", "y_m", "na_boisku"])
    poz.round({"x_m": 2, "y_m": 2}).to_csv(out.with_name("pozycje.csv"), index=False)
    print(f"[film] gotowe: {out} | pozycje: {out.with_name('pozycje.csv')} ({len(poz)} wierszy)")
    return str(out)
