"""
tory.py — wczytanie wyniku MOT (frame,id,x,y,w,h,score,...) i rzut stop zawodnikow na murawe.
"""

import numpy as np
import pandas as pd

KOLUMNY = ["frame", "id", "x", "y", "w", "h", "score"]


def wczytaj(sciezka_albo_tablica):
    if isinstance(sciezka_albo_tablica, (str, bytes)) or hasattr(sciezka_albo_tablica, "__fspath__"):
        d = pd.read_csv(sciezka_albo_tablica, header=None).iloc[:, :7]
    else:
        d = pd.DataFrame(np.asarray(sciezka_albo_tablica)[:, :7])
    d.columns = KOLUMNY
    d["frame"], d["id"] = d.frame.astype(int), d.id.astype(int)
    return d.sort_values(["id", "frame"]).reset_index(drop=True)


def na_murawe(d, hom):
    """Dodaje X, Y [m] = rzut dolnego srodka ramki (stopy); NaN w klatkach bez kalibracji."""
    d = d.copy()
    if hom is None:
        d["X"] = d["Y"] = np.nan
        return d
    XY = hom.img2pitch(d.frame.values, np.c_[d.x + d.w / 2, d.y + d.h])
    d["X"], d["Y"] = XY[:, 0], XY[:, 1]
    return d
