"""
scalanie.py — sklejanie torow, ktore tracker przerwal (zawodnik wyszedl z kadru / byl zasloniety
i wrocil z nowym ID), po POZYCJI NA MURAWIE. Offline, na gotowym tracks.txt; Deep-EIoU bez zmian.

Dlaczego tak: Deep-EIoU laczy po nakladaniu sie ramek w obrazie (ReID tylko gdy sie nakladaja).
Po dluzszej nieobecnosci zawodnik jest juz kilka metrow dalej (a kamera gdzie indziej) -> nowe ID.
Na murawie wiadomo, gdzie zniknal i jak szybko mogl sie przemiescic.

Para (koniec A -> poczatek B) jest mozliwa, gdy:
  0 < przerwa <= max_luka_s,
  odleglosc na murawie <= r0 + v_sr * przerwa   (v_sr = srednia, nie sprint — pelny sprint przez cala
                                                 przerwe jest rzadki, a luzniejsza bramka = wiecej pomylek),
  oba tory maja >= min_klatek i pozycje z kalibracji.
Wybor: algorytm wegierski na koszcie odleglosc/dozwolona; para przyjeta tylko gdy JEDNOZNACZNA
(drugi kandydat dla A i dla B wyraznie gorszy: koszt >= jednoznacznosc * najlepszy). Wsrod kolegow
w jednym miejscu lepiej zostawic dwa ID niz skleic zlego zawodnika.
"""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class ParamScalania:
    max_luka_s: float = 8.0
    r0: float = 2.0             # [m] szum stop + kalibracji
    v_sr: float = 5.0           # [m/s] dozwolona srednia predkosc w przerwie
    v_ekstrapolacja_s: float = 0.5   # przez tyle sekund przerwy przesuwamy koniec A z jego predkoscia
    min_klatek: int = 5
    n_pozycji: int = 5          # z tylu klatek na koncu/poczatku liczona pozycja (mediana)
    jednoznacznosc: float = 1.6
    wyglad_max: float = 0.25    # max (1 - cos)/2 miedzy wygladem konca A i poczatku B (jak appearance_thresh
                                # w Deep-EIoU) — rozdziela druzyny; uzywane, gdy podano cechy
    waga_wygladu: float = 1.0   # koszt = odleglosc/dozwolona + waga * wyglad/wyglad_max


def _konce(d, fps, P):
    rows = []
    for tid, g in d.groupby("id", sort=False):
        g = g.sort_values("frame")
        ok = g.dropna(subset=["X"])
        if len(g) < P.min_klatek or len(ok) < 2:
            continue
        k, p = ok.iloc[-P.n_pozycji:], ok.iloc[:P.n_pozycji]
        v = np.zeros(2)
        ost = ok.iloc[-min(len(ok), 10):]
        if len(ost) >= 2 and ost.frame.iloc[-1] > ost.frame.iloc[0]:
            dt = (ost.frame.iloc[-1] - ost.frame.iloc[0]) / fps
            v = (ost[["X", "Y"]].values[-1] - ost[["X", "Y"]].values[0]) / dt
            sp = np.linalg.norm(v)
            if sp > 8:
                v *= 8 / sp
        rows.append(dict(id=tid, s=int(g.frame.iloc[0]), e=int(g.frame.iloc[-1]),
                         ps=np.median(p[["X", "Y"]].values, 0), pe=np.median(k[["X", "Y"]].values, 0), v=v))
    return rows


def _cos(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def pary(d, fps, P=None, cechy=None):
    """Lista (id_A, id_B, koszt) przyjetych sklejen. cechy: {id: (wyglad_poczatku, wyglad_konca)} z ReID."""
    P = P or ParamScalania()
    T = _konce(d, fps, P)
    if len(T) < 2:
        return []
    n = len(T)
    S = np.array([t["s"] for t in T])
    E = np.array([t["e"] for t in T])
    C = np.full((n, n), np.inf)
    for a in range(n):
        gap = S - E[a]
        for b in np.flatnonzero((gap > 0) & (gap <= P.max_luka_s * fps)):
            g = gap[b] / fps
            pred = T[a]["pe"] + T[a]["v"] * min(g, P.v_ekstrapolacja_s)
            dist = np.linalg.norm(T[b]["ps"] - pred)
            dozw = P.r0 + P.v_sr * g
            if dist > dozw:
                continue
            koszt = dist / dozw
            if cechy is not None and T[a]["id"] in cechy and T[b]["id"] in cechy:
                wd = (1 - _cos(cechy[T[a]["id"]][1], cechy[T[b]["id"]][0])) / 2
                if wd > P.wyglad_max:
                    continue
                koszt += P.waga_wygladu * wd / P.wyglad_max
            C[a, b] = koszt
    if not np.isfinite(C).any():
        return []
    r, c = linear_sum_assignment(np.where(np.isfinite(C), C, 1e6))
    wynik = []
    for a, b in zip(r, c):
        if not np.isfinite(C[a, b]):
            continue
        best = C[a, b]
        inne_a = np.delete(C[a], b)
        inne_b = np.delete(C[:, b], a)
        drugi = min(inne_a.min() if len(inne_a) else np.inf, inne_b.min() if len(inne_b) else np.inf)
        if drugi >= P.jednoznacznosc * max(best, 0.05):
            wynik.append((T[a]["id"], T[b]["id"], float(best)))
    return wynik


def scal(d, fps, P=None, cechy=None):
    """Zwraca (d z nowa kolumna id po sklejeniu, lista par). Laczy lancuchy A->B->C."""
    pr = pary(d, fps, P, cechy)
    nast = {a: b for a, b, _ in pr}
    poprz = {b: a for a, b, _ in pr}
    mapa = {}
    for tid in d.id.unique():
        if tid in poprz:
            continue
        cur, root = tid, tid
        while cur is not None:
            mapa[cur] = root
            cur = nast.get(cur)
    d = d.copy()
    d["id_oryg"] = d.id
    d["id"] = d.id.map(lambda i: mapa.get(i, i)).astype(int)
    return d, pr


def opis(P=None):
    return asdict(P or ParamScalania())
