"""
diagnoza.py — jak dobrze trzyma sie tracking, BEZ recznie oznaczonej prawdy, z pomoca homografii.

Miary (im mniej, tym lepiej, poza pokryciem):
  id_wszystkich        ile roznych ID — na boisku jest ~25 osob, wiec duzo wiecej = rozbite tory
  nowych_id_na_min     tempo pojawiania sie nowych ID
  teleporty            (v3) zdarzenia, gdy jedno ID przeskakuje po murawie: mediana pozycji z 0.2 s po
                       chwili t lezy dalej od mediany z 0.2 s przed t, niz zawodnik zdazy przebiec
                       (r0 1 m + 9 m/s * odstep srodkow okien) = przejecie cudzego ID / zamiana z kims
                       stojacym >= ~3 m dalej. Zamian z sasiadem blizej niz ~3 m ta miara nie widzi.
  teleporty_v2         stara miara (> 12 m/s na 3 klatkach, czyli skok > 1.2 m w 0.1 s przy 30 fps): na pelnej
                       polowie 1748 zdarzen przy 78 wedlug metryk w pikselach — liczy glownie drgania stop
                       i kalibracji (p95 0.5 m miedzy klatkami). Zostawiona tylko do porownan ze starymi logami.
  poza_boiskiem_proc   wiersze ze stopami poza boiskiem + 3 m (lawka, trybuny) — smieciowe tory
  kandydaci_sklejenia  przerwane tory, ktore wedlug murawy (i wygladu, jesli podany) sa tym samym
                       zawodnikiem — co da scalanie
  mediana_dl_toru_s    typowa dlugosc toru

To sa wskazniki, nie prawda: porownuj dwa przebiegi na TYM SAMYM fragmencie (A/B), a nie liczby
z roznych filmow. Teleporty moga tez pochodzic z bledu kalibracji w danej klatce.
"""

import numpy as np
import pandas as pd

from ..wspolne.homografia import na_boisku
from .scalanie import ParamScalania, pary
from .tory import na_murawe, wczytaj


def teleporty(d, fps, v_max=9.0, r0=1.0, okno_s=0.2, max_luka=5):
    """Liczba skokow ID na murawie (v3). Dla kazdej chwili t: mediana pozycji z `okno_s` przed i z `okno_s` po
    (mediana gasi drgania stop i kalibracji oraz pojedyncze zle klatki); skok, gdy odleglosc median > r0 +
    v_max * odstep srodkow okien. Ciag sasiednich chwil = jedno zdarzenie. Okna tylko w ciaglych fragmentach toru
    (przerwa <= max_luka klatek)."""
    from numpy.lib.stride_tricks import sliding_window_view as okna
    k = max(3, int(round(okno_s * fps)))
    zd = 0
    for _, g in d.dropna(subset=["X"]).groupby("id"):
        if len(g) < 2 * k:
            continue
        f = g.frame.values.astype(float)
        P = g[["X", "Y"]].values
        M = np.median(okna(P, k, axis=0), axis=-1)               # M[j] = mediana P[j:j+k]
        c = okna(f, k).mean(-1)                                  # srodek okna [klatka]
        span = okna(f, k)[:, -1] - okna(f, k)[:, 0]              # ciaglosc okna
        B, A = M[:-k], M[k:]                                     # przed t = f[i], po t; i = k..n-k
        dt = (c[k:] - c[:-k]) / fps
        ciagle = (span[:-k] <= k - 1 + max_luka) & (span[k:] <= k - 1 + max_luka) & \
                 (f[k:len(f) - k + 1] - f[k - 1:len(f) - k] <= 1 + max_luka)
        zle = ciagle & (np.linalg.norm(A - B, axis=1) > r0 + v_max * dt)
        zd += int(np.sum(zle[1:] & ~zle[:-1]) + zle[0]) if len(zle) else 0
    return zd


def teleporty_v2(d, fps, v_max=12.0, k=3, max_luka=5):
    """Stara miara (v2): liczba zdarzen (ciagi klatek) z predkoscia na murawie > v_max na odcinku k klatek."""
    zd = 0
    for _, g in d.dropna(subset=["X"]).groupby("id"):
        if len(g) <= k:
            continue
        f, X, Y = g.frame.values, g.X.values, g.Y.values
        dt = (f[k:] - f[:-k])
        ok = dt <= k + max_luka
        v = np.hypot(X[k:] - X[:-k], Y[k:] - Y[:-k]) / (dt / fps)
        zle = ok & (v > v_max)
        zd += int(np.sum(zle[1:] & ~zle[:-1]) + zle[0]) if len(zle) else 0
    return zd


def diagnoza(tracks, fps, hom=None, cechy=None, P=None):
    d = tracks if isinstance(tracks, pd.DataFrame) else wczytaj(tracks)
    if "X" not in d:
        d = na_murawe(d, hom)
    n_kl = d.frame.max() - d.frame.min() + 1 if len(d) else 0
    dl = d.groupby("id").frame.agg(lambda f: (f.max() - f.min() + 1) / fps)
    ok = np.isfinite(d.X.values)
    poza = ok & ~na_boisku(np.nan_to_num(d[["X", "Y"]].values), 3.0)
    return dict(
        klatek=int(n_kl), minut=round(n_kl / fps / 60, 2),
        id_wszystkich=int(d.id.nunique()),
        id_dluzszych_niz_1s=int((dl >= 1).sum()),
        nowych_id_na_min=round(d.id.nunique() / max(n_kl / fps / 60, 1e-9), 1),
        srednio_torow_na_klatke=round(len(d) / max(n_kl, 1), 1),
        mediana_dl_toru_s=round(float(dl.median()), 1) if len(dl) else None,
        teleporty=teleporty(d, fps) if ok.any() else None,
        teleporty_v2=teleporty_v2(d, fps) if ok.any() else None,
        poza_boiskiem_proc=round(100 * poza.sum() / max(ok.sum(), 1), 1) if ok.any() else None,
        kandydaci_sklejenia=len(pary(d, fps, P or ParamScalania(), cechy)) if ok.any() else None,
        z_kalibracja_proc=round(100 * ok.mean(), 1) if len(d) else None)


def porownaj(przebiegi):
    """{nazwa: dict z diagnoza()} -> tabela do wyswietlenia."""
    return pd.DataFrame(przebiegi).T


def wczytaj_cechy(sciezka):
    """cechy.npz z stal_track.py -> {id: (poczatek, koniec)}."""
    c = np.load(sciezka)
    return {int(i): (p, k) for i, p, k in zip(c["id"], c["poczatek"], c["koniec"])}
