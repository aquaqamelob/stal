"""
boisko.py — linie boiska w metrach i minimapa (widok z gory) dla wszystkich dzialow.

Uklad jak w kalibracji: srodek = (0, 0), x wzdluz boiska [-52.5, 52.5], y w poprzek [-34, 34] (105 x 68 m).
"""

import cv2
import numpy as np

DLUGOSC, SZEROKOSC = 105.0, 68.0


def linie_boiska(gestosc=1.0):
    """Odcinki linii boiska [n, 2, 2] w metrach. Proste dzielone na kawalki, zeby rzut przez H przy szerokim
    kadrze (punkt za kamera) dalo sie odciac per odcinek, a nie tracic cala linie."""
    S = []

    def seg(p, n=1):
        p = np.asarray(p, float)
        for a, b in zip(p[:-1], p[1:]):
            t = np.linspace(0, 1, n + 1)[:, None]
            q = a + t * (b - a)
            S.extend(zip(q[:-1], q[1:]))

    k = max(1, int(round(10 * gestosc)))
    seg([(-52.5, -34), (52.5, -34), (52.5, 34), (-52.5, 34), (-52.5, -34)], k)
    seg([(0, -34), (0, 34)], k)
    a = np.linspace(0, 2 * np.pi, 90)
    seg(np.c_[9.15 * np.cos(a), 9.15 * np.sin(a)])
    for s in (-1, 1):
        for y0, x1 in [(20.16, 36), (9.16, 47)]:
            seg([(s * 52.5, -y0), (s * x1, -y0), (s * x1, y0), (s * 52.5, y0)], 3)
        a = (0 if s < 0 else np.pi) + np.linspace(-0.9273, 0.9273, 20)
        seg(np.c_[s * 41.5 + 9.15 * np.cos(a), 9.15 * np.sin(a)])
    return np.array(S)


def rzut(Hm, xy):
    """Boisko [m] -> obraz [px] przez H (boisko->obraz). Zwraca (uv, w); w > 0 = punkt przed kamera."""
    q = np.c_[np.asarray(xy, float).reshape(-1, 2), np.ones(len(np.asarray(xy).reshape(-1, 2)))] @ Hm.T
    w = q[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return q[:, :2] / w[:, None], w


def odrzut(Hinv, uv):
    """Obraz [px] -> boisko [m] przez H^-1. Zwraca (xy, w); znak w mowi, czy piksel jest pod horyzontem."""
    q = np.c_[np.asarray(uv, float).reshape(-1, 2), np.ones(len(np.asarray(uv).reshape(-1, 2)))] @ Hinv.T
    w = q[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return q[:, :2] / w[:, None], w


def rysuj_linie(img, Hm, S=None, kolor=(255, 255, 0), grubosc=2, dys=None):
    """Linie boiska z kalibracji na klatce (czy homografia siedzi na murawie).
    dys: Dystorsja (v4) — linie zageszczane i znieksztalcane jak w obiektywie (proste przy brzegu sie wyginaja)."""
    S = linie_boiska() if S is None else S
    if dys is not None and not dys.zero:
        t = np.linspace(0, 1, 9)[:, None]
        S = np.concatenate([np.stack([a + t[:-1] * (b - a), a + t[1:] * (b - a)], 1) for a, b in S])
    uv, w = rzut(Hm, S.reshape(-1, 2))
    if dys is not None and not dys.zero:
        w = np.where(dys.w_zakresie(np.nan_to_num(uv, nan=1e9)), w, -1.0)   # daleko poza kadrem: nie rysuj
        uv = dys.znieksztalc(uv)
    uv, w = uv.reshape(-1, 2, 2), w.reshape(-1, 2)
    lim = 4 * max(img.shape[:2])
    ok = (w > 0).all(1) & np.isfinite(uv).all((1, 2)) & (np.abs(uv) < lim).all((1, 2))
    if ok.any():
        cv2.polylines(img, list(np.round(uv[ok]).astype(np.int32)), False, kolor, grubosc, cv2.LINE_AA)
    return img


class Minimapa:
    """Boisko z gory w prawym gornym rogu klatki.

    Orientacja z pierwszej poprawnej homografii: lewo na obrazie = lewo na minimapie, blizsza linia boczna
    na dole — tak jak widzi to kamera, wiec latwo porownac minimape z obrazem.
    """

    TLO, LINIE = (40, 110, 40), (235, 235, 235)

    def __init__(self, W, H, Hinv_ref=None, szer=0.3, margines=15, przezroczystosc=0.85):
        self.W, self.H, self.alfa = W, H, przezroczystosc
        self.mw = int(szer * W)
        self.pad = max(6, int(0.05 * self.mw))
        self.k = (self.mw - 2 * self.pad) / DLUGOSC
        self.mh = int(SZEROKOSC * self.k + 2 * self.pad)
        self.X0, self.Y0 = W - self.mw - margines, margines
        self.SX = self.SY = 1.0
        self.wznak = 1.0
        if Hinv_ref is not None:
            p, w = odrzut(Hinv_ref, [[.2 * W, .9 * H], [.8 * W, .9 * H], [.5 * W, .95 * H], [.5 * W, .55 * H]])
            if np.isfinite(p).all():
                self.SX = 1.0 if p[1, 0] > p[0, 0] else -1.0
                self.SY = 1.0 if p[2, 1] < p[3, 1] else -1.0
                self.wznak = float(np.sign(w[2])) or 1.0
        self.lw = max(1, int(round(self.mw / 400)))
        self.r = max(3, int(round(0.9 * self.k)))
        self.baza = np.full((self.mh, self.mw, 3), self.TLO, np.uint8)
        S = linie_boiska(0.1)
        cv2.polylines(self.baza, list(self.m(S.reshape(-1, 2)).reshape(-1, 2, 2)), False, self.LINIE, self.lw,
                      cv2.LINE_AA)
        for x in (-41.5, 0, 41.5):
            cv2.circle(self.baza, tuple(self.m([(x, 0)])[0]), self.lw, self.LINIE, -1)
        b = np.linspace(0, 1, 40)
        self._ramka = np.r_[np.c_[b * W, 0 * b], np.c_[0 * b + W, b * H], np.c_[(1 - b) * W, 0 * b + H],
                            np.c_[0 * b, (1 - b) * H]]

    def m(self, xy):
        """Metry -> piksele minimapy (int)."""
        xy = np.asarray(xy, float).reshape(-1, 2)
        return np.round(np.c_[self.pad + (self.SX * xy[:, 0] + 52.5) * self.k,
                              self.pad + (34 - self.SY * xy[:, 1]) * self.k]).astype(np.int32)

    def nowa(self):
        return self.baza.copy()

    def pole_widzenia(self, mm, Hinv, alfa=0.12):
        """Jasny wielokat: ta czesc boiska, ktora widac w kadrze."""
        g, w = odrzut(Hinv, self._ramka)
        g = g[(np.sign(w) == self.wznak) & np.isfinite(g).all(1) & (np.linalg.norm(g, axis=1) < 150)]
        if len(g) >= 3:
            g = np.c_[np.clip(g[:, 0], -60, 60), np.clip(g[:, 1], -40, 40)]
            ov = mm.copy()
            cv2.fillPoly(ov, [self.m(g)], (255, 255, 255))
            cv2.addWeighted(ov, alfa, mm, 1 - alfa, 0, dst=mm)
        return mm

    def kropka(self, mm, xy, kolor, napis=None, r=None):
        r = r or self.r
        c = tuple(self.m([xy])[0])
        cv2.circle(mm, c, r, kolor, -1, cv2.LINE_AA)
        cv2.circle(mm, c, r, (255, 255, 255), 1, cv2.LINE_AA)
        if napis:
            cv2.putText(mm, str(napis), (c[0] + r, c[1] - r), cv2.FONT_HERSHEY_SIMPLEX, 0.33 * self.mw / 600,
                        (255, 255, 255), 1, cv2.LINE_AA)

    def slad(self, mm, xy, kolor):
        if len(xy) > 1:
            cv2.polylines(mm, [self.m(xy)], False, kolor, 1, cv2.LINE_AA)

    def wklej(self, img, mm):
        y0, x0 = self.Y0, self.X0
        roi = img[y0:y0 + self.mh, x0:x0 + self.mw]
        cv2.addWeighted(mm, self.alfa, roi, 1 - self.alfa, 0, dst=roi)
        cv2.rectangle(img, (x0, y0), (x0 + self.mw - 1, y0 + self.mh - 1), (255, 255, 255), 1)
        return img


def na_boisku(xy, margines=0.0):
    xy = np.asarray(xy).reshape(-1, 2)
    return (np.abs(xy[:, 0]) <= DLUGOSC / 2 + margines) & (np.abs(xy[:, 1]) <= SZEROKOSC / 2 + margines)
