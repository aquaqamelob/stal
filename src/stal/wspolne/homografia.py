"""
homografia.py — homografie z kalibracji (calib.npz z notatnika PnLCalib): obraz <-> boisko [m].

calib.npz: H_img_from_pitch [N,3,3] (NaN gdy brak kalibracji), valid [N], fps, width, height,
opcjonalnie start_frame (v2): wiersz i = klatka filmu start_frame + i. Wszystkie metody biora NUMER KLATKI FILMU
(od 0), przesuniecie robi klasa — kalibracja liczona na fragmencie od 2. minuty pasuje do torow z calego filmu.
Uklad boiska jak w kalibracji: srodek = (0, 0), x wzdluz boiska [-52.5, 52.5], y w poprzek [-34, 34].

Co daje pilce:
  - oczekiwana srednica pilki w pikselach w danym miejscu kadru (0.22 m przeniesione przez H) — odrzuca
    "pilki" za duze (glowy, buty, koszulki) i za male (szum), niezaleznie od zoomu kamery,
  - pozycja w metrach — ruch pilki bez ruchu kamery (pan/zoom), bramki predkosci w m/s,
  - kompensacja ruchu kamery miedzy klatkami (H_t . H_s^-1) przy laczeniu w tor,
  - nieruchome falszywki przyklejone do boiska (punkt karny, logo, pacholek) wykrywane mimo ruchu kamery.

Uwaga: rzut pilki NA MURAWE. Pilka w powietrzu rzutuje sie dalej od kamery niz lezy naprawde — dlatego
pozycja w metrach to "pozycja na murawie" i bramki predkosci sa celowo luzne, a filtr "poza boiskiem"
jest tylko kara, nie odrzuceniem (wysoka pilka nad dalsza linia rzutuje sie kilkadziesiat metrow dalej).
"""

import numpy as np

DLUGOSC, SZEROKOSC = 105.0, 68.0


class Homografia:
    def __init__(self, sciezka=None, H=None, valid=None, skala=(1.0, 1.0), start_frame=0, k1=0.0):
        if sciezka is not None:
            c = np.load(sciezka)
            H, valid = c["H_img_from_pitch"].astype(np.float64), c["valid"].astype(bool)
            self.fps = float(c["fps"]) if "fps" in c else None
            self.wh = (int(c["width"]), int(c["height"])) if "width" in c else None
            start_frame = int(c["start_frame"]) if "start_frame" in c else 0
            k1 = float(c["k1"]) if "k1" in c.files else 0.0        # v4: dystorsja obiektywu (brak = 0)
        else:
            self.fps, self.wh = None, None
        self.k1 = float(k1)
        self.f0 = int(start_frame)
        H = np.array(H, np.float64)
        valid = np.asarray(valid, bool) & np.isfinite(H).all(axis=(1, 2))
        if skala != (1.0, 1.0):                       # kalibracja z innej rozdzielczosci niz film
            S = np.diag([skala[0], skala[1], 1.0])
            H = S @ H
        self.H, self.valid, self.N = H, valid, len(H)
        self.ustaw_dystorsje(*(self.wh or (1920, 1080)))
        self.Hinv = np.full_like(H, np.nan)
        if valid.any():
            self.Hinv[valid] = np.linalg.inv(H[valid])

    def ustaw_dystorsje(self, W, H):
        """Homografia v4 dziala w obrazie wyprostowanym; dys przelicza punkty klatki <-> wyprostowane."""
        from .dystorsja import Dystorsja
        self.dys = Dystorsja(self.k1, W, H)

    @classmethod
    def dla_filmu(cls, sciezka, W, H):
        h = cls(sciezka)
        if h.wh and h.wh != (W, H):
            print(f"[homografia] kalibracja {h.wh}, film {(W, H)} — skaluje homografie")
            n = cls(sciezka=None, H=h.H, valid=h.valid, skala=(W / h.wh[0], H / h.wh[1]), start_frame=h.f0, k1=h.k1)
            n.fps, n.wh = h.fps, (W, H)
            n.ustaw_dystorsje(W, H)
            return n
        if not h.wh:
            h.ustaw_dystorsje(W, H)
        return h

    @property
    def klatki(self):
        """Zakres klatek filmu [od, do) objety kalibracja."""
        return self.f0, self.f0 + self.N

    def ma(self, f):
        i = np.asarray(f, int) - self.f0
        ok = (i >= 0) & (i < self.N)
        out = np.zeros(i.shape, bool)
        out[ok] = self.valid[i[ok]]
        return out

    def macierz(self, f, odwrotna=False):
        """H (boisko -> obraz) albo H^-1 dla klatki filmu f; None gdy brak kalibracji."""
        if not self.ma([f])[0]:
            return None
        return (self.Hinv if odwrotna else self.H)[int(f) - self.f0]

    def pokrycie(self):
        return float(self.valid.mean()) if self.N else 0.0

    def _zastosuj(self, M, f, pts):
        f, pts = np.asarray(f, int), np.asarray(pts, np.float64).reshape(-1, 2)
        out = np.full((len(pts), 2), np.nan)
        ok = self.ma(f)
        if ok.any():
            q = np.einsum("nij,nj->ni", M[f[ok] - self.f0], np.c_[pts[ok], np.ones(ok.sum())])
            w = q[:, 2:3]
            bad = np.abs(w[:, 0]) < 1e-12
            w[bad] = np.nan
            out[ok] = q[:, :2] / w
        return out

    def img2pitch(self, f, uv):
        """Piksele -> metry na murawie (NaN gdy brak kalibracji w klatce f). Z dystorsja (v4): najpierw wyprostuj."""
        return self._zastosuj(self.Hinv, f, self.dys.wyprostuj(np.asarray(uv, np.float64).reshape(-1, 2)))

    def pitch2img(self, f, xy):
        return self.dys.znieksztalc(self._zastosuj(self.H, f, xy))

    def przenies(self, f_z, f_do, uv):
        """Punkt obrazu z klatki f_z do klatki f_do (kompensacja ruchu kamery przez murawe)."""
        return self.pitch2img(f_do, self.img2pitch(f_z, uv))

    def srednica_px(self, f, uv, d=0.22):
        """Oczekiwana srednica pilki [px] lezacej w punkcie uv. Liczymy przesuniecie o d metrow wzdluz obu
        osi boiska i bierzemy WIEKSZE — kierunek nieskrocony perspektywa ~ rozmiar kuli w obrazie."""
        f = np.asarray(f, int)
        p = self.img2pitch(f, uv)
        b = self.pitch2img(f, p)
        dx = self.pitch2img(f, p + [d, 0.0])
        dy = self.pitch2img(f, p + [0.0, d])
        return np.maximum(np.linalg.norm(dx - b, axis=1), np.linalg.norm(dy - b, axis=1))


def na_boisku(xy, margines=0.0):
    xy = np.asarray(xy)
    return (np.abs(xy[:, 0]) <= DLUGOSC / 2 + margines) & (np.abs(xy[:, 1]) <= SZEROKOSC / 2 + margines)
