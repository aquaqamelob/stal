"""
dystorsja.py — dystorsja radialna obiektywu (beczka/poduszka), jedna liczba k1 na film.

Model: punkt obrazu bez dystorsji p_u -> z dystorsja p_d = c + (p_u - c) * (1 + k1 * r^2),
r = |p_u - c| / s, c = srodek kadru, s = polowa szerokosci (r = 1 na srodku lewej/prawej krawedzi).
k1 < 0: beczka (szeroki obiektyw drona: proste linie przy brzegu kadru wygiete do srodka).
k1 = 0: brak dystorsji — wszystko dziala jak przed v4 (stare calib.npz nie maja k1).
Homografia z kalibracji v4 dziala w obrazie wyprostowanym; do rysowania na klatce: znieksztalc(), do punktow
z klatki (stopy zawodnikow): wyprostuj().
"""

import numpy as np


class Dystorsja:
    def __init__(self, k1=0.0, W=1920, H=1080):
        self.k1 = float(k1)
        self.c = np.array([W / 2.0, H / 2.0])
        self.s = W / 2.0

    @property
    def zero(self):
        return self.k1 == 0.0

    @property
    def r_max(self):
        """Zakres, w ktorym model ma sens: przy beczce (k1 < 0) dalej niz r_zagiecia wzor 'zawija' punkty z powrotem
        do kadru. Rog kadru to r ~ 1.15; dalej punkty i tak sa poza obrazem."""
        r = 2.0
        if self.k1 < 0:
            r = min(r, 0.9 * np.sqrt(1.0 / (3.0 * -self.k1)))
        return r

    def w_zakresie(self, p_u):
        """Punkt obrazu wyprostowanego, dla ktorego znieksztalcenie jest wiarygodne (nie za daleko od kadru)."""
        d = (np.asarray(p_u, float) - self.c) / self.s
        return np.sum(d * d, axis=-1) < self.r_max ** 2

    def znieksztalc(self, p):
        p = np.asarray(p, float)
        if self.zero:
            return p
        d = (p - self.c) / self.s
        r2 = np.minimum(np.sum(d * d, axis=-1, keepdims=True), self.r_max ** 2)
        return self.c + d * (1 + self.k1 * r2) * self.s

    def wyprostuj(self, p, iteracje=8):
        p = np.asarray(p, float)
        if self.zero:
            return p
        dd = (p - self.c) / self.s
        du = dd.copy()
        for _ in range(iteracje):
            r2 = np.sum(du * du, axis=-1, keepdims=True)
            du = dd / (1 + self.k1 * r2)
        return self.c + du * self.s

    @classmethod
    def z_npz(cls, c, W, H):
        """Z otwartego calib.npz (np.load); brak klucza k1 -> bez dystorsji."""
        k1 = float(c["k1"]) if "k1" in getattr(c, "files", []) else 0.0
        return cls(k1, W, H)
