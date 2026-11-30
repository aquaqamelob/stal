# -*- coding: utf-8 -*-
"""
stal_boisko.py — homografia z kalibracji (calib.npz) jako pomoc dla trackera Deep-EIoU.

Dziala w srodowisku Deep-EIoU (Python 3.7, stary numpy), bez nowych zaleznosci. Nie zmienia plikow
Deep-EIoU: kompensacja jest wywolywana z petli w stal_track.py, a bramka podmienia w locie funkcje
matching.eiou_distance (oryginal jest wolany w srodku, wynik tylko blokowany).

Po co (co widac w kodzie Deep-EIoU):
  - laczenie idzie po OSTATNIEJ widzianej ramce toru (last_tlwh) powiekszonej o 70-80% (EIoU),
    a ReID wolno uzyc tylko, gdy te ramki sie nakladaja. Kompensacji ruchu kamery nie ma
    (STrack.multi_gmc istnieje, ale nie jest wolane).
  - zgubiony zawodnik "zostaje" w miejscu OBRAZU, gdzie zniknal. Gdy w tym czasie kamera
    sie przesunie, jego ramka odjezdza od niego -> po powrocie nowe ID.

Trzy mechanizmy (kazdy osobno wlaczany):
  kompensacja (CMC)  co klatke ramki WSZYSTKICH torow (sledzonych i zgubionych) przenoszone przez
                     G = H_t . H_{t-1}^-1 (ruch kamery wzgledem murawy): stopy przez G, rozmiar przez
                     lokalna skale G (zoom). Zgubiony zawodnik zostaje przyklejony do murawy.
  bramka             para tor-detekcja odrzucana, gdy stopy sa na murawie dalej niz r0 + v_max*dt.
                     Lapie zamiany przy przecinaniu sie w glebi: ramki nakladaja sie w obrazie,
                     ale zawodnicy stoja kilka metrow od siebie wzdluz osi kamery.
  poza boiskiem      detekcje ze stopami poza boiskiem + margines (lawka, trybuny) nie wchodza do
                     trackera — nie zabieraja ID i nie przejmuja torow zawodnikow.

Klatki bez kalibracji (valid=False): nic nie jest zmieniane (zachowanie jak oryginal).
"""
from __future__ import division, print_function

import numpy as np

DLUGOSC, SZEROKOSC = 105.0, 68.0


def _rzut(M, pts):
    """M (3x3) na punktach (n,2) -> (n,2); NaN gdy punkt za horyzontem."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    q = np.dot(np.c_[pts, np.ones(len(pts))], M.T)
    w = q[:, 2:3]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = q[:, :2] / w
    out[np.abs(w[:, 0]) < 1e-12] = np.nan
    return out


def stopy(tlwh):
    """(n,4) tlwh -> (n,2) dolny srodek ramki = punkt styku z murawa."""
    t = np.asarray(tlwh, dtype=np.float64).reshape(-1, 4)
    return np.c_[t[:, 0] + t[:, 2] / 2.0, t[:, 1] + t[:, 3]]


class Boisko(object):
    def __init__(self, calib, W=None, H=None):
        c = np.load(calib)
        Hs = c["H_img_from_pitch"].astype(np.float64)
        valid = c["valid"].astype(bool) & np.isfinite(Hs).all(axis=(1, 2))
        if W and "width" in c and (int(c["width"]), int(c["height"])) != (W, H):
            S = np.diag([W / float(c["width"]), H / float(c["height"]), 1.0])
            Hs = np.einsum("ij,njk->nik", S, Hs)
            print("[boisko] kalibracja %sx%s, film %sx%s - skaluje" % (int(c["width"]), int(c["height"]), W, H))
        self.Hs, self.valid, self.N = Hs, valid, len(Hs)
        self.t = -1
        self.H = self.Hinv = None
        self.prev_t, self.prev_H = None, None
        self.stat = dict(klatek_z_H=0, kompensacji=0, zablokowane_pary=0, poza_boiskiem=0)

    def ma(self, t):
        return 0 <= t < self.N and bool(self.valid[t])

    def ustaw(self, t):
        """Wolac raz na klatke, przed kompensacja i trackerem."""
        self.t = t
        if self.ma(t):
            self.H = self.Hs[t]
            self.Hinv = np.linalg.inv(self.H)
            self.stat["klatek_z_H"] += 1
        else:
            self.H = self.Hinv = None

    def na_murawe(self, tlwh):
        if self.Hinv is None:
            return np.full((len(tlwh), 2), np.nan)
        return _rzut(self.Hinv, stopy(tlwh))

    # ------------------------------------------------------------ kompensacja ruchu kamery
    def kompensuj(self, tracker):
        """Przenosi ramki wszystkich torow z poprzedniej klatki z H do biezacej."""
        if self.H is None:
            return
        if self.prev_H is not None and self.prev_t is not None and self.t - self.prev_t <= 5:
            G = np.dot(self.H, np.linalg.inv(self.prev_H))
            tory = list(tracker.tracked_stracks) + list(tracker.lost_stracks)
            for tr in tory:
                tr.last_tlwh = przenies_tlwh(tr.last_tlwh, G)
                if getattr(tr, "mean", None) is not None:
                    m = tr.mean.copy()
                    tlwh = np.r_[m[0] - m[2] / 2.0, m[1] - m[3] / 2.0, m[2], m[3]]
                    n = przenies_tlwh(tlwh, G)
                    m[0], m[1], m[2], m[3] = n[0] + n[2] / 2.0, n[1] + n[3] / 2.0, n[2], n[3]
                    tr.mean = m
            if tory:
                self.stat["kompensacji"] += 1
        self.prev_t, self.prev_H = self.t, self.H

    # ------------------------------------------------------------ detekcje poza boiskiem
    def maska(self, det, margines=3.0):
        """det (n,>=4) x1,y1,x2,y2,... -> True = stopy na boisku + margines (albo brak kalibracji)."""
        ok = np.ones(len(det), dtype=bool)
        if self.Hinv is None or len(det) == 0:
            return ok
        tlwh = np.c_[det[:, 0], det[:, 1], det[:, 2] - det[:, 0], det[:, 3] - det[:, 1]]
        p = self.na_murawe(tlwh)
        with np.errstate(invalid="ignore"):
            poza = (np.abs(p[:, 0]) > DLUGOSC / 2 + margines) | (np.abs(p[:, 1]) > SZEROKOSC / 2 + margines)
        return ok & ~poza

    def filtruj(self, det, margines=3.0):
        """Detekcje bez tych ze stopami poza boiskiem + margines (lawka, trybuny)."""
        m = self.maska(det, margines)
        self.stat["poza_boiskiem"] += int((~m).sum())
        return det[m]


def przenies_tlwh(tlwh, G):
    """Ramka przez homografie G: stopy przez G, rozmiar * lokalna skala G (pierwiastek z |det J|)."""
    x, y, w, h = [float(v) for v in tlwh]
    fx, fy = x + w / 2.0, y + h
    p = _rzut(G, [[fx, fy], [fx + 1.0, fy], [fx, fy + 1.0]])
    if not np.isfinite(p).all():
        return np.asarray(tlwh, dtype=np.float64)
    J = np.array([[p[1, 0] - p[0, 0], p[2, 0] - p[0, 0]], [p[1, 1] - p[0, 1], p[2, 1] - p[0, 1]]])
    s = float(np.sqrt(abs(np.linalg.det(J))))
    if not (0.5 < s < 2.0):              # nierealny skok zoomu miedzy klatkami = zla kalibracja
        return np.asarray(tlwh, dtype=np.float64)
    w2, h2 = w * s, h * s
    return np.array([p[0, 0] - w2 / 2.0, p[0, 1] - h2, w2, h2])


def wlacz_bramke(tracker, boisko, fps=30.0, v_max=9.0, r0=1.5):
    """Podmienia tracker.matching.eiou_distance: pary tor-detekcja dalej na murawie niz r0 + v_max*dt
    dostaja koszt 1 (= brak dopasowania; ReID tez, bo Deep-EIoU maskuje ReID kosztem EIoU)."""
    from tracker import matching
    if getattr(matching.eiou_distance, "_stal", False):
        return
    oryg = matching.eiou_distance

    def eiou_z_bramka(atracks, btracks, expand):
        cost = oryg(atracks, btracks, expand)
        if cost.size == 0 or boisko.Hinv is None:
            return cost
        if (len(atracks) and isinstance(atracks[0], np.ndarray)) or \
                (len(btracks) and isinstance(btracks[0], np.ndarray)):
            return cost
        A = boisko.na_murawe([t.last_tlwh for t in atracks])
        B = boisko.na_murawe([d.last_tlwh for d in btracks])
        dt = np.array([max(1, tracker.frame_id - getattr(t, "frame_id", tracker.frame_id - 1))
                       for t in atracks], dtype=np.float64)
        R = r0 + v_max * dt / float(fps)
        D = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))
        with np.errstate(invalid="ignore"):
            zle = D > R[:, None]                     # NaN (brak H dla punktu) -> False = bez zmian
        if zle.any():
            boisko.stat["zablokowane_pary"] += int((zle & (cost < 0.8)).sum())
            cost = cost.copy()
            cost[zle] = 1.0
        return cost

    eiou_z_bramka._stal = True
    matching.eiou_distance = eiou_z_bramka
