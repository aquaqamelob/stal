"""
Test v2 bez GPU i bez modeli: syntetyczny film z prawdziwa geometria kamery (PTZ 29 m nad murawa, panorama),
6 zawodnikow (kolorowe prostokaty) biega po boisku, detekcje = rzut ich stop przez homografie (+ szum).

Sprawdza caly lancuch v2 poza sieciami (PnLCalib i YOLOX potrzebuja GPU i wag):
  - Homografia ze start_frame (kalibracja liczona od srodka filmu),
  - McByte (prawdziwy `trackers`, wariant bez masek, CPU) w kawalkach z zakladka + sklejanie ID miedzy kawalkami,
  - wznowienie (drugie wywolanie nic nie liczy, wynik identyczny),
  - film: linie boiska + ramki + minimapa, liczba klatek, pozycje.csv vs prawda na murawie.

  python tests/test_v2.py
"""

import json
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from stal.film.sklej import renderuj                                   # noqa: E402
from stal.mot.detektor import Detekcje                                 # noqa: E402
from stal.mot.mcbyte import dopasuj_zakladke, porownaj, sledz, wczytaj_mot  # noqa: E402
from stal.wspolne.foldery import Foldery                               # noqa: E402
from stal.wspolne.homografia import Homografia                         # noqa: E402
from stal.wspolne.wideo import Wideo, Zapis                            # noqa: E402

W, H, FPS, N = 1280, 720, 25, 200
C = np.array([0.0, 55.0, -29.0])
FOK = 1500.0
START_KAL = 25                      # kalibracja liczona od klatki 25 (jak fragment od 1. sekundy)
K_ZAW = 6


def kamera(t):
    cel = np.array([6 * np.sin(2 * np.pi * t / 400), 0.0, 0.0])
    z = (cel - C) / np.linalg.norm(cel - C)
    y = np.array([0, 0, 1.0]) - z[2] * z
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    K = np.array([[FOK, 0, W / 2], [0, FOK, H / 2], [0, 0, 1]])
    return (K @ np.stack([x, y, z]) @ np.hstack([np.eye(3), -C[:, None]]))[:, [0, 1, 3]]


def zawodnik(k, t):
    """Rozstawieni w siatce, kazdy biega po wlasnej elipsie (nie zderzaja sie)."""
    bx, by = -14 + 14 * (k % 3), -7 + 14 * (k // 3)
    return np.array([bx + 3 * np.sin(t / 30 + k), by + 2 * np.cos(t / 23 + 2 * k)])


def scena(tmp):
    Hs = np.stack([kamera(t) for t in range(N)])
    np.savez(tmp / "prawda.npz", H_img_from_pitch=Hs, valid=np.ones(N, bool), fps=FPS, width=W, height=H)
    hp = Homografia(tmp / "prawda.npz")
    Hc = Hs[START_KAL:].copy()
    valid = np.ones(len(Hc), bool)
    Hc[100:110] = np.nan                                  # chwila bez kalibracji
    valid[100:110] = False
    np.savez(tmp / "calib.npz", H_img_from_pitch=Hc, valid=valid, fps=FPS, width=W, height=H,
             start_frame=START_KAL)
    rng = np.random.default_rng(0)
    F, B, Cf, prawda = [], [], [], []
    with Zapis(tmp / "film.mp4", W, H, FPS, crf=18) as zap:
        for t in range(N):
            img = np.full((H, W, 3), (40, 120, 40), np.uint8)
            for k in range(K_ZAW):
                g = zawodnik(k, t)
                u = hp.pitch2img([t], [g])[0]
                h = 8.2 * hp.srednica_px([t], [u])[0]          # ~1.8 m wzrostu
                w = 0.4 * h
                x1, y1 = u[0] - w / 2, u[1] - h
                kol = [(30, 30, 220), (220, 120, 30)][k % 2]
                cv2.rectangle(img, (int(x1), int(y1)), (int(x1 + w), int(u[1])), kol, -1)
                F.append(t)
                B.append([x1, y1, x1 + w, u[1]] + rng.normal(0, 0.7, 4))
                Cf.append(0.9)
                prawda.append((t, k, g[0], g[1]))
            zap(img)
    det = Detekcje(np.array(F), np.array(B, np.float32), np.array(Cf, np.float32))
    return det, pd.DataFrame(prawda, columns=["frame", "k", "x", "y"])


def test_homografia_start_frame(tmp):
    h = Homografia(tmp / "calib.npz")
    hp = Homografia(tmp / "prawda.npz")
    assert h.klatki == (START_KAL, N)
    assert not h.ma([0, START_KAL - 1]).any() and h.ma([START_KAL, N - 1]).all()
    assert not h.ma([START_KAL + 105])[0]
    uv = np.array([[W / 2, 0.8 * H]])
    for f in (START_KAL, 77, N - 1):
        assert np.allclose(h.img2pitch([f], uv), hp.img2pitch([f], uv), atol=1e-6)
    assert np.isnan(h.img2pitch([3], uv)).all()
    print("homografia start_frame: ok")


def test_filtr_duchow(tmp, det):
    """Duch = ramka 200x260 px na trawie (jak YOLOX na stal10minut) i ramka na trybunach -> odrzucone;
    prawdziwi zawodnicy (takze ucieci krawedzia kadru) zostaja."""
    hp = Homografia(tmp / "prawda.npz")
    u = hp.pitch2img([40], [[0.0, 20.0]])[0]
    duch = [u[0] - 100, u[1] - 260, u[0] + 100, u[1]]
    trybuny = hp.pitch2img([40], [[0.0, -60.0]])[0]
    tryb = [trybuny[0] - 8, trybuny[1] - 30, trybuny[0] + 8, trybuny[1]]
    ucieta = [W - 12, 300, W - 1, 315]                    # zawodnik wychodzi z kadru: 15 px, stopy niewidoczne
    F = np.r_[det.frame, 40, 40, 40]
    B = np.r_[det.xyxy, np.array([duch, tryb, ucieta], np.float32)]
    Cf = np.r_[det.conf, 0.7, 0.8, 0.6]
    d = Detekcje(F, B, Cf)
    nowe, odrz, st = d.filtruj(Homografia(tmp / "prawda.npz"))
    print("filtr:", st)
    gdzie = [int(np.flatnonzero((d.xyxy == np.float32(b)).all(1))[0]) for b in (duch, tryb, ucieta)]
    assert odrz[gdzie[0]] and odrz[gdzie[1]] and not odrz[gdzie[2]], odrz[gdzie]
    assert odrz.sum() == 2, "filtr wyrzucil prawdziwego zawodnika"
    assert len(nowe) == len(det) + 1


def test_dopasuj_zakladke():
    a = np.array([[0, 7, 10, 10, 20, 40, 1], [0, 8, 100, 10, 20, 40, 1], [1, 7, 11, 10, 20, 40, 1]], float)
    b = np.array([[0, 1, 101, 10, 20, 40, 1], [0, 2, 10, 11, 20, 40, 1], [1, 2, 11, 11, 20, 40, 1]], float)
    assert dopasuj_zakladke(a, b) == {1: 8, 2: 7}
    print("dopasowanie zakladki: ok")


def test_mcbyte_i_film(tmp, det, prawda):
    fol = Foldery.dla(tmp / "wyniki", "film.mp4", 0, 0)
    tory = sledz(tmp / "film.mp4", det, 0, N, fol.mot, wariant="bez_masek", kawalek_s=2.0, zakladka_s=1.0,
                 device="cpu")
    T = wczytaj_mot(tory)
    info = json.loads((fol.mot / "tory_info.json").read_text())
    print("kawalki:", info["kawalki"])
    assert len(info["kawalki"]) == 4 and T[:, 0].min() >= 0 and T[:, 0].max() == N - 1

    # kazdy prawdziwy zawodnik -> jedno ID przez wszystkie kawalki
    wl = {}
    for f in range(N):
        p = prawda[prawda.frame == f]
        t = T[T[:, 0] == f]
        hp = Homografia(tmp / "prawda.npz")
        stopy = hp.img2pitch(np.full(len(t), f), np.c_[t[:, 2] + t[:, 4] / 2, t[:, 3] + t[:, 5]])
        for (pid, s) in zip(t[:, 1].astype(int), stopy):
            k = int(p.k.values[np.argmin(np.hypot(p.x - s[0], p.y - s[1]))])
            wl.setdefault(k, Counter())[pid] += 1
    print("ID na zawodnika:", {k: dict(v) for k, v in wl.items()})
    assert len(wl) == K_ZAW
    assert all(len(v) == 1 for v in wl.values()), "ID zmienilo sie miedzy kawalkami"
    assert len(np.unique(T[:, 1])) == K_ZAW

    # wznowienie: nic do liczenia, ten sam wynik
    m0 = {p: p.stat().st_mtime for p in (fol.mot / "kawalki").glob("*.txt")}
    tory2 = sledz(tmp / "film.mp4", det, 0, N, fol.mot, wariant="bez_masek", kawalek_s=2.0, zakladka_s=1.0,
                  device="cpu")
    assert {p: p.stat().st_mtime for p in (fol.mot / "kawalki").glob("*.txt")} == m0
    assert np.array_equal(wczytaj_mot(tory2), T)

    # rownolegle (osobne procesy, detekcje z plikow) = bit w bit to samo co po kolei
    np.savez(tmp / "det.npz", frame=det.frame, xyxy=det.xyxy, conf=det.conf)
    det_pl = Detekcje.wczytaj([tmp / "det.npz"])
    fol_r = Foldery.dla(tmp / "wyniki_rown", "film.mp4", 0, 0)
    tory_r = sledz(tmp / "film.mp4", det_pl, 0, N, fol_r.mot, wariant="bez_masek", kawalek_s=2.0, zakladka_s=1.0,
                   device="cpu", rownolegle=2)
    assert np.array_equal(wczytaj_mot(tory_r), T), "rownolegle dalo inny wynik niz po kolei"
    p = porownaj(T, wczytaj_mot(tory_r))
    assert p["IDF1"] == 1.0, p
    # porownaj wykrywa roznice: zamiana ID dwoch zawodnikow w polowie filmu
    T2 = T.copy()
    zam = (T2[:, 0] >= N // 2) & np.isin(T2[:, 1], [1, 2])
    T2[zam, 1] = 3 - T2[zam, 1]
    p2 = porownaj(T, T2)
    assert 0.8 < p2["IDF1"] < 0.95 and p2["ramki_wspolne_proc"] == 100.0, p2
    print("rownolegle = po kolei, porownaj:", p, "| z zamiana ID:", p2)

    out = renderuj(tmp / "film.mp4", tmp / "calib.npz", tory, fol.film / "film.mp4")
    wid = Wideo(out)
    assert (wid.W, wid.H) == (W, H) and wid.n == N, wid
    poz = pd.read_csv(fol.film / "pozycje.csv")
    assert poz.frame.min() == START_KAL                 # przed kalibracja nie ma pozycji
    assert not poz.frame.between(START_KAL + 100, START_KAL + 109).any()
    hp = Homografia(tmp / "prawda.npz")
    bl = []
    for f, g in poz.groupby("frame"):
        p = prawda[prawda.frame == f]
        for x, y in g[["x_m", "y_m"]].values:
            bl.append(np.min(np.hypot(p.x - x, p.y - y)))
    print(f"pozycje na murawie: mediana bledu {np.median(bl):.3f} m, max {np.max(bl):.3f} m")
    assert np.median(bl) < 0.15 and np.max(bl) < 0.6

    # klatka kontrolna: minimapa w prawym gornym rogu (inna niz tlo) i cyjanowe linie boiska
    cap = cv2.VideoCapture(out)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 60)
    ok, fr = cap.read()
    assert ok
    cv2.imwrite(str(fol.film / "klatka60.png"), fr)
    rog = fr[20:100, W - 200:W - 30].reshape(-1, 3).mean(0)
    assert abs(rog[1] - 120) > 3 or abs(rog[0] - 40) > 3
    cyjan = ((fr[..., 0] > 180) & (fr[..., 1] > 180) & (fr[..., 2] < 120)).sum()
    assert cyjan > 500, cyjan
    print("film:", out)
    return out


def test_detektor_preproc():
    """Normalizacja na GPU (tu: torch CPU) = bit w bit stary preproc YOLOX na CPU."""
    try:
        import torch
    except ImportError:
        print("pomijam test preproc: brak torch")
        return
    from stal.mot.detektor import SportsYOLOX
    d = object.__new__(SportsYOLOX)
    d.torch, d.test_size = torch, (800, 1440)
    d.mean = np.array([0.485, 0.456, 0.406], np.float32)
    d.std = np.array([0.229, 0.224, 0.225], np.float32)
    img = np.random.default_rng(1).integers(0, 256, (1080, 1920, 3), dtype=np.uint8)
    padded, r = d._preproc(img)
    stary = padded[:, :, ::-1].astype(np.float32) / 255.0          # dokladnie jak w stal_mcbyte_test
    stary = np.ascontiguousarray(((stary - d.mean) / d.std).transpose(2, 0, 1))
    nowy = d._normalizuj(torch.from_numpy(padded[None]))[0].numpy()
    assert stary.dtype == nowy.dtype and np.array_equal(stary, nowy), np.abs(stary - nowy).max()
    print("preproc detektora: identyczny")


def test_druzyny_tozsamosci(tmp, tory):
    """Kod kolegi (druzyny + tozsamosci) na torach McByte z v2: 3 czerwonych vs 3 niebieskich, kazdy ID
    w jednej druzynie przez caly film; tozsamosci licza sie; film koloruje po druzynach."""
    try:
        import sklearn  # noqa: F401
    except ImportError:
        print("pomijam druzyny: brak scikit-learn")
        return
    from stal.wspolne.proces import modul
    dr = tmp / "druzyny"
    modul("stal.druzyny.teams", "--video", tmp / "film.mp4", "--mot", tory, "--out", dr, "--preview-seconds", -1)
    modul("stal.druzyny.ocena", "--video", tmp / "film.mp4", "--res", dr)
    modul("stal.tozsamosci.tozsamosci", "--res", dr)
    m = pd.read_csv(dr / "MOT_with_team.txt", header=None)
    druz = m.groupby(1)[10].agg(lambda s: set(s))
    assert all(len(v) == 1 for v in druz), druz
    assert {next(iter(druz[i])) for i in (1, 3, 5)} != {next(iter(druz[i])) for i in (2, 4, 6)}
    g = pd.read_csv(dr / "tozsamosci" / "MOT_with_gid.txt", header=None)
    assert len(g) == len(m) and g[11].nunique() == 6
    out = renderuj(tmp / "film.mp4", tmp / "calib.npz", tory, tmp / "film_druzyny.mp4", druzyny=dr)
    poz = pd.read_csv(tmp / "pozycje.csv")
    assert set(poz.team) == {0, 1}
    print("druzyny + tozsamosci + film:", out)


if __name__ == "__main__":
    tmp = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp())
    tmp.mkdir(parents=True, exist_ok=True)
    det, prawda = scena(tmp)
    test_homografia_start_frame(tmp)
    test_dopasuj_zakladke()
    test_detektor_preproc()
    test_filtr_duchow(tmp, det)
    test_mcbyte_i_film(tmp, det, prawda)
    test_druzyny_tozsamosci(tmp, tmp / "wyniki" / "film" / "mot" / "tory.txt")
    print("OK", tmp)
