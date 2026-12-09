"""
Test kalibracji v4 (galaz v4) na sztucznym filmie, bez sieci i bez Colaba.

Film: murawa z tekstura (pasy, szum) i liniami boiska, dron 29 m (obrot + zoom + dryf), biegajacy "zawodnicy",
tablica wyniku, DYSTORSJA obiektywu (beczka) i 3 s awarii sieci (punkty spojnie zle o ~60 px, jak 20:28).
Sztuczna "siec": punkty boiska rzutowane prawdziwa kamera z dystorsja + szum 2 px; surowa kalibracja co 5. klatke.

Sprawdza (stal.kalibracja.v4.kalibruj_v4):
  - k1 = -0.04 (~26 px przy brzegu): dystorsja oszacowana z bialych linii (|k1 - prawda| < 0.004); linie
    z kalibracji na prawdziwych liniach: mediana < 0.4 px, brzeg kadru < 0.5 px, awaria 3 s < 1.5 px;
    v4 bez dystorsji i linii (jak w wyniki_dyn) co najmniej 3x gorzej,
  - film bez dystorsji: k1 ~ 0 i wynik dobry,
  - Homografia: calib.npz bez k1 dziala jak dotad; z k1 img2pitch(pitch2img(x)) = x.

  python tests/test_v4_kalibracja.py      (~5 min, 4 procesy)
"""

import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from stal.kalibracja import linie_obraz  # noqa: E402
from stal.kalibracja.ptz import P_mat  # noqa: E402
from stal.kalibracja.v4 import kalibruj_v4  # noqa: E402
from stal.wspolne.boisko import linie_boiska  # noqa: E402
from stal.wspolne.homografia import Homografia  # noqa: E402
from stal.wspolne.wideo import Zapis  # noqa: E402

W, H, FPS, NF = 1280, 720, 30, 600
PP = np.array([W / 2, H / 2])
C0 = PP.copy()
ZLE = range(300, 390)
OUT = Path(tempfile.gettempdir()) / "stal_test_v4"
OUT.mkdir(exist_ok=True)
XL, _ = linie_obraz.probki_linii(0.5)
KP = np.array([[x, y] for x in (-52.5, -36, -47, 0, 36, 47, 52.5) for y in (-34, -20.16, -9.16, 0, 9.16, 20.16, 34)]
              + [[9.15 * np.cos(a), 9.15 * np.sin(a)] for a in np.linspace(0, 2 * np.pi, 9)[:-1]])


def kamera(t):
    C = np.array([0.0, 55.0, -29.0]) + np.array([0.6 * np.sin(t / FPS / 3), 0.4 * np.cos(t / FPS / 4),
                                                 0.3 * np.sin(t / FPS / 5)])
    cel = np.array([30 * np.sin(2 * np.pi * t / 900), 3 * np.cos(2 * np.pi * t / 500), 0.0])
    z = (cel - C) / np.linalg.norm(cel - C)
    y = np.array([0, 0, 1.0]) - z[2] * z
    y /= np.linalg.norm(y)
    R = np.stack([np.cross(y, z), y, z])
    f = 1500.0 * (1 + 0.15 * np.sin(2 * np.pi * t / 700))
    return R, f, C


HP = np.array([P_mat(*kamera(t), PP)[:, [0, 1, 3]] for t in range(NF)])
HP /= HP[:, 2:3, 2:3]


def znieksztalc(p, k1):
    d = (p - C0) / (W / 2)
    return C0 + d * (1 + k1 * (d ** 2).sum(-1, keepdims=True)) * (W / 2)


def tekstura(rng):
    ppm, mar = 20, 12
    tw, th = int((105 + 2 * mar) * ppm), int((68 + 2 * mar) * ppm)
    T = np.array([[ppm, 0, (52.5 + mar) * ppm], [0, ppm, (34 + mar) * ppm], [0, 0, 1.0]])
    szum = sum(cv2.GaussianBlur(rng.normal(0, 1, (th, tw)).astype(np.float32), (0, 0), s) * a
               for s, a in ((1.0, 10), (3.0, 14), (12.0, 18)))
    g = 120 + szum + ((np.arange(tw) // (5 * ppm)) % 2)[None, :] * 10.0
    tex = np.stack([0.45 * g, g, 0.4 * g], -1).clip(0, 255).astype(np.uint8)
    for a, b in linie_boiska():
        pa, pb = (T @ np.r_[a, 1])[:2], (T @ np.r_[b, 1])[:2]
        cv2.line(tex, tuple(int(round(v * 16)) for v in pa), tuple(int(round(v * 16)) for v in pb), (235, 235, 235), 3,
                 cv2.LINE_AA, shift=4)
    tex[: 6 * ppm] = (90, 90, 100)
    return tex, T


def film_i_siec(k1, seed=7):
    """Sztuczny film (render 2x, dystorsja, zmniejszenie jak optyka) + punkty "sieci" i surowa kalibracja."""
    rng = np.random.default_rng(seed)
    film = OUT / f"film_k1_{k1:+.3f}.mp4"
    if not film.exists():
        tex, T = tekstura(rng)
        yy, xx = np.mgrid[0:2 * H, 0:2 * W].astype(np.float64)
        pd_ = np.stack([(xx - 0.5) / 2, (yy - 0.5) / 2], -1)
        pu = pd_.copy()
        for _ in range(8):
            d = (pu - C0) / (W / 2)
            pu = C0 + (pd_ - C0) / (1 + k1 * (d ** 2).sum(-1, keepdims=True))
        mx, my = (2 * pu[..., 0] + 0.5).astype(np.float32), (2 * pu[..., 1] + 0.5).astype(np.float32)
        D2 = np.array([[2.0, 0, 0.5], [0, 2.0, 0.5], [0, 0, 1.0]])
        zaw, v = rng.uniform([-40, -30], [40, 30], (14, 2)), rng.normal(0, 4, (14, 2))
        with Zapis(film, W, H, FPS, crf=18) as zap:
            for t in range(NF):
                fr = cv2.warpPerspective(tex, D2 @ HP[t] @ np.linalg.inv(T), (2 * W, 2 * H), flags=cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_CONSTANT, borderValue=(80, 80, 80))
                for x, y in zaw + v * t / FPS:
                    q = D2 @ HP[t] @ np.r_[x, y, 1]
                    u, w_ = q[:2] / q[2]
                    cv2.rectangle(fr, (int(u) - 12, int(w_) - 60), (int(u) + 12, int(w_)), (40, 60, 200), -1)
                if k1:
                    fr = cv2.remap(fr, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                   borderValue=(80, 80, 80))
                fr = cv2.resize(cv2.GaussianBlur(fr, (0, 0), 0.8), (W, H), interpolation=cv2.INTER_AREA)
                cv2.rectangle(fr, (10, 10), (400, 50), (30, 30, 30), -1)
                zap(fr)

    def zaburz(Hm):                                   # awaria sieci: przesuniecie, obrot i skala w obrazie
        c, s = np.cos(np.radians(2.5)), np.sin(np.radians(2.5))
        M = np.array([[1.04 * c, -1.04 * s, 45], [1.04 * s, 1.04 * c, -30], [0, 0, 1.0]])
        Tc = np.array([[1, 0, -W / 2], [0, 1, -H / 2], [0, 0, 1.0]])
        return np.linalg.inv(Tc) @ M @ Tc @ Hm

    recs = []
    for t in range(NF):
        R, f, C = kamera(t)
        p = (zaburz(HP[t]) if t in ZLE else HP[t]) @ np.c_[KP, np.ones(len(KP))].T
        pu = (p[:2] / p[2]).T
        uv = znieksztalc(pu, k1)
        ok = (p[2] > 0) & (uv[:, 0] > 5) & (uv[:, 0] < W - 5) & (uv[:, 1] > 5) & (uv[:, 1] < H - 5)
        ok &= np.linalg.norm((pu - C0) / (W / 2), axis=1) < 1.5
        uv = uv[ok] + rng.normal(0, 2.0, (ok.sum(), 2))
        raw = None
        if t % 5 == 0:
            dR = Rot.from_rotvec(np.radians(rng.normal(0, 0.3, 3) + ([0, 0, 2.5] if t in ZLE else 0))).as_matrix()
            raw = dict(R=dR @ R, f=f * (1 + rng.normal(0, 0.01)), fy=f, pp=PP, C=C + rng.normal(0, 0.6, 3), err=3.0)
        recs.append(dict(i=t, corr=np.c_[uv, KP[ok], np.zeros(ok.sum())], raw=raw))
    return film, recs


def blad_linii(Hs, k1_est, k1_film):
    """Odleglosc [px] linii boiska z kalibracji (z jej k1) od prawdziwych linii w klatce (z dystorsja filmu)."""
    from stal.wspolne.dystorsja import Dystorsja
    dys = Dystorsja(k1_est, W, H)
    e, brzeg, ts = [], [], []
    for t in range(0, NF, 3):
        if not np.isfinite(Hs[t]).all():
            continue
        P = HP[t] @ np.c_[XL, np.ones(len(XL))].T
        pu = (P[:2] / P[2]).T
        prawda = znieksztalc(pu, k1_film)
        ok = (P[2] > 0) & (prawda[:, 0] > 0) & (prawda[:, 0] < W) & (prawda[:, 1] > 0) & (prawda[:, 1] < H)
        ok &= np.linalg.norm((pu - C0) / (W / 2), axis=1) < 1.5
        Q = Hs[t] @ np.c_[XL[ok], np.ones(ok.sum())].T
        d = np.linalg.norm(dys.znieksztalc((Q[:2] / Q[2]).T) - prawda[ok], axis=1)
        r = np.linalg.norm((prawda[ok] - C0) / (W / 2), axis=1)
        ts.append(t)
        e.append(np.median(d))
        brzeg.append(np.median(d[r > 0.8]) if (r > 0.8).sum() > 5 else np.nan)
    zle = np.isin(np.array(ts), list(ZLE))
    e, brzeg = np.array(e), np.array(brzeg)
    return dict(mediana=np.median(e[~zle]), p95=np.percentile(e[~zle], 95), brzeg=np.nanmedian(brzeg),
                awaria=np.median(e[zle]))


def uruchom(k1_film, warianty):
    film, recs = film_i_siec(k1_film)
    wyn = {}
    for nazwa, kw in warianty:
        t0 = time.time()
        w = kalibruj_v4(recs, film, 0, NF, W, H, FPS, OUT / f"k1_{k1_film:+.3f}" / nazwa.replace(" ", "_"),
                        procesy=4, ruch_cache=False, postep=lambda s: None, **kw)
        b = dict(blad_linii(w["Hs"], w["k1"], k1_film), k1=w["k1"])
        wyn[nazwa] = b
        print(f"film k1 {k1_film:+.3f} | {nazwa:24s} k1 {b['k1']:+.4f} | linie od prawdziwych [px]: mediana "
              f"{b['mediana']:5.2f} p95 {b['p95']:5.2f} brzeg {b['brzeg']:5.2f} | awaria 3 s {b['awaria']:6.2f} | "
              f"{time.time() - t0:.0f} s")
    return wyn


def test_homografia_dystorsja():
    Hm = np.array([[10.0, 1.0, 640], [0.5, 8.0, 360], [0.001, 0.002, 1.0]])
    with tempfile.TemporaryDirectory() as d:
        a, b = Path(d) / "a.npz", Path(d) / "b.npz"
        kw = dict(H_img_from_pitch=Hm[None], valid=np.ones(1, bool), fps=30.0, width=1280, height=720, start_frame=0)
        np.savez(a, **kw)
        np.savez(b, k1=-0.05, **kw)
        ha, hb = Homografia(a), Homografia(b)
        xy = np.array([[0.0, 0.0], [20.0, 10.0], [-30.0, -15.0]])
        f = np.zeros(3, int)
        uv = ha.pitch2img(f, xy)
        assert ha.k1 == 0.0 and np.allclose(ha.img2pitch(f, uv), xy)                       # jak przed v4
        assert np.allclose(hb.img2pitch(f, hb.pitch2img(f, xy)), xy, atol=1e-6)
        assert not np.allclose(hb.pitch2img(f, xy), uv)                                    # dystorsja dziala
    print("Homografia z dystorsja: OK")


def test_v4_dystorsja_i_linie():
    w = uruchom(-0.04, [("v4", dict(dystorsja=False, linie=False)),
                        ("v4 + dystorsja + linie", dict(dystorsja=True, linie=True))])
    a, b = w["v4"], w["v4 + dystorsja + linie"]
    assert abs(b["k1"] + 0.04) < 0.004, b
    assert b["mediana"] < 0.4 and b["brzeg"] < 0.5 and b["awaria"] < 1.5, b
    assert a["mediana"] > 3 * b["mediana"] and a["brzeg"] > 3 * b["brzeg"], (a, b)


def test_v4_bez_dystorsji():
    b = uruchom(0.0, [("v4 + dystorsja + linie", dict(dystorsja=True, linie=True))])["v4 + dystorsja + linie"]
    assert abs(b["k1"]) < 0.003 and b["mediana"] < 0.4 and b["awaria"] < 1.5, b


if __name__ == "__main__":
    test_homografia_dystorsja()
    test_v4_dystorsja_i_linie()
    test_v4_bez_dystorsji()
    print("OK")
