"""
Test na syntetycznej scenie z PRAWDZIWA geometria kamery (bez GPU, bez modelu):

  kamera PTZ jak z kalibracji (stala pozycja ~29 m nad murawa, panoramuje), 1080p, H.264,
  pilka ~8 px toczy sie po boisku, 8 klatek zaslonieta (okluzja),
  falszywki: nieruchoma biala plamka przyklejona do boiska (jak punkt karny) — jasniejsza niz pilka,
             "koszulka" 30x60 px (za duza na pilke), losowe pojedyncze plamki wielkosci pilki,
  1 s bez kalibracji (H = NaN) — tor ma sie trzymac na samych pikselach.

Sztuczny detektor = biale plamy w kafelku (conf = jasnosc). Sprawdzamy caly lancuch: kafelki -> kawalki na
"Dysku" -> wznowienie -> filtr rozmiaru z homografii -> czarna lista -> wybor toru -> interpolacja -> render.

  python tests/test_pilka.py
"""

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from stal.pilka.detekcja import wykryj                    # noqa: E402
from stal.pilka.homografia import Homografia              # noqa: E402
from stal.pilka.render import renderuj                    # noqa: E402
from stal.pilka.silnik import Detektor                    # noqa: E402
from stal.pilka.tor import Param, podsumowanie, sledz     # noqa: E402

W, H, FPS, N = 1920, 1080, 30, 450
C = np.array([0.0, 55.0, -29.0])            # pozycja kamery [m], os z w dol (jak w kalibracji)
FOK = 2200.0
OKLUZJA = range(200, 208)
BEZ_H = range(300, 330)
PLAMKA = (8.0, -3.0)                         # nieruchoma falszywka na murawie [m]


def kamera(t):
    cel = np.array([10 * np.sin(2 * np.pi * t / 600), 0.0, 0.0])
    z = (cel - C) / np.linalg.norm(cel - C)
    y = np.array([0, 0, 1.0]) - z[2] * z
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    R = np.stack([x, y, z])
    K = np.array([[FOK, 0, W / 2], [0, FOK, H / 2], [0, 0, 1]])
    P = K @ R @ np.hstack([np.eye(3), -C[:, None]])
    return P[:, [0, 1, 3]]


def pilka(t):
    return np.array([10 * np.sin(2 * np.pi * t / 600) + 12 * np.sin(t / 37), 8 * np.cos(t / 29)])


def scena(tmp):
    Hs = np.stack([kamera(t) for t in range(N)])
    valid = np.ones(N, bool)
    np.savez(tmp / "calib_prawda.npz", H_img_from_pitch=Hs, valid=valid, fps=FPS, width=W, height=H)
    Hc = Hs.copy()
    Hc[list(BEZ_H)] = np.nan
    valid_c = valid.copy()
    valid_c[list(BEZ_H)] = False
    np.savez(tmp / "calib.npz", H_img_from_pitch=Hc, valid=valid_c, fps=FPS, width=W, height=H)
    hom = Homografia(tmp / "calib_prawda.npz")

    ff = shutil.which("ffmpeg")
    p = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                          "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "12",
                          "-g", "60", "-pix_fmt", "yuv420p", str(tmp / "film.mp4")], stdin=subprocess.PIPE)
    rng = np.random.default_rng(0)
    prawda = {}
    plamka_img = {}
    for t in range(N):
        img = np.zeros((H, W, 3), np.uint8)
        img[:] = (40, 120, 40)
        # plamka (nieruchoma na murawie, jasniejsza niz pilka)
        u = hom.pitch2img([t], [PLAMKA])[0]
        d = hom.srednica_px([t], [u])[0]
        cv2.circle(img, (int(round(u[0])), int(round(u[1] - d / 2))), int(round(d / 2)), (255, 255, 255), -1)
        plamka_img[t] = u
        # koszulka: za duza na pilke
        k = hom.pitch2img([t], [[-0.5 * pilka(t)[0], -5.0]])[0].astype(int)
        cv2.rectangle(img, (k[0] - 15, k[1] - 60), (k[0] + 15, k[1]), (248, 248, 248), -1)
        # losowe falszywki wielkosci pilki
        if rng.random() < 0.08:
            q = (int(rng.integers(100, W - 100)), int(rng.integers(300, H - 100)))
            cv2.circle(img, q, 4, (242, 242, 242), -1)
        # pilka
        g = pilka(t)
        u = hom.pitch2img([t], [g])[0]
        d = hom.srednica_px([t], [u])[0]
        prawda[t] = (u[0], u[1], d)
        if t not in OKLUZJA:
            cv2.circle(img, (int(round(u[0])), int(round(u[1] - d / 2))), max(2, int(round(d / 2))),
                       (235, 235, 235), -1, cv2.LINE_AA)
        p.stdin.write(img.tobytes())
    p.stdin.close()
    assert p.wait() == 0
    return prawda, plamka_img


class Sztuczny:
    """Biale plamy w kafelku -> ramki; conf = srednia jasnosc plamy."""
    conf, klasy, plik = 0.1, None, "sztuczny"

    def __call__(self, x):
        out = []
        for t in x:
            a = (t.float().permute(1, 2, 0).numpy() * 255)
            m = (a.min(axis=2) > 200).astype(np.uint8)
            n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            r = []
            for i in range(1, n):
                x0, y0, w, h, ar = st[i]
                if ar < 3:
                    continue
                c = a[lab == i].min(axis=1).mean() / 255
                r.append([x0, y0, x0 + w, y0 + h, c, 0])
            out.append(torch.tensor(r, dtype=torch.float32).reshape(-1, 6))
        return out


def test_pilka():
    tmp = Path(tempfile.mkdtemp(prefix="stal_pilka_"))
    prawda, plamka_img = scena(tmp)
    det = Detektor(Sztuczny(), "kafelki", 640, 8, iou=0.3, dtype=torch.float32)
    out = tmp / "wyniki"

    npz = wykryj(tmp / "film.mp4", out, det, kawalek_s=5, partia=8, device="cpu")
    pierwszy = np.load(npz)["det"].copy()
    # wznowienie: usuwamy jeden kawalek ("sesja padla w trakcie") -> liczy tylko jego, wynik identyczny
    (out / "detekcje_kawalki" / "k_00001.npz").unlink()
    npz = wykryj(tmp / "film.mp4", out, det, kawalek_s=5, partia=8, device="cpu")
    assert np.array_equal(np.load(npz)["det"], pierwszy), "wznowienie zmienilo wynik"
    print("wznowienie detekcji: wynik identyczny")

    # tryb "caly" z prostokatnym wejsciem (jak przy modelu uczonym na calych klatkach 1440): ramki wracaja
    # do pikseli oryginalu
    from stal.pilka.detekcja import Czytnik
    from stal.pilka.silnik import rozmiar_prostokatny
    S = rozmiar_prostokatny(1440, W, H)
    dc = Detektor(Sztuczny(), "caly", S, 4, dtype=torch.float32)
    x = Czytnik(tmp / "film.mp4", "cpu").klatki([20, 21, 22, 23])
    bl = []
    for i, dd in enumerate(dc(x)):
        dd = dd.numpy()
        t = 20 + i
        j = np.argmin(np.hypot((dd[:, 0] + dd[:, 2]) / 2 - prawda[t][0], dd[:, 3] - prawda[t][1]))
        bl.append(np.hypot((dd[j, 0] + dd[j, 2]) / 2 - prawda[t][0], dd[j, 3] - prawda[t][1]))
    print(f"tryb caly {S}: blad ramki pilki max {max(bl):.1f} px")
    assert S == (832, 1440) and max(bl) < 3

    d = np.load(npz)
    hom = Homografia.dla_filmu(tmp / "calib.npz", int(d["W"]), int(d["H"]))
    tor, info = sledz(d["det"], int(d["n_klatek"]), float(d["fps"]), hom, Param(), out)
    print(podsumowanie(info))
    T = tor.set_index("frame")

    blad, zle_plamka = [], 0
    for t in range(N):
        if t in OKLUZJA:
            continue
        assert t in T.index, f"brak pilki w klatce {t}"
        r = T.loc[t]
        e = np.hypot(r.cx - prawda[t][0], r.y2 - prawda[t][1])
        blad.append(e)
        if e > 5 and np.hypot(r.cx - plamka_img[t][0], r.y2 - plamka_img[t][1]) < 5:
            zle_plamka += 1                          # wybrana plamka zamiast pilki
    blad = np.array(blad)
    print(f"widoczna pilka: blad mediana {np.median(blad):.1f} px, 99% {np.percentile(blad, 99):.1f} px, "
          f"max {blad.max():.1f} px")
    assert np.mean(blad < 4) >= 0.98 and zle_plamka == 0

    bo = [np.hypot(T.loc[t].cx - prawda[t][0], T.loc[t].y2 - prawda[t][1]) for t in OKLUZJA]
    zr = set(T.loc[list(OKLUZJA)].zrodlo)
    print(f"okluzja {len(OKLUZJA)} klatek: {zr}, blad max {max(bo):.1f} px")
    assert zr == {"interp"} and max(bo) < 6

    bh = [np.hypot(T.loc[t].cx - prawda[t][0], T.loc[t].y2 - prawda[t][1]) for t in BEZ_H]
    print(f"1 s bez kalibracji: blad max {max(bh):.1f} px")
    assert max(bh) < 4

    cl = info["czarna_lista"]
    assert len(cl) == 1 and np.hypot(cl[0]["X"] - PLAMKA[0], cl[0]["Y"] - PLAMKA[1]) < 0.5, cl
    assert info["kandydaci"]["odrzucone_rozmiar"] >= N * 0.7, "koszulka miala odpasc na rozmiarze"
    ok = T.dropna(subset=["x_m"])
    bm = np.hypot(ok.x_m - [pilka(t)[0] for t in ok.index], ok.y_m - [pilka(t)[1] for t in ok.index])
    print(f"pozycja na murawie: blad mediana {np.median(bm):.2f} m, max {bm.max():.2f} m")
    assert np.median(bm) < 0.3

    # dla porownania: ten sam tor BEZ homografii (co daje kalibracja)
    tor0, _ = sledz(d["det"], int(d["n_klatek"]), float(d["fps"]), None, Param())
    T0 = tor0.set_index("frame")
    b0 = np.array([np.hypot(T0.loc[t].cx - prawda[t][0], T0.loc[t].y2 - prawda[t][1]) if t in T0.index else 999
                   for t in range(N) if t not in OKLUZJA])
    print(f"BEZ homografii: pilka poprawnie (<4 px) w {100 * np.mean(b0 < 4):.1f}% klatek "
          f"(z homografia: {100 * np.mean(blad < 4):.1f}%)")

    renderuj(tmp / "film.mp4", tor, d["det"], hom, tmp / "kontrola.mp4", start_s=6, dl_s=3)
    assert (tmp / "kontrola.mp4").stat().st_size > 10000
    shutil.copy(tmp / "kontrola.mp4", "/tmp/stal_pilka_kontrola.mp4")
    print(json.dumps({k: info[k] for k in ("pilka_wykryta_proc", "pilka_interpolowana_proc", "bez_pilki_proc")}))
    shutil.rmtree(tmp)


if __name__ == "__main__":
    test_pilka()
    print("OK")
