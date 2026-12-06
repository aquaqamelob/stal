"""
Test przewijania w Wideo (v3): skok sprawdzany po pts zamiast grab() od poczatku.

Film z wypalonym numerem klatki (12 bitow jako bloki) i szumem, libx264 z klatkami B. Sprawdza:
  - swiezy Wideo od dowolnej klatki daje TE SAME piksele co odczyt po kolei (bit w bit) i dobre numery,
  - krok 2 po skoku, bufor (cofniecie w zakladce), kolejne kawalki tym samym kursorem,
  - nieudany skok (podstawiony zly pts) -> skoki wylaczone, wynik dalej poprawny (grab() od poczatku),
  - STAL_BEZ_SKOKU=1 wylacza skoki.

  python tests/test_wideo.py
"""

import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import stal.wspolne.wideo as wm                                        # noqa: E402
from stal.wspolne.wideo import Wideo, Zapis                            # noqa: E402

W, H, FPS, N = 320, 180, 30, 1200


def obraz(t):
    img = np.zeros((H, W, 3), np.uint8)
    for b in range(12):
        img[0:20, b * 26:b * 26 + 20] = 255 if (t >> b) & 1 else 0
    rng = np.random.default_rng(t)
    img[40:] = rng.integers(0, 64, (H - 40, W, 3), dtype=np.uint8) + np.uint8(t % 150)
    return img


def numer(img):
    return sum(1 << b for b in range(12) if img[3:17, b * 26 + 3:b * 26 + 17].mean() > 127)


def film(tmp):
    p = tmp / "numery.mp4"
    with Zapis(p, W, H, FPS, crf=23) as z:
        for t in range(N):
            z(obraz(t))
    return p


def po_kolei(p):
    cap, out = cv2.VideoCapture(str(p)), []
    while True:
        ok, im = cap.read()
        if not ok:
            return out
        out.append(im)


def sprawdz_skoki(tmp, p, wzor):
    for f0, f1, krok in [(0, 40, 1), (251, 300, 1), (600, 650, 2), (999, 1060, 1), (1190, 1200, 1)]:
        wid = Wideo(p)
        got = list(wid.klatki(f0, f1, krok))
        assert [f for f, _ in got] == list(range(f0, f1, krok))
        for f, im in got:
            assert numer(im) == f and np.array_equal(im, wzor[f]), (f0, f)
        assert wid.skokow == (1 if f0 > wm.SKOK_OD else 0), (f0, wid.skokow)
    # kolejne kawalki tym samym kursorem: pierwszy skok, potem czyta dalej
    wid = Wideo(p)
    a = list(wid.klatki(500, 560))
    b = list(wid.klatki(560, 620))
    assert [f for f, _ in a + b] == list(range(500, 620)) and wid.skokow == 1
    assert all(np.array_equal(im, wzor[f]) for f, im in a + b)
    # bufor: zakladka (cofniecie o 30 klatek) z pamieci, po skoku
    wid = Wideo(p, bufor=31)
    list(wid.klatki(700, 760))
    c = list(wid.klatki(730, 790))
    assert [f for f, _ in c] == list(range(730, 790)) and all(np.array_equal(im, wzor[f]) for f, im in c)
    print("skoki bit w bit: OK")


def sprawdz_zly_skok(tmp, p, wzor):
    wid = Wideo(p)
    wid._ms0 += 1000.0 / FPS * 7                       # pts przesuniety o 7 klatek -> sprawdzenie musi odrzucic
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        got = list(wid.klatki(900, 920))
    assert wid._skoki is False and wid.skokow == 0 and any("skoki wylaczone" in str(x.message) for x in w)
    assert [f for f, _ in got] == list(range(900, 920)) and all(np.array_equal(im, wzor[f]) for f, im in got)
    os.environ["STAL_BEZ_SKOKU"] = "1"
    try:
        wid = Wideo(p)
        got = list(wid.klatki(800, 805))
        assert wid.skokow == 0 and all(np.array_equal(im, wzor[f]) for f, im in got)
    finally:
        del os.environ["STAL_BEZ_SKOKU"]
    print("zly skok -> grab() od poczatku, wynik poprawny: OK")


def main():
    tmp = Path(tempfile.mkdtemp())
    p = film(tmp)
    wzor = po_kolei(p)
    assert len(wzor) == N and all(numer(wzor[t]) == t for t in range(N))
    sprawdz_skoki(tmp, p, wzor)
    sprawdz_zly_skok(tmp, p, wzor)


def test_wideo():
    main()


if __name__ == "__main__":
    main()
