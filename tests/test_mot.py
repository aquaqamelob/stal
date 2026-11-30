"""
Test pomocy homografii dla Deep-EIoU na symulacji (tests/sym_mot.py) z PRAWDZIWYM kodem trackera.
Wymaga klonu Deep-EIoU: DEEP_EIOU=/sciezka/Deep-EIoU/Deep-EIoU (pomijany, gdy brak).

Sprawdza: kompensacja kamery zmniejsza przejecia cudzego ID (i teleporty w diagnozie), sklejanie
po murawie + wyglad ma wysoka trafnosc i zmniejsza liczbe zamian.
"""

import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import sym_mot as S                                       # noqa: E402
from stal.mot.diagnoza import diagnoza                    # noqa: E402
from stal.mot.scalanie import scal                        # noqa: E402
from stal.mot.tory import na_murawe, wczytaj              # noqa: E402
from stal.pilka.homografia import Homografia              # noqa: E402


def wlasciciele(sc, wyn):
    rng, wl = np.random.default_rng(1), {}
    for t in range(sc["N"]):
        _, _, gb, kto = S.detekcje(sc, t, rng)
        w = wyn[wyn[:, 0] == t]
        if not len(w) or not len(gb):
            continue
        ob = np.c_[w[:, 2], w[:, 3], w[:, 2] + w[:, 4], w[:, 3] + w[:, 5]]
        iou = S._bbox_overlaps(gb, ob)
        for i, j in zip(*linear_sum_assignment(-iou)):
            if iou[i, j] >= 0.5:
                wl.setdefault(int(w[j, 1]), Counter())[int(kto[i])] += 1
    return {k: v.most_common(1)[0][0] for k, v in wl.items()}


def test_mot():
    if not (S.DEEP / "tracker" / "Deep_EIoU.py").exists():
        print("pomijam: brak Deep-EIoU w", S.DEEP)
        return
    sc = S.scena()
    cal = S.calib_npz(sc, Path(tempfile.mkdtemp()) / "calib.npz")
    hom = Homografia(cal)
    w0 = S.uruchom(sc, cal)
    w1 = S.uruchom(sc, cal, cmc=True)
    ce = S.uruchom.cechy
    o0, o1 = S.ocena(sc, w0), S.ocena(sc, w1)
    d0 = diagnoza(na_murawe(wczytaj(np.c_[w0, np.ones(len(w0))]), hom), 30.0)
    d1m = na_murawe(wczytaj(np.c_[w1, np.ones(len(w1))]), hom)
    d1 = diagnoza(d1m, 30.0)
    print("bez homografii:", o0, "teleporty", d0["teleporty"])
    print("kompensacja:   ", o1, "teleporty", d1["teleporty"])
    assert o1["w_ruchu"] < 0.7 * o0["w_ruchu"], "kompensacja miala zmniejszyc zamiany u widocznych zawodnikow"
    assert d1["teleporty"] < d0["teleporty"]

    d2, pr = scal(d1m, 30.0, cechy=ce)
    maj = wlasciciele(sc, w1)
    trafne = sum(1 for a, b, _ in pr if maj.get(a) is not None and maj.get(a) == maj.get(b))
    w2 = d2[["frame", "id", "x", "y", "w", "h"]].sort_values("frame").values.astype(float)
    o2 = S.ocena(sc, w2)
    print(f"sklejanie: {len(pr)} par, trafnych {trafne}; po sklejeniu {o2}")
    assert len(pr) >= 5 and trafne / len(pr) >= 0.85
    assert o2["zamian_id"] < o1["zamian_id"]


if __name__ == "__main__":
    test_mot()
    print("OK")
