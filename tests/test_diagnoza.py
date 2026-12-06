"""
Test miary teleportow (stal.mot.diagnoza.teleporty, v3) na syntetycznych torach na murawie.

22 zawodnikow, 30 fps, 60 s: bieg do 8 m/s ze zwrotami, drgania stop 0.25 m na klatke, wspolne drganie kalibracji
(p95 ~0.5 m jak na pelnej polowie) i pojedyncze zle klatki (2 klatki o 3 m obok). Sprawdza:
  - bez zamian ID nowa miara daje 0, stara (teleporty_v2) liczy szum,
  - 10 zamian ID miedzy zawodnikami >= 4 m od siebie = 20 zdarzen (oba ID skacza).

  python tests/test_diagnoza.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from stal.mot.diagnoza import teleporty, teleporty_v2                  # noqa: E402

FPS, N, K = 30, 1800, 22


def tory(seed=0):
    rng = np.random.default_rng(seed)
    P = np.zeros((N, K, 2))
    P[0] = np.c_[rng.uniform(-45, 45, K), rng.uniform(-30, 30, K)]
    v = np.zeros((K, 2))
    for t in range(1, N):
        cel = rng.normal(0, 1, (K, 2)) * 6.0
        v = 0.97 * v + 0.03 * cel
        sp = np.linalg.norm(v, axis=1, keepdims=True)
        v = np.where(sp > 8, v * 8 / sp, v)
        P[t] = P[t - 1] + v / FPS
    kal = rng.normal(0, 0.15, (N, 1, 2))                    # drganie kalibracji: wspolne dla klatki
    szum = P + rng.normal(0, 0.25, P.shape) + kal
    for _ in range(40):                                     # zle klatki: 2 klatki o 3 m obok
        t, z = rng.integers(10, N - 10), rng.integers(K)
        szum[t:t + 2, z] += np.array([3.0, 0.0])
    return P, szum


def ramka(Q, ids):
    t = np.repeat(np.arange(N), K)
    return pd.DataFrame(dict(frame=t, id=ids.ravel(), X=Q[:, :, 0].ravel(), Y=Q[:, :, 1].ravel()))


def main():
    P, Q = tory()
    ids = np.tile(np.arange(K), (N, 1))
    d = ramka(Q, ids)
    n3, n2 = teleporty(d, FPS), teleporty_v2(d, FPS)
    print(f"bez zamian: teleporty (v3) {n3}, teleporty_v2 {n2}")
    assert n3 == 0 and n2 > 20

    rng = np.random.default_rng(5)
    ids2, zam = ids.copy(), 0
    for t in np.linspace(100, N - 100, 10).astype(int):
        for _ in range(1000):
            a, b = rng.choice(K, 2, replace=False)
            if np.linalg.norm(P[t, a] - P[t, b]) >= 4.0:
                break
        ia, ib = (ids2[t:, :] == a), (ids2[t:, :] == b)
        ids2[t:, :][ia], ids2[t:, :][ib] = b, a
        zam += 1
    d2 = ramka(Q, ids2)
    n3z = teleporty(d2, FPS)
    print(f"{zam} zamian ID (>= 4 m): teleporty (v3) {n3z}, teleporty_v2 {teleporty_v2(d2, FPS)}")
    assert n3z == 2 * zam, n3z
    print("OK")


def test_diagnoza():
    main()


if __name__ == "__main__":
    main()
