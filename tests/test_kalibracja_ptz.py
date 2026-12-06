"""
Test etapow 2/3 kalibracji (stal.kalibracja.ptz) na syntetycznej kamerze 29 m nad murawa, bez sieci.

Punkty boiska rzutowane prawdziwa kamera (+ szum 1 px) = to, co daje siec PnLCalib; surowa kalibracja co 5.
klatke = prawda + szum (pozycja ~0.7 m, obrot 0.3 st., ogniskowa 1%), jak heuristic_voting.

Sprawdza:
  - kamera stoi: auto wybiera jedna pozycje i daje TO SAMO co tryb 'stala' (zachowanie v2),
  - kamera stoi, ale surowe pozycje sa obciazone (co drugie okno +1.2 m): auto mimo to zostaje przy jednej,
  - kamera dryfuje jak dron (2 m w 10 min): auto wybiera okna i blad na murawie spada wyraznie,
  - surowe wyniki z ogniskowa <= 0 / NaN nie psuja niczego i nie daja RuntimeWarning (log z ujemnej).

  python tests/test_kalibracja_ptz.py
"""

import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from stal.kalibracja.ptz import P_mat, etap2, etap3, proj               # noqa: E402

W, H, FPS, DL_S = 1280, 720, 5, 600
NF = FPS * DL_S
PP = np.array([W / 2, H / 2])
FS = 2.0 * W / 960
MAX_ERR = 0.01 * W
RNG = np.random.default_rng(1)
PUNKTY = np.c_[RNG.uniform(-52.5, 52.5, 80), RNG.uniform(-34, 34, 80), np.zeros(80)]


def kamera(t, dryf):
    s = t / NF
    C = np.array([0.0, 55.0, -29.0]) + (np.array([2.0 * s, -1.0 * s, 0.5 * s]) if dryf else 0.0)
    cel = np.array([25 * np.sin(2 * np.pi * t / 900), 4 * np.cos(2 * np.pi * t / 700), 0.0])
    z = (cel - C) / np.linalg.norm(cel - C)
    y = np.array([0, 0, 1.0]) - z[2] * z
    y /= np.linalg.norm(y)
    R = np.stack([np.cross(y, z), y, z])
    f = 1500.0 * (1 + 0.3 * np.sin(2 * np.pi * t / 1300))
    return R, f, C


def recs_dla(dryf, zle_f=False):
    recs = []
    for t in range(NF):
        R, f, C = kamera(t, dryf)
        uv, z = proj(R, f, C, PUNKTY, PP)
        ok = (z > 1) & (uv[:, 0] > 0) & (uv[:, 0] < W) & (uv[:, 1] > 0) & (uv[:, 1] < H)
        corr = np.c_[uv[ok] + RNG.normal(0, 1.0, (ok.sum(), 2)), PUNKTY[ok]][:25]
        raw = None
        if t % 5 == 0:
            dR = Rot.from_rotvec(np.radians(RNG.normal(0, 0.3, 3))).as_matrix()
            raw = dict(R=dR @ R, f=f * (1 + RNG.normal(0, 0.01)), fy=f, pp=PP, C=C + RNG.normal(0, 0.7, 3), err=3.0)
            if zle_f and t % 50 == 0:
                raw["f"] = [-1500.0, np.nan, 0.0][(t // 50) % 3]
        recs.append(dict(i=t, corr=corr, raw=raw))
    return recs


def blad_na_murawie(final_cam, covered, dryf):
    """Mediana odleglosci [m] na murawie miedzy rzutem siatki pikseli przez prawdziwe i policzone H."""
    gu, gv = np.meshgrid(np.linspace(0.2, 0.8, 4) * W, np.linspace(0.45, 0.9, 3) * H)
    G = np.stack([gu.ravel(), gv.ravel(), np.ones(gu.size)])

    def ground(Hm):
        g = np.linalg.solve(Hm, G)
        return (g[:2] / g[2]).T
    d = []
    for t in range(0, NF, 7):
        if not covered[t]:
            continue
        R, f, C = final_cam(t)
        Rt, ft, Ct = kamera(t, dryf)
        d.append(np.median(np.linalg.norm(ground(P_mat(R, f, C, PP)[:, [0, 1, 3]])
                                          - ground(P_mat(Rt, ft, Ct, PP)[:, [0, 1, 3]]), axis=1)))
    return float(np.median(d)), float(np.percentile(d, 95))


def licz(recs, pozycja, dryf):
    e2 = etap2(recs, "ptz", PP, FS, MAX_ERR, FPS, NF, pozycja=pozycja, okno_s=60.0)
    fc, cov = etap3(recs, e2, NF, FPS)
    return e2, fc, cov, blad_na_murawie(fc, cov, dryf)


def main():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)          # log z ujemnej ogniskowej = blad testu
        stoi = recs_dla(False, zle_f=True)
        e_a, fc_a, _, b_a = licz(stoi, "auto", False)
        e_s, fc_s, _, b_s = licz(stoi, "stala", False)
    print(f"kamera stoi: auto -> {e_a['pozycja']} (dryf {e_a['dryf_m']:.2f} m), blad na murawie {b_a[0]:.3f} / "
          f"{b_a[1]:.3f} m (mediana / p95)")
    assert e_a["pozycja"] == "stala" and e_a["dryf_m"] < 0.5
    assert all(np.array_equal(fc_a(t)[0], fc_s(t)[0]) and fc_a(t)[1] == fc_s(t)[1]
               and np.array_equal(fc_a(t)[2], fc_s(t)[2]) for t in range(0, NF, 97)), "auto != stala przy stojacej"
    assert b_a[0] < 0.15, b_a

    # kamera stoi, ale surowe pozycje sa obciazone co drugie okno o 1.2 m: dryf "widac", blad dopasowania nie
    # spada -> auto zostaje przy jednej pozycji
    obc = recs_dla(False)
    for r in obc:
        if r["raw"] is not None and (r["i"] // (60 * FPS)) % 2:
            r["raw"]["C"] = r["raw"]["C"] + np.array([1.2, 0.0, 0.0])
    e_b, _, _, b_b = licz(obc, "auto", False)
    print(f"kamera stoi, surowe obciazone: auto -> {e_b['pozycja']} (dryf {e_b['dryf_m']:.2f} m), blad na murawie "
          f"{b_b[0]:.3f} m")
    assert e_b["dryf_m"] > 0.5 and e_b["pozycja"] == "stala"

    leci = recs_dla(True)
    e_o, _, _, b_o = licz(leci, "auto", True)
    _, _, _, b_1 = licz(leci, "stala", True)
    print(f"kamera dryfuje 2.3 m: auto -> {e_o['pozycja']} (dryf {e_o['dryf_m']:.2f} m), blad na murawie: "
          f"okna {b_o[0]:.3f} / {b_o[1]:.3f} m, jedna pozycja {b_1[0]:.3f} / {b_1[1]:.3f} m")
    assert e_o["pozycja"] == "okna" and e_o["dryf_m"] > 0.5
    assert b_o[0] < 0.6 * b_1[0] and b_o[1] < b_1[1], (b_o, b_1)
    print("OK")


def test_kalibracja_ptz():
    main()


if __name__ == "__main__":
    main()
