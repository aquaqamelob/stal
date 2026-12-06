"""
ptz.py — etapy 2/3 kalibracji (z kalibruj.py, bez torcha i PnLCalib, wiec testowalne na syntetycznej kamerze).

  2/3 pozycja kamery + dopasowanie obrotu i zoomu w kazdej klatce do punktow z sieci (corr)
  3/3 odrzucenie skokow + wygladzanie w czasie -> kamera (R, f, C) na kazda klatke

Pozycja kamery (v3):
  stala  jedna pozycja na caly zakres (jak v2): wspolna optymalizacja z <= 40 klatek.
  okna   pozycja wolnozmienna: ta sama optymalizacja w oknach `okno_s` (domyslnie 60 s, <= 20 klatek na okno),
         mediana po sasiednich oknach, liniowo miedzy srodkami okien. Dla drona, ktory dryfuje w czasie meczu:
         przy jednej pozycji na 45 min obrot + zoom nie zniosa przesuniecia kamery (rozjazd linii ~15-25 px).
  auto   okna liczone zawsze (tabela do diagnozy); uzyte, gdy pozycja w oknach odchodzi od wspolnej o wiecej
         niz `prog_dryfu_m` (domyslnie 0.5 m) I zmniejsza blad dopasowania klatek (co 10. klatka) o >= 5%;
         inaczej stala (wynik jak v2). Drugi warunek odroznia prawdziwy dryf od obciazenia surowych pozycji.
  Pozycja okna: start z mediany surowych pozycji PnLCalib w oknie, potem wspolna optymalizacja okna. Sama
  optymalizacja ruszona od wspolnej pozycji z niej nie schodzi (test: dryf 2.3 m wykryty jako 0.03 m).

Ogniskowa (v3): surowe wyniki z ogniskowa <= 0 albo NaN (zdarzaja sie w heuristic_voting) sa odrzucane, zanim
trafia do log() — wczesniej cicho psuly start dopasowania klatki i mogly wywrocic wspolna optymalizacje pozycji.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation as Rot


def dobra_f(f):
    return f is not None and bool(np.isfinite(f)) and f > 0


def dobry_raw(r, max_err, min_corr=6):
    """Surowa kalibracja nadaje sie do pozycji kamery i jako start dopasowania."""
    s = r["raw"]
    return (s is not None and s["err"] <= max_err and len(r["corr"]) >= min_corr and dobra_f(s["f"])
            and np.isfinite(s["C"]).all() and np.isfinite(s["R"]).all())


def proj(R, f, C, X, pp, fy=None):
    Xc = (X - C) @ R.T
    z = np.maximum(Xc[:, 2], 1e-3)
    return np.stack([f * Xc[:, 0] / z + pp[0], (fy or f) * Xc[:, 1] / z + pp[1]], 1), Xc[:, 2]


def P_mat(R, f, C, pp, fy=None):
    K = np.array([[f, 0, pp[0]], [0, fy or f, pp[1]], [0, 0, 1.]])
    return K @ R @ np.hstack([np.eye(3), -np.asarray(C, float).reshape(3, 1)])


def fit_frame(corr, R0, f0, C, PP, FS, MAX_ERR, pts=None):
    """Obrot + log ogniskowej przy znanej pozycji C. Zwraca (R, f, mediana bledu [px]) albo None."""
    if not dobra_f(f0):
        return None
    X, uv0 = corr[:, 2:], corr[:, :2]

    def res(d):
        R = Rot.from_rotvec(d[:3]).as_matrix() @ R0
        return (proj(R, np.exp(d[3]), C, X, PP)[0] - uv0).ravel()

    try:
        s = least_squares(res, [0., 0., 0., np.log(f0)], loss="huber", f_scale=FS, max_nfev=100)
    except Exception:
        return None
    e = np.hypot(*res(s.x).reshape(-1, 2).T)
    keep = e < 3 * MAX_ERR
    if pts is None and 4 <= keep.sum() < len(e):
        return fit_frame(corr[keep], Rot.from_rotvec(s.x[:3]).as_matrix() @ R0, float(np.exp(s.x[3])), C, PP, FS,
                         MAX_ERR, pts=1)
    return Rot.from_rotvec(s.x[:3]).as_matrix() @ R0, float(np.exp(s.x[3])), float(np.median(e))


def wspolna_pozycja(raw, C_init, PP, FS, max_n=40):
    """Jedna pozycja kamery dla klatek `raw` (do max_n rownomiernie): wspolna optymalizacja pozycji + obrotu i
    zoomu kazdej klatki. Zwraca (C, blad_start, blad_koniec); C_init, gdy optymalizacja nie poprawila bledu."""
    sel = [raw[j] for j in np.unique(np.linspace(0, len(raw) - 1, min(max_n, len(raw))).astype(int))]
    nres = [2 * len(r["corr"]) for r in sel]

    def jres(q):
        C, o = q[:3], []
        for j, r in enumerate(sel):
            d = q[3 + 4 * j: 7 + 4 * j]
            R = Rot.from_rotvec(d[:3]).as_matrix() @ r["raw"]["R"]
            o.append((proj(R, np.exp(d[3]), C, r["corr"][:, 2:], PP)[0] - r["corr"][:, :2]).ravel())
        return np.concatenate(o)

    q0 = np.concatenate([np.asarray(C_init, float)] + [[0., 0., 0., np.log(r["raw"]["f"])] for r in sel])
    sp = lil_matrix((sum(nres), len(q0)), dtype=int)
    row = 0
    for j, n in enumerate(nres):
        sp[row:row + n, :3] = 1
        sp[row:row + n, 3 + 4 * j: 7 + 4 * j] = 1
        row += n
    e0 = float(np.median(np.abs(jres(q0))))
    try:
        jr = least_squares(jres, q0, loss="huber", f_scale=FS, jac_sparsity=sp, max_nfev=200)
        e1 = float(np.median(np.abs(jres(jr.x))))
        return (jr.x[:3] if e1 <= e0 * 1.05 else np.asarray(C_init, float)), e0, e1
    except Exception as ex:
        print("Wspolna optymalizacja nie wyszla:", ex)
        return np.asarray(C_init, float), e0, e0


def pozycje_w_oknach(valid_raw, C_fix, fps, NF, PP, FS, okno_s=60.0, min_n=8, max_n=20):
    """Pozycja kamery w oknach czasu. Zwraca (tabela: lista dict na okno, C_t [NF, 3] na kazda klatke zakresu,
    dryf = najwieksza odleglosc pozycji okna od wspolnej [m])."""
    K = max(1, int(round(okno_s * fps)))
    okna = list(range(0, NF, K))
    Cw, tab = np.full((len(okna), 3), np.nan), []
    for j, s in enumerate(okna):
        e = min(NF, s + K)
        raw = [r for r in valid_raw if s <= r["i"] < e]
        wiersz = dict(od_s=round(s / fps, 1), do_s=round(e / fps, 1), n=len(raw))
        if raw:
            wiersz.update(zip(("surowe_x", "surowe_y", "surowe_z"),
                              np.round(np.median([r["raw"]["C"] for r in raw], axis=0), 3)))
        if len(raw) >= min_n:
            # start z mediany surowych pozycji okna: sama optymalizacja z 60 s ruszona od wspolnej pozycji zostaje
            # przy niej (obrot + zoom kazdej klatki prawie znosza przesuniecie, dolina bledu jest plaska)
            C_med = np.median([r["raw"]["C"] for r in raw], axis=0)
            C, e0, e1 = wspolna_pozycja(raw, C_med, PP, FS, max_n=max_n)
            Cw[j] = C
            wiersz.update(x=round(float(C[0]), 3), y=round(float(C[1]), 3), z=round(float(C[2]), 3),
                          blad_przed_px=round(e0, 2), blad_po_px=round(e1, 2))
        tab.append(wiersz)
    ok = np.isfinite(Cw).all(1)
    if not ok.any():
        return tab, np.tile(np.asarray(C_fix, float), (NF, 1)), 0.0
    sr = np.array([(s + min(NF, s + K)) / 2.0 for s in okna])
    Cw = np.stack([np.interp(sr, sr[ok], Cw[ok, k]) for k in range(3)], 1)      # brakujace okna z sasiadow
    if len(Cw) >= 3:
        Cw = median_filter(Cw, size=(3, 1), mode="nearest")                    # jedno zle okno nie ciagnie
    for w, c in zip(tab, Cw):
        w.update(wygladzone_x=round(float(c[0]), 3), wygladzone_y=round(float(c[1]), 3),
                 wygladzone_z=round(float(c[2]), 3), od_wspolnej_m=round(float(np.linalg.norm(c - C_fix)), 3))
    T = np.arange(NF, dtype=float)
    C_t = np.stack([np.interp(T, sr, Cw[:, k]) for k in range(3)], 1)
    return tab, C_t, float(np.max(np.linalg.norm(Cw - np.asarray(C_fix, float), axis=1)))


def _blad_probki(recs, C_fix, C_t, PP, FS, MAX_ERR, NF, co=10):
    """Mediana bledu dopasowania (obrot + zoom) co `co`-tej klatki z surowym startem: jedna pozycja vs okna."""
    es, eo = [], []
    for r in recs[::co]:
        if len(r["corr"]) < 4 or r["raw"] is None or not dobra_f(r["raw"]["f"]):
            continue
        a = fit_frame(r["corr"], r["raw"]["R"], r["raw"]["f"], C_fix, PP, FS, MAX_ERR)
        b = fit_frame(r["corr"], r["raw"]["R"], r["raw"]["f"], C_t[min(int(r["i"]), NF - 1)], PP, FS, MAX_ERR)
        if a and b:
            es.append(a[2])
            eo.append(b[2])
    return (float(np.median(es)), float(np.median(eo))) if es else (np.inf, np.inf)


def etap2(recs, mode, PP, FS, MAX_ERR, fps, NF, pozycja="auto", okno_s=60.0, prog_dryfu_m=0.5, postep=None):
    """Zwraca dict: fits (na rec: (R, f, C) albo None), mode, C_fix, C_t (pozycja na klatke albo None),
    pozycja ('stala' / 'okna'), okna (tabela), dryf_m, valid_raw."""
    valid_raw = [r for r in recs if dobry_raw(r, MAX_ERR)]
    odrz_f = sum(r["raw"] is not None and not dobra_f(r["raw"]["f"]) for r in recs)
    print(f'Surowa kalibracja OK: {len(valid_raw)}/{sum(r["raw"] is not None for r in recs)} prob '
          f"(prog bledu {MAX_ERR:.1f} px)" + (f", odrzucone ze zla ogniskowa: {odrz_f}" if odrz_f else ""))
    if mode == "ptz" and len(valid_raw) < 5:
        print("Za malo dobrych klatek do estymacji pozycji kamery -> tryb smooth")
        mode = "smooth"
    fits = [None] * len(recs)
    wynik = dict(fits=fits, mode=mode, C_fix=None, C_t=None, pozycja=None, okna=[], dryf_m=None,
                 valid_raw=valid_raw)
    if mode != "ptz":
        for k, r in enumerate(recs):
            if r["raw"] is not None and r["raw"]["err"] <= MAX_ERR and dobra_f(r["raw"]["f"]):
                fits[k] = (r["raw"]["R"], r["raw"]["f"], r["raw"]["C"])
        return wynik

    C0 = np.median([r["raw"]["C"] for r in valid_raw], axis=0)
    C_fix, _, _ = wspolna_pozycja(valid_raw, C0, PP, FS, max_n=40)
    print(f"Pozycja kamery [m, srodek boiska = 0,0]: x={C_fix[0]:.1f} y={C_fix[1]:.1f} "
          f"wysokosc={-C_fix[2]:.1f}  (stal10minut: ok. x=-0.5 y=55.3 wysokosc=29.0)")
    C_t = None
    if pozycja in ("okna", "auto") and okno_s > 0:
        tab, C_okna, dryf = pozycje_w_oknach(valid_raw, C_fix, fps, NF, PP, FS, okno_s=okno_s)
        wynik.update(okna=tab, dryf_m=dryf)
        uzyj, opis = pozycja == "okna", ""
        if pozycja == "auto":
            if dryf <= prog_dryfu_m:
                opis = f"dryf <= {prog_dryfu_m} m"
            else:                                     # dryf albo tylko obciazenie surowych pozycji? decyduje blad
                es, eo = _blad_probki(recs, C_fix, C_okna, PP, FS, MAX_ERR, NF)
                uzyj = eo < 0.95 * es
                opis = f"blad dopasowania klatek {es:.2f} px (jedna) vs {eo:.2f} px (okna)"
                wynik.update(blad_stala_px=es, blad_okna_px=eo)
        print(f"Pozycja w oknach {okno_s:g} s: {len(tab)} okien, najdalej {dryf:.2f} m od wspolnej -> "
              + ("pozycja wolnozmienna (okna)" if uzyj else "jedna pozycja") + (f" ({opis})" if opis else ""))
        if uzyj:
            C_t = C_okna
    wynik.update(C_fix=C_fix, C_t=C_t, pozycja="okna" if C_t is not None else "stala")

    prev, prev_k = None, -99
    it = enumerate(recs) if postep is None else enumerate(postep(recs))
    for k, r in it:
        if len(r["corr"]) < 4:
            continue
        C = C_fix if C_t is None else C_t[min(int(r["i"]), NF - 1)]
        inits = []
        if prev is not None and k - prev_k <= 5:
            inits.append(prev)
        if r["raw"] is not None and dobra_f(r["raw"]["f"]):
            inits.append((r["raw"]["R"], r["raw"]["f"]))
        best = None
        for R0, f0 in inits:
            s = fit_frame(r["corr"], R0, f0, C, PP, FS, MAX_ERR)
            if s and (best is None or s[2] < best[2]):
                best = s
        if best and best[2] <= MAX_ERR:
            fits[k] = (best[0], best[1], C)
            prev, prev_k = (best[0], best[1]), k
    return wynik


def etap3(recs, e2, NF, fps, smooth_sigma=4.0, outlier_deg=1.5, max_gap_s=2.0):
    """Odrzucenie skokow + wygladzanie. Zwraca (final_cam(t) -> (R, f, C), covered [NF]) albo (None, None),
    gdy nie ma zadnej poprawnej kalibracji."""
    fits, mode = e2["fits"], e2["mode"]
    ks = [k for k, f_ in enumerate(fits) if f_ is not None]
    if not ks:
        return None, None
    R_ref = fits[ks[0]][0]
    tv = np.array([recs[k]["i"] for k in ks], float)
    Sv = np.array([np.r_[Rot.from_matrix(fits[k][0] @ R_ref.T).as_rotvec(), np.log(fits[k][1]),
                         fits[k][2] if mode == "smooth" else []] for k in ks])
    if len(tv) >= 9:
        med = median_filter(Sv, size=(9, 1), mode="nearest")
        good = (np.degrees(np.linalg.norm(Sv[:, :3] - med[:, :3], axis=1)) < outlier_deg) & \
               (np.abs(Sv[:, 3] - med[:, 3]) < 0.05)
        print(f"Odrzucone skoki (outliery): {(~good).sum()} z {len(good)}")
        tv, Sv = tv[good], Sv[good]
    Tall = np.arange(NF, dtype=float)
    S = np.stack([np.interp(Tall, tv, Sv[:, j]) for j in range(Sv.shape[1])], 1)
    if smooth_sigma > 0:
        S = gaussian_filter1d(S, smooth_sigma, axis=0, mode="nearest")
    idx = np.clip(np.searchsorted(tv, Tall), 0, len(tv) - 1)
    dist = np.minimum(np.abs(Tall - tv[idx]), np.abs(Tall - tv[np.clip(idx - 1, 0, len(tv) - 1)]))
    covered = dist <= max_gap_s * fps
    C_fix, C_t = e2["C_fix"], e2["C_t"]

    def final_cam(t):
        s = S[t]
        if mode != "ptz":
            C = s[4:7]
        else:
            C = C_fix if C_t is None else C_t[t]
        return Rot.from_rotvec(s[:3]).as_matrix() @ R_ref, float(np.exp(s[3])), C

    return final_cam, covered
