"""
dynamiczna.py — pozycja drona zmienna w czasie: odporne wygladzenie surowych pozycji PnLCalib.

Dlaczego tak (wynik przebiegu na pelnej polowie, 7.12.2026): surowe pozycje z PnLCalib pokazuja prawdziwy ruch
drona (np. spadek o ~2.5 m wysokosci w ~1370 s, przesuniecie ~3 m w ~2600 s) plus szum ~0.5-1 m na probke.
Wspolna optymalizacja krzywej z obrotem i zoomem klatek nie poprawiala dopasowania punktow i tam, gdzie danych
bylo malo, robila szpilki 3-7 m (i zla homografie, np. kl. 57370). Ta wersja:

  1. surowe pozycje (co 5. klatke) -> mediana kroczaca z `mediana_s` sekund; probki dalej niz 4 sigma od niej
     odrzucone (pojedyncze bledne kalibracje),
  2. kubiczny B-spline z wezlami co `wezel_s` s, karany za przyspieszenie (`acc_sigma` m/s^2), dopasowany
     odpornie (Huber, kilka iteracji IRLS) — gladka krzywa, ktora idzie za ruchem drona, ale nie za szumem,
  3. kazda klatka: obrot + zoom przy C(t) i wygladzenie — te same funkcje co v3 (ptz.fit_frame / etap3).

Alarm (bez MOT): klatki, w ktorych ten sam piksel obrazu "skacze" po murawie o wiecej niz `alarm_m` miedzy
kolejnymi klatkami (prawdziwy obrot kamery to ~0.1 m na klatke) — tam kalibracja sie psuje.
"""

import multiprocessing as mp
from contextlib import contextmanager
import time

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

from stal.kalibracja.ptz import P_mat, dobra_f, dobry_raw, etap3, fit_frame

@contextmanager
def jeden_watek():
    """Na czas puli procesow: BLAS/OpenMP i OpenCV na 1 watku. Ustawiane w procesie glownym PRZED fork —
    procesy robocze dziedzicza (ustawianie w samym procesie roboczym potrafi zawiesic OpenBLAS)."""
    lim, n0 = None, None
    try:
        from threadpoolctl import threadpool_limits
        lim = threadpool_limits(1)
    except Exception:
        pass
    try:
        import cv2
        n0 = cv2.getNumThreads()
        cv2.setNumThreads(1)
    except Exception:
        pass
    try:
        yield
    finally:
        if lim is not None:
            lim.restore_original_limits()
        if n0 is not None:
            import cv2
            cv2.setNumThreads(n0)




def baza(t, t0, h, M):
    """Jednorodny kubiczny B-spline: indeksy (n, 4) punktow kontrolnych i wagi (n, 4) dla czasow t."""
    u = np.clip((np.asarray(t, float) - t0) / h, 0.0, M - 3 - 1e-9)
    k = np.floor(u).astype(int)
    s = u - k
    w = np.stack([(1 - s) ** 3, 3 * s ** 3 - 6 * s ** 2 + 4, -3 * s ** 3 + 3 * s ** 2 + 3 * s + 1, s ** 3], 1) / 6.0
    return k[:, None] + np.arange(4), w


def szum_surowych(t, C, maks_dt=0.5):
    """Sigma jednej surowej pozycji [m] na os: z roznic kolejnych probek (dron w 1/6 s prawie stoi)."""
    d = np.diff(C, axis=0)[np.diff(t) <= maks_dt]
    if len(d) < 5:
        return np.array([0.5, 0.5, 0.5])
    mad = np.median(np.abs(d - np.median(d, axis=0)), axis=0)
    return np.maximum(1.4826 * mad / np.sqrt(2), 0.05)


def mediana_kroczaca(t, C, okno_s):
    lo = np.searchsorted(t, t - okno_s / 2)
    hi = np.searchsorted(t, t + okno_s / 2, side="right")
    return np.array([np.median(C[a:b], axis=0) for a, b in zip(lo, hi)])


def krzywa_odporna(t, C, T0, T1, wezel_s, acc_sigma, sig, iteracje=6, huber=2.0):
    """Gladki B-spline przez punkty (t, C) z kara za przyspieszenie, odporny (IRLS Huber).
    Zwraca funkcje czas -> pozycja [n, 3]."""
    h = wezel_s
    M = max(1, int(np.ceil((T1 - T0) / h))) + 3
    idx, w = baza(t, T0, h, M)
    n = len(t)
    A = coo_matrix((w.ravel(), (np.repeat(np.arange(n), 4), idx.ravel())), shape=(n, M)).tocsr()
    D = diags([np.ones(M - 2), -2 * np.ones(M - 2), np.ones(M - 2)], [0, 1, 2], shape=(M - 2, M)).tocsr()
    kara = (D.T @ D) / (h * h * acc_sigma) ** 2 + diags(np.full(M, 1e-8))
    ctrl = np.zeros((M, 3))
    for c in range(3):
        wag = np.ones(n)
        for _ in range(iteracje):
            Aw = A.multiply(wag[:, None]).tocsr()
            ctrl[:, c] = spsolve(((A.T @ Aw) / sig[c] ** 2 + kara).tocsc(), (Aw.T @ C[:, c]) / sig[c] ** 2)
            r = np.abs(A @ ctrl[:, c] - C[:, c]) / sig[c]
            wag = np.where(r <= huber, 1.0, huber / np.maximum(r, 1e-9))

    def C_w(tt):
        i, ww = baza(tt, T0, h, M)
        return np.einsum("nk,nkc->nc", ww, ctrl[i])
    return C_w


def skoki_murawy(Hs, covered, W, H):
    """Mediana przesuniecia [m] na murawie 12 punktow obrazu miedzy klatka t a t+1 (NaN bez kalibracji)."""
    gu, gv = np.meshgrid(np.linspace(.2, .8, 4) * W, np.linspace(.45, .9, 3) * H)
    G = np.stack([gu.ravel(), gv.ravel(), np.ones(gu.size)])
    NF = len(Hs)
    g = np.full((NF, 2, G.shape[1]), np.nan)
    ok = np.flatnonzero(covered)
    for a in range(0, len(ok), 20000):
        k = ok[a:a + 20000]
        p = np.linalg.inv(Hs[k]) @ G
        g[k] = p[:, :2] / p[:, 2:3]
    return np.r_[np.median(np.linalg.norm(np.diff(g, axis=0), axis=1), axis=1), np.nan]


_WSP = {}


def _dopasuj_kawalek(zakres):
    a, b = zakres
    w = _WSP
    out = []
    prev, prev_k = None, -99
    for k in range(a, b):
        r = w["recs"][k]
        wyn = None
        if len(r["corr"]) >= 4:
            C = w["C_t"][min(int(r["i"]), w["NF"] - 1)]
            inits = []
            if prev is not None and k - prev_k <= 5:
                inits.append(prev)
            if r["raw"] is not None and dobra_f(r["raw"]["f"]):
                inits.append((r["raw"]["R"], r["raw"]["f"]))
            best = None
            for R0, f0 in inits:
                s = fit_frame(r["corr"], R0, f0, C, w["PP"], w["FS"], w["MAX_ERR"])
                if s and (best is None or s[2] < best[2]):
                    best = s
            if best and best[2] <= w["MAX_ERR"]:
                wyn = (best[0], best[1], C)
                prev, prev_k = (best[0], best[1]), k
        out.append(wyn)
    return a, out


def kalibracja_dynamiczna(recs, W, H, fps, NF, wezel_s=2.0, acc_sigma=0.1, mediana_s=3.0, smooth_sigma=4.0,
                          outlier_deg=1.5, max_gap_s=2.0, max_err=None, alarm_m=0.5, procesy=None, postep=print):
    """recs jak z etapu 1 (lista dict i, corr, raw). Zwraca dict: Hs [NF,3,3] (boisko -> obraz), covered [NF],
    C_t [NF,3], t_krzywa / C_krzywa (siatka 0.2 s), t_raw / C_raw, odrzucone (maska surowych), sig_raw,
    skoki [NF] (m na murawie miedzy klatkami), alarm (klatki ze skokiem > alarm_m), fits_ok."""
    PP = np.array([W / 2, H / 2])
    MAX_ERR = max_err or 0.01 * W
    FS = 2.0 * W / 960
    recs = sorted(recs, key=lambda r: r["i"])
    T0, T1 = 0.0, NF / fps

    valid = [r for r in recs if dobry_raw(r, MAX_ERR)]
    if len(valid) < 10:
        raise RuntimeError("Za malo poprawnych surowych kalibracji (< 10)")
    t_raw = np.array([r["i"] for r in valid], float) / fps
    C_raw = np.array([r["raw"]["C"] for r in valid], float)
    sig = szum_surowych(t_raw, C_raw)

    # 1. mediana kroczaca, odrzucenie pojedynczych blednych kalibracji
    med = mediana_kroczaca(t_raw, C_raw, mediana_s)
    zle = (np.abs(C_raw - med) > 4 * sig).any(axis=1)
    # 2. gladka, odporna krzywa
    t_ = time.time()
    C_w = krzywa_odporna(t_raw[~zle], C_raw[~zle], T0, T1, wezel_s, acc_sigma, sig)
    C_t = C_w(np.arange(NF) / fps)
    postep(f"[dynamiczna] surowych pozycji {len(valid)}, odrzuconych jako bledne {zle.sum()} "
           f"({100 * zle.mean():.1f}%), szum jednej [m] x/y/z = {np.round(sig, 2)}, "
           f"wezly co {wezel_s:g} s, acc_sigma {acc_sigma:g} m/s^2 ({time.time() - t_:.0f} s)")

    # 3. kazda klatka: obrot + zoom przy C(t) — ta sama petla co v3 (ptz.etap2), tylko z pozycja C(t);
    #    kawalki rownolegle na rdzeniach CPU
    t_ = time.time()
    _WSP.update(recs=recs, C_t=C_t, NF=NF, PP=PP, FS=FS, MAX_ERR=MAX_ERR)
    kaw = [(a, min(len(recs), a + 2000)) for a in range(0, len(recs), 2000)]
    procesy = procesy or mp.cpu_count()
    fits = [None] * len(recs)
    if procesy > 1 and len(kaw) > 1:
        with jeden_watek(), mp.get_context("fork").Pool(min(procesy, len(kaw))) as pula:
            for a, wyn in pula.imap_unordered(_dopasuj_kawalek, kaw):
                fits[a:a + len(wyn)] = wyn
    else:
        for k in kaw:
            a, wyn = _dopasuj_kawalek(k)
            fits[a:a + len(wyn)] = wyn
    ok = sum(f is not None for f in fits)
    postep(f"[dynamiczna] dopasowanie klatek: {ok}/{len(recs)} ({procesy} procesow, {time.time() - t_:.0f} s)")

    e2 = dict(fits=fits, mode="ptz", C_fix=np.median(C_raw, axis=0), C_t=C_t)
    final_cam, covered = etap3(recs, e2, NF, fps, smooth_sigma=smooth_sigma, outlier_deg=outlier_deg,
                               max_gap_s=max_gap_s)
    if final_cam is None:
        raise RuntimeError("Brak poprawnej kalibracji")
    Hs = np.full((NF, 3, 3), np.nan)
    f_t = np.full(NF, np.nan)
    R_t = np.full((NF, 3, 3), np.nan)
    for t in range(NF):
        if covered[t]:
            R, f, C = final_cam(t)
            Hs[t] = P_mat(R, f, C, PP)[:, [0, 1, 3]]
            f_t[t] = f
            R_t[t] = R

    sk = skoki_murawy(Hs, covered, W, H)
    alarm = np.flatnonzero(sk > alarm_m)
    tk = np.arange(T0, T1, 0.2)
    return dict(Hs=Hs, f=f_t, R=R_t, covered=covered, C_t=C_t, t_krzywa=tk, C_krzywa=C_w(tk), t_raw=t_raw, C_raw=C_raw,
                odrzucone=zle, sig_raw=sig, skoki=sk, alarm=alarm, fits_ok=ok)
