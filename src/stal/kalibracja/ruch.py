"""
ruch.py — ruch kamery mierzony z obrazu + laczenie z kalibracja (homografia na klatke).

1. ruch_obrazu: dla kazdej pary sasiednich klatek homografia G_t (obraz t -> obraz t+1) z przeplywu optycznego
   punktow na murawie (tekstura sztucznej trawy, pasy, linie). Dla punktow lezacych na murawie to przeksztalcenie
   jest dokladnie H_{t+1} H_t^-1 — niezaleznie od tego, czy dron sie obraca, przesuwa, czy zoomuje.
   Zawodnicy, trybuny i nakladki odpadaja w RANSAC (+ maska: boisko z kalibracji startowej, bez gornego pasa
   z tablica wyniku i bez logo). Liczone rownolegle na rdzeniach CPU, na obrazie zmniejszonym (`skala`).

2. polacz: homografia kazdej klatki H_t = S^-1 A_t S H0_t, gdzie H0 = kalibracja startowa (kamera z dynamiczna
   pozycja drona), A_t = mala korekta w obrazie (8 liczb, pelna homografia). Koszt (w jednostkach sigma,
   odporny soft-L1):
     - punkty z sieci PnLCalib (sig_kp px): gdzie jestesmy — zaszumione, czasem bledne przez kilka sekund,
     - ruch obrazu (sig_ruch px): o ile przesunela sie kamera miedzy klatkami — bardzo dokladne, ale samo
       z czasem by sie rozjezdzalo,
     - slaby prior (sig_prior px): korekta mala, gdy brak innych danych.
   Kiedy siec myli sie przez kilka sekund, jej punkty nie zgadzaja sie z ruchem obrazu i przegrywaja; ruch
   obrazu przenosi poprawna kalibracje z sasiednich sekund. 8 liczb na klatke (zamiast obrotu + zooma) pozwala
   tez lepiej dopasowac caly kadr naraz (pole karne i kolo srodkowe), gdy model kamery nie jest idealny.
   Liczone oknami z zakladka; klatki z zakladki trzymane przy wyniku poprzedniego okna (ciaglosc).
"""

import multiprocessing as mp
from contextlib import contextmanager
import time

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix, diags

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




def S_mat(W, H):
    """px -> wspolrzedne znormalizowane (srodek kadru = 0, szerokosc = 2)."""
    return np.array([[2.0 / W, 0, -1.0], [0, 2.0 / W, -H / W], [0, 0, 1.0]])


# ---------------------------------------------------------------- 1. ruch obrazu
_WSP = {}


def _maska(Hm, W, H, skala, maska_gora, maska_logo, margines_m=4.0):
    w, h = int(round(W * skala)), int(round(H * skala))
    m = np.zeros((h, w), np.uint8)
    if Hm is not None and np.isfinite(Hm).all():
        L2, W2 = 52.5 + margines_m, 34.0 + margines_m
        t = np.linspace(0, 1, 40)
        brzeg = np.concatenate([np.c_[-L2 + 2 * L2 * t, -W2 + 0 * t], np.c_[L2 + 0 * t, -W2 + 2 * W2 * t],
                                np.c_[L2 - 2 * L2 * t, W2 + 0 * t], np.c_[-L2 + 0 * t, W2 - 2 * W2 * t]])
        p = Hm @ np.c_[brzeg, np.ones(len(brzeg))].T
        ok = p[2] > 1e-6
        if ok.sum() >= 3:
            uv = np.clip((p[:2, ok] / p[2, ok]).T * skala, -4 * w, 5 * w)
            cv2.fillPoly(m, [cv2.convexHull(uv.astype(np.float32)).astype(np.int32)], 255)
    if not m.any():
        m[:] = 255
    m[: int(maska_gora * h)] = 0
    m[int((1 - maska_logo[1]) * h):, : int(maska_logo[0] * w)] = 0
    return m


def _obrot_zoom(p0, p1, f, pp):
    """Ruch miedzy klatkami jako obrot kamery + zoom (dron przesuwa sie o mm przy odleglosci 40-80 m):
    p1 ~ K(f*s) R K(f)^-1 p0. 4 liczby zamiast 8 -> duzo mniejszy blad przy skladaniu wielu klatek."""
    from scipy.spatial.transform import Rotation as Rot
    K0 = np.array([[f, 0, pp[0]], [0, f, pp[1]], [0, 0, 1.0]])
    x0 = (np.linalg.inv(K0) @ np.c_[p0, np.ones(len(p0))].T).T

    def M(q):
        K1 = np.array([[f * np.exp(q[3]), 0, pp[0]], [0, f * np.exp(q[3]), pp[1]], [0, 0, 1.0]])
        return K1 @ Rot.from_rotvec(q[:3]).as_matrix()

    def res(q):
        y = (M(q) @ x0.T).T
        return (y[:, :2] / y[:, 2:3] - p1).ravel()
    s = least_squares(res, np.zeros(4), loss="soft_l1", f_scale=0.7, x_scale=1e-3, max_nfev=50)
    return M(s.x) @ np.linalg.inv(K0), s


def _para(g0, g1, maska, f=None, pp=None, min_pkt=25, wyprost=None):
    p0 = cv2.goodFeaturesToTrack(g0, maxCorners=500, qualityLevel=0.002, minDistance=10, mask=maska, blockSize=7)
    if p0 is None or len(p0) < min_pkt:
        return None, 0
    kw = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, **kw)
    p0r, st2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, None, **kw)
    ok = (st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm((p0 - p0r)[:, 0], axis=1) < 0.5)
    if ok.sum() < min_pkt:
        return None, int(ok.sum())
    if wyprost is not None:                            # dystorsja obiektywu: ruch liczony w obrazie wyprostowanym
        p0 = wyprost(p0.reshape(-1, 2)).reshape(-1, 1, 2).astype(np.float32)
        p1 = wyprost(p1.reshape(-1, 2)).reshape(-1, 1, 2).astype(np.float32)
    G, inl = cv2.findHomography(p0[ok], p1[ok], cv2.RANSAC, 1.5, maxIters=2000, confidence=0.999)
    n = int(inl.sum()) if inl is not None else 0
    if G is None or n < min_pkt:
        return None, n
    if f is not None and np.isfinite(f) and f > 0:
        a, b = p0[ok][inl[:, 0] == 1, 0], p1[ok][inl[:, 0] == 1, 0]
        G, _ = _obrot_zoom(a, b, f, pp)
    return G, n


def _praca(zad):
    a, b = zad
    from stal.wspolne.wideo import Wideo
    w = _WSP
    W, H, skala = w["W"], w["H"], w["skala"]
    D = np.diag([skala, skala, 1.0])
    Di = np.diag([1 / skala, 1 / skala, 1.0])
    wid = Wideo(w["film"])
    out = []
    prev = None
    dys = w.get("dys")
    wyprost = None if dys is None or dys.zero else (lambda p: dys.wyprostuj(p / skala) * skala)
    for f, img in wid.klatki(w["F0"] + a, w["F0"] + b + 1):
        g = cv2.cvtColor(cv2.resize(img, (int(round(W * skala)), int(round(H * skala))),
                                    interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        t = f - w["F0"]
        if prev is not None:
            tp, gp = prev
            Hm = w["Hs"][tp] if w["ok"][tp] else None
            fo = w["f"][tp] * skala if w["f"] is not None and w["ok"][tp] else None
            maska = _maska(Hm if not w["obrot"] else None, W, H, skala, w["maska_gora"], w["maska_logo"])
            G, n = _para(gp, g, maska, fo, (W * skala / 2, H * skala / 2), wyprost=wyprost)
            out.append((tp, None if G is None else Di @ G @ D, n))
        prev = (t, g)
    wid.zamknij()
    return out


def ruch_obrazu(film, F0, NF, Hs, covered, W, H, f=None, skala=0.5, procesy=None, kawalek=1500, maska_gora=0.09,
                maska_logo=(0.22, 0.12), dys=None, postep=print):
    """G [NF,3,3]: obraz klatki t -> obraz t+1 (px pelnej rozdzielczosci), NaN gdy nie wyszlo; n [NF] punktow.
    f [NF]: ogniskowa [px] z kalibracji startowej -> model obrot + zoom (caly kadr poza nakladkami);
    bez f: pelna homografia z punktow na murawie (maska boiska z Hs)."""
    _WSP.update(film=str(film), F0=F0, W=W, H=H, skala=skala, Hs=Hs, ok=np.asarray(covered, bool),
                maska_gora=maska_gora, maska_logo=maska_logo, f=f, obrot=f is not None, dys=dys)
    zad = [(a, min(NF - 1, a + kawalek)) for a in range(0, NF - 1, kawalek)]
    procesy = procesy or max(1, mp.cpu_count())
    G = np.full((NF, 3, 3), np.nan)
    n = np.zeros(NF, int)
    t_ = time.time()
    gotowe = 0
    with jeden_watek(), mp.get_context("fork").Pool(min(procesy, len(zad))) as pula:
        for wyn in pula.imap_unordered(_praca, zad):
            for t, g, k in wyn:
                n[t] = k
                if g is not None:
                    G[t] = g
            gotowe += 1
            if gotowe % max(1, len(zad) // 10) == 0 or gotowe == len(zad):
                postep(f"[ruch obrazu] {gotowe}/{len(zad)} kawalkow, {time.time() - t_:.0f} s")
    ok = np.isfinite(G[:NF - 1, 0, 0])
    postep(f"[ruch obrazu] pary klatek z ruchem: {ok.mean() * 100:.1f}%, punktow na murawie (mediana) "
           f"{int(np.median(n[:NF - 1][ok])) if ok.any() else 0}, {procesy} procesow, {time.time() - t_:.0f} s")
    return G, n


# ---------------------------------------------------------------- 2. laczenie
def _A(a):
    A = np.zeros((len(a), 3, 3))
    A[:, 0, 0], A[:, 0, 1], A[:, 0, 2] = 1 + a[:, 0], a[:, 1], a[:, 2]
    A[:, 1, 0], A[:, 1, 1], A[:, 1, 2] = a[:, 3], 1 + a[:, 4], a[:, 5]
    A[:, 2, 0], A[:, 2, 1], A[:, 2, 2] = a[:, 6], a[:, 7], 1.0
    return A


def _proj(M, X):
    """M [n,3,3], X [n,3] -> [n,2]."""
    p = np.einsum("nij,nj->ni", M, X)
    return p[:, :2] / p[:, 2:3]


SIATKA = np.array([[x, y, 1.0] for y in (-0.30, 0.10, 0.45) for x in (-0.7, 0.0, 0.7)])


def _dproj(A, Y):
    """p = proj(A y) i dp/da [n,2,8] dla korekty A (8 liczb, _A)."""
    P = np.einsum("nij,nj->ni", A, Y)
    w = P[:, 2:3]
    p = P[:, :2] / w
    y = Y / w
    D = np.zeros((len(Y), 2, 8))
    D[:, 0, 0:3] = y
    D[:, 1, 3:6] = y
    D[:, 0, 6:8] = -p[:, :1] * y[:, :2]
    D[:, 1, 6:8] = -p[:, 1:2] * y[:, :2]
    return p, D


def _okno(J, H0n, kp, Gn, Aprev, sk, sf, sp, sa, wpr, ln=None, sl=None, iters=20, c_kp=2.0, c_ln=2.0):
    """Jedno okno laczenia: Gauss-Newton (LM) z analitycznym jakobianem i odpornymi wagami (IRLS, Cauchy) dla
    punktow sieci i linii. J: kolejne klatki, H0n [nJ,3,3], kp: t -> (Y = H0n X [k,3], uvn [k,2]),
    ln: t -> (Y [k,3], normalna [k,2], cel [k,2]) — biale linie (odleglosc wzdluz normalnej), Gn: t -> ruch
    obrazu (t -> t+1), Aprev: t -> A (kotwica z poprzedniego okna), wpr [nJ]: waga priora."""
    from scipy.sparse.linalg import spsolve
    nJ = len(J)
    pos = {t: j for j, t in enumerate(J)}
    u = SIATKA
    ln = ln or {}

    def zbierz(d, k_extra):
        f, parts = [], [[] for _ in range(k_extra)]
        for t in J:
            if t in d:
                v = d[t]
                f.append(np.full(len(v[0]), pos[t]))
                for i in range(k_extra):
                    parts[i].append(v[i])
        if not f:
            return np.zeros(0, int), [np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 2))][:k_extra]
        return np.concatenate(f), [np.concatenate(x) for x in parts]

    fk, (Yk, uvk) = zbierz(kp, 2)
    fl, (Yl, nl, ql) = zbierz(ln, 3)
    pj, Q, Gp = [], [], []
    for t in J[:-1]:
        if t in Gn and t + 1 in pos:
            j = pos[t]
            pj.append(j)
            Q.append(((H0n[j + 1] @ np.linalg.inv(H0n[j])) @ u.T).T)
            Gp.append(Gn[t])
    pj = np.array(pj, int)
    Q = np.array(Q).reshape(-1, 3)
    Gp = np.repeat(np.array(Gp).reshape(-1, 3, 3), 9, 0)
    pj9 = np.repeat(pj, 9)
    aj = np.array([pos[t] for t in J if t in Aprev], int)
    acel = np.array([_proj(np.repeat(Aprev[t][None], 9, 0), u) for t in J if t in Aprev]).reshape(-1, 2)
    aj9 = np.repeat(aj, 9)
    jj9 = np.repeat(np.arange(nJ), 9)
    uu = np.tile(u, (nJ, 1))
    wpr9 = np.repeat(wpr, 9)

    def reszty(q, z_jak):
        A = _A(q.reshape(nJ, 8))
        out = []                                      # (reszty [m], wiersze jakobianu: lista (kolumny, wartosci))
        # punkty sieci
        p, D = _dproj(A[fk], Yk)
        e = (p - uvk) / sk
        out.append(("kp", e.ravel(), fk, D / sk))
        # linie: odleglosc wzdluz normalnej
        if len(fl):
            p, D = _dproj(A[fl], Yl)
            e = np.sum(nl * (p - ql), 1) / sl
            out.append(("ln", e, fl, np.einsum("nk,nkm->nm", nl, D)[:, None, :] / sl))
        # prior + kotwice (siatka 9 punktow)
        pg, Dg = _dproj(A[jj9], uu)
        out.append(("pr", ((pg - uu[:, :2]) / sp * wpr9[:, None]).ravel(), jj9, Dg / sp * wpr9[:, None, None]))
        if len(aj):
            pa, Da = _dproj(A[aj9], np.tile(u, (len(aj), 1)))
            out.append(("an", ((pa - acel) / sa).ravel(), aj9, Da / sa))
        # ruch obrazu
        if len(pj):
            xt, Dt = _dproj(A[pj9], np.tile(u, (len(pj), 1)))
            x1, D1 = _dproj(A[pj9 + 1], Q)
            X3 = np.c_[xt, np.ones(len(xt))]
            P = np.einsum("nij,nj->ni", Gp, X3)
            g = P[:, :2] / P[:, 2:3]
            Jg = (Gp[:, :2, :2] - g[:, :, None] * Gp[:, 2:3, :2]) / P[:, 2:3, None]
            e = (x1 - g) / sf
            out.append(("ru", e.ravel(), (pj9, pj9 + 1), (-np.einsum("nab,nbk->nak", Jg, Dt) / sf, D1 / sf)))
        return out

    def uklad(out, wk, wl):
        rows, cols, vals, r = [], [], [], []
        r0 = 0
        for typ, e, f, D in out:
            if typ == "ru":
                (fa, fb), (Da, Db) = f, D
                m = len(fa)
                rr = r0 + np.arange(2 * m).reshape(m, 2)
                for ff, DD in ((fa, Da), (fb, Db)):
                    rows.append(np.repeat(rr[:, :, None], 8, 2).ravel())
                    cols.append(np.broadcast_to((8 * ff[:, None] + np.arange(8))[:, None, :], (m, 2, 8)).ravel())
                    vals.append(DD.ravel())
                r.append(e)
                r0 += 2 * m
                continue
            m, k = D.shape[0], D.shape[1]
            sw = np.ones(m) if typ in ("pr", "an") else np.sqrt(wk if typ == "kp" else wl)
            rr = r0 + np.arange(k * m).reshape(m, k)
            rows.append(np.repeat(rr[:, :, None], 8, 2).ravel())
            cols.append(np.broadcast_to((8 * f[:, None] + np.arange(8))[:, None, :], (m, k, 8)).ravel())
            vals.append((D * sw[:, None, None]).ravel())
            r.append((e.reshape(m, k) * sw[:, None]).ravel())
            r0 += k * m
        Jm = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(r0, 8 * nJ)).tocsr()
        return np.concatenate(r), Jm

    def koszt(out):
        c = 0.0
        for typ, e, _, _ in out:
            if typ == "kp":
                n2 = np.sum(e.reshape(-1, 2) ** 2, 1)
                c += 0.5 * c_kp ** 2 * np.sum(np.log1p(n2 / c_kp ** 2))
            elif typ == "ln":
                c += 0.5 * c_ln ** 2 * np.sum(np.log1p(e ** 2 / c_ln ** 2))
            else:
                c += 0.5 * np.sum(e ** 2)
        return c

    def wagi(out):
        wk, wl = np.ones(len(fk)), np.ones(len(fl))
        for typ, e, _, _ in out:
            if typ == "kp":
                wk = 1.0 / (1.0 + np.sum(e.reshape(-1, 2) ** 2, 1) / c_kp ** 2)
            elif typ == "ln":
                wl = 1.0 / (1.0 + e ** 2 / c_ln ** 2)
        return wk, wl

    q = np.zeros((nJ, 8))
    for t, A in Aprev.items():
        if t in pos:
            q[pos[t]] = [A[0, 0] - 1, A[0, 1], A[0, 2], A[1, 0], A[1, 1] - 1, A[1, 2], A[2, 0], A[2, 1]]
    q = q.ravel()
    out = reszty(q, True)
    c0 = koszt(out)
    lam = 1e-4
    for _ in range(iters):
        wk, wl = wagi(out)
        r, Jm = uklad(out, wk, wl)
        Hm = (Jm.T @ Jm).tocsc()
        g = Jm.T @ r
        d = Hm.diagonal()
        while True:
            dq = spsolve(Hm + lam * diags(d + 1e-9 * d.max() + 1e-12), -g)
            out_n = reszty(q + dq, True)
            c1 = koszt(out_n)
            if c1 <= c0 or lam > 1e6:
                break
            lam *= 10
        if c1 <= c0:
            q, out = q + dq, out_n
            zysk = (c0 - c1) / max(c0, 1e-12)
            c0 = c1
            lam = max(lam / 10, 1e-7)
            if zysk < 1e-6:
                break
        else:
            break
    wk, wl = wagi(out)
    return _A(q.reshape(nJ, 8)), dict(odrzucone_kp=float((wk < 0.2).mean()) if len(wk) else 0.0,
                                      odrzucone_linie=float((wl < 0.2).mean()) if len(wl) else 0.0)


def zgodnosc_czasowa(Hs0, G, covered, W, H, fps, okno_s=8.0, krok=5, prog_px=20.0, min_glosow=6, blok=8000,
                     rundy=4):
    """Glosowanie w czasie: kalibracje klatek s z +-okno_s przeniesione ruchem obrazu na klatke t; t jest zla,
    jesli jej wlasna kalibracja rozni sie od mediany przeniesionych o wiecej niz prog_px (mediana 9 punktow).
    Zwraca (zla [NF] bool, odchylenie_px [NF], glosow [NF])."""
    NF = len(Hs0)
    S = S_mat(W, H)
    Si = np.linalg.inv(S)
    cov = np.asarray(covered, bool) & np.isfinite(Hs0).all(axis=(1, 2))
    H0n = np.einsum("ij,njk->nik", S, np.where(cov[:, None, None], Hs0, np.eye(3)))
    H0i = np.linalg.inv(H0n)
    # lancuch ruchu: M[t] = obraz klatki poczatku odcinka -> obraz klatki t; przerwa ruchu = nowy odcinek
    M = np.tile(np.eye(3), (NF, 1, 1))
    seg = np.zeros(NF, int)
    for t in range(NF - 1):
        g = G[t]
        if np.isfinite(g).all():
            m = (S @ g @ Si) @ M[t]
            M[t + 1] = m / m[2, 2]
            seg[t + 1] = seg[t]
        else:
            seg[t + 1] = seg[t] + 1
    Mi = np.linalg.inv(M)
    u = SIATKA
    T = int(round(okno_s * fps))
    przes = [d for d in range(-T, T + 1, krok) if d != 0]
    zla = np.zeros(NF, bool)
    prog0 = prog_px
    for runda in range(rundy):                         # klatki uznane za zle nie glosuja w kolejnej rundzie
        dev, glosy = _glosuj(M, Mi, H0n, H0i, cov, cov & ~zla, seg, przes, u, NF, W, blok)
        ok = np.isfinite(dev) & (glosy >= min_glosow)
        prog_px = prog0
        if ok.sum() > 20:                              # prog wzgledny: naturalny, plynny blad kalibracji to nie awaria
            dd = dev[ok & ~zla] if (ok & ~zla).sum() > 20 else dev[ok]
            med = np.median(dd)
            prog_px = max(prog0, med + 4 * 1.4826 * np.median(np.abs(dd - med)))
        nowe = ok & (dev > prog_px)
        if (nowe == zla).all():
            break
        zla = nowe
    return zla, dev, glosy, prog_px


def _glosuj(M, Mi, H0n, H0i, cov, glosuje, seg, przes, u, NF, W, blok):
    dev = np.full(NF, np.nan)
    glosy = np.zeros(NF, int)
    for a in range(0, NF, blok):
        t = np.arange(a, min(NF, a + blok))
        X = np.full((len(t), len(przes), 9, 2), np.nan)
        for k, d in enumerate(przes):
            s_ = t + d
            ok = (s_ >= 0) & (s_ < NF)
            s_ = np.clip(s_, 0, NF - 1)
            ok &= cov[t] & glosuje[s_] & (seg[s_] == seg[t])
            if not ok.any():
                continue
            tt, ss = t[ok], s_[ok]
            P = M[tt] @ Mi[ss] @ H0n[ss] @ H0i[tt]                      # obraz t (wg klatki s) <- obraz t (wlasny)
            p = np.einsum("nij,kj->nki", P, u)
            X[ok, k] = p[..., :2] / p[..., 2:3]
        glosy[t] = np.isfinite(X[:, :, 0, 0]).sum(1)
        med = np.nanmedian(X, axis=1)
        dev[t] = np.median(np.linalg.norm(med - u[None, :, :2], axis=2), axis=1) * W / 2
    return dev, glosy


_WSP2 = {}


def _blok(zakres):
    """Kolejne okna w bloku klatek [ea, eb); klatki z zakladki okna trzymane przy wyniku poprzedniego okna."""
    ea, eb = zakres
    w = _WSP2
    okno, zak = w["okno"], w["zakladka"]
    A_loc = np.tile(np.eye(3), (eb - ea, 1, 1))
    Aprev = {}
    for s0 in range(ea, eb, okno):
        J = list(range(max(ea, s0 - zak), min(eb, s0 + okno)))
        A, _ = _okno(J, w["H0n"][J], w["kp"], w["Gn"], Aprev, w["sk"], w["sf"], w["sp"], w["sa"], w["wpr"][J],
                     ln=w["ln"], sl=w["sl"])
        for j, t in enumerate(J):
            if t >= s0:
                A_loc[t - ea] = A[j]
        Aprev = {t: A_loc[t - ea] for t in J[-zak:] if t >= s0}
    q = np.c_[A_loc[:, 0, 0] - 1, A_loc[:, 0, 1], A_loc[:, 0, 2], A_loc[:, 1, 0], A_loc[:, 1, 1] - 1, A_loc[:, 1, 2],
              A_loc[:, 2, 0] / A_loc[:, 2, 2], A_loc[:, 2, 1] / A_loc[:, 2, 2]]
    return ea, eb, q


def polacz(recs, Hs0, covered, G, W, H, fps=30.0, okno=600, zakladka=60, sig_kp=3.0, sig_ruch=0.7,
           sig_prior=60.0, max_nfev=30, okno_glosow_s=8.0, prog_glosow_px=20.0, procesy=None, zakladka_blokow=300,
           min_blok=3000, linie=None, sig_linia=1.0, glosowanie=None, postep=print):
    """Hs0 [NF,3,3] boisko -> obraz (px) z kalibracji startowej, G [NF,3,3] z ruch_obrazu.
    linie: opcjonalnie dict klatka -> (X boiska [k,2], normalna w obrazie [k,2], cel w obrazie [k,2] px) —
    pomiary bialych linii (linie_obraz.pomiary); kazdy daje odleglosc wzdluz normalnej (sig_linia px).
    glosowanie: wynik poprzedniego polacz (info) do ponownego uzycia — te same Hs0 i G.
    Zwraca Hs [NF,3,3] po polaczeniu i statystyki."""
    NF = len(Hs0)
    S = S_mat(W, H)
    Si = np.linalg.inv(S)
    sk, sf, sp, sa = (2.0 / W) * np.array([sig_kp, sig_ruch, sig_prior, 0.2])
    cov = np.asarray(covered, bool) & np.isfinite(Hs0).all(axis=(1, 2))
    H0n = np.einsum("ij,njk->nik", S, np.where(cov[:, None, None], Hs0, np.eye(3)))
    if glosowanie is not None:
        zla, dev, glosy, prog = (glosowanie[k] for k in ("zla", "odchylenie_px", "glosy", "prog_px"))
    else:
        zla, dev, glosy, prog = zgodnosc_czasowa(Hs0, G, cov, W, H, fps, okno_s=okno_glosow_s,
                                                 prog_px=prog_glosow_px)
    postep(f"[laczenie] glosowanie w czasie: {zla.sum()} klatek ({100 * zla.mean():.1f}%) niezgodnych z ruchem "
           f"obrazu i sasiednimi sekundami (prog {prog:.0f} px) — ich punkty z sieci pominiete")
    wpr_all = np.where(zla, 0.05, 1.0)
    kp = {}
    for r in recs:
        t = int(r["i"])
        c = r["corr"]
        if t < NF and cov[t] and not zla[t] and len(c) >= 4:
            X = np.c_[c[:, 2], c[:, 3], np.ones(len(c))]
            kp[t] = ((H0n[t] @ X.T).T, (S @ np.c_[c[:, :2], np.ones(len(c))].T).T[:, :2])
    Gn = {t: S @ G[t] @ Si for t in range(NF - 1) if cov[t] and cov[t + 1] and np.isfinite(G[t]).all()}
    ln = {}
    for t, (Xb, nrm, cel) in (linie or {}).items():
        if t < NF and cov[t] and len(Xb):
            Y = (H0n[t] @ np.c_[Xb, np.ones(len(Xb))].T).T
            ln[t] = (Y, np.asarray(nrm, float), (S @ np.c_[cel, np.ones(len(cel))].T).T[:, :2])
    sl = sig_linia * 2.0 / W
    # ciagle odcinki z kalibracja -> bloki (rownolegle, z zakladka laczona wagami trapezowymi)
    gr = np.flatnonzero(np.diff(np.r_[0, cov.astype(int), 0]))
    odcinki = list(zip(gr[::2], gr[1::2]))
    procesy = procesy or mp.cpu_count()
    B = max(min_blok, int(np.ceil(cov.sum() / max(1, 3 * procesy))))     # ~3 bloki na rdzen: widac postep
    bloki = []
    for a, b in odcinki:
        for s0 in range(a, b, B):
            bloki.append((a, b, s0, min(b, s0 + B), max(a, s0 - zakladka_blokow), min(b, s0 + B + zakladka_blokow)))
    _WSP2.update(H0n=H0n, kp=kp, Gn=Gn, wpr=wpr_all, sk=sk, sf=sf, sp=sp, sa=sa, okno=okno, zakladka=zakladka,
                 ln=ln, sl=sl)
    q_sum = np.zeros((NF, 8))
    w_sum = np.zeros(NF)
    t_ = time.time()
    gotowe = 0
    zad = [(ea, eb) for (_, _, _, _, ea, eb) in bloki]
    watki = jeden_watek()
    watki.__enter__()
    if procesy > 1 and len(zad) > 1:
        pula = mp.get_context("fork").Pool(min(procesy, len(zad)))
        asy = [pula.apply_async(_blok, (z,)) for z in zad]

        def wyniki_gen():                              # postep co minute, takze zanim skonczy sie pierwszy blok
            zostalo, ost = list(asy), time.time()
            while zostalo:
                gotowe_ = [r for r in zostalo if r.ready()]
                for r in gotowe_:
                    zostalo.remove(r)
                    yield r.get()
                if not gotowe_:
                    if time.time() - ost >= 60:
                        postep(f"[laczenie] licze... {len(zad) - len(zostalo)}/{len(zad)} blokow gotowych, "
                               f"{time.time() - t_:.0f} s")
                        ost = time.time()
                    time.sleep(1)
        wyniki = wyniki_gen()
    else:
        pula, wyniki = None, map(_blok, zad)
    for ea, eb, q in wyniki:
        a, b, s0, s1 = next((a, b, s0, s1) for (a, b, s0, s1, xa, xb) in bloki if (xa, xb) == (ea, eb))
        t = np.arange(ea, eb, dtype=float)
        w = np.ones(len(t))
        if s0 > a:
            w = np.minimum(w, (t - ea + 1) / (s0 - ea + 1))
        if s1 < b:
            w = np.minimum(w, (eb - t) / (eb - s1 + 1))
        q_sum[ea:eb] += w[:, None] * q
        w_sum[ea:eb] += w
        gotowe += 1
        postep(f"[laczenie] blok {gotowe}/{len(zad)} gotowy, {time.time() - t_:.0f} s")
    if pula is not None:
        pula.close()
        pula.join()
    watki.__exit__(None, None, None)
    q_all = q_sum / np.maximum(w_sum, 1e-12)[:, None]
    A_all = _A(q_all)
    Hs = np.full((NF, 3, 3), np.nan)
    Hs[cov] = np.einsum("ij,njk,kl,nlm->nim", Si, A_all[cov], S, Hs0[cov])
    return Hs, dict(zla=zla, odchylenie_px=dev, glosy=glosy, prog_px=prog)


def blad_punktow(recs, Hs, covered):
    """Mediana bledu [px] punktow z sieci wzgledem kalibracji, per klatka (NaN bez punktow)."""
    e = np.full(len(Hs), np.nan)
    for r in recs:
        t = int(r["i"])
        c = r["corr"]
        if t < len(Hs) and covered[t] and len(c) >= 4 and np.isfinite(Hs[t]).all():
            p = Hs[t] @ np.c_[c[:, 2], c[:, 3], np.ones(len(c))].T
            e[t] = np.median(np.linalg.norm((p[:2] / p[2]).T - c[:, :2], axis=1))
    return e
