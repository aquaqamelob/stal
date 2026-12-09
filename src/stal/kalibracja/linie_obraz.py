"""
linie_obraz.py — pomiar bialych linii i punktow boiska w obrazie, do dociagniecia kalibracji (v4, eksperyment).

Dla klatki i biezacej homografii H (boisko -> obraz):
  * linie: punkty szablonu co `krok_m` rzutowane do obrazu; w kazdym profil jasnosci wzdluz normalnej do linii
    (+-R px, co 0.5 px). Biala linia = waski, wyrazny szczyt jasnosci ponad tlo profilu (mediana). Pomiar =
    przesuniecie szczytu wzdluz normalnej (dokladnosc podpikselowa z paraboli). Linia ustala tylko polozenie
    W POPRZEK siebie — wzdluz linii nic nie mowi; to uzupelniaja inne linie, punkty i ruch obrazu.
  * punkty (srodek boiska, 2 rzuty karne): mala jasna plamka w promieniu R px od miejsca z kalibracji;
    pomiar = srodek plamki; w laczeniu dwa pomiary (w poziomie i w pionie).
Odrzucane: punkty poza kadrem, w nakladkach (tablica, logo), w ramkach zawodnikow (tory MOT), szczyty slabe,
szerokie (koszulka, banner), niejednoznaczne (drugi szczyt prawie tak samo jasny).
Wynik dla klatki: (X boiska [k,2], normalna w obrazie [k,2], cel w obrazie [k,2] px) — wejscie `linie` w
ruch.polacz (odleglosc wzdluz normalnej, sig_linia px).
"""

import multiprocessing as mp
import time

import cv2
import numpy as np

from stal.wspolne.boisko import linie_boiska

PUNKTY_BOISKA = np.array([[0.0, 0.0], [-41.5, 0.0], [41.5, 0.0]])     # srodek, rzuty karne (11 m od linii)


def probki_linii(krok_m=0.75):
    X, T = [], []
    for a, b in linie_boiska(gestosc=1.0):
        L = np.linalg.norm(b - a)
        n = max(1, int(round(L / krok_m)))
        t = (np.arange(n) + 0.5) / n
        X.append(a + t[:, None] * (b - a))
        T.append(np.tile((b - a) / L, (n, 1)))
    return np.concatenate(X), np.concatenate(T)


def _rzut(Hm, X):
    P = Hm @ np.c_[X, np.ones(len(X))].T
    return (P[:2] / P[2]).T, P[2]


def maska_nakladek(W, H, maska_gora=0.09, maska_logo=(0.22, 0.12)):
    m = np.ones((H, W), bool)
    m[: int(maska_gora * H)] = False
    m[int((1 - maska_logo[1]) * H):, : int(maska_logo[0] * W)] = False
    return m


def pomiar_klatki(gray, Hm, X, T, maska, ramki=None, R=12.0, min_kontrast=18.0, max_szer=12.0, krok=0.5,
                  max_pkt=200, rng=None, dys=None):
    """gray: klatka w skali szarosci (float32, pelna rozdzielczosc). Hm w obrazie wyprostowanym, gdy dys.
    Zwraca (X [k,2], n [k,2], q [k,2]) — n i q w obrazie wyprostowanym (tam linie sa proste)."""
    Hh, Ww = gray.shape
    zn = (lambda a: a) if dys is None or dys.zero else dys.znieksztalc
    wp = (lambda a: a) if dys is None or dys.zero else dys.wyprostuj
    pu, z = _rzut(Hm, X)
    pu2, _ = _rzut(Hm, X + 0.5 * T)
    nu = np.c_[-(pu2 - pu)[:, 1], (pu2 - pu)[:, 0]]
    nu /= np.maximum(np.linalg.norm(nu, axis=1, keepdims=True), 1e-12)
    p, p2 = zn(pu), zn(pu2)                            # do probkowania: klatka (ze znieksztalceniem)
    t = p2 - p
    dl = np.linalg.norm(t, axis=1)
    ok = (z > 0) & (dl > 1e-6) & np.isfinite(p).all(1)
    if dys is not None and not dys.zero:
        ok &= dys.w_zakresie(np.nan_to_num(pu, nan=1e9))
    ok &= (p[:, 0] > R + 2) & (p[:, 0] < Ww - R - 2) & (p[:, 1] > R + 2) & (p[:, 1] < Hh - R - 2)
    if ok.any():
        pi = np.round(p[ok]).astype(int)
        ok[np.flatnonzero(ok)] = maska[pi[:, 1], pi[:, 0]]
    if ramki is not None and len(ramki) and ok.any():
        x0, y0, x1, y1 = (ramki[:, 0] - 4, ramki[:, 1] - 4, ramki[:, 0] + ramki[:, 2] + 4, ramki[:, 1] + ramki[:, 3] + 4)
        k = np.flatnonzero(ok)
        wn = ((p[k, 0, None] >= x0) & (p[k, 0, None] <= x1) & (p[k, 1, None] >= y0) & (p[k, 1, None] <= y1)).any(1)
        ok[k[wn]] = False
    k = np.flatnonzero(ok)
    if len(k) > 3 * max_pkt:                           # wstepne przerzedzenie (rownomierne)
        k = k[np.linspace(0, len(k) - 1, 3 * max_pkt).astype(int)]
    wynX, wynN, wynQ = [np.zeros((0, 2))] * 3
    if len(k):
        n = np.c_[-t[k, 1], t[k, 0]] / dl[k, None]
        s = np.arange(-R, R + krok / 2, krok)
        C = p[k, None, :] + s[None, :, None] * n[:, None, :]
        prof = cv2.remap(gray, C[..., 0].astype(np.float32), C[..., 1].astype(np.float32), cv2.INTER_LINEAR)
        w = prof - np.median(prof, axis=1, keepdims=True)
        i = np.argmax(w, axis=1)
        c = w[np.arange(len(k)), i]
        pol = w >= (c[:, None] / 2)                    # szerokosc szczytu (ciagla czesc ponad polowe)
        idx = np.arange(len(s))[None, :]
        lewo = np.where(~pol & (idx < i[:, None]), idx, -1).max(1)
        prawo = np.where(~pol & (idx > i[:, None]), idx, len(s)).min(1)
        szer = (prawo - lewo - 1) * krok
        daleko = np.abs(s[None, :] - s[i][:, None]) > max(4.0, max_szer / 2)
        drugi = np.where(daleko, w, -np.inf).max(1)
        dobry = (c > min_kontrast) & (szer <= max_szer) & (drugi < 0.6 * c) & (i > 0) & (i < len(s) - 1)
        if dobry.any():
            j = np.flatnonzero(dobry)
            ii = i[j]
            a, b, cc = w[j, ii - 1], w[j, ii], w[j, ii + 1]
            mian = a - 2 * b + cc
            dsub = np.where(np.abs(mian) > 1e-6, 0.5 * (a - cc) / mian, 0.0).clip(-0.5, 0.5)
            off = s[ii] + dsub * krok
            sel = k[j]
            if len(sel) > max_pkt:
                g = (rng or np.random.default_rng(0)).choice(len(sel), max_pkt, replace=False)
                sel, off, j = sel[g], off[g], j[g]
            wynX = X[sel]
            wynN = nu[sel]
            wynQ = wp(p[sel] + off[:, None] * n[j])
    # punkty boiska: srodek i rzuty karne
    pp, zz = _rzut(Hm, PUNKTY_BOISKA)
    if dys is not None and not dys.zero:
        zz = np.where(dys.w_zakresie(np.nan_to_num(pp, nan=1e9)), zz, -1.0)
    pp = zn(pp)
    PX, PN, PQ = [], [], []
    for (u, v), zi, Xp in zip(pp, zz, PUNKTY_BOISKA):
        r = int(R)
        if zi <= 0 or not (r + 2 < u < Ww - r - 2 and r + 2 < v < Hh - r - 2) or not maska[int(v), int(u)]:
            continue
        if ramki is not None and len(ramki) and (((u >= ramki[:, 0] - 4) & (u <= ramki[:, 0] + ramki[:, 2] + 4) &
                                                   (v >= ramki[:, 1] - 4) & (v <= ramki[:, 1] + ramki[:, 3] + 4)).any()):
            continue
        u0, v0 = int(round(u)), int(round(v))
        okno = gray[v0 - r:v0 + r + 1, u0 - r:u0 + r + 1]
        d = okno - np.median(okno)
        m = d > max(min_kontrast, 0.5 * d.max())
        nl, lab, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
        if nl != 2 or d.max() < min_kontrast:          # dokladnie jedna plamka
            continue
        if st[1, cv2.CC_STAT_AREA] > 0.6 * max_szer ** 2 or max(st[1, 2], st[1, 3]) > max_szer:
            continue
        wgt = np.where(lab == 1, d, 0)
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        cu, cv_ = (wgt * xx).sum() / wgt.sum() + u0, (wgt * yy).sum() / wgt.sum() + v0
        cq = wp(np.array([[cu, cv_]]))[0]
        PX += [Xp, Xp]
        PN += [[1.0, 0.0], [0.0, 1.0]]
        PQ += [cq, cq]
    if PX:
        wynX = np.r_[wynX, np.array(PX)]
        wynN = np.r_[wynN, np.array(PN)]
        wynQ = np.r_[wynQ, np.array(PQ)]
    return wynX, wynN, wynQ


_WSP = {}


def _praca(zad):
    a, b = zad
    from stal.wspolne.wideo import Wideo
    w = _WSP
    rng = np.random.default_rng(a)
    wid = Wideo(w["film"])
    out = {}
    wybrane = w.get("wybrane")
    for f, img in wid.klatki(w["F0"] + a, w["F0"] + b, w["krok"] if wybrane is None else 1):
        t = f - w["F0"]
        if not w["ok"][t] or (wybrane is not None and t not in wybrane):
            continue
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        out[t] = pomiar_klatki(g, w["Hs"][t], w["X"], w["T"], w["maska"], w["ramki"].get(f), R=w["R"],
                               min_kontrast=w["min_kontrast"], max_pkt=w["max_pkt"], rng=rng, dys=w["dys"])
    wid.zamknij()
    return out


def ramki_z_torow(sciezka, F0, F1):
    """tory.txt (MOT: frame,id,x,y,w,h,conf; klatki filmu od 0) -> dict klatka -> ramki [n,4]."""
    from stal.mot.mcbyte import wczytaj_mot
    M = wczytaj_mot(sciezka)
    M = M[(M[:, 0] >= F0) & (M[:, 0] < F1)]
    out = {}
    if len(M):
        f = M[:, 0].astype(int)
        o = np.argsort(f, kind="stable")
        f, M = f[o], M[o]
        gr = np.flatnonzero(np.diff(np.r_[-1, f, f[-1] + 1]))
        for a, b in zip(gr[:-1], gr[1:]):
            out[int(f[a])] = M[a:b, 2:6]
    return out


def pomiary_linii(film, F0, NF, Hs, covered, W, H, krok_klatek=3, R=12.0, min_kontrast=18.0, max_pkt=200,
                  ramki=None, procesy=None, kawalek=3000, maska_gora=0.09, maska_logo=(0.22, 0.12), dys=None,
                  klatki=None, postep=print):
    """Pomiary bialych linii co `krok_klatek` klatek (albo w `klatki`: lista indeksow od F0), rownolegle na
    rdzeniach. Hs i wynik w obrazie wyprostowanym, gdy dys. Zwraca dict t -> (X, n, q)."""
    from stal.kalibracja.ruch import jeden_watek
    X, T = probki_linii()
    _WSP.update(film=str(film), F0=F0, Hs=Hs, ok=np.asarray(covered, bool) & np.isfinite(Hs).all(axis=(1, 2)), X=X,
                T=T, maska=maska_nakladek(W, H, maska_gora, maska_logo), ramki=ramki or {}, R=R,
                min_kontrast=min_kontrast, max_pkt=max_pkt, krok=krok_klatek, dys=dys,
                wybrane=None if klatki is None else set(int(k) for k in klatki))
    if klatki is None:
        zad = [(a, min(NF, a + kawalek)) for a in range(0, NF, kawalek)]
    else:                                              # rozrzucone klatki: kazde zadanie = kilka kolejnych
        kl = np.sort(np.asarray(klatki, int))
        zad = [(int(c[0]), int(c[-1]) + 1) for c in np.array_split(kl, max(1, min(len(kl), 4 * (procesy or mp.cpu_count()))))
               if len(c)]
    procesy = procesy or mp.cpu_count()
    wynik = {}
    t_ = time.time()
    gotowe = 0
    with jeden_watek(), mp.get_context("fork").Pool(min(procesy, len(zad))) as pula:
        for out in pula.imap_unordered(_praca, zad):
            wynik.update(out)
            gotowe += 1
            if gotowe % max(1, len(zad) // 10) == 0 or gotowe == len(zad):
                postep(f"[linie] {gotowe}/{len(zad)} kawalkow, {time.time() - t_:.0f} s")
    n = np.array([len(v[0]) for v in wynik.values()]) if wynik else np.zeros(1)
    postep(f"[linie] klatek z pomiarem: {len(wynik)}, pomiarow na klatke: mediana {np.median(n):.0f}, "
           f"R {R:g} px, {time.time() - t_:.0f} s")
    return wynik


def odleglosc_od_linii(pomiary, Hs):
    """Mediana |odleglosci wzdluz normalnej| [px] miedzy rzutem szablonu (Hs) a zmierzona linia, per klatka."""
    e = {}
    for t, (X, n, q) in pomiary.items():
        if len(X) and np.isfinite(Hs[t]).all():
            p, _ = _rzut(Hs[t], X)
            e[t] = float(np.median(np.abs(np.sum(n * (p - q), 1))))
    return e


def szacuj_dystorsje(film, F0, NF, Hs, covered, recs, W, H, n_klatek=300, ramki=None, procesy=None, k1_max=0.3,
                     rundy_R=(25.0, 10.0, 6.0, 6.0, 6.0), kamera=None, postep=print):
    """Dystorsja obiektywu k1 (jedna na film) z bialych linii i punktow sieci na `n_klatek` klatkach.
    Wspolne dopasowanie: na kazda klatke korekta homografii (8 liczb) + jedno k1, tak zeby linie szablonu po
    znieksztalceniu lezaly na zmierzonych liniach. Linie sa proste tylko w obrazie bez dystorsji — to je odroznia
    od zwyklej zmiany perspektywy. Rundy: pomiar (R 25 px, potem mniej przy nowym k1) -> dopasowanie.
    kamera=(R [NF,3,3], f [NF], C [NF,3]) z kalibracji dynamicznej: na klatke tylko obrot + zoom (4 liczby), pozycja
    drona z krzywej — pelna homografia (8 liczb) czesciowo udaje dystorsje zmiana perspektywy i zanizalaby k1."""
    from scipy.optimize import least_squares
    from scipy.sparse import coo_matrix
    from stal.kalibracja.ruch import S_mat, _A
    from stal.wspolne.dystorsja import Dystorsja
    ok = np.asarray(covered, bool) & np.isfinite(Hs).all(axis=(1, 2))
    kl = np.flatnonzero(ok)
    sel = np.unique(kl[np.linspace(0, len(kl) - 1, min(n_klatek, len(kl))).astype(int)])
    S = S_mat(W, H)
    Si = np.linalg.inv(S)
    Xs, Ts = probki_linii()
    styczna = {tuple(np.round(x, 3)): t_ for x, t_ in zip(Xs, Ts)}
    kp_po = {int(r["i"]): r["corr"] for r in recs if int(r["i"]) in set(sel.tolist()) and len(r["corr"]) >= 4}
    Hcur = {int(t): Hs[t].copy() for t in sel}
    if kamera is not None:
        kam_R = {int(t): kamera[0][int(t)].copy() for t in sel}
        kam_f = {int(t): float(kamera[1][int(t)]) for t in sel}
        sel = np.array([t for t in sel if np.isfinite(kam_R[int(t)]).all() and np.isfinite(kam_f[int(t)])])
    k1 = 0.0
    info = {}
    for runda, R in enumerate(rundy_R, 1):
        dys = Dystorsja(k1, W, H)
        Htab = np.full((NF, 3, 3), np.nan)
        for t in sel:
            Htab[t] = Hcur[int(t)]
        pom = pomiary_linii(film, F0, NF, Htab, ok, W, H, R=R, klatki=sel, dys=dys, ramki=ramki, procesy=procesy,
                            postep=lambda s: None)
        ramy = [t for t in sel if int(t) in pom and len(pom[int(t)][0]) >= 20]
        if len(ramy) < 20:
            postep(f"[dystorsja] za malo klatek z liniami ({len(ramy)}) — bez dystorsji")
            return 0.0, dict(klatek=len(ramy))
        pos = {int(t): j for j, t in enumerate(ramy)}
        # obserwacje w klatce (ze znieksztalceniem): linie (X, T, q_d), punkty (X, os, q_d), punkty sieci (X, uv)
        fl, XL, TL, QL, fp, XP, NP, QP, fk, XK, UK = [], [], [], [], [], [], [], [], [], [], []
        for t in ramy:
            X, n, q = pom[int(t)]
            qd = dys.znieksztalc(q)
            T = np.array([styczna.get(tuple(np.round(x, 3)), (np.nan, np.nan)) for x in X])
            lin = np.isfinite(T).all(1)
            fl.append(np.full(lin.sum(), pos[int(t)])); XL.append(X[lin]); TL.append(T[lin]); QL.append(qd[lin])
            fp.append(np.full((~lin).sum(), pos[int(t)])); XP.append(X[~lin]); NP.append(n[~lin]); QP.append(qd[~lin])
            if int(t) in kp_po:
                c = kp_po[int(t)]
                fk.append(np.full(len(c), pos[int(t)])); XK.append(c[:, 2:4]); UK.append(c[:, :2])
        cat = lambda a, k: np.concatenate(a) if a else np.zeros((0, k))  # noqa: E731
        fl, XL, TL, QL = np.concatenate(fl).astype(int), cat(XL, 2), cat(TL, 2), cat(QL, 2)
        fp, XP, NP, QP = (np.concatenate(fp).astype(int) if fp else np.zeros(0, int)), cat(XP, 2), cat(NP, 2), cat(QP, 2)
        fk, XK, UK = (np.concatenate(fk).astype(int) if fk else np.zeros(0, int)), cat(XK, 2), cat(UK, 2)
        H0 = np.array([S @ Hcur[int(t)] for t in ramy])
        nJ = len(ramy)
        npar = 4 if kamera is not None else 8
        if kamera is not None:
            from scipy.spatial.transform import Rotation as Rot
            from stal.kalibracja.ptz import P_mat
            Rk = np.array([kam_R[int(t)] for t in ramy])
            fk_ = np.array([kam_f[int(t)] for t in ramy])
            Ck = np.array([kamera[2][int(t)] for t in ramy])
            PPk = np.array([W / 2, H / 2])

        def homografie(qq):
            if kamera is None:
                return np.einsum("ij,njk,nkl->nil", Si, _A(qq.reshape(nJ, 8)), H0)
            dR = Rot.from_rotvec(qq.reshape(nJ, 4)[:, :3]).as_matrix()
            ff = fk_ * np.exp(qq.reshape(nJ, 4)[:, 3])
            return np.array([P_mat(dR[j] @ Rk[j], ff[j], Ck[j], PPk)[:, [0, 1, 3]] for j in range(nJ)])

        def proj(Hn, f, X):
            P = np.einsum("nij,nj->ni", Hn[f], np.c_[X, np.ones(len(X))])
            return P[:, :2] / P[:, 2:3]

        def res(q):
            Hn = homografie(q[:-1])                                                     # boisko -> obraz wyprost.
            d = Dystorsja(q[-1], W, H)
            pu = proj(Hn, fl, XL)
            tu = proj(Hn, fl, XL + 0.5 * TL) - pu
            nu = np.c_[-tu[:, 1], tu[:, 0]] / np.maximum(np.linalg.norm(tu, axis=1, keepdims=True), 1e-9)
            r1 = np.sum(nu * (pu - d.wyprostuj(QL)), 1) / 1.0
            r2 = np.sum(NP * (proj(Hn, fp, XP) - d.wyprostuj(QP)), 1) / 1.0 if len(fp) else np.zeros(0)
            r3 = ((proj(Hn, fk, XK) - d.wyprostuj(UK)) / 3.0).ravel() if len(fk) else np.zeros(0)
            return np.concatenate([r1, r2, r3])

        rows = np.concatenate([np.arange(len(fl)), len(fl) + np.arange(len(fp)), len(fl) + len(fp) + np.arange(2 * len(fk))])
        frm = np.concatenate([fl, fp, np.repeat(fk, 2)])
        nr = len(rows)
        rr = np.concatenate([np.repeat(rows, npar), rows])
        cc = np.concatenate([(npar * frm[:, None] + np.arange(npar)).ravel(), np.full(nr, npar * nJ)])
        Sp = coo_matrix((np.ones(len(rr), np.int8), (rr, cc)), shape=(nr, npar * nJ + 1)).tocsr()
        q0 = np.r_[np.zeros(npar * nJ), k1]
        lo = np.r_[np.full(npar * nJ, -np.inf), -k1_max]
        hi = np.r_[np.full(npar * nJ, np.inf), k1_max]
        e0 = np.median(np.abs(res(q0)[:len(fl)]))
        s = least_squares(res, q0, jac_sparsity=Sp, loss="soft_l1", f_scale=2.0, bounds=(lo, hi), x_scale="jac",
                          max_nfev=60)
        e1 = np.median(np.abs(s.fun[:len(fl)]))
        k1 = float(s.x[-1])
        Hn = homografie(s.x[:-1])
        for j, t in enumerate(ramy):
            Hcur[int(t)] = Hn[j]
        if kamera is not None:                         # kolejna runda startuje z poprawionego obrotu i zooma
            dR = Rot.from_rotvec(s.x[:-1].reshape(nJ, 4)[:, :3]).as_matrix()
            for j, t in enumerate(ramy):
                kam_R[int(t)] = dR[j] @ Rk[j]
                kam_f[int(t)] = fk_[j] * np.exp(s.x[:-1].reshape(nJ, 4)[j, 3])
        info = dict(k1=k1, klatek=nJ, pomiarow=len(fl), blad_linii_przed_px=round(float(e0), 2),
                    blad_linii_po_px=round(float(e1), 2), runda=runda)
        postep(f"[dystorsja] runda {runda}: k1 = {k1:+.4f} (przy brzegu kadru ~{abs(k1) * W / 2:.0f} px), "
               f"{nJ} klatek, {len(fl)} pomiarow linii, odleglosc od linii {e0:.2f} -> {e1:.2f} px")
    return k1, info
