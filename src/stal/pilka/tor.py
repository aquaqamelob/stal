"""
tor.py — z kandydatow detektora wybiera JEDNA pilke na klatke (offline, caly film naraz, CPU, sekundy).

Kroki:
  1. kandydaci   conf >= conf_min, max top_k na klatke; FILTR ROZMIARU z homografii: srednica ramki
                 vs oczekiwana srednica 0.22 m w tym miejscu kadru (r_lo..r_hi) — odrzuca glowy, buty,
                 koszulki, szum; "poza boiskiem (+margines)" = tylko kara wagi (pilka w powietrzu!).
  2. tracklety   laczenie klatka-po-klatce (algorytm wegierski). Bramka: odleglosc NA MURAWIE [m] vs
                 v_max * dt (ruch kamery nie przeszkadza) ALBO odleglosc w pikselach po kompensacji
                 ruchu kamery (H_t . H_s^-1) vs v_max_px * dt (dla pilki w powietrzu i klatek bez H).
  3. czarna lista nieruchome tracklety (stoja < staly_m przez >= staly_s), ktore w tym samym czasie
                 wspolistnieja z ruchoma "pilka" gdzie indziej -> to przyklejona do boiska falszywka
                 (punkt karny, logo, pacholek, zapasowa pilka). Ich miejsce [m] trafia na czarna liste
                 i jest wycinane z kandydatow; tracklety buduja sie od nowa. Prawdziwa pilka stojaca przy
                 rzucie roznym nie trafia na liste, bo wtedy nic innego sie nie rusza.
  4. wybor       jedna sciezka przez caly film (programowanie dynamiczne po trackletach): suma
                 conf*waga, nieruchome * kara_staly, przeskok niemozliwy fizycznie = -kara_skok (a nie
                 zakaz — jeden zly kadr kalibracji nie rozcina toru na pol), luka > dluga_luka_s = bez kary.
  5. interpolacja luki <= interp_max_s: liniowo NA MURAWIE i rzut przez H klatki (ruch kamery w trakcie
                 luki jest uwzgledniony); bez H — liniowo w pikselach.

Wynik: tor_pilki.csv (frame, cx, cy, x1, y1, x2, y2, w, h, conf, zrodlo=det|interp, x_m, y_m, tracklet).
x_m, y_m = rzut na murawe — dla pilki w powietrzu NIE jest jej pozycja nad boiskiem.
"""

import heapq
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from ..wspolne.homografia import na_boisku


@dataclass
class Param:
    conf_min: float = 0.15       # kandydaci ponizej odpadaja
    top_k: int = 5               # max kandydatow na klatke
    d_pilki: float = 0.22        # srednica pilki [m]
    r_lo: float = 0.4            # min (rozmiar ramki / oczekiwana srednica)
    r_hi: float = 4.0            # max — pilka w powietrzu jest blizej kamery niz jej rzut, wiec wieksza
    margines_m: float = 3.0      # "na boisku" z tym marginesem
    kara_poza: float = 0.5       # waga kandydata poza boiskiem
    v_max: float = 45.0          # [m/s] na murawie (rzut pilki w powietrzu bywa szybszy niz sama pilka)
    v_max_px: float = 80.0       # [px/klatke] po kompensacji ruchu kamery
    luka: int = 5                # max luka [klatki] wewnatrz trackletu
    min_dl: int = 3              # krotsze tracklety tylko gdy max conf >= conf_pewna
    conf_pewna: float = 0.5
    staly_s: float = 2.0         # nieruchomy: stoi co najmniej tyle sekund...
    staly_m: float = 0.6         # ...w promieniu tylu metrow (90 percentyl)
    kara_staly: float = 0.3      # mnoznik wyniku nieruchomego trackletu
    czarna_s: float = 5.0        # miejsce na czarna liste: lacznie >= tyle s nieruchomo...
    czarna_wspol: float = 0.5    # ...i przez >= tyle tego czasu gdzie indziej rusza sie inna "pilka"
    czarna_r: float = 1.0        # promien wycinania [m]
    ruch_min_s: float = 0.5      # ruchomy tracklet liczy sie do wspolistnienia, gdy trwa >= tyle s
    dluga_luka_s: float = 3.0    # po takiej przerwie pilka moze byc gdziekolwiek (bez kary)
    kara_skok: float = 3.0       # kara za fizycznie niemozliwy przeskok miedzy trackletami
    interp_max_s: float = 0.6    # interpolujemy luki do tylu sekund


# ============================================================
# 1. Kandydaci
# ============================================================
def kandydaci(det, hom, P):
    st = dict(surowych=int(len(det)))
    d = det[det[:, 5] >= P.conf_min]
    d = d[np.lexsort((-d[:, 5], d[:, 0]))]
    if len(d):
        f = d[:, 0].astype(int)
        start = np.maximum.accumulate(np.where(np.r_[True, f[1:] != f[:-1]], np.arange(len(f)), 0))
        d = d[(np.arange(len(f)) - start) < P.top_k]
    st["po_conf_i_top_k"] = int(len(d))
    D = pd.DataFrame(d, columns=["f", "x1", "y1", "x2", "y2", "conf"])
    D["f"] = D["f"].astype(int)
    D["cx"], D["cy"] = (D.x1 + D.x2) / 2, (D.y1 + D.y2) / 2
    D["by"] = D.y2                                           # dolny srodek = punkt styku z murawa
    D["w"], D["h"] = D.x2 - D.x1, D.y2 - D.y1
    D["rozm"] = np.minimum(D.w, D.h)                         # min: rozmycie ruchu wydluza ramke
    if hom is not None and len(D):
        uv = D[["cx", "by"]].values
        XY = hom.img2pitch(D.f.values, uv)
        D["X"], D["Y"] = XY[:, 0], XY[:, 1]
        D["oczek"] = hom.srednica_px(D.f.values, uv, P.d_pilki)
    else:
        D["X"] = D["Y"] = D["oczek"] = np.nan
    D["ratio"] = D.rozm / D.oczek
    ma = np.isfinite(D.X.values)
    D["poza"] = ma & ~na_boisku(np.nan_to_num(D[["X", "Y"]].values, nan=0.0), P.margines_m)
    zly = ma & np.isfinite(D.ratio.values) & ((D.ratio.values < P.r_lo) | (D.ratio.values > P.r_hi))
    st["odrzucone_rozmiar"] = int(zly.sum())
    st["z_homografia"] = int(ma.sum())
    st["poza_boiskiem_kara"] = int((D.poza.values & ~zly).sum())
    st["ratio_kwantyle_przed_filtrem"] = (np.nanpercentile(D.ratio, [5, 25, 50, 75, 95]).round(2).tolist()
                                          if np.isfinite(D.ratio).any() else None)
    D = D[~zly].reset_index(drop=True)
    D["waga"] = np.where(D.poza, P.kara_poza, 1.0)
    st["kandydatow"] = int(len(D))
    return D, st


# ============================================================
# 2. Tracklety
# ============================================================
def _komp(hom, f, X, Y, cx, by):
    """Ostatnia pozycja obrazu przeniesiona do klatki f (przez murawe), gdy sie da; inaczej surowa."""
    out = np.c_[cx, by].astype(float)
    if hom is not None:
        ok = np.isfinite(X)
        if ok.any():
            p = hom.pitch2img(np.full(ok.sum(), f), np.c_[X[ok], Y[ok]])
            good = np.isfinite(p).all(1)
            idx = np.flatnonzero(ok)[good]
            out[idx] = p[good]
    return out


def tracklety(D, hom, fps, P):
    F, CX, BY = D.f.values, D.cx.values, D.by.values
    X, Y = D.X.values, D.Y.values
    gotowe, akt = [], []      # akt: dict(rows, f, X, Y, cx, by, vX, vY)
    uf, start = np.unique(F, return_index=True)
    konce = np.r_[start[1:], len(F)]
    for f, s, e in zip(uf, start, konce):
        rows = np.arange(s, e)
        zostaja = []
        for t in akt:
            (zostaja if f - t["f"] <= P.luka else gotowe).append(t)
        akt = zostaja
        uzyte = set()
        if akt:
            tf = np.array([t["f"] for t in akt], float)
            tX, tY = np.array([t["X"] for t in akt]), np.array([t["Y"] for t in akt])
            vX, vY = np.array([t["vX"] for t in akt]), np.array([t["vY"] for t in akt])
            tcx, tby = np.array([t["cx"] for t in akt]), np.array([t["by"] for t in akt])
            dt = f - tf
            gm = P.v_max * dt / fps + 1.0
            pX = np.where(np.isfinite(vX), tX + vX * dt, tX)
            pY = np.where(np.isfinite(vY), tY + vY * dt, tY)
            with np.errstate(invalid="ignore"):
                d_last = np.hypot(X[rows][None] - tX[:, None], Y[rows][None] - tY[:, None])
                d_pred = np.hypot(X[rows][None] - pX[:, None], Y[rows][None] - pY[:, None])
                c1 = np.fmin(d_last, d_pred) / gm[:, None]
            komp = _komp(hom, f, tX, tY, tcx, tby)
            gp = P.v_max_px * dt + 10.0
            c2 = np.hypot(CX[rows][None] - komp[:, 0:1], BY[rows][None] - komp[:, 1:2]) / gp[:, None]
            c = np.fmin(c1, c2)
            C = np.where(c <= 1.0, c, 1e6)
            ri, ci = linear_sum_assignment(C)
            for a, j in zip(ri, ci):
                if C[a, j] <= 1.0:
                    t, r = akt[a], rows[j]
                    ddt = f - t["f"]
                    if np.isfinite(X[r]) and np.isfinite(t["X"]):
                        nvX, nvY = (X[r] - t["X"]) / ddt, (Y[r] - t["Y"]) / ddt
                        t["vX"] = nvX if not np.isfinite(t["vX"]) else 0.5 * t["vX"] + 0.5 * nvX
                        t["vY"] = nvY if not np.isfinite(t["vY"]) else 0.5 * t["vY"] + 0.5 * nvY
                    else:
                        t["vX"] = t["vY"] = np.nan
                    t.update(f=f, X=X[r], Y=Y[r], cx=CX[r], by=BY[r])
                    t["rows"].append(r)
                    uzyte.add(j)
        for j, r in enumerate(rows):
            if j not in uzyte:
                akt.append(dict(rows=[r], f=f, X=X[r], Y=Y[r], cx=CX[r], by=BY[r], vX=np.nan, vY=np.nan))
    gotowe += akt
    return [np.array(t["rows"]) for t in gotowe]


def opisz(D, tr, fps, P):
    """Tabela trackletow: start, koniec, n, wynik, nieruchomy, polozenie."""
    wiersze = []
    for i, r in enumerate(tr):
        XY = D[["X", "Y"]].values[r]
        ok = np.isfinite(XY).all(1)
        s, e = int(D.f.values[r[0]]), int(D.f.values[r[-1]])
        staly, mX, mY = False, np.nan, np.nan
        if ok.sum() >= 2:
            mX, mY = np.median(XY[ok], 0)
            rozrzut = np.percentile(np.hypot(XY[ok, 0] - mX, XY[ok, 1] - mY), 90)
            staly = bool((e - s) / fps >= P.staly_s and ok.mean() >= 0.8 and rozrzut < P.staly_m)
        conf = D.conf.values[r]
        wynik = float((conf * D.waga.values[r]).sum()) * (P.kara_staly if staly else 1.0)
        wiersze.append(dict(id=i, start=s, koniec=e, n=len(r), conf_sr=float(conf.mean()),
                            conf_max=float(conf.max()), wynik=wynik, staly=staly, X=mX, Y=mY))
    return pd.DataFrame(wiersze, columns=["id", "start", "koniec", "n", "conf_sr", "conf_max", "wynik",
                                          "staly", "X", "Y"])


# ============================================================
# 3. Czarna lista nieruchomych falszywek
# ============================================================
def czarna_lista(T, n_klatek, fps, P):
    ruch = np.zeros(n_klatek + 1, bool)
    for t in T[(~T.staly) & ((T.koniec - T.start) / fps >= P.ruch_min_s) & (T.n >= P.min_dl)].itertuples():
        ruch[t.start:t.koniec + 1] = True
    klastry = []          # [sumaX*dl, sumaY*dl, dl, lista_klatek, ile]
    for t in T[T.staly].sort_values("n", ascending=False).itertuples():
        dl = (t.koniec - t.start) / fps
        for k in klastry:
            if np.hypot(k[0] / k[2] - t.X, k[1] / k[2] - t.Y) <= P.czarna_r:
                k[0] += t.X * dl
                k[1] += t.Y * dl
                k[2] += dl
                k[3].append((t.start, t.koniec))
                k[4] += 1
                break
        else:
            klastry.append([t.X * dl, t.Y * dl, dl, [(t.start, t.koniec)], 1])
    lista = []
    for sx, sy, dl, zakresy, ile in klastry:
        kl = np.concatenate([np.arange(a, b + 1) for a, b in zakresy])
        wspol = float(ruch[np.clip(kl, 0, n_klatek)].mean())
        if dl >= P.czarna_s and wspol >= P.czarna_wspol:
            lista.append(dict(X=round(sx / dl, 2), Y=round(sy / dl, 2), sekund=round(dl, 1),
                              wspolistnienie=round(wspol, 2), razy=ile))
    return lista


def wytnij(D, lista, P):
    if not lista or not len(D):
        return D, 0
    zle = np.zeros(len(D), bool)
    for c in lista:
        with np.errstate(invalid="ignore"):
            zle |= np.hypot(D.X.values - c["X"], D.Y.values - c["Y"]) <= P.czarna_r
    return D[~zle].reset_index(drop=True), int(zle.sum())


# ============================================================
# 4. Wybor sciezki
# ============================================================
def _wykonalne(D, hom, fps, P, rj, ri, gap):
    """Czy pilka mogla przejsc z konca trackletu j (wiersz rj) do poczatku i (wiersz ri) w gap klatek."""
    Xj, Yj, Xi, Yi = D.X.values[rj], D.Y.values[rj], D.X.values[ri], D.Y.values[ri]
    if np.isfinite([Xj, Yj, Xi, Yi]).all() and np.hypot(Xi - Xj, Yi - Yj) <= P.v_max * gap / fps + 2.0:
        return True
    p = np.array([[D.cx.values[rj], D.by.values[rj]]], float)
    if hom is not None:
        q = hom.przenies([int(D.f.values[rj])], [int(D.f.values[ri])], p)
        if np.isfinite(q).all():
            p = q
    return bool(np.hypot(D.cx.values[ri] - p[0, 0], D.by.values[ri] - p[0, 1]) <= P.v_max_px * gap + 20.0)


def wybierz(D, tr, T, hom, fps, P):
    ok = (T.n >= P.min_dl) | (T.conf_max >= P.conf_pewna)
    kand = T[ok].sort_values(["start", "koniec"])
    ids = kand.id.values
    if not len(ids):
        return []
    S, E, W = kand.start.values, kand.koniec.values, kand.wynik.values
    L = int(round(P.dluga_luka_s * fps))
    best, prev = np.zeros(len(ids)), np.full(len(ids), -1)
    sterta, okno = [], []                         # (koniec, k) przetworzonych; okno = konczace sie niedawno
    run_val, run_k = 0.0, -1                      # max best wsrod konczacych sie > L klatek temu
    for k in range(len(ids)):
        s = S[k]
        while sterta and sterta[0][0] < s - L:
            _, j = heapq.heappop(sterta)
            if best[j] > run_val:
                run_val, run_k = best[j], j
        okno = [j for j in okno if E[j] >= s - L]
        cand_v, cand_k = run_val, run_k
        for j in okno:
            if E[j] >= s:
                continue
            v = best[j]
            if v <= cand_v:                       # nawet bez kary nie poprawi
                continue
            if not _wykonalne(D, hom, fps, P, tr[ids[j]][-1], tr[ids[k]][0], s - E[j]):
                v -= P.kara_skok
            if v > cand_v:
                cand_v, cand_k = v, j
        if cand_v < 0:
            cand_v, cand_k = 0.0, -1
        best[k], prev[k] = W[k] + cand_v, cand_k
        heapq.heappush(sterta, (E[k], k))
        okno.append(k)
    k, sciezka = int(np.argmax(best)), []
    while k >= 0:
        sciezka.append(int(ids[k]))
        k = prev[k]
    return sciezka[::-1]


# ============================================================
# 5. Wynik + interpolacja
# ============================================================
def zloz(D, tr, sciezka, hom, fps, P):
    wyb = {}
    for tid in sciezka:
        for r in tr[tid]:
            wyb[int(D.f.values[r])] = (int(r), tid)
    wiersze = []
    for f, (r, tid) in wyb.items():
        d = D.iloc[r]
        wiersze.append(dict(frame=f, cx=d.cx, cy=d.cy, x1=d.x1, y1=d.y1, x2=d.x2, y2=d.y2, w=d.w, h=d.h,
                            conf=d.conf, zrodlo="det", x_m=d.X, y_m=d.Y, tracklet=tid))
    klatki = sorted(wyb)
    gmax = int(round(P.interp_max_s * fps))
    for a, b in zip(klatki[:-1], klatki[1:]):
        if not 1 < b - a <= gmax:
            continue
        da, db = D.iloc[wyb[a][0]], D.iloc[wyb[b][0]]
        for g in range(a + 1, b):
            al = (g - a) / (b - a)
            w, h = (1 - al) * da.w + al * db.w, (1 - al) * da.h + al * db.h
            xm = ym = np.nan
            cx = by = None
            if hom is not None and np.isfinite([da.X, da.Y, db.X, db.Y]).all() and hom.ma([g])[0]:
                xm, ym = (1 - al) * da.X + al * db.X, (1 - al) * da.Y + al * db.Y
                q = hom.pitch2img([g], [[xm, ym]])[0]
                if np.isfinite(q).all():
                    cx, by = q
            if cx is None:
                cx, by = (1 - al) * da.cx + al * db.cx, (1 - al) * da.by + al * db.by
                if hom is not None:
                    xm, ym = hom.img2pitch([g], [[cx, by]])[0]
            wiersze.append(dict(frame=g, cx=cx, cy=by - h / 2, x1=cx - w / 2, y1=by - h, x2=cx + w / 2, y2=by,
                                w=w, h=h, conf=np.nan, zrodlo="interp", x_m=xm, y_m=ym, tracklet=-1))
    kol = ["frame", "cx", "cy", "x1", "y1", "x2", "y2", "w", "h", "conf", "zrodlo", "x_m", "y_m", "tracklet"]
    return pd.DataFrame(wiersze, columns=kol).sort_values("frame").reset_index(drop=True)


# ============================================================
# Calosc
# ============================================================
def sledz(det, n_klatek, fps, hom=None, P=None, out=None):
    """det [n,6] (frame,x1,y1,x2,y2,conf) -> (tor DataFrame, info dict). out: zapis CSV/JSON."""
    P, t0 = P or Param(), time.time()
    D, st = kandydaci(det, hom, P)
    tr = tracklety(D, hom, fps, P)
    T = opisz(D, tr, fps, P)
    lista = czarna_lista(T, n_klatek, fps, P) if hom is not None else []
    D, wyciete = wytnij(D, lista, P)
    if wyciete:
        tr = tracklety(D, hom, fps, P)
        T = opisz(D, tr, fps, P)
    sciezka = wybierz(D, tr, T, hom, fps, P)
    tor = zloz(D, tr, sciezka, hom, fps, P)
    det_k = (tor.zrodlo == "det").sum()
    int_k = (tor.zrodlo == "interp").sum()
    braki = np.diff(np.r_[-1, tor.frame.values, n_klatek]) - 1
    info = dict(
        klatek=int(n_klatek), fps=fps, param=asdict(P), kandydaci=st,
        homografia_pokrycie=round(hom.pokrycie(), 3) if hom is not None else None,
        czarna_lista=lista, wyciete_z_czarnej_listy=wyciete,
        trackletow=int(len(T)), nieruchomych=int(T.staly.sum()) if len(T) else 0, w_sciezce=len(sciezka),
        pilka_wykryta_proc=round(100 * det_k / max(n_klatek, 1), 1),
        pilka_interpolowana_proc=round(100 * int_k / max(n_klatek, 1), 1),
        bez_pilki_proc=round(100 * (1 - (det_k + int_k) / max(n_klatek, 1)), 1),
        najdluzsza_luka_s=round(float(braki.max()) / fps, 1) if len(braki) else None,
        czas_s=round(time.time() - t0, 1))
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        tor.to_csv(out / "tor_pilki.csv", index=False, float_format="%.2f")
        T.assign(w_sciezce=T.id.isin(sciezka)).to_csv(out / "tracklety.csv", index=False, float_format="%.3f")
        (out / "tor_pilki_info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False, default=str))
    return tor, info


def podsumowanie(info):
    k = info["kandydaci"]
    s = [f"Pilka: wykryta {info['pilka_wykryta_proc']}% klatek, interpolowana {info['pilka_interpolowana_proc']}%,"
         f" brak {info['bez_pilki_proc']}% (najdluzsza luka {info['najdluzsza_luka_s']} s)",
         f"Kandydaci: {k['surowych']} surowych -> {k['po_conf_i_top_k']} po conf/top_k -> "
         f"odrzucone rozmiarem {k['odrzucone_rozmiar']} -> {k['kandydatow']} "
         f"(poza boiskiem z kara: {k['poza_boiskiem_kara']})",
         f"Rozmiar ramki / oczekiwana srednica (kwantyle 5/25/50/75/95%): {k['ratio_kwantyle_przed_filtrem']}",
         f"Homografia: {info['homografia_pokrycie']} klatek | tracklety: {info['trackletow']} "
         f"(nieruchomych {info['nieruchomych']}), w sciezce {info['w_sciezce']}"]
    for c in info["czarna_lista"]:
        s.append(f"Czarna lista: ({c['X']:+.1f}, {c['Y']:+.1f}) m — nieruchome {c['sekund']} s, "
                 f"{int(100 * c['wspolistnienie'])}% tego czasu pilka byla gdzie indziej")
    return "\n".join(s)
