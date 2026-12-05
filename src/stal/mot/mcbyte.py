"""
mcbyte.py — tracking zawodnikow McByte (pakiet `trackers` >= 2.7.1) na gotowych detekcjach.

Domyslny wariant: maski SAM + Cutie + isolated mask matching — wygral test na 1 minucie stal10minut
(70 ID vs 71, mediana toru 3.0 s; `stal_mcbyte_test.ipynb`). Kosztuje: ok. 1.6 kl/s na T4 (bez masek 15.8).

McByte w 2.7.1 chce klatke w RGB (dokumentacja pokazuje BGR — nieaktualne).

Kawalki ze wznawianiem: film dzielony na kawalki po `kawalek_s` (domyslnie 2 min, na T4 z maskami ok. 40 min
liczenia). Kazdy kawalek startuje `zakladka_s` wczesniej (swiezy tracker sie "rozgrzewa"), a w zakladce
ID nowego kawalka sa dopasowane do ID poprzedniego po IoU ramek (algorytm wegierski). Gotowy kawalek
od razu lezy na Dysku: rozlaczylo -> uruchom jeszcze raz, policzy tylko brakujace.

Wynik: tory.txt w formacie MOT: frame,id,x,y,w,h,score,-1,-1,-1
UWAGA: frame = NUMER KLATKI FILMU od 0 (nie od 1 jak w MOTChallenge i nie od poczatku fragmentu) — ten sam
numer co w calib.npz (start_frame) i w torze pilki. Szczegoly w tory_info.json.
"""

import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from tqdm.auto import tqdm

from ..wspolne.wideo import Wideo

WARIANTY = {
    "bez_masek": dict(),
    "maski": dict(enable_mask_manager=True),
    "maski_isolated": dict(enable_mask_manager=True, enable_isolated_mask_matching=True),
}


def nowy_tracker(wariant, fps, device="cuda"):
    from trackers import McByteMaskConfig, McByteTracker
    kw = dict(WARIANTY[wariant])
    if kw.get("enable_mask_manager"):
        kw["mask_config"] = McByteMaskConfig(device=device)
    return McByteTracker(frame_rate=fps, **kw)


def _sledz_kawalek(wid, det, a, b, wariant, device):
    import supervision as sv
    tr = nowy_tracker(wariant, wid.fps, device)
    wiersze = []
    for f, img in tqdm(wid.klatki(a, b), total=b - a, desc=f"McByte {a / wid.fps:.0f}-{b / wid.fps:.0f} s",
                       mininterval=2):
        xyxy, conf = det.dla(f)
        d = sv.Detections(xyxy=np.asarray(xyxy, np.float32).reshape(-1, 4), confidence=np.asarray(conf, np.float32),
                          class_id=np.zeros(len(conf), int))
        t = tr.update(d, frame=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if len(t) == 0:
            continue
        t = t[t.tracker_id >= 0]
        c = t.confidence if t.confidence is not None else np.ones(len(t))
        for (x1, y1, x2, y2), tid, s in zip(t.xyxy, t.tracker_id, c):
            wiersze.append((f, int(tid), x1, y1, x2 - x1, y2 - y1, float(s)))
    return np.array(wiersze, np.float64).reshape(-1, 7)


def _iou(A, B):
    """IoU ramek xywh: A [n,4], B [m,4] -> [n,m]."""
    a1, a2 = A[:, None, :2], A[:, None, :2] + A[:, None, 2:]
    b1, b2 = B[None, :, :2], B[None, :, :2] + B[None, :, 2:]
    wh = np.clip(np.minimum(a2, b2) - np.maximum(a1, b1), 0, None)
    inter = wh[..., 0] * wh[..., 1]
    ua = (A[:, 2] * A[:, 3])[:, None] + (B[:, 2] * B[:, 3])[None, :] - inter
    return inter / np.maximum(ua, 1e-9)


def dopasuj_zakladke(stare, nowe, min_iou=0.5, min_udzial=0.3):
    """stare/nowe: wiersze (frame, id, x, y, w, h, ...) z TYCH SAMYCH klatek zakladki.
    Zwraca {id_nowe: id_stare} dla par, ktore w zakladce sa ta sama osoba (srednie IoU >= min_iou
    w >= min_udzial klatek zakladki)."""
    if not len(stare) or not len(nowe):
        return {}
    ids_s, ids_n = np.unique(stare[:, 1]).astype(int), np.unique(nowe[:, 1]).astype(int)
    js, jn = {v: i for i, v in enumerate(ids_s)}, {v: i for i, v in enumerate(ids_n)}
    suma = np.zeros((len(ids_s), len(ids_n)))
    ile = np.zeros_like(suma)
    klatki = np.intersect1d(stare[:, 0], nowe[:, 0])
    for f in klatki:
        S, N = stare[stare[:, 0] == f], nowe[nowe[:, 0] == f]
        M = _iou(S[:, 2:6], N[:, 2:6])
        i, j = np.nonzero(M > 0.1)
        si, nj = [js[int(v)] for v in S[i, 1]], [jn[int(v)] for v in N[j, 1]]
        np.add.at(suma, (si, nj), M[i, j])
        np.add.at(ile, (si, nj), 1)
    if not len(klatki):
        return {}
    r, c = linear_sum_assignment(-suma)
    mapa = {}
    for i, j in zip(r, c):
        if ile[i, j] >= min_udzial * len(klatki) and suma[i, j] / max(ile[i, j], 1) >= min_iou:
            mapa[int(ids_n[j])] = int(ids_s[i])
    return mapa


def sklej(kawalki):
    """kawalki: lista (s, e, wiersze) po kolei; wiersze kawalka moga zaczynac sie przed s (zakladka).
    Zwraca wiersze z globalnymi ID dla klatek [s_0, e_ost) i statystyke dopasowan."""
    wynik, nast, stat = [], 1, []
    poprz = None
    for s, e, w in kawalki:
        w = np.asarray(w, np.float64).reshape(-1, 7)
        if poprz is None:
            mapa = {}
        else:
            zak = w[w[:, 0] < s]
            ps = poprz[(poprz[:, 0] >= zak[:, 0].min()) & (poprz[:, 0] < s)] if len(zak) else poprz[:0]
            mapa = dopasuj_zakladke(ps, zak)
        glow = w[w[:, 0] >= s].copy()
        ids_n = np.unique(glow[:, 1]).astype(int) if len(glow) else []
        przyp = {}
        for i in ids_n:
            if i in mapa:
                przyp[i] = mapa[i]
            else:
                przyp[i] = nast
                nast += 1
        if len(glow):
            glow[:, 1] = [przyp[int(i)] for i in glow[:, 1]]
            nast = max(nast, int(glow[:, 1].max()) + 1)
        stat.append(dict(od=int(s), do=int(e), id_w_kawalku=len(ids_n), przejete_z_poprzedniego=len(mapa)))
        wynik.append(glow)
        poprz = glow
    W = np.concatenate(wynik) if wynik else np.zeros((0, 7))
    return W[np.lexsort((W[:, 1], W[:, 0]))], stat


def zapisz_mot(sciezka, W):
    tmp = str(sciezka) + ".tmp"
    with open(tmp, "w") as f:
        for r in W:
            f.write(f"{int(r[0])},{int(r[1])},{r[2]:.1f},{r[3]:.1f},{r[4]:.1f},{r[5]:.1f},{r[6]:.3f},-1,-1,-1\n")
    os.replace(tmp, sciezka)


def wczytaj_mot(sciezka):
    if os.path.getsize(sciezka) == 0:
        return np.zeros((0, 7))
    return np.loadtxt(sciezka, delimiter=",", ndmin=2)[:, :7]


def sledz(film, det, f0, f1, out_dir, wariant="maski_isolated", kawalek_s=120, zakladka_s=2.0, device="cuda"):
    """McByte na klatkach [f0, f1) w kawalkach. Zwraca sciezke tory.txt."""
    wid = Wideo(film)
    out_dir = Path(out_dir)
    kat = out_dir / "kawalki"
    kat.mkdir(parents=True, exist_ok=True)
    K, Z = max(1, int(round(kawalek_s * wid.fps))), int(round(zakladka_s * wid.fps))
    granice = [(s, min(f1, s + K)) for s in range(f0, f1, K)]
    kawalki, t_all, n_all = [], 0.0, 0
    for s, e in granice:
        a = max(f0, s - Z)
        p = kat / f"k_{wariant}_{s:07d}_{e:07d}.txt"
        if not p.exists():
            t0 = time.time()
            W = _sledz_kawalek(wid, det, a, e, wariant, device)
            t_all += time.time() - t0
            n_all += e - a
            zapisz_mot(p, W)
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
        kawalki.append((s, e, wczytaj_mot(p)))
    if n_all:
        print(f"[McByte {wariant}] {n_all} klatek, {n_all / max(t_all, 1e-9):.2f} kl/s")
    W, stat = sklej(kawalki)
    tory = out_dir / "tory.txt"
    zapisz_mot(tory, W)
    info = dict(format="frame,id,x,y,w,h,score,-1,-1,-1", klatki="numer klatki FILMU od 0", film=Path(film).name,
                fps=wid.fps, od_klatki=int(f0), do_klatki=int(f1), wariant=wariant, kawalek_s=kawalek_s,
                zakladka_s=zakladka_s, kawalki=stat,
                unikalne_id=int(len(np.unique(W[:, 1]))) if len(W) else 0, wierszy=int(len(W)))
    (out_dir / "tory_info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
    print(f"[McByte] tory: {info['unikalne_id']} ID, {len(W)} wierszy -> {tory}")
    return str(tory)


def metryki(W, fps, conf_hi=0.5):
    """Metryki zastepcze bez ground truth (jak w stal_mcbyte_test): porownuj warianty na tym samym fragmencie."""
    import pandas as pd
    d = pd.DataFrame(np.asarray(W)[:, :7], columns=["frame", "id", "x", "y", "w", "h", "score"])
    if d.empty:
        return {}
    life = d.groupby("id")["frame"].agg(["min", "max"])
    dur = (life["max"] - life["min"] + 1) / fps
    d = d.sort_values(["id", "frame"])
    d["cx"], d["cy"] = d.x + d.w / 2, d.y + d.h / 2
    g = d.groupby("id")
    skok = np.hypot(g.cx.diff(), g.cy.diff())
    tele = int(((skok > np.maximum(d.h, g.h.shift())) & (g.frame.diff() == 1)).sum())
    n_min = (d.frame.max() - d.frame.min() + 1) / fps / 60
    return dict(unikalne_ID=int(len(life)), ID_na_min=round(len(life) / max(n_min, 1e-9), 1),
                ID_krotsze_niz_1s=int((dur < 1).sum()), mediana_toru_s=round(float(dur.median()), 1),
                teleporty=tele)
