"""
Symulacja: PRAWDZIWY tracker Deep-EIoU (kod z repo hsiangwei0903/Deep-EIoU) na syntetycznym meczu,
z homografia i bez. Mierzy zamiany ID wzgledem prawdy (w prawdziwym filmie prawdy nie mamy).

Scena (geometria jak z kalibracji Stali: kamera ~29 m nad murawa, ~21 m za linia boczna):
  - 22 zawodnikow + 3 sedziow; formacje jada za "akcja", zawodnicy sie mijaja i przecinaja,
  - kamera PTZ sledzi akcje (panoramowanie do ~15 st./s) i zmienia zoom,
  - detekcje = rzut prawdziwych pozycji (stopy + glowa na 1.8 m) + szum; zaslonieci przez zawodnika
    blizej kamery czesto nie wykryci; losowe braki,
  - ReID: wektor druzyny dominuje nad indywidualnym — koledzy z druzyny sa do siebie podobni
    (te same koszulki), jak w prawdziwym OSNet,
  - 6 osob na lawce za linia boczna (poza boiskiem).

Uzycie: DEEP_EIOU=/sciezka/Deep-EIoU/Deep-EIoU python tests/sym_mot.py
"""

import importlib
import os
import sys
import tempfile
import types
from argparse import Namespace
from pathlib import Path

import numpy as np

TU = Path(__file__).resolve().parents[1]
DEEP = Path(os.environ.get("DEEP_EIOU", "/home/claude/ext/Deep-EIoU/Deep-EIoU"))
W, H, FPS = 1920, 1080, 30
C = np.array([0.0, 55.0, -29.0])
np.float = float                     # stary kod Deep-EIoU (numpy<1.24); w Colabie py3.7 tego nie trzeba


def _bbox_overlaps(a, b):
    """Zamiennik cython_bbox.bbox_overlaps (ta sama konwencja +1 piksela)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    out = np.zeros((len(a), len(b)))
    if not len(a) or not len(b):
        return out
    iw = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]) + 1
    ih = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]) + 1
    inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)
    aa = (a[:, 2] - a[:, 0] + 1) * (a[:, 3] - a[:, 1] + 1)
    bb = (b[:, 2] - b[:, 0] + 1) * (b[:, 3] - b[:, 1] + 1)
    return inter / (aa[:, None] + bb[None, :] - inter)


sys.modules.setdefault("cython_bbox", types.SimpleNamespace(bbox_overlaps=_bbox_overlaps))


def kamera(t):
    cel = np.array([30 * np.sin(2 * np.pi * t / (FPS * 40)) + 8 * np.sin(2 * np.pi * t / (FPS * 9)), 0.0, 0.0])
    f = 1800 + 400 * np.sin(2 * np.pi * t / (FPS * 23))
    z = (cel - C) / np.linalg.norm(cel - C)
    y = np.array([0, 0, 1.0]) - z[2] * z
    y /= np.linalg.norm(y)
    R = np.stack([np.cross(y, z), y, z])
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    return K @ R @ np.hstack([np.eye(3), -C[:, None]]), cel[0]


def rzut(P, X):
    q = np.c_[X, np.ones(len(X))] @ P.T
    return q[:, :2] / q[:, 2:3], q[:, 2]


def scena(sekund=60, seed=0):
    rng = np.random.default_rng(seed)
    N = sekund * FPS
    n_z = 25
    druzyna = np.array([0] * 11 + [1] * 11 + [2] * 3)
    baza = np.r_[np.c_[np.linspace(-45, -5, 11), rng.uniform(-28, 28, 11)],
                 np.c_[np.linspace(5, 45, 11), rng.uniform(-28, 28, 11)],
                 np.c_[[0, -30, 30], [0, -33, 33]]]
    poz = baza.copy()
    v = np.zeros((n_z, 2))
    dryf = np.zeros((n_z, 2))
    lawka = np.c_[np.linspace(-10, 10, 6), np.full(6, 38.0)]
    Ps, tory = [], np.zeros((N, n_z, 2))
    for t in range(N):
        P, akcja = kamera(t)
        Ps.append(P)
        dryf += rng.normal(0, 0.35, dryf.shape) - 0.02 * dryf
        cel = baza * [0.55, 1.0] + [akcja * 0.6, 0] + dryf * 4
        cel[druzyna == 2] = [[akcja * 0.8, 0], [akcja * 0.8 - 25, -33], [akcja * 0.8 + 25, 33]]
        a = (cel - poz) * 0.8 - v * 1.2
        v += a / FPS
        sp = np.linalg.norm(v, axis=1, keepdims=True)
        v *= np.minimum(1, 8.0 / np.maximum(sp, 1e-9))
        poz += v / FPS
        poz = np.clip(poz, [-52, -33.5], [52, 33.5])
        tory[t] = poz
    ems = rng.normal(size=(3, 64))
    ind = rng.normal(size=(n_z, 64))
    ems /= np.linalg.norm(ems, axis=1, keepdims=True)
    ind /= np.linalg.norm(ind, axis=1, keepdims=True)
    return dict(Ps=Ps, tory=tory, druzyna=druzyna, lawka=lawka, ems=ems, ind=ind, N=N, rng=rng)


def detekcje(sc, t, rng):
    P = sc["Ps"][t]
    X = np.r_[sc["tory"][t], sc["lawka"]]
    kto = np.r_[np.arange(len(sc["tory"][t])), -1 - np.arange(len(sc["lawka"]))]
    stopy, glebia = rzut(P, np.c_[X, np.zeros(len(X))])
    glowa, _ = rzut(P, np.c_[X, np.full(len(X), -1.8)])
    h = stopy[:, 1] - glowa[:, 1]
    h = h * (1 + rng.normal(0, 0.02, len(h)))
    w = 0.38 * h
    box = np.c_[stopy[:, 0] - w / 2, stopy[:, 1] - h, stopy[:, 0] + w / 2, stopy[:, 1]]
    box += rng.normal(0, 1, box.shape) * (h[:, None] * 0.015)
    wid = (box[:, 2] > 0) & (box[:, 0] < W) & (box[:, 3] > 0) & (box[:, 1] < H) & (glebia > 0)
    wid &= rng.random(len(box)) > 0.03
    # zasloniecie: blizej kamery = nizej w obrazie (wieksze y stop)
    iou = _bbox_overlaps(box, box)
    np.fill_diagonal(iou, 0)
    for i in range(len(box)):
        for j in np.flatnonzero(iou[i] > 0.35):
            if stopy[j, 1] > stopy[i, 1] and rng.random() < 0.7:
                wid[i] = False
    box, kto = box[wid], kto[wid]
    emb = []
    for k in kto:
        e = (0.85 * sc["ems"][sc["druzyna"][k] if k >= 0 else 2] + 0.30 * sc["ind"][k if k >= 0 else 0]
             + 0.20 * rng.normal(size=64) / 8)
        emb.append(e / np.linalg.norm(e))
    det = np.c_[box, np.full(len(box), 0.9), np.full(len(box), 0.95), np.zeros(len(box))]
    return det.astype(np.float64), np.array(emb).reshape(-1, 64), box, kto


def uruchom(sc, calib, cmc=False, bramka=False, poza=False, track_buffer=60, seed=1):
    for m in [m for m in sys.modules if m == "tracker" or m.startswith("tracker.")]:
        del sys.modules[m]
    sys.path[:0] = [str(DEEP), str(TU / "mot37")]
    Deep_EIoU = importlib.import_module("tracker.Deep_EIoU").Deep_EIoU
    stal_boisko = importlib.import_module("stal_boisko")
    args = Namespace(track_high_thresh=0.6, track_low_thresh=0.1, new_track_thresh=0.7, track_buffer=track_buffer,
                     match_thresh=0.8, proximity_thresh=0.5, appearance_thresh=0.25, with_reid=True, mot20=False,
                     aspect_ratio_thresh=1.6, min_box_area=10)
    tr = Deep_EIoU(args, frame_rate=30)
    b = stal_boisko.Boisko(calib) if (cmc or bramka or poza) else None
    if bramka:
        stal_boisko.wlacz_bramke(tr, b, fps=FPS)
    rng = np.random.default_rng(seed)
    wyn, cechy = [], {}
    for t in range(sc["N"]):
        det, emb, gt_box, kto = detekcje(sc, t, rng)
        if b is not None:
            b.ustaw(t)
            if cmc:
                b.kompensuj(tr)
            if poza:
                keep = b.maska(det)
                det, emb = det[keep], emb[keep]
        out = tr.update(det, emb)
        for o in out:
            wyn.append((t, o.track_id, *o.last_tlwh))
            if o.smooth_feat is not None:
                pocz = cechy.get(o.track_id, (o.smooth_feat.copy(), None))[0]
                cechy[o.track_id] = (pocz, o.smooth_feat.copy())
    sys.path[:2] = []
    uruchom.cechy = cechy
    return np.array(wyn)


def ocena(sc, wyn):
    """Zamiany ID (IDSW) i fragmentacja wzgledem prawdy; dopasowanie ramek IoU >= 0.5."""
    from scipy.optimize import linear_sum_assignment
    rng = np.random.default_rng(1)
    ostatnie, idsw, ids_gt, kiedy = {}, 0, {}, {}
    po_luce, przy_kontakcie = 0, 0
    falszywe_lawka = set()
    for t in range(sc["N"]):
        _, _, gt_box, kto = detekcje(sc, t, rng)
        w = wyn[wyn[:, 0] == t]
        if not len(w) or not len(gt_box):
            continue
        ob = np.c_[w[:, 2], w[:, 3], w[:, 2] + w[:, 4], w[:, 3] + w[:, 5]]
        iou = _bbox_overlaps(gt_box, ob)
        r, c = linear_sum_assignment(-iou)
        for i, j in zip(r, c):
            if iou[i, j] < 0.5:
                continue
            k, oid = int(kto[i]), int(w[j, 1])
            if k < 0:
                falszywe_lawka.add(oid)
                continue
            if k in ostatnie and ostatnie[k] != oid:
                idsw += 1
                if t - kiedy[k] > 5:
                    po_luce += 1
                else:
                    przy_kontakcie += 1
            ostatnie[k], kiedy[k] = oid, t
            ids_gt.setdefault(k, set()).add(oid)
    return dict(zamian_id=idsw, po_zniknieciu=po_luce, w_ruchu=przy_kontakcie,
                id_na_zawodnika=float(round(np.mean([len(s) for s in ids_gt.values()]), 2)),
                wszystkich_id=int(len(np.unique(wyn[:, 1]))), id_na_lawce=len(falszywe_lawka))


def calib_npz(sc, sciezka, szum_deg=0.01, seed=3):
    """Kalibracja z drobnym szumem (jak stabilizowana PnLCalib: centymetry)."""
    rng = np.random.default_rng(seed)
    Hs = []
    for P in sc["Ps"]:
        a = np.deg2rad(rng.normal(0, szum_deg, 2))
        Rn = np.array([[1, 0, a[0] * 1800], [0, 1, a[1] * 1800], [0, 0, 1]])
        Hs.append(Rn @ P[:, [0, 1, 3]])
    np.savez(sciezka, H_img_from_pitch=np.array(Hs), valid=np.ones(len(Hs), bool), fps=FPS, width=W, height=H)
    return sciezka


if __name__ == "__main__":
    sc = scena()
    cal = calib_npz(sc, Path(tempfile.mkdtemp()) / "calib.npz")
    for nazwa, kw in [("Deep-EIoU (jak teraz)", {}), ("+ kompensacja kamery", dict(cmc=True)),
                      ("+ kompensacja + bramka", dict(cmc=True, bramka=True)),
                      ("+ kompensacja + bramka + poza boiskiem", dict(cmc=True, bramka=True, poza=True))]:
        print(f"{nazwa:42s}", ocena(sc, uruchom(sc, cal, **kw)))
