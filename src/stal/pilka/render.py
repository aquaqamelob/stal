"""
render.py — wideo kontrolne toru pilki (do oceny okiem), styl jak w notatniku kalibracji.

  szare ramki      wszyscy kandydaci detektora (conf >= conf_min)
  zielone kolko    wybrana pilka z detekcji      pomaranczowe  interpolowana
  zolty slad       ostatnia 1 s, PRZENIESIONA do biezacej klatki przez homografie (ruch kamery nie rozmazuje)
  cyjan            linie boiska z kalibracji (czy homografia siedzi)
  minimapa         rzut pilki na murawe z ostatnich 2 s
"""

import os
import subprocess
from pathlib import Path

import cv2
import numpy as np
from tqdm.auto import tqdm


def _linie_boiska():
    S = []

    def seg(p):
        p = np.asarray(p, float)
        S.extend(zip(p[:-1], p[1:]))

    seg([(-52.5, -34), (52.5, -34), (52.5, 34), (-52.5, 34), (-52.5, -34)])
    seg([(0, -34), (0, 34)])
    a = np.linspace(0, 2 * np.pi, 90)
    seg(np.c_[9.15 * np.cos(a), 9.15 * np.sin(a)])
    for s in (-1, 1):
        for y0, x1 in [(20.16, 36), (9.16, 47)]:
            seg([(s * 52.5, -y0), (s * x1, -y0), (s * x1, y0), (s * 52.5, y0)])
        a = (0 if s < 0 else np.pi) + np.linspace(-0.9273, 0.9273, 20)
        seg(np.c_[s * 41.5 + 9.15 * np.cos(a), 9.15 * np.sin(a)])
    return np.array(S)


def renderuj(video, tor, det, hom, out, start_s=0.0, dl_s=60.0, conf_min=0.15):
    cap = cv2.VideoCapture(str(video))
    W, H = int(cap.get(3)), int(cap.get(4))
    fps, N = cap.get(5) or 25.0, int(cap.get(7))
    f0 = int(start_s * fps)
    f1 = min(N, f0 + int(dl_s * fps)) if dl_s else N
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)

    S = _linie_boiska()
    mw = int(0.3 * W)
    k = (mw - 20) / 105
    mh = int(68 * k + 20)
    X0, Y0 = W - mw - 15, 15
    SX = SY = 1
    if hom is not None and hom.valid.any():
        fv = int(np.flatnonzero(hom.valid)[0])
        r = hom.img2pitch(np.full(4, fv), np.array([[.2 * W, .9 * H], [.8 * W, .9 * H], [.5 * W, .95 * H],
                                                    [.5 * W, .55 * H]]))
        if np.isfinite(r).all():
            SX, SY = (1 if r[1, 0] > r[0, 0] else -1), (1 if r[2, 1] < r[3, 1] else -1)

    def m(xy):
        xy = np.atleast_2d(xy)
        return np.c_[10 + (SX * xy[:, 0] + 52.5) * k, 10 + (34 - SY * xy[:, 1]) * k].astype(int)

    baza = np.full((mh, mw, 3), (40, 110, 40), np.uint8)
    for p1, p2 in S:
        cv2.line(baza, tuple(m(p1)[0]), tuple(m(p2)[0]), (230, 230, 230), 1, cv2.LINE_AA)

    det = det[det[:, 5] >= conf_min]
    det = det[np.argsort(det[:, 0], kind="stable")]
    u, s_ = np.unique(det[:, 0].astype(int), return_index=True)
    det_zakres = dict(zip(u.tolist(), zip(s_, np.r_[s_[1:], len(det)])))
    tor = tor.set_index("frame")
    slad_n, slad_m = int(fps), int(2 * fps)

    tmp = str(Path(out).with_suffix(".tmp.mp4"))
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for t in tqdm(range(f0, f1), desc="render", mininterval=2):
        ok, fr = cap.read()
        if not ok:
            break
        mm = baza.copy()
        if hom is not None and hom.ma([t])[0]:
            uv = hom.pitch2img(np.full(len(S) * 2, t), S.reshape(-1, 2)).reshape(-1, 2, 2)
            for p1, p2 in uv:
                if np.isfinite([p1, p2]).all() and np.abs([p1, p2]).max() < 1e5:
                    cv2.line(fr, tuple(p1.astype(int)), tuple(p2.astype(int)), (255, 255, 0), 1, cv2.LINE_AA)
        if t in det_zakres:
            s, e = det_zakres[t]
            for x1, y1, x2, y2 in det[s:e, 1:5].astype(int):
                cv2.rectangle(fr, (x1, y1), (x2, y2), (160, 160, 160), 1)
        # slad: przeniesiony do biezacej klatki
        prz = tor.loc[(tor.index >= t - slad_n) & (tor.index <= t)]
        if len(prz) > 1:
            pts = prz[["cx", "y2"]].values.astype(float)
            if hom is not None and hom.ma([t])[0]:
                q = hom.przenies(prz.index.values, np.full(len(prz), t), pts)
                pts = np.where(np.isfinite(q), q, pts)
            cv2.polylines(fr, [pts.astype(np.int32)], False, (0, 230, 255), 2, cv2.LINE_AA)
        mz = tor.loc[(tor.index >= t - slad_m) & (tor.index <= t), ["x_m", "y_m"]].dropna().values
        for p in mz:
            if abs(p[0]) < 60 and abs(p[1]) < 42:
                cv2.circle(mm, tuple(m(p)[0]), 2, (0, 230, 255), -1, cv2.LINE_AA)
        opis = "brak pilki"
        if t in tor.index:
            r = tor.loc[t]
            kol = (60, 220, 60) if r.zrodlo == "det" else (0, 150, 255)
            cv2.circle(fr, (int(r.cx), int(r.cy)), int(max(10, 0.8 * max(r.w, r.h))), kol, 2, cv2.LINE_AA)
            opis = f"{r.zrodlo} conf {r.conf:.2f}" if r.zrodlo == "det" else "interp"
            if np.isfinite([r.x_m, r.y_m]).all() and abs(r.x_m) < 60 and abs(r.y_m) < 42:
                cv2.circle(mm, tuple(m((r.x_m, r.y_m))[0]), 6, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(mm, tuple(m((r.x_m, r.y_m))[0]), 6, (0, 0, 0), 1, cv2.LINE_AA)
                opis += f" | murawa ({r.x_m:+.1f}, {r.y_m:+.1f}) m"
        fr[Y0:Y0 + mh, X0:X0 + mw] = mm
        cv2.putText(fr, f"{t} | {opis}", (20, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2,
                    cv2.LINE_AA)
        vw.write(fr)
    cap.release()
    vw.release()
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "23", "-pix_fmt", "yuv420p", str(out)])
    if r.returncode == 0:
        os.remove(tmp)
    else:
        os.replace(tmp, out)
    return out
