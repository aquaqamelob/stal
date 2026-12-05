"""
ocena.py — ocena wyniku teams.py bez recznie oznaczonych danych.

Czyta wynik teams.py (MOT_with_team.txt + team_detections.csv) i robi
materialy do szybkiej oceny wzrokowej:
  - rozklad A / B / inny na klatke (histogram i srednie na minute),
  - podejrzane odcinki: klatki, w ktorych jedna druzyna prawie znika,
  - tracki zmieniajace druzyne (zwykle zamiana ID w trackerze),
  - mozaiki losowych wycinkow z kazdej klasy (A / B / inny)
    i wycinki przed/po zmianie druzyny w tracku,
  - klatki z ramkami: rownomiernie z calego filmu + z podejrzanych odcinkow.

Uzycie:
  python ocena.py --video film.mp4 --res wyniki_film
  (wyniki trafiaja do wyniki_film/ocena/)

Jak czytac:
  mozaika_A.png / mozaika_B.png  — powinny zawierac TYLKO jeden kolor koszulki;
                                    obcy kolor = pomylka A/B.
  mozaika_inny.png               — sedziowie, bramkarze, lawka, zle cropy.
  mozaika_zmiany.png             — kazdy wiersz to jeden track: 4 wycinki przed
                                    i 4 po zmianie druzyny. Jesli przed/po widac
                                    inne koszulki = poprawnie obsluzona zamiana ID.
  ocena.txt                      — podsumowanie liczbowe.
"""

import argparse
import json
import os

import cv2
import numpy as np
import pandas as pd

from .dane import wczytaj_mot_z_druzyna

TEAM_NAMES = {0: "A", 1: "B", -1: "inny"}
BOX_COL = {0: (255, 220, 120), 1: (0, 200, 255), -1: (128, 128, 128)}
TILE = (48, 96)            # rozmiar wycinka w mozaice (szer, wys)
MOSAIC_N = 128             # ile losowych wycinkow na klase
WEAK_MAX = 2               # druzyna z <= tyle zawodnikami na klatke = podejrzana klatka
WEAK_MIN_LEN = 30          # minimalna dlugosc podejrzanego odcinka (klatki)


# ============================================================
# Wczytanie
# ============================================================
def load(res):
    mot = wczytaj_mot_z_druzyna(res)
    det = pd.read_csv(os.path.join(res, "team_detections.csv"))
    mot["raw"] = det["team_raw"].to_numpy()
    mot["conf"] = det["conf"].to_numpy()
    return mot


# ============================================================
# Statystyki
# ============================================================
def per_frame(mot):
    t = mot["team"]
    return pd.DataFrame({
        "A": (t == 0).groupby(mot["frame"]).sum(),
        "B": (t == 1).groupby(mot["frame"]).sum(),
        "inny": (t == -1).groupby(mot["frame"]).sum(),
    })


def weak_segments(c):
    """Odcinki, w ktorych druzyna A lub B ma <= WEAK_MAX zawodnikow."""
    segs = []
    for t in ("A", "B"):
        f = c.index[c[t] <= WEAK_MAX].to_numpy()
        if not len(f):
            continue
        br = np.where(np.diff(f) > 1)[0]
        for a, b in zip(np.r_[f[0], f[br + 1]], np.r_[f[br], f[-1]]):
            if b - a + 1 >= WEAK_MIN_LEN:
                m = c.loc[a:b].mean()
                segs.append(dict(team=t, start=int(a), end=int(b), frames=int(b - a + 1),
                                 mean_A=round(float(m["A"]), 1), mean_B=round(float(m["B"]), 1),
                                 mean_inny=round(float(m["inny"]), 1)))
    return segs


def team_changes(mot):
    rows = []
    for tid, g in mot.sort_values("frame").groupby("id"):
        t = g["team"].to_numpy(); f = g["frame"].to_numpy()
        m = t >= 0
        tt, ff = t[m], f[m]
        ch = np.where(np.diff(tt) != 0)[0]
        if len(ch):
            rows.append(dict(id=int(tid), n_det=len(g), n_changes=len(ch),
                             first_change_frame=int(ff[ch[0] + 1]),
                             share_A=round(float((t == 0).mean()), 3),
                             share_B=round(float((t == 1).mean()), 3),
                             share_inny=round(float((t == -1).mean()), 3)))
    return pd.DataFrame(rows, columns=["id", "n_det", "n_changes", "first_change_frame",
                                       "share_A", "share_B", "share_inny"])


# ============================================================
# Mozaiki
# ============================================================
SEEK_GAP = 120             # blizsze klatki czytamy sekwencyjnie (seek w H.264 jest wolny)


def read_frames(video, frames):
    """Klatki o podanych numerach (rosnaco): seek tylko przy duzej przerwie."""
    cap = cv2.VideoCapture(video)
    pos = -1
    for f in sorted(set(int(x) for x in frames)):
        if pos < 0 or f < pos or f - pos > SEEK_GAP:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        else:
            while pos < f:
                cap.grab(); pos += 1
        ok, img = cap.read()
        pos = f + 1
        if not ok:
            continue
        yield f, img
    cap.release()


def read_crops(video, rows):
    """Wycinki dla wierszy (frame, id, x, y, w, h); klucz = (frame, id)."""
    want = {}
    for r in rows.itertuples():
        want.setdefault(int(r.frame), []).append(r)
    out = {}
    for f, img in read_frames(video, want):
        for r in want[f]:
            x, y, w, h = int(r.x), int(r.y), int(r.w), int(r.h)
            cr = img[max(0, y - 4):y + h + 4, max(0, x - 4):x + w + 4]
            if cr.size:
                out[(f, int(r.id))] = cv2.resize(cr, TILE, interpolation=cv2.INTER_NEAREST)
    return out


def mosaic(video, rows, path, cols=16):
    crops = read_crops(video, rows)
    tiles = []
    for r in rows.itertuples():
        t = crops.get((int(r.frame), int(r.id)))
        if t is None:
            continue
        t = t.copy()
        cv2.putText(t, str(int(r.id)), (1, TILE[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 255), 1)
        tiles.append(t)
    if not tiles:
        return False
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    cv2.imwrite(path, grid)
    return True


def change_rows(mot, ch, n_tracks=8, per_side=4, step=10):
    rows = []
    for r in ch.sort_values("n_det", ascending=False).head(n_tracks).itertuples():
        g = mot[(mot["id"] == r.id) & (mot["team"] >= 0)].sort_values("frame")
        before = g[g["frame"] < r.first_change_frame].tail(per_side * step).iloc[::step]
        after = g[g["frame"] >= r.first_change_frame].head(per_side * step).iloc[::step]
        rows.append(pd.concat([before, after]))
    return pd.concat(rows) if rows else mot.iloc[:0]


# ============================================================
# Klatki z ramkami
# ============================================================
def annotated_frames(video, mot, frames, out_dir, prefix):
    by_f = {f: g for f, g in mot[mot["frame"].isin(frames)].groupby("frame")}
    for f, img in read_frames(video, frames):
        g = by_f.get(f)
        cnt = {0: 0, 1: 0, -1: 0}
        if g is not None:
            for r in g.itertuples():
                x, y, w, h, t = int(r.x), int(r.y), int(r.w), int(r.h), int(r.team)
                cnt[t] += 1
                cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 0), 4)
                cv2.rectangle(img, (x, y), (x + w, y + h), BOX_COL[t], 2)
                cv2.putText(img, str(int(r.id)), (x, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, BOX_COL[t], 1)
        txt = f"frame {f}  A={cnt[0]} B={cnt[1]} inny={cnt[-1]}"
        cv2.putText(img, txt, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 5)
        cv2.putText(img, txt, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
        h0, w0 = img.shape[:2]
        img = cv2.resize(img, (1280, int(1280 * h0 / w0)))
        cv2.imwrite(os.path.join(out_dir, f"{prefix}_{int(f):06d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])


# ============================================================
# MAIN
# ============================================================
def main():
    ap = argparse.ArgumentParser(description="Ocena wyniku teams.py (mozaiki, statystyki, klatki).")
    ap.add_argument("--video", required=True)
    ap.add_argument("--res", required=True, help="folder wynikow teams.py (--out)")
    ap.add_argument("--out", default=None, help="domyslnie <res>/ocena")
    ap.add_argument("--frames", type=int, default=8, help="ile rownomiernych klatek z ramkami")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    out = args.out or os.path.join(args.res, "ocena")
    os.makedirs(out, exist_ok=True)

    mot = load(args.res)
    fps = cv2.VideoCapture(args.video).get(cv2.CAP_PROP_FPS) or 25.0
    c = per_frame(mot)
    lines = []

    def say(s=""):
        print(s); lines.append(s)

    say(f"Detekcje: {len(mot)}, ID: {mot['id'].nunique()}, klatki: {len(c)}")
    for t in ("A", "B", "inny"):
        say(f"Rozklad {t} na klatke: {c[t].value_counts().sort_index().to_dict()}")
    by_min = c.groupby((c.index / fps / 60).astype(int)).mean().round(2)
    by_min.index.name = "minuta"
    say("\nSrednio na klatke w kolejnych minutach:")
    say(by_min.to_string())
    say(f"\nKlatki z |A-B| >= 3: {((c['A'] - c['B']).abs() >= 3).mean():.1%}")
    opp = ((mot["team"] >= 0) & (mot["raw"] >= 0) & (mot["team"] != mot["raw"])).mean()
    say(f"Detekcje, w ktorych wygladzanie odwrocilo A<->B: {opp:.2%}")

    segs = weak_segments(c)
    say(f"\nPodejrzane odcinki (druzyna <= {WEAK_MAX} przez >= {WEAK_MIN_LEN} klatek): {len(segs)}")
    for s in segs:
        say(f"  {s['team']}: klatki {s['start']}..{s['end']} ({s['frames'] / fps:.1f} s), "
            f"srednio A={s['mean_A']} B={s['mean_B']} inny={s['mean_inny']}")

    ch = team_changes(mot)
    ch.to_csv(os.path.join(out, "zmiany_druzyny.csv"), index=False)
    say(f"\nTracki ze zmiana druzyny: {len(ch)} (lista: zmiany_druzyny.csv)")
    if len(ch):
        say(ch.sort_values("n_det", ascending=False).head(15).to_string(index=False))

    # mozaiki
    for t in (0, 1, -1):
        sub = mot[mot["team"] == t]
        if len(sub):
            mosaic(args.video, sub.sample(min(MOSAIC_N, len(sub)), random_state=args.seed + t),
                   os.path.join(out, f"mozaika_{TEAM_NAMES[t]}.png"))
    if len(ch):
        mosaic(args.video, change_rows(mot, ch), os.path.join(out, "mozaika_zmiany.png"), cols=8)

    # klatki z ramkami
    fr = c.index.to_numpy()
    annotated_frames(args.video, mot, fr[np.linspace(0, len(fr) - 1, args.frames).astype(int)].tolist(),
                     out, "klatka")
    annotated_frames(args.video, mot, [(s["start"] + s["end"]) // 2 for s in segs], out, "podejrzana")

    with open(os.path.join(out, "ocena.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(out, "ocena.json"), "w") as f:
        json.dump(dict(per_minute=by_min.reset_index().to_dict("records"), weak_segments=segs,
                       tracks_with_team_change=int(len(ch)), smoothing_flipped_share=float(opp)),
                  f, indent=2, ensure_ascii=False)
    print("Zapisano w:", out)


if __name__ == "__main__":
    main()
