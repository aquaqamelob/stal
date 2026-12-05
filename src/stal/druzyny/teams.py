"""
teams.py — przypisanie zawodnikow do druzyn na podstawie wideo + MOT.

Dziala na dowolnym meczu: kolory druzyn NIE sa wpisane na sztywno,
tylko uczone automatycznie z nagrania.

Etapy:
  1. Model trawy      — dominujacy odcien boiska + typowa jasnosc trawy z probki klatek
                         (do maskowania; piksele w odcieniu trawy, ale duzo jasniejsze, zostaja).
  2. Cechy koloru     — dla kazdej detekcji: histogram koloru (Lab a/b + jasnosc)
                         gornej czesci sylwetki, bez pikseli trawy.
  3. Uczenie druzyn   — KMeans (k>2) na probce detekcji z calego filmu;
                         dwa najliczniejsze klastry = druzyny, reszta = "inny"
                         (sedzia, bramkarze, trenerzy...) -> team = -1.
  4. Klasyfikacja     — kazda detekcja osobno (prawdopodobienstwo A / B / inny).
  5. Wygladzanie      — glosowanie w oknie czasowym wzdluz tracku. Zamiana ID
                         w trakcie tracku = zmiana druzyny w polowie, a nie
                         "szara strefa" calego tracku.
  6. Kontrola         — max zawodnikow druzyny na klatke; nadmiar (najmniej
                         pewne) -> -1.
  7. Wyjscie          — MOT z kolumna team, raport JSON, wideo podgladu.

Uzycie:
  python teams.py --video film.mp4 --mot tracking.txt --out wyniki/
  python teams.py --video film.mp4 --mot tracking.txt --out wyniki/ --preview-seconds 60
  python teams.py --video film.mp4 --mot tracking.txt --out wyniki/ --start 1800 --duration 300
      (fragment: 5 minut od 30. minuty; numeracja klatek w wyjsciu bez zmian)

Konwencja klatek: klatka MOT n == klatka wideo n (liczone od 0, tak jak w plikach MOT
od wspolpracownika). Jesli MOT liczy od 1, uzyj --frame-offset -1.
"""

import argparse
import json
import os
import shutil
import subprocess
import time

import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

# ============================================================
# PARAMETRY (domyslne; wiekszosc mozna nadpisac z linii polecen)
# ============================================================
# --- wycinek sylwetki (ulamki wysokosci/szerokosci bboxa) ---
TORSO_Y = (0.12, 0.55)     # od ramion do pasa (koszulka)
SHORTS_Y = (0.55, 0.75)    # spodenki — dodatkowa, slabsza cecha
CROP_X = (0.15, 0.85)      # srodek bboxa, mniej tla po bokach
# --- maska trawy ---
GRASS_HUE_TOL = 14         # +/- wokol dominujacego odcienia boiska (H w skali OpenCV 0..180)
GRASS_S_MIN = 35           # trawa jest nasycona; nizej = biel/szarosc, nie maskujemy
GRASS_V_PCTL = 97          # jasnosc trawy: ten percentyl V pikseli trawy z probki klatek...
GRASS_V_MARGIN = 20        # ...+ margines = prog jasnosci trawy
GRASS_BRIGHT_S_MIN = 60    # "koszulka w kolorze trawy" = odcien trawy, jasniejsza od trawy i nasycona
                           # (limonkowy sedzia: S ~85; biale koszulki w zielonym odblasku: S ~50)
GRASS_BRIGHT_FRAC = 0.25   # gdy >= tyle wycinka to takie piksele — to koszulka, nie trawa: nie
                           # maskujemy ich. Pojedyncze jasne piksele (refleksy) dalej maskujemy.
MIN_PIXELS = 12            # minimum pikseli po maskowaniu, inaczej detekcja bez cech
# --- histogram koloru ---
AB_BINS = 8                # siatka a/b (chromatycznosc) w Lab
L_BINS = 4                 # jasnosc
SHORTS_WEIGHT = 0.35       # waga histogramu spodenek wzgledem koszulki
# --- uczenie ---
SAMPLE_FRAMES = 400        # ile klatek z calego filmu bierzemy do uczenia kolorow
K_CLUSTERS = 6             # 2 druzyny + miejsce na sedziow/bramkarzy/lawke/smieci
MIN_TEAM_SHARE = 0.12      # ostrzezenie, jesli druzyna ma < 12% probek
SEED_FAR_RATIO = 0.6       # druga druzyna musi byc daleko od pierwszej
MERGE_RATIO = 0.5          # klaster blizej niz 0.5*d(A,B) -> ta sama druzyna
# --- klasyfikacja / odrzucanie ---
REJECT_PCTL = 97.0         # odleglosc > tego percentyla w obrebie druzyny -> "inny"
MARGIN_MIN = 0.08          # min. przewaga wzgledna lepszej druzyny nad gorsza
# --- wygladzanie ---
SMOOTH_HALF_WINDOW = 25    # +/- klatek (~0.8 s przy 30 fps)
SMOOTH_MIN_SUPPORT = 0.55  # udzial glosow potrzebny do przypisania druzyny
# --- kontrola ---
MAX_PER_TEAM = 11

TEAM_NAMES = {0: "A", 1: "B", -1: "inny"}


# ============================================================
# Wczytanie danych
# ============================================================
def load_mot(path, frame_offset=0):
    df = pd.read_csv(path, header=None)
    df = df.iloc[:, :10].copy()
    df.columns = ["frame", "id", "x", "y", "w", "h", "conf", "cls", "vis", "unused"]
    df["frame"] = df["frame"].astype(int) + int(frame_offset)
    df["id"] = df["id"].astype(int)
    df = df.reset_index(drop=True)
    return df


def video_info(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"Nie moge otworzyc wideo: {path}")
    info = dict(
        frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        fps=float(cap.get(cv2.CAP_PROP_FPS)) or 25.0,
        w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    cap.release()
    return info


def ffmpeg_exe():
    """ffmpeg z systemu, a jesli go nie ma — z pakietu imageio-ffmpeg (pip)."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def iter_frames(path, wanted=None, max_frame=None, start=0):
    """Sekwencyjny odczyt (szybszy niz seek). wanted: zbior indeksow lub None = wszystkie.
    start: od ktorej klatki zaczac (jeden seek na poczatku, potem sekwencyjnie)."""
    cap = cv2.VideoCapture(path)
    last = max(wanted) if wanted else None
    if wanted:
        start = max(start, min(wanted))
    i = 0
    if start > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        i = start
    while True:
        if max_frame is not None and i > max_frame:
            break
        if last is not None and i > last:
            break
        if wanted is not None and i not in wanted:
            ok = cap.grab()
            if not ok:
                break
            i += 1
            continue
        ok, img = cap.read()
        if not ok:
            break
        yield i, img
        i += 1
    cap.release()


# ============================================================
# 1. Model trawy
# ============================================================
def learn_grass(video, n_frames=30, total=None, first=0):
    """(odcien trawy H, maksymalna jasnosc trawy V) z probki klatek."""
    total = total or video_info(video)["frames"]
    idx = set(np.linspace(first, max(first, total - 1), n_frames).astype(int).tolist())
    hist = np.zeros(180)
    frames = []
    for _, img in iter_frames(video, wanted=idx):
        hsv = cv2.cvtColor(cv2.resize(img, (320, 180)), cv2.COLOR_BGR2HSV)
        m = hsv[:, :, 1] > GRASS_S_MIN
        hist += np.bincount(hsv[:, :, 0][m].ravel(), minlength=180)[:180]
        frames.append(hsv.reshape(-1, 3))
    hist = np.convolve(hist, np.ones(5) / 5, mode="same")
    hue = int(np.argmax(hist))
    px = np.vstack(frames).astype(int)
    dh = np.minimum(np.abs(px[:, 0] - hue), 180 - np.abs(px[:, 0] - hue))
    v = px[(dh <= GRASS_HUE_TOL) & (px[:, 1] >= GRASS_S_MIN), 2]
    v_max = int(min(255, np.percentile(v, GRASS_V_PCTL) + GRASS_V_MARGIN)) if len(v) else 255
    return hue, v_max


# ============================================================
# 2. Cechy koloru
# ============================================================
def _region_hist(bgr, hsv, grass):
    grass_hue, grass_v_max = grass
    h = hsv[:, :, 0].astype(int)
    s = hsv[:, :, 1]
    dh = np.minimum(np.abs(h - grass_hue), 180 - np.abs(h - grass_hue))
    grassy = (dh <= GRASS_HUE_TOL) & (s >= GRASS_S_MIN)
    bright = grassy & (hsv[:, :, 2] > grass_v_max) & (s >= GRASS_BRIGHT_S_MIN)
    if bright.mean() >= GRASS_BRIGHT_FRAC:
        grassy &= ~bright
    keep = ~grassy
    n = int(keep.sum())
    if n < MIN_PIXELS:
        return None, n
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[keep].astype(np.float32)
    L, a, b = lab[:, 0], lab[:, 1], lab[:, 2]
    # a,b w OpenCV: 128 = neutralny; zakres istotny ~ 128 +/- 64
    ai = np.clip(((a - 64) / 128 * AB_BINS).astype(int), 0, AB_BINS - 1)
    bi = np.clip(((b - 64) / 128 * AB_BINS).astype(int), 0, AB_BINS - 1)
    ab = np.bincount(ai * AB_BINS + bi, minlength=AB_BINS * AB_BINS).astype(np.float32)
    li = np.clip((L / 256 * L_BINS).astype(int), 0, L_BINS - 1)
    lh = np.bincount(li, minlength=L_BINS).astype(np.float32)
    v = np.concatenate([ab / n, 0.5 * lh / n])
    return v, n


FEAT_DIM = AB_BINS * AB_BINS + L_BINS


def crop_feature(img, x, y, w, h, grass):
    H, W = img.shape[:2]
    x1 = int(round(x + w * CROP_X[0])); x2 = int(round(x + w * CROP_X[1]))
    x1 = max(0, x1); x2 = min(W, max(x1 + 1, x2))
    parts = []
    npx = 0
    for (ya, yb), wt in ((TORSO_Y, 1.0), (SHORTS_Y, SHORTS_WEIGHT)):
        y1 = max(0, int(round(y + h * ya))); y2 = min(H, int(round(y + h * yb)))
        if y2 - y1 < 2 or x2 - x1 < 2:
            return None
        bgr = img[y1:y2, x1:x2]
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        v, n = _region_hist(bgr, hsv, grass)
        if v is None:
            if wt == 1.0:
                return None          # bez koszulki nie klasyfikujemy
            v = np.zeros(FEAT_DIM, np.float32)
        parts.append(wt * v)
        npx += n
    # sqrt -> odleglosc euklidesowa ~ odleglosc Hellingera miedzy histogramami
    return np.sqrt(np.concatenate(parts)).astype(np.float32)


def features_for_frame(img, rows, grass):
    out = []
    for r in rows:
        out.append(crop_feature(img, r[0], r[1], r[2], r[3], grass))
    return out


# ============================================================
# 3. Uczenie druzyn
# ============================================================
def learn_teams(video, df, grass, n_frames, k, seed=0):
    frames = np.array(sorted(df["frame"].unique()))
    pick = set(frames[np.linspace(0, len(frames) - 1, min(n_frames, len(frames))).astype(int)].tolist())
    by_frame = {f: g for f, g in df[df["frame"].isin(pick)].groupby("frame")}
    feats = []
    for fi, img in iter_frames(video, wanted=pick):
        g = by_frame.get(fi)
        if g is None:
            continue
        for v in features_for_frame(img, g[["x", "y", "w", "h"]].to_numpy(float), grass):
            if v is not None:
                feats.append(v)
    X = np.array(feats)
    if len(X) < 50:
        raise SystemExit(f"Za malo probek do uczenia ({len(X)}). Sprawdz wideo/MOT i --frame-offset.")
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
    counts = np.bincount(km.labels_, minlength=k)
    order = np.argsort(-counts)

    # Ziarna druzyn:
    #   A = najliczniejszy klaster,
    #   B = najliczniejszy klaster WYRAZNIE rozny od A (> SEED_FAR_RATIO * max odleglosci od A).
    # Pozostale klastry dolaczaja do A/B, jesli sa blizej niz MERGE_RATIO * d(A,B)
    # (ta sama koszulka w innym swietle / z numerem / w cieniu). Reszta = "inny".
    C = km.cluster_centers_
    D = np.linalg.norm(C[:, None, :] - C[None, :, :], axis=2)
    a = int(order[0])
    far = D[a].max()
    cand = [int(c) for c in order[1:] if D[a, c] > SEED_FAR_RATIO * far]
    if not cand:
        raise SystemExit("Nie udalo sie znalezc dwoch roznych kolorow druzyn.")
    b = cand[0]
    dab = D[a, b]
    team_groups = [[a], [b]]
    other_groups = []
    for c in order:
        c = int(c)
        if c in (a, b):
            continue
        da, db = D[a, c], D[b, c]
        if min(da, db) < MERGE_RATIO * dab:
            team_groups[0 if da < db else 1].append(c)
        else:
            other_groups.append([c])
    groups = team_groups + other_groups
    share = [counts[gr].sum() / counts.sum() for gr in team_groups]
    if min(share) < MIN_TEAM_SHARE:
        print(f"  UWAGA: druga druzyna ma tylko {min(share):.1%} probek — wynik moze byc niepewny.")

    lab_of = np.full(k, -1)
    for t, gr in enumerate(team_groups):
        lab_of[gr] = t
    sample_team = lab_of[km.labels_]

    # Kazdy klaster to osobny wzorzec (druzyna moze miec kilka odcieni).
    # Prog odrzucenia per klaster: percentyl odleglosci jego wlasnych probek.
    thr = np.zeros(k)
    for c in range(k):
        d = np.linalg.norm(X[km.labels_ == c] - C[c], axis=1)
        thr[c] = float(np.percentile(d, REJECT_PCTL)) if len(d) else 0.0

    model = dict(
        grass=(int(grass[0]), int(grass[1])),
        centers=C, center_team=lab_of, thr=thr,
        n_samples=int(len(X)),
        cluster_sizes=[int(counts[gr].sum()) for gr in groups],
        team_share=[float(s) for s in share],
    )
    return model, X, sample_team


# ============================================================
# 4. Klasyfikacja kazdej detekcji
# ============================================================
def classify_vec(V, model):
    """V: (n,d) -> raw label (0/1/-1), pewnosc (0..1)."""
    C, ct, thr = model["centers"], model["center_team"], model["thr"]
    d = np.linalg.norm(V[:, None, :] - C[None, :, :], axis=2)  # (n,k)
    near = np.argmin(d, axis=1)
    rows = np.arange(len(V))
    dnear = d[rows, near]
    lab = ct[near].copy()                                      # -1 gdy najblizej "innego"
    # odleglosc do najblizszego wzorca PRZECIWNEJ druzyny
    dA = np.where(ct == 0, 0, np.inf)[None, :] + d
    dB = np.where(ct == 1, 0, np.inf)[None, :] + d
    dA, dB = dA.min(axis=1), dB.min(axis=1)
    dopp = np.where(lab == 0, dB, dA)
    margin = (dopp - dnear) / np.maximum(dopp, 1e-6)
    reject = (lab < 0) | (dnear > thr[near]) | (margin < MARGIN_MIN)
    lab[reject] = -1
    conf = np.clip(margin, 0, 1)
    conf[reject] = 0.0
    return lab, conf


def classify_all(video, df, model, max_frame=None):
    n = len(df)
    raw = np.full(n, -1, dtype=int)
    conf = np.zeros(n, dtype=np.float32)
    color_acc = {0: np.zeros(3), 1: np.zeros(3)}
    color_n = {0: 0, 1: 0}
    idx_by_frame = df.groupby("frame").indices
    boxes = df[["x", "y", "w", "h"]].to_numpy(float)
    total = int(df["frame"].max()) if max_frame is None else max_frame
    first = int(df["frame"].min())
    t0 = time.time()
    for fi, img in iter_frames(video, max_frame=total, start=first):
        ix = idx_by_frame.get(fi)
        if ix is None:
            continue
        feats = features_for_frame(img, boxes[ix], model["grass"])
        ok = [j for j, v in enumerate(feats) if v is not None]
        if ok:
            V = np.stack([feats[j] for j in ok])
            lab, c = classify_vec(V, model)
            raw[ix[ok]] = lab
            conf[ix[ok]] = c
            # sredni kolor koszulki (do wizualizacji), z co 10-tej klatki
            if fi % 10 == 0:
                for j, l in zip(ok, lab):
                    if l < 0:
                        continue
                    x, y, w, h = boxes[ix[j]].astype(int)
                    roi = img[max(0, y + int(h * .2)):max(0, y + int(h * .45)), max(0, x + w // 4):max(0, x + 3 * w // 4)]
                    if roi.size:
                        color_acc[l] += roi.reshape(-1, 3).mean(0); color_n[l] += 1
        if fi % 1000 == 0 and fi > first:
            el = time.time() - t0
            print(f"    klatka {fi}/{total}  ({(fi - first) / max(el, 1e-6):.0f} kl/s)", flush=True)
    colors = {t: (color_acc[t] / max(1, color_n[t])).astype(int).tolist() for t in (0, 1)}
    return raw, conf, colors


# ============================================================
# 5. Wygladzanie w czasie wzdluz tracku
# ============================================================
def smooth_tracks(df, raw, conf, half_window, min_support):
    team = np.full(len(df), -1, dtype=int)
    tconf = np.zeros(len(df), dtype=np.float32)
    for _, ix in df.groupby("id").indices.items():
        ix = ix[np.argsort(df["frame"].to_numpy()[ix])]
        fr = df["frame"].to_numpy()[ix]
        r = raw[ix]; c = conf[ix]
        # glosy wazone pewnoscia (+ maly glos za samo przypisanie)
        wA = np.where(r == 0, 0.25 + c, 0.0)
        wB = np.where(r == 1, 0.25 + c, 0.0)
        wO = np.where(r == -1, 0.25, 0.0)
        cA, cB, cO = (np.concatenate([[0], np.cumsum(w)]) for w in (wA, wB, wO))
        lo = np.searchsorted(fr, fr - half_window, side="left")
        hi = np.searchsorted(fr, fr + half_window, side="right")
        sA = cA[hi] - cA[lo]; sB = cB[hi] - cB[lo]; sO = cO[hi] - cO[lo]
        tot = sA + sB + sO + 1e-9
        out = np.full(len(ix), -1)
        out[(sA / tot >= min_support) & (sA > sB)] = 0
        out[(sB / tot >= min_support) & (sB > sA)] = 1
        team[ix] = out
        tconf[ix] = np.maximum(sA, sB) / tot
    return team, tconf


# ============================================================
# 6. Kontrola liczebnosci
# ============================================================
def enforce_max_per_team(df, team, tconf, max_per_team):
    team = team.copy()
    fixed = 0
    fr = df["frame"].to_numpy()
    for t in (0, 1):
        m = team == t
        s = pd.Series(np.where(m)[0]).groupby(fr[m]).apply(list)
        for _, ixs in s.items():
            if len(ixs) > max_per_team:
                ixs = np.array(ixs)
                drop = ixs[np.argsort(tconf[ixs])[: len(ixs) - max_per_team]]
                team[drop] = -1
                fixed += len(drop)
    return team, fixed


# ============================================================
# Kolory: nazwa + wyrazisty kolor ramki
# ============================================================
def _hsv_of(bgr):
    return cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0, 0].astype(int)


def color_name(bgr):
    h, s, v = _hsv_of(bgr)
    if s < 45:
        return "bialy" if v > 140 else ("czarny" if v < 70 else "szary")
    if h < 9 or h >= 165:
        return "czerwony"
    if h < 20:
        return "pomaranczowy"
    if h < 34:
        return "zolty"
    if h < 85:
        return "zielony"
    if h < 130:
        return "niebieski"
    return "fioletowy/rozowy"


def display_color(bgr):
    h, s, v = _hsv_of(bgr)
    if s < 45:
        return (245, 245, 245)
    out = cv2.cvtColor(np.uint8([[[h, 230, max(v, 210)]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return tuple(int(c) for c in out)


# ============================================================
# 7. Wideo podgladu
# ============================================================
def render_preview(video, df, team, raw, colors, out_path, start_s=0.0, seconds=60.0, show_raw=False,
                   last_frame=None):
    info = video_info(video)
    fps = info["fps"]
    f0 = int(start_s * fps)
    end = info["frames"] - 1 if last_frame is None else min(info["frames"] - 1, last_frame)
    f1 = min(end, f0 + int(seconds * fps)) if seconds > 0 else end
    idx_by_frame = df.groupby("frame").indices
    boxes = df[["x", "y", "w", "h"]].to_numpy(float).astype(int)
    ids = df["id"].to_numpy()
    col = {0: display_color(colors[0]), 1: display_color(colors[1]), -1: (120, 120, 120)}
    names = {0: f"A ({color_name(colors[0])})", 1: f"B ({color_name(colors[1])})", -1: "inny"}
    # klatki ida prosto do ffmpeg (H.264, jedno kodowanie); bez ffmpeg — mp4v z OpenCV
    ff = ffmpeg_exe()
    if ff:
        enc = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                "-s", f"{info['w']}x{info['h']}", "-r", f"{fps}", "-i", "-",
                                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26", "-preset", "veryfast",
                                out_path], stdin=subprocess.PIPE)
        write = lambda im: enc.stdin.write(im.tobytes())
    else:
        wr = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (info["w"], info["h"]))
        write = wr.write
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    fi = f0
    while fi <= f1:
        ok, img = cap.read()
        if not ok:
            break
        ix = idx_by_frame.get(fi, [])
        cnt = {0: 0, 1: 0, -1: 0}
        for j in ix:
            x, y, w, h = boxes[j]
            t = int(team[j]); cnt[t] += 1
            thick = 2 if t >= 0 else 1
            # czarny kontur pod ramka, zeby bbox w kolorze bialej koszulki byl widoczny
            cv2.rectangle(img, (x - 1, y - 1), (x + w + 1, y + h + 1), (0, 0, 0), thick + 2)
            cv2.rectangle(img, (x, y), (x + w, y + h), col[t], thick)
            label = f"{ids[j]}" + ("" if t >= 0 else "?")
            if show_raw and raw[j] != t:
                label += f"/{TEAM_NAMES[int(raw[j])]}"
            cv2.putText(img, label, (x, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
            cv2.putText(img, label, (x, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col[t], 1)
        # legenda
        H = info["h"]
        cv2.rectangle(img, (10, H - 95), (400, H - 10), (0, 0, 0), -1)
        for k, t in enumerate((0, 1, -1)):
            yy = H - 72 + k * 26
            cv2.rectangle(img, (20, yy - 14), (40, yy + 4), col[t], -1)
            cv2.putText(img, f"{names[t]}: {cnt[t]}", (50, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(img, f"frame {fi}", (270, H - 72), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        write(img)
        fi += 1
    cap.release()
    if ff:
        enc.stdin.close(); enc.wait()
    else:
        wr.release()
    return out_path


# ============================================================
# Raport
# ============================================================
def report(df, team, raw, n_fixed, model, colors):
    fr = df["frame"].to_numpy()
    per = pd.DataFrame({"f": fr, "t": team})
    c = per.groupby("f")["t"].agg(a=lambda s: (s == 0).sum(), b=lambda s: (s == 1).sum(), o=lambda s: (s == -1).sum())
    # stabilnosc: ile tracków zmienia druzyne (po wygladzeniu)
    flips = 0; tracks_assigned = 0
    for _, ix in df.groupby("id").indices.items():
        tt = team[ix][np.argsort(fr[ix])]
        tt = tt[tt >= 0]
        if len(tt):
            tracks_assigned += 1
            flips += int((np.diff(tt) != 0).any())
    r = dict(
        detections=int(len(df)),
        tracks=int(df["id"].nunique()),
        share_team_A=float((team == 0).mean()),
        share_team_B=float((team == 1).mean()),
        share_unknown=float((team == -1).mean()),
        share_unknown_raw=float((raw == -1).mean()),
        mean_per_frame=dict(A=float(c["a"].mean()), B=float(c["b"].mean()), inny=float(c["o"].mean())),
        frames_team_over_11=dict(A=float((c["a"] > MAX_PER_TEAM).mean()), B=float((c["b"] > MAX_PER_TEAM).mean())),
        demoted_by_max_per_team=int(n_fixed),
        tracks_with_team_change=int(flips),
        tracks_with_team=int(tracks_assigned),
        grass_hue=model["grass"][0],
        grass_v_max=model["grass"][1],
        team_color_bgr=dict(A=colors[0], B=colors[1]),
        team_color_name=dict(A=color_name(colors[0]), B=color_name(colors[1])),
        learning=dict(samples=model["n_samples"], cluster_sizes=model["cluster_sizes"], team_share=model["team_share"]),
    )
    return r


# ============================================================
# MAIN
# ============================================================
def main():
    ap = argparse.ArgumentParser(description="Przypisanie zawodnikow do druzyn (wideo + MOT).")
    ap.add_argument("--video", required=True)
    ap.add_argument("--mot", required=True)
    ap.add_argument("--out", default="wyniki")
    ap.add_argument("--frame-offset", type=int, default=0, help="dodawane do numeru klatki MOT (MOT od 1 -> -1)")
    ap.add_argument("--max-frame", type=int, default=None, help="przetwarzaj tylko do tej klatki (testy)")
    ap.add_argument("--start", type=float, default=0.0, help="poczatek analizowanego fragmentu (sekundy)")
    ap.add_argument("--duration", type=float, default=0.0, help="dlugosc fragmentu w sekundach (0 = do konca)")
    ap.add_argument("--sample-frames", type=int, default=SAMPLE_FRAMES)
    ap.add_argument("--k", type=int, default=K_CLUSTERS)
    ap.add_argument("--window", type=int, default=SMOOTH_HALF_WINDOW)
    ap.add_argument("--preview-seconds", type=float, default=60.0, help="dlugosc wideo podgladu; 0 = caly film; -1 = bez wideo")
    ap.add_argument("--preview-start", type=float, default=None, help="poczatek podgladu w sekundach (domyslnie = --start)")
    ap.add_argument("--show-raw", action="store_true", help="na podgladzie pokaz surowa klasyfikacje, gdy rozni sie od wygladzonej")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    info = video_info(args.video)
    print(f"Wideo: {info['frames']} klatek, {info['fps']:.2f} fps, {info['w']}x{info['h']}")
    df = load_mot(args.mot, args.frame_offset)
    if args.max_frame is not None:
        df = df[df["frame"] <= args.max_frame].reset_index(drop=True)
    f_start = int(round(args.start * info["fps"]))
    f_end = f_start + int(round(args.duration * info["fps"])) - 1 if args.duration > 0 else None
    if f_start > 0 or f_end is not None:
        keep = df["frame"] >= f_start
        if f_end is not None:
            keep &= df["frame"] <= f_end
        df = df[keep].reset_index(drop=True)
        print(f"Fragment: klatki {f_start}..{f_end if f_end is not None else 'koniec'} "
              f"({args.start / 60:.1f} min + {args.duration / 60:.1f} min)")
        if df.empty:
            raise SystemExit("Brak detekcji MOT w wybranym fragmencie.")
    print(f"MOT: {len(df)} detekcji, {df['id'].nunique()} ID, klatki {df['frame'].min()}..{df['frame'].max()}")
    if df["frame"].max() >= info["frames"]:
        print("  UWAGA: MOT wychodzi poza dlugosc wideo — sprawdz --frame-offset.")

    print("[1/6] Model trawy...")
    grass = learn_grass(args.video, total=min(info["frames"], int(df["frame"].max()) + 1),
                            first=int(df["frame"].min()))
    print(f"  dominujacy odcien boiska H={grass[0]}, jasnosc trawy do V={grass[1]}")

    print("[2/6] Uczenie kolorow druzyn...")
    model, X, st = learn_teams(args.video, df, grass, args.sample_frames, args.k)
    print(f"  probek: {model['n_samples']}, klastry (licznosc): {model['cluster_sizes']}, udzial druzyn: "
          f"{model['team_share'][0]:.1%} / {model['team_share'][1]:.1%}")

    print("[3/6] Klasyfikacja wszystkich detekcji...")
    raw, conf, colors = classify_all(args.video, df, model, args.max_frame)

    print("[4/6] Wygladzanie wzdluz trackow...")
    team, tconf = smooth_tracks(df, raw, conf, args.window, SMOOTH_MIN_SUPPORT)

    print("[5/6] Kontrola liczebnosci...")
    team, n_fixed = enforce_max_per_team(df, team, tconf, MAX_PER_TEAM)

    out = df.copy()
    out["team"] = team
    mot_out = os.path.join(args.out, "MOT_with_team.txt")
    out["frame"] = out["frame"] - args.frame_offset
    out.to_csv(mot_out, header=False, index=False)
    det_out = os.path.join(args.out, "team_detections.csv")
    pd.DataFrame({"frame": out["frame"], "id": out["id"], "team": team, "team_raw": raw,
                  "conf": np.round(tconf, 3)}).to_csv(det_out, index=False)

    rep = report(df, team, raw, n_fixed, model, colors)
    rep["fragment"] = dict(start_s=args.start, duration_s=args.duration, fps=info["fps"],
                           first_frame=int(df["frame"].min()), last_frame=int(df["frame"].max()))
    with open(os.path.join(args.out, "teams_report.json"), "w") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print(json.dumps(rep, indent=2, ensure_ascii=False))

    if args.preview_seconds >= 0:
        print("[6/6] Wideo podgladu...")
        pstart = args.start if args.preview_start is None else args.preview_start
        p = render_preview(args.video, df, team, raw, colors, os.path.join(args.out, "teams_preview.mp4"),
                           pstart, args.preview_seconds, args.show_raw, last_frame=int(df["frame"].max()))
        print("  zapisano:", p)
    print(f"Gotowe w {time.time() - t0:.0f} s. Wyniki w: {args.out}")


if __name__ == "__main__":
    main()
