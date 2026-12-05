"""
tozsamosci.py — menedzer tozsamosci, poziom 1: sklejanie krotkich przerw w torach zawodnikow.

Tracker gubi zawodnika na chwile (zaslonięcie, slaba detekcja) i nadaje mu nowe ID. Tu laczymy
kawalki torow w tozsamosci (gid), gdy zawodnik pojawia sie tam, gdzie zniknal. Cel docelowy:
statystyki per zawodnik, wiec wolimy NIE polaczyc niz polaczyc zle.

Czyta wynik teams.py (MOT_with_team.txt) i niczego w nim nie zmienia. `id` z trackera zostaje,
dochodzi tylko kolumna gid w osobnym pliku.

Etapy:
  1. Kawalki — track trackera ciety tam, gdzie zmienia sie druzyna (A<->B; zamiana ID w trackerze)
     albo pozycja (A/B) skacze bardziej, niz zawodnik moze przebiec (zamiana ID w tej samej druzynie).
     Pojedyncze detekcje "inny" w srodku tracku (np. obciete przez limit 11) nie tna kawalka.
  2. Ruch kamery — przesuniecie obrazu miedzy klatkami = mediana ruchu wszystkich ramek widocznych
     w obu klatkach. Pozycje liczone we wspolrzednych "panoramy" (po odjeciu ruchu kamery).
  3. Kandydaci — koniec kawalka i -> poczatek kawalka j: ta sama druzyna (A/B), j zaczyna sie po
     koncu i, przerwa <= MAX_GAP_S, oba kawalki >= MIN_PIECE detekcji, podobna wielkosc ramki.
     Koszt = odleglosc przewidywanych pozycji (i do przodu, j do tylu, spotkanie w polowie
     przerwy) / promien rosnacy z dlugoscia przerwy. Kandydat tylko przy koszcie <= 1.
  4. Przydzial globalny (algorytm wegierski) osobno dla kazdej druzyny.
  5. Ostroznosc — polaczenie odrzucone jako "niejednoznaczne", gdy inny kandydat (dla tego konca
     albo tego poczatku) jest prawie tak dobry. Takie przypadki zostaja osobnymi tozsamosciami.
  6. Niezmienniki — sprawdzane przed zapisem; blad = nic nie zapisujemy.

  7. Poziom 2 (dluzsze przerwy, 2-30 s) — laczy cale lancuchy z poziomu 1 (>= 1 s), gdy zawodnik
     pojawia sie blisko miejsca, w ktorym zniknal (tracker gubi go w tloku albo na chwile za kadrem).
     Promien rosnie z przerwa, ale najwyzej do R2_MAX_H wysokosci; ta sama ostroznosc co w kroku 5.
     Kandydatami sa tylko lancuchy, ktore juz sie skonczyly (eliminacja: zawodnik widoczny w tym
     czasie pod innym numerem nie moze byc tym, ktory wraca). Nie laczymy w tloku (> MAX_TLOK2)
     ani gdy koniec/poczatek kawalka ma koszulke rywala (obcy_kolor >= MAX_OBCY2).

  8. Mury i zbitki — stale fragmenty (mur przy rzucie wolnym, tlok w polu karnym przy roznym):
     >= MUR_MIN_N zawodnikow stoi gesto (sasiad blizej niz MUR_DIST_H wysokosci) przez >= MUR_MIN_S.
     Tracker myli tam numery (zamiany ID w tlumie). Polaczenia, ktorych koniec albo poczatek lezy w murze,
     robimy tylko wtedy, gdy na koncu i poczatku toru nie widac koszulki rywala (obcy_kolor < MUR_MAX_OBCY).
     Pierwsza wersja (11.2026) blokowala wszystko w murze — oceny czlowieka na stal10minut: z 7
     zablokowanych 4 "ta sama osoba", 3 "nie wiem" (te 3 mialy koszulke rywala >= 30%), 0 "rozne osoby".
  9. Oceny czlowieka (etykiety/tozsamosci.csv) — "ta sama osoba" wymusza polaczenie, "rozne osoby"
     je blokuje. decyzja_systemu = co zdecydowal program, status = wynik koncowy po ocenach.

Kawalki druzyny "inny" (bramkarze, sedziowie) nie sa laczone — kazdy ma wlasny gid.

Uzycie:
  python tozsamosci.py --res analizy/<analiza>      (wyniki: <res>/tozsamosci/)

Wyniki:
  MOT_with_gid.txt   — MOT_with_team.txt (te same wiersze, ta sama kolejnosc) + kolumna gid
  kawalki.csv        — kawalek: id trackera, klatki, druzyna, gid
  polaczenia.csv     — kazde polaczenie i kazdy odrzucony kandydat (koszty, powod, decyzja systemu)
  mury.csv           — wykryte mury / zbitki (klatki, liczba zawodnikow)
  raport.json        — liczby przed/po, parametry
  podglad/           — paski i klipy "moment laczenia" dla app.py (tworzone na zadanie)
"""

import argparse
import json
import os
import subprocess
import threading
from functools import lru_cache

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from ..druzyny.dane import MOT_TEAM, fps_analizy, wczytaj_mot_z_druzyna

TEAM_NAMES = {0: "A", 1: "B", -1: "inny"}
BOX_COL = {0: (255, 220, 120), 1: (0, 200, 255), -1: (128, 128, 128)}
COL_PRZED, COL_PO = (0, 0, 255), (0, 220, 0)

MAX_GAP_S = 2.0       # najdluzsza laczona przerwa
MIN_PIECE = 5         # krotsze kawalki nie sa laczone (za malo, by ocenic ruch)
VMAX_HS = 6.0         # max predkosc zawodnika w wysokosciach/s (~10 m/s)
JUMP_H = 1.0          # skok w tracku > JUMP_H + VMAX*dt wysokosci = zamiana ID -> ciecie
R0_H = 0.6            # promien dopasowania przy przerwie ~0 (wysokosci zawodnika)
R_PER_S = 1.5         # przyrost promienia na sekunde przerwy (zmiana kierunku, blad kamery)
SIZE_RATIO = 1.5      # max stosunek wysokosci ramki przed/po
END_N = 10            # z ilu skrajnych detekcji liczymy pozycje, predkosc i wysokosc
AMBIG_K, AMBIG_ADD = 2.0, 0.15   # konkurent z kosztem < K*koszt + ADD = niejednoznaczne
# --- poziom 2 ---
MAX_GAP2_S = 30.0     # najdluzsza przerwa na poziomie 2
MIN_CHAIN_S = 1.0     # krotsze lancuchy nie sa laczone na poziomie 2
R2_0_H = 1.5          # promien przy przerwie ~2 s (wysokosci zawodnika)...
R2_PER_S = 0.5        # ...rosnie o tyle na sekunde...
R2_MAX_H = 6.0        # ...ale najwyzej do tylu (~11 m)
EDGE_N = 15           # ile skrajnych detekcji sprawdzamy w kolumnie obcy_kolor
MAX_TLOK2 = 3         # poziom 2: przy wiekszym tloku (innych zawodnikow blizej niz 1 wys.) nie laczymy
MAX_OBCY2 = 0.3       # poziom 2: koszulka rywala na koncu/poczatku kawalka w >= tylu detekcjach = nie laczymy
# --- mury / zbitki (stale fragmenty) ---
MUR_DIST_H = 0.9      # zawodnicy blizej niz tyle wysokosci = ta sama grupa
MUR_MIN_N = 6         # grupa tylu i wiecej osob...
MUR_MIN_S = 3.0       # ...przez co najmniej tyle sekund = mur / zbitka (krotsze przerwy < 1 s wypelniane)
MUR_STEP = 3          # co ile klatek liczymy grupy
MUR_MAX_OBCY = 0.3    # w murze laczymy tylko, gdy koszulka rywala na koncu/poczatku toru < tyle


# ============================================================
# Wczytanie
# ============================================================
def load(res):
    raw, m = wczytaj_mot_z_druzyna(res, surowy=True)
    m["px"] = m["x"] + m["w"] / 2          # srodek stop
    m["py"] = m["y"] + m["h"]
    return raw, m, fps_analizy(res)


# ============================================================
# 2. Ruch kamery
# ============================================================
def camera_offset(m):
    """Skumulowane przesuniecie obrazu (dx, dy) na klatke; pozycja w panoramie = piksel - offset."""
    a = m[["frame", "id", "px", "py"]]
    b = a.assign(frame=a["frame"] - 1)
    j = a.merge(b, on=["frame", "id"], suffixes=("", "_n"))
    d = j.assign(dx=j["px_n"] - j["px"], dy=j["py_n"] - j["py"]).groupby("frame")[["dx", "dy"]].median()
    frames = np.arange(int(m["frame"].min()), int(m["frame"].max()) + 1)
    d = d.reindex(frames, fill_value=0.0)
    # przesuniecie z klatki f na f+1 dodajemy do offsetu klatki f+1
    off = pd.DataFrame({"cx": np.r_[0.0, np.cumsum(d["dx"].to_numpy()[:-1])],
                        "cy": np.r_[0.0, np.cumsum(d["dy"].to_numpy()[:-1])]}, index=frames)
    step = np.hypot(d["dx"], d["dy"])
    return off, dict(median_px_na_klatke=round(float(step.median()), 2),
                     p95_px_na_klatke=round(float(step.quantile(0.95)), 2))


# ============================================================
# 1. Kawalki
# ============================================================
def split_pieces(m, fps):
    """Kolumna piece: track trackera pociety na zmianie druzyny A<->B i na skoku pozycji."""
    m = m.sort_values(["id", "frame"])
    t = m["team"].where(m["team"] >= 0)
    tf = t.groupby(m["id"]).transform(lambda s: s.ffill().bfill())
    new_id = m["id"].ne(m["id"].shift())
    prev = tf.shift()
    team_sw = ~new_id & tf.notna() & prev.notna() & tf.ne(prev)
    dt = m["frame"].diff()
    dist = np.hypot(m["X"].diff(), m["Y"].diff()) / m["h"]
    # tylko miedzy detekcjami A/B: u "innych" (lawka, sedzia) ramka czesto zmienia wysokosc i punkt stop skacze
    ab = (m["team"] >= 0) & (m["team"].shift() >= 0)
    jump = ~new_id & ~team_sw & ab & (dist > JUMP_H + VMAX_HS / fps * dt)
    m = m.assign(piece=(new_id | team_sw | jump).cumsum() - 1, team_p=tf.fillna(-1).astype(int))
    return m, dict(ciecia_zmiana_druzyny=int(team_sw.sum()), ciecia_skok_pozycji=int(jump.sum()))


def _edge(g, fps, tail):
    """Pozycja, predkosc (px/klatke, panorama) i wysokosc na koncu (tail) albo poczatku kawalka."""
    g = g.tail(END_N) if tail else g.head(END_N)
    f, X, Y = g["frame"].to_numpy(float), g["X"].to_numpy(), g["Y"].to_numpy()
    h = float(np.median(g["h"]))
    if len(g) >= 3 and f[-1] > f[0]:
        vx, vy = np.polyfit(f, X, 1)[0], np.polyfit(f, Y, 1)[0]
    else:
        vx = vy = 0.0
    vmax = VMAX_HS / fps * h
    s = np.hypot(vx, vy)
    if s > vmax:
        vx, vy = vx * vmax / s, vy * vmax / s
    i = -1 if tail else 0
    return X[i], Y[i], vx, vy, h


def piece_table(m, fps):
    rows = []
    for p, g in m.groupby("piece", sort=False):
        ex, ey, evx, evy, eh = _edge(g, fps, True)
        sx, sy, svx, svy, sh = _edge(g, fps, False)
        rows.append(dict(piece=p, id=int(g["id"].iat[0]), team=int(g["team_p"].iat[0]),
                         f0=int(g["frame"].iat[0]), f1=int(g["frame"].iat[-1]), n=len(g),
                         ex=ex, ey=ey, evx=evx, evy=evy, eh=eh, sx=sx, sy=sy, svx=svx, svy=svy, sh=sh))
    return pd.DataFrame(rows).set_index("piece")


# ============================================================
# 3-5. Kandydaci, przydzial, ostroznosc
# ============================================================
def link_costs(P, fps):
    """Wszystkie dopuszczalne pary (koniec i, poczatek j) z kosztem <= 1."""
    max_gap = int(round(MAX_GAP_S * fps))
    out = []
    for t in (0, 1):
        Q = P[(P["team"] == t) & (P["n"] >= MIN_PIECE)]
        if len(Q) < 2:
            continue
        idx = Q.index.to_numpy()
        f0, f1 = Q["f0"].to_numpy(), Q["f1"].to_numpy()
        for a, i in enumerate(idx):
            e = Q.loc[i]
            js = np.where((f0 > f1[a]) & (f0 - f1[a] <= max_gap))[0]
            for b in js:
                s = Q.loc[idx[b]]
                g = float(s["f0"] - e["f1"])
                if max(e["eh"], s["sh"]) / min(e["eh"], s["sh"]) > SIZE_RATIO:
                    continue
                pex, pey = e["ex"] + e["evx"] * g / 2, e["ey"] + e["evy"] * g / 2
                psx, psy = s["sx"] - s["svx"] * g / 2, s["sy"] - s["svy"] * g / 2
                hm = (e["eh"] + s["sh"]) / 2
                d = float(np.hypot(pex - psx, pey - psy) / hm)
                r = R0_H + R_PER_S * g / fps
                if d <= r:
                    out.append(dict(team=t, i=i, j=int(idx[b]), gap=int(g), odl_h=round(d, 2),
                                    promien_h=round(r, 2), koszt=round(d / r, 3)))
    return pd.DataFrame(out, columns=["team", "i", "j", "gap", "odl_h", "promien_h", "koszt"])


def assign(C):
    """Przydzial wegierski per druzyna + odrzucenie niejednoznacznych. Zwraca C z kolumnami
    status ('polaczone' / 'niejednoznaczne' / '') i konkurent (najlepszy inny koszt)."""
    C = C.copy()
    C["status"] = ""
    C["powod"] = ""
    C["konkurent"] = np.nan
    for t, G in C.groupby("team"):
        ends, starts = sorted(G["i"].unique()), sorted(G["j"].unique())
        ri = {p: k for k, p in enumerate(ends)}
        cj = {p: k for k, p in enumerate(starts)}
        BIG = 1e6
        M = np.full((len(ends), len(starts) + len(ends)), BIG)
        M[np.arange(len(ends)), len(starts) + np.arange(len(ends))] = 1.0   # "nie lacz"
        for r in G.itertuples():
            M[ri[r.i], cj[r.j]] = r.koszt
        rows, cols = linear_sum_assignment(M)
        chosen = {(ends[r], starts[c]) for r, c in zip(rows, cols) if c < len(starts) and M[r, c] < BIG}
        for k, r in zip(G.index, G.itertuples()):
            alt = G[((G["i"] == r.i) & (G["j"] != r.j)) | ((G["j"] == r.j) & (G["i"] != r.i))]["koszt"]
            C.at[k, "konkurent"] = alt.min() if len(alt) else np.nan
            if (r.i, r.j) in chosen:
                amb = len(alt) and alt.min() < AMBIG_K * r.koszt + AMBIG_ADD
                C.at[k, "status"] = "niejednoznaczne" if amb else "polaczone"
                C.at[k, "powod"] = "inny kandydat prawie tak samo dobry" if amb else ""
    # konce bez polaczenia: najlepszy kandydat jako niejednoznaczny (do obejrzenia, nie laczymy)
    linked_i = set(C.loc[C["status"] == "polaczone", "i"])
    linked_j = set(C.loc[C["status"] == "polaczone", "j"])
    for i, G in C[~C["i"].isin(linked_i) & ~C["j"].isin(linked_j)].groupby("i"):
        if not (G["status"] == "niejednoznaczne").any():
            k = G["koszt"].idxmin()
            C.at[k, "status"] = "niejednoznaczne"
            C.at[k, "powod"] = "kandydat zajety przez lepsze polaczenie"
    return C


def crowding(m, P, C):
    """Ilu innych zawodnikow (dowolna druzyna) stoi blizej niz 1 wysokosc od konca i od poczatku
    laczenia (max z obu). Laczenie w tloku latwiej pomylic — do przegladu w pierwszej kolejnosci."""
    by_f = {f: g for f, g in m[m["frame"].isin(set(P["f0"]) | set(P["f1"]))].groupby("frame")}

    def near(p, f):
        g = by_f[f]
        r = g[g["piece"] == p].iloc[0]
        d = np.hypot(g["px"] - r["px"], g["py"] - r["py"]) / r["h"]
        return int(((d < 1.0) & (g["piece"] != p)).sum())
    return [max(near(r.i, P.at[r.i, "f1"]), near(r.j, P.at[r.j, "f0"])) for r in C.itertuples()]


def chain_costs(P, fps):
    """Poziom 2: pary (koniec lancucha c, poczatek lancucha s) z przerwa MAX_GAP_S..MAX_GAP2_S.
    i/j to kawalki (ostatni kawalek c, pierwszy kawalek s), wiec dalej dziala jak poziom 1."""
    Q = P[P["team"] >= 0]
    G = Q.groupby("gid").agg(team=("team", "first"), f0=("f0", "min"), f1=("f1", "max"), n=("n", "sum"))
    G = G[G["n"] >= MIN_CHAIN_S * fps]
    first = Q.sort_values("f0").groupby("gid").head(1).reset_index().set_index("gid")
    last = Q.sort_values("f1").groupby("gid").tail(1).reset_index().set_index("gid")
    lo, hi = MAX_GAP_S * fps, MAX_GAP2_S * fps
    out = []
    for t in (0, 1):
        H = G[G["team"] == t]
        for c, e in H.iterrows():
            le = last.loc[c]
            for sg, r in H[(H["f0"] - e["f1"] > lo) & (H["f0"] - e["f1"] <= hi)].iterrows():
                fs = first.loc[sg]
                if max(le["eh"], fs["sh"]) / min(le["eh"], fs["sh"]) > SIZE_RATIO:
                    continue
                g = float(r["f0"] - e["f1"])
                d = float(np.hypot(le["ex"] - fs["sx"], le["ey"] - fs["sy"]) / ((le["eh"] + fs["sh"]) / 2))
                rr = min(R2_MAX_H, R2_0_H + R2_PER_S * g / fps)
                if d <= rr:
                    out.append(dict(team=t, i=int(le["piece"]), j=int(fs["piece"]), gap=int(g), odl_h=round(d, 2),
                                    promien_h=round(rr, 2), koszt=round(d / rr, 3)))
    return pd.DataFrame(out, columns=["team", "i", "j", "gap", "odl_h", "promien_h", "koszt"])


def edge_colour(m, C, raw_team):
    """Udzial detekcji z koszulka rywala (team_raw z teams.py, przed wygladzeniem) wsrod EDGE_N
    ostatnich detekcji konca i pierwszych detekcji poczatku (max z obu). Wysoki = koniec/poczatek
    kawalka moze lezec juz na innym zawodniku — do przegladu w pierwszej kolejnosci."""
    if raw_team is None:
        return [np.nan] * len(C)
    rt = pd.Series(raw_team, index=m.index)
    by_piece = {p: g.index for p, g in m.groupby("piece")}
    out = []
    for r in C.itertuples():
        e = rt.loc[by_piece[r.i]].tail(EDGE_N)
        s_ = rt.loc[by_piece[r.j]].head(EDGE_N)
        out.append(round(float(max((e == 1 - r.team).mean(), (s_ == 1 - r.team).mean())), 2))
    return out


def detect_walls(m, fps):
    """Mury / zbitki: odcinki, w ktorych >= MUR_MIN_N zawodnikow stoi gesto przez >= MUR_MIN_S.
    Zwraca (tabela odcinkow, {klatka probki: zbior id trackera w grupie}) — tylko probki w murach."""
    from scipy.sparse.csgraph import connected_components
    rows = []
    for f, g in m[m["frame"] % MUR_STEP == 0].groupby("frame"):
        if len(g) < MUR_MIN_N:
            rows.append((f, len(g) and 1, frozenset()))
            continue
        p = g[["px", "py"]].to_numpy()
        d = np.hypot(p[:, None, 0] - p[None, :, 0], p[:, None, 1] - p[None, :, 1]) / np.median(g["h"])
        _, lab = connected_components(d < MUR_DIST_H, directed=False)
        k = np.bincount(lab).argmax()
        rows.append((f, int((lab == k).sum()), frozenset(g["id"].to_numpy()[lab == k].tolist())))
    r = pd.DataFrame(rows, columns=["frame", "n", "ids"])
    cols = ["od_klatki", "do_klatki", "max_osob", "mediana_osob", "klatka_max"]
    if r.empty:
        return pd.DataFrame(columns=cols), {}
    win = max(1, int(round(fps / MUR_STEP)))          # luki < 1 s wypelniamy
    on = pd.Series((r["n"] >= MUR_MIN_N).astype(float)).rolling(win, center=True, min_periods=1).max().to_numpy() > 0
    runs = np.diff(np.r_[0, on.astype(int), 0])
    walls, members = [], {}
    for a, b in zip(np.where(runs == 1)[0], np.where(runs == -1)[0] - 1):
        seg = r.iloc[a:b + 1]
        if (seg["frame"].iat[-1] - seg["frame"].iat[0]) / fps < MUR_MIN_S:
            continue
        walls.append((int(seg["frame"].iat[0]), int(seg["frame"].iat[-1]), int(seg["n"].max()),
                      float(seg["n"].median()), int(seg.loc[seg["n"].idxmax(), "frame"])))
        members.update({int(f): ids for f, ids in zip(seg["frame"], seg["ids"])})
    return pd.DataFrame(walls, columns=cols), members


def in_wall(members, tid, frame, fps):
    """Czy zawodnik (id trackera) jest w murze w okolicy klatki (+/- 1 s)."""
    lo = int(frame - fps) // MUR_STEP * MUR_STEP
    return any(tid in members.get(f, ()) for f in range(lo, int(frame + fps) + 1, MUR_STEP))


def mark_walls(C, P, members, fps):
    """Polaczenia, ktorych koniec albo poczatek lezy w murze i ma koszulke rywala -> niejednoznaczne."""
    if not members:
        return C
    hit = [in_wall(members, P.at[r.i, "id"], P.at[r.i, "f1"], fps) or in_wall(members, P.at[r.j, "id"], P.at[r.j, "f0"], fps)
           for r in C.itertuples()]
    hit = np.array(hit, bool) & (C["status"] == "polaczone").to_numpy() & (C["obcy_kolor"].fillna(0) >= MUR_MAX_OBCY).to_numpy()
    C.loc[hit, "status"] = "niejednoznaczne"
    C.loc[hit, "powod"] = "mur / zbitka + koszulka rywala na koncu toru"
    return C


LINK_KEY = ["koniec_id", "koniec_klatka", "poczatek_id", "poczatek_klatka"]


def apply_human(C, P, res):
    """Oceny czlowieka: "ta sama osoba" -> polaczone, "rozne osoby" -> nie. Konflikty (kawalek z dwoma
    nastepnikami) rozstrzygamy na korzysc oceny czlowieka. Zwraca (C, liczba ocen niepasujacych)."""
    C["decyzja_systemu"] = C["status"]
    C["zrodlo"] = "system"
    C["ocena"] = ""
    path = os.path.join(res, "etykiety", "tozsamosci.csv")
    if not os.path.exists(path):
        return C, 0
    lab = pd.read_csv(path)
    lab = lab[lab["ocena"].isin(["ta sama osoba", "rozne osoby"])]
    key = pd.DataFrame({"koniec_id": P.loc[C["i"], "id"].to_numpy(), "koniec_klatka": P.loc[C["i"], "f1"].to_numpy(),
                        "poczatek_id": P.loc[C["j"], "id"].to_numpy(), "poczatek_klatka": P.loc[C["j"], "f0"].to_numpy()},
                       index=C.index)
    idx = {tuple(int(v) for v in r): k for k, r in zip(key.index, key[LINK_KEY].to_numpy())}
    unmatched = 0
    for r in lab.itertuples():
        k = idx.get(tuple(int(getattr(r, c)) for c in LINK_KEY))
        if k is None:
            unmatched += 1
            continue
        C.at[k, "ocena"] = r.ocena
        C.at[k, "zrodlo"] = "czlowiek"
        yes = r.ocena == "ta sama osoba"
        C.at[k, "status"] = "polaczone" if yes else "niejednoznaczne"   # powod = zawsze powod programu
    # konflikty: kazdy kawalek moze miec najwyzej jednego nastepnika i jednego poprzednika
    order = C[C["status"] == "polaczone"].assign(_h=lambda d: (d["zrodlo"] != "czlowiek").astype(int)) \
        .sort_values(["_h", "poziom", "koszt"])
    used_i, used_j = set(), set()
    for k, r in order.iterrows():
        if r["i"] in used_i or r["j"] in used_j:
            C.at[k, "status"] = "niejednoznaczne"
            C.at[k, "powod"] = "konflikt z ocena czlowieka"
        else:
            used_i.add(r["i"]); used_j.add(r["j"])
    return C, unmatched


def n_identities(P, C, fps, t):
    """Liczba tozsamosci >= 1 s druzyny t przy danym zbiorze polaczen."""
    g = chains(P, C)
    Q = P[P["team"] == t].assign(gid=g)
    return int((Q.groupby("gid")["n"].sum() >= fps).sum())


def chains(P, C):
    """gid dla kazdego kawalka: lancuchy polaczen, numerowane wg pierwszej klatki (od 1)."""
    pred = dict(zip(C.loc[C["status"] == "polaczone", "j"], C.loc[C["status"] == "polaczone", "i"]))
    gid = {}
    nxt = 1
    for p in P.sort_values(["f0", "id"]).index:
        if p in pred:
            gid[p] = gid[pred[p]]
        else:
            gid[p] = nxt
            nxt += 1
    return pd.Series(gid)


# ============================================================
# 6. Niezmienniki
# ============================================================
def check_invariants(raw, out, P):
    errs = []
    if len(out) != len(raw) or not out.iloc[:, :raw.shape[1]].equals(raw):
        errs.append("wiersze/kolumny wejscia zmienione")
    g = out.iloc[:, -1]
    if g.isna().any():
        errs.append("detekcje bez gid")
    if out.duplicated([0, out.columns[-1]]).any():
        errs.append("gid z dwiema detekcjami w jednej klatce")
    teams = P.groupby("gid")["team"].agg(lambda s: set(s))
    if (teams.map(len) > 1).any():
        errs.append("gid z kawalkami roznych druzyn")
    size = P.groupby("gid").size()
    if (size.reindex(P.loc[P["team"] < 0, "gid"]) > 1).any():
        errs.append("kawalki 'inny' polaczone")
    if errs:
        raise SystemExit("NIEZMIENNIKI NARUSZONE — nic nie zapisano: " + "; ".join(errs))


# ============================================================
# Raport
# ============================================================
def half_len_s(lengths, fps):
    """Polowa detekcji lezy w torach dluzszych niz X s (mediana wazona liczba detekcji)."""
    if not len(lengths):
        return 0.0
    v = np.sort(np.asarray(lengths, float))
    c = np.cumsum(v)
    return round(float(v[np.searchsorted(c, c[-1] / 2)] / fps), 1)


def report(P, C, cam, cuts, fps, walls=None, unmatched=0):
    rep = dict(parametry=dict(MAX_GAP_S=MAX_GAP_S, MIN_PIECE=MIN_PIECE, VMAX_HS=VMAX_HS, JUMP_H=JUMP_H,
                              R0_H=R0_H, R_PER_S=R_PER_S, SIZE_RATIO=SIZE_RATIO,
                              AMBIG_K=AMBIG_K, AMBIG_ADD=AMBIG_ADD, MAX_GAP2_S=MAX_GAP2_S,
                              MIN_CHAIN_S=MIN_CHAIN_S, R2_0_H=R2_0_H, R2_PER_S=R2_PER_S, R2_MAX_H=R2_MAX_H,
                              MAX_TLOK2=MAX_TLOK2, MAX_OBCY2=MAX_OBCY2, MUR_DIST_H=MUR_DIST_H,
                              MUR_MIN_N=MUR_MIN_N, MUR_MIN_S=MUR_MIN_S, MUR_MAX_OBCY=MUR_MAX_OBCY),
               kamera=cam, ciecia=cuts, druzyny={}, etapy={},
               mury=[] if walls is None else walls.to_dict("records"), oceny_niepasujace=int(unmatched))
    sysC = C.assign(status=C["decyzja_systemu"])
    stages = [("tracker", C.iloc[:0]), ("poziom 1", sysC[sysC["poziom"] == 1]), ("poziom 1+2", sysC), ("po ocenach", C)]
    for t in (0, 1):
        Q = P[P["team"] == t]
        G = Q.groupby("gid")["n"].sum()
        L = C[C["team"] == t]["status"].value_counts()
        L2 = C[(C["team"] == t) & (C["poziom"] == 2)]["status"].value_counts()
        rep["druzyny"][TEAM_NAMES[t]] = dict(
            id_trackera=int(Q["id"].nunique()), kawalki=int(len(Q)), tozsamosci=int(len(G)),
            kawalki_od_1s=int((Q["n"] >= fps).sum()), tozsamosci_od_1s=int((G >= fps).sum()),
            polaczone=int(L.get("polaczone", 0)), niejednoznaczne=int(L.get("niejednoznaczne", 0)),
            polaczone_poziom2=int(L2.get("polaczone", 0)), niejednoznaczne_poziom2=int(L2.get("niejednoznaczne", 0)),
            polowa_detekcji_w_torach_dluzszych_niz_s_przed=half_len_s(Q["n"], fps),
            polowa_detekcji_w_torach_dluzszych_niz_s_po=half_len_s(G, fps),
            zmienione_przez_czlowieka=int(((C["team"] == t) & (C["status"] != C["decyzja_systemu"])).sum()))
        rep["etapy"][TEAM_NAMES[t]] = {name: n_identities(P, cc, fps, t) for name, cc in stages}
    return rep


# ============================================================
# MAIN obliczen
# ============================================================
def compute(res):
    raw, m, fps = load(res)
    off, cam = camera_offset(m)
    m["X"] = m["px"] - off["cx"].reindex(m["frame"]).to_numpy()
    m["Y"] = m["py"] - off["cy"].reindex(m["frame"]).to_numpy()
    m, cuts = split_pieces(m, fps)
    P = piece_table(m, fps)
    walls, members = detect_walls(m, fps)
    tr = os.path.join(res, "team_detections.csv")
    raw_team = pd.read_csv(tr)["team_raw"].reindex(m.index).to_numpy() if os.path.exists(tr) else None
    C = assign(link_costs(P, fps))
    C = C[C["status"] != ""].assign(poziom=1)
    C["obcy_kolor"] = edge_colour(m, C, raw_team)
    C = mark_walls(C, P, members, fps)
    P["gid"] = chains(P, C)
    C2 = assign(chain_costs(P, fps))
    C2 = C2[C2["status"] != ""].assign(poziom=2)
    C2["obcy_kolor"] = edge_colour(m, C2, raw_team)
    C = pd.concat([C, C2], ignore_index=True)
    C["tlok"] = crowding(m, P, C)
    # poziom 2 ostrozniej (sprawdzone na obrazie 11.2026): watpliwe laczenia byly tylko w tloku
    # albo gdy koniec/poczatek kawalka lezal juz na rywalu
    risky = (C["poziom"] == 2) & (C["status"] == "polaczone") & (
        (C["tlok"] > MAX_TLOK2) | (C["obcy_kolor"].fillna(0) >= MAX_OBCY2))
    C.loc[risky, "status"] = "niejednoznaczne"
    C.loc[risky, "powod"] = np.where(C.loc[risky, "tlok"] > MAX_TLOK2, "tlok", "koszulka rywala na koncu/poczatku")
    C = mark_walls(C, P, members, fps)
    C, unmatched = apply_human(C, P, res)
    P["gid"] = chains(P, C)
    gid_det = P["gid"].reindex(m["piece"]).to_numpy()
    out = raw.copy()
    out[raw.shape[1]] = pd.Series(gid_det, index=m.index).reindex(raw.index).astype(int)
    check_invariants(raw, out, P)

    d = os.path.join(res, "tozsamosci")
    os.makedirs(d, exist_ok=True)     # podglad/ zostaje: paski i klipy sa przypiete do id i klatek
    out.to_csv(os.path.join(d, "MOT_with_gid.txt"), header=False, index=False)
    P[["id", "team", "f0", "f1", "n", "gid"]].to_csv(os.path.join(d, "kawalki.csv"), index_label="kawalek")
    L = C
    L = pd.DataFrame(dict(
        druzyna=L["team"].map(TEAM_NAMES), status=L["status"], decyzja_systemu=L["decyzja_systemu"],
        powod=L["powod"].to_numpy(), zrodlo=L["zrodlo"].to_numpy(), ocena=L["ocena"].to_numpy(),
        poziom=L["poziom"].to_numpy(),
        koniec_id=P.loc[L["i"], "id"].to_numpy(), koniec_od=P.loc[L["i"], "f0"].to_numpy(),
        koniec_klatka=P.loc[L["i"], "f1"].to_numpy(),
        poczatek_id=P.loc[L["j"], "id"].to_numpy(), poczatek_klatka=P.loc[L["j"], "f0"].to_numpy(),
        poczatek_do=P.loc[L["j"], "f1"].to_numpy(),
        luka_kl=L["gap"].to_numpy(), luka_s=(L["gap"] / fps).round(2).to_numpy(),
        odl_h=L["odl_h"].to_numpy(), promien_h=L["promien_h"].to_numpy(), koszt=L["koszt"].to_numpy(),
        konkurent=L["konkurent"].round(3).to_numpy(), tlok=L["tlok"].to_numpy(), obcy_kolor=L["obcy_kolor"].to_numpy(),
        gid=P.loc[L["i"], "gid"].to_numpy()))
    L = L.sort_values("koniec_klatka")
    L.to_csv(os.path.join(d, "polaczenia.csv"), index=False)
    walls.assign(od_s=(walls["od_klatki"] / fps).round(1), do_s=(walls["do_klatki"] / fps).round(1)) \
        .to_csv(os.path.join(d, "mury.csv"), index=False)
    rep = report(P, C, cam, cuts, fps, walls, unmatched)
    with open(os.path.join(d, "raport.json"), "w") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    return rep


# ============================================================
# Podglad "momentu laczenia" (uzywany przez app.py)
# ============================================================
STEP_S = 0.4          # odstep klatek w pasku
TILE_H = 300


@lru_cache(maxsize=4)
def _mot_cached(res, mtime):
    return wczytaj_mot_z_druzyna(res)


def _mot(res):
    """MOT z druzynami dla podgladow (cache: wczytywany ponownie tylko po zmianie pliku)."""
    return _mot_cached(res, os.path.getmtime(os.path.join(res, MOT_TEAM)))


_jobs, _jobs_lock = {}, threading.Lock()


def _wait(key):
    with _jobs_lock:
        t = _jobs.get(key)
    if t is not None:
        t.join()


def prefetch(video, res, link, fps):
    """Przygotowuje w tle pasek i klip polaczenia (np. nastepnego w kolejce przegladu)."""
    key = (res, _key(link))
    with _jobs_lock:
        if key in _jobs and _jobs[key].is_alive():
            return
        t = threading.Thread(target=lambda: (link_strip(video, res, link, fps, _bg=True),
                                             link_clip(video, res, link, fps, _bg=True)), daemon=True)
        _jobs[key] = t
    t.start()


def _target(link):
    """Detekcje PRZED (koniec_id w swoim kawalku) i PO (poczatek_id w swoim kawalku)."""
    return ((int(link["koniec_id"]), int(link["koniec_od"]), int(link["koniec_klatka"])),
            (int(link["poczatek_id"]), int(link["poczatek_klatka"]), int(link["poczatek_do"])))


def _role(r, przed, po):
    for name, (i, a, b) in (("PRZED", przed), ("PO", po)):
        if r.id == i and a <= r.frame <= b:
            return name
    return None


def _draw(img, g, przed, po):
    for r in g.itertuples():
        x, y, w, h = int(r.x), int(r.y), int(r.w), int(r.h)
        role = _role(r, przed, po)
        if role is None:
            cv2.rectangle(img, (x, y), (x + w, y + h), BOX_COL[int(r.team)], 1)
    for r in g.itertuples():
        role = _role(r, przed, po)
        if role:
            x, y, w, h = int(r.x), int(r.y), int(r.w), int(r.h)
            col = COL_PRZED if role == "PRZED" else COL_PO
            cv2.rectangle(img, (x - 2, y - 2), (x + w + 2, y + h + 2), col, 3)
            t = f"{role} {r.id} ({TEAM_NAMES[int(r.team)]})"
            cv2.putText(img, t, (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
            cv2.putText(img, t, (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)


def _text(img, t, org, scale=0.6):
    cv2.putText(img, t, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(img, t, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1)


def _key(link):
    return f"{int(link['koniec_id'])}_{int(link['koniec_klatka'])}_{int(link['poczatek_id'])}_{int(link['poczatek_klatka'])}"


def link_strip(video, res, link, fps, _bg=False):
    """Pasek: 3 kadry przed zniknieciem (PRZED) | 3 kadry po pojawieniu sie (PO)."""
    if not _bg:
        _wait((res, _key(link)))
    path = os.path.join(res, "tozsamosci", "podglad", f"pasek_{_key(link)}.jpg")
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    from ..druzyny.ocena import read_frames
    m = _mot(res)
    przed, po = _target(link)
    step = max(1, int(round(STEP_S * fps)))
    tp = m[(m["id"] == przed[0]) & m["frame"].between(przed[1], przed[2])].set_index("frame")
    ta = m[(m["id"] == po[0]) & m["frame"].between(po[1], po[2])].set_index("frame")
    fb = sorted({tp.index[tp.index.get_indexer([przed[2] - k * step], method="nearest")[0]] for k in (2, 1, 0)})
    fa = sorted({ta.index[ta.index.get_indexer([po[1] + k * step], method="nearest")[0]] for k in (0, 1, 2)})
    by_f = {f: g for f, g in m[m["frame"].isin(fb + fa)].groupby("frame")}
    tiles = {}
    for f, img in read_frames(video, fb + fa):
        r = (tp if f in fb and f in tp.index else ta).loc[f]
        _draw(img, by_f.get(f, m.iloc[:0]), przed, po)
        H, W = img.shape[:2]
        cx, cy = r["x"] + r["w"] / 2, r["y"] + r["h"] / 2
        hh = max(50, 1.1 * r["h"]); hw = hh * 4 / 3
        hw, hh = min(hw, W / 2), min(hh, H / 2)
        x0 = int(np.clip(cx - hw, 0, W - 2 * hw)); y0 = int(np.clip(cy - hh, 0, H - 2 * hh))
        cr = img[y0:y0 + int(2 * hh), x0:x0 + int(2 * hw)]
        sc = TILE_H / max(1, cr.shape[0])
        cr = cv2.resize(cr, (max(1, int(cr.shape[1] * sc)), TILE_H), interpolation=cv2.INTER_CUBIC)
        lab = "PRZED" if f in fb else "PO"
        dt = (f - przed[2]) / fps if lab == "PRZED" else (f - po[1]) / fps
        _text(cr, f"{lab} kl.{f} ({dt:+.1f}s)", (6, 20), 0.5)
        tiles[f] = cr
    sep = np.full((TILE_H, 12, 3), 255, np.uint8)
    left = [tiles[f] for f in fb if f in tiles]
    right = [tiles[f] for f in fa if f in tiles]
    strip = np.hstack(left + [sep] + right)
    cv2.imwrite(path, strip, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return path


def link_clip(video, res, link, fps, before_s=1.5, after_s=1.5, _bg=False):
    """Klip od ~1.5 s przed zniknieciem do ~1.5 s po pojawieniu sie; PRZED czerwona, PO zielona."""
    if not _bg:
        _wait((res, _key(link)))
    path = os.path.join(res, "tozsamosci", "podglad", f"klip_{_key(link)}.mp4")
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    from ..druzyny.teams import ffmpeg_exe, video_info
    info = video_info(video)
    W, H = info["w"], info["h"]
    m = _mot(res)
    przed, po = _target(link)
    f0 = max(0, przed[2] - int(before_s * fps))
    f1 = min(info["frames"] - 1, po[1] + int(after_s * fps))
    clip = m[m["frame"].between(f0, f1)]
    by_f = {f: g for f, g in clip.groupby("frame")}
    who = clip[((clip["id"] == przed[0]) & clip["frame"].between(przed[1], przed[2]))
               | ((clip["id"] == po[0]) & clip["frame"].between(po[1], po[2]))]
    # kadr podaza za zawodnikiem; w przerwie srodek interpolowany miedzy zniknieciem a pojawieniem sie
    c = who.assign(cx=who["x"] + who["w"] / 2, cy=who["y"] + who["h"] / 2).groupby("frame")[["cx", "cy"]].mean()
    fr = np.arange(f0, f1 + 1)
    c = c.reindex(fr).interpolate(limit_direction="both").rolling(9, center=True, min_periods=1).mean()
    cw = int(min(W, max(400, 10 * who["h"].median()))); ch = int(min(H, cw * 9 / 16))
    X0s = np.clip(c["cx"] - cw / 2, 0, W - cw).astype(int).to_numpy()
    Y0s = np.clip(c["cy"] - ch / 2, 0, H - ch).astype(int).to_numpy()
    tmp = path + ".tmp.mp4"
    wr = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (cw, ch))
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    for f in range(f0, f1 + 1):
        ok, img = cap.read()
        if not ok:
            break
        g = by_f.get(f)
        if g is not None:
            _draw(img, g, przed, po)
        X0, Y0 = X0s[f - f0], Y0s[f - f0]
        img = np.ascontiguousarray(img[Y0:Y0 + ch, X0:X0 + cw])
        if f <= przed[2]:
            st = "PRZED (czerwona)"
        elif f < po[1]:
            st = f"PRZERWA {f - przed[2]}/{po[1] - przed[2]} kl."
        else:
            st = "PO (zielona)"
        _text(img, f"kl. {f}   {st}", (10, 25))
        wr.write(img)
    cap.release(); wr.release()
    ff = ffmpeg_exe()
    if ff:
        subprocess.run([ff, "-y", "-loglevel", "error", "-i", tmp, "-vf", "scale=1280:-2:flags=lanczos",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", "-preset", "veryfast", path],
                       check=False)
        if os.path.exists(path):
            os.remove(tmp)
            return path
    os.replace(tmp, path)
    return path


def wall_image(video, res, wall):
    """Kadr z najwieksza grupa muru: grupa w czerwonych ramkach, wycinek wokol niej (cache w podglad/)."""
    f = int(wall["klatka_max"])
    path = os.path.join(res, "tozsamosci", "podglad", f"mur_{f}.jpg")
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    from scipy.sparse.csgraph import connected_components
    from ..druzyny.ocena import read_frames
    g = _mot(res)
    g = g[g["frame"] == f]
    p = np.stack([g["x"] + g["w"] / 2, g["y"] + g["h"]], 1)
    d = np.hypot(p[:, None, 0] - p[None, :, 0], p[:, None, 1] - p[None, :, 1]) / np.median(g["h"])
    _, lab = connected_components(d < MUR_DIST_H, directed=False)
    grp = lab == np.bincount(lab).argmax()
    img = next(iter(read_frames(video, [f])))[1]
    for r, inside in zip(g.itertuples(), grp):
        x, y, w, h = int(r.x), int(r.y), int(r.w), int(r.h)
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255) if inside else BOX_COL[int(r.team)], 2 if inside else 1)
    q = g[grp]
    H, W = img.shape[:2]
    cx, cy = (q["x"] + q["w"] / 2).mean(), (q["y"] + q["h"] / 2).mean()
    cw = min(W, max(480, (q["x"] + q["w"]).max() - q["x"].min() + 6 * q["h"].median()))
    ch = min(H, cw * 9 / 16)
    x0 = int(np.clip(cx - cw / 2, 0, W - cw)); y0 = int(np.clip(cy - ch / 2, 0, H - ch))
    crop = cv2.resize(img[y0:y0 + int(ch), x0:x0 + int(cw)], (800, 450), interpolation=cv2.INTER_AREA)
    _text(crop, f"kl. {f}: {int(grp.sum())} osob w grupie (czerwone)", (10, 25))
    cv2.imwrite(path, crop, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return path


def main():
    ap = argparse.ArgumentParser(description="Menedzer tozsamosci (poziom 1: krotkie przerwy).")
    ap.add_argument("--res", required=True, help="folder z wynikiem teams.py (MOT_with_team.txt)")
    args = ap.parse_args()
    rep = compute(args.res)
    print(f"kamera: {rep['kamera']}, ciecia: {rep['ciecia']}")
    for t, r in rep["druzyny"].items():
        print(f"{t}: ID trackera {r['id_trackera']}, kawalki {r['kawalki']} -> tozsamosci {r['tozsamosci']} "
              f"(>= 1 s: {r['kawalki_od_1s']} -> {r['tozsamosci_od_1s']}) "
              f"(polaczone {r['polaczone']}, niejednoznaczne {r['niejednoznaczne']}); polowa detekcji w torach "
              f"> {r['polowa_detekcji_w_torach_dluzszych_niz_s_przed']} s -> "
              f"> {r['polowa_detekcji_w_torach_dluzszych_niz_s_po']} s")
    print(f"wyniki: {os.path.join(args.res, 'tozsamosci')}")


if __name__ == "__main__":
    main()
