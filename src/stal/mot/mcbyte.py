"""
mcbyte.py — tracking zawodnikow McByte (pakiet `trackers` >= 2.7.1) na gotowych detekcjach.

Domyslny wariant: maski SAM + Cutie + isolated mask matching — wygral test na 1 minucie stal10minut
(70 ID vs 71, mediana toru 3.0 s; `stal_mcbyte_test.ipynb`). Kosztuje: ok. 1.6 kl/s na T4 (bez masek 15.8).

McByte w 2.7.1 chce klatke w RGB (dokumentacja pokazuje BGR — nieaktualne).

Kawalki ze wznawianiem: film dzielony na kawalki po `kawalek_s` (domyslnie 2 min, na T4 z maskami ok. 40 min
liczenia). Kazdy kawalek startuje `zakladka_s` wczesniej (swiezy tracker sie "rozgrzewa"), a w zakladce
ID nowego kawalka sa dopasowane do ID poprzedniego po IoU ramek (algorytm wegierski). Gotowy kawalek
od razu lezy na Dysku: rozlaczylo -> uruchom jeszcze raz, policzy tylko brakujace.

Przyspieszenia bez zmiany wyniku:
  - kawalki sa od siebie niezalezne (kazdy ma swiezy tracker), wiec mozna liczyc je ROWNOLEGLE w osobnych
    procesach na jednym GPU (`rownolegle=N`) — wynik bit w bit taki sam jak po kolei,
  - pomiar czasu w kazdym kawalku: odczyt filmu / maski (SAM+Cutie) / reszta McByte, zeby bylo wiadomo,
    co jest waskim gardlem,
  - pilnowanie OOM: McByte przy braku pamieci GPU PO CICHU przechodzi na samo IoU (gorszy wynik bez bledu).
    Tu kazde takie zdarzenie jest liczone i zglaszane — wtedy mniej procesow naraz.
Kontrola jakosci: porownaj(A, B) = IDF1 torow B wzgledem A (np. kawalki 30 s vs 2 min, 1 proces vs 3).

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


GB_NA_PROCES = 5.0     # McByte z maskami: szczyt 3.6 GB (pomiar A100, stal10minut) + kontekst CUDA i zapas


def nowy_tracker(wariant, fps, device="cuda", cutie=None):
    """cutie: opcje wydajnosci Cutie z biblioteki (np. {"cutie_compile": True, "cutie_channels_last": True}).
    Domyslnie wylaczone = wynik bit w bit jak bez nich; wlaczone moga minimalnie zmienic wynik (inne kernele),
    wiec sprawdzaj porownaj() z przebiegiem bez nich."""
    from trackers import McByteMaskConfig, McByteTracker
    kw = dict(WARIANTY[wariant])
    if kw.get("enable_mask_manager"):
        kw["mask_config"] = McByteMaskConfig(device=device, **(cutie or {}))
    return McByteTracker(frame_rate=fps, **kw)


def _profiluj_maski(mm, czasy, cuda):
    """Rozbicie czasu masek: siec Cutie (krok), SAM (nowe maski), Cutie na CPU (maski w pelnej rozdzielczosci:
    indeksowanie, rozbicie na maski binarne, pewnosci). Pomiar z synchronizacja GPU — wiadomo, co przyspieszac."""
    import trackers.core.masks.cutie as cm
    sync = (lambda: __import__("torch").cuda.synchronize()) if cuda else (lambda: None)

    def mierz(fn, klucz, synchronizuj):
        def w(*a, **k):
            if synchronizuj:
                sync()
            t = time.time()
            try:
                return fn(*a, **k)
            finally:
                if synchronizuj:
                    sync()
                czasy[klucz] = czasy.get(klucz, 0.0) + time.time() - t
        return w

    prop, gen = getattr(mm, "mask_propagator", None), getattr(mm, "mask_generator", None)
    if prop is not None and hasattr(prop, "processor"):
        prop.processor.step = mierz(prop.processor.step, "cutie_siec", True)
    if gen is not None:
        gen.generate = mierz(gen.generate, "sam", True)
    for nazwa in ("_output_prob_to_object_indexed_mask", "_indexed_mask_to_binary_masks",
                  "_compute_mask_avg_prob_dict", "_binary_masks_to_indexed_mask"):
        f = getattr(cm, nazwa, None)
        if f is not None and not getattr(f, "_stal", False):
            w = mierz(f, "cutie_cpu", False)
            w._stal = True
            setattr(cm, nazwa, w)


class _LicznikOOM:
    """McByte loguje OOM jako warning i dalej liczy bez masek. Liczymy te zdarzenia."""

    def __init__(self):
        import logging
        self.n, self.log = 0, logging.getLogger("trackers.core.mcbyte.tracker")
        self.h = logging.Handler()
        self.h.emit = self._emit

    def _emit(self, rec):
        if "out-of-memory" in rec.getMessage():
            self.n += 1

    def __enter__(self):
        self.log.addHandler(self.h)
        return self

    def __exit__(self, *_):
        self.log.removeHandler(self.h)


def _sledz_kawalek(wid, det, a, b, wariant, device, pasek=True, cutie=None):
    """McByte na klatkach [a, b). Zwraca (wiersze, czasy)."""
    import supervision as sv
    from ..wspolne.gpu import MonitorGPU
    tr = nowy_tracker(wariant, wid.fps, device, cutie)
    czasy = dict(odczyt=0.0, maski=0.0, mcbyte=0.0)
    mm = getattr(tr, "mask_manager", None)
    if mm is not None:
        _profiluj_maski(mm, czasy, str(device).startswith("cuda"))
    if mm is not None:                                 # pomiar samego SAM + Cutie
        oryg = mm.get_updated_masks

        def mierz(*x, **k):
            t = time.time()
            try:
                return oryg(*x, **k)
            finally:
                czasy["maski"] += time.time() - t
        mm.get_updated_masks = mierz
    wiersze = []
    it = wid.klatki(a, b)
    if pasek:
        it = tqdm(it, total=b - a, desc=f"McByte {a / wid.fps:.0f}-{b / wid.fps:.0f} s", mininterval=2)
    t_odczyt = time.time()
    with _LicznikOOM() as oom, MonitorGPU() as gpu:
        for f, img in it:
            xyxy, conf = det.dla(f)
            d = sv.Detections(xyxy=np.asarray(xyxy, np.float32).reshape(-1, 4),
                              confidence=np.asarray(conf, np.float32), class_id=np.zeros(len(conf), int))
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            t1 = time.time()
            czasy["odczyt"] += t1 - t_odczyt
            t = tr.update(d, frame=rgb)
            t_odczyt = time.time()
            czasy["mcbyte"] += t_odczyt - t1
            if len(t) == 0:
                continue
            t = t[t.tracker_id >= 0]
            c = t.confidence if t.confidence is not None else np.ones(len(t))
            for (x1, y1, x2, y2), tid, sc in zip(t.xyxy, t.tracker_id, c):
                wiersze.append((f, int(tid), x1, y1, x2 - x1, y2 - y1, float(sc)))
    czasy["mcbyte"] -= czasy["maski"]                  # mcbyte = asocjacja + CMC + Kalman, bez masek
    czasy.update(klatek=b - a, oom=oom.n, gpu=gpu.opis())
    try:
        import torch
        if torch.cuda.is_available():
            czasy["gpu_szczyt_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    except Exception:
        pass
    return np.array(wiersze, np.float64).reshape(-1, 7), czasy


def opisz_czasy(c):
    tot = c["odczyt"] + c["maski"] + c["mcbyte"]
    s = (f"{c['klatek'] / max(tot, 1e-9):.2f} kl/s | odczyt filmu {100 * c['odczyt'] / tot:.0f}%, "
         f"maski SAM+Cutie {100 * c['maski'] / tot:.0f}%, reszta McByte {100 * c['mcbyte'] / tot:.0f}%")
    if c["maski"] > 0 and "cutie_siec" in c:
        reszta = c["maski"] - c.get("cutie_siec", 0) - c.get("sam", 0) - c.get("cutie_cpu", 0)
        s += (f"\n    maski = siec Cutie {100 * c.get('cutie_siec', 0) / tot:.0f}%, SAM {100 * c.get('sam', 0) / tot:.0f}%, "
              f"Cutie na CPU (maski 1080p) {100 * c.get('cutie_cpu', 0) / tot:.0f}%, reszta masek "
              f"{100 * reszta / tot:.0f}% calego czasu")
    if "gpu_szczyt_gb" in c:
        s += f" | GPU szczyt {c['gpu_szczyt_gb']} GB"
    if c.get("gpu"):
        s += f" | {c['gpu']}"
    if c.get("oom"):
        s += f" | !!! {c['oom']} klatek bez masek (brak pamieci GPU) — zmniejsz liczbe procesow"
    return s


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


def _wersja():
    from .. import wersja
    return wersja()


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


def _plik_kawalka(kat, wariant, s, e):
    return kat / f"k_{wariant}_{s:07d}_{e:07d}.txt"


def policz_kawalek(film, det, a, s, e, wariant, device, kat, pasek=True, nazwa=None, cutie=None, wid=None):
    """Jeden kawalek: McByte na [a, e) (a = s - zakladka), zapis wierszy + czasow (json obok).
    wid: wspolny Wideo z buforem na zakladke (po kolei: kolejny kawalek czyta dalej, bez przewijania od zera)."""
    wid = wid or Wideo(film)
    W, cz = _sledz_kawalek(wid, det, a, e, wariant, device, pasek, cutie)
    p = _plik_kawalka(Path(kat), nazwa or wariant, s, e)
    zapisz_mot(p, W)
    p.with_suffix(".json").write_text(json.dumps(cz))
    return cz


def _rownolegle(film, det, zadania, wariant, device, kat, n, nazwa, cutie=None):
    """Kawalki w n osobnych procesach (kazdy z wlasnym SAM/Cutie na tym samym GPU)."""
    import subprocess
    import sys
    from ..wspolne.gpu import MonitorGPU
    if not det.zrodla:
        raise ValueError("rownolegle=N wymaga detekcji wczytanych z plikow (Detekcje.wczytaj / wykryj)")
    kolejka, biegnace, t0 = list(zadania), [], time.time()
    print(f"[McByte] {len(zadania)} kawalkow, {n} procesow naraz")
    gpu = MonitorGPU().__enter__()
    while kolejka or biegnace:
        while kolejka and len(biegnace) < n:
            a, s, e = kolejka.pop(0)
            log = open(Path(kat) / f"log_{nazwa}_{s:07d}.txt", "w")
            cmd = [sys.executable, "-u", "-m", "stal.mot.mcbyte", "--film", str(film), "--a", str(a), "--s", str(s),
                   "--e", str(e), "--wariant", wariant, "--nazwa", nazwa, "--device", device, "--kat", str(kat),
                   "--cutie", json.dumps(cutie or {}), "--det", *det.zrodla]
            biegnace.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), s, e, log, time.time()))
        time.sleep(2)
        for b in list(biegnace):
            pr, s, e, log, ts = b
            if pr.poll() is None:
                continue
            biegnace.remove(b)
            log.close()
            if pr.returncode:
                ogon = Path(log.name).read_text()[-2000:]
                raise RuntimeError(f"kawalek {s}-{e} zakonczyl sie bledem:\n{ogon}")
            cz = json.loads(_plik_kawalka(Path(kat), nazwa, s, e).with_suffix(".json").read_text())
            print(f"[McByte] kawalek {s}-{e} gotowy po {(time.time() - ts) / 60:.1f} min: {opisz_czasy(cz)}")
    gpu.__exit__()
    kl = sum(e - a for a, s, e in zadania)
    dt = time.time() - t0
    print(f"[McByte] wszystkie kawalki: {dt / 60:.1f} min, razem {kl / dt:.1f} kl/s | {n} procesow: {gpu.opis()}")


def sledz(film, det, f0, f1, out_dir, wariant="maski_isolated", kawalek_s=120, zakladka_s=2.0, device="cuda",
          rownolegle=1, nazwa=None, cutie=None):
    """McByte na klatkach [f0, f1) w kawalkach. rownolegle = ile kawalkow naraz (osobne procesy, ten sam wynik).
    nazwa: w nazwach plikow zamiast wariantu (np. 'maski_isolated_filtr', gdy detekcje sa filtrowane), zeby
    rozne wejscia nie mieszaly sie w cache kawalkow.
    Zwraca sciezke tory.txt (kopia: tory_<nazwa>_k<kawalek>s.txt, zeby porownac ustawienia)."""
    nazwa = nazwa or wariant
    wid = Wideo(film)
    out_dir = Path(out_dir)
    kat = out_dir / "kawalki"
    kat.mkdir(parents=True, exist_ok=True)
    K, Z = max(1, int(round(kawalek_s * wid.fps))), int(round(zakladka_s * wid.fps))
    granice = [(s, min(f1, s + K)) for s in range(f0, f1, K)]
    zadania = [(max(f0, s - Z), s, e) for s, e in granice if not _plik_kawalka(kat, nazwa, s, e).exists()]
    if zadania and rownolegle > 1 and len(zadania) > 1:
        _rownolegle(film, det, zadania, wariant, device, kat, rownolegle, nazwa, cutie)
    else:
        wid_b = Wideo(film, bufor=Z + 1)                 # zakladka nastepnego kawalka z pamieci
        for a, s, e in zadania:
            cz = policz_kawalek(film, det, a, s, e, wariant, device, kat, nazwa=nazwa, cutie=cutie, wid=wid_b)
            print(f"[McByte] kawalek {s}-{e}: {opisz_czasy(cz)}")
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
    kawalki = [(s, e, wczytaj_mot(_plik_kawalka(kat, nazwa, s, e))) for s, e in granice]
    oom = sum(json.loads(_plik_kawalka(kat, nazwa, s, e).with_suffix(".json").read_text()).get("oom", 0)
              for s, e in granice if _plik_kawalka(kat, nazwa, s, e).with_suffix(".json").exists())
    W, stat = sklej(kawalki)
    tory = out_dir / "tory.txt"
    zapisz_mot(tory, W)
    kopia = out_dir / f"tory_{nazwa}_k{kawalek_s:g}s.txt"
    zapisz_mot(kopia, W)
    info = dict(format="frame,id,x,y,w,h,score,-1,-1,-1", klatki="numer klatki FILMU od 0", film=Path(film).name,
                fps=wid.fps, od_klatki=int(f0), do_klatki=int(f1), wariant=wariant, nazwa=nazwa, kawalek_s=kawalek_s,
                zakladka_s=zakladka_s, cutie=cutie or {}, kawalki=stat, klatek_bez_masek_oom=int(oom),
                unikalne_id=int(len(np.unique(W[:, 1]))) if len(W) else 0, wierszy=int(len(W)),
                wersja=_wersja())
    (out_dir / "tory_info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
    print(f"[McByte] tory: {info['unikalne_id']} ID, {len(W)} wierszy -> {tory} (kopia {kopia.name})")
    if oom:
        print(f"!!! {oom} klatek policzonych bez masek (brak pamieci GPU). Zmniejsz `rownolegle` i policz te kawalki "
              f"jeszcze raz (usun ich pliki z {kat}).")
    return str(tory)


def porownaj(A, B, min_iou=0.5):
    """Zgodnosc torow B z torami A (A traktowane jak prawda): IDF1, ile ramek wspolnych, ile ID.
    1.0 = identyczne. Do sprawdzenia, czy przyspieszenie nie zmienilo wyniku."""
    A, B = np.asarray(A)[:, :7], np.asarray(B)[:, :7]
    ia, ib = {v: i for i, v in enumerate(np.unique(A[:, 1]))}, {v: i for i, v in enumerate(np.unique(B[:, 1]))}
    para = np.zeros((len(ia), len(ib)))
    trafione = 0
    fa = {f: A[A[:, 0] == f] for f in np.unique(A[:, 0])}
    for f in np.unique(B[:, 0]):
        if f not in fa:
            continue
        a, b = fa[f], B[B[:, 0] == f]
        M = _iou(a[:, 2:6], b[:, 2:6])
        r, c = linear_sum_assignment(-M)
        ok = M[r, c] >= min_iou
        trafione += int(ok.sum())
        for i, j in zip(r[ok], c[ok]):
            para[ia[a[i, 1]], ib[b[j, 1]]] += 1
    r, c = linear_sum_assignment(-para)
    idtp = para[r, c].sum()
    return dict(IDF1=round(2 * idtp / max(len(A) + len(B), 1), 4),
                ramki_wspolne_proc=round(100 * 2 * trafione / max(len(A) + len(B), 1), 2),
                id_A=len(ia), id_B=len(ib), wierszy_A=len(A), wierszy_B=len(B))


def auto_procesy(wariant):
    """Ile kawalkow naraz na tej karcie: ~5 GB GPU na proces z maskami (1.5 GB bez), nie wiecej niz rdzeni CPU, maks. 4.
    Pomiar A100 (maski): 1 proces 6.4 kl/s, 4 procesy razem 10.1 kl/s przy GPU zajetym w 93% — wiecej procesow
    tylko sie przepycha o GPU. Limit pamieci zostaje dla mniejszych kart (L4: 4, T4: 2-3)."""
    from ..wspolne.gpu import ile_procesow
    return ile_procesow(GB_NA_PROCES if WARIANTY[wariant].get("enable_mask_manager") else 1.5, maks=4)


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


def _main(argv=None):
    """Proces jednego kawalka (wolany przez _rownolegle)."""
    import argparse
    from .detektor import Detekcje
    p = argparse.ArgumentParser()
    p.add_argument("--film", required=True)
    p.add_argument("--det", nargs="+", required=True)
    for k in ("a", "s", "e"):
        p.add_argument(f"--{k}", type=int, required=True)
    p.add_argument("--wariant", default="maski_isolated")
    p.add_argument("--nazwa", default=None)
    p.add_argument("--cutie", default="{}")
    p.add_argument("--device", default="cuda")
    p.add_argument("--kat", required=True)
    x = p.parse_args(argv)
    cz = policz_kawalek(x.film, Detekcje.wczytaj(x.det), x.a, x.s, x.e, x.wariant, x.device, x.kat, pasek=False,
                        nazwa=x.nazwa, cutie=json.loads(x.cutie))
    print(opisz_czasy(cz))


if __name__ == "__main__":
    _main()
