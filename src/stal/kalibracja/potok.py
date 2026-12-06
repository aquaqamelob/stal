"""
potok.py — etap 1 kalibracji (siec punktow + surowa kalibracja) szybciej i ze wznawianiem.

Bylo (notatnik): klatka po klatce — dekodowanie, siec (2 x HRNet-w48, partia 1), wyciaganie punktow, kalibracja
na CPU, wszystko po kolei w jednym watku. GPU stoi, gdy CPU liczy, i odwrotnie; partia 1 nie wykorzystuje karty.
Do tego coords_to_dict robil .item() na tensorze z GPU: kilkaset synchronizacji na klatke.

Jest: trzy watki w potoku
    czytnik (CPU)   dekodowanie + BGR->RGB, partie po --partia klatek
    siec (GPU)      partia naraz przez oba modele, punkty z map ciepla na GPU, jeden transfer na CPU na partie
    kalibracja (CPU) dla kazdej klatki: complete_keypoints, FramebyFrameCalib, heuristic_voting co --vote_every
                    — w puli procesow (--procesy_cpu, domyslnie rdzenie - 2, maks. 4)
Te same operacje i progi co w notatniku. Jedyna roznica numeryczna: siec w partii zamiast pojedynczo (cuDNN moze
wybrac inny algorytm splotu w fp16) — porownaj z kalibracja liczona partia 1 przez porownaj_kalibracje().

Kawalki co --kawalek_s sekund filmu zapisywane na dysk (<out>/etap1/e1_<od>_<do>.pkl). Rozlaczylo -> uruchom
jeszcze raz: gotowe kawalki sa wczytywane, liczy sie tylko reszta. Etapy 2/3 (PTZ + wygladzanie) trwaja sekundy.
Kazdy kawalek wypisuje podzial czasu i srednie uzycie GPU — wiadomo, co jest waskim gardlem.
"""

import json
import os
import pickle
import queue
import threading
import time
from pathlib import Path

import numpy as np

from ..wspolne.gpu import MonitorGPU

KONIEC = object()


# ---------------- kalibracja CPU w osobnych procesach ----------------
# PnLCalib liczy kazda klatke od zera (FramebyFrameCalib.update + heuristic_voting nie korzystaja z poprzedniej
# klatki), wiec klatki mozna rozdzielic miedzy procesy — wynik ten sam. Procesy zamiast watku, bo watek kalibracji
# trzymal GIL i watek sieci nie nadazal wysylac pracy na GPU (A100: GPU 62-64%, siec 100% czasu w watku).
_P = {}


def _init_proces(repo, W, H, a_dict):
    import os
    import sys
    sys.path.insert(0, repo)
    os.chdir(repo)
    from utils.utils_calib import FramebyFrameCalib
    from utils.utils_heatmap import complete_keypoints, coords_to_dict
    _P.update(cam=FramebyFrameCalib(iwidth=W, iheight=H, denormalize=True), complete=complete_keypoints,
              to_dict=coords_to_dict, a=a_dict)


def _kalibruj_partie(fs, kp, kl, F0):
    """W procesie roboczym: dla klatek fs (punkty kp/kl z sieci, numpy) -> (lista recs, czas)."""
    import torch
    t = time.time()
    a, cam = _P["a"], _P["cam"]
    kpd = _P["to_dict"](torch.from_numpy(kp), threshold=a["kp_threshold"])
    lnd = _P["to_dict"](torch.from_numpy(kl), threshold=a["line_threshold"])
    recs = []
    for j, f in enumerate(fs):
        k2, l2 = _P["complete"](kpd[j], lnd[j], w=960, h=540, normalize=True)
        cam.update(k2, l2)
        corr = np.array([[v["xi"], v["yi"], v["xw"], v["yw"], v["zw"]] for v in cam.subsets["full"].values()],
                        dtype=float).reshape(-1, 5)
        raw = None
        if ((f - F0) // a["stride"]) % a["vote_every"] == 0:
            try:
                res = cam.heuristic_voting(refine_lines=a["pnl_refine"])
            except Exception:
                res = None
            if res is not None and res.get("cam_params") is not None:
                cp = res["cam_params"]
                raw = dict(R=np.array(cp["rotation_matrix"], float), f=float(cp["x_focal_length"]),
                           fy=float(cp["y_focal_length"]), pp=np.array(cp["principal_point"], float),
                           C=np.array(cp["position_meters"], float), err=float(res["rep_err"]))
        recs.append(dict(i=f - F0, corr=corr, raw=raw))
    return recs, time.time() - t


def pula_procesow(a, W, H, n):
    """Pula n procesow CPU do kalibracji (spawn: bez dziedziczenia CUDA z procesu glownego)."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    ad = dict(kp_threshold=a.kp_threshold, line_threshold=a.line_threshold, stride=a.stride,
              vote_every=a.vote_every, pnl_refine=bool(a.pnl_refine))
    return ProcessPoolExecutor(n, mp_context=mp.get_context("spawn"), initializer=_init_proces,
                               initargs=(os.path.abspath(a.repo), W, H, ad))


def _watek(cel, *args):
    """Watek, ktorego wyjatek trafia do glownego (przez liste bledow)."""
    bledy = []

    def opak():
        try:
            cel(*args)
        except BaseException as ex:          # noqa: BLE001
            bledy.append(ex)
    t = threading.Thread(target=opak, daemon=True)
    t.start()
    return t, bledy


def _kawalek(a, wid, s, e, dev, model, model_l, resize, fn, F0, pasek, pula, n_proc):
    import cv2
    import torch

    q_kl = queue.Queue(maxsize=3)
    czas = dict(czytnik=0.0, gpu_czeka=0.0, siec=0.0, kalibracja=0.0)

    def czytnik():
        fs, imgs = [], []
        t = time.time()
        for f, img in wid.klatki(s, e, a.stride):
            fs.append(f)
            imgs.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            if len(fs) == a.partia:
                czas["czytnik"] += time.time() - t
                q_kl.put((fs, np.stack(imgs)))
                t = time.time()
                fs, imgs = [], []
        if fs:
            q_kl.put((fs, np.stack(imgs)))
        q_kl.put(KONIEC)

    recs, w_toku = [], []

    def odbierz(do_ilu):
        while len(w_toku) > do_ilu:
            r, dt = w_toku.pop(0).result()
            recs.extend(r)
            czas["kalibracja"] += dt
            if pasek is not None:
                pasek.update(len(r))

    tc, bc = _watek(czytnik)
    auto = a.fp16 and dev.startswith("cuda")
    pin = dev.startswith("cuda")
    t0 = time.time()
    try:
        while True:
            t = time.time()
            while True:
                try:
                    x = q_kl.get(timeout=1.0)
                    break
                except queue.Empty:
                    if bc:
                        raise bc[0]
            czas["gpu_czeka"] += time.time() - t
            if x is KONIEC:
                break
            fs, arr = x
            t = time.time()
            xt = torch.from_numpy(arr)
            if pin:
                xt = xt.pin_memory()
            xt = xt.to(dev, non_blocking=True).permute(0, 3, 1, 2).float().div(255)   # = TF.to_tensor
            if xt.shape[-1] != 960:
                xt = resize(xt)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=auto):
                hm = model(xt).float()
                hml = model_l(xt).float()
            kp = fn["get_kp"](hm[:, :-1, :, :]).cpu().numpy()
            kl = fn["get_kp_l"](hml[:, :-1, :, :]).cpu().numpy()
            czas["siec"] += time.time() - t
            w_toku.append(pula.submit(_kalibruj_partie, fs, kp, kl, F0))
            odbierz(3 * n_proc)                  # najwyzej tyle partii czeka na CPU (pamiec)
        odbierz(0)
        if bc:
            raise bc[0]
    finally:
        tc.join(timeout=0.1)
    czas["sciana"] = time.time() - t0
    czas["procesy"] = n_proc
    return sorted(recs, key=lambda r: r["i"]), czas


def etap1(a, wid, F0, F1, dev, zaladuj, resize, Calib, out, fn):
    """Calib zostaje w sygnaturze dla zgodnosci; kalibracja idzie w procesach (pula_procesow)."""
    from tqdm import tqdm
    kat = Path(out) / "etap1"
    kat.mkdir(parents=True, exist_ok=True)
    klucz = dict(film=Path(a.input).name, wh=[wid.W, wid.H], fps=wid.fps, kp=a.kp_threshold, ln=a.line_threshold,
                 refine=bool(a.pnl_refine), vote_every=a.vote_every, stride=a.stride, fp16=bool(a.fp16),
                 wagi=[Path(a.weights_kp).stat().st_size, Path(a.weights_line).stat().st_size], F0=F0)
    kf = kat / "klucz.json"
    if kf.exists() and json.loads(kf.read_text()) != klucz:
        print("[etap 1] inne ustawienia niz w zapisanych kawalkach -> licze od nowa")
        for p in kat.glob("e1_*.pkl"):
            p.unlink()
    kf.write_text(json.dumps(klucz, indent=1))

    K = max(a.stride, int(round(a.kawalek_s * wid.fps)) // a.stride * a.stride)
    granice = [(s, min(F1, s + K)) for s in range(F0, F1, K)]
    gotowe = {(s, e) for s, e in granice if (kat / f"e1_{s:07d}_{e:07d}.pkl").exists()}
    if gotowe:
        print(f"[etap 1] wczytuje {len(gotowe)}/{len(granice)} gotowych kawalkow")
    do_liczenia = sum(len(range(s, e, a.stride)) for s, e in granice if (s, e) not in gotowe)
    pasek = tqdm(total=do_liczenia, desc="1/3 detekcja+kalibracja", unit="kl", mininterval=2) if do_liczenia else None
    recs, pula = [], None
    # maks. 4: na pelnej polowie (A100, 12 rdzeni) 8 procesow bylo zajetych w 3-15% czasu, a kazdy trzyma torch +
    # PnLCalib w pamieci; 4 nadazaja z zapasem (siec daje ~20 kl/s, procesy liczyly co 5. klatke)
    n_proc = a.procesy_cpu or max(1, min((os.cpu_count() or 2) - 2, 4))
    for s, e in granice:
        p = kat / f"e1_{s:07d}_{e:07d}.pkl"
        if (s, e) in gotowe:
            recs += pickle.loads(p.read_bytes())
            continue
        model, model_l = zaladuj()
        if pula is None:
            pula = pula_procesow(a, wid.W, wid.H, n_proc)
            print(f"[etap 1] kalibracja CPU: {n_proc} procesow (rdzeni: {os.cpu_count()})")
        with MonitorGPU() as gpu:
            r, cz = _kawalek(a, wid, s, e, dev, model, model_l, resize, fn, F0, pasek, pula, n_proc)
        tmp = p.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(r))
        tmp.replace(p)
        recs += r
        sc = cz["sciana"]
        msg = (f"[etap 1] {s / wid.fps:.0f}-{e / wid.fps:.0f} s: {len(r) / sc:.1f} kl/s | siec {100 * cz['siec'] / sc:.0f}% "
               f"czasu, siec czeka na klatki {100 * cz['gpu_czeka'] / sc:.0f}%, procesy kalibracji zajete "
               f"{100 * cz['kalibracja'] / (sc * cz['procesy']):.0f}% | {gpu.opis()}")
        (pasek.write if pasek is not None else print)(msg)
    if pasek is not None:
        pasek.close()
    if pula is not None:
        pula.shutdown()
    return sorted(recs, key=lambda r: r["i"])


def porownaj_kalibracje(a, b):
    """Dwie kalibracje tych samych klatek (np. partia 1 vs 8): o ile metrow na murawie roznia sie te same piksele
    (siatka 12 punktow w dolnych 2/3 kadru). Zwraca mediane i p95 po klatkach wspolnych obu."""
    from ..wspolne.homografia import Homografia
    ha, hb = Homografia(a), Homografia(b)
    W, H = ha.wh
    f = np.arange(max(ha.f0, hb.f0), min(ha.klatki[1], hb.klatki[1]))
    f = f[ha.ma(f) & hb.ma(f)]
    gu, gv = np.meshgrid(np.linspace(0.2, 0.8, 4) * W, np.linspace(0.45, 0.9, 3) * H)
    uv = np.c_[gu.ravel(), gv.ravel()]
    d = []
    for k in f:
        pa = ha.img2pitch(np.full(len(uv), k), uv)
        pb = hb.img2pitch(np.full(len(uv), k), uv)
        d.append(np.median(np.linalg.norm(pa - pb, axis=1)))
    d = np.array(d)
    return dict(klatek=int(len(d)), mediana_m=round(float(np.median(d)), 4), p95_m=round(float(np.percentile(d, 95)), 4),
                max_m=round(float(d.max()), 4)) if len(d) else dict(klatek=0)
