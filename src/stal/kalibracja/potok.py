"""
potok.py — etap 1 kalibracji (siec punktow + surowa kalibracja) szybciej i ze wznawianiem.

Bylo (notatnik): klatka po klatce — dekodowanie, siec (2 x HRNet-w48, partia 1), wyciaganie punktow, kalibracja
na CPU, wszystko po kolei w jednym watku. GPU stoi, gdy CPU liczy, i odwrotnie; partia 1 nie wykorzystuje karty.
Do tego coords_to_dict robil .item() na tensorze z GPU: kilkaset synchronizacji na klatke.

Jest: trzy watki w potoku
    czytnik (CPU)   dekodowanie + BGR->RGB, partie po --partia klatek
    siec (GPU)      partia naraz przez oba modele, punkty z map ciepla na GPU, jeden transfer na CPU na partie
    kalibracja (CPU) dla kazdej klatki: complete_keypoints, FramebyFrameCalib, heuristic_voting co --vote_every
Te same operacje i progi co w notatniku. Jedyna roznica numeryczna: siec w partii zamiast pojedynczo (cuDNN moze
wybrac inny algorytm splotu w fp16) — porownaj z kalibracja liczona partia 1 przez porownaj_kalibracje().

Kawalki co --kawalek_s sekund filmu zapisywane na dysk (<out>/etap1/e1_<od>_<do>.pkl). Rozlaczylo -> uruchom
jeszcze raz: gotowe kawalki sa wczytywane, liczy sie tylko reszta. Etapy 2/3 (PTZ + wygladzanie) trwaja sekundy.
Kazdy kawalek wypisuje podzial czasu i srednie uzycie GPU — wiadomo, co jest waskim gardlem.
"""

import json
import pickle
import queue
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

KONIEC = object()


class MonitorGPU:
    """nvidia-smi co `co_s` sekund w tle: srednie uzycie GPU [%] i maks. pamiec [GB]."""

    def __init__(self, co_s=3.0):
        self.util, self.mem, self.stop = [], [], threading.Event()
        self.t = threading.Thread(target=self._praca, args=(co_s,), daemon=True)

    def _praca(self, co_s):
        while not self.stop.wait(co_s):
            try:
                o = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                    "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
                u, m = o.stdout.strip().splitlines()[0].split(",")
                self.util.append(float(u))
                self.mem.append(float(m) / 1024)
            except Exception:
                return

    def __enter__(self):
        self.t.start()
        return self

    def __exit__(self, *_):
        self.stop.set()

    def opis(self):
        if not self.util:
            return "GPU: brak pomiaru"
        return f"GPU srednio {np.mean(self.util):.0f}% (maks. {max(self.util):.0f}%), pamiec do {max(self.mem):.1f} GB"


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


def _kawalek(a, wid, s, e, dev, model, model_l, resize, Calib, fn, F0, pasek):
    import cv2
    import torch

    q_kl, q_pk = queue.Queue(maxsize=3), queue.Queue(maxsize=3)
    czas = dict(czytnik=0.0, gpu_czeka=0.0, siec=0.0, kalibracja=0.0)
    recs = []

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

    def kalibracja():
        cam = Calib(iwidth=wid.W, iheight=wid.H, denormalize=True)
        while True:
            x = q_pk.get()
            if x is KONIEC:
                return
            t = time.time()
            fs, kp, kl = x
            kpd = fn["to_dict"](kp, threshold=a.kp_threshold)
            lnd = fn["to_dict"](kl, threshold=a.line_threshold)
            for j, f in enumerate(fs):
                k2, l2 = fn["complete"](kpd[j], lnd[j], w=960, h=540, normalize=True)
                cam.update(k2, l2)
                corr = np.array([[v["xi"], v["yi"], v["xw"], v["yw"], v["zw"]] for v in cam.subsets["full"].values()],
                                dtype=float).reshape(-1, 5)
                raw = None
                if ((f - F0) // a.stride) % a.vote_every == 0:      # te same klatki co w notatniku
                    try:
                        res = cam.heuristic_voting(refine_lines=a.pnl_refine)
                    except Exception:
                        res = None
                    if res is not None and res.get("cam_params") is not None:
                        cp = res["cam_params"]
                        raw = dict(R=np.array(cp["rotation_matrix"], float), f=float(cp["x_focal_length"]),
                                   fy=float(cp["y_focal_length"]), pp=np.array(cp["principal_point"], float),
                                   C=np.array(cp["position_meters"], float), err=float(res["rep_err"]))
                recs.append(dict(i=f - F0, corr=corr, raw=raw))
            czas["kalibracja"] += time.time() - t
            if pasek is not None:
                pasek.update(len(fs))

    tc, bc = _watek(czytnik)
    tk, bk = _watek(kalibracja)
    auto = a.fp16 and dev.startswith("cuda")
    pin = dev.startswith("cuda")
    t0 = time.time()
    try:
        while True:
            t = time.time()
            while True:                       # czekanie z kontrola bledow watkow
                try:
                    x = q_kl.get(timeout=1.0)
                    break
                except queue.Empty:
                    if bc or bk:
                        raise (bc or bk)[0]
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
            kp = fn["get_kp"](hm[:, :-1, :, :]).cpu()
            kl = fn["get_kp_l"](hml[:, :-1, :, :]).cpu()
            czas["siec"] += time.time() - t
            while True:
                try:
                    q_pk.put((fs, kp, kl), timeout=1.0)
                    break
                except queue.Full:
                    if bk:
                        raise bk[0]
        q_pk.put(KONIEC)
        tk.join()
        if bc or bk:
            raise (bc or bk)[0]
    finally:
        tc.join(timeout=0.1)
    czas["sciana"] = time.time() - t0
    return sorted(recs, key=lambda r: r["i"]), czas


def etap1(a, wid, F0, F1, dev, zaladuj, resize, Calib, out, fn):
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
    recs = []
    for s, e in granice:
        p = kat / f"e1_{s:07d}_{e:07d}.pkl"
        if (s, e) in gotowe:
            recs += pickle.loads(p.read_bytes())
            continue
        model, model_l = zaladuj()
        with MonitorGPU() as gpu:
            r, cz = _kawalek(a, wid, s, e, dev, model, model_l, resize, Calib, fn, F0, pasek)
        tmp = p.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(r))
        tmp.replace(p)
        recs += r
        sc = cz["sciana"]
        msg = (f"[etap 1] {s / wid.fps:.0f}-{e / wid.fps:.0f} s: {len(r) / sc:.1f} kl/s | siec {100 * cz['siec'] / sc:.0f}% "
               f"czasu, siec czeka na klatki {100 * cz['gpu_czeka'] / sc:.0f}%, kalibracja CPU zajeta "
               f"{100 * cz['kalibracja'] / sc:.0f}% | {gpu.opis()}")
        (pasek.write if pasek is not None else print)(msg)
    if pasek is not None:
        pasek.close()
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
