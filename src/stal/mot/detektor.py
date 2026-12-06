"""
detektor.py — detektor zawodnikow: YOLOX-X wytrenowany na SportsMOT (wagi i kod z Deep-EIoU), 1 klasa,
wejscie 800x1440. Ten sam co w `stal_mcbyte_test.ipynb`, tylko w partiach (B klatek na raz na GPU).

Detekcja liczy sie RAZ i zapisuje na Dysk w kawalkach po 60 s (<mot>/detekcje/d_<od>_<do>.npz).
Rozlaczylo Colab -> uruchom jeszcze raz: gotowe kawalki sa pomijane. Tracker (McByte) czyta potem
gotowe detekcje, wiec zmiana ustawien McByte nie wymaga ponownej detekcji.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from tqdm.auto import tqdm

from ..wspolne.wideo import Wideo

DEEP_EIOU_REPO = "https://github.com/hsiangwei0903/Deep-EIoU.git"
GDOWN_ID = "1834kh10-X0Tu743fgmN7jXPVDKgq4ZqR"           # best_ckpt.pth.tar (YOLOX-X SportsMOT)


def przygotuj(katalog="/content/Deep-EIoU", ckpt_dysk="/content/drive/MyDrive/stal/weights/yolox_x_sportsmot_best_ckpt.pth.tar"):
    """Klon Deep-EIoU (tylko dla kodu YOLOX) + wagi detektora (z Dysku, a jak nie ma: gdown + kopia na Dysk).
    Zwraca (katalog_z_yolox, sciezka_wag)."""
    katalog = Path(katalog)
    if not (katalog / "Deep-EIoU" / "yolox").exists():
        shutil.rmtree(katalog, ignore_errors=True)
        subprocess.run(["git", "clone", "-q", "--depth", "1", DEEP_EIOU_REPO, str(katalog)], check=True)
    ckpt = Path("/content/best_ckpt.pth.tar") if Path("/content").exists() else katalog / "best_ckpt.pth.tar"
    if not (ckpt.exists() and ckpt.stat().st_size > 5e8):
        if ckpt_dysk and Path(ckpt_dysk).exists():
            shutil.copy(ckpt_dysk, ckpt)
        else:
            subprocess.run([sys.executable, "-m", "gdown", "--fuzzy",
                            f"https://drive.google.com/file/d/{GDOWN_ID}/view", "-O", str(ckpt)], check=True)
            if ckpt_dysk and Path(ckpt_dysk).parent.parent.exists():
                Path(ckpt_dysk).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(ckpt, ckpt_dysk)
    return str(katalog / "Deep-EIoU"), str(ckpt)


class SportsYOLOX:
    """YOLOX-X z Deep-EIoU. __call__(lista klatek BGR) -> lista (xyxy [n,4], conf [n])."""

    def __init__(self, deep_eiou_dir, ckpt_path, device="cuda", fp16=True, conf=0.1, nms=0.7,
                 test_size=(800, 1440)):
        import torch
        if deep_eiou_dir not in sys.path:
            sys.path.insert(0, deep_eiou_dir)
        from yolox.models import YOLOPAFPN, YOLOX, YOLOXHead
        from yolox.utils import fuse_model

        in_ch = [256, 512, 1024]
        depth, width = 1.33, 1.25                       # YOLOX-X, jak yolox_x_ch_sportsmot.py
        model = YOLOX(YOLOPAFPN(depth, width, in_channels=in_ch), YOLOXHead(1, width, in_channels=in_ch))
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        model = fuse_model(model.eval())
        self.torch = torch
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.fp16 = fp16 and self.device.type == "cuda"
        self.model = model.to(self.device)
        if self.fp16:
            self.model = self.model.half()
        self.conf, self.nms, self.test_size = conf, nms, test_size
        self.mean = np.array([0.485, 0.456, 0.406], np.float32)
        self.std = np.array([0.229, 0.224, 0.225], np.float32)

    def klucz(self):
        return dict(model="YOLOX-X SportsMOT", conf=self.conf, nms=self.nms, test_size=list(self.test_size))

    def _preproc(self, bgr):
        """CPU: tylko resize + ramka 114 (uint8). Normalizacja idzie na GPU w __call__ — te same operacje
        float32 w tej samej kolejnosci co w YOLOX preproc(), wynik bit w bit ten sam (test_detektor_preproc)."""
        th, tw = self.test_size
        h, w = bgr.shape[:2]
        r = min(th / h, tw / w)
        resized = cv2.resize(bgr, (int(w * r), int(h * r)), interpolation=cv2.INTER_LINEAR)
        padded = np.full((th, tw, 3), 114, np.uint8)
        padded[: resized.shape[0], : resized.shape[1]] = resized
        return padded, r

    def _normalizuj(self, x):
        """[B,H,W,3] uint8 BGR (tensor) -> [B,3,H,W] float32 RGB znormalizowany, jak preproc() w YOLOX."""
        torch = self.torch
        mean = torch.as_tensor(self.mean, device=x.device)
        std = torch.as_tensor(self.std, device=x.device)
        x = x.flip(-1).float() / 255.0
        x = (x - mean) / std
        return x.permute(0, 3, 1, 2).contiguous()

    def __call__(self, klatki_bgr, pre=None):
        """pre: gotowe (padded, r) z _preproc (np. policzone w watku czytajacym)."""
        torch = self.torch
        pre = pre or [self._preproc(k) for k in klatki_bgr]
        x = torch.from_numpy(np.stack([p[0] for p in pre])).to(self.device, non_blocking=True)
        x = self._normalizuj(x)
        x = x.half() if self.fp16 else x
        with torch.no_grad():
            outs = self.model(x).float()                         # [B, N, 6]: cx, cy, w, h, obj, cls
        wyn = []
        hw = [k.shape[:2] if k is not None else None for k in klatki_bgr]
        for out, (_, r), (h, w) in zip(outs, pre, hw):
            scores = out[:, 4] * out[:, 5]
            keep = scores >= self.conf
            out, scores = out[keep], scores[keep]
            if out.shape[0] == 0:
                wyn.append((np.zeros((0, 4), np.float32), np.zeros(0, np.float32)))
                continue
            import torchvision
            boxes = torch.stack([out[:, 0] - out[:, 2] / 2, out[:, 1] - out[:, 3] / 2,
                                 out[:, 0] + out[:, 2] / 2, out[:, 1] + out[:, 3] / 2], 1)
            idx = torchvision.ops.nms(boxes, scores, self.nms)
            boxes = (boxes[idx] / r).cpu().numpy()
            scores = scores[idx].cpu().numpy()
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w - 1)
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h - 1)
            ok = (boxes[:, 2] - boxes[:, 0] > 1) & (boxes[:, 3] - boxes[:, 1] > 1)
            wyn.append((boxes[ok].astype(np.float32), scores[ok].astype(np.float32)))
        return wyn


class Detekcje:
    """Detekcje z cache: dla(f) -> (xyxy, conf) klatki filmu f."""

    def __init__(self, frame, xyxy, conf):
        o = np.argsort(frame, kind="stable")
        self.frame, self.xyxy, self.conf = frame[o], xyxy[o], conf[o]
        u, s = np.unique(self.frame, return_index=True)
        self.zrodla = None
        self._zakres = dict(zip(u.tolist(), zip(s.tolist(), np.r_[s[1:], len(self.frame)].tolist())))

    @classmethod
    def wczytaj(cls, sciezki):
        sciezki = [sciezki] if isinstance(sciezki, (str, Path)) else list(sciezki)
        cz = [np.load(p) for p in sciezki]
        d = cls(np.concatenate([c["frame"] for c in cz]).astype(np.int64),
                np.concatenate([c["xyxy"] for c in cz]).reshape(-1, 4),
                np.concatenate([c["conf"] for c in cz]))
        d.zrodla = [str(p) for p in sciezki]          # rownolegle kawalki McByte czytaja detekcje z tych plikow
        return d

    def filtruj(self, hom, min_wys_m=0.6, max_wys_m=4.5, max_szer_m=3.5, margines_m=5.0, zapisz=None):
        """Odrzuca ramki niemozliwe dla czlowieka, z homografii (stopy = dol-srodek ramki):
          - wysokosc / szerokosc w metrach poza [min_wys_m, max_wys_m] / > max_szer_m — "duchy": YOLOX
            widzi na trawie prostokat 200x260 px tam, gdzie zawodnik ma 50 px (stal10minut: 13 z 70 ID),
          - stopy dalej niz margines_m poza linia boiska (trybuny, parking).
        Skala: px na metr przy stopach (jak srednica pilki w homografii). Przy kamerze z gory zawodnik
        wychodzi 1.4-2.3 m, wiec progi sa luzne — odrzucamy tylko rzeczy kilka razy za duze.
        Klatki bez kalibracji: bez filtra. Zwraca (nowe Detekcje, maska odrzuconych, statystyka)."""
        from ..wspolne.boisko import na_boisku
        b, f = self.xyxy.astype(np.float64), self.frame
        uv = np.c_[(b[:, 0] + b[:, 2]) / 2, b[:, 3]]
        ok_h = hom.ma(f)
        pxm = np.full(len(f), np.nan)
        pxm[ok_h] = hom.srednica_px(f[ok_h], uv[ok_h], d=1.0)
        wys, szer = (b[:, 3] - b[:, 1]) / pxm, (b[:, 2] - b[:, 0]) / pxm
        xy = np.full((len(f), 2), np.nan)
        xy[ok_h] = hom.img2pitch(f[ok_h], uv[ok_h])
        # ramka ucieta krawedzia kadru (zawodnik wchodzi/wychodzi): stopy niewidoczne, wiec "za mala" nic nie znaczy
        W, H = hom.wh if hom.wh else (np.inf, np.inf)
        przy_krawedzi = (b[:, 0] <= 2) | (b[:, 1] <= 2) | (b[:, 2] >= W - 3) | (b[:, 3] >= H - 3)
        z_rozmiaru = ok_h & ((wys > max_wys_m) | ((wys < min_wys_m) & ~przy_krawedzi) | (szer > max_szer_m))
        z_miejsca = ok_h & np.isfinite(xy).all(1) & ~na_boisku(np.nan_to_num(xy), margines_m) & ~z_rozmiaru
        odrz = z_rozmiaru | z_miejsca
        stat = dict(wszystkich=int(len(f)), bez_kalibracji=int((~ok_h).sum()), za_duze_lub_za_male=int(z_rozmiaru.sum()),
                    poza_boiskiem=int(z_miejsca.sum()), pewnych_odrzuconych=int((odrz & (self.conf >= 0.5)).sum()),
                    progi=dict(min_wys_m=min_wys_m, max_wys_m=max_wys_m, max_szer_m=max_szer_m, margines_m=margines_m))
        nowe = Detekcje(self.frame[~odrz], self.xyxy[~odrz], self.conf[~odrz])
        if zapisz is not None:
            zapisz = Path(zapisz)
            tmp = zapisz.with_suffix(".tmp.npz")
            np.savez(tmp, frame=nowe.frame, xyxy=nowe.xyxy, conf=nowe.conf)
            os.replace(tmp, zapisz)
            nowe.zrodla = [str(zapisz)]
        nowe.wys_m = wys[~odrz]
        self.wys_m, self.szer_m = wys, szer
        return nowe, odrz, stat

    def dla(self, f):
        if f not in self._zakres:
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
        s, e = self._zakres[f]
        return self.xyxy[s:e], self.conf[s:e]

    def __len__(self):
        return len(self.frame)


class _Ksztalt:
    """Zamiast pelnej klatki do __call__ idzie tylko jej rozmiar (klatka zostaje w watku czytajacym)."""
    def __init__(self, h, w):
        self.shape = (h, w, 3)


def _partie_w_tle(wid, s, e, partia, detektor, opis, glebokosc=3):
    """Watek: dekodowanie + resize + ramka (CPU) dla partii N+1, gdy GPU liczy partie N.
    Zwraca (numery klatek, rozmiary, gotowe wejscia). _partie_w_tle.czekanie = sekundy czekania GPU na CPU."""
    import queue
    import threading
    q = queue.Queue(maxsize=glebokosc)
    KONIEC = object()

    def praca():
        try:
            idx, hw, pre = [], [], []
            for f, img in wid.klatki(s, e):
                idx.append(f)
                hw.append(_Ksztalt(*img.shape[:2]))
                pre.append(detektor._preproc(img))
                if len(idx) == partia:
                    q.put((idx, hw, pre))
                    idx, hw, pre = [], [], []
            if idx:
                q.put((idx, hw, pre))
        except BaseException as ex:          # blad w watku -> do glownego
            q.put(ex)
        q.put(KONIEC)

    threading.Thread(target=praca, daemon=True).start()
    _partie_w_tle.czekanie = 0.0
    # smoothing=0: srednia od poczatku kawalka (domyslne wygladzanie pokazywalo np. 64 it/s przy 30 kl/s,
    # bo partie przychodza z kolejki seriami)
    pasek = tqdm(total=e - s, desc=opis, mininterval=2, smoothing=0)
    while True:
        t = time.time()
        x = q.get()
        _partie_w_tle.czekanie += time.time() - t
        if x is KONIEC:
            break
        if isinstance(x, BaseException):
            raise x
        yield x
        pasek.update(len(x[0]))
    pasek.close()


def wykryj(film, out_dir, detektor, f0, f1, kawalek_s=60, partia=4):
    """Detekcja na klatkach [f0, f1) w kawalkach po kawalek_s, kazdy od razu na dysk. Zwraca Detekcje."""
    wid = Wideo(film)
    kat = Path(out_dir) / "detekcje"
    kat.mkdir(parents=True, exist_ok=True)
    klucz = dict(detektor.klucz(), film=Path(film).name, wh=[wid.W, wid.H], fps=wid.fps)
    kfile = kat / "klucz.json"
    if kfile.exists() and json.loads(kfile.read_text()) != klucz:
        print("[detekcja] inne ustawienia niz w cache -> stare kawalki do kosza")
        for p in kat.glob("d_*.npz"):
            p.unlink()
    kfile.write_text(json.dumps(klucz, indent=1))

    K = max(1, int(round(kawalek_s * wid.fps)))
    granice = [(s, min(f1, s + K)) for s in range(f0, f1, K)]
    pliki, czas, kl = [], 0.0, 0
    for s, e in granice:
        p = kat / f"d_{s:07d}_{e:07d}.npz"
        pliki.append(p)
        if p.exists():
            continue
        F, B, C = [], [], []
        t0 = time.time()
        czekanie = 0.0
        for idx, hw, pre in _partie_w_tle(wid, s, e, partia, detektor, f"detekcja {s / wid.fps:.0f}-{e / wid.fps:.0f} s"):
            for f, (b, c) in zip(idx, detektor(hw, pre)):
                F.append(np.full(len(b), f, np.int32))
                B.append(b)
                C.append(c)
        czekanie = _partie_w_tle.czekanie
        dt = time.time() - t0
        czas += dt
        kl += e - s
        print(f"[detekcja] {s}-{e}: {(e - s) / dt:.1f} kl/s, czekanie na klatki {100 * czekanie / dt:.0f}% czasu "
              f"(duzo = waskie gardlo to dekodowanie CPU, nie GPU)")
        tmp = p.with_suffix(".tmp.npz")
        np.savez(tmp, frame=np.concatenate(F) if F else np.zeros(0, np.int32),
                 xyxy=np.concatenate(B) if B else np.zeros((0, 4), np.float32),
                 conf=np.concatenate(C) if C else np.zeros(0, np.float32))
        os.replace(tmp, p)
    if kl:
        print(f"[detekcja] {kl} klatek, {kl / max(czas, 1e-9):.1f} kl/s")
    d = Detekcje.wczytaj(pliki)
    n = f1 - f0
    print(f"[detekcja] klatki {f0}..{f1 - 1}: {len(d)} ramek, srednio {len(d) / max(n, 1):.1f} na klatke")
    return d


def mozaika_odrzuconych(film, det, odrz, sciezka, n=40, min_conf=0.5, seed=0):
    """Wycinki odrzuconych ramek (najpierw pewne, conf >= min_conf) z kontekstem — do obejrzenia,
    czy filtr nie wyrzuca prawdziwych zawodnikow. Zielone tlo w ramce = dobrze odrzucone."""
    idx = np.flatnonzero(odrz & (det.conf >= min_conf))
    if not len(idx):
        idx = np.flatnonzero(odrz)
    if not len(idx):
        return None
    idx = np.sort(np.random.default_rng(seed).choice(idx, min(n, len(idx)), replace=False))
    potrzebne = {}
    for i in idx:
        potrzebne.setdefault(int(det.frame[i]), []).append(i)
    wid, kafle, K = Wideo(film), [], 200
    for f, img in wid.klatki(min(potrzebne), max(potrzebne) + 1):
        for i in potrzebne.get(f, []):
            x1, y1, x2, y2 = det.xyxy[i].astype(int)
            w, h = x2 - x1, y2 - y1
            m = int(0.5 * max(w, h)) + 20
            X1, Y1, X2, Y2 = max(0, x1 - m), max(0, y1 - m), min(wid.W, x2 + m), min(wid.H, y2 + m)
            c = img[Y1:Y2, X1:X2].copy()
            cv2.rectangle(c, (x1 - X1, y1 - Y1), (x2 - X1, y2 - Y1), (0, 0, 255), 2)
            sk = K / max(c.shape[:2])
            c = cv2.resize(c, (max(1, int(c.shape[1] * sk)), max(1, int(c.shape[0] * sk))))
            kaf = np.zeros((K + 22, K, 3), np.uint8)
            kaf[:c.shape[0], :c.shape[1]] = c
            opis = f"kl {f} c{det.conf[i]:.2f}"
            if getattr(det, "wys_m", None) is not None:
                opis += f" {det.wys_m[i]:.1f}m"
            cv2.putText(kaf, opis, (3, K + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            kafle.append(kaf)
    kol = 8
    while len(kafle) % kol:
        kafle.append(np.zeros_like(kafle[0]))
    mozaika = np.vstack([np.hstack(kafle[r:r + kol]) for r in range(0, len(kafle), kol)])
    cv2.imwrite(str(sciezka), mozaika)
    return str(sciezka)
