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
        th, tw = self.test_size
        h, w = bgr.shape[:2]
        r = min(th / h, tw / w)
        resized = cv2.resize(bgr, (int(w * r), int(h * r)), interpolation=cv2.INTER_LINEAR)
        padded = np.full((th, tw, 3), 114, np.uint8)
        padded[: resized.shape[0], : resized.shape[1]] = resized
        img = padded[:, :, ::-1].astype(np.float32) / 255.0      # BGR->RGB jak preproc() w YOLOX
        img = (img - self.mean) / self.std
        return np.ascontiguousarray(img.transpose(2, 0, 1)), r

    def __call__(self, klatki_bgr):
        torch = self.torch
        pre = [self._preproc(k) for k in klatki_bgr]
        x = torch.from_numpy(np.stack([p[0] for p in pre])).to(self.device)
        x = x.half() if self.fp16 else x
        with torch.no_grad():
            outs = self.model(x).float()                         # [B, N, 6]: cx, cy, w, h, obj, cls
        wyn = []
        for out, (_, r), k in zip(outs, pre, klatki_bgr):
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
            h, w = k.shape[:2]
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
        self._zakres = dict(zip(u.tolist(), zip(s.tolist(), np.r_[s[1:], len(self.frame)].tolist())))

    @classmethod
    def wczytaj(cls, sciezki):
        sciezki = [sciezki] if isinstance(sciezki, (str, Path)) else list(sciezki)
        cz = [np.load(p) for p in sciezki]
        return cls(np.concatenate([c["frame"] for c in cz]).astype(np.int64),
                   np.concatenate([c["xyxy"] for c in cz]).reshape(-1, 4),
                   np.concatenate([c["conf"] for c in cz]))

    def dla(self, f):
        if f not in self._zakres:
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
        s, e = self._zakres[f]
        return self.xyxy[s:e], self.conf[s:e]

    def __len__(self):
        return len(self.frame)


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
        F, B, C, bufor, idx = [], [], [], [], []
        t0 = time.time()

        def licz():
            for f, (b, c) in zip(idx, detektor(bufor)):
                F.append(np.full(len(b), f, np.int32))
                B.append(b)
                C.append(c)
            bufor.clear()
            idx.clear()

        for f, img in tqdm(wid.klatki(s, e), total=e - s, desc=f"detekcja {s / wid.fps:.0f}-{e / wid.fps:.0f} s",
                           mininterval=2):
            bufor.append(img)
            idx.append(f)
            if len(bufor) == partia:
                licz()
        if bufor:
            licz()
        czas += time.time() - t0
        kl += e - s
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
