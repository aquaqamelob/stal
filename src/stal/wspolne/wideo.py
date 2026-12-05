"""
wideo.py — jeden sposob czytania i zapisu filmu dla wszystkich dzialow (kalibracja, MOT, film).

Numer klatki = numer klatki FILMU liczony od 0. Wszystkie dzialy czytaja przez Wideo.klatki(), wiec nawet
gdyby przewijanie OpenCV przesunelo sie o klatke, przesunie sie tak samo wszedzie (kalibracja, tory i film
dalej do siebie pasuja). Przewijanie robimy grab() od poczatku pliku, a nie CAP_PROP_POS_FRAMES: wolniejsze,
ale klatka n to na pewno klatka n.
"""

import os
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np


class Wideo:
    def __init__(self, sciezka):
        self.sciezka = str(sciezka)
        cap = cv2.VideoCapture(self.sciezka)
        if not cap.isOpened():
            raise FileNotFoundError(f"Nie moge otworzyc filmu: {sciezka}")
        self.W, self.H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
        self.n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

    def zakres(self, start_s=0.0, dl_s=0.0):
        """Sekundy -> klatki [f0, f1). dl_s = 0 albo None: do konca filmu."""
        f0 = max(0, int(round((start_s or 0) * self.fps)))
        f1 = self.n if not dl_s else min(self.n, f0 + int(round(dl_s * self.fps)))
        if f0 >= f1:
            raise ValueError(f"Pusty zakres: start {start_s} s, dlugosc {dl_s} s, film ma {self.n / self.fps:.1f} s")
        return f0, f1

    def klatki(self, f0, f1, krok=1):
        """Generator (f, klatka BGR) dla f w [f0, f1) co `krok`. Klatki pominiete sa tylko grab() (szybko)."""
        cap = cv2.VideoCapture(self.sciezka)
        try:
            f = 0
            while f < f0 and cap.grab():
                f += 1
            while f < min(f1, self.n if self.n > 0 else f1):
                if (f - f0) % krok:
                    if not cap.grab():
                        return
                else:
                    ok, img = cap.read()
                    if not ok:
                        return
                    yield f, img
                f += 1
        finally:
            cap.release()

    def __repr__(self):
        return f"Wideo({Path(self.sciezka).name}: {self.W}x{self.H}, {self.fps:.2f} fps, {self.n} kl.)"


class Zapis:
    """Zapis klatek BGR prosto do ffmpeg (libx264), bez posredniego mp4v i drugiego kodowania."""

    def __init__(self, sciezka, W, H, fps, crf=23, preset="veryfast"):
        self.sciezka, self.tmp = str(sciezka), str(sciezka) + ".tmp.mp4"
        Path(self.sciezka).parent.mkdir(parents=True, exist_ok=True)
        self.p = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
             "-r", f"{fps}", "-i", "-", "-an", "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", self.tmp],
            stdin=subprocess.PIPE)

    def __call__(self, img):
        self.p.stdin.write(np.ascontiguousarray(img).tobytes())

    def zamknij(self):
        self.p.stdin.close()
        if self.p.wait():
            raise RuntimeError(f"ffmpeg zakonczyl sie bledem ({self.p.returncode}) przy {self.sciezka}")
        os.replace(self.tmp, self.sciezka)       # na Dysku nigdy nie lezy polowa filmu pod docelowa nazwa
        return self.sciezka

    def __enter__(self):
        return self

    def __exit__(self, typ, *_):
        if typ is None:
            self.zamknij()
        else:
            self.p.kill()


def kopia_lokalna(src, katalog="/content/lokalne"):
    """Film z Dysku Google -> dysk lokalny maszyny (odczyt z /content/drive jest kilka razy wolniejszy).
    Poza Colabem (albo gdy plik nie lezy na Dysku) zwraca sciezke bez zmian."""
    src = str(src)
    if not src.startswith("/content/drive/"):
        return src
    os.makedirs(katalog, exist_ok=True)
    dst = os.path.join(katalog, Path(src).name)
    if not (os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(src)):
        shutil.copy(src, dst + ".tmp")
        os.replace(dst + ".tmp", dst)
    return dst
