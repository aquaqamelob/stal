"""
wideo.py — jeden sposob czytania i zapisu filmu dla wszystkich dzialow (kalibracja, MOT, film).

Numer klatki = numer klatki FILMU liczony od 0. Wszystkie dzialy czytaja przez Wideo.klatki(), wiec nawet
gdyby przewijanie OpenCV przesunelo sie o klatke, przesunie sie tak samo wszedzie (kalibracja, tory i film
dalej do siebie pasuja). Przewijanie robimy grab() od poczatku pliku, a nie CAP_PROP_POS_FRAMES: wolniejsze,
ale klatka n to na pewno klatka n.

Kursor: obiekt Wideo pamieta otwarty plik i pozycje. Kolejne wywolania klatki() na kolejnych kawalkach
(detekcja co 60 s, kalibracja co 60 s) czytaja DALEJ, zamiast otwierac plik i przewijac od poczatku — wczesniej
kawalek z 44. minuty przewijal ~79 tys. klatek, czekanie roslo z kazdym kawalkiem (1% -> 40% czasu detekcji).
Cofniecie (f0 < pozycja) otwiera plik od nowa, chyba ze klatki sa jeszcze w buforze (bufor=N ostatnich klatek,
np. zakladka McByte) — wtedy leca z pamieci.
"""

import os
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np


class Wideo:
    def __init__(self, sciezka, bufor=0):
        self.sciezka = str(sciezka)
        cap = cv2.VideoCapture(self.sciezka)
        if not cap.isOpened():
            raise FileNotFoundError(f"Nie moge otworzyc filmu: {sciezka}")
        self.W, self.H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
        self.n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        self._cap, self._pos = None, 0                 # kursor: nastepna klatka do odczytu
        from collections import deque
        self._bufor = deque(maxlen=bufor) if bufor else None

    def zakres(self, start_s=0.0, dl_s=0.0):
        """Sekundy -> klatki [f0, f1). dl_s = 0 albo None: do konca filmu."""
        f0 = max(0, int(round((start_s or 0) * self.fps)))
        f1 = self.n if not dl_s else min(self.n, f0 + int(round(dl_s * self.fps)))
        if f0 >= f1:
            raise ValueError(f"Pusty zakres: start {start_s} s, dlugosc {dl_s} s, film ma {self.n / self.fps:.1f} s")
        return f0, f1

    def _otworz(self):
        if self._cap is not None:
            self._cap.release()
        self._cap, self._pos = cv2.VideoCapture(self.sciezka), 0

    def zamknij(self):
        if self._cap is not None:
            self._cap.release()
        self._cap, self._pos = None, 0

    def klatki(self, f0, f1, krok=1):
        """Generator (f, klatka BGR) dla f w [f0, f1) co `krok` (krok liczony od f0). Pominiete klatki: tylko grab().
        Czyta dalej od miejsca, gdzie skonczyl poprzedni odczyt; cofniecie = bufor albo plik od poczatku."""
        f1 = min(f1, self.n) if self.n > 0 else f1
        f = f0
        if self._bufor and f0 < self._pos and self._bufor[0][0] <= f0:       # cofniecie w zasiegu bufora
            for fb, img in list(self._bufor):
                if fb >= f1:
                    return
                if fb >= f0 and (fb - f0) % krok == 0:
                    yield fb, img.copy()
            f = self._pos
        elif self._cap is None or f0 < self._pos:
            self._otworz()
        while self._pos < f:                              # przewiniecie do f (od biezacej pozycji)
            if not self._cap.grab():
                return
            self._pos += 1
        while self._pos < f1:
            potrzebna = (self._pos - f0) % krok == 0
            if potrzebna or self._bufor is not None:
                ok, img = self._cap.read()
            else:
                ok, img = self._cap.grab(), None
            if not ok:
                return
            fb = self._pos
            self._pos += 1
            if self._bufor is not None:
                self._bufor.append((fb, img.copy()))
            if potrzebna:
                yield fb, img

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
