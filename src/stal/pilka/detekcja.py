"""
detekcja.py — przebieg detekcji pilki po filmie w kawalkach (domyslnie 60 s) ze wznawianiem.

Kazdy kawalek zapisuje sie od razu na Dysk (<out>/detekcje_kawalki/k_00003.npz). Rozlaczylo -> uruchom
jeszcze raz: gotowe kawalki sa pomijane. Klucz (film + model + tryb + progi) chroni przed mieszaniem
wynikow: zmiana czegokolwiek = stare kawalki ida do kosza i liczy od zera.

Wynik: <out>/detekcje_pilka.npz — det [n,6] = frame, x1, y1, x2, y2, conf (wszyscy kandydaci, max_det na
klatke); wybor wlasciwej pilki robi tor.py (szybko, na CPU, bez ponownego GPU).

Dekodowanie: OpenCV w watku w tle (GPU liczy partie N, watek czyta N+1). Pomiar czasu etapow pokazuje,
czy to dekodowanie (CPU) jest waskim gardlem — "czekanie na klatki" duzy procent = tak.
"""

import hashlib
import json
import math
import queue
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from .silnik import kopiuj_atomowo, zapisz_json


# ============================================================
# Odczyt wideo
# ============================================================
class Czytnik:
    """OpenCV; partie jako uint8 [b,3,H,W] RGB na urzadzeniu docelowym (pamiec przypieta na CUDA)."""

    def __init__(self, path, device="cuda"):
        import cv2
        self.cv2, self.path, self.device = cv2, str(path), torch.device(device)
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise SystemExit(f"Nie moge otworzyc: {path}")
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS)) or 25.0
        self.W, self.H = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.poz = 0

    def _ustaw(self, f):
        if f == self.poz:
            return
        if f < self.poz or self.poz < 0:       # przewijanie grab() od poczatku: klatka n to na pewno n
            self.cap.release()
            self.cap = self.cv2.VideoCapture(self.path)
            self.poz = 0
        while self.poz < f and self.cap.grab():
            self.poz += 1

    def partie(self, start, stop, B):
        stop = min(stop, self.n)
        self._ustaw(start)
        f0, pin = start, self.device.type == "cuda"
        while f0 < stop:
            n = min(B, stop - f0)
            buf = np.empty((n, self.H, self.W, 3), np.uint8)
            k = 0
            while k < n:
                ok, img = self.cap.read()
                if not ok:
                    break
                self.cv2.cvtColor(img, self.cv2.COLOR_BGR2RGB, dst=buf[k])
                k += 1
            self.poz += k
            if k == 0:
                return
            t = torch.from_numpy(buf[:k]).permute(0, 3, 1, 2)
            if pin:
                t = t.contiguous().pin_memory()
            yield f0, t.to(self.device, non_blocking=True)
            f0 += k
            if k < n:
                return

    def klatki(self, indeksy):
        """Wybrane klatki jako jeden tensor — do weryfikacji/porownan. Szybki seek (moze byc +-kilka klatek
        od zadanej; tu bez znaczenia, bo oba porownywane modele dostaja te same obrazy)."""
        out = []
        for f in sorted(indeksy):
            self.cap.set(self.cv2.CAP_PROP_POS_FRAMES, int(f))
            ok, img = self.cap.read()
            if not ok:
                break
            self.poz = -1                       # pozycja nieznana: nastepne partie() przewina od poczatku
            out.append(torch.from_numpy(self.cv2.cvtColor(img, self.cv2.COLOR_BGR2RGB)).permute(2, 0, 1))
        return torch.stack(out).to(self.device)


def w_tle(gen, czasy=None, glebokosc=3):
    q, KONIEC = queue.Queue(maxsize=glebokosc), object()

    def praca():
        try:
            it = iter(gen)
            while True:
                t = time.perf_counter()
                try:
                    el = next(it)
                except StopIteration:
                    break
                if czasy:
                    czasy.dodaj("dekodowanie (watek w tle)", time.perf_counter() - t)
                q.put(el)
            q.put(KONIEC)
        except BaseException as e:   # noqa: BLE001
            q.put(e)

    threading.Thread(target=praca, daemon=True).start()
    while True:
        el = q.get()
        if el is KONIEC:
            return
        if isinstance(el, BaseException):
            raise el
        yield el


# ============================================================
# Pomiar czasu
# ============================================================
class Czasy:
    def __init__(self, cuda):
        self.cuda = cuda and torch.cuda.is_available()
        self.s, self.ile, self.start = defaultdict(float), defaultdict(int), time.perf_counter()

    @contextmanager
    def __call__(self, etap):
        if self.cuda:
            torch.cuda.synchronize()
        t = time.perf_counter()
        try:
            yield
        finally:
            if self.cuda:
                torch.cuda.synchronize()
            self.dodaj(etap, time.perf_counter() - t)

    def dodaj(self, etap, s):
        self.s[etap] += s
        self.ile[etap] += 1

    def raport(self, klatki):
        cal = time.perf_counter() - self.start
        return dict(klatki=klatki, s=round(cal, 1), kl_na_s=round(klatki / max(cal, 1e-9), 1),
                    etapy={k: round(100 * v / max(cal, 1e-9), 1)
                           for k, v in sorted(self.s.items(), key=lambda x: -x[1])})


# ============================================================
# Przebieg po filmie
# ============================================================
def _klucz(video, det, n, kaw):
    st = Path(video).stat()
    return hashlib.sha256(json.dumps(dict(wideo=Path(video).name, rozmiar=st.st_size, n=n, kawalek=kaw,
                                          det=det.opis()), sort_keys=True, default=str).encode()).hexdigest()[:16]


def wykryj(video, out, det, kawalek_s=60, partia=16, max_s=0, device="cuda", nazwa_wideo=None):
    """Detekcja na calym filmie (albo pierwszych max_s s). Zwraca sciezke detekcje_pilka.npz."""
    out = Path(out)
    kdir = out / "detekcje_kawalki"
    kdir.mkdir(parents=True, exist_ok=True)
    cz = Czytnik(video, device)
    n = min(cz.n, round(max_s * cz.fps)) if max_s else cz.n
    kaw = max(1, round(kawalek_s * cz.fps))
    n_kaw = math.ceil(n / kaw)
    klucz = _klucz(video, det, n, kaw)
    pk = kdir / "klucz.json"
    if pk.exists() and json.loads(pk.read_text()).get("klucz") != klucz:
        stare = list(kdir.glob("k_*.npz"))
        print(f"[detekcja] zmienil sie film/model/ustawienia — kasuje {len(stare)} starych kawalkow")
        for p in stare:
            p.unlink()
    zapisz_json(pk, dict(klucz=klucz, wideo=nazwa_wideo or str(video), n_klatek=n, fps=cz.fps, W=cz.W, H=cz.H,
                         kawalek_klatek=kaw, detektor=det.opis()))
    gotowe = sum((kdir / f"k_{i:05d}.npz").exists() for i in range(n_kaw))
    print(f"[detekcja] {n} klatek ({n / cz.fps / 60:.1f} min) {cz.W}x{cz.H} @ {cz.fps:.2f} | "
          f"{n_kaw} kawalkow po {kawalek_s:.0f} s, gotowych {gotowe} | tryb {det.tryb} {det.opis()['imgsz']}",
          flush=True)

    czasy, klatki_teraz, t0 = Czasy(device.startswith("cuda")), 0, time.time()
    for k in range(n_kaw):
        plik = kdir / f"k_{k:05d}.npz"
        if plik.exists():
            continue
        s, e = k * kaw, min((k + 1) * kaw, n)
        wiersze, ile = [], 0
        it = w_tle(cz.partie(s, e, partia), czasy)
        while True:
            with czasy("czekanie na klatki"):
                el = next(it, None)
            if el is None:
                break
            f0, x = el
            ile += len(x)
            wyn = det(x, czasy)
            with czasy("wynik na CPU"):
                for i, d in enumerate(wyn):
                    if len(d):
                        d = d.float().cpu().numpy()
                        wiersze.append(np.column_stack([np.full(len(d), f0 + i), d]))
        arr = (np.concatenate(wiersze) if wiersze else np.zeros((0, 6))).astype(np.float32)
        tmp = plik.with_name(plik.name + ".tmp.npz")
        np.savez_compressed(tmp, det=arr, zakres=np.array([s, s + ile]))
        tmp.replace(plik)
        klatki_teraz += ile
        zostalo = n_kaw - k - 1
        tempo = klatki_teraz / max(time.time() - t0, 1e-9)
        r = czasy.raport(klatki_teraz)
        print(f"[detekcja] {k + 1}/{n_kaw} | {len(arr)} kandydatow | {r['kl_na_s']} kl/s | "
              f"zostalo ~{zostalo * kaw / max(tempo, 1e-9) / 60:.1f} min | "
              + ", ".join(f"{a} {b}%" for a, b in r["etapy"].items()), flush=True)
        if ile < e - s:
            print(f"[detekcja] UWAGA: kawalek {k}: {ile} z {e - s} klatek (koniec pliku?)")

    det_all = np.concatenate([np.load(kdir / f"k_{i:05d}.npz")["det"] for i in range(n_kaw)]) \
        if n_kaw else np.zeros((0, 6), np.float32)
    wyn = out / "detekcje_pilka.npz"
    tmp = wyn.with_name(wyn.name + ".tmp.npz")
    np.savez_compressed(tmp, det=det_all, n_klatek=n, fps=cz.fps, W=cz.W, H=cz.H)
    tmp.replace(wyn)
    if klatki_teraz:
        zapisz_json(out / "czasy_detekcji.json", czasy.raport(klatki_teraz))
    print(f"[detekcja] gotowe: {len(det_all)} kandydatow na {n} klatek -> {wyn}")
    return wyn


def kopia_lokalna(src, katalog="/content/lokalne"):
    """Film z Dysku na dysk maszyny (odczyt z Dysku jest wolny); raz, sprawdzane po rozmiarze."""
    src, dst = Path(src), Path(katalog) / Path(src).name
    if not (dst.exists() and dst.stat().st_size == src.stat().st_size):
        t = time.time()
        kopiuj_atomowo(src, dst)
        print(f"[detekcja] kopia lokalna {dst.stat().st_size / 2**20:.0f} MB w {time.time() - t:.0f} s")
    return dst
