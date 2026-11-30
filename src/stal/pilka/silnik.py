"""
silnik.py — model pilki: .pt -> .engine (TensorRT) z cache na Dysku + wnioskowanie na GPU.

Cache .engine
  Plik .engine dziala tylko na tym samym GPU (architektura i model karty), z ta sama wersja TensorRT
  i ze stalym rozmiarem wejscia/partii. Dlatego nazwa pliku zawiera wszystko, od czego zalezy:
     ball_<sha wag>_<GPU>_<sm80>_trt<wersja>_s640_b32_fp16.engine   (+ .json z metadanymi i weryfikacja)
  - ta sama karta + te same wagi + ten sam TRT  -> plik z Dysku, zero budowania,
  - inna karta (L4, T4, H100) -> buduje sie jej wlasny plik obok (raz), stary zostaje,
  - nowe wagi ball.pt (inny skrot) -> nowy plik; stare engine nigdy nie zostana uzyte z nowymi wagami.

Tryby
  kafelki  klatka w PELNEJ rozdzielczosci cieta na kafelki imgsz x imgsz z zakladka (pilka ma kilka px;
           po zmniejszeniu calej klatki 1080p do 640 znika). Ramki dotykajace wewnetrznej krawedzi kafelka
           sa wyrzucane (obiekt uciety — caly jest w sasiednim kafelku), duplikaty z zakladek scala NMS.
  caly     letterbox calej klatki do (h, w) — domyslnie prostokat w skali treningu (1920x1080 przy
           imgsz=1440 -> 832x1440). Wlasciwy, gdy model byl uczony na calych klatkach (train_args w ball.pt).
"""

import hashlib
import json
import re
import shutil
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision


# ============================================================
# Pliki
# ============================================================
def kopiuj_atomowo(src, dst):
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, tmp)
    tmp.replace(dst)


def zapisz_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str))
    tmp.replace(path)


def sha256_pliku(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


# ============================================================
# Model .pt: klasy i rozmiar treningowy
# ============================================================
def info_pt(pt):
    """Klasy i argumenty treningu z checkpointu Ultralytics (bez ladowania sieci na GPU)."""
    ck = torch.load(pt, map_location="cpu", weights_only=False)
    model = ck.get("model") or ck.get("ema")
    names = getattr(model, "names", None) or {}
    if isinstance(names, list):
        names = dict(enumerate(names))
    ta = ck.get("train_args") or {}
    return dict(klasy=names, imgsz_trening=ta.get("imgsz"), data=ta.get("data"), epoki=ta.get("epochs"))


def wybierz_klase(names, wymuszona=None):
    """Id klasy pilki: wymuszona > nazwa zawierajaca ball/pilka > jedyna klasa > None (wszystkie)."""
    if wymuszona is not None:
        return [int(wymuszona)]
    if len(names) == 1:
        return [int(next(iter(names)))]
    for i, n in names.items():
        if re.search(r"ball|pilk|piłk", str(n), re.I):
            return [int(i)]
    print(f"[silnik] UWAGA: nie rozpoznaje klasy pilki w {names} — biore wszystkie klasy (ustaw BALL_KLASA)")
    return None


def precyzja(half):
    """Ultralytics >= 8.4 zastapil half=True argumentem quantize=16; starsze znaja tylko half."""
    from ultralytics.cfg import DEFAULT_CFG_DICT
    if "quantize" in DEFAULT_CFG_DICT:
        return dict(quantize=16 if half else 32)
    return dict(half=half)


# ============================================================
# TensorRT: cache na Dysku
# ============================================================
def opis_gpu():
    nazwa = re.sub(r"[^A-Za-z0-9]+", "-", torch.cuda.get_device_name(0)).strip("-")
    cc = torch.cuda.get_device_capability(0)
    return nazwa, f"sm{cc[0]}{cc[1]}"


def klucz_silnika(pt, imgsz, partia, half):
    import tensorrt
    gpu, sm = opis_gpu()
    h, w = hw(imgsz)
    s = f"{h}" if h == w else f"{h}x{w}"
    return (f"{Path(pt).stem}_{sha256_pliku(pt)[:10]}_{gpu}_{sm}_trt{tensorrt.__version__}"
            f"_s{s}_b{partia}_{'fp16' if half else 'fp32'}")


def silnik(pt, katalog, imgsz, partia, half=True):
    """Sciezka .engine z cache na Dysku; buduje (raz) gdy brak dla tej karty/TRT/wag/rozmiaru."""
    nazwa = klucz_silnika(pt, imgsz, partia, half)
    cel = Path(katalog) / f"{nazwa}.engine"
    if cel.exists():
        print(f"[silnik] z Dysku: {cel.name}")
        return cel
    import tensorrt
    import ultralytics
    from ultralytics import YOLO
    print(f"[silnik] buduje {cel.name} — kilka minut, tylko raz dla tej karty i wersji TensorRT...", flush=True)
    t = time.time()
    with tempfile.TemporaryDirectory() as tmp:          # export pisze obok .pt — nie na Dysku
        lok = Path(tmp) / Path(pt).name
        shutil.copyfile(pt, lok)
        wyj = YOLO(str(lok)).export(format="engine", imgsz=list(hw(imgsz)), batch=partia, dynamic=False,
                                    device=0, verbose=False, **precyzja(half))
        kopiuj_atomowo(wyj, cel)
    gpu, sm = opis_gpu()
    zapisz_json(cel.with_suffix(".json"), dict(
        engine=cel.name, pt=str(pt), pt_sha256=sha256_pliku(pt), gpu=torch.cuda.get_device_name(0), sm=sm,
        tensorrt=tensorrt.__version__, ultralytics=ultralytics.__version__, torch=torch.__version__,
        cuda=torch.version.cuda, imgsz=list(hw(imgsz)), partia=partia, half=half,
        zbudowano=time.strftime("%Y-%m-%d %H:%M:%S"), budowa_s=round(time.time() - t)))
    print(f"[silnik] gotowe w {time.time() - t:.0f} s -> {cel}")
    return cel


def zapisz_weryfikacje(engine, wynik):
    meta = Path(engine).with_suffix(".json")
    d = json.loads(meta.read_text()) if meta.exists() else {}
    d["weryfikacja"] = dict(wynik, kiedy=time.strftime("%Y-%m-%d %H:%M:%S"))
    zapisz_json(meta, d)


def weryfikacja(engine):
    meta = Path(engine).with_suffix(".json")
    return json.loads(meta.read_text()).get("weryfikacja") if meta.exists() else None


# ============================================================
# Backend: Ultralytics (.engine albo .pt) na tensorach z GPU
# ============================================================
class BackendYolo:
    """x: float [n,3,S,S] (0..1, RGB) na GPU -> lista [k,6] (x1,y1,x2,y2,conf,cls) we wspolrzednych wejscia."""

    def __init__(self, sciezka, imgsz, conf, klasy=None, half=True, max_det=10):
        from ultralytics import YOLO
        self.model = YOLO(str(sciezka), task="detect")
        imgsz = list(hw(imgsz))
        self.imgsz, self.conf, self.klasy, self.max_det = imgsz, conf, klasy, max_det
        self.prec = precyzja(half) if str(sciezka).endswith(".pt") else {}   # .engine: precyzja z pliku
        self.plik = str(sciezka)

    def __call__(self, x):
        wyn = self.model.predict(x, imgsz=self.imgsz, conf=self.conf, classes=self.klasy, max_det=self.max_det,
                                 verbose=False, **self.prec)
        return [torch.cat([r.boxes.xyxy, r.boxes.conf[:, None], r.boxes.cls[:, None]], 1).float() for r in wyn]


# ============================================================
# Przygotowanie obrazu na GPU
# ============================================================
def hw(S):
    """imgsz jako (wysokosc, szerokosc): 1280 -> (1280, 1280), (832, 1440) -> (832, 1440)."""
    return (int(S), int(S)) if isinstance(S, (int, float)) else (int(S[0]), int(S[1]))


def rozmiar_prostokatny(imgsz_trening, W, H, krok=32):
    """Wejscie dla calej klatki w skali treningu, bez pustych pasow: dluzszy bok = imgsz treningu,
    krotszy zaokraglony w gore do wielokrotnosci 32. 1920x1080 przy 1440 -> (832, 1440): ~42% mniej
    obliczen niz kwadrat 1440x1440, ta sama skala pilki co w treningu."""
    r = imgsz_trening / max(W, H)
    up = lambda v: int(-(-round(v * r) // krok) * krok)   # noqa: E731
    return up(H), up(W)


def letterbox(x, S, dtype):
    """uint8 [b,3,H,W] -> (float [b,3,Sh,Sw], r, px, py); oryginal = (wejscie - pad) / r."""
    b, _, H, W = x.shape
    Sh, Sw = hw(S)
    r = min(Sh / H, Sw / W)
    nh, nw = round(H * r), round(W * r)
    y = x.to(dtype).div_(255.0)
    if (nh, nw) != (H, W):
        y = F.interpolate(y, size=(nh, nw), mode="bilinear", align_corners=False)
    py, px = (Sh - nh) // 2, (Sw - nw) // 2
    out = torch.full((b, 3, Sh, Sw), 114 / 255.0, dtype=dtype, device=x.device)
    out[:, :, py:py + nh, px:px + nw] = y
    return out, r, px, py


def pozycje_kafelkow(L, T, zakladka):
    if L <= T:
        return [0]
    krok = max(1, int(T * (1 - zakladka)))
    p = list(range(0, L - T + 1, krok))
    if p[-1] != L - T:
        p.append(L - T)
    return p


def kafelki(x, T, zakladka, dtype):
    """uint8 [b,3,H,W] -> (float [b*n,3,T,T], [(x0,y0)...])."""
    b, _, H, W = x.shape
    if H < T or W < T:
        x = F.pad(x, (0, max(0, T - W), 0, max(0, T - H)), value=114)
    xy = [(x0, y0) for y0 in pozycje_kafelkow(H, T, zakladka) for x0 in pozycje_kafelkow(W, T, zakladka)]
    t = torch.stack([x[:, :, y0:y0 + T, x0:x0 + T] for x0, y0 in xy], dim=1)
    return t.reshape(b * len(xy), 3, T, T).to(dtype).div_(255.0), xy


# ============================================================
# Detektor pilki
# ============================================================
class Detektor:
    """Wywolanie: uint8 [b,3,H,W] (RGB, GPU) -> lista b tensorow [k,5] (x1,y1,x2,y2,conf) w pikselach klatki."""

    def __init__(self, backend, tryb, imgsz, partia, iou=0.3, max_det=10, zakladka=0.2, dtype=None):
        assert tryb in ("kafelki", "caly")
        self.backend, self.tryb, self.partia = backend, tryb, int(partia)
        self.S = int(imgsz) if tryb == "kafelki" else hw(imgsz)
        self.iou, self.max_det, self.zakladka = iou, max_det, zakladka
        self.dtype = dtype or (torch.float16 if torch.cuda.is_available() else torch.float32)

    def opis(self):
        return dict(tryb=self.tryb, imgsz=list(hw(self.S)), partia=self.partia, iou=self.iou, max_det=self.max_det,
                    zakladka=self.zakladka, model=getattr(self.backend, "plik", type(self.backend).__name__),
                    conf=getattr(self.backend, "conf", None), klasy=getattr(self.backend, "klasy", None))

    def _partiami(self, x):
        """Silnik TRT ma stala partie: tniemy po self.partia, ostatnia dopelniamy zerami."""
        out = []
        for i in range(0, len(x), self.partia):
            cz = x[i:i + self.partia]
            n = len(cz)
            if n < self.partia:
                cz = torch.cat([cz, cz.new_zeros((self.partia - n, *cz.shape[1:]))])
            out.extend(self.backend(cz)[:n])
        return out

    def __call__(self, x, czasy=None):
        cz = czasy or _bez_pomiaru
        b, _, H, W = x.shape
        if self.tryb == "caly":
            with cz("przygotowanie"):
                xin, r, px, py = letterbox(x, self.S, self.dtype)
            with cz("inferencja"):
                det = self._partiami(xin)
            wyn = []
            for d in det:
                d = d[:, :5].clone()
                d[:, [0, 2]] = ((d[:, [0, 2]] - px) / r).clamp(0, W)
                d[:, [1, 3]] = ((d[:, [1, 3]] - py) / r).clamp(0, H)
                wyn.append(d)
            return wyn
        with cz("przygotowanie"):
            xin, xy = kafelki(x, self.S, self.zakladka, self.dtype)
        with cz("inferencja"):
            det = self._partiami(xin)
        with cz("laczenie kafelkow"):
            n, T, M = len(xy), self.S, 2.0
            wyn = []
            for i in range(b):
                czesci = []
                for j, (x0, y0) in enumerate(xy):
                    d = det[i * n + j]
                    zle = torch.zeros(len(d), dtype=torch.bool, device=d.device)
                    if x0 > 0:
                        zle |= d[:, 0] <= M
                    if y0 > 0:
                        zle |= d[:, 1] <= M
                    if x0 + T < W:
                        zle |= d[:, 2] >= T - M
                    if y0 + T < H:
                        zle |= d[:, 3] >= T - M
                    d = d[~zle]
                    off = torch.tensor([x0, y0, x0, y0], dtype=d.dtype, device=d.device)
                    czesci.append(torch.cat([d[:, :4] + off, d[:, 4:5]], 1))
                d = torch.cat(czesci) if czesci else torch.zeros((0, 5), device=x.device)
                if len(d):
                    keep = torchvision.ops.nms(d[:, :4].float(), d[:, 4].float(), self.iou)[:self.max_det]
                    d = d[keep]
                    d[:, [0, 2]] = d[:, [0, 2]].clamp(0, W)
                    d[:, [1, 3]] = d[:, [1, 3]].clamp(0, H)
                wyn.append(d)
            return wyn


class _BezPomiaru:
    def __call__(self, _etap):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


_bez_pomiaru = _BezPomiaru()


def porownaj(det_a, det_b, prog_iou=0.5):
    """Ile ramek z det_b (np. .pt) ma odpowiednik w det_a (np. .engine). Listy tensorow [k,5] na klatke."""
    znal = wszystkie = 0
    for a, b in zip(det_a, det_b):
        wszystkie += len(b)
        if len(a) and len(b):
            znal += int((torchvision.ops.box_iou(b[:, :4].float(), a[:, :4].float()).max(1).values
                         >= prog_iou).sum())
    na = sum(len(a) for a in det_a)
    return dict(ramek_wzor=wszystkie, ramek_test=na,
                odzysk=round(znal / wszystkie, 4) if wszystkie else float("nan"))


__all__ = ["silnik", "BackendYolo", "Detektor", "info_pt", "wybierz_klase", "porownaj", "rozmiar_prostokatny"]
