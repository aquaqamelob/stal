"""
Test mot37/stal_track.py BEZ GPU i modeli: prawdziwy tracker Deep-EIoU (tracker/ z klonu), prawdziwy
make_parser z tools/demo.py, ale podstawione YOLOX (detekcje z symulacji) i OSNet (kolor wycinka).
Sprawdza cala petle: argumenty, skale detekcji, filtr poza boiskiem, kompensacje, bramke, zapis
tracks.txt / cechy.npz / info.json — zeby blad nie wyszedl dopiero w Colabie po instalacji.

DEEP_EIOU=/sciezka/Deep-EIoU/Deep-EIoU python tests/test_runner.py
"""

import json
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import cv2
import numpy as np

TU = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TU / "tests"))
sys.path.insert(0, str(TU / "src"))
import sym_mot as S                                          # noqa: E402


def falszywe_deep(tmp, sekund):
    d = tmp / "Deep"
    shutil.copytree(S.DEEP / "tracker", d / "tracker")
    (d / "tools").mkdir(parents=True)
    for f in ("stal_track.py", "stal_boisko.py"):
        shutil.copy(TU / "mot37" / f, d / "tools" / f)
    zrodlo = (S.DEEP / "tools" / "demo.py").read_text()
    parser = re.search(r"def make_parser\(\):.*?\n    return parser\n", zrodlo, re.S).group(0)
    pliki = {
        "yolox/__init__.py": "",
        "yolox/exp.py": """
            import torch
            class E:
                test_size = (800, 1440); test_conf = 0.1; nmsthre = 0.7; num_classes = 1
                def get_model(self): return torch.nn.Linear(1, 1)
            def get_exp(f, n): return E()
        """,
        "yolox/utils/__init__.py": "def fuse_model(m): return m\ndef get_model_info(m, s): return 'falszywy'\n",
        "yolox/utils/visualize.py": "def plot_tracking(im, *a, **k): return im\n",
        "yolox/tracking_utils/__init__.py": "",
        "yolox/tracking_utils/timer.py": """
            class Timer:
                average_time = 0.01
                def tic(self): pass
                def toc(self): pass
        """,
        "reid/__init__.py": "", "reid/torchreid/__init__.py": "",
        "reid/torchreid/utils.py": """
            import numpy as np, torch
            class FeatureExtractor:
                def __init__(self, **k): pass
                def __call__(self, crops):
                    out = []
                    for c in crops:
                        m = c.reshape(-1, 3).mean(0) / 255.0
                        e = np.r_[np.tile(m, 16), np.zeros(16)] + 0.01
                        out.append(e / np.linalg.norm(e))
                    return torch.tensor(np.array(out), dtype=torch.float32)
        """,
        "tools/demo.py": "import argparse, sys, numpy as np, torch\nsys.path.append('.')\n" + parser + """
class Predictor:
    def __init__(self, model, exp, trt, dec, device, fp16):
        self.det = np.load('det.npy', allow_pickle=True); self.i = 0
    def inference(self, img, timer):
        timer.tic(); r = 0.75
        d = self.det[self.i]; self.i += 1
        if not len(d): return [None], {'ratio': r}
        return [torch.tensor(d * r)], {'ratio': r}
""",
    }
    for p, txt in pliki.items():
        (d / p).parent.mkdir(parents=True, exist_ok=True)
        (d / p).write_text(textwrap.dedent(txt))
    (d / "checkpoints").mkdir()
    import torch
    torch.save({"model": torch.nn.Linear(1, 1).state_dict()}, d / "checkpoints" / "best_ckpt.pth.tar")
    # film + detekcje z symulacji (kolory druzyn na ramkach -> "ReID")
    sc = S.scena(sekund)
    rng = np.random.default_rng(1)
    vw = cv2.VideoWriter(str(tmp / "film.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (S.W, S.H))
    dets, kol = [], {0: (40, 40, 220), 1: (230, 230, 230), 2: (20, 20, 20)}
    for t in range(sc["N"]):
        det, _, box, kto = S.detekcje(sc, t, rng)
        img = np.full((S.H, S.W, 3), (40, 120, 40), np.uint8)
        for b, k in zip(box.astype(int), kto):
            c = kol[sc["druzyna"][k]] if k >= 0 else (90, 90, 160)
            cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), c, -1)
        vw.write(img)
        dets.append(det.astype(np.float32))
    vw.release()
    arr = np.empty(len(dets), dtype=object)
    arr[:] = dets
    np.save(d / "det.npy", arr, allow_pickle=True)
    S.calib_npz(sc, tmp / "calib.npz")
    return d, sc


def test_runner():
    if not (S.DEEP / "tools" / "demo.py").exists():
        print("pomijam: brak Deep-EIoU w", S.DEEP)
        return
    tmp = Path(tempfile.mkdtemp(prefix="stal_runner_"))
    deep, sc = falszywe_deep(tmp, 20)
    # srodowisko jak py3.7 w Colabie: stary numpy (np.float) i cython_bbox — tu zamienniki
    shim = tmp / "shim"
    shim.mkdir()
    (shim / "sitecustomize.py").write_text("import numpy as np\nnp.float = float\n")
    (shim / "cython_bbox.py").write_text(
        "import sys\nsys.path.insert(0, %r)\nfrom sym_mot import _bbox_overlaps as bbox_overlaps\n" % str(TU / "tests"))
    import os
    env = dict(os.environ, PYTHONPATH=str(shim))
    wyniki = {}
    for nazwa, flagi in [("A", []), ("B", ["--cmc", "--poza_boiskiem", "--bramka"])]:
        cmd = [sys.executable, "tools/stal_track.py", "--path", str(tmp / "film.mp4"), "--out", str(tmp / nazwa),
               "--fp16", "--fuse", "--device", "cpu", "--calib", str(tmp / "calib.npz"), "--max_s", "15", *flagi]
        r = subprocess.run(cmd, cwd=deep, capture_output=True, text=True, env=env)
        assert r.returncode == 0, r.stderr[-3000:]
        info = json.loads((tmp / nazwa / "info.json").read_text())
        n = sum(1 for _ in open(tmp / nazwa / "tracks.txt"))
        c = np.load(tmp / nazwa / "cechy.npz")
        print(nazwa, "klatek", info["klatek"], "| wierszy", n, "| torow z cechami", len(c["id"]), "|",
              info["statystyki"])
        assert info["klatek"] == 450 and n > 450 * 10 and len(c["id"]) > 10
        wyniki[nazwa] = info
    assert wyniki["B"]["statystyki"]["kompensacji"] > 400
    assert wyniki["A"]["statystyki"]["kompensacji"] == 0
    shutil.rmtree(tmp)


if __name__ == "__main__":
    test_runner()
    print("OK")
