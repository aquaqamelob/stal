"""
pnlcalib.py — przygotowanie PnLCalib (mguti97/PnLCalib): klon repo + wagi SV_kp / SV_lines.

Wagi (2 x 265 MB) leza na Dysku w MyDrive/stal/weights/pnlcalib/; jak ich tam nie ma, sciagamy z GitHuba
(release v1.0.0) i odkladamy kopie na Dysk, zeby kolejna sesja nie sciagala.
NIE robimy `pip install -r requirements.txt` z PnLCalib: jest zepsuty (sciezki condy), a Colab ma wszystko
(torch, opencv, scipy, pyyaml).
"""

import os
import shutil
import subprocess
import urllib.request
from pathlib import Path

REPO = "https://github.com/mguti97/PnLCalib.git"
WAGI_URL = "https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/{}"
WAGI = ("SV_kp", "SV_lines")


def przygotuj(katalog="/content/PnLCalib", wagi_dysk="/content/drive/MyDrive/stal/weights/pnlcalib"):
    """Zwraca (katalog_repo, sciezka_SV_kp, sciezka_SV_lines)."""
    katalog = Path(katalog)
    if not (katalog / "model" / "cls_hrnet.py").exists():
        shutil.rmtree(katalog, ignore_errors=True)
        subprocess.run(["git", "clone", "-q", "--depth", "1", REPO, str(katalog)], check=True)
    (katalog / "weights").mkdir(exist_ok=True)
    sciezki = []
    for w in WAGI:
        lok = katalog / "weights" / w
        dysk = Path(wagi_dysk) / w if wagi_dysk else None
        if not (lok.exists() and lok.stat().st_size > 1e8):
            if dysk is not None and dysk.exists():
                print(f"[pnlcalib] {w}: kopia z Dysku")
                shutil.copy(dysk, lok)
            else:
                print(f"[pnlcalib] {w}: pobieram z GitHuba (~265 MB)")
                urllib.request.urlretrieve(WAGI_URL.format(w), str(lok) + ".tmp")
                os.replace(str(lok) + ".tmp", lok)
        if dysk is not None and not dysk.exists() and Path(wagi_dysk).parent.exists():
            dysk.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(lok, str(dysk) + ".tmp")
            os.replace(str(dysk) + ".tmp", dysk)
        sciezki.append(str(lok))
    return str(katalog), sciezki[0], sciezki[1]
