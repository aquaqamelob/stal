#!/usr/bin/env bash
# instaluj_py37.sh DEEP_EIOU_DIR
#
# Komendy z Twojego notatnika stal-final.ipynb (bez zadnego cache). Bledy w pojedynczych liniach
# nie przerywaja reszty — jak "!" w Colabie; rozstrzyga sprawdzenie importow na koncu.
# Jedyny dodatek: numpy 1.21.6 dla Pythona 3.7 instalowany obok systemowego numpy Debiana
# (nowy Colab ma numpy 1.26 z Debiana, ktorego pip nie umie odinstalowac).
set -uo pipefail
DEEP=${1:?DEEP_EIOU_DIR}
LOGI=/content/logi_instalacji
mkdir -p "$LOGI"; rm -f "$LOGI"/*.log
N=0
TORCHREID=https://github.com/KaiyangZhou/deep-person-reid/archive/master.zip

linia() {   # jak "!komenda" w Colabie: wykonaj, pokaz wynik, idz dalej
  N=$((N + 1)); local log; log=$(printf "%s/%02d.log" "$LOGI" "$N")
  echo "== [$N] $*" | cut -c1-150
  echo "$*" > "$log"
  if (eval "$@") >>"$log" 2>&1; then
    grep "Successfully installed" "$log" | cut -c1-300 || true
  else
    echo "== [$N] blad — idzie dalej, jak w Twoim notatniku (log: $log)"
  fi
}

linia "sudo apt-get install python3.7 python3.7-dev python3.7-distutils -y"
linia "wget -q -O /tmp/get-pip.py https://bootstrap.pypa.io/pip/3.7/get-pip.py && python3.7 /tmp/get-pip.py"
linia "python3.7 -m pip install torch==1.13.0+cu116 torchvision==0.14.0+cu116 torchaudio==0.13.0 --index-url https://download.pytorch.org/whl/cu116"
linia "python3.7 -m pip install --ignore-installed numpy==1.21.6"
linia "python3.7 -m pip install cython_bbox"
linia "python3.7 -m pip install gdown"
linia "cd \"$DEEP/reid\" && python3.7 -m pip install -r requirements.txt"
linia "python3.7 -m pip install cython_bbox"
linia "python3.7 -m pip install $TORCHREID"

SPR='import cv2, torch, torchvision, torchreid, cython_bbox, lap, loguru'
if ! python3.7 -c "$SPR" 2>/dev/null; then
  echo "== torchreid z master.zip nie wszedl — lokalna kopia reid/ z Deep-EIoU (ta sama biblioteka)"
  linia "cd \"$DEEP/reid\" && python3.7 -m pip install --no-build-isolation ."
fi
if python3.7 -c "$SPR" 2>"$LOGI/import.log"; then
  python3.7 -c "import cv2, torch; print('py3.7 OK | torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| opencv', cv2.__version__)"
  exit 0
fi
echo "!!! import nie dziala:"; tail -3 "$LOGI/import.log" | sed 's/^/!!!   /'
python3.7 -c "import torch; print('!!!   torch', torch.__version__)" 2>/dev/null || true
for f in "$LOGI"/[0-9]*.log; do
  if grep -q "error" "$f"; then
    echo "!!! --- $(head -1 "$f" | cut -c1-120)"
    grep -v "^\s*$" "$f" | grep -v "Requirement already\|Collecting\|Downloading\|Using cached\|━" | tail -30 \
      | sed 's/^/!!!   /' | cut -c1-220
  fi
done
exit 1
