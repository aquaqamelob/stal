#!/usr/bin/env bash
# instaluj_py37.sh CACHE DEEP_EIOU_DIR
#
# DOSLOWNIE komendy z Twojego notatnika stal-final.ipynb, oba bloki po kolei (tak jak je uruchamiales:
# blad w jednej linii nie przerywa reszty — jak "!" w Colabie). Rozstrzyga dopiero sprawdzenie
# importow na koncu.
# Jedyna zmiana w komendach: requirements.txt z --ignore-installed — dzisiejszy Colab ma systemowy
# numpy Debiana, ktorego pip nie umie odinstalowac ("Cannot uninstall numpy 1.26.4").
# Pobrane paczki zostaja na Dysku (CACHE/pip, CACHE/apt). Pelne logi: CACHE/logi_instalacji/.
set -uo pipefail
CACHE=${1:?CACHE}; DEEP=${2:?DEEP_EIOU_DIR}
export PIP_CACHE_DIR="$CACHE/pip"
LOGI="$CACHE/logi_instalacji"
mkdir -p "$PIP_CACHE_DIR" "$CACHE/apt/partial" "$LOGI"
rm -f "$LOGI"/*.log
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

apt_py37='sudo apt-get install -y -o Dir::Cache::Archives="$CACHE/apt" python3.7 python3.7-dev python3.7-distutils'
getpip='[ -s "$CACHE/get-pip.py" ] || wget -q -O "$CACHE/get-pip.py" https://bootstrap.pypa.io/pip/3.7/get-pip.py; python3.7 "$CACHE/get-pip.py"'
torch='python3.7 -m pip install torch==1.13.0+cu116 torchvision==0.14.0+cu116 torchaudio==0.13.0 --index-url https://download.pytorch.org/whl/cu116'
reqs='cd "$DEEP/reid" && python3.7 -m pip install --ignore-installed -r requirements.txt'

echo "== ######## blok 1 (Twoja pierwsza komorka)"
linia "$apt_py37"
linia "$getpip"
linia "$torch"
linia "python3.7 -m pip install cython_bbox gdown $TORCHREID"
linia "$reqs"
linia "python3.7 -m pip install $TORCHREID"

echo "== ######## blok 2 (Twoja druga komorka)"
linia "python3.7 -m pip install cython_bbox"
linia "python3.7 -m pip install gdown"
linia "$reqs"
linia "python3.7 -m pip install $TORCHREID"

echo "== ######## sprawdzenie"
SPR='import cv2, torch, torchreid, cython_bbox, lap, loguru'
if ! python3.7 -c "$SPR" 2>/dev/null; then
  echo "== brakuje czegos — probuje lokalnej kopii reid/ z Deep-EIoU (ta sama biblioteka)"
  linia "cd \"$DEEP/reid\" && python3.7 -m pip install ."
fi
if python3.7 -c "$SPR" 2>"$LOGI/import.log"; then
  python3.7 -c "import cv2, torch, torchreid; print('py3.7 OK | torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| opencv', cv2.__version__)"
  exit 0
fi
echo "!!! import nie dziala:"
sed 's/^/!!!   /' "$LOGI/import.log" | tail -5
echo "!!! przyczyny z nieudanych krokow (linie z bledami):"
for f in "$LOGI"/[0-9]*.log; do
  if grep -qiE "error|Traceback" "$f"; then
    echo "!!! --- $(head -1 "$f" | cut -c1-120)"
    grep -iE "Error|No module|Traceback|error:|fatal|cannot|requires|not found" "$f" | grep -v "^\s*note:" \
      | sort -u | head -12 | sed 's/^/!!!   /' | cut -c1-220
  fi
done
exit 1
