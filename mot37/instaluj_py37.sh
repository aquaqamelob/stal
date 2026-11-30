#!/usr/bin/env bash
# instaluj_py37.sh CACHE DEEP_EIOU_DIR
#
# DOKLADNIE komendy z Twojego dzialajacego notatnika (stal-final.ipynb), w tej samej kolejnosci.
# Jedyna roznica: pip i apt trzymaja pobrane (i raz zbudowane, np. cython_bbox, torchreid) paczki
# na Dysku w CACHE/pip i CACHE/apt — kolejna sesja nie sciaga torcha (~2 GB) od nowa.
# Konczy sie bledem, jesli ktorys krok nie wyszedl (zeby notatnik sie zatrzymal).
set -euo pipefail
CACHE=${1:?CACHE}; DEEP=${2:?DEEP_EIOU_DIR}
export PIP_CACHE_DIR="$CACHE/pip"
mkdir -p "$PIP_CACHE_DIR" "$CACHE/apt/partial"
ETAP="start"
trap 'echo "!!! BLAD w kroku: $ETAP"' ERR

ETAP="apt python3.7"; echo "== $ETAP"
sudo apt-get install -y -o Dir::Cache::Archives="$CACHE/apt" python3.7 python3.7-dev python3.7-distutils

ETAP="get-pip"; echo "== $ETAP"
[ -s "$CACHE/get-pip.py" ] || wget -q -O "$CACHE/get-pip.py" https://bootstrap.pypa.io/pip/3.7/get-pip.py
python3.7 "$CACHE/get-pip.py"

ETAP="torch 1.13 cu116"; echo "== $ETAP"
python3.7 -m pip install torch==1.13.0+cu116 torchvision==0.14.0+cu116 \
  torchaudio==0.13.0 --index-url https://download.pytorch.org/whl/cu116

ETAP="cython_bbox"; echo "== $ETAP"
python3.7 -m pip install cython_bbox
ETAP="gdown"; echo "== $ETAP"
python3.7 -m pip install gdown

ETAP="reid/requirements.txt"; echo "== $ETAP"
(cd "$DEEP/reid" && python3.7 -m pip install -r requirements.txt)

ETAP="torchreid (deep-person-reid master)"; echo "== $ETAP"
python3.7 -m pip install https://github.com/KaiyangZhou/deep-person-reid/archive/master.zip

ETAP="sprawdzenie"; echo "== $ETAP"
python3.7 -c "import cv2, torch, torchreid, cython_bbox, lap, loguru; print('py3.7 OK | torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| opencv', cv2.__version__)"
