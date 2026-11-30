#!/usr/bin/env bash
# instaluj_py37.sh CACHE DEEP_EIOU_DIR
#
# Komendy z Twojego dzialajacego notatnika (stal-final.ipynb); kolejnosc jak przy jego DRUGIM przejsciu
# (cython_bbox po requirements.txt — inaczej nie ma numpy/Cython do kompilacji).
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

ETAP="gdown"; echo "== $ETAP"
python3.7 -m pip install gdown

# --ignore-installed: python3.7 widzi pakiety systemowe Debiana (np. numpy 1.26 dla Pythona systemowego),
# ktorych pip nie umie odinstalowac. Instalujemy obok (do /usr/local/lib/python3.7, ktory jest wczesniej
# na sciezce), zamiast podmieniac systemowe.
ETAP="reid/requirements.txt"; echo "== $ETAP"
(cd "$DEEP/reid" && python3.7 -m pip install --ignore-installed -r requirements.txt)

# cython_bbox PO requirements: jego setup.py potrzebuje juz zainstalowanych numpy i Cython (przychodza
# z requirements.txt). W Twoim notatniku pierwsza proba padala i dzialalo dopiero przy powtorce bloku.
ETAP="cython_bbox"; echo "== $ETAP"
python3.7 -m pip install cython_bbox

ETAP="torchreid (deep-person-reid master)"; echo "== $ETAP"
python3.7 -m pip install https://github.com/KaiyangZhou/deep-person-reid/archive/master.zip

ETAP="sprawdzenie"; echo "== $ETAP"
python3.7 -c "import cv2, torch, torchreid, cython_bbox, lap, loguru; print('py3.7 OK | torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| opencv', cv2.__version__)"
