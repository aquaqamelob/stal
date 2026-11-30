#!/usr/bin/env bash
# instaluj_py37.sh CACHE DEEP_EIOU_DIR
#
# Komendy z Twojego dzialajacego notatnika (stal-final.ipynb). Zmiany tylko tam, gdzie u Ciebie krok
# padal po cichu (komorki z ! nie zatrzymuja sie na bledzie) i dzialal dopiero przy powtorce:
#   - cython_bbox i torchreid PO reid/requirements.txt i bez izolacji budowania: ich setup.py
#     importuje numpy i Cython, ktore przychodza z requirements,
#   - --ignore-installed przy requirements: python3.7 widzi systemowe pakiety Debiana (numpy 1.26),
#     ktorych pip nie umie odinstalowac,
#   - torchreid: najpierw master.zip (jak u Ciebie), w razie bledu lokalna kopia reid/ z Deep-EIoU.
# Pobrane i zbudowane paczki zostaja na Dysku (CACHE/pip, CACHE/apt).
# Przy bledzie wypisuje ostatnie linie pip (prefiks !!!) i konczy sie kodem != 0.
set -uo pipefail
CACHE=${1:?CACHE}; DEEP=${2:?DEEP_EIOU_DIR}
export PIP_CACHE_DIR="$CACHE/pip"
mkdir -p "$PIP_CACHE_DIR" "$CACHE/apt/partial"
LOG=$(mktemp)
PIP=(python3.7 -m pip install)

krok() {   # krok "opis" polecenie... -> 0/1; przy bledzie ostatnie linie z prefiksem !!!
  local opis=$1; shift
  echo "== $opis"
  if "$@" >"$LOG" 2>&1; then grep "Successfully installed" "$LOG" || true; return 0; fi
  echo "!!! krok nie wyszedl: $opis — ostatnie linie:"
  grep -v "^\s*$" "$LOG" | tail -25 | sed 's/^/!!!   /'
  return 1
}
stop() { echo "!!! PRZERWANE na kroku: $1"; exit 1; }

krok "apt python3.7" sudo apt-get install -y -o Dir::Cache::Archives="$CACHE/apt" \
  python3.7 python3.7-dev python3.7-distutils || stop "apt"
[ -s "$CACHE/get-pip.py" ] || wget -q -O "$CACHE/get-pip.py" https://bootstrap.pypa.io/pip/3.7/get-pip.py
krok "get-pip" python3.7 "$CACHE/get-pip.py" || stop "get-pip"
krok "torch 1.13 cu116" "${PIP[@]}" torch==1.13.0+cu116 torchvision==0.14.0+cu116 torchaudio==0.13.0 \
  --index-url https://download.pytorch.org/whl/cu116 || stop "torch"
krok "gdown" "${PIP[@]}" gdown || stop "gdown"
krok "reid/requirements.txt" "${PIP[@]}" --ignore-installed -r "$DEEP/reid/requirements.txt" || stop "requirements"
krok "cython_bbox" "${PIP[@]}" --no-build-isolation cython_bbox || stop "cython_bbox"
krok "torchreid (deep-person-reid master, jak u Ciebie)" "${PIP[@]}" --no-build-isolation \
    https://github.com/KaiyangZhou/deep-person-reid/archive/master.zip \
  || krok "torchreid (lokalna kopia reid/ z Deep-EIoU)" "${PIP[@]}" --no-build-isolation "$DEEP/reid" \
  || stop "torchreid"
krok "sprawdzenie importow" python3.7 -c "import cv2, torch, torchreid, cython_bbox, lap, loguru" || stop "importy"
python3.7 -c "import cv2, torch; print('py3.7 OK | torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| opencv', cv2.__version__)"
