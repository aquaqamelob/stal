#!/usr/bin/env bash
# instaluj_py37.sh CACHE DEEP_EIOU_DIR
#
# Python 3.7 + pakiety dla Deep-EIoU (te same co w Twoim notatniku), z cache na Dysku:
#   CACHE/apt/          paczki .deb python3.7 (pierwszy raz z apt, potem z Dysku)
#   CACHE/get-pip-3.7.py
#   CACHE/wheels37/     kola pip (torch 1.13 cu116 ~2 GB, cython_bbox i torchreid ZBUDOWANE raz)
#   CACHE/freeze37.txt  dokladne wersje z pierwszej udanej instalacji -> kazda nastepna identyczna
#
# Pierwszy raz: ~10-15 min i ~2.5 GB na Dysku. Potem: instalacja z Dysku bez internetu (~2-3 min).
# Zeby wymusic pobranie od nowa: usun CACHE/freeze37.txt.
set -euo pipefail
CACHE=${1:?CACHE}; DEEP=${2:?DEEP_EIOU_DIR}
PY=python3.7
APT="$CACHE/apt"; W="$CACHE/wheels37"; F="$CACHE/freeze37.txt"; GP="$CACHE/get-pip-3.7.py"
mkdir -p "$APT/partial" "$W"
TORCH=(torch==1.13.0+cu116 torchvision==0.14.0+cu116 torchaudio==0.13.0)
TORCH_IDX=https://download.pytorch.org/whl/cu116
TORCHREID=https://github.com/KaiyangZhou/deep-person-reid/archive/master.zip

echo "== 1/3 python3.7"
if ! command -v $PY >/dev/null; then
  sudo apt-get install -y -q --no-download -o Dir::Cache::Archives="$APT" python3.7 python3.7-dev python3.7-distutils \
    || sudo apt-get install -y -q -o Dir::Cache::Archives="$APT" python3.7 python3.7-dev python3.7-distutils
fi
$PY --version

echo "== 2/3 pip dla 3.7"
if ! $PY -m pip --version >/dev/null 2>&1; then
  [ -s "$GP" ] || wget -q -O "$GP" https://bootstrap.pypa.io/pip/3.7/get-pip.py
  $PY "$GP" -q
fi

echo "== 3/3 pakiety"
if [ -s "$F" ] && $PY -m pip install -q --no-index --find-links "$W" -r "$F"; then
  echo "z cache: $(wc -l < "$F") pakietow"
else
  echo "pierwsza instalacja (albo cache niepelny) — buduje kola na Dysk..."
  $PY -m pip wheel -q -w "$W" numpy Cython
  $PY -m pip install -q --no-index --find-links "$W" numpy Cython
  $PY -m pip wheel -q -w "$W" "${TORCH[@]}" --extra-index-url "$TORCH_IDX"
  $PY -m pip install -q --no-index --find-links "$W" "${TORCH[@]}"
  # cython_bbox i torchreid kompiluja rozszerzenia: bez izolacji, na zainstalowanym numpy/Cython/torch
  $PY -m pip wheel -q -w "$W" --no-build-isolation cython_bbox "$TORCHREID"
  $PY -m pip wheel -q -w "$W" gdown -r "$DEEP/reid/requirements.txt"
  $PY -m pip install -q --no-index --find-links "$W" cython_bbox torchreid gdown -r "$DEEP/reid/requirements.txt"
  # dokladne wersje; "nazwa @ url" -> "nazwa" (kolo jest w W)
  $PY -m pip freeze | sed -E 's/^([A-Za-z0-9_.-]+) @ .*/\1/' > "$F.tmp"
  $PY -m pip wheel -q -w "$W" --no-index --no-deps --find-links "$W" -r "$F.tmp" || echo "UWAGA: nie wszystkie kola w cache - nastepny raz zbuduje brakujace"
  mv "$F.tmp" "$F"
  echo "zapisane: $(wc -l < "$F") pakietow, $(du -sh "$W" | cut -f1) kol"
fi
$PY -c "import torch, torchreid, cython_bbox, lap, loguru; print('py3.7 OK | torch', torch.__version__, '| cuda', torch.cuda.is_available())"
