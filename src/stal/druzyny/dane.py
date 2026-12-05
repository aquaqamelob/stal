"""
dane.py — wczytywanie plikow wynikowych analizy. Jedno miejsce, ktore zna ich format;
uzywaja go skrypty pipeline'u (ocena, podania, tozsamosci, zawodnicy, etykiety) i aplikacja.

Pliki w folderze analizy (<res>/):
  MOT_with_team.txt          wynik teams.py: 10 kolumn MOT (frame,id,x,y,w,h,conf,-1,-1,-1)
                             + kolumna 10 = team (0 = A, 1 = B, -1 = inny); bez naglowka
  tozsamosci/MOT_with_gid.txt  wynik tozsamosci.py: MOT_with_team + kolumna 11 = gid (tozsamosc)
  teams_report.json          m.in. fragment.fps, kolory druzyn

Wejscie z trackera (surowy MOT) czyta teams.py samodzielnie — to inny plik (bez kolumny team).
"""

import json
import os

import pandas as pd

MOT_TEAM = "MOT_with_team.txt"
MOT_GID = os.path.join("tozsamosci", "MOT_with_gid.txt")
KOLUMNY = ["frame", "id", "x", "y", "w", "h", "team"]      # kolumny 0-5 i 10 pliku MOT_with_team


def wczytaj_mot_z_druzyna(res, surowy=False):
    """MOT_with_team.txt -> DataFrame [frame, id, x, y, w, h, team].
    surowy=True: zwraca (surowy_plik, tabela) — surowy to caly plik 1:1 (tozsamosci.py dopisuje do niego gid)."""
    raw = pd.read_csv(os.path.join(res, MOT_TEAM), header=None)
    m = raw.iloc[:, [0, 1, 2, 3, 4, 5, 10]].copy()
    m.columns = KOLUMNY
    return (raw, m) if surowy else m


def wczytaj_mot_z_gid(res):
    """tozsamosci/MOT_with_gid.txt -> DataFrame [frame, id, x, y, w, h, team, gid]."""
    path = os.path.join(res, MOT_GID)
    if not os.path.exists(path):
        raise SystemExit("Brak tozsamosci/MOT_with_gid.txt — najpierw uruchom tozsamosci.py")
    m = pd.read_csv(path, header=None).iloc[:, [0, 1, 2, 3, 4, 5, 10, 11]].copy()
    m.columns = KOLUMNY + ["gid"]
    return m


def wczytaj_json(path):
    with open(path) as f:
        return json.load(f)


def fps_analizy(res):
    """Klatki na sekunde fragmentu (z teams_report.json)."""
    return wczytaj_json(os.path.join(res, "teams_report.json"))["fragment"]["fps"]
