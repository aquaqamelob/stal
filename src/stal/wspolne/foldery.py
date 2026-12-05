"""
foldery.py — gdzie kazdy dzial zapisuje wyniki. Jeden film (i fragment) = jeden katalog, w nim folder na dzial:

    <WYNIKI>/<film>[_od<start>s_<dl>s]/
        kalibracja/   calib.npz, calib.csv, summary.txt, parametry.png, [kontrola_kalibracji.mp4]
        mot/          detekcje/ (cache YOLOX co 60 s), kawalki/ (McByte co N min), tory.txt, tory_info.json
        druzyny/      MOT_with_team.txt, teams_report.json, ocena/ (mozaiki), tozsamosci/ (MOT_with_gid.txt ...)
        pilka/        tor_pilki.csv ...
        film/         film.mp4, pozycje.csv

Fragment w nazwie, bo kalibracja z testu na 1. minucie nie moze sie pomylic z kalibracja calego meczu.
"""

from dataclasses import dataclass
from pathlib import Path

DZIALY = ("kalibracja", "mot", "druzyny", "pilka", "film")


def nazwa_fragmentu(film, start_s=0, dl_s=0):
    stem = Path(film).stem
    if not start_s and not dl_s:
        return stem
    return f"{stem}_od{start_s:g}s_{dl_s:g}s" if dl_s else f"{stem}_od{start_s:g}s"


@dataclass
class Foldery:
    korzen: Path

    @classmethod
    def dla(cls, wyniki, film, start_s=0, dl_s=0):
        return cls(Path(wyniki) / nazwa_fragmentu(film, start_s, dl_s))

    def __getattr__(self, dzial):
        if dzial in DZIALY:
            p = self.korzen / dzial
            p.mkdir(parents=True, exist_ok=True)
            return p
        raise AttributeError(dzial)

    def __repr__(self):
        return f"Foldery({self.korzen})"
