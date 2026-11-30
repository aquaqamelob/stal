"""
wersje.py — przypinanie wersji pakietow, od ktorych zalezy plik .engine (TensorRT, Ultralytics).

Plik .engine dziala tylko z ta wersja TensorRT, ktora go zbudowala. Colab co jakis czas podbija pakiety,
wiec "pip install tensorrt" w nowej sesji moze dac inna wersje -> engine z Dysku przestaje pasowac.
Rozwiazanie: przy pierwszej instalacji zapisujemy wersje do <katalog>/<modul>_wersja.txt, a kazda nastepna
sesja instaluje DOKLADNIE te wersje. Gdy sie nie da (np. nowy Python w Colabie), instalujemy najnowsza,
nadpisujemy plik i engine zbuduje sie raz od nowa (klucz engine zawiera wersje TRT, wiec nic sie nie pomiesza).

Celowo bez importu torch/tensorrt w tym procesie: wersje sprawdzamy w podprocesie, zeby zainstalowac
wlasciwa ZANIM cokolwiek ja zaimportuje.
"""

import subprocess
import sys
from pathlib import Path


def wersja(modul):
    r = subprocess.run([sys.executable, "-c", f"import {modul}; print({modul}.__version__)"],
                       capture_output=True, text=True)
    return r.stdout.strip().splitlines()[-1] if r.returncode == 0 and r.stdout.strip() else None


def _pip(*args):
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *args], capture_output=True, text=True)
    if r.returncode:
        print(r.stderr[-1500:])
    return r.returncode == 0


def przypnij(pakiet, modul, katalog):
    """Instaluje <pakiet> w wersji zapisanej w <katalog>/<modul>_wersja.txt (albo najnowszy i zapisuje)."""
    plik = Path(katalog) / f"{modul}_wersja.txt"
    cel = plik.read_text().strip() if plik.exists() else None
    jest = wersja(modul)
    if cel and jest == cel:
        print(f"[wersje] {pakiet} {jest} (przypiety)")
        return jest
    if cel:
        print(f"[wersje] instaluje {pakiet}=={cel} (zapisany na Dysku; jest: {jest})")
        if _pip(f"{pakiet}=={cel}") and wersja(modul) == cel:
            _ostrzez_import(modul)
            return cel
        print(f"[wersje] UWAGA: nie da sie zainstalowac {pakiet}=={cel} — biore najnowszy; "
              "pliki .engine zbuduja sie raz od nowa")
    if not jest or cel:
        _pip("-U", pakiet)
        jest = wersja(modul)
    if not jest:
        raise SystemExit(f"Nie udalo sie zainstalowac {pakiet}")
    plik.parent.mkdir(parents=True, exist_ok=True)
    plik.write_text(jest + "\n")
    print(f"[wersje] {pakiet} {jest} — zapisane w {plik}")
    _ostrzez_import(modul)
    return jest


def _ostrzez_import(modul):
    if modul in sys.modules:
        print(f"[wersje] UWAGA: {modul} byl juz zaimportowany w tej sesji — Runtime -> Restart session "
              "i uruchom komorki jeszcze raz")
