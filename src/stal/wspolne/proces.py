"""proces.py — uruchomienie skryptu dzialu w osobnym procesie z wyjsciem na zywo (pasek postepu w Colabie;
subprocess.run bez tego chowa caly output)."""

import os
import subprocess
import sys


def uruchom(cmd, opis=None):
    cmd = [str(c) for c in cmd]
    print("$", " ".join(cmd) if opis is None else opis)
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0) as pr:
        while True:
            b = pr.stdout.read(256)
            if not b:
                break
            sys.stdout.write(b.decode("utf-8", "replace"))
            sys.stdout.flush()
    if pr.returncode:
        raise RuntimeError(f"{cmd[2] if len(cmd) > 2 else cmd[0]}: blad ({pr.returncode}) — szczegoly wyzej")


def modul(nazwa, *argumenty):
    """python -u -m <nazwa> <argumenty>"""
    uruchom([sys.executable, "-u", "-m", nazwa, *argumenty])


class WTle:
    """Proces w tle z wyjsciem do pliku (np. kalibracja, gdy w notebooku liczy sie detekcja).
    czekaj() przepisuje log na zywo do konca i rzuca wyjatek, jesli proces skonczyl sie bledem."""

    def __init__(self, cmd, log):
        self.cmd, self.log = [str(c) for c in cmd], str(log)
        os.makedirs(os.path.dirname(os.path.abspath(self.log)), exist_ok=True)
        self.f = open(self.log, "wb")
        self.p = subprocess.Popen(self.cmd, stdout=self.f, stderr=subprocess.STDOUT)
        print(f"[w tle] {self.cmd[3] if len(self.cmd) > 3 else self.cmd[0]} -> log: {self.log}")

    def dziala(self):
        return self.p.poll() is None

    def czekaj(self):
        import time
        with open(self.log, "rb") as r:
            while True:
                b = r.read(4096)
                if b:
                    sys.stdout.write(b.decode("utf-8", "replace"))
                    sys.stdout.flush()
                elif self.p.poll() is not None:
                    rest = r.read()
                    if rest:
                        sys.stdout.write(rest.decode("utf-8", "replace"))
                    break
                else:
                    time.sleep(1)
        self.f.close()
        if self.p.returncode:
            raise RuntimeError(f"proces w tle zakonczyl sie bledem ({self.p.returncode}) — log: {self.log}")
