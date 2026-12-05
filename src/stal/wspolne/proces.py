"""proces.py — uruchomienie skryptu dzialu w osobnym procesie z wyjsciem na zywo (pasek postepu w Colabie;
subprocess.run bez tego chowa caly output)."""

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
