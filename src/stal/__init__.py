"""stal — analiza meczu Stali Rzeszow: pilka, homografia, MOT, interpretacja."""


def wersja():
    """Skad jest kod i jakie biblioteki: commit z instalacji pip z GitHuba (direct_url.json), albo z gita, gdy
    pakiet lezy w katalogu repo; do tego wersje bibliotek, od ktorych zalezy wynik. Drukowane w notatniku i
    zapisywane przy wynikach — wiadomo, ktory kod dal ktory log."""
    import json
    import subprocess
    from importlib import metadata
    from pathlib import Path

    w = {}
    try:
        d = json.loads(metadata.distribution("stal").read_text("direct_url.json") or "{}")
        vcs = d.get("vcs_info", {})
        if vcs:
            w.update(commit=vcs.get("commit_id", "")[:10], galaz=vcs.get("requested_revision"))
    except Exception:
        pass
    if "commit" not in w:
        try:
            kat = Path(__file__).resolve().parent
            r = subprocess.run(["git", "-C", str(kat), "rev-parse", "--short=10", "HEAD"], capture_output=True,
                               text=True, timeout=5)
            if r.returncode == 0:
                w["commit"] = r.stdout.strip()
        except Exception:
            pass
    for nazwa in ("trackers", "opencv-python", "opencv-python-headless", "torch", "numpy"):
        try:
            w[nazwa] = metadata.version(nazwa)
        except Exception:
            pass
    try:
        import cv2
        w["cv2"] = cv2.__version__
    except Exception:
        pass
    return w
