"""gpu.py — pomiar uzycia GPU w tle (nvidia-smi) i dobor liczby procesow do karty."""

import os
import subprocess
import threading

import numpy as np


class MonitorGPU:
    """nvidia-smi co `co_s` sekund w tle: srednie uzycie GPU [%] i maks. pamiec [GB]."""

    def __init__(self, co_s=3.0):
        self.util, self.mem, self.stop = [], [], threading.Event()
        self.t = threading.Thread(target=self._praca, args=(co_s,), daemon=True)

    def _praca(self, co_s):
        while not self.stop.wait(co_s):
            try:
                o = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                    "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
                u, m = o.stdout.strip().splitlines()[0].split(",")
                self.util.append(float(u))
                self.mem.append(float(m) / 1024)
            except Exception:
                return

    def __enter__(self):
        self.t.start()
        return self

    def __exit__(self, *_):
        self.stop.set()

    def opis(self):
        if not self.util:
            return "GPU: brak pomiaru"
        return f"GPU srednio {np.mean(self.util):.0f}% (maks. {max(self.util):.0f}%), pamiec do {max(self.mem):.1f} GB"


def pamiec_gpu_gb():
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(0).total_memory / 1e9
    except Exception:
        pass
    return 0.0


def ile_procesow(gb_na_proces, maks=8):
    """Ile procesow zmiesci sie naraz: pamiec GPU / pamiec jednego procesu, nie wiecej niz rdzeni CPU i `maks`."""
    return max(1, min(int(pamiec_gpu_gb() // gb_na_proces), os.cpu_count() or 1, maks))
