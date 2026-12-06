"""
kalibruj.py — kalibracja kamery PnLCalib + stabilizacja (model PTZ: kamera stoi, tylko sie obraca i zoomuje).

To jest `run_calib.py` z notatnika `kalibracja_pnlcalib_vs_nbjw` (sprawdzony na stal10minut: pozycja kamery
x=-0.5, y=55.3, wysokosc 29 m; skoki punktu na murawie 0.02 / 0.18 m po stabilizacji), z trzema zmianami:
  - fragment filmu: --start_s / --dl_s (zamiast wycinania clip.mp4 ffmpegiem),
  - calib.npz ma start_frame: wiersz i = klatka filmu start_frame + i (stal.wspolne.homografia to uwzglednia),
  - odczyt przez stal.wspolne.wideo (ten sam co MOT i film), wideo kontrolne tylko z --wideo.

Przebiegi:
  1/3 detekcja punktow (GPU, partie po --partia) + kalibracja per klatka (CPU, oryginalny heuristic_voting co
      --vote_every) — potok w watkach (stal.kalibracja.potok), kawalki co 60 s na dysk (wznawianie)
  2/3 pozycja kamery (jedna albo wolnozmienna w oknach, --pozycja) + dopasowanie tylko obrotu i zoomu w kazdej
      klatce — stal.kalibracja.ptz (bez sieci, test: tests/test_kalibracja_ptz.py)
  3/3 odrzucenie skokow + wygladzanie w czasie (+ render, jesli --wideo)

Uruchamiane jako osobny proces (`python -m stal.kalibracja.kalibruj ...` albo uruchom() z notatnika),
bo kod PnLCalib importuje sie po `os.chdir(repo)` jako pakiety `model` i `utils`.
"""

import argparse
import os
import subprocess
import sys
import time


def argumenty(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--weights_kp", required=True)
    p.add_argument("--weights_line", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--start_s", type=float, default=0.0)
    p.add_argument("--dl_s", type=float, default=0.0, help="0 = do konca filmu")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--pnl_refine", action="store_true", help="dopracowanie po liniach (PnL)")
    p.add_argument("--kp_threshold", type=float, default=0.3434)
    p.add_argument("--line_threshold", type=float, default=0.7867)
    p.add_argument("--stride", type=int, default=1, help="siec na co N-tej klatce (reszta z interpolacji PTZ)")
    p.add_argument("--vote_every", type=int, default=5,
                   help="oryginalna kalibracja (wolna, CPU) co N-ta przetworzona klatke")
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--partia", type=int, default=8, help="ile klatek naraz przez siec (GPU); 1 = jak w notatniku")
    p.add_argument("--kawalek_s", type=float, default=60.0, help="etap 1 zapisywany co tyle sekund filmu (wznawianie)")
    p.add_argument("--procesy_cpu", type=int, default=0, help="procesy kalibracji CPU (0 = rdzenie - 2, maks. 4)")
    p.add_argument("--mode", choices=["ptz", "smooth"], default="ptz")
    p.add_argument("--pozycja", choices=["auto", "stala", "okna"], default="auto",
                   help="ptz: jedna pozycja kamery (stala), wolnozmienna w oknach (okna, dron), auto = okna gdy dryf "
                        "> --prog_dryfu_m")
    p.add_argument("--okno_s", type=float, default=60.0, help="okno pozycji kamery [s]")
    p.add_argument("--prog_dryfu_m", type=float, default=0.5, help="auto: okna, gdy pozycja odchodzi o wiecej [m]")
    p.add_argument("--smooth_sigma", type=float, default=4.0, help="wygladzanie w klatkach (0 = brak)")
    p.add_argument("--outlier_deg", type=float, default=1.5)
    p.add_argument("--max_err", type=float, default=None, help="max blad reprojekcji [px], domyslnie 1%% szerokosci")
    p.add_argument("--max_gap_s", type=float, default=2.0)
    p.add_argument("--wideo", action="store_true", help="wideo kontrolne: czerwone = surowe, cyjan = stabilizowane")
    return p.parse_args(argv)


def main(argv=None):
    a = argumenty(argv)
    import numpy as np
    import cv2
    from tqdm import tqdm

    from stal.wspolne.wideo import Wideo, Zapis

    inp, out = os.path.abspath(a.input), os.path.abspath(a.out_dir)
    os.makedirs(out, exist_ok=True)
    sys.path.insert(0, os.path.abspath(a.repo))
    os.chdir(a.repo)

    import torch
    import yaml
    import torchvision.transforms as T
    from model.cls_hrnet import get_cls_net
    from model.cls_hrnet_l import get_cls_net as get_cls_net_l
    from utils.utils_calib import FramebyFrameCalib, rotation_matrix_to_pan_tilt_roll
    from utils.utils_heatmap import (get_keypoints_from_heatmap_batch_maxpool,
                                     get_keypoints_from_heatmap_batch_maxpool_l, complete_keypoints, coords_to_dict)

    dev = a.device if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        print("UWAGA: brak GPU, licze na CPU (bardzo wolno). Runtime -> Change runtime type -> GPU")

    def load(get, cfg, w):
        m = get(yaml.safe_load(open(cfg)))
        m.load_state_dict(torch.load(w, map_location=dev))
        return m.to(dev).eval()

    modele = {}

    def zaladuj():                        # dopiero gdy jest cos do policzenia (wznowienie = bez ladowania sieci)
        if not modele:
            modele["kp"] = load(get_cls_net, "config/hrnetv2_w48.yaml", a.weights_kp)
            modele["l"] = load(get_cls_net_l, "config/hrnetv2_w48_l.yaml", a.weights_line)
        return modele["kp"], modele["l"]
    resize = T.Resize((540, 960))

    wid = Wideo(inp)
    W, H, fps = wid.W, wid.H, wid.fps
    F0, F1 = wid.zakres(a.start_s, a.dl_s)
    PP = np.array([W / 2, H / 2])
    MAX_ERR = a.max_err or 0.01 * W
    FS = 2.0 * W / 960  # skala Hubera [px]
    print(f"Wideo: {W}x{H} @ {fps:.2f} fps, klatki {F0}..{F1 - 1} ({(F1 - F0) / fps:.0f} s) | PnLCalib "
          f"mode={a.mode} device={dev} stride={a.stride} vote_every={a.vote_every}")

    # ---------------- 1/3: detekcja + surowa kalibracja (partie, potok, kawalki ze wznawianiem) ----------------
    from .potok import etap1
    recs = etap1(a, wid, F0, F1, dev, zaladuj, resize, FramebyFrameCalib, out,
                 dict(get_kp=get_keypoints_from_heatmap_batch_maxpool, get_kp_l=get_keypoints_from_heatmap_batch_maxpool_l,
                      complete=complete_keypoints, to_dict=coords_to_dict))
    NF = F1 - F0

    # ---------------- 2/3 i 3/3: stal.kalibracja.ptz (testowalne bez sieci) ----------------
    from stal.kalibracja.ptz import P_mat, dobra_f, etap2, etap3, proj
    e2 = etap2(recs, a.mode, PP, FS, MAX_ERR, fps, NF, pozycja=a.pozycja, okno_s=a.okno_s,
               prog_dryfu_m=a.prog_dryfu_m,
               postep=lambda x: tqdm(x, desc="2/3 dopasowanie PTZ", unit="kl", mininterval=2))
    mode, C_fix = e2["mode"], e2["C_fix"]
    if e2["okna"]:
        import csv
        with open(os.path.join(out, "pozycja_okna.csv"), "w", newline="") as fh:
            kol = list(dict.fromkeys(k for w in e2["okna"] for k in w))
            wr = csv.DictWriter(fh, fieldnames=kol)
            wr.writeheader()
            wr.writerows(e2["okna"])
    final_cam, covered = etap3(recs, e2, NF, fps, smooth_sigma=a.smooth_sigma, outlier_deg=a.outlier_deg,
                               max_gap_s=a.max_gap_s)
    if final_cam is None:
        sys.exit("Brak jakiejkolwiek poprawnej kalibracji. Sprawdz progi (--kp_threshold) albo czy w kadrze widac linie.")

    Hs = np.full((NF, 3, 3), np.nan)
    rows = []
    for t in range(NF):
        if covered[t]:
            R, f, C = final_cam(t)
            Hs[t] = P_mat(R, f, C, PP)[:, [0, 1, 3]]
            pan, tilt, roll = np.degrees(rotation_matrix_to_pan_tilt_roll(R))
            rows.append([F0 + t, 1, pan, tilt, roll, f, *C])
        else:
            rows.append([F0 + t, 0] + [np.nan] * 7)
    rows = np.array(rows)
    np.savez(os.path.join(out, "calib.npz"), H_img_from_pitch=Hs, valid=covered, fps=fps, width=W, height=H,
             start_frame=F0)
    np.savetxt(os.path.join(out, "calib.csv"), rows, delimiter=",", fmt="%.5f",
               header="frame,valid,pan_deg,tilt_deg,roll_deg,focal_px,cam_x,cam_y,cam_z", comments="")

    # ---------- drgania: o ile metrow "skacze" ten sam piksel miedzy kolejnymi probkami ----------
    gu, gv = np.meshgrid(np.linspace(0.2, 0.8, 4) * W, np.linspace(0.45, 0.9, 3) * H)
    G = np.stack([gu.ravel(), gv.ravel(), np.ones(gu.size)])

    def ground(Hm):
        g = np.linalg.solve(Hm, G)
        return (g[:2] / g[2]).T

    def jitter(pairs):
        d = [np.median(np.linalg.norm(ground(A) - ground(B), axis=1)) for A, B in pairs]
        return (np.median(d), np.percentile(d, 95)) if d else (np.nan, np.nan)

    raw_s = [(r["i"], P_mat(r["raw"]["R"], r["raw"]["f"], r["raw"]["C"], r["raw"]["pp"], r["raw"]["fy"])[:, [0, 1, 3]])
             for r in recs if r["raw"] is not None and r["raw"]["err"] <= MAX_ERR and dobra_f(r["raw"]["f"])]
    pairs_raw = [(raw_s[j][1], raw_s[j + 1][1]) for j in range(len(raw_s) - 1)]
    pairs_fin = [(Hs[raw_s[j][0]], Hs[raw_s[j + 1][0]]) for j in range(len(raw_s) - 1)
                 if covered[raw_s[j][0]] and covered[raw_s[j + 1][0]]]
    jr_, jf_ = jitter(pairs_raw), jitter(pairs_fin)
    from stal import wersja
    summary = (f"PnLCalib mode={mode} klatki {F0}..{F1 - 1}\n"
               f"kod: {wersja()}\n"
               + (f"Pozycja kamery [m]: x={C_fix[0]:.2f} y={C_fix[1]:.2f} wysokosc={-C_fix[2]:.2f}\n"
                  if C_fix is not None else "")
               + (f"Pozycja w oknach: {e2['pozycja']}, najdalej {e2['dryf_m']:.2f} m od wspolnej "
                  f"(pozycja_okna.csv)\n" if e2["dryf_m"] is not None else "")
               + f'Pokrycie: surowe {len(raw_s)}/{sum(r["raw"] is not None for r in recs)} prob, '
               f"stabilizowane {covered.mean() * 100:.0f}% klatek\n"
               f"Skoki punktu na murawie miedzy kolejnymi probkami [m] (mediana / 95 percentyl):\n"
               f"  surowe:        {jr_[0]:.2f} / {jr_[1]:.2f}\n"
               f"  stabilizowane: {jf_[0]:.2f} / {jf_[1]:.2f}\n")
    print(summary)
    open(os.path.join(out, "summary.txt"), "w").write(summary)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ok_raw = [r for r in recs if r["raw"] is not None and r["raw"]["err"] <= MAX_ERR]
        rt = np.array([F0 + r["i"] for r in ok_raw])
        rp = np.array([np.r_[np.degrees(rotation_matrix_to_pan_tilt_roll(r["raw"]["R"])), r["raw"]["f"]]
                       for r in ok_raw]).reshape(-1, 4)
        fig, ax = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
        for j, (name, col) in enumerate([("pan [°]", 2), ("tilt [°]", 3), ("ogniskowa [px]", 5)]):
            ax[j].plot(rt / fps, rp[:, [0, 1, 3][j]], ".", ms=3, color="tab:red", label="surowe")
            ax[j].plot(rows[:, 0] / fps, rows[:, col], color="tab:cyan", lw=1.5, label="stabilizowane")
            ax[j].set_ylabel(name)
        ax[0].legend()
        ax[-1].set_xlabel("czas filmu [s]")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "parametry.png"), dpi=110)
    except Exception as ex:
        print("Wykres nie wyszedl:", ex)

    if not a.wideo:
        return

    # ---------------- render kontrolny ----------------
    from stal.wspolne.boisko import linie_boiska
    S2 = linie_boiska()
    SEG = np.c_[S2.reshape(-1, 2), np.zeros(len(S2) * 2)]

    def draw(img, R, f, C, pp, color, th, fy=None):
        uv, z = proj(R, f, C, SEG, pp, fy)
        uv, z = uv.reshape(-1, 2, 2), z.reshape(-1, 2)
        ok = (z > 0.5).all(1) & (np.abs(uv) < 4 * max(W, H)).all((1, 2))
        if ok.any():
            cv2.polylines(img, list(np.round(uv[ok]).astype(np.int32)), False, color, th, cv2.LINE_AA)

    raw_by_i = {r["i"]: r["raw"] for r in recs if r["raw"] is not None and r["raw"]["err"] <= MAX_ERR}
    final = os.path.join(out, "kontrola_kalibracji.mp4")
    last_raw = None
    with Zapis(final, W, H, fps) as zap:
        for f, fr in tqdm(wid.klatki(F0, F1), total=NF, desc="3/3 render", unit="kl", mininterval=2):
            t = f - F0
            last_raw = raw_by_i.get(t, last_raw if t % max(a.stride * a.vote_every, 1) else None)
            if last_raw is not None:
                draw(fr, last_raw["R"], last_raw["f"], last_raw["C"], last_raw["pp"], (0, 0, 255), 2, last_raw["fy"])
            if covered[t]:
                R, fo, C = final_cam(t)
                draw(fr, R, fo, C, PP, (255, 255, 0), 3)
            cv2.putText(fr, f"PnLCalib | czerwone=surowe  cyjan=stabilizowane | klatka {f}", (20, H - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            zap(fr)
    print("Gotowe:", final)


def uruchom(film, out_dir, repo, wagi_kp, wagi_linie, start_s=0.0, dl_s=0.0, fp16=True, pnl_refine=True,
            vote_every=5, stride=1, smooth_sigma=4.0, wideo=False, partia=8, procesy_cpu=0, w_tle=False, dodatkowe=(),
            pozycja="auto", okno_s=60.0):
    """Odpala kalibracje w osobnym procesie i przepisuje jego wyjscie na zywo (pasek postepu w Colabie).
    w_tle=True: nie czeka — zwraca stal.wspolne.proces.WTle (log w <out_dir>/kalibracja.log), .czekaj() pozniej;
    w tym czasie w notebooku moze liczyc sie detekcja (oba dzialy sa niezalezne)."""
    cmd = [sys.executable, "-u", "-m", "stal.kalibracja.kalibruj", "--repo", repo, "--weights_kp", wagi_kp,
           "--weights_line", wagi_linie, "--input", str(film), "--out_dir", str(out_dir),
           "--start_s", str(start_s), "--dl_s", str(dl_s), "--vote_every", str(vote_every),
           "--stride", str(stride), "--smooth_sigma", str(smooth_sigma), "--partia", str(partia)]
    cmd += ["--procesy_cpu", str(procesy_cpu), "--pozycja", pozycja, "--okno_s", str(okno_s)]
    cmd += ["--fp16"] * fp16 + ["--pnl_refine"] * pnl_refine + ["--wideo"] * wideo + list(dodatkowe)
    print("$", " ".join(cmd))
    if w_tle:
        from ..wspolne.proces import WTle
        return WTle(cmd, os.path.join(str(out_dir), "kalibracja.log"))
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0) as pr:
        while True:
            b = pr.stdout.read(256)
            if not b:
                break
            sys.stdout.write(b.decode("utf-8", "replace"))
            sys.stdout.flush()
    if pr.returncode:
        raise RuntimeError(f"kalibracja zakonczyla sie bledem ({pr.returncode}) — szczegoly wyzej")
    return os.path.join(str(out_dir), "calib.npz")


if __name__ == "__main__":
    main()
