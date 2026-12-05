"""
kalibruj.py — kalibracja kamery PnLCalib + stabilizacja (model PTZ: kamera stoi, tylko sie obraca i zoomuje).

To jest `run_calib.py` z notatnika `kalibracja_pnlcalib_vs_nbjw` (sprawdzony na stal10minut: pozycja kamery
x=-0.5, y=55.3, wysokosc 29 m; skoki punktu na murawie 0.02 / 0.18 m po stabilizacji), z trzema zmianami:
  - fragment filmu: --start_s / --dl_s (zamiast wycinania clip.mp4 ffmpegiem),
  - calib.npz ma start_frame: wiersz i = klatka filmu start_frame + i (stal.wspolne.homografia to uwzglednia),
  - odczyt przez stal.wspolne.wideo (ten sam co MOT i film), wideo kontrolne tylko z --wideo.

Przebiegi:
  1/3 detekcja punktow (GPU) + kalibracja per klatka (CPU, oryginalny heuristic_voting co --vote_every)
  2/3 jedna pozycja kamery + dopasowanie tylko obrotu i zoomu w kazdej klatce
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
    p.add_argument("--mode", choices=["ptz", "smooth"], default="ptz")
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
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix
    from scipy.spatial.transform import Rotation as Rot
    from scipy.ndimage import median_filter, gaussian_filter1d
    from tqdm import tqdm

    from stal.wspolne.wideo import Wideo, Zapis

    inp, out = os.path.abspath(a.input), os.path.abspath(a.out_dir)
    os.makedirs(out, exist_ok=True)
    sys.path.insert(0, os.path.abspath(a.repo))
    os.chdir(a.repo)

    import torch
    import yaml
    import torchvision.transforms as T
    import torchvision.transforms.functional as TF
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

    model = load(get_cls_net, "config/hrnetv2_w48.yaml", a.weights_kp)
    model_l = load(get_cls_net_l, "config/hrnetv2_w48_l.yaml", a.weights_line)
    resize = T.Resize((540, 960))

    wid = Wideo(inp)
    W, H, fps = wid.W, wid.H, wid.fps
    F0, F1 = wid.zakres(a.start_s, a.dl_s)
    PP = np.array([W / 2, H / 2])
    MAX_ERR = a.max_err or 0.01 * W
    FS = 2.0 * W / 960  # skala Hubera [px]
    print(f"Wideo: {W}x{H} @ {fps:.2f} fps, klatki {F0}..{F1 - 1} ({(F1 - F0) / fps:.0f} s) | PnLCalib "
          f"mode={a.mode} device={dev} stride={a.stride} vote_every={a.vote_every}")

    cam = FramebyFrameCalib(iwidth=W, iheight=H, denormalize=True)

    def sync():
        if dev.startswith("cuda"):
            torch.cuda.synchronize()

    # ---------------- 1/3: detekcja + surowa kalibracja ----------------
    # recs[k]['i'] = indeks wzgledny (klatka filmu - F0)
    recs, tm = [], dict(siec=0., punkty=0., kalibracja=0.)
    nproc = 0
    for f, fr in tqdm(wid.klatki(F0, F1, a.stride), total=(F1 - F0 + a.stride - 1) // a.stride,
                      desc="1/3 detekcja+kalibracja", unit="kl", mininterval=2):
        t0 = time.time()
        x = TF.to_tensor(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(dev)
        if x.shape[-1] != 960:
            x = resize(x)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=a.fp16 and dev.startswith("cuda")):
            hm = model(x).float()
            hml = model_l(x).float()
        sync()
        t1 = time.time()
        kpd = coords_to_dict(get_keypoints_from_heatmap_batch_maxpool(hm[:, :-1, :, :]), threshold=a.kp_threshold)
        lnd = coords_to_dict(get_keypoints_from_heatmap_batch_maxpool_l(hml[:, :-1, :, :]),
                             threshold=a.line_threshold)
        k2, l2 = complete_keypoints(kpd[0], lnd[0], w=960, h=540, normalize=True)
        cam.update(k2, l2)
        corr = np.array([[v["xi"], v["yi"], v["xw"], v["yw"], v["zw"]] for v in cam.subsets["full"].values()],
                        dtype=float).reshape(-1, 5)
        t2 = time.time()
        raw = None
        if nproc % a.vote_every == 0:
            try:
                res = cam.heuristic_voting(refine_lines=a.pnl_refine)
            except Exception:
                res = None
            if res is not None and res.get("cam_params") is not None:
                cp = res["cam_params"]
                raw = dict(R=np.array(cp["rotation_matrix"], float), f=float(cp["x_focal_length"]),
                           fy=float(cp["y_focal_length"]), pp=np.array(cp["principal_point"], float),
                           C=np.array(cp["position_meters"], float), err=float(res["rep_err"]))
        t3 = time.time()
        tm["siec"] += t1 - t0
        tm["punkty"] += t2 - t1
        tm["kalibracja"] += t3 - t2
        recs.append(dict(i=f - F0, corr=corr, raw=raw))
        nproc += 1
    NF = F1 - F0
    tot = sum(tm.values())
    print("Czas na przetworzona klatke: " + ", ".join(f"{k} {v / max(nproc, 1) * 1000:.0f} ms" for k, v in tm.items())
          + f"  -> {nproc / max(tot, 1e-9):.2f} kl/s")

    # ---------------- geometria ----------------
    def proj(R, f, C, X, pp, fy=None):
        Xc = (X - C) @ R.T
        z = np.maximum(Xc[:, 2], 1e-3)
        return np.stack([f * Xc[:, 0] / z + pp[0], (fy or f) * Xc[:, 1] / z + pp[1]], 1), Xc[:, 2]

    def P_mat(R, f, C, pp, fy=None):
        K = np.array([[f, 0, pp[0]], [0, fy or f, pp[1]], [0, 0, 1.]])
        return K @ R @ np.hstack([np.eye(3), -C.reshape(3, 1)])

    def fit_frame(corr, R0, f0, C, pts=None):
        X, uv0 = corr[:, 2:], corr[:, :2]

        def res(d):
            R = Rot.from_rotvec(d[:3]).as_matrix() @ R0
            return (proj(R, np.exp(d[3]), C, X, PP)[0] - uv0).ravel()

        try:
            s = least_squares(res, [0., 0., 0., np.log(f0)], loss="huber", f_scale=FS, max_nfev=100)
        except Exception:
            return None
        e = np.hypot(*res(s.x).reshape(-1, 2).T)
        keep = e < 3 * MAX_ERR
        if pts is None and 4 <= keep.sum() < len(e):
            return fit_frame(corr[keep], Rot.from_rotvec(s.x[:3]).as_matrix() @ R0, float(np.exp(s.x[3])), C, pts=1)
        return Rot.from_rotvec(s.x[:3]).as_matrix() @ R0, float(np.exp(s.x[3])), float(np.median(e))

    valid_raw = [r for r in recs if r["raw"] is not None and r["raw"]["err"] <= MAX_ERR and len(r["corr"]) >= 6]
    print(f'Surowa kalibracja OK: {len(valid_raw)}/{sum(r["raw"] is not None for r in recs)} prob '
          f"(prog bledu {MAX_ERR:.1f} px)")
    mode = a.mode
    if mode == "ptz" and len(valid_raw) < 5:
        print("Za malo dobrych klatek do estymacji pozycji kamery -> tryb smooth")
        mode = "smooth"

    # ---------------- 2/3: pozycja kamery + dopasowanie per klatka ----------------
    fits = [None] * len(recs)
    C_fix = None
    if mode == "ptz":
        C0 = np.median([r["raw"]["C"] for r in valid_raw], axis=0)
        sel = [valid_raw[j] for j in
               np.unique(np.linspace(0, len(valid_raw) - 1, min(40, len(valid_raw))).astype(int))]
        nres = [2 * len(r["corr"]) for r in sel]

        def jres(q):
            C, o = q[:3], []
            for j, r in enumerate(sel):
                d = q[3 + 4 * j: 7 + 4 * j]
                R = Rot.from_rotvec(d[:3]).as_matrix() @ r["raw"]["R"]
                o.append((proj(R, np.exp(d[3]), C, r["corr"][:, 2:], PP)[0] - r["corr"][:, :2]).ravel())
            return np.concatenate(o)

        q0 = np.concatenate([C0] + [[0., 0., 0., np.log(r["raw"]["f"])] for r in sel])
        sp = lil_matrix((sum(nres), len(q0)), dtype=int)
        row = 0
        for j, n in enumerate(nres):
            sp[row:row + n, :3] = 1
            sp[row:row + n, 3 + 4 * j: 7 + 4 * j] = 1
            row += n
        e0 = np.median(np.abs(jres(q0)))
        try:
            jr = least_squares(jres, q0, loss="huber", f_scale=FS, jac_sparsity=sp, max_nfev=200)
            e1 = np.median(np.abs(jres(jr.x)))
            C_fix = jr.x[:3] if e1 <= e0 * 1.05 else C0
        except Exception as ex:
            print("Wspolna optymalizacja nie wyszla:", ex)
            C_fix = C0
        print(f"Pozycja kamery [m, srodek boiska = 0,0]: x={C_fix[0]:.1f} y={C_fix[1]:.1f} "
              f"wysokosc={-C_fix[2]:.1f}  (stal10minut: ok. x=-0.5 y=55.3 wysokosc=29.0)")

        prev, prev_k = None, -99
        for k, r in enumerate(tqdm(recs, desc="2/3 dopasowanie PTZ", unit="kl", mininterval=2)):
            if len(r["corr"]) < 4:
                continue
            inits = []
            if prev is not None and k - prev_k <= 5:
                inits.append(prev)
            if r["raw"] is not None:
                inits.append((r["raw"]["R"], r["raw"]["f"]))
            best = None
            for R0, f0 in inits:
                s = fit_frame(r["corr"], R0, f0, C_fix)
                if s and (best is None or s[2] < best[2]):
                    best = s
            if best and best[2] <= MAX_ERR:
                fits[k] = (best[0], best[1], C_fix)
                prev, prev_k = (best[0], best[1]), k
    else:
        for k, r in enumerate(recs):
            if r["raw"] is not None and r["raw"]["err"] <= MAX_ERR:
                fits[k] = (r["raw"]["R"], r["raw"]["f"], r["raw"]["C"])

    # ---------------- 3/3: wygladzanie ----------------
    ks = [k for k, f_ in enumerate(fits) if f_ is not None]
    if not ks:
        sys.exit("Brak jakiejkolwiek poprawnej kalibracji. Sprawdz progi (--kp_threshold) albo czy w kadrze widac linie.")
    R_ref = fits[ks[0]][0]
    tv = np.array([recs[k]["i"] for k in ks], float)
    Sv = np.array([np.r_[Rot.from_matrix(fits[k][0] @ R_ref.T).as_rotvec(), np.log(fits[k][1]),
                         fits[k][2] if mode == "smooth" else []] for k in ks])
    if len(tv) >= 9:
        med = median_filter(Sv, size=(9, 1), mode="nearest")
        good = (np.degrees(np.linalg.norm(Sv[:, :3] - med[:, :3], axis=1)) < a.outlier_deg) & \
               (np.abs(Sv[:, 3] - med[:, 3]) < 0.05)
        print(f"Odrzucone skoki (outliery): {(~good).sum()} z {len(good)}")
        tv, Sv = tv[good], Sv[good]
    Tall = np.arange(NF, dtype=float)
    S = np.stack([np.interp(Tall, tv, Sv[:, j]) for j in range(Sv.shape[1])], 1)
    if a.smooth_sigma > 0:
        S = gaussian_filter1d(S, a.smooth_sigma, axis=0, mode="nearest")
    idx = np.clip(np.searchsorted(tv, Tall), 0, len(tv) - 1)
    dist = np.minimum(np.abs(Tall - tv[idx]), np.abs(Tall - tv[np.clip(idx - 1, 0, len(tv) - 1)]))
    covered = dist <= a.max_gap_s * fps

    def final_cam(t):
        s = S[t]
        return Rot.from_rotvec(s[:3]).as_matrix() @ R_ref, float(np.exp(s[3])), (C_fix if mode == "ptz" else s[4:7])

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
             for r in recs if r["raw"] is not None and r["raw"]["err"] <= MAX_ERR]
    pairs_raw = [(raw_s[j][1], raw_s[j + 1][1]) for j in range(len(raw_s) - 1)]
    pairs_fin = [(Hs[raw_s[j][0]], Hs[raw_s[j + 1][0]]) for j in range(len(raw_s) - 1)
                 if covered[raw_s[j][0]] and covered[raw_s[j + 1][0]]]
    jr_, jf_ = jitter(pairs_raw), jitter(pairs_fin)
    summary = (f"PnLCalib mode={mode} klatki {F0}..{F1 - 1}\n"
               + (f"Pozycja kamery [m]: x={C_fix[0]:.2f} y={C_fix[1]:.2f} wysokosc={-C_fix[2]:.2f}\n"
                  if C_fix is not None else "")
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
            vote_every=5, stride=1, smooth_sigma=4.0, wideo=False, dodatkowe=()):
    """Odpala kalibracje w osobnym procesie i przepisuje jego wyjscie na zywo (pasek postepu w Colabie)."""
    cmd = [sys.executable, "-u", "-m", "stal.kalibracja.kalibruj", "--repo", repo, "--weights_kp", wagi_kp,
           "--weights_line", wagi_linie, "--input", str(film), "--out_dir", str(out_dir),
           "--start_s", str(start_s), "--dl_s", str(dl_s), "--vote_every", str(vote_every),
           "--stride", str(stride), "--smooth_sigma", str(smooth_sigma)]
    cmd += ["--fp16"] * fp16 + ["--pnl_refine"] * pnl_refine + ["--wideo"] * wideo + list(dodatkowe)
    print("$", " ".join(cmd))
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
