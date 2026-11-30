# -*- coding: utf-8 -*-
"""
stal_track.py — Deep-EIoU (YOLOX-X SportsMOT + OSNet ReID) na filmie, z opcjonalna pomoca homografii.

Uruchamiac Pythonem 3.7 z katalogu Deep-EIoU/Deep-EIoU, plik lezy w tools/ (notatnik go tam kopiuje):
  python3.7 tools/stal_track.py --path film.mp4 --out wyniki/A --fp16 --fuse
  python3.7 tools/stal_track.py --path film.mp4 --out wyniki/B --fp16 --fuse \
        --calib calib.npz --cmc --bramka --poza_boiskiem

Bez --cmc/--bramka/--poza_boiskiem to ten sam algorytm co tools/demo.py (ten sam Predictor, ReID,
tracker, progi) + Twoja poprawka pustych wycinkow; roznice:
  - skala detekcji z preproc (img_info["ratio"]) zamiast stalego 1440x800 — to samo przy domyslnym
    rozmiarze, poprawne przy --tsize (dzielenie calego wiersza, z wynikami, zostawione 1:1),
  - tracker.update wolany co klatke (tez bez detekcji), wiec numeracja klatek trackera = filmu,
  - wynik zawsze do --out/tracks.txt (MOT: frame,id,x,y,w,h,score,-1,-1,-1; klatki od 0),
    wideo tylko z --wideo, statystyki do --out/info.json.
"""
from __future__ import division, print_function

import json
import os
import os.path as osp
import sys
import time

import cv2
import numpy as np
import torch

sys.path.append(".")
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))

from loguru import logger                                        # noqa: E402
from yolox.exp import get_exp                                    # noqa: E402
from yolox.utils import fuse_model, get_model_info               # noqa: E402
from yolox.utils.visualize import plot_tracking                  # noqa: E402
from yolox.tracking_utils.timer import Timer                     # noqa: E402
from tracker.Deep_EIoU import Deep_EIoU                          # noqa: E402
from reid.torchreid.utils import FeatureExtractor                # noqa: E402

from demo import make_parser, Predictor                          # noqa: E402  (tools/demo.py)
import stal_boisko                                               # noqa: E402


def dodatkowe_argumenty(parser):
    g = parser.add_argument_group("stal")
    g.add_argument("--out", required=True, help="folder wynikow (tracks.txt, info.json, wideo)")
    g.add_argument("--calib", default=None, help="calib.npz z notatnika kalibracji")
    g.add_argument("--cmc", action="store_true", help="kompensacja ruchu kamery z homografii")
    g.add_argument("--bramka", action="store_true", help="odrzucaj pary dalej na murawie niz r0 + v_max*dt")
    g.add_argument("--poza_boiskiem", action="store_true", help="wyrzuc detekcje ze stopami poza boiskiem")
    g.add_argument("--margines", type=float, default=3.0, help="[m] margines boiska dla --poza_boiskiem")
    g.add_argument("--v_max", type=float, default=9.0, help="[m/s] bramka: max predkosc zawodnika")
    g.add_argument("--r0", type=float, default=1.5, help="[m] bramka: tolerancja (szum stop, kalibracji)")
    g.add_argument("--max_s", type=float, default=0, help="licz tylko pierwsze N sekund (0 = caly film)")
    g.add_argument("--wideo", action="store_true", help="zapisz wideo z ID (wolniej)")
    return parser


def zaladuj_model(exp, args):
    if args.conf is not None:
        exp.test_conf = args.conf
    if args.nms is not None:
        exp.nmsthre = args.nms
    if args.tsize is not None:
        exp.test_size = (args.tsize, args.tsize)
    model = exp.get_model().to(args.device)
    logger.info("Model Summary: {}".format(get_model_info(model, exp.test_size)))
    model.eval()
    ckpt = torch.load(args.ckpt or "checkpoints/best_ckpt.pth.tar", map_location="cpu")
    model.load_state_dict(ckpt["model"])
    if args.fuse:
        model = fuse_model(model)
    if args.fp16:
        model = model.half()
    return Predictor(model, exp, None, None, args.device, args.fp16)


def main():
    args = dodatkowe_argumenty(make_parser()).parse_args()
    exp = get_exp(args.exp_file, args.name)
    args.device = torch.device("cuda" if args.device == "gpu" else "cpu")
    if (args.cmc or args.bramka or args.poza_boiskiem) and not args.calib:
        sys.exit("--cmc/--bramka/--poza_boiskiem wymagaja --calib")
    os.makedirs(args.out, exist_ok=True)

    predictor = zaladuj_model(exp, args)
    extractor = FeatureExtractor(model_name="osnet_x1_0", model_path="checkpoints/sports_model.pth.tar-60",
                                 device="cuda")
    emb_dim = extractor([np.zeros((64, 32, 3), dtype=np.uint8)]).shape[1]

    cap = cv2.VideoCapture(args.path)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if args.max_s:
        n = min(n, int(round(args.max_s * fps)))

    tracker = Deep_EIoU(args, frame_rate=30)
    boisko = stal_boisko.Boisko(args.calib, W, H) if args.calib else None
    if args.bramka:
        stal_boisko.wlacz_bramke(tracker, boisko, fps=fps, v_max=args.v_max, r0=args.r0)
    logger.info("film {}x{} @ {:.2f}, {} klatek | cmc={} bramka={} poza_boiskiem={}".format(
        W, H, fps, n, args.cmc, args.bramka, args.poza_boiskiem))

    vid = None
    if args.wideo:
        vid = cv2.VideoWriter(osp.join(args.out, "tracks.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    timer, wiersze, t0, przetworzone = Timer(), [], time.time(), 0
    cechy = {}          # id -> [wyglad poczatku, wyglad konca] (smooth_feat ReID) — do sklejania torow
    pusta = np.zeros((0, 7), dtype=np.float32)
    for frame_id in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        przetworzone += 1
        if frame_id % 300 == 0:
            el = time.time() - t0
            logger.info("klatka {}/{} ({:.1f} kl/s){}".format(
                frame_id, n, frame_id / max(el, 1e-6),
                "" if boisko is None else " | " + ", ".join("%s=%d" % kv for kv in sorted(boisko.stat.items()))))
        if boisko is not None:
            boisko.ustaw(frame_id)
            if args.cmc:
                boisko.kompensuj(tracker)

        outputs, img_info = predictor.inference(frame, timer)
        det = pusta
        if outputs[0] is not None:
            det = outputs[0].cpu().detach().numpy()
            # 1:1 jak demo.py: dzieli CALY wiersz (takze obj_conf i cls_conf!) przez skale. Efekt uboczny:
            # score = obj*cls rosnie ~1/skala^2 (~1.8x przy 1920x1080), czyli progi trackera dzialaja
            # nizej, niz sa wpisane. Tak zostalo nastrojone i tak "dziala bardzo dobrze" — nie ruszamy.
            det = det / img_info["ratio"]
            det = det[~np.any(det[:, 0:4] < 1, axis=1)]              # jak w demo.py: wycina krawedz
            if boisko is not None and args.poza_boiskiem:
                det = boisko.filtruj(det, args.margines)

        # Twoja poprawka: puste wycinki (ramka poza kadrem) nie wywracaja ReID
        crops, ok_mask = [], np.ones(len(det), dtype=bool)
        for i, (x1, y1, x2, y2) in enumerate(det[:, :4]):
            xa, ya = max(0, int(x1)), max(0, int(y1))
            xb, yb = min(W, int(x2)), min(H, int(y2))
            if xb <= xa or yb <= ya:
                ok_mask[i] = False
                continue
            crops.append(frame[ya:yb, xa:xb])
        det = det[ok_mask]
        embs = extractor(crops).cpu().detach().numpy() if crops else np.empty((0, emb_dim), np.float32)

        online = tracker.update(det, embs)
        tl, ids = [], []
        for t in online:
            tlwh = t.last_tlwh
            if tlwh[2] * tlwh[3] > args.min_box_area:
                tl.append(tlwh)
                ids.append(t.track_id)
                wiersze.append("{},{},{:.2f},{:.2f},{:.2f},{:.2f},{:.2f},-1,-1,-1\n".format(
                    frame_id, t.track_id, tlwh[0], tlwh[1], tlwh[2], tlwh[3], t.score))
                if t.smooth_feat is not None:
                    if t.track_id not in cechy:
                        cechy[t.track_id] = [t.smooth_feat.copy(), None]
                    cechy[t.track_id][1] = t.smooth_feat.copy()
        timer.toc()
        if vid is not None:
            vid.write(plot_tracking(frame, tl, ids, frame_id=frame_id + 1, fps=1.0 / max(timer.average_time, 1e-6)))
    cap.release()
    if vid is not None:
        vid.release()

    with open(osp.join(args.out, "tracks.txt"), "w") as f:
        f.writelines(wiersze)
    if cechy:
        ids = sorted(cechy)
        np.savez_compressed(osp.join(args.out, "cechy.npz"), id=np.array(ids),
                            poczatek=np.stack([cechy[i][0] for i in ids]).astype(np.float32),
                            koniec=np.stack([cechy[i][1] for i in ids]).astype(np.float32))
    info = dict(film=args.path, klatek=przetworzone, fps=fps, W=W, H=H, sekund=round(time.time() - t0, 1),
                cmc=args.cmc, bramka=args.bramka, poza_boiskiem=args.poza_boiskiem, margines=args.margines,
                v_max=args.v_max, r0=args.r0, calib=args.calib, track_buffer=args.track_buffer,
                statystyki=None if boisko is None else boisko.stat)
    with open(osp.join(args.out, "info.json"), "w") as f:
        json.dump(info, f, indent=1)
    logger.info("zapisano {} ({} wierszy) | {}".format(
        osp.join(args.out, "tracks.txt"), len(wiersze), info["statystyki"]))


if __name__ == "__main__":
    main()
