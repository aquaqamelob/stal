"""
v4.py — kalibracja v4 w jednym wywolaniu (notatnik `stal_v4.ipynb`):

  0. (opcja) dystorsja obiektywu k1 z bialych linii (linie_obraz.szacuj_dystorsje); dalej wszystko w obrazie
     wyprostowanym, k1 zapisane w calib.npz (Homografia / film uwzgledniaja je same),
  1. pozycja drona: gladka krzywa z surowych pozycji PnLCalib + obrot/zoom klatek (dynamiczna),
  2. ruch kamery z obrazu (ruch.ruch_obrazu), cache `ruch_obrazu.npz` (wazny dla tego samego k1),
  3. laczenie: glosowanie w czasie (awarie sieci) + punkty sieci + ruch obrazu (ruch.polacz) = wynik v4,
  4. (opcja) dociaganie do bialych linii: pomiar linii wokol biezacej kalibracji -> laczenie z liniami;
     kilka przebiegow z malejacym promieniem szukania.
Wyjscia w out_dir: calib.npz (wynik koncowy), calib_v4_bez_linii.npz, calib_bez_ruchu.npz, ruch_obrazu.npz,
jakosc.csv, pozycja_drona.csv/png, summary.txt.
"""

import time
from pathlib import Path

import numpy as np

from stal.kalibracja import dynamiczna, linie_obraz, ruch
from stal.wspolne.dystorsja import Dystorsja


def _zapisz(path, Hs, valid, fps, W, H, F0, k1):
    np.savez(path, H_img_from_pitch=Hs, valid=valid, fps=fps, width=W, height=H, start_frame=F0, k1=float(k1))


def wyprostuj_recs(recs, dys):
    if dys.zero:
        return recs
    out = []
    for r in recs:
        c = r["corr"]
        if len(c):
            c = c.copy()
            c[:, :2] = dys.wyprostuj(c[:, :2])
        out.append(dict(r, corr=c))
    return out


def kalibruj_v4(recs, film, F0, NF, W, H, fps, out_dir, wezel_s=2.0, acc_sigma=0.1, mediana_s=3.0, ruch_skala=0.5,
                ruch_cache=True, okno_glosow_s=8.0, dystorsja=True, linie=True, linie_R=(12.0, 6.0), linie_krok=3,
                sig_linia=1.0, ramki=None, procesy=None, postep=print):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    czasy = {}
    t_ = time.time()
    # 0. dystorsja
    k1, info_d = 0.0, {}
    if dystorsja:
        d0 = dynamiczna.kalibracja_dynamiczna(recs, W, H, fps, NF, wezel_s=wezel_s, acc_sigma=acc_sigma,
                                             mediana_s=mediana_s, procesy=procesy, postep=lambda s: None)
        k1, info_d = linie_obraz.szacuj_dystorsje(film, F0, NF, d0["Hs"], d0["covered"], recs, W, H, ramki=ramki,
                                                  procesy=procesy, kamera=(d0["R"], d0["f"], d0["C_t"]), postep=postep)
        czasy["dystorsja"] = time.time() - t_
    dys = Dystorsja(k1, W, H)
    recs_u = wyprostuj_recs(recs, dys)
    # 1. pozycja drona
    t_ = time.time()
    d = dynamiczna.kalibracja_dynamiczna(recs_u, W, H, fps, NF, wezel_s=wezel_s, acc_sigma=acc_sigma,
                                        mediana_s=mediana_s, procesy=procesy, postep=postep)
    czasy["pozycja"] = time.time() - t_
    # 2. ruch obrazu
    t_ = time.time()
    RU = out_dir / "ruch_obrazu.npz"
    z = np.load(RU) if RU.exists() else None
    k1_cache = float(z["k1"]) if z is not None and "k1" in z.files else 0.0
    if ruch_cache and z is not None and len(z["G"]) == NF and abs(k1_cache - k1) < 1e-3:
        G, nG = z["G"], z["n"]
        postep(f"ruch obrazu z cache: {RU}")
    else:
        G, nG = ruch.ruch_obrazu(film, F0, NF, d["Hs"], d["covered"], W, H, f=d["f"], skala=ruch_skala,
                                 procesy=procesy, dys=dys, postep=postep)
        np.savez(RU, G=G, n=nG, k1=k1)
    czasy["ruch"] = time.time() - t_
    # 3. laczenie
    t_ = time.time()
    Hs4, info = ruch.polacz(recs_u, d["Hs"], d["covered"], G, W, H, fps=fps, okno_glosow_s=okno_glosow_s,
                            procesy=procesy, postep=postep)
    czasy["laczenie"] = time.time() - t_
    valid = d["covered"] & np.isfinite(Hs4).all(axis=(1, 2))
    _zapisz(out_dir / "calib_bez_ruchu.npz", d["Hs"], d["covered"], fps, W, H, F0, k1)
    _zapisz(out_dir / "calib_v4_bez_linii.npz", Hs4, valid, fps, W, H, F0, k1)
    # 4. biale linie
    Hc, pom, e_lin = Hs4, None, {}
    if linie:
        t_ = time.time()
        for i, R in enumerate(linie_R, 1):
            pom = linie_obraz.pomiary_linii(film, F0, NF, Hc, valid, W, H, krok_klatek=linie_krok, R=R, ramki=ramki,
                                            procesy=procesy, dys=dys, postep=postep)
            Hc, _ = ruch.polacz(recs_u, d["Hs"], d["covered"], G, W, H, fps=fps, procesy=procesy, linie=pom,
                                sig_linia=sig_linia, glosowanie=info, postep=lambda s: None)
            valid = d["covered"] & np.isfinite(Hc).all(axis=(1, 2))
            postep(f"[linie] przebieg {i}/{len(linie_R)} (R {R:g} px) gotowy, {time.time() - t_:.0f} s")
        pom = linie_obraz.pomiary_linii(film, F0, NF, Hc, valid, W, H, krok_klatek=max(linie_krok, 5), R=min(linie_R),
                                        ramki=ramki, procesy=procesy, dys=dys, postep=lambda s: None)
        e_lin = {"v4 bez linii": linie_obraz.odleglosc_od_linii(pom, Hs4), "v4 + linie": linie_obraz.odleglosc_od_linii(pom, Hc)}
        czasy["linie"] = time.time() - t_
    _zapisz(out_dir / "calib.npz", Hc, valid, fps, W, H, F0, k1)
    # statystyki
    zla = info["zla"]
    e0 = ruch.blad_punktow(recs_u, d["Hs"], d["covered"])
    e1 = ruch.blad_punktow(recs_u, Hc, valid)
    sk0 = dynamiczna.skoki_murawy(d["Hs"], d["covered"], W, H)
    sk1 = dynamiczna.skoki_murawy(Hc, valid, W, H)
    alarm = np.flatnonzero(sk1 > 0.5)
    gr = np.flatnonzero(np.diff(np.r_[0, zla.astype(int), 0]))
    epizody = sorted(zip(gr[::2], gr[1::2]), key=lambda ab: ab[0] - ab[1])
    mmss = lambda k: f"{(F0 + k) / fps // 60:02.0f}:{(F0 + k) / fps % 60:04.1f}"  # noqa: E731
    C = d["C_krzywa"]
    import pandas as pd
    pd.DataFrame(dict(t_s=d["t_krzywa"], x=C[:, 0], y=C[:, 1], wysokosc=-C[:, 2])).to_csv(out_dir / "pozycja_drona.csv",
                                                                                          index=False)
    lin_kl = np.full(NF, np.nan)
    for t, v in e_lin.get("v4 + linie", {}).items():
        lin_kl[t] = v
    pd.DataFrame(dict(klatka=np.arange(F0, F0 + NF), valid=valid, awaria_sieci=zla, blad_punktow_px=e1,
                      skok_murawy_m=sk1, punkty_ruchu=nG, odleglosc_od_linii_px=lin_kl)).to_csv(out_dir / "jakosc.csv",
                                                                                                index=False)
    ok_e = ~zla
    lin_txt = ""
    if e_lin:
        a, b = (np.array(list(e_lin[k].values())) for k in ("v4 bez linii", "v4 + linie"))
        lin_txt = (f"odleglosc linii z kalibracji od bialych linii w obrazie [px] (v4 -> v4 + linie): mediana "
                   f"{np.median(a):.2f} -> {np.median(b):.2f}, p90 {np.percentile(a, 90):.2f} -> {np.percentile(b, 90):.2f}, "
                   f"p99 {np.percentile(a, 99):.2f} -> {np.percentile(b, 99):.2f}\n")
    tekst = (
        f"kalibracja v4: dystorsja {'tak' if dystorsja else 'nie'}, pozycja drona (wezly {wezel_s:g} s, acc_sigma "
        f"{acc_sigma:g}), ruch obrazu, laczenie, biale linie {'tak (R ' + '/'.join(f'{r:g}' for r in linie_R) + ' px)' if linie else 'nie'}; "
        f"klatki {F0}..{F0 + NF - 1}\n"
        f"czasy [s]: " + ", ".join(f"{k} {v:.0f}" for k, v in czasy.items()) + "\n"
        f"dystorsja obiektywu k1 = {k1:+.4f} (przesuniecie przy brzegu kadru ~{abs(k1) * W / 2:.0f} px) {info_d}\n"
        f"pokrycie: {valid.mean() * 100:.1f}% klatek\n"
        f"pozycja drona [m]: x {C[:, 0].min():.2f}..{C[:, 0].max():.2f}, y {C[:, 1].min():.2f}..{C[:, 1].max():.2f}, "
        f"wysokosc {-C[:, 2].max():.2f}..{-C[:, 2].min():.2f}\n"
        f"ruch obrazu: {np.isfinite(G[:NF - 1, 0, 0]).mean() * 100:.1f}% par klatek, punktow (mediana) {int(np.median(nG[:NF - 1]))}\n"
        f"blad punktow sieci [px] (klatki bez awarii), startowa -> koncowa: mediana {np.nanmedian(e0[ok_e]):.2f} -> "
        f"{np.nanmedian(e1[ok_e]):.2f}, p95 {np.nanpercentile(e0[ok_e], 95):.2f} -> {np.nanpercentile(e1[ok_e], 95):.2f}\n"
        + lin_txt +
        f"skoki punktu na murawie miedzy klatkami [m], startowa -> koncowa: p99 {np.nanpercentile(sk0, 99):.3f} -> "
        f"{np.nanpercentile(sk1, 99):.3f}, maks {np.nanmax(sk0):.2f} -> {np.nanmax(sk1):.2f}\n"
        f"awarie sieci naprawione ruchem obrazu: {zla.sum()} klatek ({100 * zla.mean():.1f}%), {len(epizody)} epizodow, "
        f"prog {info['prog_px']:.0f} px; najdluzsze:" + "".join(f"\n  {mmss(a)}  {(b - a) / fps:.1f} s" for a, b in epizody[:15]) +
        f"\nALARM (skok > 0.5 m miedzy klatkami): {len(alarm)} klatek" +
        "".join(f"\n  {mmss(a)}  klatka {F0 + a}  skok {sk1[a]:.1f} m" for a in alarm[:20]) + "\n")
    (out_dir / "summary.txt").write_text(tekst)
    try:
        import matplotlib
        import matplotlib.pyplot as plt
        matplotlib.use(matplotlib.get_backend())
        fig, ax = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
        for j, (nz, s) in enumerate([("x", 1), ("y", 1), ("wysokosc", -1)]):
            ax[j].plot(d["t_raw"], s * d["C_raw"][:, j], ".", ms=1, alpha=.2, color="gray")
            ax[j].plot(d["t_raw"][d["odrzucone"]], s * d["C_raw"][d["odrzucone"], j], "x", ms=3, color="red", alpha=.5)
            ax[j].plot(d["t_krzywa"], s * C[:, j], lw=1.5)
            lo, hi = np.percentile(s * d["C_raw"][:, j], [2, 98])
            ax[j].set_ylim(lo - .5, hi + .5)
            ax[j].set_ylabel(nz + " [m]")
        for a, b in epizody:
            for x in ax:
                x.axvspan(a / fps, b / fps, color="orange", alpha=.25, lw=0)
        ax[0].set_title("pozycja drona: szare = surowe PnLCalib, czerwone = odrzucone, linia = krzywa, pomaranczowe = awarie sieci")
        ax[-1].set_xlabel("czas [s]")
        plt.tight_layout()
        plt.savefig(out_dir / "pozycja_drona.png", dpi=110)
        plt.close(fig)
    except Exception as e:  # wykres nie jest konieczny
        postep(f"(bez wykresu: {e})")
    return dict(Hs=Hc, valid=valid, k1=k1, summary=tekst)


def klip_porownanie(film, calib_a, calib_b, out, od_s=0.0, dl_s=60.0, napisy=("v4", "v4 + linie"),
                    kolory=((255, 0, 255), (255, 255, 0))):
    """Krotki film: linie boiska z dwoch kalibracji naraz (np. magenta = v4, cyjan = v4 + linie)."""
    import cv2
    from stal.wspolne.boisko import linie_boiska, rysuj_linie
    from stal.wspolne.homografia import Homografia
    from stal.wspolne.wideo import Wideo, Zapis
    wid = Wideo(film)
    f0, f1 = wid.zakres(od_s, dl_s)
    ha, hb = Homografia.dla_filmu(calib_a, wid.W, wid.H), Homografia.dla_filmu(calib_b, wid.W, wid.H)
    S = linie_boiska(gestosc=2.0)
    with Zapis(out, wid.W, wid.H, wid.fps) as zap:
        for f, fr in wid.klatki(f0, f1):
            for h, kol, txt, y in ((ha, kolory[0], napisy[0], 60), (hb, kolory[1], napisy[1], 30)):
                Hm = h.macierz(f)
                if Hm is not None:
                    rysuj_linie(fr, Hm, S, kol, 2, dys=h.dys)
                cv2.putText(fr, txt, (20, wid.H - y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, kol, 2, cv2.LINE_AA)
            zap(fr)
    wid.zamknij()
    return out
