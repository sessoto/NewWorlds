"""
EXPERIMENTO v2: BLS POR-KOI (corrige la falla multi-planeta de la v1).

En la v1 (experiment_bls_fold.py) se corría BLS de un solo pico por estrella, así
que todos los KOIs de un sistema multi-planeta se plegaban sobre el período del
planeta MÁS FUERTE — plegando los planetas débiles en el período equivocado. Eso
NO es lo que hace inferencia: predict.py detecta múltiples períodos y pliega cada
planeta por separado.

Aquí cada KOI positivo se pliega sobre SU propio período, estimado por BLS en una
ventana alrededor del período del catálogo (BLS refina período + estima T0, sin
usar el T0 exacto). Esto:
  - Corrige el multi-planeta (cada planeta en su período, como inferencia).
  - Conserva el error realista de T0 (centrado imperfecto) que causa la
    degradación honesta.

Los NEGATIVOS no se re-pliegan: en inferencia una no-detección se pliega sobre el
pico BLS más fuerte (búsqueda completa), que es exactamente folded_bls/. Se copian.

Salida: data/folded_perkoi/ y data/folded_local_perkoi/.
Uso: TQDM_DISABLE=1 python src/experiment_bls_perkoi.py
"""
import os
import sys
import shutil

sys.path.insert(0, os.path.dirname(__file__))
import preprocess_fold as pf  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from progress import tqdm  # noqa: E402

BASE = os.path.join(os.path.dirname(__file__), "..", "data")
pf.FOLDED_DIR = os.path.join(BASE, "folded_perkoi")
pf.FOLDED_LOCAL_DIR = os.path.join(BASE, "folded_local_perkoi")
FOLDED_BLS = os.path.join(BASE, "folded_bls")
FOLDED_BLS_LOCAL = os.path.join(BASE, "folded_local_bls")
PROCESSED = os.path.join(BASE, "processed")
WINDOW = 0.20  # ±20% alrededor del período del catálogo


def find_bls_near(time, flux, target_period, window=WINDOW):
    """BLS en una ventana [P*(1-w), P*(1+w)]. Devuelve (period, t0, duration)
    del mejor pico en la ventana — la estimación BLS del período de ESTE planeta."""
    from astropy.timeseries import BoxLeastSquares
    import astropy.units as u
    try:
        durations = np.array([0.05, 0.1, 0.2, 0.3, 0.4]) * u.day
        grid = np.linspace(target_period * (1 - window),
                           target_period * (1 + window), 300) * u.day
        bls = BoxLeastSquares(time * u.day, flux)
        pg = bls.power(grid, durations, objective="snr")
        i = int(np.argmax(np.array(pg.power)))
        return (float(pg.period[i].to(u.day).value),
                float(pg.transit_time[i].to(u.day).value),
                float(pg.duration[i].to(u.day).value))
    except Exception:
        return None


def copy_negatives():
    """Copia los negativos ya plegados (folded_bls) — no cambian."""
    n = 0
    for f in os.listdir(FOLDED_BLS):
        if f.endswith("label0.csv"):
            shutil.copy2(os.path.join(FOLDED_BLS, f), os.path.join(pf.FOLDED_DIR, f))
            lf = os.path.join(FOLDED_BLS_LOCAL, f)
            if os.path.exists(lf):
                shutil.copy2(lf, os.path.join(pf.FOLDED_LOCAL_DIR, f))
            n += 1
    return n


def main():
    os.makedirs(pf.FOLDED_DIR, exist_ok=True)
    os.makedirs(pf.FOLDED_LOCAL_DIR, exist_ok=True)

    ncopied = copy_negatives()
    print(f"Negativos copiados de folded_bls: {ncopied}")

    pos = pd.read_csv(os.path.join(BASE, "raw", "labels_positive.csv"))
    pos = pos.astype({c: object for c in pos.columns if pos[c].dtype == "object"})

    ok, fail, skip, noraw = 0, 0, 0, 0
    for _, row in tqdm(list(pos.iterrows()), desc="pos per-KOI"):
        kepid = int(row["kepid"])
        fname = pf._out_fname(kepid, row.get("kepoi_name"), 1)
        outg = os.path.join(pf.FOLDED_DIR, fname)
        outl = os.path.join(pf.FOLDED_LOCAL_DIR, fname)
        if os.path.exists(outg) and os.path.exists(outl):
            skip += 1
            continue
        raw = os.path.join(PROCESSED, f"KIC_{kepid}.csv")
        if not os.path.exists(raw):
            noraw += 1
            continue
        p_cat = row.get("koi_period")
        if p_cat is None or pd.isna(p_cat) or p_cat <= 0:
            fail += 1
            continue
        try:
            d = pd.read_csv(raw)
            t, f = d["time"].values.astype(np.float64), d["flux"].values.astype(np.float64)
            res = find_bls_near(t, f, float(p_cat))
            if res is None:
                fail += 1
                continue
            period, t0, dur = res
            gok, _ = pf._process_row(t, f, period, t0, dur, outg, outl, fname)
            if gok:
                ok += 1
            else:
                fail += 1
        except Exception:
            fail += 1

    print(f"\nPositivos per-KOI: OK={ok} | Fallaron={fail} | ya hechos={skip} | sin raw={noraw}")
    idx = pf.load_folded_index()
    print(f"Total folded_perkoi: {len(idx)}  "
          f"({int((idx.label==1).sum())} pos, {int((idx.label==0).sum())} neg)")


if __name__ == "__main__":
    main()
