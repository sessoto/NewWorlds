"""
Análisis de fallos del test de generalización por tipo de estrella.

Lee results/star_types/per_star.csv (generado por test_star_types.py), lo cruza
con metadatos de NEA (profundidad, SNR, radio) y responde, por tipo de host:

  - Recall (ya en summary.json) + distribución de probabilidad.
  - De los planetas NO detectados: ¿son sistemáticamente más chicos / shallow /
    bajo SNR que los detectados? Si sí → el modelo falla por DETECTABILIDAD
    (mismo límite que en tipo Sol), no por el tipo de estrella en sí.
    Si los misses tienen radio/SNR similar a los hits → fallo de GENERALIZACIÓN
    específico de ese tipo de host.

Uso (correr DESPUÉS de que termine test_star_types.py):
    python src/analyze_star_types.py
"""

import os
import sys
import json
from io import StringIO

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(__file__))

# Consola Windows (cp1252) no codifica '->' (U+2192) y otros; forzar UTF-8.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

NEA_TAP     = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "star_types")
CSV_PATH    = os.path.join(RESULTS_DIR, "per_star.csv")
TYPE_ORDER  = ["M", "K", "G", "F", "A", "Gigante/subgigante"]


def fetch_nea(kepids: list[int]) -> pd.DataFrame:
    ids = ", ".join(str(k) for k in sorted(set(kepids)))
    sql = (f"SELECT kepid, koi_depth, koi_model_snr, koi_prad, koi_period, "
           f"koi_steff, koi_slogg FROM cumulative WHERE kepid IN ({ids}) "
           f"AND koi_disposition='CONFIRMED'")
    r = requests.get(NEA_TAP, params={"query": sql, "format": "csv"}, timeout=180)
    r.raise_for_status()
    df = pd.read_csv(StringIO(r.text))
    # un host puede tener varios KOIs; quedarnos con el de mayor radio (el que testeamos)
    df = df.sort_values("koi_prad", ascending=False).drop_duplicates(subset=["kepid"])
    return df


def _med(s):
    return round(float(np.nanmedian(s)), 2) if len(s) and np.isfinite(s).any() else None


def main():
    if not os.path.exists(CSV_PATH):
        print(f"No existe {CSV_PATH}. Corré test_star_types.py primero.")
        return
    res = pd.read_csv(CSV_PATH)
    ok = res[res["status"] == "ok"].copy()
    print(f"Estrellas evaluadas OK: {len(ok)} / {len(res)} "
          f"({len(res) - len(ok)} fallaron descarga/fold)\n")

    nea = fetch_nea(ok["kepid"].astype(int).tolist())
    m = ok.merge(nea[["kepid", "koi_depth", "koi_model_snr", "koi_steff"]], on="kepid", how="left")

    rows = []
    for st in TYPE_ORDER:
        g = m[m["stype"] == st]
        if len(g) == 0:
            continue
        det = g[g["detected"] == 1]
        mis = g[g["detected"] == 0]
        recall = len(det) / len(g) if len(g) else 0.0
        rows.append({
            "tipo": st, "n": len(g), "recall": round(recall, 3),
            "prob_media": round(float(g["prob"].mean()), 3),
            "rad_hit": _med(det["koi_prad"]), "rad_miss": _med(mis["koi_prad"]),
            "depth_hit": _med(det["koi_depth"]), "depth_miss": _med(mis["koi_depth"]),
            "snr_hit": _med(det["koi_model_snr"]), "snr_miss": _med(mis["koi_model_snr"]),
        })

    out = pd.DataFrame(rows)
    print("=" * 100)
    print("RECALL POR TIPO + MEDIANAS DE detectados (hit) vs perdidos (miss)")
    print("rad=radio planetario (R_Tierra) | depth=profundidad (ppm) | snr=koi_model_snr")
    print("=" * 100)
    print(out.to_string(index=False))

    print("\n--- Interpretación automática ---")
    for r in rows:
        if r["n"] < 5:
            print(f"{r['tipo']:<20}: n={r['n']} — muestra muy chica, no concluyente.")
            continue
        if r["recall"] >= 0.9:
            print(f"{r['tipo']:<20}: recall {r['recall']:.0%} — el modelo generaliza bien a este tipo.")
            continue
        # ¿los misses son más chicos/shallow que los hits? -> detectabilidad
        rad_h, rad_m = r["rad_hit"], r["rad_miss"]
        snr_h, snr_m = r["snr_hit"], r["snr_miss"]
        detectability = (rad_m is not None and rad_h is not None and rad_m < rad_h * 0.8) or \
                        (snr_m is not None and snr_h is not None and snr_m < snr_h * 0.7)
        if detectability:
            print(f"{r['tipo']:<20}: recall {r['recall']:.0%} — los perdidos son más chicos/bajo-SNR "
                  f"(rad {rad_m} vs {rad_h}, snr {snr_m} vs {snr_h}) → límite de DETECTABILIDAD, no del tipo.")
        else:
            print(f"{r['tipo']:<20}: recall {r['recall']:.0%} — los perdidos tienen radio/SNR similar a los "
                  f"detectados → posible fallo de GENERALIZACIÓN específico de este tipo de host.")

    with open(os.path.join(RESULTS_DIR, "failure_analysis.json"), "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\nGuardado: {os.path.join(RESULTS_DIR, 'failure_analysis.json')}")


if __name__ == "__main__":
    main()
