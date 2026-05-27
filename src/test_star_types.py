"""
Test de generalización por tipo de estrella.

Pregunta: ¿el modelo (entrenado solo sobre estrellas tipo Sol, Teff 5300-6300K,
logg 4.0-4.5) reconoce tránsitos de planetas confirmados en OTROS tipos de
estrellas? — enanas M, K, F, A y gigantes/subgigantes.

Método (SIN TLS): como son planetas confirmados, ya conocemos el período del
catálogo NEA. Plegamos cada curva en su efeméride conocida (igual que el
preprocesamiento de positivos en training) y clasificamos. Mide directamente la
capacidad del modelo de reconocer un tránsito real en cada tipo de host, sin el
confound de la búsqueda de período.

Se excluyen binarias eclipsantes (koi_fpflag_ec=1).
Por estrella se usa el planeta de mayor radio (el más detectable) — mide el
"techo" de detección por tipo. Una entrada por estrella.

Uso:
    python src/test_star_types.py --count-only     # solo cuenta por tipo (rápido)
    python src/test_star_types.py                  # test completo, hasta 100/tipo
    python src/test_star_types.py --per-type 50
"""

import os
import sys
import json
import argparse
from io import StringIO

import numpy as np
import pandas as pd
import requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from pipeline import download_and_clean
from preprocess_fold import fold_to_bins, fold_to_local_view, N_BINS, N_BINS_LOCAL
from predict_new_stars import load_model, predict_folded

NEA_TAP     = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "star_types")
CSV_PATH    = os.path.join(RESULTS_DIR, "per_star.csv")

# Orden de tipos para reporte (frío -> caliente, gigantes aparte)
TYPE_ORDER = ["M", "K", "G", "F", "A", "Gigante/subgigante"]


def classify_type(teff: float, logg: float) -> str | None:
    """Tipo espectral por Teff; gigantes/subgigantes por logg bajo (evolucionadas)."""
    if teff is None or logg is None or not np.isfinite(teff) or not np.isfinite(logg):
        return None
    if logg < 3.9:
        return "Gigante/subgigante"
    if teff >= 7500:
        return "A"
    if teff >= 6000:
        return "F"
    if teff >= 5200:
        return "G"
    if teff >= 3700:
        return "K"
    return "M"


def fetch_confirmed() -> pd.DataFrame:
    """Planetas confirmados de NEA con params estelares, sin EBs."""
    sql = (
        "SELECT kepid, kepoi_name, koi_period, koi_time0bk, koi_duration, "
        "koi_steff, koi_slogg, koi_prad, koi_kepmag "
        "FROM cumulative "
        "WHERE koi_disposition='CONFIRMED' AND koi_fpflag_ec=0 "
        "AND koi_period IS NOT NULL AND koi_time0bk IS NOT NULL "
        "AND koi_duration IS NOT NULL AND koi_steff IS NOT NULL AND koi_slogg IS NOT NULL"
    )
    r = requests.get(NEA_TAP, params={"query": sql, "format": "csv"}, timeout=180)
    r.raise_for_status()
    return pd.read_csv(StringIO(r.text))


def build_catalog(per_type: int, seed: int = 42) -> pd.DataFrame:
    """Una entrada por estrella (el planeta de mayor radio), hasta per_type por tipo."""
    df = fetch_confirmed()
    df["stype"] = [classify_type(t, g) for t, g in zip(df["koi_steff"], df["koi_slogg"])]
    df = df[df["stype"].notna()].copy()
    # Planeta más detectable por estrella (mayor radio); desempate por período corto
    df = df.sort_values(["koi_prad", "koi_period"], ascending=[False, True])
    df = df.drop_duplicates(subset=["kepid"], keep="first")
    parts = []
    for stype, g in df.groupby("stype"):
        parts.append(g.sample(per_type, random_state=seed) if len(g) > per_type else g)
    return pd.concat(parts).reset_index(drop=True)


def print_counts(catalog: pd.DataFrame):
    print(f"\n{'Tipo':<22} {'Estrellas con planeta confirmado'}")
    print("-" * 55)
    counts = catalog["stype"].value_counts()
    for st in TYPE_ORDER:
        if st in counts.index:
            print(f"{st:<22} {counts[st]}")
    print("-" * 55)
    print(f"{'TOTAL':<22} {len(catalog)}\n")


def evaluate(catalog: pd.DataFrame, model):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    done = set()
    if os.path.exists(CSV_PATH):
        done = set(pd.read_csv(CSV_PATH)["kepid"].astype(int).tolist())
        print(f"Reanudando: {len(done)} estrellas ya evaluadas (se saltean).\n")

    cols = ["kepid", "stype", "koi_prad", "period", "status", "prob", "detected"]
    for i, row in catalog.iterrows():
        kepid = int(row["kepid"])
        if kepid in done:
            continue
        rec = {"kepid": kepid, "stype": row["stype"], "koi_prad": row["koi_prad"],
               "period": row["koi_period"], "status": "ok", "prob": None, "detected": None}
        try:
            lc = download_and_clean(f"KIC {kepid}", mission="Kepler", verbose=False)
            if lc is None:
                rec["status"] = "download_failed"
            else:
                t, f = lc
                glob = fold_to_bins(t, f, period=row["koi_period"],
                                    epoch_time=row["koi_time0bk"], n_bins=N_BINS)
                dur_days = float(row["koi_duration"]) / 24.0   # NEA da duración en horas
                loc = fold_to_local_view(t, f, period=row["koi_period"],
                                         epoch_time=row["koi_time0bk"], duration_days=dur_days)
                if glob is None or loc is None:
                    rec["status"] = "fold_failed"
                else:
                    p = predict_folded(model, glob, local_flux=loc)
                    rec["prob"] = round(p, 4)
                    rec["detected"] = int(p >= 0.5)
        except Exception as e:
            rec["status"] = f"error: {str(e)[:40]}"

        header = not os.path.exists(CSV_PATH)
        pd.DataFrame([rec])[cols].to_csv(CSV_PATH, mode="a", header=header, index=False)
        tag = rec["status"] if rec["status"] != "ok" else f"prob={rec['prob']} {'DETECTADO' if rec['detected'] else 'no'}"
        print(f"[{i+1:4d}/{len(catalog)}] KIC {kepid:>9} ({row['stype']:<18}) -> {tag}")


def summarize():
    res = pd.read_csv(CSV_PATH)
    summary = []
    for st in TYPE_ORDER:
        g = res[res["stype"] == st]
        if len(g) == 0:
            continue
        ok = g[g["status"] == "ok"]
        n_eval = len(ok)
        n_det = int(ok["detected"].sum()) if n_eval else 0
        summary.append({
            "stype": st,
            "n_estrellas": int(len(g)),
            "n_evaluadas": n_eval,
            "n_detectadas": n_det,
            "recall": round(n_det / n_eval, 4) if n_eval else None,
            "n_fallidas": int(len(g) - n_eval),
            "prob_media": round(float(ok["prob"].mean()), 4) if n_eval else None,
        })
    sdf = pd.DataFrame(summary)
    print(f"\n{'='*70}\nRECALL POR TIPO DE ESTRELLA (umbral 0.5)\n{'='*70}")
    print(sdf.to_string(index=False))

    with open(os.path.join(RESULTS_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Bar plot de recall por tipo
    valid = [s for s in summary if s["recall"] is not None]
    if valid:
        fig, ax = plt.subplots(figsize=(9, 4.5))
        labels = [s["stype"] for s in valid]
        recalls = [s["recall"] for s in valid]
        colors = ["#9E9E9E" if s["stype"] == "G" else "#2196F3" for s in valid]  # G = solapa training
        bars = ax.bar(labels, recalls, color=colors)
        for b, s in zip(bars, valid):
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.01,
                    f"{s['recall']:.0%}\n(n={s['n_evaluadas']})", ha="center", fontsize=8)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("Recall (fracción de planetas detectados)")
        ax.set_title("Generalización del modelo por tipo de host\n(G solapa con el training; resto = no visto)")
        ax.axhline(0.5, color="red", ls="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, "recall_by_type.png"), dpi=150)
        plt.close(fig)
        print(f"\nGráfico: {os.path.join(RESULTS_DIR, 'recall_by_type.png')}")
    print(f"Resumen: {os.path.join(RESULTS_DIR, 'summary.json')}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-type", type=int, default=100,
                        help="Máx estrellas por tipo (default 100; usa el máximo si hay menos)")
    parser.add_argument("--count-only", action="store_true",
                        help="Solo cuenta estrellas por tipo (no descarga ni clasifica)")
    args = parser.parse_args()

    print("Consultando NASA Exoplanet Archive (planetas confirmados, sin EBs)...")
    catalog = build_catalog(args.per_type)
    print_counts(catalog)
    if args.count_only:
        return

    print("Cargando modelo...")
    model = load_model()
    print(f"\nEvaluando {len(catalog)} estrellas (plegado al período conocido, sin TLS)...\n")
    evaluate(catalog, model)
    summarize()


if __name__ == "__main__":
    main()
