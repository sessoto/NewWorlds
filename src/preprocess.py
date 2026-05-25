"""
Preprocesa curvas de luz: descarga vía lightkurve, normalización,
detrending suave y exportación a CSV.

La descarga y limpieza se delega a pipeline.download_and_clean para que
el mismo código se use en training e inferencia (evita divergencia).
"""

import os
import warnings
import sys
import numpy as np
import pandas as pd
from progress import tqdm

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(__file__))
from pipeline import download_and_clean

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")


def preprocess_lightcurve(kic_id: int, mission: str = "Kepler") -> pd.DataFrame | None:
    """
    Descarga, normaliza y limpia la curva de luz de una estrella Kepler.
    Retorna DataFrame (time, flux) o None si falla.
    """
    result = download_and_clean(f"KIC {kic_id}", mission=mission, verbose=False)
    if result is None:
        return None
    time, flux = result
    return pd.DataFrame({"time": time.astype(np.float32), "flux": flux.astype(np.float32)})


def process_all_stars(kepids: list[int], limit: int = None):
    """Procesa cada estrella ÚNICA exactamente una vez (raw es per-star,
    no per-KOI). Guarda como KIC_<kepid>.csv (sin sufijo de label).
    Los labels y la asignación de KOI se manejan en preprocess_fold.py."""
    if limit:
        kepids = kepids[:limit]

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    processed, failed = 0, 0

    for kic_id in tqdm(kepids, desc="raw download+clean"):
        out_path = os.path.join(PROCESSED_DIR, f"KIC_{kic_id}.csv")
        if os.path.exists(out_path):
            processed += 1
            continue
        df = preprocess_lightcurve(kic_id)
        if df is not None:
            df.to_csv(out_path, index=False)
            processed += 1
        else:
            failed += 1

    print(f"  OK: {processed} | Falló: {failed}")


def load_processed_index() -> pd.DataFrame:
    """Índice de raw CSVs disponibles. Una fila por kepid único.
    El label se asigna desde labels_*.csv en preprocess_fold, no desde el filename."""
    if not os.path.exists(PROCESSED_DIR):
        return pd.DataFrame(columns=["path", "kic_id"])
    files = [f for f in os.listdir(PROCESSED_DIR) if f.endswith(".csv")]
    records = []
    for fname in files:
        if fname.startswith("KIC_"):
            kic_id = fname.replace("KIC_", "").replace(".csv", "")
            # Saltar formato legacy con _labelN suffix
            if "_label" in kic_id:
                continue
            records.append({
                "path":   os.path.join(PROCESSED_DIR, fname),
                "kic_id": kic_id,
            })
    return pd.DataFrame(records)


if __name__ == "__main__":
    pos_csv = os.path.join(RAW_DIR, "labels_positive.csv")
    neg_csv = os.path.join(RAW_DIR, "labels_negative.csv")

    if not os.path.exists(pos_csv) or not os.path.exists(neg_csv):
        print("ERROR: Ejecuta primero src/download.py para generar los catálogos.")
        exit(1)

    # Una sola descarga por kepid único (multi-planeta: un kepid puede aparecer
    # múltiples veces entre positivos y negativos)
    pos_df = pd.read_csv(pos_csv)
    neg_df = pd.read_csv(neg_csv)
    all_kepids = sorted(set(pos_df["kepid"].dropna().astype(int).tolist()) |
                        set(neg_df["kepid"].dropna().astype(int).tolist()))
    print(f"Estrellas únicas a procesar: {len(all_kepids)} "
          f"(positivos: {pos_df['kepid'].nunique()}, "
          f"negativos: {neg_df['kepid'].nunique()})")

    process_all_stars(all_kepids)

    index = load_processed_index()
    print(f"\nTotal estrellas procesadas: {len(index)}")
