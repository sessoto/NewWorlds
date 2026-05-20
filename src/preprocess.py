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
from tqdm import tqdm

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


def process_batch(label_csv: str, label: int, limit: int = None):
    """Procesa todas las estrellas de un archivo de catálogo y guarda CSVs."""
    df_labels = pd.read_csv(label_csv)
    kic_ids = df_labels["kepid"].dropna().astype(int).tolist()
    if limit:
        kic_ids = kic_ids[:limit]

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    processed, failed = 0, 0

    for kic_id in tqdm(kic_ids, desc=f"label={label} ({'planet' if label else 'no planet'})"):
        out_path = os.path.join(PROCESSED_DIR, f"KIC_{kic_id}_label{label}.csv")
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
    """Índice de todos los CSVs procesados con ruta y etiqueta."""
    if not os.path.exists(PROCESSED_DIR):
        return pd.DataFrame(columns=["path", "kic_id", "label"])
    files = [f for f in os.listdir(PROCESSED_DIR) if f.endswith(".csv")]
    records = []
    for fname in files:
        parts = fname.replace(".csv", "").split("_label")
        if len(parts) == 2:
            kic_id = parts[0].replace("KIC_", "")
            try:
                label = int(parts[1])
                records.append({"path": os.path.join(PROCESSED_DIR, fname), "kic_id": kic_id, "label": label})
            except ValueError:
                continue
    return pd.DataFrame(records)


if __name__ == "__main__":
    pos_csv = os.path.join(RAW_DIR, "labels_positive.csv")
    neg_csv = os.path.join(RAW_DIR, "labels_negative.csv")

    if not os.path.exists(pos_csv) or not os.path.exists(neg_csv):
        print("ERROR: Ejecuta primero src/download.py para generar los catálogos.")
        exit(1)

    print("Procesando curvas de luz positivas (con planeta)...")
    process_batch(pos_csv, label=1)

    print("\nProcesando curvas de luz negativas (sin planeta)...")
    process_batch(neg_csv, label=0)

    index = load_processed_index()
    print(f"\nTotal procesados: {len(index)}")
    print(index["label"].value_counts().to_string())
