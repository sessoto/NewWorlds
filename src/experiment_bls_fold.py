"""
EXPERIMENTO (rama experimental): plegar TODO con BLS en lugar del período del
catálogo, para medir si plegar los positivos con la efeméride exacta infla las
métricas respecto al escenario real de inferencia (donde el período se estima).

Escribe en directorios SEPARADOS (data/folded_bls/ y data/folded_local_bls/) para
no tocar el dataset de producción. Mantiene los mismos nombres de archivo, de modo
que el split train/val/test (GroupKFold, random_state=42) queda idéntico y la
comparación es limpia.

Idempotente: salta archivos ya plegados. Seguro de interrumpir y reanudar.

Uso:
    TQDM_DISABLE=1 python src/experiment_bls_fold.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import preprocess_fold as pf  # noqa: E402
import pandas as pd  # noqa: E402

# Redirigir la salida a directorios experimentales SIN tocar los de producción.
BASE = os.path.join(os.path.dirname(__file__), "..", "data")
pf.FOLDED_DIR = os.path.join(BASE, "folded_bls")
pf.FOLDED_LOCAL_DIR = os.path.join(BASE, "folded_local_bls")
os.makedirs(pf.FOLDED_DIR, exist_ok=True)
os.makedirs(pf.FOLDED_LOCAL_DIR, exist_ok=True)

RAW_DIR = pf.RAW_DIR


def _plain_strings(df: pd.DataFrame) -> pd.DataFrame:
    """Convierte columnas de texto a object plano (numpy) para evitar el camino
    de string[pyarrow], cuyo ArrowDtype.__init__ crashea bajo Python 3.14 al
    hacer df.copy()."""
    obj_cols = {c: object for c in df.columns if df[c].dtype == "object"
                or str(df[c].dtype).startswith("string")}
    return df.astype(obj_cols) if obj_cols else df


def main():
    pos = _plain_strings(pd.read_csv(os.path.join(RAW_DIR, "labels_positive.csv")))
    neg = _plain_strings(pd.read_csv(os.path.join(RAW_DIR, "labels_negative.csv")))

    print("=" * 60)
    print("EXPERIMENTO BLS-fold: positivos Y negativos con BLS")
    print(f"  salida global: {pf.FOLDED_DIR}")
    print(f"  salida local : {pf.FOLDED_LOCAL_DIR}")
    print("=" * 60)

    # use_bls=True fuerza búsqueda de período (BLS) para TODAS las filas,
    # ignorando koi_period del catálogo — replica el escenario de inferencia.
    pf.process_catalog(pos, label=1, use_bls=True, compute_local=True)
    pf.process_catalog(neg, label=0, use_bls=True, compute_local=True)

    # Resumen
    idx = pf.load_folded_index()
    print(f"\nTotal plegados (BLS): {len(idx)}")
    if len(idx):
        print(idx["label"].value_counts().to_string())
        n_local = int(idx["path_local"].notna().sum())
        print(f"Con vista local: {n_local}/{len(idx)}")


if __name__ == "__main__":
    main()
