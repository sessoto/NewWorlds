"""
Diagnóstico de errores sobre el test set.

Reconstruye el split de test (mismo random_state=42 que el entrenamiento),
corre inferencia con el mejor modelo y categoriza falsos negativos (FN) y
falsos positivos (FP) cruzando con metadatos de NEA:
  - koi_period: para detectar fallas en órbitas largas vs cortas
  - koi_depth:  para detectar fallas en tránsitos poco profundos
  - koi_prad:   para detectar fallas en planetas pequeños vs grandes

Output:
  - results/error_analysis.json
  - Tabla por consola con modo de falla dominante

Uso:
    python src/diagnose_errors.py
    python src/diagnose_errors.py --threshold 0.5
"""

import os
import sys
import json
import argparse
import warnings
from io import StringIO

import numpy as np
import pandas as pd
import requests
import torch

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(__file__))
from model_fold import FoldedTransitClassifier
from dataset_fold import build_datasets, make_loaders
from preprocess_fold import load_folded_index, _sanitize_koi_name
from seed import set_seed

set_seed(42)

MODELS_DIR  = os.path.join(os.path.dirname(__file__), "..", "models")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
NEA_TAP     = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_best_model() -> tuple[FoldedTransitClassifier, bool]:
    """Carga el mejor modelo. Retorna (modelo, use_local_view)."""
    cv_path     = os.path.join(MODELS_DIR, "cv_results.json")
    model_path  = os.path.join(MODELS_DIR, "best_model_cv.pth")
    fallback    = os.path.join(MODELS_DIR, "best_model_fold.pth")

    if os.path.exists(model_path) and os.path.exists(cv_path):
        with open(cv_path) as f:
            data = json.load(f)
        cfg = data.get("best_config", {})
        use_local = bool(data.get("use_local_view", False))
        model = FoldedTransitClassifier(
            hidden_size=cfg.get("hidden_size", 32),
            dropout=cfg.get("dropout", 0.3),
            use_local_view=use_local,
            num_lstm_layers=cfg.get("num_lstm_layers", 1),
            lstm_internal_dropout=cfg.get("lstm_internal_dropout", 0.0),
            conv_channels=(cfg.get("conv1_filters", 16), cfg.get("conv2_filters", 32)),
            conv_kernels=(cfg.get("kernel1", 5), cfg.get("kernel2", 3)),
        ).to(DEVICE)
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        print(f"Modelo: best_model_cv.pth (hidden={cfg.get('hidden_size',32)}, "
              f"dropout={cfg.get('dropout',0.3)}, local={use_local})")
    elif os.path.exists(fallback):
        model = FoldedTransitClassifier().to(DEVICE)
        model.load_state_dict(torch.load(fallback, map_location=DEVICE))
        use_local = False
        print("Modelo: best_model_fold.pth (fallback, sin vista local)")
    else:
        raise FileNotFoundError("No hay modelo entrenado. Ejecuta train_optuna.py primero.")
    model.eval()
    return model, use_local


@torch.no_grad()
def predict_test_set(model: FoldedTransitClassifier, test_loader) -> tuple[np.ndarray, np.ndarray, list]:
    """Retorna (probs, labels, records). records preserva kic_id y path."""
    all_logits, all_labels = [], []
    for batch in test_loader:
        if len(batch) == 4:
            x, y, sf, xl = batch
            x, sf, xl = x.to(DEVICE), sf.to(DEVICE), xl.to(DEVICE)
            logits = model(x, sf, x_local=xl)
        else:
            x, y, sf = batch
            x, sf = x.to(DEVICE), sf.to(DEVICE)
            logits = model(x, sf)
        all_logits.extend(logits.cpu().numpy().tolist())
        all_labels.extend(y.numpy().tolist())
    probs = 1.0 / (1.0 + np.exp(-np.array(all_logits, dtype=np.float64)))
    return probs, np.array(all_labels), test_loader.dataset.records


NEA_COLUMNS = ["kepid", "kepoi_name", "koi_period", "koi_depth", "koi_prad",
               "koi_duration", "koi_disposition", "koi_score", "koi_model_snr"]


def fetch_nea_metadata(kepids: list[int]) -> pd.DataFrame:
    """Consulta NEA y retorna TODOS los KOIs de cada kepid (una fila por KOI).

    No colapsa por kepid: en sistemas multi-planeta cada KOI tiene su propio
    período/profundidad/radio, y cada muestra del dataset fue plegada sobre un
    KOI específico. La columna `koi_safe` permite cruzar contra el `koi_id` del
    índice, que sale del nombre de archivo (KIC_<kepid>_<koi_safe>_label<L>.csv).
    """
    if not kepids:
        return pd.DataFrame(columns=NEA_COLUMNS + ["koi_safe"])
    ids = ", ".join(str(k) for k in sorted(set(kepids)))
    sql = f"""
        SELECT kepid, kepoi_name, koi_period, koi_depth, koi_prad, koi_duration,
               koi_disposition, koi_score, koi_model_snr
        FROM cumulative
        WHERE kepid IN ({ids})
    """
    try:
        r = requests.get(NEA_TAP, params={"query": sql.strip(), "format": "csv"}, timeout=60)
        r.raise_for_status()
        df = pd.read_csv(StringIO(r.text))
        df["kepid"] = df["kepid"].astype(int)
        df["koi_safe"] = df["kepoi_name"].map(_sanitize_koi_name)
        return df
    except Exception as e:
        print(f"  Advertencia: NEA query falló ({e}). Continuando sin metadatos.")
        return pd.DataFrame(columns=NEA_COLUMNS + ["koi_safe"])


def build_metadata_lookup(nea: pd.DataFrame) -> tuple[dict, dict]:
    """Construye (por_koi, por_kepid_fallback).

    - `por_koi`: {(kepid, koi_safe) -> metadatos}. Es el cruce exacto.
    - `por_kepid_fallback`: {kepid -> metadatos del KOI de mayor koi_score}. Solo
      se usa para muestras sin KOI propio (negativos 'noKOI', naming legacy).
    """
    if nea.empty:
        return {}, {}
    por_koi = {
        (int(row["kepid"]), row["koi_safe"]): row.drop(labels=["koi_safe"]).to_dict()
        for _, row in nea.iterrows()
    }
    ranked = nea.sort_values("koi_score", ascending=False).drop_duplicates(subset=["kepid"])
    por_kepid = {
        int(row["kepid"]): row.drop(labels=["koi_safe"]).to_dict()
        for _, row in ranked.iterrows()
    }
    return por_koi, por_kepid


def lookup_metadata(kepid: int, koi_id: str, por_koi: dict, por_kepid: dict) -> tuple[pd.Series, str]:
    """Metadatos de la muestra. Retorna (serie, procedencia) para auditar el cruce."""
    hit = por_koi.get((kepid, koi_id))
    if hit is not None:
        return pd.Series(hit), "koi_exacto"
    # 'noKOI' (negativos sin KOI) y 'legacy' no tienen KOI que cruzar.
    fallback = por_kepid.get(kepid)
    if fallback is not None:
        return pd.Series(fallback), "fallback_kepid"
    return pd.Series(dtype=object), "sin_metadatos"


def categorize(meta: pd.Series) -> dict:
    """Asigna bins por período, profundidad y radio planetario."""
    cat = {}

    # Período (días)
    p = meta.get("koi_period")
    if pd.isna(p):
        cat["period_bin"] = "unknown"
    elif p < 5:
        cat["period_bin"] = "muy_corto (<5d)"
    elif p < 20:
        cat["period_bin"] = "corto (5-20d)"
    elif p < 100:
        cat["period_bin"] = "medio (20-100d)"
    else:
        cat["period_bin"] = "largo (>100d)"

    # Profundidad (ppm)
    d = meta.get("koi_depth")
    if pd.isna(d):
        cat["depth_bin"] = "unknown"
    elif d < 200:
        cat["depth_bin"] = "muy_baja (<200ppm)"
    elif d < 1000:
        cat["depth_bin"] = "baja (200-1000ppm)"
    elif d < 5000:
        cat["depth_bin"] = "media (1-5kppm)"
    else:
        cat["depth_bin"] = "alta (>5kppm)"

    # Radio planetario (R_earth)
    r = meta.get("koi_prad")
    if pd.isna(r):
        cat["radius_bin"] = "unknown"
    elif r < 1.5:
        cat["radius_bin"] = "tierra (<1.5R)"
    elif r < 4:
        cat["radius_bin"] = "super-tierra (1.5-4R)"
    elif r < 10:
        cat["radius_bin"] = "neptuno (4-10R)"
    else:
        cat["radius_bin"] = "jupiter (>10R)"

    # SNR del catálogo (criterio Kepler DR25)
    snr = meta.get("koi_model_snr")
    if pd.isna(snr):
        cat["snr_bin"] = "unknown"
    elif snr < 10:
        cat["snr_bin"] = "muy_bajo (<10)"
    elif snr < 25:
        cat["snr_bin"] = "bajo (10-25)"
    else:
        cat["snr_bin"] = "alto (>25)"

    return cat


def summarize_errors(errors: list[dict], label: str) -> dict:
    """Calcula distribución por bin para una lista de errores."""
    if not errors:
        return {"count": 0, "distributions": {}}

    df = pd.DataFrame(errors)
    out = {"count": len(errors), "distributions": {}}
    for col in ["period_bin", "depth_bin", "radius_bin", "snr_bin"]:
        counts = df[col].value_counts().to_dict()
        out["distributions"][col] = counts
    return out


def print_table(title: str, summary: dict):
    print(f"\n{'='*55}")
    print(f"  {title}  (n={summary['count']})")
    print('='*55)
    if summary["count"] == 0:
        print("  Ninguno.")
        return
    for dim, counts in summary["distributions"].items():
        print(f"\n  Por {dim}:")
        total = sum(counts.values())
        for k, v in sorted(counts.items(), key=lambda x: -x[1]):
            pct = 100 * v / total
            bar = "#" * int(pct / 3)
            print(f"    {k:<28} {v:>4} ({pct:5.1f}%) {bar}")


def main(threshold: float = 0.5):
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # 1. Cargar modelo primero (para saber si usa vista local)
    model, use_local = load_best_model()

    # 2. Reconstruir el split de test (mismo random_state=42 que entrenamiento)
    index = load_folded_index()
    if len(index) == 0:
        print("ERROR: data/folded/ vacio.")
        return

    if use_local:
        if "path_local" not in index.columns:
            print("ERROR: el modelo usa vista local pero no hay 'path_local' en el indice.")
            return
        before = len(index)
        index = index[index["path_local"].notna()].reset_index(drop=True)
        print(f"Vista local: filtrado {before} -> {len(index)} records con path_local")

    train_ds, val_ds, test_ds = build_datasets(index, load_local=use_local)
    _, _, test_loader = make_loaders(train_ds, val_ds, test_ds, batch_size=16)
    print(f"Test set: {len(test_ds)} curvas")

    # 3. Inferencia
    probs, labels, records = predict_test_set(model, test_loader)
    preds = (probs >= threshold).astype(int)

    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(labels, probs)
    print(f"AUC: {auc:.4f}  |  Threshold: {threshold}")

    # 3. Categorizar errores
    fn_records = []  # label=1, pred=0
    fp_records = []  # label=0, pred=1
    for i, rec in enumerate(records):
        entry = {"kepid": int(rec["kic_id"]), "koi_id": rec["koi_id"], "prob": float(probs[i])}
        if labels[i] == 1 and preds[i] == 0:
            fn_records.append(entry)
        elif labels[i] == 0 and preds[i] == 1:
            fp_records.append(entry)

    print(f"\nFN: {len(fn_records)}  |  FP: {len(fp_records)}")

    # 4. Cruzar con NEA — por (kepid, koi_id), no por kepid
    all_kepids = [r["kepid"] for r in fn_records + fp_records]
    print(f"\nConsultando NEA para {len(set(all_kepids))} kepids únicos...")
    nea = fetch_nea_metadata(all_kepids)
    por_koi, por_kepid = build_metadata_lookup(nea)

    fn_categorized, fp_categorized = [], []
    for src, dst in [(fn_records, fn_categorized), (fp_records, fp_categorized)]:
        for r in src:
            meta, origen = lookup_metadata(r["kepid"], r["koi_id"], por_koi, por_kepid)
            dst.append({**r, **categorize(meta),
                        "match": origen,
                        "koi_period": meta.get("koi_period"),
                        "koi_depth": meta.get("koi_depth"),
                        "koi_prad": meta.get("koi_prad"),
                        "koi_disposition": meta.get("koi_disposition")})

    n_fallback = sum(1 for r in fn_categorized + fp_categorized if r["match"] != "koi_exacto")
    if n_fallback:
        print(f"  Nota: {n_fallback} error(es) sin KOI propio (noKOI/legacy) — "
              f"metadatos por fallback de kepid.")

    fn_summary = summarize_errors(fn_categorized, "Falsos Negativos")
    fp_summary = summarize_errors(fp_categorized, "Falsos Positivos")

    print_table("FALSOS NEGATIVOS  (planeta perdido)", fn_summary)
    print_table("FALSOS POSITIVOS  (alarma falsa)", fp_summary)

    # 5. Modo de falla dominante
    print(f"\n{'='*55}")
    print("  MODO DE FALLA DOMINANTE")
    print('='*55)
    for name, summary in [("FN", fn_summary), ("FP", fp_summary)]:
        if summary["count"] == 0:
            continue
        print(f"\n  {name}:")
        for dim, counts in summary["distributions"].items():
            top = max(counts.items(), key=lambda x: x[1])
            pct = 100 * top[1] / summary["count"]
            print(f"    {dim:<14} -> {top[0]:<28} ({pct:.0f}%)")

    # 6. Guardar JSON
    output = {
        "threshold": threshold,
        "auc": auc,
        "n_test": int(len(labels)),
        "n_fn": fn_summary["count"],
        "n_fp": fp_summary["count"],
        "fn_distributions": fn_summary["distributions"],
        "fp_distributions": fp_summary["distributions"],
        "fn_detail": fn_categorized,
        "fp_detail": fp_categorized,
    }
    out_path = os.path.join(RESULTS_DIR, "error_analysis.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nGuardado: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Umbral de decisión (default: 0.5)")
    args = parser.parse_args()
    main(threshold=args.threshold)
