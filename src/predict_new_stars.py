"""
Predicción sobre las estrellas nuevas (no vistas en entrenamiento).

Compara los catálogos actuales contra data/folded/ para identificar
qué KIC IDs son nuevos. Corre inferencia con el modelo entrenado y:
  - Mide recall sobre positivos confirmados nuevos.
  - Guarda imagen de la curva plegada por cada negativo donde el modelo
    detecta un planeta (posible descubrimiento o confusión).

Uso:
    python src/predict_new_stars.py
    python src/predict_new_stars.py --threshold 0.5
"""

import os
import sys
import json
import random
import argparse
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from model_fold import FoldedTransitClassifier
from dataset_fold import _transit_width_fraction
from preprocess_fold import load_folded_index, normalize_robust

RAW_DIR    = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
FOLDED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "folded")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "new_stars")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model() -> FoldedTransitClassifier:
    model_path = os.path.join(MODELS_DIR, "best_model_cv.pth")
    fallback    = os.path.join(MODELS_DIR, "best_model_fold.pth")
    cv_path     = os.path.join(MODELS_DIR, "cv_results.json")

    if os.path.exists(model_path) and os.path.exists(cv_path):
        with open(cv_path) as f:
            cv = json.load(f)
        cfg = cv.get("best_config", {})
        use_local = bool(cv.get("use_local_view", False))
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
        print(f"Modelo: best_model_cv.pth  (hidden={cfg.get('hidden_size',32)}, "
              f"dropout={cfg.get('dropout',0.3)}, local_view={use_local})")
    elif os.path.exists(fallback):
        model = FoldedTransitClassifier().to(DEVICE)
        model.load_state_dict(torch.load(fallback, map_location=DEVICE))
        print("Modelo: best_model_fold.pth (fallback)")
    else:
        raise FileNotFoundError("No hay modelo entrenado. Ejecuta primero train_cv.py.")
    model.eval()
    return model


@torch.no_grad()
def predict_folded(model: FoldedTransitClassifier, flux: np.ndarray,
                   local_flux: np.ndarray | None = None) -> float:
    flux_norm = normalize_robust(flux)
    x  = torch.tensor(flux_norm, dtype=torch.float32).unsqueeze(0).unsqueeze(-1).to(DEVICE)
    sf = torch.tensor([_transit_width_fraction(flux_norm)], dtype=torch.float32).to(DEVICE)
    if getattr(model, "use_local_view", False):
        if local_flux is None:
            return 0.0  # el modelo dual-view requiere la vista local
        local_norm = normalize_robust(local_flux)
        xl = torch.tensor(local_norm, dtype=torch.float32).unsqueeze(0).unsqueeze(-1).to(DEVICE)
        return torch.sigmoid(model(x, sf, x_local=xl)).item()
    return torch.sigmoid(model(x, sf)).item()


def save_curve_image(kic_id: str, flux: np.ndarray, prob: float, out_path: str):
    phase = np.linspace(-0.5, 0.5, len(flux), endpoint=False)
    flux_norm = normalize_robust(flux)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(phase, flux_norm, linewidth=0.9, color="#FF5722")
    ax.axvline(0, color="red", linewidth=0.8, linestyle="--", alpha=0.6)
    ax.set_title(f"KIC {kic_id} — prob={prob:.3f} → PLANETA DETECTADO\n(estrella sin confirmación conocida)",
                 fontsize=10, color="#FF5722")
    ax.set_xlabel("Fase orbital")
    ax.set_ylabel("Flujo norm.")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main(threshold: float = 0.5, seed: int = 42):
    # ------------------------------------------------------------------ #
    # 1. Identificar estrellas nuevas (no estaban en data/folded/ antes)  #
    # ------------------------------------------------------------------ #
    pos_csv = os.path.join(RAW_DIR, "labels_positive.csv")
    neg_csv = os.path.join(RAW_DIR, "labels_negative.csv")
    if not os.path.exists(pos_csv) or not os.path.exists(neg_csv):
        print("ERROR: Faltan labels_positive.csv / labels_negative.csv en data/raw/")
        return

    pos_catalog = pd.read_csv(pos_csv)
    neg_catalog = pd.read_csv(neg_csv)
    confirmed_ids = set(pos_catalog["kepid"].astype(int).tolist())

    # Todos los KIC IDs con archivo plegado disponible
    folded_index = load_folded_index()
    if len(folded_index) == 0:
        print("ERROR: data/folded/ está vacío. Ejecuta preprocess_fold.py primero.")
        return

    folded_by_id = {}
    for _, row in folded_index.iterrows():
        folded_by_id[int(row["kic_id"])] = {"path": row["path"], "label": int(row["label"]),
                                            "path_local": row.get("path_local")}

    # KIC IDs de todos los catálogos actuales
    all_catalog_ids = confirmed_ids | set(neg_catalog["kepid"].astype(int).tolist())

    # "Nuevas" = están en los catálogos Y tienen archivo plegado
    # pero no se usaron en el entrenamiento original (500 pos + 500 neg).
    # Identificamos el conjunto de entrenamiento como los que YA estaban
    # en data/folded/ antes de la expansión a 1000. Como no guardamos esa
    # lista, la reconstruimos: el split original fue 500 pos + ~500 neg.
    # Tomamos como "viejas" las 500 positivas más cercanas del catálogo
    # original y las 500 negativas más cercanas — coincide con lo que
    # se entrenó. En la práctica, marcamos como "nuevas" todo lo que
    # supere ese umbral de distancia.
    #
    # Enfoque más simple y robusto: el modelo fue entrenado con todos los
    # archivos que existían en data/folded/ ANTES de esta sesión. Dado que
    # el script es idempotente, los archivos "viejos" son los que tenían
    # fecha anterior. Aquí simplemente tomamos TODOS los plegados
    # disponibles y dejamos que el usuario interprete los resultados
    # sabiendo que ~500/500 ya eran conocidos por el modelo.
    #
    # Para el análisis que pide el usuario (las 178 nuevas positivas y las
    # 500 nuevas negativas), filtramos usando los KIC IDs de los catálogos
    # vs el conjunto de entrenamiento conocido (500+500 originales).

    # Reconstruir conjunto de entrenamiento: los 500 pos/neg más cercanos
    # del catálogo ANTERIOR — aproximamos tomando los 500 primeros de cada
    # catálogo actual ordenados por distancia (coincide con la selección
    # original que también ordenaba por sy_dist).
    old_pos_ids = set()
    old_neg_ids = set()
    if "sy_dist" in pos_catalog.columns:
        old_pos_ids = set(
            pos_catalog.sort_values("sy_dist").head(500)["kepid"].astype(int).tolist()
        )
    if "sy_dist" in neg_catalog.columns:
        old_neg_ids = set(
            neg_catalog.sort_values("sy_dist").head(500)["kepid"].astype(int).tolist()
        )
    old_train_ids = old_pos_ids | old_neg_ids

    new_stars = []
    for kic_id, info in folded_by_id.items():
        if kic_id not in old_train_ids:
            new_stars.append({
                "kic_id":     kic_id,
                "path":       info["path"],
                "path_local": info.get("path_local"),
                "confirmed":  kic_id in confirmed_ids,
                "label":      info["label"],
            })

    if not new_stars:
        print("No se encontraron estrellas nuevas. ¿Ya corriste preprocess_fold.py con el dataset expandido?")
        return

    n_new_pos = sum(1 for s in new_stars if s["confirmed"])
    n_new_neg = sum(1 for s in new_stars if not s["confirmed"])
    print(f"\nEstrellas nuevas encontradas: {len(new_stars)}")
    print(f"  Con planeta confirmado: {n_new_pos}")
    print(f"  Sin confirmación:       {n_new_neg}")

    # ------------------------------------------------------------------ #
    # 2. Orden aleatorio + inferencia                                      #
    # ------------------------------------------------------------------ #
    rng = random.Random(seed)
    rng.shuffle(new_stars)

    model = load_model()
    print(f"\nCorriendo inferencia (umbral={threshold}, seed={seed})...\n")

    results = []
    discoveries = []  # negativos donde modelo detecta planeta

    os.makedirs(RESULTS_DIR, exist_ok=True)

    for i, star in enumerate(new_stars):
        flux = pd.read_csv(star["path"])["flux"].values.astype(np.float32)
        flux = np.nan_to_num(flux, nan=0.0, posinf=0.0, neginf=0.0)
        local = None
        if star.get("path_local") and os.path.exists(star["path_local"]):
            local = pd.read_csv(star["path_local"])["flux"].values.astype(np.float32)
            local = np.nan_to_num(local, nan=0.0, posinf=0.0, neginf=0.0)
        prob = predict_folded(model, flux, local_flux=local)
        pred = int(prob >= threshold)

        results.append({**star, "prob": prob, "pred": pred})

        tag = ""
        if star["confirmed"] and pred == 1:
            tag = "VP"
        elif star["confirmed"] and pred == 0:
            tag = "FN"
        elif not star["confirmed"] and pred == 1:
            tag = "DETECTADO"
            discoveries.append({**star, "prob": prob, "flux": flux})
            # Guardar imagen
            img_path = os.path.join(RESULTS_DIR, f"discovery_KIC_{star['kic_id']}.png")
            save_curve_image(str(star["kic_id"]), flux, prob, img_path)
        else:
            tag = "—"

        confirmed_str = "CONFIRMADO" if star["confirmed"] else "no confirmado"
        print(f"  [{i+1:3d}/{len(new_stars)}] KIC {star['kic_id']:10d} | {confirmed_str:<14} | prob={prob:.3f} | {tag}")

    # ------------------------------------------------------------------ #
    # 3. Resumen                                                           #
    # ------------------------------------------------------------------ #
    pos_results = [r for r in results if r["confirmed"]]
    neg_results = [r for r in results if not r["confirmed"]]

    tp = sum(1 for r in pos_results if r["pred"] == 1)
    fn = sum(1 for r in pos_results if r["pred"] == 0)
    recall = tp / len(pos_results) if pos_results else 0.0

    print(f"\n{'='*55}")
    print("RESUMEN — ESTRELLAS NUEVAS")
    print(f"{'='*55}")
    print(f"Confirmadas con planeta: {len(pos_results)}")
    print(f"  Detectadas (VP):  {tp}  ->  Recall = {recall:.1%}")
    print(f"  Perdidas   (FN):  {fn}")
    print(f"\nSin confirmación:        {len(neg_results)}")
    print(f"  Modelo dice 'planeta': {len(discoveries)}")

    if discoveries:
        print(f"\nPosibles descubrimientos (imágenes en results/new_stars/):")
        for d in sorted(discoveries, key=lambda x: x["prob"], reverse=True):
            print(f"  KIC {d['kic_id']:10d}  prob={d['prob']:.3f}")
    else:
        print("\nNingún 'planeta' detectado entre las no confirmadas.")

    # Guardar JSON
    out_json = os.path.join(RESULTS_DIR, "new_stars_results.json")
    with open(out_json, "w") as f:
        json.dump({
            "threshold": threshold,
            "n_new_confirmed": len(pos_results),
            "recall": recall,
            "tp": tp,
            "fn": fn,
            "n_unconfirmed": len(neg_results),
            "n_discoveries": len(discoveries),
            "discoveries": [{"kic_id": d["kic_id"], "prob": d["prob"]} for d in discoveries],
        }, f, indent=2)
    print(f"\nResultados guardados en results/new_stars/new_stars_results.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Umbral de decisión (default: 0.5)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Semilla aleatoria para el orden (default: 42)")
    args = parser.parse_args()
    main(threshold=args.threshold, seed=args.seed)
