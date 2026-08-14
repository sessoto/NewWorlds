"""
EXPERIMENTO parte 2: entrenar el Trial #85 sobre el dataset BLS-folded y comparar.

Responde: ¿plegar los positivos con el período exacto del catálogo infla las
métricas respecto al escenario real de inferencia (período estimado por BLS)?

Tres números:
  A. Modelo CATÁLOGO sobre test CATÁLOGO  -> el 0.9458 actual (referencia).
  B. Modelo BLS       sobre test BLS       -> rendimiento realista, sin inflar.
  C. Modelo CATÁLOGO sobre test BLS        -> cuánto cae el modelo actual cuando
                                              el período no es exacto.

Usa el MISMO split que el dataset catálogo (mismos nombres de archivo → mismo
GroupKFold), así la comparación aísla el efecto del plegado.

Uso: TQDM_DISABLE=1 python src/experiment_bls_train.py
"""
import os
import sys
import json

sys.path.insert(0, os.path.dirname(__file__))

# Apuntar el índice al dataset BLS ANTES de importar nada que lo lea.
import preprocess_fold as pf
BASE = os.path.join(os.path.dirname(__file__), "..", "data")
pf.FOLDED_DIR = os.path.join(BASE, "folded_bls")
pf.FOLDED_LOCAL_DIR = os.path.join(BASE, "folded_local_bls")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import optuna  # noqa: E402
from sklearn.metrics import confusion_matrix, recall_score, precision_score  # noqa: E402

import finalize_optuna as fo  # reutiliza train_and_save, evaluate_test, _make_loader  # noqa: E402
from dataset_fold import build_datasets  # noqa: E402
from model_fold import FoldedTransitClassifier  # noqa: E402

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
OUT_DIR = os.path.join(MODELS_DIR, "experimental_bls")
DEVICE = fo.DEVICE


def load_trial85_params():
    storage = f"sqlite:///{fo.STUDY_DB}"
    study = optuna.load_study(study_name="newworlds_local", storage=storage)
    t = next(t for t in study.trials if t.number == 85)
    p = dict(t.params)
    p.setdefault("lstm_internal_dropout", 0.0)
    return p, t.value


def load_catalog_model():
    """Modelo de producción actual (entrenado con período de catálogo)."""
    cfg = json.load(open(os.path.join(MODELS_DIR, "cv_results.json")))["best_config"]
    m = FoldedTransitClassifier(
        hidden_size=cfg["hidden_size"], dropout=cfg["dropout"], use_local_view=True,
        num_lstm_layers=cfg["num_lstm_layers"], lstm_internal_dropout=cfg["lstm_internal_dropout"],
        conv_channels=(cfg["conv1_filters"], cfg["conv2_filters"]),
        conv_kernels=(cfg["kernel1"], cfg["kernel2"]),
    ).to(DEVICE)
    m.load_state_dict(torch.load(os.path.join(MODELS_DIR, "best_model_cv.pth"), map_location=DEVICE))
    m.eval()
    return m


def metrics(model, records):
    auc, probs, labels = fo.evaluate_test(model, records, use_local=True)
    pred = (probs >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, pred).ravel()
    return {"AUC": auc, "recall": recall_score(labels, pred),
            "precision": precision_score(labels, pred),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn), "n": len(labels)}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    params, cv_val = load_trial85_params()
    print(f"Trial #85 (CV sobre dataset viejo: {cv_val:.4f})")

    # --- Dataset BLS (mismo split que catálogo por mismos nombres) ---
    idx = pf.load_folded_index()
    idx = idx[idx["path_local"].notna()].reset_index(drop=True)
    train_ds, val_ds, test_ds = build_datasets(idx, load_local=True)
    train_r, val_r, test_r = train_ds.records, val_ds.records, test_ds.records
    print(f"Dataset BLS: {len(idx)} muestras | test {len(test_r)} "
          f"({sum(r['label']==1 for r in test_r)} pos, {sum(r['label']==0 for r in test_r)} neg)")

    # --- Entrenar modelo BLS ---
    print("\n" + "=" * 55 + "\nEntrenando Trial #85 sobre dataset BLS\n" + "=" * 55)
    _, history, model_bls = fo.train_and_save(train_r, val_r, params, use_local=True, save_history=False)
    torch.save(model_bls.state_dict(), os.path.join(OUT_DIR, "best_model_bls.pth"))

    # --- Evaluaciones ---
    print("\n" + "=" * 55 + "\nRESULTADOS\n" + "=" * 55)
    m_bls = metrics(model_bls, test_r)                 # B: BLS sobre BLS
    model_cat = load_catalog_model()
    m_cat_on_bls = metrics(model_cat, test_r)          # C: catálogo sobre BLS

    def show(name, m):
        print(f"\n{name}")
        print(f"  AUC={m['AUC']:.4f} | recall={m['recall']:.4f} | precision={m['precision']:.4f}")
        print(f"  TP={m['tp']} FN={m['fn']} FP={m['fp']} TN={m['tn']} (n={m['n']})")

    show("B. Modelo BLS      sobre test BLS  (rendimiento realista)", m_bls)
    show("C. Modelo catalogo sobre test BLS  (degradacion)", m_cat_on_bls)
    print("\nA. Modelo catalogo sobre test catalogo = 0.9458 (referencia, ya medido)")

    json.dump({"model_bls_on_bls": m_bls, "catalog_on_bls": m_cat_on_bls,
               "catalog_on_catalog_ref": 0.9458, "trial85_cv_old": cv_val},
              open(os.path.join(OUT_DIR, "comparison.json"), "w"), indent=2, default=str)
    print(f"\nGuardado: {OUT_DIR}/")


if __name__ == "__main__":
    main()
