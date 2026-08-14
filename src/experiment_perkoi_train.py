"""
EXPERIMENTO v2 parte 2: entrenar Trial #85 sobre el dataset por-KOI y comparar.

Idéntico a experiment_bls_train.py pero sobre data/folded_perkoi/ (cada KOI
plegado en SU propio período estimado — multi-planeta resuelto).

Tres números:
  A. Modelo CATÁLOGO   / test CATÁLOGO  = 0.9458 (referencia, inflado).
  B. Modelo POR-KOI    / test POR-KOI   = rendimiento honesto (multi-planeta OK).
  C. Modelo CATÁLOGO   / test POR-KOI   = degradación real del modelo de producción.

Uso: TQDM_DISABLE=1 python src/experiment_perkoi_train.py
"""
import os
import sys
import json

sys.path.insert(0, os.path.dirname(__file__))
import preprocess_fold as pf  # noqa: E402
BASE = os.path.join(os.path.dirname(__file__), "..", "data")
pf.FOLDED_DIR = os.path.join(BASE, "folded_perkoi")
pf.FOLDED_LOCAL_DIR = os.path.join(BASE, "folded_local_perkoi")

import torch  # noqa: E402
import optuna  # noqa: E402
from sklearn.metrics import confusion_matrix, recall_score, precision_score  # noqa: E402
import finalize_optuna as fo  # noqa: E402
from dataset_fold import build_datasets  # noqa: E402
from model_fold import FoldedTransitClassifier  # noqa: E402

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
OUT_DIR = os.path.join(MODELS_DIR, "experimental_perkoi")
DEVICE = fo.DEVICE


def load_trial85_params():
    study = optuna.load_study(study_name="newworlds_local", storage=f"sqlite:///{fo.STUDY_DB}")
    t = next(t for t in study.trials if t.number == 85)
    p = dict(t.params)
    p.setdefault("lstm_internal_dropout", 0.0)
    return p, t.value


def load_catalog_model():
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

    idx = pf.load_folded_index()
    idx = idx[idx["path_local"].notna()].reset_index(drop=True)
    train_ds, val_ds, test_ds = build_datasets(idx, load_local=True)
    train_r, val_r, test_r = train_ds.records, val_ds.records, test_ds.records
    print(f"Dataset POR-KOI: {len(idx)} muestras | test {len(test_r)} "
          f"({sum(r['label']==1 for r in test_r)} pos, {sum(r['label']==0 for r in test_r)} neg)")

    print("\n" + "=" * 55 + "\nEntrenando Trial #85 sobre dataset POR-KOI\n" + "=" * 55)
    _, _, model = fo.train_and_save(train_r, val_r, params, use_local=True, save_history=False)
    torch.save(model.state_dict(), os.path.join(OUT_DIR, "best_model_perkoi.pth"))

    print("\n" + "=" * 55 + "\nRESULTADOS\n" + "=" * 55)
    m_perkoi = metrics(model, test_r)
    m_cat_on_perkoi = metrics(load_catalog_model(), test_r)

    def show(name, m):
        print(f"\n{name}")
        print(f"  AUC={m['AUC']:.4f} | recall={m['recall']:.4f} | precision={m['precision']:.4f}")
        print(f"  TP={m['tp']} FN={m['fn']} FP={m['fp']} TN={m['tn']} (n={m['n']})")

    show("B. Modelo POR-KOI  sobre test POR-KOI  (honesto, multi-planeta OK)", m_perkoi)
    show("C. Modelo catalogo sobre test POR-KOI  (degradacion produccion)", m_cat_on_perkoi)
    print("\nA. Modelo catalogo / test catalogo = 0.9458 (referencia)")
    print("   (v1 BLS single-peak / test BLS = 0.6974, con artefacto multi-planeta)")

    json.dump({"model_perkoi_on_perkoi": m_perkoi, "catalog_on_perkoi": m_cat_on_perkoi,
               "catalog_ref": 0.9458, "v1_bls_singlepeak": 0.6974},
              open(os.path.join(OUT_DIR, "comparison.json"), "w"), indent=2, default=str)
    print(f"\nGuardado: {OUT_DIR}/")


if __name__ == "__main__":
    main()
