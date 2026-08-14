"""
FASE 2 del enfoque ciego: clasifica los folds guardados por la Fase 1 con AMBOS
modelos (producción y experimental por-KOI). Usa torch pero NO TLS, así no hay
conflicto de multiprocessing.

Lee results/tls_blind/KIC_*.json (de la Fase 1), clasifica cada candidato plegado,
enriquece el JSON con prob_produccion y prob_perkoi, y reporta el agregado:
recall (planetas reales detectados) y falsas alarmas por modelo.

Idempotente: salta candidatos que ya tienen probs. Uso:
    TQDM_DISABLE=1 python src/experiment_tls_classify.py
"""
import os
import sys
import json
import glob
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from model_fold import FoldedTransitClassifier  # noqa: E402
from dataset_fold import FoldedTransitDataset  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
RESULTS = os.path.join(ROOT, "results", "tls_blind")
FDIR = os.path.join(ROOT, "data", "folded_tls_blind")
FLOCAL = os.path.join(ROOT, "data", "folded_local_tls_blind")
MODELS = os.path.join(ROOT, "models")
DEVICE = torch.device("cpu")


def load_model(pth):
    cfg = json.load(open(os.path.join(MODELS, "cv_results.json")))["best_config"]
    m = FoldedTransitClassifier(
        hidden_size=cfg["hidden_size"], dropout=cfg["dropout"], use_local_view=True,
        num_lstm_layers=cfg["num_lstm_layers"], lstm_internal_dropout=cfg["lstm_internal_dropout"],
        conv_channels=(cfg["conv1_filters"], cfg["conv2_filters"]),
        conv_kernels=(cfg["kernel1"], cfg["kernel2"]))
    m.load_state_dict(torch.load(pth, map_location=DEVICE))
    m.eval()
    return m


def classify(model, fname):
    pg, pl = os.path.join(FDIR, fname), os.path.join(FLOCAL, fname)
    if not (os.path.exists(pg) and os.path.exists(pl)):
        return None
    rec = {"path": pg, "path_local": pl, "label": 1, "kic_id": "0", "koi_id": "x"}
    x, y, sf, xl = FoldedTransitDataset([rec], augment=False, load_local=True)[0]
    with torch.no_grad():
        logit = model(x.unsqueeze(0), sf.unsqueeze(0), x_local=xl.unsqueeze(0))
    return float(1 / (1 + np.exp(-logit.item())))


def main():
    m_prod = load_model(os.path.join(MODELS, "best_model_cv.pth"))
    m_pk = load_model(os.path.join(MODELS, "experimental_perkoi", "best_model_perkoi.pth"))

    files = [f for f in glob.glob(os.path.join(RESULTS, "KIC_*.json"))]
    n_class = 0
    for jf in files:
        res = json.load(open(jf))
        changed = False
        for c in res.get("candidates", []):
            if c.get("fold_file") and "prob_produccion" not in c:
                pp = classify(m_prod, c["fold_file"])
                pk = classify(m_pk, c["fold_file"])
                if pp is not None:
                    c["prob_produccion"], c["prob_perkoi"] = pp, pk
                    changed = True
                    n_class += 1
        if changed:
            tmp = jf + ".tmp"
            json.dump(res, open(tmp, "w"), indent=1, default=str)
            os.replace(tmp, jf)

    # ----- agregado -----
    thr = 0.5
    real = {"prod": 0, "pk": 0, "total": 0}
    falsa = {"prod": 0, "pk": 0, "total": 0}
    for jf in files:
        for c in json.load(open(jf)).get("candidates", []):
            if "prob_produccion" not in c:
                continue
            if c.get("es_planeta_real"):
                real["total"] += 1
                real["prod"] += c["prob_produccion"] >= thr
                real["pk"] += c["prob_perkoi"] >= thr
            else:
                falsa["total"] += 1
                falsa["prod"] += c["prob_produccion"] >= thr
                falsa["pk"] += c["prob_perkoi"] >= thr

    print(f"\nEstrellas con resultados: {len(files)} | candidatos clasificados esta corrida: {n_class}")
    print("=" * 60)
    print("PLANETAS REALES (candidatos TLS que coinciden con confirmado):")
    print(f"  total: {real['total']}")
    if real['total']:
        print(f"  detectados producción : {real['prod']} ({100*real['prod']/real['total']:.0f}% recall)")
        print(f"  detectados por-KOI    : {real['pk']} ({100*real['pk']/real['total']:.0f}% recall)")
    print("\nFALSAS ALARMAS (candidatos TLS que NO son planeta confirmado):")
    print(f"  total: {falsa['total']}")
    if falsa['total']:
        print(f"  llamados planeta producción : {falsa['prod']} ({100*falsa['prod']/falsa['total']:.0f}%)")
        print(f"  llamados planeta por-KOI    : {falsa['pk']} ({100*falsa['pk']/falsa['total']:.0f}%)")


if __name__ == "__main__":
    main()
