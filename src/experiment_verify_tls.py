"""
Verificación end-to-end: ¿el modelo por-KOI detecta planetas reales cuando el
período lo estima TLS (como en inferencia real, predict.py)?

Para cada planeta de test: TLS estima período+T0 → pliega (global+local) → clasifica
con el modelo POR-KOI y con el modelo CATÁLOGO (producción actual). Confirma que el
por-KOI transfiere a TLS y que el catálogo falla.

TLS en rango estrecho alrededor del período de catálogo (rápido; da el T0 de calidad
TLS que es lo que importa para el centrado).
"""
import os
import sys
import json
import shutil

sys.path.insert(0, os.path.dirname(__file__))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import preprocess_fold as pf  # noqa: E402
from model_fold import FoldedTransitClassifier  # noqa: E402

BASE = os.path.join(os.path.dirname(__file__), "..", "data")
MODELS = os.path.join(os.path.dirname(__file__), "..", "models")
VDIR = os.path.join(BASE, "folded_verify")
VLOCAL = os.path.join(BASE, "folded_local_verify")
DEVICE = torch.device("cpu")


def load_model(pth_path):
    cfg = json.load(open(os.path.join(MODELS, "cv_results.json")))["best_config"]
    m = FoldedTransitClassifier(
        hidden_size=cfg["hidden_size"], dropout=cfg["dropout"], use_local_view=True,
        num_lstm_layers=cfg["num_lstm_layers"], lstm_internal_dropout=cfg["lstm_internal_dropout"],
        conv_channels=(cfg["conv1_filters"], cfg["conv2_filters"]),
        conv_kernels=(cfg["kernel1"], cfg["kernel2"]),
    ).to(DEVICE)
    m.load_state_dict(torch.load(pth_path, map_location=DEVICE))
    m.eval()
    return m


def classify(model, record):
    from dataset_fold import FoldedTransitDataset
    ds = FoldedTransitDataset([record], augment=False, load_local=True)
    x, y, sf, xl = ds[0]
    with torch.no_grad():
        logit = model(x.unsqueeze(0), sf.unsqueeze(0), x_local=xl.unsqueeze(0))
    return float(1 / (1 + np.exp(-logit.item())))


def main():
    for d in (VDIR, VLOCAL):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
    pf.FOLDED_DIR, pf.FOLDED_LOCAL_DIR = VDIR, VLOCAL

    planets = json.load(open(
        r"C:\Users\p_373\AppData\Local\Temp\claude"
        r"\C--Users-p-373-OneDrive-Escritorio-Projectos-Mati-NewWorlds--claude-worktrees-brave-bhaskara-357e1f"
        r"\cb66a5ce-9a7e-451e-8e0b-60ffa1a5088d\scratchpad\verify_planets.json"))

    m_perkoi = load_model(os.path.join(MODELS, "experimental_perkoi", "best_model_perkoi.pth"))
    m_catalog = load_model(os.path.join(MODELS, "best_model_cv.pth"))

    print(f"{'planeta':<26}{'P_TLS':>8}{'perKOI':>9}{'catalogo':>10}")
    print("-" * 55)
    det_perkoi = det_cat = 0
    for kic, koi, p_cat in planets:
        d = pd.read_csv(os.path.join(BASE, "processed", f"KIC_{kic}.csv"))
        t, f = d["time"].values.astype(np.float64), d["flux"].values.astype(np.float64)
        # TLS rango estrecho alrededor del periodo de catalogo (rapido)
        res = pf.find_tls_period_t0_duration(t, f, period_min=p_cat * 0.9, period_max=p_cat * 1.1)
        if res is None:
            print(f"KIC {kic} {koi:<12} TLS fallo")
            continue
        P, t0, dur = res
        fname = f"KIC_{kic}_{koi}_label1.csv"
        gok, lok = pf._process_row(t, f, P, t0, dur,
                                   os.path.join(VDIR, fname), os.path.join(VLOCAL, fname), fname)
        if not (gok and lok):
            print(f"KIC {kic} {koi:<12} fold fallo")
            continue
        rec = {"path": os.path.join(VDIR, fname), "path_local": os.path.join(VLOCAL, fname),
               "label": 1, "kic_id": str(kic), "koi_id": koi}
        pk = classify(m_perkoi, rec)
        ct = classify(m_catalog, rec)
        det_perkoi += pk >= 0.5
        det_cat += ct >= 0.5
        mark_pk = "OK" if pk >= 0.5 else "MISS"
        mark_ct = "OK" if ct >= 0.5 else "MISS"
        print(f"KIC {kic} {koi:<12}{P:>8.3f}{pk:>7.2f} {mark_pk:<4}{ct:>6.2f} {mark_ct}")

    n = len(planets)
    print("-" * 55)
    print(f"DETECTADOS: por-KOI {det_perkoi}/{n}  |  catalogo {det_cat}/{n}")


if __name__ == "__main__":
    main()
