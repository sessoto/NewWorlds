"""
Predicción sobre estrellas reales (TESS o Kepler).
Para cada estrella: descarga, preprocesa y corre una búsqueda multi-planeta con
TLS (encuentra un período, lo enmascara, busca el siguiente) — clasificando cada
candidato con el modelo. Reporta todos los planetas detectados por sistema.

Uso:
    python src/predict.py                          # demo con 6 estrellas conocidas
    python src/predict.py --tic 150428135          # TOI-700 por TIC ID (TESS)
    python src/predict.py --kic 757450             # Kepler-4 por KIC ID
    python src/predict.py --kic 11295426 --max-planets 5
    python src/predict.py --kic 757450 --max-planets 3 --sde-min 8 --threshold 0.5
"""

import os
import sys
import json
import argparse
import warnings
import numpy as np
import pandas as pd
import torch
import lightkurve as lk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(__file__))
from model_fold import FoldedTransitClassifier
from preprocess_fold import (normalize_robust, fold_to_bins, fold_to_local_view,
                             find_tls_periods, find_bls_period_t0_duration,
                             refine_period_candidates, has_secondary_eclipse)
from dataset_fold import _transit_width_fraction
from pipeline import download_and_clean
from seed import set_seed

set_seed(42)

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
MODEL_PATH = os.path.join(MODELS_DIR, "best_model_cv.pth")
MODEL_PATH_FALLBACK = os.path.join(MODELS_DIR, "best_model_fold.pth")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
N_BINS = 200
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Estrellas demo: (nombre, misión, id, ¿tiene planeta confirmado?)
DEMO_STARS = [
    ("Kepler-4",     "Kepler", "KIC 757450",    True),
    ("Kepler-10",    "Kepler", "KIC 11904151",   True),
    ("Kepler-22",    "Kepler", "KIC 10593626",   True),
    ("KIC 3542116",  "Kepler", "KIC 3542116",    False),  # no planeta conocido
    ("TOI-700",      "TESS",   "TIC 150428135",  True),
    ("TIC 260647166","TESS",   "TIC 260647166",  False),  # no planeta conocido
]


def load_model() -> FoldedTransitClassifier:
    cv_results_path = os.path.join(MODELS_DIR, "cv_results.json")
    if os.path.exists(MODEL_PATH) and os.path.exists(cv_results_path):
        with open(cv_results_path) as f:
            cv = json.load(f)
        cfg = cv.get("best_config", {})
        hidden_size = cfg.get("hidden_size", 32)
        dropout     = cfg.get("dropout", 0.3)
        use_local   = bool(cv.get("use_local_view", False))
        # Parámetros arquitectónicos del Optuna search (default = arquitectura previa)
        num_lstm_layers       = cfg.get("num_lstm_layers", 1)
        lstm_internal_dropout = cfg.get("lstm_internal_dropout", 0.0)
        conv1_filters         = cfg.get("conv1_filters", 16)
        conv2_filters         = cfg.get("conv2_filters", 32)
        kernel1               = cfg.get("kernel1", 5)
        kernel2               = cfg.get("kernel2", 3)
        print(f"Usando best_model_cv.pth (hidden={hidden_size}, dropout={dropout:.3f}, "
              f"local_view={use_local}, conv=[{conv1_filters},{conv2_filters}], "
              f"kernels=[{kernel1},{kernel2}], lstm_layers={num_lstm_layers})")
        model = FoldedTransitClassifier(
            hidden_size=hidden_size, dropout=dropout, use_local_view=use_local,
            num_lstm_layers=num_lstm_layers,
            lstm_internal_dropout=lstm_internal_dropout,
            conv_channels=(conv1_filters, conv2_filters),
            conv_kernels=(kernel1, kernel2),
        ).to(DEVICE)
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    elif os.path.exists(MODEL_PATH_FALLBACK):
        print("Usando best_model_fold.pth (fallback, sin vista local)")
        model = FoldedTransitClassifier().to(DEVICE)
        model.load_state_dict(torch.load(MODEL_PATH_FALLBACK, map_location=DEVICE))
    else:
        raise FileNotFoundError(
            f"No se encontró ningún modelo en {MODELS_DIR}\n"
            "Ejecuta primero: python src/train_cv.py  (o src/train_fold.py)"
        )
    model.eval()
    return model


def download_lightcurve(star_id: str, mission: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Wrapper sobre pipeline.download_and_clean — mantenido por compatibilidad."""
    return download_and_clean(star_id, mission=mission, verbose=True)


@torch.no_grad()
def predict_star(model: FoldedTransitClassifier, folded_flux: np.ndarray,
                 local_flux: np.ndarray | None = None) -> float:
    """Retorna la probabilidad (0-1) de que la estrella tenga un planeta en tránsito.
    Si el modelo tiene use_local_view=True, requiere local_flux."""
    flux_norm = normalize_robust(folded_flux)
    x  = torch.tensor(flux_norm, dtype=torch.float32).unsqueeze(0).unsqueeze(-1).to(DEVICE)
    sf = torch.tensor([_transit_width_fraction(flux_norm)], dtype=torch.float32).to(DEVICE)
    if getattr(model, "use_local_view", False):
        if local_flux is None:
            return 0.0  # sin vista local disponible; el modelo no puede predecir
        local_norm = normalize_robust(local_flux)
        xl = torch.tensor(local_norm, dtype=torch.float32).unsqueeze(0).unsqueeze(-1).to(DEVICE)
        logit = model(x, sf, x_local=xl)
    else:
        logit = model(x, sf)
    return torch.sigmoid(logit).item()


def analyze_star(name: str, star_id: str, mission: str,
                 model: FoldedTransitClassifier,
                 max_planets: int = 5, sde_min: float = 7.0,
                 threshold: float = 0.5) -> tuple[dict, list[dict]]:
    """Analiza una estrella y detecta TODOS los planetas en tránsito que
    encuentre (búsqueda multi-planeta vía TLS iterativo con enmascarado).

    Devuelve (result_dict, panels). `panels` es una lista de dicts listos para
    graficar: uno por planeta detectado (prob ≥ threshold), o uno solo con la
    mejor señal disponible si la estrella no tiene planeta.
    """
    print(f"\n{'='*55}")
    print(f"  {name}  ({star_id}, {mission})")
    print(f"{'='*55}")

    result = {"name": name, "star_id": star_id, "mission": mission,
              "status": "ok", "planets": []}

    print("  [1/3] Descargando curva de luz...")
    lc_data = download_lightcurve(star_id, mission)
    if lc_data is None:
        print("  FALLÓ: no se pudo obtener la curva de luz.")
        result["status"] = "download_failed"
        return result, []

    time, flux = lc_data
    print(f"        {len(flux):,} puntos | tiempo: {time[0]:.1f} – {time[-1]:.1f} días")

    # Búsqueda multi-planeta adaptiva: TLS encuentra un período, lo enmascara y
    # busca el siguiente, hasta max_planets o hasta que no quede señal (SDE bajo).
    print(f"  [2/3] Buscando hasta {max_planets} planeta(s) (TLS adaptivo, ~22 min/candidato)...")
    candidates = find_tls_periods(time, flux, n_peaks=max_planets, sde_min=sde_min)
    if not candidates:
        print("  FALLÓ: búsqueda de período falló.")
        result["status"] = "tls_failed"
        return result, []
    print(f"        {len(candidates)} candidato(s) TLS: "
          f"{[f'P={P:.3f}d SDE={sde:.1f}' for P, _, _, sde in candidates]}")

    print("  [3/3] Clasificando cada candidato con el modelo (filtro EB activo)...")
    needs_local = getattr(model, "use_local_view", False)
    evaluated = []
    n_eb_rejected = 0
    for period, t0, duration_days, sde in candidates:
        folded = fold_to_bins(time, flux, period=period, epoch_time=t0, n_bins=N_BINS)
        if folded is None:
            continue
        if has_secondary_eclipse(folded):
            n_eb_rejected += 1
            continue
        local = None
        if needs_local and duration_days is not None:
            local = fold_to_local_view(time, flux, period=period, epoch_time=t0,
                                       duration_days=duration_days)
        prob = predict_star(model, folded, local_flux=local)
        evaluated.append({"period": period, "t0": t0, "duration": duration_days,
                          "sde": sde, "prob": prob, "folded": folded})
    if n_eb_rejected:
        print(f"        {n_eb_rejected} candidato(s) descartado(s) por eclipse secundario (EB)")

    if not evaluated:
        print("  FALLÓ: no se pudo plegar ningún candidato.")
        result["status"] = "fold_failed"
        return result, []

    # Planetas = candidatos donde el modelo supera el umbral. Ordenados por
    # período ascendente (del planeta interior al exterior).
    planets = sorted([e for e in evaluated if e["prob"] >= threshold],
                     key=lambda e: e["period"])

    panels = []
    if planets:
        for idx, e in enumerate(planets, 1):
            result["planets"].append({"period": e["period"], "prob": e["prob"], "sde": e["sde"]})
            conf = "alta" if abs(e["prob"] - 0.5) > 0.25 else "baja"
            panels.append({"title": f"{name} · planeta {idx}/{len(planets)}",
                           "period": e["period"], "prob": e["prob"],
                           "folded": e["folded"], "is_planet": True})
            print(f"  >>> Planeta {idx}: P={e['period']:.4f} d | prob={e['prob']:.3f} "
                  f"(SDE={e['sde']:.1f}) [confianza {conf}]")
        print(f"\n  >>> Veredicto: {len(planets)} PLANETA(S) DETECTADO(S)")
    else:
        best = max(evaluated, key=lambda e: e["prob"])
        panels.append({"title": name, "period": best["period"], "prob": best["prob"],
                       "folded": best["folded"], "is_planet": False})
        print(f"\n  >>> Mejor señal: P={best['period']:.4f} d | prob={best['prob']:.3f}")
        print("  >>> Veredicto: SIN PLANETA")

    return result, panels


def print_summary(results: list[dict]):
    print(f"\n{'='*70}")
    print("RESUMEN")
    print(f"{'='*70}")
    print(f"{'Estrella':<20} {'#Planetas':<10} {'Períodos (d)':<28} {'Veredicto'}")
    print("-" * 70)
    for r in results:
        if r["status"] != "ok":
            print(f"{r['name']:<20} {'—':<10} {'—':<28} ERROR ({r['status']})")
            continue
        n = len(r["planets"])
        if n == 0:
            print(f"{r['name']:<20} {0:<10} {'—':<28} SIN PLANETA")
        else:
            periods = ", ".join(f"{p['period']:.3f}" for p in r["planets"])
            print(f"{r['name']:<20} {n:<10} {periods:<28} {n} PLANETA(S)")
    print()


def save_plot(panels: list[dict]):
    """Guarda una figura con la curva plegada de cada planeta detectado
    (o de la mejor señal en estrellas sin planeta)."""
    panels = [p for p in panels if p.get("folded") is not None]
    if not panels:
        return

    n = len(panels)
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.5 * nrows))
    axes = np.array(axes).reshape(-1) if n > 1 else [axes]

    phase = np.linspace(-0.5, 0.5, N_BINS, endpoint=False)
    for ax, p in zip(axes, panels):
        flux_norm = normalize_robust(p["folded"])
        color = "#2196F3" if p["is_planet"] else "#9E9E9E"
        ax.plot(phase, flux_norm, linewidth=0.9, color=color)
        ax.axvline(0, color="red", linewidth=0.7, alpha=0.6, linestyle="--")
        verdict = "CON PLANETA" if p["is_planet"] else "SIN PLANETA"
        ax.set_title(f"{p['title']}\nP={p['period']:.3f}d | p={p['prob']:.2f} → {verdict}",
                     fontsize=8, color=color)
        ax.set_xlabel("Fase", fontsize=7)
        ax.set_ylabel("Flujo norm.", fontsize=7)
        ax.tick_params(labelsize=6)

    for ax in axes[len(panels):]:
        ax.set_visible(False)

    plt.suptitle("NewWorlds — Predicciones sobre datos reales", fontsize=10, y=1.02)
    plt.tight_layout()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "predictions.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Figura guardada en: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Predice planetas en tránsito con NewWorlds")
    parser.add_argument("--tic", nargs="+", type=int, metavar="ID",
                        help="TIC IDs de TESS (ej: --tic 150428135 260647166)")
    parser.add_argument("--kic", nargs="+", type=int, metavar="ID",
                        help="KIC IDs de Kepler (ej: --kic 757450)")
    parser.add_argument("--max-planets", type=int, default=5,
                        help="Máx planetas a buscar por estrella (default: 5)")
    parser.add_argument("--sde-min", type=float, default=7.0,
                        help="SDE mínimo de TLS para seguir buscando más planetas (default: 7.0)")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Umbral de probabilidad para declarar planeta (default: 0.5)")
    args = parser.parse_args()

    if args.tic or args.kic:
        stars = []
        if args.tic:
            for tid in args.tic:
                stars.append((f"TIC {tid}", f"TIC {tid}", "TESS"))
        if args.kic:
            for kid in args.kic:
                stars.append((f"KIC {kid}", f"KIC {kid}", "Kepler"))
    else:
        stars = [(name, sid, mission) for name, mission, sid, _ in DEMO_STARS]

    print(f"\nCargando modelo desde {MODEL_PATH}...")
    model = load_model()
    print(f"Modelo cargado. Dispositivo: {DEVICE}")
    print(f"\nAnalizando {len(stars)} estrellas (máx {args.max_planets} planeta(s) c/u)...\n")

    results = []
    all_panels = []

    for name, star_id, mission in stars:
        r, panels = analyze_star(name, star_id, mission, model,
                                 max_planets=args.max_planets, sde_min=args.sde_min,
                                 threshold=args.threshold)
        results.append(r)
        all_panels.extend(panels)

    print_summary(results)
    save_plot(all_panels)


if __name__ == "__main__":
    main()
