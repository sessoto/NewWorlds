"""
Random search de hiperparámetros con k-fold cross-validation sobre curvas plegadas.

Flujo:
  1. Separa un test set fijo (15%) antes de cualquier CV.
  2. Prueba N_ITER configuraciones aleatorias, cada una evaluada con N_FOLDS folds.
  3. Reentrena la mejor configuración sobre todos los datos train+val.
  4. Evalúa en el test set y guarda best_model_cv.pth + cv_results.json.

Uso:
  python src/train_cv.py
  python src/train_cv.py --n_iter 30 --n_folds 5
"""

import os
import sys
import json
import random
import argparse
import time
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.metrics import roc_auc_score, classification_report
from progress import tqdm

sys.path.insert(0, os.path.dirname(__file__))
from model_fold import FoldedTransitClassifier, count_parameters
from dataset_fold import FoldedTransitDataset, collate_fn, _group_stratified_split
from preprocess_fold import load_folded_index
from seed import set_seed

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

set_seed(42)

EPOCHS = 50
BATCH_SIZE = 16
EARLY_STOP_PATIENCE = 10

# Espacio de búsqueda
SEARCH_SPACE = {
    "lr":           [1e-4, 3e-4, 5e-4, 1e-3, 2e-3],
    "hidden_size":  [32, 64, 128],
    "dropout":      [0.1, 0.2, 0.3, 0.4, 0.5],
    "weight_decay": [1e-5, 1e-4, 1e-3],
}


def sample_config(seed: int) -> dict:
    rng = random.Random(seed)
    return {k: rng.choice(v) for k, v in SEARCH_SPACE.items()}


def _make_loader(records: list, augment: bool, load_local: bool = False) -> DataLoader:
    ds = FoldedTransitDataset(records, augment=augment, load_local=load_local)
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=augment, collate_fn=collate_fn, num_workers=0)


def _forward_batch(model, batch):
    """Igual que train_fold._forward_batch — soporta batches con o sin x_local."""
    if len(batch) == 4:
        x, y, sf, xl = batch
        x, y, sf, xl = x.to(DEVICE), y.to(DEVICE), sf.to(DEVICE), xl.to(DEVICE)
        return model(x, sf, x_local=xl), y
    x, y, sf = batch
    x, y, sf = x.to(DEVICE), y.to(DEVICE), sf.to(DEVICE)
    return model(x, sf), y


def _pos_weight(records: list) -> torch.Tensor:
    labels = [r["label"] for r in records]
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    return torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32, device=DEVICE)


def train_model(train_records: list, val_records: list, config: dict,
                verbose: bool = False, use_local_view: bool = False) -> tuple[float, nn.Module, dict]:
    """Entrena un modelo con la config dada. Retorna (best_val_auc, modelo, history)."""
    train_loader = _make_loader(train_records, augment=True,  load_local=use_local_view)
    val_loader   = _make_loader(val_records,   augment=False, load_local=use_local_view)

    model = FoldedTransitClassifier(
        hidden_size=config["hidden_size"],
        dropout=config["dropout"],
        use_local_view=use_local_view,
    ).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"],
                                 weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    criterion_train = nn.BCEWithLogitsLoss(pos_weight=_pos_weight(train_records))
    criterion_eval = nn.BCEWithLogitsLoss()

    best_auc = 0.0
    best_state = None
    no_improve = 0
    history = {"train_loss": [], "val_loss": [], "val_auc": []}

    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_train_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            logits, y = _forward_batch(model, batch)
            loss = criterion_train(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_train_loss += loss.item()
        epoch_train_loss /= max(len(train_loader), 1)

        model.eval()
        all_logits, all_labels = [], []
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                logits, y = _forward_batch(model, batch)
                val_loss += criterion_eval(logits, y).item()
                all_logits.extend(logits.cpu().numpy())
                all_labels.extend(y.cpu().numpy())
        val_loss /= max(len(val_loader), 1)

        scheduler.step(val_loss)
        probs = 1.0 / (1.0 + np.exp(-np.array(all_logits)))
        try:
            auc = roc_auc_score(all_labels, probs)
        except ValueError:
            auc = 0.5

        history["train_loss"].append(epoch_train_loss)
        history["val_loss"].append(val_loss)
        history["val_auc"].append(auc)

        if verbose:
            print(f"  Época {epoch:3d} | loss train={epoch_train_loss:.4f} val={val_loss:.4f} | AUC val={auc:.4f}{' *' if auc > best_auc else ''}")

        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= EARLY_STOP_PATIENCE:
            break

    if best_state is not None:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    return best_auc, model, history


def evaluate_config(records: list, labels: list, config: dict, n_folds: int,
                     use_local_view: bool = False) -> tuple[float, list]:
    """Evalúa una configuración con StratifiedGroupKFold (agrupado por kepid)."""
    groups = [r["kic_id"] for r in records]
    skf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=42)
    fold_aucs = []

    for train_idx, val_idx in skf.split(records, labels, groups=groups):
        train_rec = [records[i] for i in train_idx]
        val_rec = [records[i] for i in val_idx]
        auc, _, _ = train_model(train_rec, val_rec, config, verbose=False,
                                use_local_view=use_local_view)
        fold_aucs.append(round(auc, 4))

    return float(np.mean(fold_aucs)), fold_aucs


@torch.no_grad()
def evaluate_test(model: nn.Module, test_records: list,
                  use_local_view: bool = False) -> tuple[float, np.ndarray, np.ndarray]:
    test_loader = _make_loader(test_records, augment=False, load_local=use_local_view)
    model.eval()
    all_logits, all_labels = [], []
    for batch in test_loader:
        logits, y = _forward_batch(model, batch)
        all_logits.extend(logits.cpu().numpy())
        all_labels.extend(y.cpu().numpy())
    probs = 1.0 / (1.0 + np.exp(-np.array(all_logits)))
    auc = roc_auc_score(all_labels, probs)
    return auc, probs, np.array(all_labels)


def save_results_plot(cv_results: list):
    configs = [f"C{i+1}" for i in range(len(cv_results))]
    aucs = [r["mean_auc"] for r in cv_results]
    stds = [float(np.std(r["fold_aucs"])) for r in cv_results]

    fig, ax = plt.subplots(figsize=(max(8, len(configs) * 0.5), 4))
    colors = ["#2196F3" if a == max(aucs) else "#90CAF9" for a in aucs]
    ax.bar(configs, aucs, yerr=stds, color=colors, capsize=3)
    ax.axhline(y=0.5, color="gray", linestyle="--", alpha=0.5, label="Azar")
    ax.set_title("AUC promedio por configuración (k-fold CV)")
    ax.set_xlabel("Configuración")
    ax.set_ylabel("AUC val (promedio)")
    ax.set_ylim(0, 1)
    ax.legend()
    plt.tight_layout()
    os.makedirs(MODELS_DIR, exist_ok=True)
    plt.savefig(os.path.join(MODELS_DIR, "cv_search.png"), dpi=150)
    plt.close(fig)


def main(n_iter: int = 20, n_folds: int = 5, use_local_view: bool = False):
    os.makedirs(MODELS_DIR, exist_ok=True)

    index = load_folded_index()
    if len(index) == 0:
        print("ERROR: Sin datos plegados. Ejecuta preprocess_fold.py primero.")
        return

    if use_local_view:
        if "path_local" not in index.columns:
            print("ERROR: índice no tiene 'path_local'. Re-ejecutá preprocess_fold.py.")
            return
        before = len(index)
        index = index[index["path_local"].notna()].reset_index(drop=True)
        print(f"Vista local activada: {before} → {len(index)} records con path_local")

    print(f"Dataset plegado: {len(index)} curvas | use_local_view={use_local_view}")
    print(index["label"].value_counts().to_string())

    # Test set fijo — separado antes de cualquier CV, agrupado por kepid para
    # que ningún kepid aparezca en train Y test.
    records = index.to_dict("records")
    train_val_rec, test_rec = _group_stratified_split(records, test_size=0.15, random_state=42)
    train_val_lab = [r["label"] for r in train_val_rec]
    print(f"\nTrain+Val: {len(train_val_rec)} | Test (fijo): {len(test_rec)}")
    print(f"  kepids únicos train+val: {len(set(r['kic_id'] for r in train_val_rec))} | test: {len(set(r['kic_id'] for r in test_rec))}")
    print(f"Dispositivo: {DEVICE}\n")
    print(f"Iniciando random search: {n_iter} configuraciones × {n_folds} folds")
    print("=" * 60)

    cv_results = []
    search_start = time.time()
    for i in range(n_iter):
        config = sample_config(seed=i * 7 + 13)
        elapsed = time.time() - search_start
        pct = (i / n_iter) * 100
        eta_str = ""
        if i > 0:
            eta = elapsed / i * (n_iter - i)
            eta_str = f" | ETA {eta/60:.1f} min"
        print(f"\n[{pct:5.1f}%{eta_str}] Config {i+1:2d}/{n_iter}: "
              f"lr={config['lr']} | hidden={config['hidden_size']} "
              f"| dropout={config['dropout']} | wd={config['weight_decay']}")

        mean_auc, fold_aucs = evaluate_config(train_val_rec, train_val_lab, config, n_folds,
                                              use_local_view=use_local_view)
        std_auc = float(np.std(fold_aucs))
        print(f"  AUC CV: {mean_auc:.4f} ± {std_auc:.4f}  {fold_aucs}")
        cv_results.append({"config": config, "mean_auc": mean_auc,
                           "std_auc": std_auc, "fold_aucs": fold_aucs})

    cv_results.sort(key=lambda x: x["mean_auc"], reverse=True)
    best = cv_results[0]

    print("\n" + "=" * 60)
    print("RANKING DE CONFIGURACIONES:")
    for rank, r in enumerate(cv_results, 1):
        marker = " <<< MEJOR" if rank == 1 else ""
        print(f"  {rank:2d}. AUC={r['mean_auc']:.4f} ± {r['std_auc']:.4f} | {r['config']}{marker}")

    print(f"\nReentrenando la mejor configuración sobre todos los datos train+val...")
    best_val_auc, best_model, best_history = train_model(
        train_val_rec, test_rec, best["config"], verbose=True,
        use_local_view=use_local_view,
    )

    test_auc, test_probs, test_labels = evaluate_test(best_model, test_rec,
                                                       use_local_view=use_local_view)
    print(f"\nAUC en test: {test_auc:.4f}")
    print("\nReporte de clasificación (umbral=0.5):")
    print(classification_report(test_labels, test_probs >= 0.5,
                                target_names=["sin planeta", "con planeta"], zero_division=0))

    torch.save(best_model.state_dict(), os.path.join(MODELS_DIR, "best_model_cv.pth"))
    print(f"Modelo guardado en models/best_model_cv.pth")

    with open(os.path.join(MODELS_DIR, "cv_results.json"), "w") as f:
        json.dump({
            "n_folds": n_folds,
            "n_iter": n_iter,
            "use_local_view": use_local_view,
            "best_config": best["config"],
            "best_cv_auc": best["mean_auc"],
            "best_cv_std": best["std_auc"],
            "test_auc": test_auc,
            "all_results": cv_results,
        }, f, indent=2)
    print("Resultados guardados en models/cv_results.json")

    # Sincroniza history_fold.json con el reentreno final para que el dashboard
    # (1_Curvas.py) muestre las curvas del modelo realmente persistido en
    # best_model_cv.pth, en lugar de las del último train_fold.py independiente.
    with open(os.path.join(MODELS_DIR, "history_fold.json"), "w") as f:
        json.dump({
            **best_history,
            "best_auc": best_val_auc,
            "test_auc": test_auc,
            "source": "train_cv.py (reentreno final)",
        }, f, indent=2)
    print("History sincronizado en models/history_fold.json")

    save_results_plot(cv_results)
    print("Gráfico guardado en models/cv_search.png")

    total = time.time() - search_start
    print(f"\nTiempo total: {total/60:.1f} min")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_iter", type=int, default=20, help="Configuraciones aleatorias a probar")
    parser.add_argument("--n_folds", type=int, default=5, help="Número de folds")
    parser.add_argument("--local", action="store_true",
                        help="Activa la rama local (Astronet). Requiere data/folded_local/.")
    args = parser.parse_args()
    main(n_iter=args.n_iter, n_folds=args.n_folds, use_local_view=args.local)
