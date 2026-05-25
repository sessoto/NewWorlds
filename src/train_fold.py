"""
Pipeline de entrenamiento sobre curvas plegadas (Approach B).
Usa el modelo Conv1D+BiLSTM y la augmentation suave de dataset_fold.
"""

import os
import sys
import json
import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, classification_report
from progress import tqdm

sys.path.insert(0, os.path.dirname(__file__))
from model_fold import FoldedTransitClassifier, count_parameters
from dataset_fold import build_datasets, make_loaders
from preprocess_fold import load_folded_index
from seed import set_seed

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

set_seed(42)


def _forward_batch(model, batch):
    """Compatible con batches (x,y,sf) o (x,y,sf,x_local). Retorna (logits, y)."""
    if len(batch) == 4:
        x, y, sf, xl = batch
        x, y, sf, xl = x.to(DEVICE), y.to(DEVICE), sf.to(DEVICE), xl.to(DEVICE)
        return model(x, sf, x_local=xl), y
    x, y, sf = batch
    x, y, sf = x.to(DEVICE), y.to(DEVICE), sf.to(DEVICE)
    return model(x, sf), y


def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0.0
    for batch in tqdm(loader, desc="  train", leave=False):
        optimizer.zero_grad()
        logits, y = _forward_batch(model, batch)
        loss = criterion(logits, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    all_logits, all_labels, total_loss = [], [], 0.0
    for batch in loader:
        logits, y = _forward_batch(model, batch)
        total_loss += criterion(logits, y).item()
        all_logits.extend(logits.cpu().numpy())
        all_labels.extend(y.cpu().numpy())
    all_logits = np.array(all_logits)
    all_labels = np.array(all_labels)
    all_probs = 1.0 / (1.0 + np.exp(-all_logits))
    auc = roc_auc_score(all_labels, all_probs)
    return total_loss / len(loader), auc, all_probs, all_labels


def train(epochs: int = 50, batch_size: int = 16, lr: float = 1e-3,
          weight_decay: float = 1e-4, early_stop_patience: int = 10,
          use_local_view: bool = False):
    os.makedirs(MODELS_DIR, exist_ok=True)

    index = load_folded_index()
    if len(index) == 0:
        print("ERROR: Sin datos plegados. Ejecuta preprocess_fold.py primero.")
        return None, None

    # Si pidieron local view, filtrar a records que tengan path_local disponible.
    if use_local_view:
        if "path_local" not in index.columns:
            print("ERROR: índice plegado no tiene 'path_local'. Re-ejecutá preprocess_fold.py.")
            return None, None
        before = len(index)
        index = index[index["path_local"].notna()].reset_index(drop=True)
        print(f"Vista local: filtrado {before} → {len(index)} records con path_local")

    print(f"Dataset plegado: {len(index)} curvas | use_local_view={use_local_view}")
    print(index["label"].value_counts().to_string())

    train_ds, val_ds, test_ds = build_datasets(index, load_local=use_local_view)
    train_loader, val_loader, test_loader = make_loaders(train_ds, val_ds, test_ds, batch_size)
    print(f"\nSplits: train={len(train_ds)} | val={len(val_ds)} | test={len(test_ds)}")

    train_labels = np.array([r["label"] for r in train_ds.records])
    n_pos = int((train_labels == 1).sum())
    n_neg = int((train_labels == 0).sum())
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32, device=DEVICE)
    print(f"Train balance: {n_pos} positivos | {n_neg} negativos | pos_weight={pos_weight.item():.3f}")

    model = FoldedTransitClassifier(use_local_view=use_local_view).to(DEVICE)
    print(f"Dispositivo: {DEVICE} | Parámetros: {count_parameters(model):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    criterion_train = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    criterion_eval = nn.BCEWithLogitsLoss()

    best_auc, history = 0.0, {"train_loss": [], "val_loss": [], "val_auc": []}
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion_train)
        val_loss, val_auc, _, _ = evaluate(model, val_loader, criterion_eval)
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_auc"].append(val_auc)

        improved = val_auc > best_auc
        marker = " *" if improved else ""
        print(f"Época {epoch:3d} | loss train={train_loss:.4f} val={val_loss:.4f} | AUC val={val_auc:.4f}{marker}")

        if improved:
            best_auc = val_auc
            torch.save(model.state_dict(), os.path.join(MODELS_DIR, "best_model_fold.pth"))
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= early_stop_patience:
            print(f"Early stopping: {early_stop_patience} épocas sin mejora.")
            break

    print(f"\nMejor AUC validación: {best_auc:.4f}")

    model.load_state_dict(torch.load(os.path.join(MODELS_DIR, "best_model_fold.pth"), map_location=DEVICE))
    _, test_auc, test_probs, test_labels = evaluate(model, test_loader, criterion_eval)
    print(f"AUC en test: {test_auc:.4f}")
    print("\nReporte de clasificación (umbral=0.5):")
    print(classification_report(test_labels, test_probs >= 0.5,
                                target_names=["sin planeta", "con planeta"], zero_division=0))

    _plot_history(history)

    # Persistir history para el dashboard
    with open(os.path.join(MODELS_DIR, "history_fold.json"), "w") as f:
        json.dump({**history, "best_auc": best_auc, "test_auc": test_auc}, f, indent=2)

    return model, history


def _plot_history(history: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history["train_loss"], label="Train")
    ax1.plot(history["val_loss"], label="Validación")
    ax1.set_title("Loss por época (folded)")
    ax1.set_xlabel("Época")
    ax1.set_ylabel("BCE Loss")
    ax1.legend()

    ax2.plot(history["val_auc"])
    ax2.set_title("AUC-ROC validación (folded)")
    ax2.set_xlabel("Época")
    ax2.set_ylabel("AUC")
    ax2.axhline(y=0.9, color="r", linestyle="--", alpha=0.5, label="Objetivo 0.90")
    ax2.legend()

    plt.tight_layout()
    os.makedirs(MODELS_DIR, exist_ok=True)
    plt.savefig(os.path.join(MODELS_DIR, "training_curves_fold.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true",
                        help="Entrena el modelo dual-view (global + local), estilo Astronet.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    train(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
          use_local_view=args.local)
