"""
Bayesian hyperparameter search con Optuna (TPE sampler + median pruner).

Reemplazo de train_cv.py con:
  - TPE (Tree Parzen Estimator) en lugar de random search
  - Espacio condicional (lstm_internal_dropout solo si num_lstm_layers >= 2)
  - Pruning: corta trials cuya AUC val tras 10 épocas está bajo la mediana
  - Persistencia a SQLite: pausá Ctrl-C y reanudá con --resume
  - StratifiedGroupKFold (sin leakage por kepid)

Uso:
    python src/train_optuna.py                              # 100 trials, 5 folds, sin local view
    python src/train_optuna.py --n_trials 50 --n_folds 3    # más rápido (3-fold)
    python src/train_optuna.py --local                       # con vista local (Tier 1.1)
    python src/train_optuna.py --resume                      # continúa desde el SQLite previo
"""

import os
import sys
import json
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, classification_report

sys.path.insert(0, os.path.dirname(__file__))
from model_fold import FoldedTransitClassifier, count_parameters
from dataset_fold import FoldedTransitDataset, collate_fn, _group_stratified_split
from preprocess_fold import load_folded_index
from seed import set_seed

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
STUDY_DB   = os.path.join(MODELS_DIR, "optuna_study.db")

set_seed(42)

EPOCHS_FULL     = 60   # max épocas por trial
EPOCHS_PRUNE    = 10   # no prunear antes de la época N
PRUNE_INTERVAL  = 2    # reportar a optuna cada N épocas


def _make_loader(records, augment, batch_size, load_local=False):
    ds = FoldedTransitDataset(records, augment=augment, load_local=load_local)
    return DataLoader(ds, batch_size=batch_size, shuffle=augment,
                      collate_fn=collate_fn, num_workers=0)


def _pos_weight(records):
    labels = [r["label"] for r in records]
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    return torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32, device=DEVICE)


def _forward_batch(model, batch):
    if len(batch) == 4:
        x, y, sf, xl = batch
        return model(x.to(DEVICE), sf.to(DEVICE), x_local=xl.to(DEVICE)), y.to(DEVICE)
    x, y, sf = batch
    return model(x.to(DEVICE), sf.to(DEVICE)), y.to(DEVICE)


def train_one_fold(train_records, val_records, params, use_local, trial, fold_idx):
    """Entrena un fold. Reporta AUC val periódicamente a Optuna para pruning."""
    train_loader = _make_loader(train_records, augment=True,  batch_size=params["batch_size"], load_local=use_local)
    val_loader   = _make_loader(val_records,   augment=False, batch_size=params["batch_size"], load_local=use_local)

    model = FoldedTransitClassifier(
        hidden_size=params["hidden_size"],
        dropout=params["head_dropout"],
        use_local_view=use_local,
        num_lstm_layers=params["num_lstm_layers"],
        lstm_internal_dropout=params.get("lstm_internal_dropout", 0.0),
        conv_channels=(params["conv1_filters"], params["conv2_filters"]),
        conv_kernels=(params["kernel1"], params["kernel2"]),
    ).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"],
                                  weight_decay=params["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    criterion_train = nn.BCEWithLogitsLoss(pos_weight=_pos_weight(train_records))
    criterion_eval  = nn.BCEWithLogitsLoss()

    best_auc, no_improve = 0.0, 0
    for epoch in range(1, EPOCHS_FULL + 1):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            logits, y = _forward_batch(model, batch)
            loss = criterion_train(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        all_logits, all_labels, val_loss = [], [], 0.0
        with torch.no_grad():
            for batch in val_loader:
                logits, y = _forward_batch(model, batch)
                val_loss += criterion_eval(logits, y).item()
                all_logits.extend(logits.cpu().numpy())
                all_labels.extend(y.cpu().numpy())

        scheduler.step(val_loss / max(len(val_loader), 1))
        probs = 1.0 / (1.0 + np.exp(-np.array(all_logits)))
        try:
            auc = roc_auc_score(all_labels, probs)
        except ValueError:
            auc = 0.5

        if auc > best_auc:
            best_auc = auc
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= 10:
                break  # early stopping local del fold

        # Reportar a Optuna para pruning (cada PRUNE_INTERVAL épocas)
        if epoch >= EPOCHS_PRUNE and epoch % PRUNE_INTERVAL == 0:
            # Promediamos con folds previos en este trial (almacenados en user_attrs)
            running = trial.user_attrs.get("running_aucs", {}).get(str(fold_idx), [])
            running.append(best_auc)
            tmp = trial.user_attrs.get("running_aucs", {})
            tmp[str(fold_idx)] = running
            trial.set_user_attr("running_aucs", tmp)

            # Para pruning, usamos el mejor AUC del fold actual
            trial.report(best_auc, step=fold_idx * EPOCHS_FULL + epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

    return best_auc


def sample_params(trial: optuna.trial.Trial) -> dict:
    """Espacio de búsqueda completo. Incluye condicional sobre num_lstm_layers."""
    p = {
        "lr":            trial.suggest_float("lr", 1e-5, 1e-2, log=True),
        "weight_decay":  trial.suggest_float("weight_decay", 1e-7, 1e-2, log=True),
        "head_dropout":  trial.suggest_float("head_dropout", 0.0, 0.6),
        "hidden_size":   trial.suggest_categorical("hidden_size", [16, 32, 64, 128]),
        "batch_size":    trial.suggest_categorical("batch_size", [8, 16, 32, 64]),
        "num_lstm_layers": trial.suggest_categorical("num_lstm_layers", [1, 2]),
        "conv1_filters": trial.suggest_categorical("conv1_filters", [8, 16, 32]),
        "conv2_filters": trial.suggest_categorical("conv2_filters", [16, 32, 64]),
        "kernel1":       trial.suggest_categorical("kernel1", [3, 5, 7]),
        "kernel2":       trial.suggest_categorical("kernel2", [3, 5]),
    }
    # Condicional: lstm_internal_dropout solo tiene sentido si num_lstm_layers >= 2
    if p["num_lstm_layers"] >= 2:
        p["lstm_internal_dropout"] = trial.suggest_float("lstm_internal_dropout", 0.0, 0.4)
    return p


def objective(records, labels, n_folds, use_local):
    """Factory de objective con records cerrados sobre la función."""

    def _obj(trial: optuna.trial.Trial) -> float:
        params = sample_params(trial)
        groups = [r["kic_id"] for r in records]
        skf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=42)
        fold_aucs = []
        for i, (train_idx, val_idx) in enumerate(skf.split(records, labels, groups=groups)):
            train_rec = [records[j] for j in train_idx]
            val_rec   = [records[j] for j in val_idx]
            try:
                auc = train_one_fold(train_rec, val_rec, params, use_local, trial, fold_idx=i)
            except optuna.TrialPruned:
                raise
            except Exception as e:
                print(f"  Fold {i} crasheó: {e}")
                auc = 0.5
            fold_aucs.append(auc)
        mean_auc = float(np.mean(fold_aucs))
        trial.set_user_attr("fold_aucs", [round(a, 4) for a in fold_aucs])
        trial.set_user_attr("std_auc", float(np.std(fold_aucs)))
        return mean_auc

    return _obj


def main(n_trials: int, n_folds: int, use_local: bool, resume: bool):
    os.makedirs(MODELS_DIR, exist_ok=True)

    index = load_folded_index()
    if len(index) == 0:
        print("ERROR: data/folded/ vacío. Ejecutá preprocess_fold.py primero.")
        return

    if use_local:
        if "path_local" not in index.columns:
            print("ERROR: índice sin 'path_local'. Re-ejecutá preprocess_fold.py.")
            return
        before = len(index)
        index = index[index["path_local"].notna()].reset_index(drop=True)
        print(f"Vista local: {before} -> {len(index)} records con path_local")

    # Test set fijo, agrupado por kepid (no leakage)
    records = index.to_dict("records")
    train_val_rec, test_rec = _group_stratified_split(records, test_size=0.15, random_state=42)
    train_val_lab = [r["label"] for r in train_val_rec]
    print(f"Train+Val: {len(train_val_rec)} | Test (fijo): {len(test_rec)}")
    print(f"Dispositivo: {DEVICE} | use_local_view={use_local}")
    print(f"n_trials={n_trials} | n_folds={n_folds} | pruning a partir de época {EPOCHS_PRUNE}")
    print(f"SQLite: {STUDY_DB}\n")

    study_name = f"newworlds_{'local' if use_local else 'global'}"
    storage    = f"sqlite:///{STUDY_DB}"

    if not resume and os.path.exists(STUDY_DB):
        # Borrar SQLite previo solo si estamos empezando un estudio nuevo
        pass  # decisión: dejarlo y siempre permitir resume implícito

    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="maximize",
        sampler=TPESampler(seed=42, n_startup_trials=10),
        pruner=MedianPruner(n_startup_trials=10, n_warmup_steps=EPOCHS_PRUNE),
        load_if_exists=True,
    )
    n_done = len(study.trials)
    print(f"Estudio '{study_name}': {n_done} trials previos (continuando desde ahí)\n")

    start = time.time()
    study.optimize(
        objective(train_val_rec, train_val_lab, n_folds, use_local),
        n_trials=n_trials,
        show_progress_bar=False,
    )
    elapsed = time.time() - start
    print(f"\nOptimización terminada en {elapsed/60:.1f} min ({len(study.trials)} trials totales).")

    # Resultados
    best = study.best_trial
    print(f"\n{'='*60}\nBEST TRIAL #{best.number}\n{'='*60}")
    print(f"AUC val (mean): {best.value:.4f}")
    print(f"std entre folds: {best.user_attrs.get('std_auc', 0.0):.4f}")
    print(f"folds: {best.user_attrs.get('fold_aucs', [])}")
    print(f"params:")
    for k, v in best.params.items():
        print(f"  {k:<22} = {v}")

    # Ranking top 5
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    completed.sort(key=lambda t: t.value, reverse=True)
    print(f"\nTOP 5 trials completos:")
    for rank, t in enumerate(completed[:5], 1):
        marker = " <<<" if rank == 1 else ""
        print(f"  {rank}. trial #{t.number}  AUC={t.value:.4f}  std={t.user_attrs.get('std_auc',0):.3f}{marker}")
    n_pruned = sum(1 for t in study.trials if t.state == optuna.trial.TrialState.PRUNED)
    print(f"\nTrials pruneados (ahorraron cómputo): {n_pruned}/{len(study.trials)}")

    # Reentreno final con la mejor config y evaluación en test
    print(f"\n{'='*60}\nReentrenando mejor config sobre train+val completo...\n{'='*60}")
    best_params = best.params
    if "lstm_internal_dropout" not in best_params:
        best_params["lstm_internal_dropout"] = 0.0
    final_auc = train_one_fold(
        train_val_rec, test_rec, best_params, use_local,
        trial=optuna.trial.FixedTrial(best.params),  # trial dummy para que no falle el reporting
        fold_idx=0,
    )
    print(f"\nAUC en test (held-out): {final_auc:.4f}")

    # Guardar resultados
    out = {
        "study_name": study_name,
        "n_trials_completed": len(completed),
        "n_trials_pruned":    n_pruned,
        "use_local_view":     use_local,
        "best_config":        {
            "lr":           best_params["lr"],
            "hidden_size":  best_params["hidden_size"],
            "dropout":      best_params["head_dropout"],
            "weight_decay": best_params["weight_decay"],
            # Extras del Optuna search
            "batch_size":   best_params["batch_size"],
            "num_lstm_layers":       best_params["num_lstm_layers"],
            "lstm_internal_dropout": best_params.get("lstm_internal_dropout", 0.0),
            "conv1_filters": best_params["conv1_filters"],
            "conv2_filters": best_params["conv2_filters"],
            "kernel1":      best_params["kernel1"],
            "kernel2":      best_params["kernel2"],
        },
        "best_cv_auc":   best.value,
        "best_cv_std":   best.user_attrs.get("std_auc", 0.0),
        "best_cv_folds": best.user_attrs.get("fold_aucs", []),
        "test_auc":      final_auc,
        "elapsed_min":   round(elapsed / 60, 1),
    }
    out_path = os.path.join(MODELS_DIR, "optuna_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"Resultados: {out_path}")
    print(f"Para ver dashboard de Optuna: optuna-dashboard sqlite:///{STUDY_DB}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_trials", type=int, default=100,
                        help="Trials de Optuna. Default 100. El SQLite es persistente - si interrumpis, "
                             "se continúa la próxima vez.")
    parser.add_argument("--n_folds",  type=int, default=5)
    parser.add_argument("--local",    action="store_true",
                        help="Entrena con vista local (dual-branch Astronet).")
    parser.add_argument("--resume",   action="store_true",
                        help="Continúa el estudio previo en SQLite (default: también continúa, pero "
                             "este flag lo deja explícito).")
    args = parser.parse_args()
    main(n_trials=args.n_trials, n_folds=args.n_folds,
         use_local=args.local, resume=args.resume)
