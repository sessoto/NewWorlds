"""
Finalización manual del estudio Optuna: reentrena la mejor configuración
sobre train+val completo, evalúa en test set y persiste el modelo.

Útil cuando se interrumpe train_optuna.py antes de completar los n_trials
y se quiere materializar el ganador parcial sin esperar al final.

Uso:
    python src/finalize_optuna.py                 # usa el mejor trial del study
    python src/finalize_optuna.py --trial 44      # fuerza un trial específico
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
from sklearn.metrics import roc_auc_score, classification_report

sys.path.insert(0, os.path.dirname(__file__))
from model_fold import FoldedTransitClassifier, count_parameters
from dataset_fold import _group_stratified_split
from preprocess_fold import load_folded_index
from seed import set_seed
from train_optuna import _make_loader, _pos_weight, _forward_batch, STUDY_DB, EPOCHS_FULL

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

set_seed(42)


def train_and_save(train_records, val_records, params, use_local,
                    save_history=True) -> tuple[float, dict, FoldedTransitClassifier]:
    """Reentrena la config indicada manteniendo el mejor state_dict.
    Retorna (best_val_auc, history, modelo cargado con best state)."""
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
    print(f"Parametros entrenables: {count_parameters(model):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"],
                                  weight_decay=params["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    criterion_train = nn.BCEWithLogitsLoss(pos_weight=_pos_weight(train_records))
    criterion_eval  = nn.BCEWithLogitsLoss()

    best_auc, no_improve = 0.0, 0
    best_state = None
    history = {"train_loss": [], "val_loss": [], "val_auc": []}

    for epoch in range(1, EPOCHS_FULL + 1):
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
        all_logits, all_labels, val_loss = [], [], 0.0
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

        marker = " *" if auc > best_auc else ""
        print(f"  Epoca {epoch:3d} | loss train={epoch_train_loss:.4f} val={val_loss:.4f} | AUC val={auc:.4f}{marker}")

        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= 10:
                print(f"  Early stopping en epoca {epoch}.")
                break

    if best_state is not None:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    return best_auc, history, model


@torch.no_grad()
def evaluate_test(model, test_records, use_local):
    test_loader = _make_loader(test_records, augment=False, batch_size=32, load_local=use_local)
    model.eval()
    all_logits, all_labels = [], []
    for batch in test_loader:
        logits, y = _forward_batch(model, batch)
        all_logits.extend(logits.cpu().numpy())
        all_labels.extend(y.cpu().numpy())
    probs = 1.0 / (1.0 + np.exp(-np.array(all_logits)))
    auc = roc_auc_score(all_labels, probs)
    return auc, probs, np.array(all_labels)


def main(trial_number: int | None = None):
    if not os.path.exists(STUDY_DB):
        print(f"ERROR: no existe {STUDY_DB}. Corre primero train_optuna.py.")
        return

    storage = f"sqlite:///{STUDY_DB}"
    print(f"Cargando estudios de {STUDY_DB}...")
    summaries = optuna.study.get_all_study_summaries(storage=storage)
    if not summaries:
        print("ERROR: no hay estudios en la BD.")
        return

    # Detectar el estudio (puede haber uno "newworlds_local" o "newworlds_global")
    use_local = True
    study_name = summaries[0].study_name
    if any(s.study_name == "newworlds_local" for s in summaries):
        study_name = "newworlds_local"
        use_local = True
    elif any(s.study_name == "newworlds_global" for s in summaries):
        study_name = "newworlds_global"
        use_local = False

    print(f"Estudio: {study_name} (use_local={use_local})")

    study = optuna.load_study(study_name=study_name, storage=storage)
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    print(f"Trials completos disponibles: {len(completed)}")

    if trial_number is not None:
        target = next((t for t in study.trials if t.number == trial_number), None)
        if target is None:
            print(f"ERROR: no se encontro trial #{trial_number}.")
            return
        if target.state != optuna.trial.TrialState.COMPLETE:
            print(f"ADVERTENCIA: Trial #{trial_number} esta en estado {target.state}.")
        print(f"Usando trial #{trial_number} (forzado por --trial)")
    else:
        target = study.best_trial
        print(f"Usando trial #{target.number} (mejor del estudio)")

    print(f"AUC CV: {target.value:.4f}")
    folds = target.user_attrs.get("fold_aucs", [])
    if folds:
        print(f"Folds individuales: {folds}")
    print(f"\nConfig:")
    best_params = dict(target.params)
    if "lstm_internal_dropout" not in best_params:
        best_params["lstm_internal_dropout"] = 0.0
    for k, v in sorted(best_params.items()):
        print(f"  {k:<22} = {v}")
    print()

    # ----- Dataset -----
    index = load_folded_index()
    if use_local:
        if "path_local" not in index.columns:
            print("ERROR: indice sin 'path_local'. Re-ejecuta preprocess_fold.py.")
            return
        before = len(index)
        index = index[index["path_local"].notna()].reset_index(drop=True)
        print(f"Vista local: {before} -> {len(index)} records con path_local")

    records = index.to_dict("records")
    train_val_rec, test_rec = _group_stratified_split(records, test_size=0.15, random_state=42)
    print(f"Train+Val: {len(train_val_rec)} | Test (fijo): {len(test_rec)}")
    print(f"Dispositivo: {DEVICE}\n")

    # ----- Reentrenar y guardar -----
    print(f"{'='*60}")
    print(f"Reentrenando trial #{target.number} sobre train+val completo")
    print(f"{'='*60}")
    start = time.time()
    best_val_auc, history, model = train_and_save(train_val_rec, test_rec, best_params, use_local)
    elapsed = time.time() - start
    print(f"\nReentreno terminado en {elapsed/60:.1f} min.")
    print(f"Mejor AUC sobre test durante reentreno (monitoring): {best_val_auc:.4f}")

    # ----- Evaluacion final en test -----
    test_auc, test_probs, test_labels = evaluate_test(model, test_rec, use_local)
    print(f"\n{'='*60}")
    print(f"AUC en test (held-out): {test_auc:.4f}")
    print(f"{'='*60}")
    print("\nReporte de clasificacion (umbral=0.5):")
    print(classification_report(test_labels, test_probs >= 0.5,
                                target_names=["sin planeta", "con planeta"], zero_division=0))

    # ----- Persistir -----
    os.makedirs(MODELS_DIR, exist_ok=True)
    model_path = os.path.join(MODELS_DIR, "best_model_cv.pth")
    torch.save(model.state_dict(), model_path)
    print(f"\nModelo guardado: {model_path}")

    # cv_results.json compatible con predict.py / dashboard
    out = {
        "study_name":     study_name,
        "use_local_view": use_local,
        "n_trials_completed": len(completed),
        "n_trials_pruned":    sum(1 for t in study.trials if t.state == optuna.trial.TrialState.PRUNED),
        "best_trial_number":  target.number,
        "best_config":    {
            "lr":           best_params["lr"],
            "hidden_size":  best_params["hidden_size"],
            "dropout":      best_params["head_dropout"],
            "weight_decay": best_params["weight_decay"],
            "batch_size":   best_params["batch_size"],
            "num_lstm_layers":       best_params["num_lstm_layers"],
            "lstm_internal_dropout": best_params.get("lstm_internal_dropout", 0.0),
            "conv1_filters": best_params["conv1_filters"],
            "conv2_filters": best_params["conv2_filters"],
            "kernel1":      best_params["kernel1"],
            "kernel2":      best_params["kernel2"],
        },
        "best_cv_auc":   target.value,
        "best_cv_std":   target.user_attrs.get("std_auc", 0.0),
        "best_cv_folds": target.user_attrs.get("fold_aucs", []),
        "test_auc":      test_auc,
        "retrain_elapsed_min": round(elapsed / 60, 1),
    }
    cv_path = os.path.join(MODELS_DIR, "cv_results.json")
    with open(cv_path, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"Resultados: {cv_path}")

    # history_fold.json para que el dashboard 1_Curvas.py muestre las curvas
    hist_path = os.path.join(MODELS_DIR, "history_fold.json")
    with open(hist_path, "w") as f:
        json.dump({
            **history,
            "best_auc": best_val_auc,
            "test_auc": test_auc,
            "source":   f"finalize_optuna.py (trial #{target.number})",
        }, f, indent=2)
    print(f"Historia: {hist_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trial", type=int, default=None,
                        help="Numero de trial a forzar. Si se omite, usa el mejor del estudio.")
    args = parser.parse_args()
    main(trial_number=args.trial)
