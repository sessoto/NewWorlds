"""
Evaluación sobre el test set.
Carga el modelo entrenado, recompone el split (random_state=42 → mismo test
que durante el entrenamiento) y calcula confusion matrix, ROC, PR, y la
distribución de probabilidades.
"""

import os
import sys
import json

import numpy as np
import pandas as pd
import streamlit as st
import torch
from sklearn.metrics import (
    auc, classification_report, confusion_matrix,
    precision_recall_curve, roc_curve,
)
import plotly.express as px
import plotly.graph_objects as go

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "src")
MODELS_DIR = os.path.join(ROOT, "models")
sys.path.insert(0, SRC)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

st.set_page_config(page_title="Evaluación — NewWorlds", layout="wide")
st.title("Evaluación sobre el test set")
st.caption(
    "Métricas calculadas en el split de test (mismo random_state=42 que durante "
    "el entrenamiento)."
)

variant = st.sidebar.radio(
    "Approach",
    ["B — folded (Conv1D+BiLSTM)", "B — CV (mejor config)", "A — raw (BiLSTM)"],
    help="Approach B CV usa los hiperparametros optimizados por random search.",
)
if variant.startswith("B — CV"):
    variant_key = "B_CV"
elif variant.startswith("B"):
    variant_key = "B"
else:
    variant_key = "A"


def _load_cv_config() -> dict:
    path = os.path.join(MODELS_DIR, "cv_results.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f).get("best_config", {})


@st.cache_resource(show_spinner="Cargando modelo y construyendo test loader…")
def load_setup(variant_key: str):
    if variant_key == "A":
        from model import TransitClassifier
        from dataset import build_datasets, make_loaders
        from preprocess import load_processed_index

        index = load_processed_index()
        if len(index) == 0:
            return None, None, "no_data"
        path = os.path.join(MODELS_DIR, "best_model.pth")
        if not os.path.exists(path):
            return None, None, "no_model"

        train_ds, val_ds, test_ds = build_datasets(index)
        _, _, test_loader = make_loaders(train_ds, val_ds, test_ds, batch_size=16)
        model = TransitClassifier().to(DEVICE)
        model.load_state_dict(torch.load(path, map_location=DEVICE))
        model.eval()
        return model, test_loader, "ok"

    elif variant_key == "B":
        from model_fold import FoldedTransitClassifier
        from dataset_fold import build_datasets, make_loaders
        from preprocess_fold import load_folded_index

        index = load_folded_index()
        if len(index) == 0:
            return None, None, "no_data"
        path = os.path.join(MODELS_DIR, "best_model_fold.pth")
        if not os.path.exists(path):
            return None, None, "no_model"

        train_ds, val_ds, test_ds = build_datasets(index)
        _, _, test_loader = make_loaders(train_ds, val_ds, test_ds, batch_size=16)
        model = FoldedTransitClassifier().to(DEVICE)
        model.load_state_dict(torch.load(path, map_location=DEVICE))
        model.eval()
        return model, test_loader, "ok"

    else:  # B_CV
        from model_fold import FoldedTransitClassifier
        from dataset_fold import build_datasets, make_loaders
        from preprocess_fold import load_folded_index

        index = load_folded_index()
        if len(index) == 0:
            return None, None, "no_data"
        path = os.path.join(MODELS_DIR, "best_model_cv.pth")
        if not os.path.exists(path):
            return None, None, "no_model"

        cfg = _load_cv_config()
        train_ds, val_ds, test_ds = build_datasets(index)
        _, _, test_loader = make_loaders(train_ds, val_ds, test_ds, batch_size=16)
        model = FoldedTransitClassifier(
            hidden_size=cfg.get("hidden_size", 32),
            dropout=cfg.get("dropout", 0.3),
        ).to(DEVICE)
        model.load_state_dict(torch.load(path, map_location=DEVICE))
        model.eval()
        return model, test_loader, "ok"


@st.cache_data(show_spinner="Calculando predicciones sobre el test set…")
def get_predictions(variant_key: str):
    model, test_loader, status = load_setup(variant_key)
    if status != "ok":
        return None, None, status
    all_logits, all_labels = [], []
    with torch.no_grad():
        if variant_key == "A":
            for x, y in test_loader:
                x = x.to(DEVICE)
                logits = model(x).cpu().numpy()
                all_logits.extend(np.atleast_1d(logits).tolist())
                all_labels.extend(y.numpy().tolist())
        else:
            for x, y, sf in test_loader:
                x, sf = x.to(DEVICE), sf.to(DEVICE)
                logits = model(x, sf).cpu().numpy()
                all_logits.extend(np.atleast_1d(logits).tolist())
                all_labels.extend(y.numpy().tolist())
    probs = 1.0 / (1.0 + np.exp(-np.array(all_logits, dtype=np.float64)))
    return probs, np.array(all_labels), "ok"


probs, labels, status = get_predictions(variant_key)

if status == "no_data":
    st.error("No hay datos para este approach. Ejecuta los scripts de preprocesamiento.")
    st.stop()
if status == "no_model":
    st.error(
        f"Modelo no encontrado. Entrena {'best_model.pth' if variant_key=='A' else 'best_model_fold.pth'} primero."
    )
    st.stop()

# ---------------------------------------------------------------------------
# Métricas globales
# ---------------------------------------------------------------------------
threshold = st.slider("Umbral de decisión", 0.0, 1.0, 0.5, 0.01)
preds = (probs >= threshold).astype(int)

fpr, tpr, _ = roc_curve(labels, probs)
roc_auc_val = auc(fpr, tpr)
prec, rec, _ = precision_recall_curve(labels, probs)
pr_auc = auc(rec, prec)
acc = float((preds == labels).mean())

c1, c2, c3, c4 = st.columns(4)
c1.metric("AUC-ROC", f"{roc_auc_val:.4f}")
c2.metric("AUC-PR", f"{pr_auc:.4f}")
c3.metric("Accuracy @ umbral", f"{acc:.4f}")
c4.metric("N test", len(labels))

# ---------------------------------------------------------------------------
# Matriz de confusión + ROC
# ---------------------------------------------------------------------------
left, right = st.columns(2)

with left:
    st.subheader("Matriz de confusión")
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    fig_cm = px.imshow(
        cm,
        x=["pred: sin planeta", "pred: con planeta"],
        y=["real: sin planeta", "real: con planeta"],
        text_auto=True,
        color_continuous_scale="Blues",
        aspect="auto",
    )
    fig_cm.update_layout(height=400, coloraxis_showscale=False)
    st.plotly_chart(fig_cm, use_container_width=True)

with right:
    st.subheader("Curva ROC")
    fig_roc = go.Figure()
    fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines",
                                 name=f"AUC={roc_auc_val:.3f}",
                                 line=dict(color="#1f77b4", width=2)))
    fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                                 name="Random", line=dict(dash="dash", color="gray")))
    fig_roc.update_layout(xaxis_title="FPR", yaxis_title="TPR", height=400,
                          legend=dict(x=0.6, y=0.1))
    st.plotly_chart(fig_roc, use_container_width=True)

# ---------------------------------------------------------------------------
# PR + distribución de probas
# ---------------------------------------------------------------------------
left, right = st.columns(2)

with left:
    st.subheader("Curva precision–recall")
    fig_pr = go.Figure()
    fig_pr.add_trace(go.Scatter(x=rec, y=prec, mode="lines",
                                name=f"AUC={pr_auc:.3f}",
                                line=dict(color="#2ca02c", width=2)))
    base = float(labels.mean())
    fig_pr.add_hline(y=base, line=dict(dash="dash", color="gray"),
                     annotation_text=f"baseline={base:.2f}")
    fig_pr.update_layout(xaxis_title="Recall", yaxis_title="Precisión", height=400)
    st.plotly_chart(fig_pr, use_container_width=True)

with right:
    st.subheader("Distribución de probabilidades")
    df_probs = pd.DataFrame({
        "prob": probs,
        "clase": ["con planeta" if y == 1 else "sin planeta" for y in labels],
    })
    fig_hist = px.histogram(df_probs, x="prob", color="clase", barmode="overlay",
                            nbins=25, opacity=0.7)
    fig_hist.add_vline(x=threshold, line=dict(dash="dash", color="red"),
                       annotation_text=f"umbral={threshold:.2f}")
    fig_hist.update_layout(height=400, xaxis_title="Probabilidad predicha",
                           yaxis_title="N muestras")
    st.plotly_chart(fig_hist, use_container_width=True)

# ---------------------------------------------------------------------------
# Reporte sklearn
# ---------------------------------------------------------------------------
st.subheader("Reporte de clasificación")
report = classification_report(
    labels, preds,
    target_names=["sin planeta", "con planeta"],
    zero_division=0, output_dict=True,
)
df_report = pd.DataFrame(report).T
st.dataframe(df_report.style.format("{:.4f}"), use_container_width=True)
