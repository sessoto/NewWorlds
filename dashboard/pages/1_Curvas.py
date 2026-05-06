"""
Curvas de entrenamiento: loss y AUC por época.
Lee models/history.json y models/history_fold.json (creados por train.py /
train_fold.py).
"""

import os
import json

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS_DIR = os.path.join(ROOT, "models")

st.set_page_config(page_title="Curvas — NewWorlds", layout="wide")
st.title("Curvas de entrenamiento")
st.caption("Loss y AUC-ROC por época, leídos del history persistido.")


VARIANTS = {
    "Approach B — folded (Conv1D+BiLSTM)": ("history", os.path.join(MODELS_DIR, "history_fold.json")),
    "Approach A — raw (BiLSTM)": ("history", os.path.join(MODELS_DIR, "history.json")),
    "Approach B — CV (random search)": ("cv", os.path.join(MODELS_DIR, "cv_results.json")),
}

selected = st.selectbox("Variant a inspeccionar", list(VARIANTS.keys()))
mode, hist_path = VARIANTS[selected]

if not os.path.exists(hist_path):
    st.warning(
        f"No se encontró `{os.path.relpath(hist_path, ROOT)}`. "
        "Ejecuta el script de entrenamiento correspondiente para generarlo."
    )
    st.stop()

with open(hist_path) as f:
    hist = json.load(f)

# ---------------------------------------------------------------------------
# Modo CV — muestra resultados del random search
# ---------------------------------------------------------------------------
if mode == "cv":
    import plotly.express as px

    best_cfg = hist.get("best_config", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mejor AUC CV", f"{hist.get('best_cv_auc', float('nan')):.4f}")
    c2.metric("Std AUC (mejor config)", f"{hist.get('best_cv_std', float('nan')):.4f}")
    c3.metric("AUC test", f"{hist.get('test_auc', float('nan')):.4f}")
    c4.metric("Configs probadas", hist.get("n_iter", "—"))

    st.markdown(f"**Mejor configuracion:** `lr={best_cfg.get('lr')}` | "
                f"`hidden_size={best_cfg.get('hidden_size')}` | "
                f"`dropout={best_cfg.get('dropout')}` | "
                f"`weight_decay={best_cfg.get('weight_decay')}`")

    results = hist.get("all_results", [])
    results_sorted = sorted(results, key=lambda x: x["mean_auc"], reverse=True)
    config_labels = [
        f"lr={r['config']['lr']} h={r['config']['hidden_size']} "
        f"do={r['config']['dropout']} wd={r['config']['weight_decay']}"
        for r in results_sorted
    ]
    mean_aucs = [r["mean_auc"] for r in results_sorted]
    std_aucs = [r["std_auc"] for r in results_sorted]

    fig_bar = go.Figure()
    fig_bar.add_trace(go.Bar(
        x=config_labels, y=mean_aucs,
        error_y=dict(type="data", array=std_aucs, visible=True),
        marker_color=["#1f77b4" if i == 0 else "#90CAF9" for i in range(len(results_sorted))],
    ))
    fig_bar.add_hline(y=0.5, line=dict(dash="dot", color="lightgray"), annotation_text="azar")
    fig_bar.update_layout(
        title="AUC promedio por configuracion (k-fold CV) — ordenado descendente",
        xaxis_title="Configuracion",
        yaxis_title="AUC CV (promedio +/- std)",
        yaxis_range=[0, 1.05],
        height=480,
        xaxis_tickangle=-35,
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    best_result = results_sorted[0]
    fold_aucs = best_result["fold_aucs"]
    fig_folds = go.Figure()
    fig_folds.add_trace(go.Bar(
        x=[f"Fold {i+1}" for i in range(len(fold_aucs))],
        y=fold_aucs,
        marker_color="#1f77b4",
    ))
    fig_folds.add_hline(y=best_result["mean_auc"], line=dict(dash="dash", color="orange"),
                        annotation_text=f"promedio={best_result['mean_auc']:.4f}")
    fig_folds.update_layout(
        title="AUC por fold — mejor configuracion",
        yaxis_range=[0, 1.05],
        height=360,
    )
    st.plotly_chart(fig_folds, use_container_width=True)

    with st.expander("Tabla completa de resultados"):
        rows = [{"config": str(r["config"]), "mean_auc": r["mean_auc"],
                 "std_auc": r["std_auc"], "fold_aucs": str(r["fold_aucs"])}
                for r in results_sorted]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.stop()

# ---------------------------------------------------------------------------
# Modo history — curvas de entrenamiento (Approach A y B)
# ---------------------------------------------------------------------------
train_loss = hist.get("train_loss", [])
val_loss = hist.get("val_loss", [])
val_auc = hist.get("val_auc", [])

if not val_auc:
    st.error("El history no tiene AUC de validación.")
    st.stop()

epochs = list(range(1, len(train_loss) + 1))
best_auc = max(val_auc)
best_epoch = val_auc.index(best_auc) + 1

c1, c2, c3, c4 = st.columns(4)
c1.metric("Mejor AUC val", f"{best_auc:.4f}")
c2.metric("Mejor época", best_epoch)
c3.metric("Épocas totales", len(epochs))
c4.metric("AUC test (final)", f"{hist.get('test_auc', float('nan')):.4f}"
         if "test_auc" in hist else "—")

fig_loss = go.Figure()
fig_loss.add_trace(go.Scatter(x=epochs, y=train_loss, name="Train",
                              mode="lines+markers", line=dict(color="#1f77b4")))
fig_loss.add_trace(go.Scatter(x=epochs, y=val_loss, name="Validación",
                              mode="lines+markers", line=dict(color="#ff7f0e")))
fig_loss.add_vline(x=best_epoch, line=dict(dash="dot", color="gray"),
                   annotation_text=f"mejor AUC (ep. {best_epoch})")
fig_loss.update_layout(
    title="BCE Loss por época",
    xaxis_title="Época",
    yaxis_title="Loss",
    height=420,
    legend=dict(orientation="h", y=1.1),
)
st.plotly_chart(fig_loss, use_container_width=True)

fig_auc = go.Figure()
fig_auc.add_trace(go.Scatter(x=epochs, y=val_auc, name="AUC validación",
                             mode="lines+markers", line=dict(color="#2ca02c")))
fig_auc.add_hline(y=0.9, line=dict(dash="dash", color="red"),
                  annotation_text="objetivo 0.90")
fig_auc.add_hline(y=0.5, line=dict(dash="dot", color="lightgray"),
                  annotation_text="random")
fig_auc.add_vline(x=best_epoch, line=dict(dash="dot", color="gray"))
fig_auc.update_layout(
    title="AUC-ROC en validación",
    xaxis_title="Época",
    yaxis_title="AUC",
    yaxis_range=[0.4, 1.02],
    height=420,
    legend=dict(orientation="h", y=1.1),
)
st.plotly_chart(fig_auc, use_container_width=True)

with st.expander("Tabla del history"):
    df = pd.DataFrame({
        "época": epochs,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "val_auc": val_auc,
    })
    st.dataframe(df, use_container_width=True, hide_index=True)
