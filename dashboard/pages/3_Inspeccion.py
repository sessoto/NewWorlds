"""
Inspección muestra-a-muestra.
Para cada curva de luz disponible, calcula la predicción del modelo y
permite filtrar por VP/VN/FP/FN, ordenar por probabilidad y visualizar
la curva con su predicción.
"""

import os
import sys
import json

import numpy as np
import pandas as pd
import streamlit as st
import torch
import plotly.graph_objects as go

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "src")
MODELS_DIR = os.path.join(ROOT, "models")
sys.path.insert(0, SRC)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

st.set_page_config(page_title="Inspección — NewWorlds", layout="wide")
st.title("Inspección de muestras")
st.caption(
    "Examina curvas individuales: dónde acierta el modelo, dónde se confunde, "
    "y cómo se ven las señales más ambiguas."
)

variant = st.sidebar.radio("Approach", ["B — folded", "B — CV (mejor config)", "A — raw"])
if variant.startswith("B — CV"):
    variant_key = "B_CV"
elif variant.startswith("B"):
    variant_key = "B"
else:
    variant_key = "A"


def _load_cv_results() -> dict:
    path = os.path.join(MODELS_DIR, "cv_results.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


@st.cache_resource(show_spinner="Cargando modelo…")
def load_setup(variant_key: str):
    if variant_key == "A":
        from model import TransitClassifier
        from preprocess import load_processed_index
        from dataset import resample, SEQ_LEN

        index = load_processed_index()
        path = os.path.join(MODELS_DIR, "best_model.pth")
        if len(index) == 0 or not os.path.exists(path):
            return None, None, "missing"
        model = TransitClassifier().to(DEVICE)
        model.load_state_dict(torch.load(path, map_location=DEVICE))
        model.eval()
        return model, index, ("raw", SEQ_LEN, resample, False)

    elif variant_key == "B":
        from model_fold import FoldedTransitClassifier
        from preprocess_fold import load_folded_index

        index = load_folded_index()
        path = os.path.join(MODELS_DIR, "best_model_fold.pth")
        if len(index) == 0 or not os.path.exists(path):
            return None, None, "missing"
        model = FoldedTransitClassifier().to(DEVICE)
        model.load_state_dict(torch.load(path, map_location=DEVICE))
        model.eval()
        return model, index, ("folded", None, None, False)

    else:  # B_CV
        from model_fold import FoldedTransitClassifier
        from preprocess_fold import load_folded_index

        index = load_folded_index()
        path = os.path.join(MODELS_DIR, "best_model_cv.pth")
        if len(index) == 0 or not os.path.exists(path):
            return None, None, "missing"
        data = _load_cv_results()
        cfg = data.get("best_config", {})
        use_local = bool(data.get("use_local_view", False))
        model = FoldedTransitClassifier(
            hidden_size=cfg.get("hidden_size", 32),
            dropout=cfg.get("dropout", 0.3),
            use_local_view=use_local,
            num_lstm_layers=cfg.get("num_lstm_layers", 1),
            lstm_internal_dropout=cfg.get("lstm_internal_dropout", 0.0),
            conv_channels=(cfg.get("conv1_filters", 16), cfg.get("conv2_filters", 32)),
            conv_kernels=(cfg.get("kernel1", 5), cfg.get("kernel2", 3)),
        ).to(DEVICE)
        model.load_state_dict(torch.load(path, map_location=DEVICE))
        model.eval()
        # Si el modelo usa vista local, filtrar a los records que la tengan
        if use_local and "path_local" in index.columns:
            index = index[index["path_local"].notna()].reset_index(drop=True)
        return model, index, ("folded", None, None, use_local)


setup = load_setup(variant_key)
if setup[2] == "missing":
    st.error("Falta entrenar el modelo o no hay datos disponibles.")
    st.stop()

model, index, mode_info = setup
mode      = mode_info[0]
use_local = mode_info[3] if len(mode_info) > 3 else False


def read_curve(record):
    """Devuelve (eje_x, flux_array_para_grafica, tensor_para_modelo, tensor_local_opt)."""
    df = pd.read_csv(record["path"])
    if mode == "raw":
        _, seq_len, resample, _ = mode_info
        flux_full = df["flux"].values.astype(np.float32)
        flux_resampled = resample(flux_full, seq_len)
        x = torch.tensor(flux_resampled).unsqueeze(0).unsqueeze(-1).to(DEVICE)
        return df["time"].values, flux_full, x, None
    else:
        flux = df["flux"].values.astype(np.float32)
        flux = np.nan_to_num(flux, nan=0.0, posinf=0.0, neginf=0.0)
        x = torch.tensor(flux).unsqueeze(0).unsqueeze(-1).to(DEVICE)

        x_local = None
        if use_local and record.get("path_local") and os.path.exists(record["path_local"]):
            df_local = pd.read_csv(record["path_local"])
            local_flux = df_local["flux"].values.astype(np.float32)
            local_flux = np.nan_to_num(local_flux, nan=0.0, posinf=0.0, neginf=0.0)
            x_local = torch.tensor(local_flux).unsqueeze(0).unsqueeze(-1).to(DEVICE)
        return df["phase"].values, flux, x, x_local


@torch.no_grad()
def predict_one(record):
    _, flux_arr, x, x_local = read_curve(record)
    if mode == "folded":
        from dataset_fold import _transit_width_fraction
        sf = torch.tensor([_transit_width_fraction(flux_arr)], dtype=torch.float32).to(DEVICE)
        if use_local and x_local is not None:
            logit = model(x, sf, x_local=x_local).item()
        else:
            logit = model(x, sf).item()
    else:
        logit = model(x).item()
    return 1.0 / (1.0 + np.exp(-logit))


def _reconstruct_splits(records):
    """Reconstruye qué KIC IDs están en train/val/test usando el mismo
    seed que entrenamiento (random_state=42, StratifiedGroupKFold por kepid)."""
    from dataset_fold import _group_stratified_split
    train_val_rec, test_rec = _group_stratified_split(records, test_size=0.15, random_state=42)
    val_ratio = 0.15 / (1 - 0.15)
    train_rec, val_rec = _group_stratified_split(train_val_rec, test_size=val_ratio, random_state=42)
    train_ids = {r["kic_id"] for r in train_rec}
    val_ids   = {r["kic_id"] for r in val_rec}
    test_ids  = {r["kic_id"] for r in test_rec}
    def _which(kic):
        if kic in test_ids:  return "test"
        if kic in val_ids:   return "val"
        if kic in train_ids: return "train"
        return "unknown"
    return _which


@st.cache_data(show_spinner="Calculando predicción para todas las curvas…")
def predict_all(variant_key: str):
    # variant_key se usa para invalidar el cache cuando cambias de approach
    records = index.to_dict("records")
    which_fn = _reconstruct_splits(records) if mode == "folded" else lambda k: "unknown"
    rows = []
    for r in records:
        prob = predict_one(r)
        rows.append({**r, "prob": prob, "pred": int(prob >= 0.5),
                     "split": which_fn(r["kic_id"])})
    df = pd.DataFrame(rows)
    df["correcto"] = df["pred"] == df["label"]
    df["tipo"] = df.apply(
        lambda r: ("VP" if r["label"] == 1 and r["pred"] == 1 else
                   "VN" if r["label"] == 0 and r["pred"] == 0 else
                   "FP" if r["label"] == 0 and r["pred"] == 1 else "FN"),
        axis=1,
    )
    return df


df_all = predict_all(variant_key)

# ---------------------------------------------------------------------------
# Resumen por tipo
# ---------------------------------------------------------------------------
counts = df_all["tipo"].value_counts().to_dict()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Verdaderos positivos (VP)", counts.get("VP", 0))
c2.metric("Verdaderos negativos (VN)", counts.get("VN", 0))
c3.metric("Falsos positivos (FP)", counts.get("FP", 0))
c4.metric("Falsos negativos (FN)", counts.get("FN", 0))

# ---------------------------------------------------------------------------
# Filtros
# ---------------------------------------------------------------------------
st.markdown("### Filtros")

# Mostrar avisaje sobre splits si están disponibles
if "split" in df_all.columns and (df_all["split"] != "unknown").any():
    split_counts = df_all["split"].value_counts().to_dict()
    st.caption(
        f"Conjuntos: train={split_counts.get('train', 0)}, "
        f"val={split_counts.get('val', 0)}, "
        f"test={split_counts.get('test', 0)}. "
        "El modelo SOLO debe ser evaluado en **test** — train/val fueron usados "
        "durante entrenamiento."
    )

fc1, fc2, fc3, fc4 = st.columns(4)
with fc1:
    tipos = st.multiselect("Tipo de resultado", ["VP", "VN", "FP", "FN"],
                           default=["VP", "VN", "FP", "FN"])
with fc2:
    labels_f = st.multiselect("Label real", [0, 1], default=[0, 1],
                              format_func=lambda v: "con planeta" if v == 1 else "sin planeta")
with fc3:
    splits_avail = ["train", "val", "test"] if "split" in df_all.columns else []
    splits_f = st.multiselect("Conjunto", splits_avail, default=["test"] if splits_avail else [],
                               help="Test = nunca visto. Train/val = vistos en entrenamiento.")
with fc4:
    orden = st.selectbox("Ordenar por", ["prob descendente", "prob ascendente",
                                          "más ambiguas (cerca de 0.5)"])

filtered = df_all[df_all["tipo"].isin(tipos) & df_all["label"].isin(labels_f)].copy()
if splits_f and "split" in df_all.columns:
    filtered = filtered[filtered["split"].isin(splits_f)]
if orden == "prob descendente":
    filtered = filtered.sort_values("prob", ascending=False)
elif orden == "prob ascendente":
    filtered = filtered.sort_values("prob", ascending=True)
else:
    filtered["abs_dist_05"] = (filtered["prob"] - 0.5).abs()
    filtered = filtered.sort_values("abs_dist_05", ascending=True).drop(columns="abs_dist_05")

filtered = filtered.reset_index(drop=True)

st.write(f"**{len(filtered)}** muestras matchean los filtros (de {len(df_all)} totales)")
display_cols = ["kic_id", "label", "prob", "pred", "tipo"]
if "split" in filtered.columns:
    display_cols.append("split")
st.dataframe(
    filtered[display_cols],
    use_container_width=True, height=220, hide_index=True,
)

if len(filtered) == 0:
    st.stop()

# ---------------------------------------------------------------------------
# Selección y plot
# ---------------------------------------------------------------------------
st.markdown("### Visualizar curva individual")

idx_sel = st.selectbox(
    "Selecciona muestra",
    range(len(filtered)),
    format_func=lambda i: (
        f"KIC {filtered.iloc[i]['kic_id']} | label={int(filtered.iloc[i]['label'])} "
        f"| prob={filtered.iloc[i]['prob']:.3f} | {filtered.iloc[i]['tipo']}"
    ),
)
record = filtered.iloc[idx_sel].to_dict()
x_axis, flux, _, _ = read_curve(record)

color = "#2196F3" if record["label"] == 1 else "#9E9E9E"
fig = go.Figure()
fig.add_trace(go.Scatter(x=x_axis, y=flux, mode="lines",
                         line=dict(width=1, color=color), name="flujo"))
if mode == "folded":
    fig.add_vline(x=0, line=dict(dash="dash", color="red", width=1),
                  annotation_text="fase 0")

xlabel = "tiempo (días)" if mode == "raw" else "fase orbital"
veredicto = "CON PLANETA" if record["prob"] >= 0.5 else "SIN PLANETA"
real = "con planeta" if record["label"] == 1 else "sin planeta"
fig.update_layout(
    title=(f"KIC {record['kic_id']} · real: {real} · "
           f"prob: {record['prob']:.3f} → {veredicto}  ({record['tipo']})"),
    xaxis_title=xlabel,
    yaxis_title="flujo normalizado",
    height=420,
)
st.plotly_chart(fig, use_container_width=True)

st.markdown(
    f"""
**Detalle:**
- KIC ID: `{record['kic_id']}`
- Label real: **{real}**
- Probabilidad predicha: **{record['prob']:.4f}**
- Predicción @ umbral 0.5: **{veredicto.lower()}**
- Resultado: **{record['tipo']}** ({"correcto" if record['correcto'] else "incorrecto"})
"""
)

# Si hay error_analysis.json, mostrar metadata NEA para FN/FP del test set
_err_path = os.path.join(ROOT, "results", "error_analysis.json")
if record["tipo"] in ("FP", "FN") and os.path.exists(_err_path):
    with open(_err_path) as f:
        err = json.load(f)
    detail_list = err.get(f"{record['tipo'].lower()}_detail", [])
    match = next((d for d in detail_list if str(d.get("kepid")) == str(record["kic_id"])), None)
    if match is not None:
        st.markdown("**Metadata NEA (cruzada por kepid):**")
        nea_cols = st.columns(4)
        nea_cols[0].metric("koi_period (d)",
                            f"{float(match['koi_period']):.3f}" if match.get("koi_period") and match["koi_period"] != "nan" else "—")
        nea_cols[1].metric("koi_depth (ppm)",
                            f"{float(match['koi_depth']):.0f}" if match.get("koi_depth") and match["koi_depth"] != "nan" else "—")
        nea_cols[2].metric("koi_prad (R⊕)",
                            f"{float(match['koi_prad']):.2f}" if match.get("koi_prad") and match["koi_prad"] != "nan" else "—")
        nea_cols[3].metric("Disposition", match.get("koi_disposition") or "—")
        st.caption(
            f"period_bin: **{match.get('period_bin','?')}**  |  "
            f"depth_bin: **{match.get('depth_bin','?')}**  |  "
            f"radius_bin: **{match.get('radius_bin','?')}**  |  "
            f"snr_bin: **{match.get('snr_bin','?')}**"
        )
        # Link al NEA
        st.markdown(
            f"[Ver en NASA Exoplanet Archive →]"
            f"(https://exoplanetarchive.ipac.caltech.edu/cgi-bin/DisplayOverview/nph-DisplayOverview"
            f"?objname=KIC+{record['kic_id']}&type=KIC)"
        )
