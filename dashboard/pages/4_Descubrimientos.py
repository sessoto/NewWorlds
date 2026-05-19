"""
Top candidatos no confirmados — estrellas donde el modelo detecta
un posible tránsito pero no tienen planeta confirmado en el NEA.
Muestra curva plegada interactiva + todos los datos disponibles.
"""

import os
import sys
import json

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import requests
from io import StringIO

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC  = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)

RESULTS_FILE = os.path.join(ROOT, "results", "new_stars", "new_stars_results.json")
RAW_DIR      = os.path.join(ROOT, "data", "raw")
FOLDED_DIR   = os.path.join(ROOT, "data", "folded")
NEA_TAP      = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"

st.set_page_config(page_title="Candidatos — NewWorlds", layout="wide")
st.title("Candidatos no confirmados")
st.caption(
    "Estrellas sin planeta confirmado donde el modelo detecta una señal de tránsito. "
    "Los datos provienen del NASA Exoplanet Archive (NEA) y del catálogo Berger+2020."
)

# ---------------------------------------------------------------------------
# Cargar resultados
# ---------------------------------------------------------------------------
if not os.path.exists(RESULTS_FILE):
    st.error(
        "No hay resultados disponibles. "
        "Ejecuta primero `python src/predict_new_stars.py` desde la terminal."
    )
    st.stop()

with open(RESULTS_FILE) as f:
    results = json.load(f)

discoveries = results.get("discoveries", [])
if not discoveries:
    st.info("El modelo no detectó ningún candidato en las estrellas nuevas.")
    st.stop()

df_disc = pd.DataFrame(discoveries).sort_values("prob", ascending=False).reset_index(drop=True)

# ---------------------------------------------------------------------------
# Sidebar — cuántos mostrar
# ---------------------------------------------------------------------------
n_show = st.sidebar.slider("Top N candidatos", min_value=1,
                            max_value=min(len(df_disc), 30), value=10)
st.sidebar.markdown("---")
st.sidebar.markdown(
    f"**Total candidatos:** {len(df_disc)}  \n"
    f"**Umbral usado:** {results.get('threshold', 0.5)}"
)

top = df_disc.head(n_show).copy()

# ---------------------------------------------------------------------------
# Consulta al NEA (cacheada)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Consultando NASA Exoplanet Archive...")
def fetch_nea_batch(kepids: tuple) -> pd.DataFrame:
    ids = ", ".join(str(k) for k in kepids)
    sql = f"""
        SELECT kepid, kepoi_name, koi_disposition, koi_pdisposition,
               koi_period, koi_time0bk, koi_duration, koi_depth,
               koi_steff, koi_slogg, koi_srad, koi_smet,
               koi_model_snr, koi_score, koi_comment
        FROM cumulative
        WHERE kepid IN ({ids})
    """
    try:
        r = requests.get(NEA_TAP, params={"query": sql.strip(), "format": "csv"}, timeout=30)
        r.raise_for_status()
        return pd.read_csv(StringIO(r.text))
    except Exception as e:
        st.warning(f"No se pudo consultar el NEA: {e}")
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def fetch_berger(kepids: tuple) -> pd.DataFrame:
    neg = os.path.join(RAW_DIR, "labels_negative.csv")
    pos = os.path.join(RAW_DIR, "labels_positive.csv")
    frames = []
    for path in [neg, pos]:
        if os.path.exists(path):
            df = pd.read_csv(path)
            df = df[df["kepid"].astype(int).isin(set(kepids))]
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


nea_df    = fetch_nea_batch(tuple(top["kic_id"].tolist()))
berger_df = fetch_berger(tuple(top["kic_id"].tolist()))

def get_nea_row(kic_id: int) -> dict:
    if nea_df.empty:
        return {}
    rows = nea_df[nea_df["kepid"] == kic_id]
    return rows.iloc[0].to_dict() if len(rows) else {}

def get_berger_row(kic_id: int) -> dict:
    if berger_df.empty:
        return {}
    rows = berger_df[berger_df["kepid"] == kic_id]
    return rows.iloc[0].to_dict() if len(rows) else {}


# ---------------------------------------------------------------------------
# Tabla resumen
# ---------------------------------------------------------------------------
st.markdown("### Ranking de candidatos")

summary_rows = []
for _, row in top.iterrows():
    nea = get_nea_row(int(row["kic_id"]))
    summary_rows.append({
        "Rank":      _ + 1,
        "KIC ID":    int(row["kic_id"]),
        "KOI":       nea.get("kepoi_name", "—"),
        "Prob. modelo": f"{row['prob']:.3f}",
        "Período (d)":  f"{nea['koi_period']:.3f}" if pd.notna(nea.get("koi_period")) else "—",
        "Prof. (ppm)":  f"{nea['koi_depth']:.0f}" if pd.notna(nea.get("koi_depth")) else "—",
        "Disposición NEA": nea.get("koi_disposition", "—"),
    })

st.dataframe(pd.DataFrame(summary_rows), use_container_width=True,
             hide_index=True, height=min(40 + 35 * n_show, 420))

# ---------------------------------------------------------------------------
# Detalle por estrella
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown("### Detalle por estrella")

selected_rank = st.selectbox(
    "Selecciona candidato",
    range(len(top)),
    format_func=lambda i: (
        f"#{i+1}  KIC {int(top.iloc[i]['kic_id'])}  —  prob={top.iloc[i]['prob']:.3f}"
    ),
)

sel = top.iloc[selected_rank]
kic_id = int(sel["kic_id"])
prob   = float(sel["prob"])
nea    = get_nea_row(kic_id)
berg   = get_berger_row(kic_id)

col_plot, col_info = st.columns([3, 2], gap="large")

# --- Curva plegada ---
with col_plot:
    folded_path = os.path.join(FOLDED_DIR, f"KIC_{kic_id}_label0.csv")
    if os.path.exists(folded_path):
        lc = pd.read_csv(folded_path)
        flux = lc["flux"].values.astype(np.float32)
        phase = lc["phase"].values if "phase" in lc.columns else np.linspace(-0.5, 0.5, len(flux), endpoint=False)
        flux = np.nan_to_num(flux, nan=0.0)

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=phase, y=flux,
            mode="lines",
            line=dict(width=1.2, color="#FF5722"),
            name="flujo norm.",
        ))
        fig.add_vline(x=0, line=dict(dash="dash", color="red", width=1),
                      annotation_text="fase 0 (tránsito)")
        fig.update_layout(
            title=f"KIC {kic_id} — curva plegada (prob={prob:.3f})",
            xaxis_title="Fase orbital  [ -0.5 = 0.5 ]",
            yaxis_title="Flujo normalizado",
            height=380,
            margin=dict(t=50, b=40),
        )
        st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "**Fase orbital:** posición del planeta en su órbita, normalizada al período. "
            "Fase 0 = el planeta pasa frente a la estrella (tránsito). "
            "**Flujo normalizado:** luz recibida escalada para que el nivel base sea 0; "
            "un dip en fase 0 indica que algo bloqueó la luz."
        )
    else:
        st.warning(f"No se encontró curva plegada para KIC {kic_id}.")

# --- Información detallada ---
with col_info:
    st.markdown(f"#### KIC {kic_id}")

    # Probabilidad
    bar_color = "#F44336" if prob >= 0.8 else "#FF9800" if prob >= 0.6 else "#4CAF50"
    st.markdown(f"**Probabilidad de tránsito:** "
                f"<span style='color:{bar_color};font-size:1.3em;font-weight:bold'>{prob:.1%}</span>",
                unsafe_allow_html=True)
    st.progress(prob)

    # Bloque NEA
    st.markdown("**NASA Exoplanet Archive (KOI)**")
    nea_fields = {
        "KOI":             nea.get("kepoi_name"),
        "Disposición":     nea.get("koi_disposition"),
        "Período":         f"{nea['koi_period']:.4f} días" if pd.notna(nea.get("koi_period")) else None,
        "Época (T0)":      f"{nea['koi_time0bk']:.4f} días" if pd.notna(nea.get("koi_time0bk")) else None,
        "Duración tránsito": f"{nea['koi_duration']:.2f} h" if pd.notna(nea.get("koi_duration")) else None,
        "Profundidad":     f"{nea['koi_depth']:.1f} ppm" if pd.notna(nea.get("koi_depth")) else None,
        "SNR modelo":      f"{nea['koi_model_snr']:.1f}" if pd.notna(nea.get("koi_model_snr")) else None,
        "Score KOI":       f"{nea['koi_score']:.3f}" if pd.notna(nea.get("koi_score")) else None,
        "Comentario NEA":  nea.get("koi_comment") if nea.get("koi_comment") and str(nea.get("koi_comment")) not in ("nan", "") else None,
    }
    for label, val in nea_fields.items():
        if val:
            st.markdown(f"- **{label}:** {val}")

    # Bloque estelar
    st.markdown("**Parámetros estelares**")
    teff  = nea.get("koi_steff")
    logg  = nea.get("koi_slogg")
    rad   = nea.get("koi_srad")
    dist  = berg.get("sy_dist")
    smet  = nea.get("koi_smet")

    stellar = {
        "Teff":      f"{teff:.0f} K" if pd.notna(teff) else None,
        "logg":      f"{logg:.3f}" if pd.notna(logg) else None,
        "Radio":     f"{rad:.3f} R☉" if pd.notna(rad) else None,
        "Metalicidad": f"{smet:.2f} dex" if pd.notna(smet) else None,
        "Distancia": f"{dist:.1f} pc" if pd.notna(dist) else None,
    }
    for label, val in stellar.items():
        if val:
            st.markdown(f"- **{label}:** {val}")

    # Tamaño estimado del planeta (si hay datos)
    if pd.notna(nea.get("koi_depth")) and pd.notna(nea.get("koi_srad")):
        depth_frac = nea["koi_depth"] / 1e6
        r_planet_rsun = nea["koi_srad"] * (depth_frac ** 0.5)
        r_planet_rearth = r_planet_rsun * 109.2
        r_planet_rjup   = r_planet_rsun * 9.73
        st.markdown("**Radio estimado del objeto transitante**")
        st.markdown(
            f"- {r_planet_rearth:.1f} R⊕ (Tierras) / {r_planet_rjup:.2f} R♃ (Júpiteres)"
        )
        if r_planet_rearth < 1.5:
            size_label = "Roca / super-Tierra"
        elif r_planet_rearth < 4:
            size_label = "Mini-Neptuno"
        elif r_planet_rearth < 10:
            size_label = "Neptuno / sub-Joviano"
        else:
            size_label = "Joviano o binaria"
        st.markdown(f"- Categoria: **{size_label}**")

    # Enlace externo
    st.markdown("---")
    st.markdown(
        f"[Ver en NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/overview/{kic_id})"
    )
    st.markdown(
        f"[Ver en Kepler MAST](https://archive.stsci.edu/kepler/kepler_fov/search.php?action=Search&kic_kepler_id={kic_id})"
    )
