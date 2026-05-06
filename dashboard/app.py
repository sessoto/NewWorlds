"""
NewWorlds — Dashboard (vista general).
Muestra el estado del dataset y de los modelos entrenados, y dirige al
usuario a las páginas de análisis (sidebar).
"""

import os
import sys
import json

import streamlit as st
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
MODELS_DIR = os.path.join(ROOT, "models")
sys.path.insert(0, SRC)

st.set_page_config(
    page_title="NewWorlds — Dashboard",
    layout="wide",
)

st.title("NewWorlds — Dashboard del modelo")
st.caption(
    "Visualización del entrenamiento y desempeño del clasificador de tránsitos planetarios."
)

# ---------------------------------------------------------------------------
# Estado del pipeline
# ---------------------------------------------------------------------------
from preprocess import load_processed_index
from preprocess_fold import load_folded_index

processed = load_processed_index()
folded = load_folded_index()

raw_model_path = os.path.join(MODELS_DIR, "best_model.pth")
fold_model_path = os.path.join(MODELS_DIR, "best_model_fold.pth")
raw_hist_path = os.path.join(MODELS_DIR, "history.json")
fold_hist_path = os.path.join(MODELS_DIR, "history_fold.json")


def fmt_balance(df: pd.DataFrame) -> str:
    if len(df) == 0:
        return "—"
    counts = df["label"].value_counts().to_dict()
    pos = counts.get(1, 0)
    neg = counts.get(0, 0)
    return f"{pos} con planeta · {neg} sin planeta"


cv_model_path = os.path.join(MODELS_DIR, "best_model_cv.pth")
cv_results_path = os.path.join(MODELS_DIR, "cv_results.json")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.subheader("Dataset")
    st.metric("Curvas procesadas (raw)", len(processed))
    st.caption(fmt_balance(processed))
    st.metric("Curvas plegadas (fold)", len(folded))
    st.caption(fmt_balance(folded))

with col2:
    st.subheader("Approach A — raw")
    if os.path.exists(raw_model_path):
        st.success("Modelo entrenado")
    else:
        st.warning("Falta entrenar (`python src/train.py`)")
    if os.path.exists(raw_hist_path):
        with open(raw_hist_path) as f:
            h = json.load(f)
        st.metric("Mejor AUC val", f"{h.get('best_auc', float('nan')):.4f}")
        st.metric("AUC test", f"{h.get('test_auc', float('nan')):.4f}")
        st.caption(f"{len(h.get('train_loss', []))} épocas")
    else:
        st.caption("Sin history.json")

with col3:
    st.subheader("Approach B — folded")
    if os.path.exists(fold_model_path):
        st.success("Modelo entrenado")
    else:
        st.warning("Falta entrenar (`python src/train_fold.py`)")
    if os.path.exists(fold_hist_path):
        with open(fold_hist_path) as f:
            h = json.load(f)
        st.metric("Mejor AUC val", f"{h.get('best_auc', float('nan')):.4f}")
        st.metric("AUC test", f"{h.get('test_auc', float('nan')):.4f}")
        st.caption(f"{len(h.get('train_loss', []))} épocas")
    else:
        st.caption("Sin history_fold.json")

with col4:
    st.subheader("Approach B — CV")
    if os.path.exists(cv_model_path):
        st.success("Modelo entrenado")
    else:
        st.warning("Falta entrenar (`python src/train_cv.py`)")
    if os.path.exists(cv_results_path):
        with open(cv_results_path) as f:
            cv = json.load(f)
        st.metric("Mejor AUC CV", f"{cv.get('best_cv_auc', float('nan')):.4f}")
        st.metric("AUC test", f"{cv.get('test_auc', float('nan')):.4f}")
        cfg = cv.get("best_config", {})
        st.caption(
            f"{cv.get('n_iter')} configs x {cv.get('n_folds')} folds | "
            f"lr={cfg.get('lr')} hidden={cfg.get('hidden_size')} dropout={cfg.get('dropout')}"
        )
    else:
        st.caption("Sin cv_results.json")

st.markdown("---")

# ---------------------------------------------------------------------------
# Navegación
# ---------------------------------------------------------------------------
st.markdown(
    """
### Navegación

Usa el sidebar a la izquierda para abrir las páginas:

- **Curvas** — loss y AUC por época (history del entrenamiento).
- **Evaluación** — confusion matrix, ROC, PR sobre el test set; con slider de umbral.
- **Inspección** — explora curva por curva: filtra por VP/VN/FP/FN y mira la señal junto con la predicción.

### Si te falta alguna sección

Ejecuta el pipeline desde la raíz del repo:

```
python src/download.py        # catálogos NEA + Gaia
python src/preprocess.py      # FITS → CSVs normalizados (data/processed/)
python src/preprocess_fold.py # phase-fold → data/folded/
python src/train.py           # Approach A (raw 4000-pt BiLSTM)
python src/train_fold.py      # Approach B (folded Conv1D+BiLSTM, usado por predict.py)
```
"""
)
