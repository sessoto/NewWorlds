# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Comandos

**Setup:** `pip install -r requirements.txt` (Python 3.11+)

El repositorio tiene **dos pipelines de entrenamiento paralelos** que comparten `download.py` y `preprocess.py` pero divergen a partir de ahí. Solo el pipeline B (curvas plegadas) es usado en inferencia.

**Pipeline A — curvas crudas** (BiLSTM sobre 4000 puntos resampleados):
```
python src/download.py        # genera data/raw/labels_positive.csv y labels_negative.csv
python src/preprocess.py      # descarga FITS, normaliza → data/processed/KIC_*_label{0,1}.csv
python src/train.py           # entrena TransitClassifier → models/best_model.pth + history.json
```

**Pipeline B — curvas plegadas** (Conv1D+BiLSTM sobre 200 bins de fase, usado por `predict.py`):
```
python src/download.py        # (misma salida; omitir si los CSVs ya están en disco)
python src/preprocess.py      # (misma salida; data/processed/ es entrada obligatoria del paso siguiente)
python src/preprocess_fold.py # phase-fold → data/folded/KIC_*_label{0,1}.csv
python src/train_fold.py      # entrena FoldedTransitClassifier → models/best_model_fold.pth + history_fold.json
python src/predict.py         # inferencia → results/predictions.png
```

**Pipeline B — búsqueda de hiperparámetros con k-fold CV** (opcional, produce `best_model_cv.pth`):
```
python src/train_cv.py                        # 20 configs × 5 folds (por defecto)
python src/train_cv.py --n_iter 30 --n_folds 5
```
Separa un test set fijo (15%) antes de cualquier CV, prueba configuraciones aleatorias del espacio `{lr, hidden_size, dropout, weight_decay}`, reentrena la mejor sobre train+val completo. Guarda `models/best_model_cv.pth`, `models/cv_results.json` y `models/cv_search.png`.

`dataset.py` y `dataset_fold.py` son módulos de librería (sin `__main__`) — son importados por los scripts de entrenamiento.

**CLI de inferencia** — soporta Kepler y TESS:
```
python src/predict.py                               # demo: 6 estrellas predefinidas
python src/predict.py --kic 757450                  # uno o más KIC IDs
python src/predict.py --tic 150428135 260647166     # uno o más TIC IDs
```

**Dashboard interactivo:**
```
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py    # http://localhost:8501
```

No hay test runner ni linter configurados.

## Arquitectura

**Objetivo:** Clasificación binaria de curvas de luz estelares — tránsito (candidato a exoplaneta) vs. sin tránsito. Entrenado sobre Kepler, usado sobre Kepler+TESS en inferencia.

### Construcción del catálogo (`download.py`)

Consulta Vizier para el catálogo Berger+2020 Gaia–Kepler (`J/AJ/159/280/table2`, ~186k estrellas), filtra por parámetros solares (Teff 5300–6300 K, logg 4.0–4.5), y hace join con la tabla `cumulative` del NASA Exoplanet Archive. Salidas:
- `data/raw/labels_positive.csv` — 100 estrellas más cercanas (por distancia Gaia) con `koi_disposition='CONFIRMED'`. Lleva `koi_period` y `koi_time0bk`, que **`preprocess_fold.py` usa para plegar positivos en la efemeris conocida**.
- `data/raw/labels_negative.csv` — 100 estrellas tipo solar más cercanas que no aparecen en ninguna lista KOI (cualquier disposición).

Estos dos CSVs están trackeados en git. El script es idempotente: si los archivos ya existen en disco, los carga directamente sin hacer peticiones de red.

### Pipeline A — curvas crudas

- **`preprocess.py`** descarga curvas de cadencia larga vía `lightkurve`, une todos los trimestres, aplica `lc.flatten(window_length=401)` para remover variabilidad estelar, normaliza por la mediana y aplica clipping 5σ. Escribe CSVs `(time, flux)` en `data/processed/`.
- **`dataset.py`** resamplea cada curva a `SEQ_LEN=4000` por interpolación lineal. Augmentation en entrenamiento: ruido gaussiano (σ = 0.3% del std del flujo), escala de flujo global (±3%), dropout de 5% de puntos → media global de la curva, inversión temporal, shift circular ±400 puntos.
- **`model.py::TransitClassifier`** — BiLSTM de una capa (`hidden_size=32`, bidireccional) → concatena hidden fwd+bwd (64 dims) → `Linear(64,32)+ReLU+Dropout(0.3)+Linear(32,1)`. ~3.8k parámetros. Input `(batch, 4000, 1)`.
- **`train.py`** — Adam (lr=1e-4, weight_decay=1e-4), `BCEWithLogitsLoss(pos_weight=n_neg/n_pos)` en entrenamiento / sin pos_weight en eval, `ReduceLROnPlateau(patience=5, factor=0.5)`, `clip_grad_norm_=1.0`, early stopping (patience=10) sobre AUC-ROC de validación. Split estratificado 70/15/15 con `random_state=42`. Guarda `models/best_model.pth` y `models/history.json`.

### Pipeline B — curvas plegadas (usado por `predict.py`)

- **`preprocess_fold.py`** toma los CSVs de `data/processed/` y los pliega:
  - **Positivos:** usa `koi_period`/`koi_time0bk` del catálogo (efemeris real del tránsito).
  - **Negativos:** corre BLS (`period` grid 0.5–30 d, paso 0.05 d) y pliega en el período de máxima potencia — genera una señal falsa de referencia.
  - Ambos se normalizan robustamente (`(flux - mediana) / (0.5 * (p84 - p16))`) y se binean a exactamente **200 bins uniformes en fase ∈ [-0.5, 0.5)**. Bins vacíos se rellenan por interpolación lineal. Salida: `data/folded/KIC_*_label{0,1}.csv` con columnas `(phase, flux)`.
- **`dataset_fold.py`** carga estos 200 puntos con augmentation suave: ruido gaussiano σ=0.001 + shift circular ±10% de la longitud. La augmentation pesada del Pipeline A destruiría el alineamiento de bins.
- **`model_fold.py::FoldedTransitClassifier`** — extractor Conv1D → BiLSTM → cabeza lineal. Conv stack: `Conv1d(1,16,k=5)+ReLU+MaxPool` (200→100), `Conv1d(16,32,k=3)+ReLU+MaxPool` (100→50). La secuencia 50×32 entra a un LSTM (`hidden=32`, bidireccional); fwd+bwd concatenados → `Dropout(0.3)+Linear(64,1)`. Input `(batch, 200, 1)`.
- **`train_fold.py`** — idéntico a `train.py` salvo **lr=1e-3** (vs. 1e-4). Guarda `models/best_model_fold.pth` y `models/history_fold.json`.

### Inferencia (`predict.py`)

Replica el preprocesamiento del Pipeline B online para cada estrella: `lk.search_lightcurve(...)` → stitch → flatten(401) → normaliza por mediana → clip 5σ → BLS para período → `fold_to_bins` (reutilizando `preprocess_fold.normalize_robust` y `fold_to_bins`) → aplica `normalize_robust` de nuevo sobre la curva plegada → forward pass por `FoldedTransitClassifier`. Umbral de decisión = 0.5; anota "confianza alta/baja" si `|p-0.5| > 0.25`. Guarda grid de curvas plegadas en `results/predictions.png`.

### Dashboard (`dashboard/`)

Streamlit (`streamlit` + `plotly`) con cuatro páginas. El `app.py` muestra cuatro columnas: Dataset, Approach A (raw), Approach B (folded) y Approach B-CV.
- **`app.py`** — estado del dataset y métricas de los tres modelos entrenados (lee `history.json`, `history_fold.json` y `cv_results.json`).
- **`pages/1_Curvas.py`** — loss y AUC-ROC por época.
- **`pages/2_Evaluacion.py`** — confusion matrix, ROC, PR, distribución de probabilidades con slider de umbral. Reconstruye el split de test exacto vía `build_datasets(random_state=42)`.
- **`pages/3_Inspeccion.py`** — predicción por curva con filtros TP/TN/FP/FN y ordenamiento por probabilidad o ambigüedad; muestra la curva de luz junto a la predicción.

Las páginas degradan gracefully si falta el modelo o el history. El cache de Streamlit (`@st.cache_resource`/`@st.cache_data`) puede quedar stale después de reentrenar — limpiar con `R` o desde Settings → Clear cache.

### Dependencias externas

- `lightkurve` para descarga de FITS y periodograma BLS.
- `astroquery.vizier` para el catálogo Berger+2020 Gaia–Kepler.
- NASA Exoplanet Archive TAP (`https://exoplanetarchive.ipac.caltech.edu/TAP/sync`) para la tabla `cumulative`.
- Todos los downloads son lentos en el primer run; el pipeline es idempotente (saltea archivos que ya existen).

### Directorios de datos

- `data/raw/` — gitignoreado excepto por `labels_positive.csv` / `labels_negative.csv`, que **sí** están commiteados.
- `data/processed/` — gitignoreado completamente; regenerar con `preprocess.py`.
- `data/folded/` — gitignoreado completamente; regenerar con `preprocess_fold.py`.
- `models/` — gitignoreado completamente (`*.pth`, `*.pt`, `*.ckpt`, `*.json`, `*.png`).
- `results/` — gitignoreado; generado por `predict.py`.
