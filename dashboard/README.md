# NewWorlds — Dashboard

Dashboard interactivo en Streamlit para visualizar el entrenamiento y desempeño
del clasificador de tránsitos.

## Instalación

Desde la raíz del repo (asumiendo que ya instalaste `requirements.txt` principal
con `torch`, `lightkurve`, `scikit-learn`, etc.):

```
pip install -r dashboard/requirements.txt
```

## Ejecutar

```
streamlit run dashboard/app.py
```

Streamlit abre por default en `http://localhost:8501`.

## Páginas

- **Vista general (`app.py`)** — estado del dataset, métricas resumen de los
  modelos entrenados (mejor AUC val, AUC test, épocas).
- **Curvas (`pages/1_Curvas.py`)** — loss y AUC por época, con marcador en la
  mejor época y línea de objetivo 0.90. Lee `models/history.json` (Approach A)
  y `models/history_fold.json` (Approach B).
- **Evaluación (`pages/2_Evaluacion.py`)** — recompone el split de test
  (random_state=42 → es exactamente el mismo test set que vio `train.py`),
  carga el modelo y calcula matriz de confusión, ROC, PR, distribución de
  probabilidades y reporte sklearn. Slider para mover el umbral de decisión.
- **Inspección (`pages/3_Inspeccion.py`)** — predicción para cada curva, con
  filtros VP/VN/FP/FN y orden por probabilidad o por ambigüedad (más cercanas
  a 0.5). Selecciona una muestra y mira la curva de luz junto con la predicción.

Cada página tiene un radio-button en el sidebar para cambiar entre **Approach A**
(raw, BiLSTM) y **Approach B** (folded, Conv1D+BiLSTM, el que usa `predict.py`).

## Requisitos previos

Para que el dashboard tenga datos completos:

```
python src/download.py        # catálogos
python src/preprocess.py      # data/processed/
python src/preprocess_fold.py # data/folded/
python src/train.py           # genera best_model.pth + history.json
python src/train_fold.py      # genera best_model_fold.pth + history_fold.json
```

Las páginas degradan grácil­mente: si falta el modelo o el history para un
approach, te avisan en pantalla en vez de crashear. El dashboard funciona aunque
sólo hayas entrenado uno de los dos approaches.

## Notas

- Las páginas de Evaluación e Inspección cachean el modelo y las predicciones
  con `@st.cache_resource` / `@st.cache_data`. Si retrenas el modelo y las
  métricas no se actualizan, refresca con `R` o limpia el cache desde el menú
  de Streamlit (`Settings → Clear cache`).
- El dashboard reusa exactamente las funciones `build_datasets` y `make_loaders`
  de `src/dataset*.py`, así que el split que ves es el mismo que se usó para
  entrenar.
