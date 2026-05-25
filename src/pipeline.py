"""
Pipeline unificado de descarga y limpieza de curvas de luz.

Función única usada tanto en training (preprocess.py) como en inferencia
(predict.py) — evita la divergencia silenciosa entre los dos pipelines.

Pasos:
  1. lk.search_lightcurve(star_id, mission, exptime="long"); fallback sin exptime.
  2. download_all(quality_bitmask="default") + stitch.
  3. remove_nans + len >= 200 check.
  4. flatten(window_length=401) para remover variabilidad estelar lenta.
  5. normalizar por mediana.
  6. clipping asimétrico (-20σ a +5σ) — preserva la profundidad del tránsito.
"""

import warnings
import numpy as np
import lightkurve as lk

warnings.filterwarnings("ignore")


def _safe_stitch(lc_collection):
    """Une los sectores/trimestres en una sola curva.

    Algunas curvas TESS traen la columna 'quality' con dtype incompatible entre
    sectores (ej. str32 vs int32), lo que rompe el vstack interno de .stitch().
    No usamos 'quality' después de descargar (el quality_bitmask ya filtró), así
    que la coercionamos a int32 consistente y dejamos que .stitch() haga la unión
    — preserva el manejo correcto de formatos/escalas de tiempo entre sectores.
    """
    try:
        return lc_collection.stitch()
    except Exception:
        for one in lc_collection:
            if "quality" in one.colnames:
                try:
                    one["quality"] = np.asarray(one["quality"], dtype=np.int32)
                except (ValueError, TypeError):
                    one["quality"] = np.zeros(len(one), dtype=np.int32)
        return lc_collection.stitch()


def download_and_clean(star_id: str, mission: str = "Kepler",
                       min_points: int = 200,
                       flatten_window: int = 401,
                       sigma_upper: float = 5.0,
                       sigma_lower: float = 20.0,
                       verbose: bool = False) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Descarga y limpia la curva de luz para una estrella.

    Args:
        star_id: identificador completo (ej: "KIC 757450", "TIC 150428135").
        mission: "Kepler" o "TESS".
        min_points: mínimo de puntos válidos para retornar resultado.
        flatten_window: ventana del detrending. 401 ≈ 8 días en cadencia larga Kepler.
        sigma_upper: corte superior (descarta cosmic rays y outliers brillantes).
        sigma_lower: corte inferior (laxo — preserva la profundidad del tránsito).
        verbose: si True, imprime mensajes de error/diagnóstico.

    Returns:
        (time, flux) como np.float64 arrays, o None si falló.
    """
    try:
        results = lk.search_lightcurve(star_id, mission=mission, exptime="long")
        if len(results) == 0:
            # Fallback sin filtrar cadencia (algunas TESS short-cadence)
            results = lk.search_lightcurve(star_id, mission=mission)
        if len(results) == 0:
            if verbose:
                print(f"    Sin resultados para {star_id} ({mission})")
            return None

        lc_collection = results.download_all(quality_bitmask="default")
        if lc_collection is None or len(lc_collection) == 0:
            return None

        lc = _safe_stitch(lc_collection) if hasattr(lc_collection, "stitch") else lc_collection[0]
        if lc is None:
            if verbose:
                print(f"    No se pudo unir los sectores de {star_id}")
            return None
    except Exception as e:
        if verbose:
            print(f"    Error descargando {star_id}: {e}")
        return None

    lc = lc.remove_nans()
    if len(lc) < min_points:
        if verbose:
            print(f"    Muy pocos puntos: {len(lc)}")
        return None

    # Detrending suave: remueve variabilidad estelar de larga escala.
    try:
        lc = lc.flatten(window_length=flatten_window)
    except Exception:
        pass  # si el flatten falla, seguimos con la curva sin detrending

    flux = lc.flux.value.astype(np.float64)
    median = np.nanmedian(flux)
    if median == 0 or not np.isfinite(median):
        return None
    flux = flux / median

    # Sigma-clipping asimétrico: descarta outliers brillantes pero preserva
    # las caídas profundas (que son la señal del tránsito).
    median_f = np.nanmedian(flux)
    std_f = np.nanstd(flux)
    delta = flux - median_f
    mask = (delta <= sigma_upper * std_f) & (delta >= -sigma_lower * std_f)
    time = lc.time.value[mask]
    flux = flux[mask]

    if len(flux) < min_points:
        return None

    return time.astype(np.float64), flux.astype(np.float64)
