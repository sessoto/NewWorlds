"""
Phase-folding sobre CSVs ya procesados.
- Positivos: pliega usando koi_period y koi_time0bk (catálogo NEA)
- Negativos: corre BLS para encontrar el período dominante y pliega allí
Salida: data/folded/KIC_{id}_label{0|1}.csv con columnas (phase, flux_norm)
        — 200 puntos uniformes en fase ∈ [-0.5, 0.5).
"""

import os
import warnings
import numpy as np
import pandas as pd
import lightkurve as lk
from tqdm import tqdm

warnings.filterwarnings("ignore")

PROCESSED_DIR    = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
FOLDED_DIR       = os.path.join(os.path.dirname(__file__), "..", "data", "folded")
FOLDED_LOCAL_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "folded_local")
RAW_DIR          = os.path.join(os.path.dirname(__file__), "..", "data", "raw")

N_BINS          = 200    # bins de la vista global (fase completa)
N_BINS_LOCAL    = 61     # bins de la vista local (alrededor del tránsito)
N_DURATIONS     = 3      # ventana local = ±N_DURATIONS × duration alrededor de T0
BLS_PERIOD_MIN = 0.5    # días
BLS_PERIOD_MAX = 300.0  # días (extendido para capturar órbitas largas)


def normalize_robust(flux: np.ndarray | None) -> np.ndarray | None:
    """Normalización robusta: (flux - mediana) / (0.5 * IQR aprox.).
    Retorna None si el input es vacío o no tiene valores finitos."""
    if flux is None or len(flux) == 0 or not np.isfinite(flux).any():
        return None
    median = np.nanmedian(flux)
    p84 = np.nanpercentile(flux, 84)
    p16 = np.nanpercentile(flux, 16)
    if not np.isfinite(median):
        median = 0.0
    scale = 0.5 * (p84 - p16)
    if scale == 0 or not np.isfinite(scale):
        scale = 1.0
    return ((flux - median) / scale).astype(np.float32)


def fold_to_bins(time: np.ndarray, flux: np.ndarray, period: float,
                 epoch_time: float | None = None, n_bins: int = N_BINS) -> np.ndarray | None:
    """Construye un LightCurve, pliega y bin-ea a n_bins puntos uniformes.
    Retorna np.array shape (n_bins,) o None si falla."""
    try:
        lc = lk.LightCurve(time=time, flux=flux)
        if epoch_time is not None:
            lc_folded = lc.fold(period=period, epoch_time=epoch_time)
        else:
            lc_folded = lc.fold(period=period)
        lc_binned = lc_folded.bin(bins=n_bins)
        binned_flux = np.asarray(lc_binned.flux.value, dtype=np.float32)
        # Si quedan NaNs (bins vacíos), interpolar linealmente
        if np.isnan(binned_flux).any():
            valid = ~np.isnan(binned_flux)
            if valid.sum() < 10:
                return None
            x = np.arange(len(binned_flux))
            binned_flux = np.interp(x, x[valid], binned_flux[valid]).astype(np.float32)
        # lightkurve no garantiza exactamente n_bins — resamplear si es necesario
        if len(binned_flux) != n_bins:
            x_old = np.linspace(0, 1, len(binned_flux))
            x_new = np.linspace(0, 1, n_bins)
            binned_flux = np.interp(x_new, x_old, binned_flux).astype(np.float32)
        return binned_flux
    except Exception as e:
        print(f"    Error fold/bin: {e}")
        return None


def fold_to_local_view(time: np.ndarray, flux: np.ndarray,
                       period: float, epoch_time: float, duration_days: float,
                       n_bins: int = N_BINS_LOCAL,
                       n_durations: int = N_DURATIONS) -> np.ndarray | None:
    """
    Vista local (Shallue & Vanderburg 2018): pliega la curva, aísla la ventana
    ±n_durations × duration alrededor de T0 y bin-ea a n_bins puntos uniformes
    en esa ventana. Retorna np.array shape (n_bins,) o None si falla.

    Args:
        time, flux: arrays raw de la curva de luz
        period: período en días
        epoch_time: tiempo del tránsito (T0) en días, mismo origen que `time`
        duration_days: duración del tránsito en días
        n_bins: bins de salida (61 por defecto, estándar Astronet)
        n_durations: ventana = ±n_durations × duración (3 por defecto)
    """
    if duration_days is None or duration_days <= 0 or not np.isfinite(duration_days):
        return None
    try:
        lc = lk.LightCurve(time=time, flux=flux)
        lc_folded = lc.fold(period=period, epoch_time=epoch_time)
        phase_time = np.asarray(lc_folded.time.value, dtype=np.float64)
        flux_arr   = np.asarray(lc_folded.flux.value, dtype=np.float64)

        window = n_durations * duration_days
        mask = np.abs(phase_time) <= window
        if mask.sum() < n_bins:
            return None

        # Bineado por mediana (robusto a outliers) en n_bins uniformes
        bin_edges = np.linspace(-window, window, n_bins + 1)
        digitized = np.digitize(phase_time[mask], bin_edges) - 1
        digitized = np.clip(digitized, 0, n_bins - 1)

        binned = np.full(n_bins, np.nan, dtype=np.float64)
        for i in range(n_bins):
            sel = digitized == i
            if sel.any():
                binned[i] = np.nanmedian(flux_arr[mask][sel])

        # Interpolar bins vacíos
        valid = ~np.isnan(binned)
        if valid.sum() < n_bins // 4:
            return None
        if (~valid).any():
            x = np.arange(n_bins)
            binned = np.interp(x, x[valid], binned[valid])
        return binned.astype(np.float32)
    except Exception as e:
        print(f"    Error fold_local: {e}")
        return None


def _bls_period_grid() -> np.ndarray:
    """Grid escalonado: paso fino en períodos cortos, grueso en largos."""
    return np.concatenate([
        np.arange(0.5,   5.0,   0.02),  # 225 pts — muy fino (tránsitos rápidos)
        np.arange(5.0,   50.0,  0.1),   # 450 pts — medio
        np.arange(50.0,  300.0, 1.0),   # 250 pts — grueso (órbitas largas)
    ])


def find_bls_period(time: np.ndarray, flux: np.ndarray) -> float | None:
    """Búsqueda rápida de período con BLS. Para uso en batch preprocess
    donde TLS (~5 min/estrella) es demasiado lento. Para inferencia
    per-star, preferir find_tls_period_t0_duration."""
    try:
        lc = lk.LightCurve(time=time, flux=flux)
        pg = lc.to_periodogram(method="bls", period=_bls_period_grid())
        return float(pg.period_at_max_power.value)
    except Exception as e:
        print(f"    Error BLS: {e}")
        return None


def find_bls_period_t0_duration(time: np.ndarray, flux: np.ndarray) -> tuple[float, float, float] | None:
    """Búsqueda rápida de (período, T0, duración) con astropy BLS (SNR objective).
    Para batch preprocess (1000+ estrellas) donde TLS es demasiado lento.
    Para inferencia, preferir find_tls_period_t0_duration."""
    from astropy.timeseries import BoxLeastSquares
    import astropy.units as u
    try:
        durations = np.array([0.05, 0.1, 0.2, 0.3, 0.4]) * u.day
        bls = BoxLeastSquares(time * u.day, flux)
        pg = bls.power(_bls_period_grid() * u.day, durations, objective="snr")
        i = int(np.argmax(np.array(pg.power)))
        return (float(pg.period[i].to(u.day).value),
                float(pg.transit_time[i].to(u.day).value),
                float(pg.duration[i].to(u.day).value))
    except Exception as e:
        print(f"    Error BLS: {e}")
        return None


def find_tls_period_t0_duration(time: np.ndarray, flux: np.ndarray,
                                 period_min: float = 0.5,
                                 period_max: float = 300.0,
                                 stellar_params: dict | None = None,
                                 ) -> tuple[float, float, float] | None:
    """
    Búsqueda de período con TLS (Transit Least Squares, Hippke & Heller 2019).
    Usa template Mandel-Agol con limb darkening — mejor sensibilidad para
    planetas chicos y órbitas largas que BLS.

    Args:
        time, flux: arrays de la curva (días + flujo normalizado por mediana)
        period_min/period_max: rango de búsqueda en días
        stellar_params: dict opcional con R_star, M_star, u (limb darkening).
                        Si se pasa, mejora la precisión del template.

    Retorna (period_días, t0_días, duration_días) o None si falla.
    """
    try:
        from transitleastsquares import transitleastsquares
        kwargs = {
            "period_min": period_min,
            "period_max": period_max,
            "n_transits_min": 2,
            "show_progress_bar": False,
        }
        if stellar_params:
            kwargs.update(stellar_params)
        model = transitleastsquares(time, flux)
        results = model.power(**kwargs)
        return (float(results.period),
                float(results.T0),
                float(results.duration))
    except Exception as e:
        print(f"    Error TLS: {e}")
        return None


def find_tls_periods(time: np.ndarray, flux: np.ndarray,
                     n_peaks: int = 5,
                     period_min: float = 0.5,
                     period_max: float = 300.0,
                     ) -> list[tuple[float, float, float]] | None:
    """
    Top-N candidatos de período via TLS.
    Para n_peaks=1: una sola corrida TLS, retorna el mejor (P, T0, duration).
    Para n_peaks>1: corrida iterativa enmascarando el tránsito encontrado
    cada vez (lento — ~n_peaks × tiempo de un TLS).
    Retorna lista de (period_días, T0_días, duration_días) ordenada por SDE descendente.
    """
    try:
        from transitleastsquares import transitleastsquares, transit_mask
        candidates = []
        t = time.copy()
        f = flux.copy()
        for i in range(max(1, n_peaks)):
            model = transitleastsquares(t, f)
            results = model.power(
                period_min=period_min, period_max=period_max,
                n_transits_min=2, show_progress_bar=False,
            )
            P, T0, dur = float(results.period), float(results.T0), float(results.duration)
            candidates.append((P, T0, dur))
            if i + 1 >= n_peaks:
                break
            mask = transit_mask(t, P, 2 * dur, T0)
            f = f.copy()
            f[mask] = np.nanmedian(f[~mask]) if (~mask).any() else 0.0
        return candidates
    except Exception as e:
        print(f"    Error TLS multi-peak: {e}")
        return None


def _find_bls_periods_legacy(time: np.ndarray, flux: np.ndarray,
                              n_peaks: int = 10) -> list[tuple[float, float]] | None:
    """
    [LEGACY] Búsqueda de períodos con astropy BoxLeastSquares (objetivo SNR).
    Reemplazado por find_tls_periods (que ahora usa TLS de verdad).
    Mantenido para fallback opcional si TLS falla o es muy lento.
    """
    from astropy.timeseries import BoxLeastSquares
    import astropy.units as u
    from scipy.signal import find_peaks as _find_peaks
    try:
        periods = _bls_period_grid() * u.day
        durations = np.array([0.05, 0.1, 0.2, 0.3, 0.4]) * u.day
        bls = BoxLeastSquares(time * u.day, flux)
        pg = bls.power(periods, durations, objective="snr")
        power = np.array(pg.power)
        periods_arr = np.array(pg.period.to(u.day).value)
        t0s = np.array(pg.transit_time.to(u.day).value)

        peaks, _ = _find_peaks(power, distance=10)
        if len(peaks) == 0:
            best = int(np.argmax(power))
            return [(float(periods_arr[best]), float(t0s[best]))]

        top = peaks[np.argsort(power[peaks])[::-1][:n_peaks]]
        return [(float(periods_arr[i]), float(t0s[i])) for i in top]
    except Exception as e:
        print(f"    Error TLS: {e}")
        return None


def refine_period_candidates(time: np.ndarray, flux: np.ndarray,
                              candidates: list[tuple[float, float]],
                              fine_pts: int = 200,
                              window: float = 0.05) -> list[tuple[float, float]]:
    """
    Refinamiento jerárquico de candidatos de período.
    Por cada candidato (P, T0) del grid grueso, lanza un BLS fino
    en el rango [P*(1-window), P*(1+window)] con fine_pts puntos.
    Retorna la lista de candidatos refinados en el mismo orden.
    """
    from astropy.timeseries import BoxLeastSquares
    import astropy.units as u

    durations = np.array([0.05, 0.1, 0.2, 0.3, 0.4]) * u.day
    bls = BoxLeastSquares(time * u.day, flux)
    refined = []
    for period, _ in candidates:
        try:
            fine_grid = np.linspace(period * (1 - window),
                                    period * (1 + window), fine_pts) * u.day
            pg = bls.power(fine_grid, durations, objective="snr")
            best = int(np.argmax(pg.power))
            refined.append((float(pg.period[best].to(u.day).value),
                            float(pg.transit_time[best].to(u.day).value)))
        except Exception:
            refined.append((period, _))  # fallback al candidato original
    return refined


def has_secondary_eclipse(folded_flux: np.ndarray,
                           min_primary_depth: float = 0.5,
                           secondary_ratio: float = 0.20) -> bool:
    """
    Detecta eclipse secundario en fase ±0.5 (indicador de binaria eclipsante).
    Compara la profundidad del dip en los bordes del array (fase ±0.5)
    contra el dip central (fase 0). Si el secundario supera secondary_ratio
    veces la profundidad del primario, clasifica como EB.

    Args:
        min_primary_depth: profundidad mínima normalizada del dip primario
                           para activar el chequeo (evita falsos positivos en
                           curvas planas).
        secondary_ratio: fracción mínima del primario que debe alcanzar el
                         secundario para considerarlo eclipse real.
    """
    n = len(folded_flux)
    median = float(np.median(folded_flux))
    hw = max(5, n // 20)          # ±5% de bins alrededor del centro
    ew = max(10, n // 20)         # zona de borde (fase ±0.5)

    center = n // 2
    primary_depth = median - float(np.min(folded_flux[center - hw: center + hw]))
    if primary_depth < min_primary_depth:
        return False

    secondary_region = np.concatenate([folded_flux[:ew], folded_flux[-ew:]])
    secondary_depth = median - float(np.min(secondary_region))
    return secondary_depth >= secondary_ratio * primary_depth


def _save_local_view(local: np.ndarray, fname: str):
    """Guarda la vista local en data/folded_local/ con el mismo nombre que la global."""
    os.makedirs(FOLDED_LOCAL_DIR, exist_ok=True)
    out_path = os.path.join(FOLDED_LOCAL_DIR, fname)
    phase = np.linspace(-1.0, 1.0, N_BINS_LOCAL, endpoint=False)  # eje en unidades de duración
    pd.DataFrame({"phase": phase, "flux": local}).to_csv(out_path, index=False)


def process_positives(pos_catalog: pd.DataFrame, use_bls: bool = False,
                      compute_local: bool = True, use_tls: bool = False,
                      limit: int | None = None):
    """
    Pliega cada CSV positivo.
    use_bls=False (default): usa koi_period/koi_time0bk del catálogo NEA.
    use_bls=True: usa búsqueda de período igual que los negativos.
    use_tls=True (solo con use_bls=True): usa TLS en lugar de BLS — más preciso
        pero ~22 min/star. Para 678 positivos = ~250 horas. Idempotente (Ctrl-C
        seguro).
    compute_local: si True (default), también guarda la vista local en folded_local/.
    limit: si se pasa, procesar solo los primeros N archivos (útil para bloques).
    """
    mode_str = "BLS (modo inferencia)" if use_bls else "efemeris del catálogo"
    if use_bls and use_tls:
        mode_str = "TLS (modo inferencia, +250h)"
    print(f"Procesando positivos (con planeta) — {mode_str}{'+local' if compute_local else ''}...")
    files = [f for f in os.listdir(PROCESSED_DIR) if f.endswith("_label1.csv")]
    if limit is not None:
        files = files[:limit]
        print(f"  Limitado a primeros {limit} archivos (bloque)")
    ok, fail, local_ok = 0, 0, 0

    pos_lookup = pos_catalog.set_index("kepid").to_dict("index") if not use_bls else {}
    period_finder = find_tls_period_t0_duration if use_tls else find_bls_period_t0_duration

    for fname in tqdm(files, desc=f"positivos ({mode_str.split()[0]})"):
        out_path       = os.path.join(FOLDED_DIR, fname)
        out_path_local = os.path.join(FOLDED_LOCAL_DIR, fname)
        kepid = int(fname.replace("KIC_", "").replace("_label1.csv", ""))

        need_global = not os.path.exists(out_path)
        need_local  = compute_local and not os.path.exists(out_path_local)
        if not need_global and not need_local:
            ok += 1
            continue

        try:
            df = pd.read_csv(os.path.join(PROCESSED_DIR, fname))
            time = df["time"].values.astype(np.float64)
            # NOTA: flux NO se normalize_robust aquí — se hace DESPUÉS de plegar
            # para que la escala coincida con predict.py (ver memory/ultraplan.md
            # sección Fix train/inferencia, commit e402b75).
            flux = df["flux"].values.astype(np.float64)

            if use_bls:
                res = period_finder(time, flux)
                if res is None:
                    fail += 1
                    continue
                period, t0, duration_days = res
            else:
                meta = pos_lookup.get(kepid)
                if meta is None or pd.isna(meta.get("koi_period")):
                    fail += 1
                    continue
                period = float(meta["koi_period"])
                t0     = float(meta["koi_time0bk"]) if not pd.isna(meta.get("koi_time0bk")) else None
                kd = meta.get("koi_duration")
                duration_days = float(kd) / 24.0 if (kd is not None and not pd.isna(kd)) else None

            if need_global:
                binned = fold_to_bins(time, flux, period=period, epoch_time=t0)
                if binned is None:
                    fail += 1
                    continue
                binned = normalize_robust(binned)
                if binned is None:
                    fail += 1
                    continue
                phase = np.linspace(-0.5, 0.5, N_BINS, endpoint=False)
                pd.DataFrame({"phase": phase, "flux": binned}).to_csv(out_path, index=False)

            if need_local and t0 is not None and duration_days is not None:
                local = fold_to_local_view(time, flux, period=period, epoch_time=t0,
                                           duration_days=duration_days)
                if local is not None:
                    local = normalize_robust(local)
                    if local is not None:
                        _save_local_view(local, fname)
                        local_ok += 1

            ok += 1
        except Exception as e:
            print(f"\n  Error en {fname}: {type(e).__name__}: {e}")
            fail += 1
            continue

    extra = f" | local OK: {local_ok}" if compute_local else ""
    print(f"  Positivos OK: {ok} | Fallaron: {fail}{extra}")


def process_negatives(neg_catalog: pd.DataFrame | None = None,
                      compute_local: bool = True, use_tls: bool = False,
                      limit: int | None = None):
    """Pliega cada CSV negativo (global + local view opcional).
    Si neg_catalog tiene koi_period para ese kepid, usa la efemeris conocida (FP KOI).
    Si no, corre búsqueda de período (TLS si use_tls=True, sino BLS).
    En ambos casos, la duración para la vista local se estima con la misma función.
    """
    print("\nProcesando negativos (sin planeta)...")
    files = [f for f in os.listdir(PROCESSED_DIR) if f.endswith("_label0.csv")]
    if limit is not None:
        files = files[:limit]
        print(f"  Limitado a primeros {limit} archivos (bloque)")
    ok, fail, used_ephem, used_search, local_ok = 0, 0, 0, 0, 0
    period_finder = find_tls_period_t0_duration if use_tls else find_bls_period_t0_duration
    finder_name   = "TLS" if use_tls else "BLS"

    ephem_lookup = {}
    if neg_catalog is not None and "koi_period" in neg_catalog.columns:
        for _, row in neg_catalog.iterrows():
            if not pd.isna(row.get("koi_period")):
                ephem_lookup[int(row["kepid"])] = (
                    float(row["koi_period"]),
                    float(row["koi_time0bk"]) if not pd.isna(row.get("koi_time0bk")) else None,
                )

    for fname in tqdm(files, desc="negativos"):
        out_path       = os.path.join(FOLDED_DIR, fname)
        out_path_local = os.path.join(FOLDED_LOCAL_DIR, fname)

        need_global = not os.path.exists(out_path)
        need_local  = compute_local and not os.path.exists(out_path_local)
        if not need_global and not need_local:
            ok += 1
            continue

        kepid = int(fname.replace("KIC_", "").replace("_label0.csv", ""))
        try:
            df = pd.read_csv(os.path.join(PROCESSED_DIR, fname))
            if df.empty or "time" not in df.columns or "flux" not in df.columns:
                fail += 1
                continue
            time = df["time"].values.astype(np.float64)
            flux = df["flux"].values.astype(np.float64)

            duration_days = None
            if kepid in ephem_lookup:
                period, t0 = ephem_lookup[kepid]
                used_ephem += 1
                if need_local:
                    res = period_finder(time, flux)
                    if res is not None:
                        duration_days = res[2]
            else:
                res = period_finder(time, flux)
                if res is None:
                    fail += 1
                    continue
                period, t0, duration_days = res
                used_search += 1

            if period is None:
                fail += 1
                continue

            if need_global:
                binned = fold_to_bins(time, flux, period=period, epoch_time=t0)
                if binned is None:
                    fail += 1
                    continue
                binned = normalize_robust(binned)
                if binned is None:
                    fail += 1
                    continue
                phase = np.linspace(-0.5, 0.5, N_BINS, endpoint=False)
                pd.DataFrame({"phase": phase, "flux": binned}).to_csv(out_path, index=False)

            if need_local and t0 is not None and duration_days is not None:
                local = fold_to_local_view(time, flux, period=period, epoch_time=t0,
                                           duration_days=duration_days)
                if local is not None:
                    local = normalize_robust(local)
                    if local is not None:
                        _save_local_view(local, fname)
                        local_ok += 1

            ok += 1
        except Exception as e:
            print(f"\n  Error en {fname}: {type(e).__name__}: {e}")
            fail += 1
            continue

    extra = f" | local OK: {local_ok}" if compute_local else ""
    print(f"  Negativos OK: {ok} | Fallaron: {fail} "
          f"(efemeris: {used_ephem}, {finder_name}: {used_search}){extra}")


def load_folded_index() -> pd.DataFrame:
    """Índice de CSVs plegados con vista global. Si existe la vista local
    correspondiente en folded_local/, agrega la columna 'path_local'."""
    if not os.path.exists(FOLDED_DIR):
        return pd.DataFrame(columns=["path", "kic_id", "label", "path_local"])
    files = [f for f in os.listdir(FOLDED_DIR) if f.endswith(".csv")]
    records = []
    for fname in files:
        parts = fname.replace(".csv", "").split("_label")
        if len(parts) == 2:
            kic_id = parts[0].replace("KIC_", "")
            try:
                label = int(parts[1])
                global_path = os.path.join(FOLDED_DIR, fname)
                local_path  = os.path.join(FOLDED_LOCAL_DIR, fname)
                records.append({
                    "path":       global_path,
                    "kic_id":     kic_id,
                    "label":      label,
                    "path_local": local_path if os.path.exists(local_path) else None,
                })
            except ValueError:
                continue
    return pd.DataFrame(records)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=["catalog", "bls"], default="catalog",
        help="'catalog': pliega positivos con efemeris NEA (default). "
             "'bls': pliega positivos con búsqueda de período — training refleja inferencia real.",
    )
    parser.add_argument(
        "--use-tls", action="store_true",
        help="En modo --mode bls, usa TLS en lugar de BLS para encontrar el período. "
             "TLS es mucho más preciso (recall +5-10%% en planetas chicos) pero ~22 min/estrella "
             "(vs ~10s con BLS) → ~250 horas para 678 positivos. Idempotente: Ctrl-C seguro, "
             "reanuda saltando archivos ya procesados.",
    )
    parser.add_argument(
        "--no-local", action="store_true",
        help="Si está, NO genera la vista local (folded_local/). Por defecto sí.",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Procesar solo los primeros N archivos por clase. Útil para bloques "
             "(ej: --limit 50 procesa ~50 positivos + ~50 negativos por sesión).",
    )
    args = parser.parse_args()

    pos_csv = os.path.join(RAW_DIR, "labels_positive.csv")
    if not os.path.exists(pos_csv):
        print("ERROR: Falta labels_positive.csv en data/raw/. Ejecuta primero src/download.py.")
        exit(1)
    if not os.path.exists(PROCESSED_DIR) or not os.listdir(PROCESSED_DIR):
        print("ERROR: data/processed/ está vacío. Ejecuta primero src/preprocess.py.")
        exit(1)

    os.makedirs(FOLDED_DIR, exist_ok=True)
    if not args.no_local:
        os.makedirs(FOLDED_LOCAL_DIR, exist_ok=True)

    pos_df = pd.read_csv(pos_csv)

    neg_csv = os.path.join(RAW_DIR, "labels_negative.csv")
    neg_df = pd.read_csv(neg_csv) if os.path.exists(neg_csv) else None

    process_positives(pos_df, use_bls=(args.mode == "bls"),
                      compute_local=not args.no_local,
                      use_tls=args.use_tls, limit=args.limit)
    process_negatives(neg_df, compute_local=not args.no_local,
                      use_tls=args.use_tls, limit=args.limit)

    index = load_folded_index()
    print(f"\nTotal plegados: {len(index)}")
    if len(index) > 0:
        print(index["label"].value_counts().to_string())
        if "path_local" in index.columns:
            n_local = int(index["path_local"].notna().sum())
            print(f"Con vista local: {n_local}/{len(index)}")
