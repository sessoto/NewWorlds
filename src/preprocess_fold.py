"""
Phase-folding sobre CSVs ya procesados.

Itera sobre las FILAS del catálogo (no sobre los archivos de processed/), así
que un sistema multi-planeta con N KOIs produce N muestras plegadas
independientes — cada una al período/efemeris de su KOI.

- Positivos: pliega usando koi_period y koi_time0bk del catálogo NEA.
- Negativos KOI (FP):  pliega usando koi_period del FP KOI.
- Negativos no-KOI:    BLS encuentra el período dominante y pliega allí.

Naming de salida:  data/folded/KIC_<kepid>_<koi_safe>_label<L>.csv
  - <koi_safe> = kepoi_name con "." → "-" (ej: "K00012.01" → "K00012-01")
  - Para non-KOI negatives, <koi_safe> = "noKOI"
Columnas: (phase, flux) — 200 bins uniformes en fase ∈ [-0.5, 0.5).
"""

import os
import re
import warnings
import numpy as np
import pandas as pd
from progress import tqdm  # antes de lightkurve: neutraliza colorama antes de que lk importe tqdm
import lightkurve as lk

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
                     sde_min: float = 7.0,
                     use_threads: int | None = None,
                     ) -> list[tuple[float, float, float, float]] | None:
    """
    Top-N candidatos de período via TLS — búsqueda multi-planeta adaptiva.

    Corre TLS, registra el mejor período, enmascara sus tránsitos y vuelve a
    correr para buscar la siguiente señal (un planeta distinto del sistema).
    Se detiene cuando se alcanzan n_peaks candidatos o cuando una búsqueda
    posterior ya no encuentra señal significativa (SDE < sde_min) — así una
    estrella de 1 planeta para tras ~2 corridas en vez de gastar n_peaks×TLS.

    El primer candidato siempre se retorna (aunque su SDE sea bajo) para que el
    modelo decida planeta/no-planeta sobre la mejor señal disponible.

    Costo: ~n_candidatos × tiempo de un TLS (~22 min/corrida sobre Kepler).
    Retorna lista de (period_días, T0_días, duration_días, SDE) en orden de
    búsqueda (más significativo primero), o None si TLS falla.
    """
    try:
        from transitleastsquares import transitleastsquares, transit_mask
        candidates = []
        t = time.copy()
        f = flux.copy()
        power_kwargs = dict(period_min=period_min, period_max=period_max,
                            n_transits_min=2, show_progress_bar=False)
        # use_threads=1 evita el multiprocessing de TLS (frágil en Windows:
        # deja workers zombie al interrumpir y choca con torch). Más lento pero
        # robusto para corridas largas desatendidas.
        if use_threads is not None:
            power_kwargs["use_threads"] = use_threads
        for i in range(max(1, n_peaks)):
            model = transitleastsquares(t, f)
            results = model.power(**power_kwargs)
            P, T0, dur = float(results.period), float(results.T0), float(results.duration)
            sde = float(getattr(results, "SDE", 0.0))
            # Corte adaptivo: tras el primer candidato, si la señal ya no es
            # significativa, no quedan más planetas que buscar.
            if i >= 1 and sde < sde_min:
                break
            candidates.append((P, T0, dur, sde))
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


def _sanitize_koi_name(kepoi_name) -> str:
    """Convierte 'K00012.01' → 'K00012-01' (filename-safe). Si es NaN/None → 'noKOI'."""
    if kepoi_name is None or (isinstance(kepoi_name, float) and pd.isna(kepoi_name)) or kepoi_name == "":
        return "noKOI"
    return str(kepoi_name).replace(".", "-").replace("_", "-").strip()


def _out_fname(kepid: int, kepoi_name, label: int) -> str:
    return f"KIC_{kepid}_{_sanitize_koi_name(kepoi_name)}_label{label}.csv"


def _process_row(time: np.ndarray, flux: np.ndarray,
                  period: float, t0: float | None,
                  duration_days: float | None,
                  out_path_global: str | None,
                  out_path_local:  str | None,
                  fname_local: str | None) -> tuple[bool, bool]:
    """Pliega + normaliza + guarda. Retorna (ok_global, ok_local)."""
    ok_global, ok_local = False, False

    if out_path_global is not None:
        binned = fold_to_bins(time, flux, period=period, epoch_time=t0)
        if binned is not None:
            binned = normalize_robust(binned)
            if binned is not None:
                phase = np.linspace(-0.5, 0.5, N_BINS, endpoint=False)
                pd.DataFrame({"phase": phase, "flux": binned}).to_csv(out_path_global, index=False)
                ok_global = True

    if out_path_local is not None and t0 is not None and duration_days is not None:
        local = fold_to_local_view(time, flux, period=period, epoch_time=t0,
                                   duration_days=duration_days)
        if local is not None:
            local = normalize_robust(local)
            if local is not None:
                _save_local_view(local, fname_local)
                ok_local = True

    return ok_global, ok_local


def process_catalog(catalog: pd.DataFrame, label: int,
                    use_bls: bool = False, compute_local: bool = True,
                    use_tls: bool = False, limit: int | None = None):
    """
    Itera sobre las FILAS del catálogo. Cada (kepid, kepoi_name) es una muestra
    plegada independiente.

    label=1: positivos (CONFIRMED). Usa koi_period del catálogo salvo use_bls=True.
    label=0: negativos. Si la fila tiene koi_period (FP KOI), úsalo; si no
             (non-KOI), corre búsqueda de período.

    Idempotente: salta archivos ya existentes.
    """
    rows = catalog.copy()
    if limit is not None:
        rows = rows.head(limit)
        print(f"  Limitado a primeras {limit} filas (bloque)")

    finder        = find_tls_period_t0_duration if use_tls else find_bls_period_t0_duration
    finder_name   = "TLS" if use_tls else "BLS"
    mode_extra    = f" + {finder_name}-fallback" if label == 0 or use_bls else ""
    print(f"Procesando label={label} ({'positivos' if label else 'negativos'}) — "
          f"efemeris del catálogo{mode_extra}{' + local view' if compute_local else ''}...")

    ok, fail, used_ephem, used_search, local_ok = 0, 0, 0, 0, 0
    skipped_no_raw = 0

    for _, row in tqdm(list(rows.iterrows()), desc=f"label={label}"):
        kepid = int(row["kepid"])
        kepoi_name = row.get("kepoi_name", None)
        fname = _out_fname(kepid, kepoi_name, label)
        out_path       = os.path.join(FOLDED_DIR, fname)
        out_path_local = os.path.join(FOLDED_LOCAL_DIR, fname)

        need_global = not os.path.exists(out_path)
        need_local  = compute_local and not os.path.exists(out_path_local)
        if not need_global and not need_local:
            ok += 1
            continue

        raw_path = os.path.join(PROCESSED_DIR, f"KIC_{kepid}.csv")
        if not os.path.exists(raw_path):
            skipped_no_raw += 1
            continue

        try:
            df = pd.read_csv(raw_path)
            if df.empty or "time" not in df.columns or "flux" not in df.columns:
                fail += 1
                continue
            time = df["time"].values.astype(np.float64)
            # NOTA: flux NO se normalize_robust aquí — se hace DESPUÉS de plegar
            # para que la escala coincida con predict.py.
            flux = df["flux"].values.astype(np.float64)

            # Determinar período/t0/duración para esta fila
            koi_period = row.get("koi_period")
            koi_t0     = row.get("koi_time0bk")
            koi_dur    = row.get("koi_duration")

            has_ephem = (koi_period is not None and not pd.isna(koi_period)
                         and koi_period > 0)
            if use_bls or not has_ephem:
                res = finder(time, flux)
                if res is None:
                    fail += 1
                    continue
                period, t0, duration_days = res
                used_search += 1
            else:
                period = float(koi_period)
                t0     = float(koi_t0) if (koi_t0 is not None and not pd.isna(koi_t0)) else None
                duration_days = (float(koi_dur) / 24.0
                                 if (koi_dur is not None and not pd.isna(koi_dur))
                                 else None)
                used_ephem += 1
                # Si necesitamos vista local pero faltó duración del catálogo,
                # corremos finder solo para estimarla
                if need_local and duration_days is None:
                    res = finder(time, flux)
                    if res is not None:
                        duration_days = res[2]

            got_g, got_l = _process_row(
                time, flux, period, t0, duration_days,
                out_path_global=out_path if need_global else None,
                out_path_local=out_path_local if need_local else None,
                fname_local=fname,
            )
            if need_global and not got_g:
                fail += 1
                continue
            if got_l:
                local_ok += 1
            ok += 1
        except Exception as e:
            print(f"\n  Error en {fname}: {type(e).__name__}: {e}")
            fail += 1
            continue

    extra = f" | local OK: {local_ok}" if compute_local else ""
    miss  = f" | sin raw: {skipped_no_raw}" if skipped_no_raw else ""
    print(f"  label={label}: OK={ok} | Fallaron={fail}{miss} "
          f"(efemeris={used_ephem}, {finder_name}={used_search}){extra}")


_FNAME_RE = re.compile(r"^KIC_(\d+)_(.+)_label(\d+)\.csv$")


def load_folded_index() -> pd.DataFrame:
    """Índice de CSVs plegados con vista global. Cada fila = una muestra
    (kepid, koi_safe, label). `kic_id` es el kepid sin sufijo — sirve como
    grupo para GroupKFold (todas las muestras del mismo kepid caen en el mismo
    fold, evitando leakage entre planetas de un sistema multi-planeta).

    Soporta también el formato legacy KIC_<kepid>_label<L>.csv para compatibilidad
    con datos generados antes del fix multi-planeta.
    """
    if not os.path.exists(FOLDED_DIR):
        return pd.DataFrame(columns=["path", "kic_id", "koi_id", "label", "path_local"])
    files = [f for f in os.listdir(FOLDED_DIR) if f.endswith(".csv")]
    records = []
    for fname in files:
        m = _FNAME_RE.match(fname)
        if m:
            kic_id = m.group(1)
            koi_id = m.group(2)
            label  = int(m.group(3))
        else:
            # Fallback legacy: KIC_<id>_label<L>.csv (sin koi)
            parts = fname.replace(".csv", "").split("_label")
            if len(parts) != 2:
                continue
            try:
                label = int(parts[1])
            except ValueError:
                continue
            kic_id = parts[0].replace("KIC_", "")
            koi_id = "legacy"

        global_path = os.path.join(FOLDED_DIR, fname)
        local_path  = os.path.join(FOLDED_LOCAL_DIR, fname)
        records.append({
            "path":       global_path,
            "kic_id":     kic_id,
            "koi_id":     koi_id,
            "label":      label,
            "path_local": local_path if os.path.exists(local_path) else None,
        })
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

    process_catalog(pos_df, label=1, use_bls=(args.mode == "bls"),
                    compute_local=not args.no_local,
                    use_tls=args.use_tls, limit=args.limit)
    if neg_df is not None:
        process_catalog(neg_df, label=0, use_bls=False,  # FP usa efemeris; non-KOI usa BLS
                        compute_local=not args.no_local,
                        use_tls=args.use_tls, limit=args.limit)

    index = load_folded_index()
    print(f"\nTotal plegados: {len(index)}")
    if len(index) > 0:
        print(index["label"].value_counts().to_string())
        if "path_local" in index.columns:
            n_local = int(index["path_local"].notna().sum())
            print(f"Con vista local: {n_local}/{len(index)}")
