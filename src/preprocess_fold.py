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

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
FOLDED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "folded")
RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")

N_BINS = 200
BLS_PERIOD_MIN = 0.5    # días
BLS_PERIOD_MAX = 300.0  # días (extendido para capturar órbitas largas)


def normalize_robust(flux: np.ndarray) -> np.ndarray:
    """Normalización robusta: (flux - mediana) / (0.5 * IQR aprox.)."""
    median = np.nanmedian(flux)
    p84 = np.nanpercentile(flux, 84)
    p16 = np.nanpercentile(flux, 16)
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


def _bls_period_grid() -> np.ndarray:
    """Grid escalonado: paso fino en períodos cortos, grueso en largos."""
    return np.concatenate([
        np.arange(0.5,   5.0,   0.02),  # 225 pts — muy fino (tránsitos rápidos)
        np.arange(5.0,   50.0,  0.1),   # 450 pts — medio
        np.arange(50.0,  300.0, 1.0),   # 250 pts — grueso (órbitas largas)
    ])


def find_bls_period(time: np.ndarray, flux: np.ndarray) -> float | None:
    """Corre BLS y retorna el período de máxima potencia, o None si falla."""
    try:
        lc = lk.LightCurve(time=time, flux=flux)
        pg = lc.to_periodogram(method="bls", period=_bls_period_grid())
        return float(pg.period_at_max_power.value)
    except Exception as e:
        print(f"    Error BLS: {e}")
        return None


def find_bls_periods(time: np.ndarray, flux: np.ndarray,
                     n_peaks: int = 5) -> list[float] | None:
    """Corre BLS y retorna los top n_peaks períodos (sin T0). Mantenido por compatibilidad."""
    from scipy.signal import find_peaks as _find_peaks
    try:
        lc = lk.LightCurve(time=time, flux=flux)
        pg = lc.to_periodogram(method="bls", period=_bls_period_grid())
        power = pg.power.value
        periods = pg.period.value

        peaks, _ = _find_peaks(power, distance=10)
        if len(peaks) == 0:
            return [float(pg.period_at_max_power.value)]

        top = peaks[np.argsort(power[peaks])[::-1][:n_peaks]]
        return [float(periods[i]) for i in top]
    except Exception as e:
        print(f"    Error BLS: {e}")
        return None


def find_tls_periods(time: np.ndarray, flux: np.ndarray,
                     n_peaks: int = 10) -> list[tuple[float, float]] | None:
    """
    Búsqueda de períodos con astropy BoxLeastSquares (objetivo SNR).
    Retorna lista de (period_días, T0_días) ordenada por potencia descendente.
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


def process_positives(pos_catalog: pd.DataFrame, use_bls: bool = False):
    """
    Pliega cada CSV positivo.
    use_bls=False (default): usa koi_period/koi_time0bk del catálogo NEA.
    use_bls=True: usa BLS igual que los negativos — hace que el training
                  refleje exactamente el escenario de inferencia.
    """
    mode_str = "BLS (modo inferencia)" if use_bls else "efemeris del catálogo"
    print(f"Procesando positivos (con planeta) — {mode_str}...")
    files = [f for f in os.listdir(PROCESSED_DIR) if f.endswith("_label1.csv")]
    ok, fail = 0, 0

    if use_bls:
        for fname in tqdm(files, desc="positivos (BLS)"):
            out_path = os.path.join(FOLDED_DIR, fname)
            if os.path.exists(out_path):
                ok += 1
                continue
            df = pd.read_csv(os.path.join(PROCESSED_DIR, fname))
            time = df["time"].values.astype(np.float64)
            flux = normalize_robust(df["flux"].values.astype(np.float64))
            period = find_bls_period(time, flux)
            if period is None:
                fail += 1
                continue
            binned = fold_to_bins(time, flux, period=period, epoch_time=None)
            if binned is None:
                fail += 1
                continue
            phase = np.linspace(-0.5, 0.5, N_BINS, endpoint=False)
            pd.DataFrame({"phase": phase, "flux": binned}).to_csv(out_path, index=False)
            ok += 1
    else:
        pos_lookup = pos_catalog.set_index("kepid").to_dict("index")
        for fname in tqdm(files, desc="positivos (catálogo)"):
            kepid = int(fname.replace("KIC_", "").replace("_label1.csv", ""))
            out_path = os.path.join(FOLDED_DIR, fname)
            if os.path.exists(out_path):
                ok += 1
                continue
            meta = pos_lookup.get(kepid)
            if meta is None or pd.isna(meta.get("koi_period")):
                fail += 1
                continue
            df = pd.read_csv(os.path.join(PROCESSED_DIR, fname))
            time = df["time"].values.astype(np.float64)
            flux = normalize_robust(df["flux"].values.astype(np.float64))
            period = float(meta["koi_period"])
            t0 = float(meta["koi_time0bk"]) if not pd.isna(meta.get("koi_time0bk")) else None
            binned = fold_to_bins(time, flux, period=period, epoch_time=t0)
            if binned is None:
                fail += 1
                continue
            phase = np.linspace(-0.5, 0.5, N_BINS, endpoint=False)
            pd.DataFrame({"phase": phase, "flux": binned}).to_csv(out_path, index=False)
            ok += 1

    print(f"  Positivos OK: {ok} | Fallaron: {fail}")


def process_negatives(neg_catalog: pd.DataFrame | None = None):
    """Pliega cada CSV negativo.
    Si neg_catalog tiene koi_period para ese kepid, usa la efemeris conocida (FP KOI).
    Si no, corre BLS para encontrar el período dominante (no-KOI clásico)."""
    print("\nProcesando negativos (sin planeta)...")
    files = [f for f in os.listdir(PROCESSED_DIR) if f.endswith("_label0.csv")]
    ok, fail, used_ephem, used_bls = 0, 0, 0, 0

    ephem_lookup = {}
    if neg_catalog is not None and "koi_period" in neg_catalog.columns:
        for _, row in neg_catalog.iterrows():
            if not pd.isna(row.get("koi_period")):
                ephem_lookup[int(row["kepid"])] = (
                    float(row["koi_period"]),
                    float(row["koi_time0bk"]) if not pd.isna(row.get("koi_time0bk")) else None,
                )

    for fname in tqdm(files, desc="negativos"):
        out_path = os.path.join(FOLDED_DIR, fname)
        if os.path.exists(out_path):
            ok += 1
            continue

        kepid = int(fname.replace("KIC_", "").replace("_label0.csv", ""))
        try:
            df = pd.read_csv(os.path.join(PROCESSED_DIR, fname))
        except Exception:
            fail += 1
            continue
        if df.empty or "time" not in df.columns or "flux" not in df.columns:
            fail += 1
            continue
        time = df["time"].values.astype(np.float64)
        flux = normalize_robust(df["flux"].values.astype(np.float64))

        if kepid in ephem_lookup:
            period, t0 = ephem_lookup[kepid]
            used_ephem += 1
        else:
            period = find_bls_period(time, flux)
            t0 = None
            used_bls += 1

        if period is None:
            fail += 1
            continue

        binned = fold_to_bins(time, flux, period=period, epoch_time=t0)
        if binned is None:
            fail += 1
            continue

        phase = np.linspace(-0.5, 0.5, N_BINS, endpoint=False)
        pd.DataFrame({"phase": phase, "flux": binned}).to_csv(out_path, index=False)
        ok += 1

    print(f"  Negativos OK: {ok} | Fallaron: {fail} "
          f"(efemeris: {used_ephem}, BLS: {used_bls})")


def load_folded_index() -> pd.DataFrame:
    """Índice de todos los CSVs plegados con ruta y etiqueta."""
    if not os.path.exists(FOLDED_DIR):
        return pd.DataFrame(columns=["path", "kic_id", "label"])
    files = [f for f in os.listdir(FOLDED_DIR) if f.endswith(".csv")]
    records = []
    for fname in files:
        parts = fname.replace(".csv", "").split("_label")
        if len(parts) == 2:
            kic_id = parts[0].replace("KIC_", "")
            try:
                label = int(parts[1])
                records.append({"path": os.path.join(FOLDED_DIR, fname), "kic_id": kic_id, "label": label})
            except ValueError:
                continue
    return pd.DataFrame(records)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=["catalog", "bls"], default="catalog",
        help="'catalog': pliega positivos con efemeris NEA (default). "
             "'bls': pliega positivos con BLS — training refleja inferencia real.",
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
    pos_df = pd.read_csv(pos_csv)

    neg_csv = os.path.join(RAW_DIR, "labels_negative.csv")
    neg_df = pd.read_csv(neg_csv) if os.path.exists(neg_csv) else None

    process_positives(pos_df, use_bls=(args.mode == "bls"))
    process_negatives(neg_df)

    index = load_folded_index()
    print(f"\nTotal plegados: {len(index)}")
    if len(index) > 0:
        print(index["label"].value_counts().to_string())
