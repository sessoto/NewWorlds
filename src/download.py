"""
Descarga catálogos de estrellas Kepler para detección de tránsitos.
Filtra por tipo solar (Teff 5300-6300 K, logg 4.0-4.5) y selecciona
las 100 más cercanas a la Tierra usando distancias Gaia (Berger+2020).
"""

import os
import argparse
from io import StringIO
import requests
import pandas as pd
import numpy as np

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")

TEFF_MIN, TEFF_MAX = 5300, 6300   # Rango solar ±~500 K (Sol=5778 K)
LOGG_MIN, LOGG_MAX = 4.0, 4.5    # Enana de secuencia principal tipo G (Sol=4.44)

NEA_TAP = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"


def _nea_query(sql: str) -> pd.DataFrame:
    resp = requests.get(NEA_TAP, params={"query": sql.strip(), "format": "csv"}, timeout=90)
    resp.raise_for_status()
    return pd.read_csv(StringIO(resp.text))


def get_kepler_distances_berger(teff_min=TEFF_MIN, teff_max=TEFF_MAX,
                                logg_min=LOGG_MIN, logg_max=LOGG_MAX) -> pd.DataFrame:
    """
    Descarga el catálogo Berger+2020 (J/AJ/159/280) via Vizier.
    Contiene ~186k estrellas Kepler con parámetros de Gaia y distancias en parsecs.
    Filtra por tipo solar y retorna DataFrame con columnas: kepid, sy_dist, st_teff, st_logg.
    """
    print("  Consultando Berger+2020 (Gaia+Kepler, ~186k estrellas)...")
    from astroquery.vizier import Vizier
    v = Vizier(row_limit=-1)
    result = v.query_constraints(
        catalog="J/AJ/159/280/table2",
        Teff=f"{teff_min}..{teff_max}",
        logg=f"{logg_min}..{logg_max}",
    )
    if not result or len(result) == 0:
        raise RuntimeError("Vizier no retornó resultados para J/AJ/159/280/table2")

    df = result[0].to_pandas()

    # Mapear columnas del catálogo a nombres internos
    col_map = {}
    for c in df.columns:
        cl = c.lower().strip()
        if cl == "kic":
            col_map[c] = "kepid"
        elif cl in ("dist", "d"):
            col_map[c] = "sy_dist"
        elif cl == "teff":
            col_map[c] = "st_teff"
        elif cl in ("logg", "log_g"):
            col_map[c] = "st_logg"
        elif cl in ("rad", "rstar", "r_star"):
            col_map[c] = "st_rad"
    df = df.rename(columns=col_map)

    df = df.dropna(subset=["kepid", "sy_dist"])
    df["kepid"] = df["kepid"].astype(int)
    df["sy_dist"] = pd.to_numeric(df["sy_dist"], errors="coerce")
    df = df.dropna(subset=["sy_dist"]).sort_values("sy_dist").reset_index(drop=True)

    print(f"  {len(df):,} estrellas solares encontradas en Berger+2020")
    return df


def get_all_confirmed_kepids() -> pd.DataFrame:
    """KOIs Kepler confirmados con parámetros estelares solares.
    Una fila por KOI — sistemas multi-planeta producen N filas para el mismo kepid.
    """
    print("  Consultando NASA Exoplanet Archive (planetas confirmados)...")
    sql = f"""
        SELECT kepid, kepoi_name, koi_steff, koi_slogg, koi_period, koi_time0bk, koi_duration
        FROM cumulative
        WHERE koi_disposition = 'CONFIRMED'
          AND koi_steff BETWEEN {TEFF_MIN} AND {TEFF_MAX}
          AND koi_slogg BETWEEN {LOGG_MIN} AND {LOGG_MAX}
    """
    df = _nea_query(sql)
    df = df.dropna(subset=["kepid", "koi_period"]).reset_index(drop=True)
    df["kepid"] = df["kepid"].astype(int)
    n_stars = df["kepid"].nunique()
    print(f"  {len(df)} KOIs CONFIRMED (tipo solar) sobre {n_stars} estrellas únicas")
    return df


def get_all_koi_kepids() -> set:
    """Todos los KIC IDs que aparecen en la lista KOI (cualquier disposición)."""
    df = _nea_query("SELECT kepid FROM cumulative")
    return set(df["kepid"].dropna().astype(int).tolist())


def get_kepler_eb_kepids() -> set:
    """KIC IDs del catálogo de binarias eclipsantes Kepler (Slawson+2011, J/AJ/142/160).
    2,177 sistemas. Retorna conjunto vacío si la consulta falla (no bloquea el pipeline)."""
    try:
        from astroquery.vizier import Vizier
        print("  Consultando catálogo EB Kepler (Slawson+2011, J/AJ/142/160)...")
        v = Vizier(row_limit=-1)
        result = v.query_constraints(catalog="J/AJ/142/160")
        if not result or len(result) == 0:
            print("  Advertencia: catálogo EB vacío, continuando sin filtro EB.")
            return set()
        df = result[0].to_pandas()
        kic_col = next((c for c in df.columns if c.lower() in ("kic", "kepid", "kid")), None)
        if kic_col is None:
            print("  Advertencia: columna KIC no encontrada en catálogo EB.")
            return set()
        eb_ids = set(df[kic_col].dropna().astype(int).tolist())
        print(f"  {len(eb_ids):,} binarias eclipsantes en Slawson+2011")
        return eb_ids
    except Exception as e:
        print(f"  Advertencia: error consultando catálogo EB ({e}), continuando sin filtro.")
        return set()


def build_positives(confirmed: pd.DataFrame, berger: pd.DataFrame, n: int = 100) -> pd.DataFrame:
    """
    Une planetas confirmados con distancias Gaia y selecciona las n estrellas
    más cercanas. Si una estrella tiene N KOIs confirmados (sistema multi-planeta),
    incluye TODOS los N como muestras positivas independientes.
    Resultado: DataFrame con ≥ n filas (una por KOI).
    """
    merged = confirmed.merge(berger[["kepid", "sy_dist"]], on="kepid", how="inner")
    # Top-n estrellas únicas por distancia
    nearest = (merged[["kepid", "sy_dist"]]
               .drop_duplicates(subset=["kepid"])
               .sort_values("sy_dist")
               .head(n))
    kepid_set = set(nearest["kepid"].tolist())
    # Devolver todas las KOIs de esas estrellas
    result = (merged[merged["kepid"].isin(kepid_set)]
              .sort_values(["sy_dist", "kepid", "koi_period"])
              .reset_index(drop=True))
    result["label"] = 1
    extras = len(result) - len(nearest)
    print(f"  Positivos: {len(result)} KOIs ({len(nearest)} estrellas + {extras} KOIs extra de multi-planeta)")
    return result


def get_false_positive_kepids() -> pd.DataFrame:
    """KOIs FALSE POSITIVE tipo solar, con su efemeris y nombre KOI.
    Una fila por KOI — estrellas con múltiples FPs producen N filas."""
    print("  Consultando FALSE POSITIVE KOIs (NASA Exoplanet Archive)...")
    sql = f"""
        SELECT kepid, kepoi_name, koi_steff, koi_slogg, koi_period, koi_time0bk, koi_duration
        FROM cumulative
        WHERE koi_disposition = 'FALSE POSITIVE'
          AND koi_steff BETWEEN {TEFF_MIN} AND {TEFF_MAX}
          AND koi_slogg BETWEEN {LOGG_MIN} AND {LOGG_MAX}
    """
    df = _nea_query(sql)
    df = df.dropna(subset=["kepid", "koi_period"]).reset_index(drop=True)
    df["kepid"] = df["kepid"].astype(int)
    n_stars = df["kepid"].nunique()
    print(f"  {len(df)} KOIs FALSE POSITIVE (tipo solar) sobre {n_stars} estrellas únicas")
    return df


def build_negatives(berger: pd.DataFrame, exclude_kepids: set, n: int = 100,
                    fp_kois: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Negativos: primero rellena con FALSE POSITIVE KOIs (etiqueta confiable),
    luego complementa con estrellas no-KOI tipo solar si faltan ejemplos.
    Las estrellas con N FPs producen N filas (igual que multi-planeta para positivos).
    fp_kois: DataFrame con kepid, kepoi_name, koi_period, koi_time0bk (o None).
    """
    frames = []

    if fp_kois is not None and len(fp_kois) > 0:
        fp_merged = fp_kois.merge(berger[["kepid", "sy_dist"]], on="kepid", how="inner")
        # Top-n estrellas únicas por distancia, luego TODAS sus FPs
        nearest = (fp_merged[["kepid", "sy_dist"]]
                   .drop_duplicates(subset=["kepid"])
                   .sort_values("sy_dist")
                   .head(n))
        kepid_set = set(nearest["kepid"].tolist())
        fp_all = (fp_merged[fp_merged["kepid"].isin(kepid_set)]
                  .sort_values(["sy_dist", "kepid", "koi_period"])
                  .reset_index(drop=True))
        fp_all["label"] = 0
        frames.append(fp_all)
        extras = len(fp_all) - len(nearest)
        print(f"  FP KOIs: {len(fp_all)} ({len(nearest)} estrellas + {extras} extra de multi-FP)")

    remaining = n - sum(len(f) for f in frames)
    if remaining > 0:
        used = exclude_kepids | (set(frames[0]["kepid"]) if frames else set())
        nonkoi = berger[~berger["kepid"].isin(used)].copy()
        nonkoi = nonkoi.sort_values("sy_dist").head(remaining).reset_index(drop=True)
        nonkoi["label"] = 0
        # Sin KOI = sin kepoi_name; el preprocess_fold usa BLS para encontrar el período
        nonkoi["kepoi_name"] = pd.NA
        frames.append(nonkoi)
        print(f"  No-KOI complementarios: {len(nonkoi)}")

    return pd.concat(frames, ignore_index=True)


def download_catalog(n: int = 100) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Punto de entrada principal. Descarga y guarda catálogos de positivos y negativos.
    Si los archivos en disco ya tienen >= n estrellas, los carga directamente.
    Retorna (positives_df, negatives_df).
    """
    os.makedirs(RAW_DIR, exist_ok=True)
    pos_path = os.path.join(RAW_DIR, "labels_positive.csv")
    neg_path = os.path.join(RAW_DIR, "labels_negative.csv")

    if os.path.exists(pos_path) and os.path.exists(neg_path):
        pos_disk = pd.read_csv(pos_path)
        neg_disk = pd.read_csv(neg_path)
        if len(pos_disk) >= n and len(neg_disk) >= n:
            print(f"Catálogos ya en disco ({len(pos_disk)} pos, {len(neg_disk)} neg), cargando...")
            return pos_disk, neg_disk
        print(f"Catálogos en disco tienen {len(pos_disk)}/{len(neg_disk)} estrellas; "
              f"se necesitan {n}. Regenerando...")

    # Catálogo de distancias Gaia para estrellas Kepler tipo solar
    berger = get_kepler_distances_berger()

    # Planetas confirmados (cumulative)
    print("\nBuscando positivos (planetas confirmados + tipo solar)...")
    confirmed = get_all_confirmed_kepids()

    # Todos los KOIs para excluirlos de negativos
    print("\nObteniendo lista completa de KOIs...")
    all_koi_ids = get_all_koi_kepids()

    print("\nObteniendo catálogo de binarias eclipsantes para excluir de no-KOI...")
    eb_ids = get_kepler_eb_kepids()

    print("\nObteniendo FALSE POSITIVE KOIs como negativos etiquetados...")
    fp_kois = get_false_positive_kepids()

    print(f"\nCruzando con distancias Gaia y seleccionando {n} más cercanos...")
    positives = build_positives(confirmed, berger, n=n)
    negatives = build_negatives(
        berger,
        exclude_kepids=all_koi_ids | eb_ids,
        n=n,
        fp_kois=fp_kois,
    )

    positives.to_csv(pos_path, index=False)
    negatives.to_csv(neg_path, index=False)

    return positives, negatives


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Descarga catálogos Kepler para NewWorlds")
    parser.add_argument("--n", type=int, default=100,
                        help="Número de estrellas por clase (default: 100)")
    args = parser.parse_args()

    print("=" * 60)
    print("NewWorlds — Descarga de catálogos")
    print(f"Filtro: Teff 5300-6300 K | logg 4.0-4.5 | {args.n} más cercanas")
    print("=" * 60)

    pos, neg = download_catalog(n=args.n)

    print(f"\n{'='*60}")
    print(f"Positivos (con planeta): {len(pos)} estrellas")
    if "sy_dist" in pos.columns:
        print(f"  Distancia: {pos.sy_dist.min():.1f} – {pos.sy_dist.max():.1f} pc")
    cols_pos = [c for c in ["kepid", "sy_dist", "koi_steff", "koi_slogg"] if c in pos.columns]
    print(pos[cols_pos].head(10).to_string(index=False))

    print(f"\nNegativos (sin planeta): {len(neg)} estrellas")
    if "sy_dist" in neg.columns:
        print(f"  Distancia: {neg.sy_dist.min():.1f} – {neg.sy_dist.max():.1f} pc")
    cols_neg = [c for c in ["kepid", "sy_dist", "st_teff", "st_logg"] if c in neg.columns]
    print(neg[cols_neg].head(10).to_string(index=False))
