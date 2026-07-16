"""
Descarga catálogos de estrellas Kepler para detección de tránsitos.

Por defecto filtra por tipo solar (Teff 5300-6300 K, logg 4.0-4.5) y selecciona
las N más cercanas a la Tierra usando distancias Gaia (Berger+2020).

Con --all-star-types se desactiva el filtro estelar y se cubre todo el universo
de hosts confirmados de Kepler (~1973 estrellas, todos los tipos espectrales).
Justificación empírica: el test de generalización por tipo (results/star_types/)
mostró recall 86-95% uniforme en G/K/F/M/gigantes entrenando solo con tipo Sol.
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


class StellarFilter:
    """Rango de parámetros estelares. `StellarFilter.none()` = sin filtro.

    Se pasa explícitamente a cada consulta en lugar de leer los globales, para
    que el modo --all-star-types no dependa de mutar estado de módulo.
    """

    def __init__(self, teff_min=TEFF_MIN, teff_max=TEFF_MAX,
                 logg_min=LOGG_MIN, logg_max=LOGG_MAX):
        self.teff_min, self.teff_max = teff_min, teff_max
        self.logg_min, self.logg_max = logg_min, logg_max

    @classmethod
    def none(cls):
        return cls(None, None, None, None)

    @property
    def active(self) -> bool:
        return self.teff_min is not None

    def sql_clause(self, teff_col: str, logg_col: str) -> str:
        """Fragmento AND ... para la cláusula WHERE de NEA (vacío si sin filtro)."""
        if not self.active:
            return ""
        return (f"  AND {teff_col} BETWEEN {self.teff_min} AND {self.teff_max}\n"
                f"          AND {logg_col} BETWEEN {self.logg_min} AND {self.logg_max}")

    def describe(self) -> str:
        if not self.active:
            return "sin filtro estelar (todos los tipos)"
        return (f"Teff {self.teff_min}-{self.teff_max} K | "
                f"logg {self.logg_min}-{self.logg_max}")


def _nea_query(sql: str) -> pd.DataFrame:
    resp = requests.get(NEA_TAP, params={"query": sql.strip(), "format": "csv"}, timeout=90)
    resp.raise_for_status()
    return pd.read_csv(StringIO(resp.text))


def get_kepler_distances_berger(sfilter: StellarFilter | None = None) -> pd.DataFrame:
    """
    Descarga el catálogo Berger+2020 (J/AJ/159/280) via Vizier.
    Contiene ~186k estrellas Kepler con parámetros de Gaia y distancias en parsecs.
    Retorna DataFrame con columnas: kepid, sy_dist, st_teff, st_logg.

    Sin filtro estelar la consulta trae las ~186k filas completas (más lenta).
    """
    sfilter = sfilter or StellarFilter()
    print("  Consultando Berger+2020 (Gaia+Kepler, ~186k estrellas)...")
    from astroquery.vizier import Vizier
    v = Vizier(row_limit=-1)
    constraints = {}
    if sfilter.active:
        constraints["Teff"] = f"{sfilter.teff_min}..{sfilter.teff_max}"
        constraints["logg"] = f"{sfilter.logg_min}..{sfilter.logg_max}"
    result = v.query_constraints(catalog="J/AJ/159/280/table2", **constraints)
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

    print(f"  {len(df):,} estrellas encontradas en Berger+2020 ({sfilter.describe()})")
    return df


def get_all_confirmed_kepids(sfilter: StellarFilter | None = None) -> pd.DataFrame:
    """KOIs Kepler confirmados, opcionalmente acotados por parámetros estelares.
    Una fila por KOI — sistemas multi-planeta producen N filas para el mismo kepid.
    """
    sfilter = sfilter or StellarFilter()
    print("  Consultando NASA Exoplanet Archive (planetas confirmados)...")
    sql = f"""
        SELECT kepid, kepoi_name, koi_steff, koi_slogg, koi_period, koi_time0bk, koi_duration
        FROM cumulative
        WHERE koi_disposition = 'CONFIRMED'
        {sfilter.sql_clause("koi_steff", "koi_slogg")}
    """
    df = _nea_query(sql)
    df = df.dropna(subset=["kepid", "koi_period"]).reset_index(drop=True)
    df["kepid"] = df["kepid"].astype(int)
    n_stars = df["kepid"].nunique()
    print(f"  {len(df)} KOIs CONFIRMED ({sfilter.describe()}) sobre {n_stars} estrellas únicas")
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

    El join con Berger es LEFT: la distancia Gaia es metadata para rankear, no un
    requisito. Con inner join, un host confirmado ausente de Berger se perdía en
    silencio — eso recortaba el catálogo bastante antes de llegar a `n`.
    """
    merged = confirmed.merge(berger[["kepid", "sy_dist"]], on="kepid", how="left")
    sin_dist = merged["sy_dist"].isna().sum()
    if sin_dist:
        print(f"  ({sin_dist} KOIs sin distancia Gaia — se conservan, van al final del ranking)")
    # Top-n estrellas únicas por distancia (NaN al final: na_position='last' es el default)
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


def get_false_positive_kepids(sfilter: StellarFilter | None = None) -> pd.DataFrame:
    """KOIs FALSE POSITIVE con su efemeris y nombre KOI.
    Una fila por KOI — estrellas con múltiples FPs producen N filas."""
    sfilter = sfilter or StellarFilter()
    print("  Consultando FALSE POSITIVE KOIs (NASA Exoplanet Archive)...")
    sql = f"""
        SELECT kepid, kepoi_name, koi_steff, koi_slogg, koi_period, koi_time0bk, koi_duration
        FROM cumulative
        WHERE koi_disposition = 'FALSE POSITIVE'
        {sfilter.sql_clause("koi_steff", "koi_slogg")}
    """
    df = _nea_query(sql)
    df = df.dropna(subset=["kepid", "koi_period"]).reset_index(drop=True)
    df["kepid"] = df["kepid"].astype(int)
    n_stars = df["kepid"].nunique()
    print(f"  {len(df)} KOIs FALSE POSITIVE ({sfilter.describe()}) sobre {n_stars} estrellas únicas")
    return df


def build_negatives(berger: pd.DataFrame, exclude_kepids: set, n: int = 100,
                    fp_kois: pd.DataFrame | None = None,
                    eb_kepids: set | None = None,
                    prefer_kepids: set | None = None) -> pd.DataFrame:
    """
    Negativos: primero rellena con FALSE POSITIVE KOIs (etiqueta confiable),
    luego complementa con estrellas no-KOI si faltan ejemplos. El objetivo `n`
    se cuenta en ESTRELLAS únicas; las estrellas con N FPs producen N filas
    (igual que multi-planeta para positivos).

    fp_kois:       DataFrame con kepid, kepoi_name, koi_period, koi_time0bk (o None).
    eb_kepids:     binarias eclipsantes, excluidas de AMBAS fuentes de negativos.
    prefer_kepids: estrellas a priorizar en el ranking (típicamente, las que ya
                   están descargadas). No relaja el criterio — todas siguen siendo
                   negativos válidos; solo evita que el orden por distancia descarte
                   trabajo ya hecho al ampliar el pool.
    """
    frames = []
    eb_kepids = eb_kepids or set()
    prefer_kepids = prefer_kepids or set()

    def _rank(df: pd.DataFrame) -> pd.DataFrame:
        """Ordena por (ya descargada primero, luego distancia)."""
        df = df.copy()
        df["_prio"] = (~df["kepid"].isin(prefer_kepids)).astype(int)
        return df.sort_values(["_prio", "sy_dist"]).drop(columns="_prio")

    if fp_kois is not None and len(fp_kois) > 0:
        # Las EBs se excluyen también de los FP KOIs: son un fenómeno físico distinto
        # y el pipeline ya las filtra aparte por eclipse secundario en inferencia.
        if eb_kepids:
            antes = fp_kois["kepid"].nunique()
            fp_kois = fp_kois[~fp_kois["kepid"].isin(eb_kepids)]
            print(f"  Filtro EB sobre FP KOIs: {antes} -> {fp_kois['kepid'].nunique()} estrellas "
                  f"({antes - fp_kois['kepid'].nunique()} binarias eclipsantes descartadas)")
        fp_merged = fp_kois.merge(berger[["kepid", "sy_dist"]], on="kepid", how="left")
        nearest = (_rank(fp_merged[["kepid", "sy_dist"]].drop_duplicates(subset=["kepid"]))
                   .head(n))
        kepid_set = set(nearest["kepid"].tolist())
        fp_all = (fp_merged[fp_merged["kepid"].isin(kepid_set)]
                  .sort_values(["sy_dist", "kepid", "koi_period"])
                  .reset_index(drop=True))
        fp_all["label"] = 0
        frames.append(fp_all)
        extras = len(fp_all) - len(nearest)
        reusadas = len(kepid_set & prefer_kepids)
        print(f"  FP KOIs: {len(fp_all)} filas ({len(nearest)} estrellas + {extras} extra "
              f"de multi-FP; {reusadas} ya descargadas)")

    # `remaining` cuenta ESTRELLAS, no filas: con multi-FP una estrella aporta varias.
    used_stars = set(frames[0]["kepid"]) if frames else set()
    remaining = n - len(used_stars)
    if remaining > 0:
        used = exclude_kepids | used_stars
        nonkoi = _rank(berger[~berger["kepid"].isin(used)]).head(remaining).reset_index(drop=True)
        nonkoi["label"] = 0
        # Sin KOI = sin kepoi_name; el preprocess_fold usa BLS para encontrar el período
        nonkoi["kepoi_name"] = pd.NA
        frames.append(nonkoi)
        print(f"  No-KOI complementarios: {len(nonkoi)} "
              f"({len(set(nonkoi['kepid']) & prefer_kepids)} ya descargadas)")

    return pd.concat(frames, ignore_index=True)


def downloaded_kepids() -> set:
    """KIC IDs que ya tienen curva en data/processed/ (KIC_<kepid>.csv)."""
    import re
    processed = os.path.join(RAW_DIR, "..", "processed")
    if not os.path.isdir(processed):
        return set()
    out = set()
    for f in os.listdir(processed):
        m = re.match(r"KIC_(\d+)", f)
        if m:
            out.add(int(m.group(1)))
    return out


def download_catalog(n: int = 100, sfilter: StellarFilter | None = None,
                     force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Punto de entrada principal. Descarga y guarda catálogos de positivos y negativos.
    Si los archivos en disco ya cubren >= n estrellas, los carga directamente.
    `force=True` regenera aunque el disco alcance (necesario al cambiar el filtro
    estelar, porque el conteo en disco no dice con qué filtro se generó).
    Retorna (positives_df, negatives_df).
    """
    sfilter = sfilter or StellarFilter()
    os.makedirs(RAW_DIR, exist_ok=True)
    pos_path = os.path.join(RAW_DIR, "labels_positive.csv")
    neg_path = os.path.join(RAW_DIR, "labels_negative.csv")

    if os.path.exists(pos_path) and os.path.exists(neg_path) and not force:
        pos_disk = pd.read_csv(pos_path)
        neg_disk = pd.read_csv(neg_path)
        # Contar ESTRELLAS, no filas: con multi-planeta una estrella aporta varias.
        n_pos, n_neg = pos_disk["kepid"].nunique(), neg_disk["kepid"].nunique()
        if n_pos >= n and n_neg >= n:
            print(f"Catálogos ya en disco ({n_pos} pos, {n_neg} neg estrellas), cargando...")
            return pos_disk, neg_disk
        print(f"Catálogos en disco tienen {n_pos}/{n_neg} estrellas; "
              f"se necesitan {n}. Regenerando...")

    # Catálogo de distancias Gaia
    berger = get_kepler_distances_berger(sfilter)

    # Planetas confirmados (cumulative)
    print("\nBuscando positivos (planetas confirmados)...")
    confirmed = get_all_confirmed_kepids(sfilter)

    # Todos los KOIs para excluirlos de negativos
    print("\nObteniendo lista completa de KOIs...")
    all_koi_ids = get_all_koi_kepids()

    print("\nObteniendo catálogo de binarias eclipsantes para excluir de negativos...")
    eb_ids = get_kepler_eb_kepids()

    print("\nObteniendo FALSE POSITIVE KOIs como negativos etiquetados...")
    fp_kois = get_false_positive_kepids(sfilter)

    ya = downloaded_kepids()
    if ya:
        print(f"\n{len(ya)} estrellas ya descargadas en data/processed — se priorizan "
              f"al seleccionar negativos.")

    print(f"\nCruzando con distancias Gaia y seleccionando hasta {n} estrellas por clase...")
    positives = build_positives(confirmed, berger, n=n)
    negatives = build_negatives(
        berger,
        exclude_kepids=all_koi_ids | eb_ids,
        n=n,
        fp_kois=fp_kois,
        eb_kepids=eb_ids,
        prefer_kepids=ya,
    )

    positives.to_csv(pos_path, index=False)
    negatives.to_csv(neg_path, index=False)

    return positives, negatives


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Descarga catálogos Kepler para NewWorlds")
    parser.add_argument("--n", type=int, default=100,
                        help="Número de estrellas por clase (default: 100)")
    parser.add_argument("--all-star-types", action="store_true",
                        help="Desactiva el filtro estelar tipo solar: cubre todos los tipos "
                             "espectrales (~1973 hosts confirmados en Kepler).")
    parser.add_argument("--force", action="store_true",
                        help="Regenera los catálogos aunque los de disco ya alcancen "
                             "(usar al cambiar el filtro estelar).")
    args = parser.parse_args()

    sfilter = StellarFilter.none() if args.all_star_types else StellarFilter()

    print("=" * 60)
    print("NewWorlds — Descarga de catálogos")
    print(f"Filtro: {sfilter.describe()} | hasta {args.n} estrellas por clase")
    print("=" * 60)

    pos, neg = download_catalog(n=args.n, sfilter=sfilter, force=args.force)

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
