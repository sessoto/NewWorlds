"""
FASE 1 del enfoque ciego: TLS multi-pico + pliegue. SIN torch (torch rompe el
multiprocessing de TLS en Windows: PermissionError WinError 5 al duplicar handles).

Para cada estrella positiva de test, TLS busca hasta 5 períodos SIN usar el catálogo
(find_tls_periods, igual que predict.py). Cada candidato se pliega (global+local) y
se GUARDA a disco. El catálogo se usa solo para etiquetar (¿coincide con un planeta
confirmado?). La clasificación con los modelos la hace la Fase 2 (experiment_tls_classify.py).

IDEMPOTENTE: un JSON por estrella en results/tls_blind/KIC_<kepid>.json. Salta las hechas.
Robusto: try/except por estrella y por pliegue.

Uso (por lotes, proceso fresco): TQDM_DISABLE=1 python src/experiment_tls_blind.py --limit 3
"""
import os
import sys
import json
import argparse
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import preprocess_fold as pf  # noqa: E402  (NO torch)

ROOT = os.path.join(os.path.dirname(__file__), "..")
RESULTS = os.path.join(ROOT, "results", "tls_blind")
PROCESSED = os.path.join(ROOT, "data", "processed")
FDIR = os.path.join(ROOT, "data", "folded_tls_blind")
FLOCAL = os.path.join(ROOT, "data", "folded_local_tls_blind")


def period_match(p_found, koi_periods, tol=0.02):
    """¿p_found coincide con algún período KOI (armónicos 1..3)? Retorna el KOI o None."""
    for pk in koi_periods:
        if pk is None or pk <= 0:
            continue
        for n in (1, 2, 3):
            for cand in (pk * n, pk / n):
                if abs(p_found - cand) / cand < tol:
                    return float(pk)
    return None


def process_star(kepid, conf_periods, fp_periods, use_threads):
    d = pd.read_csv(os.path.join(PROCESSED, f"KIC_{kepid}.csv"))
    t = d["time"].values.astype(np.float64)
    f = d["flux"].values.astype(np.float64)
    cands = pf.find_tls_periods(t, f, n_peaks=5, sde_min=7.0, use_threads=use_threads)
    if not cands:
        return {"kepid": kepid, "error": "TLS sin candidatos", "candidates": []}

    out = []
    for P, T0, dur, sde in cands:
        rec = {"period": P, "t0": T0, "duration": dur, "sde": sde}
        fname = f"KIC_{kepid}_p{P:.4f}_label1.csv"
        pg, pl = os.path.join(FDIR, fname), os.path.join(FLOCAL, fname)
        try:
            gok, lok = pf._process_row(t, f, P, T0, dur, pg, pl, fname)
            rec["fold_ok"] = bool(gok and lok)
            rec["fold_file"] = fname if (gok and lok) else None
            if not (gok and lok):
                rec["fold_error"] = f"global={gok} local={lok}"
        except Exception as e:
            rec["fold_ok"] = False
            rec["fold_file"] = None
            rec["fold_error"] = f"{type(e).__name__}: {e}"
        match_conf = period_match(P, conf_periods)
        rec["matched_confirmed"] = match_conf
        rec["matched_fp"] = period_match(P, fp_periods)
        rec["es_planeta_real"] = match_conf is not None
        out.append(rec)
    return {"kepid": kepid, "candidates": out}


def main(limit, use_threads):
    for d in (RESULTS, FDIR, FLOCAL):
        os.makedirs(d, exist_ok=True)
    todo = json.load(open(os.path.join(RESULTS, "_stars_todo.json")))
    cat = pd.read_csv(os.path.join(ROOT, "data", "raw", "labels_positive.csv"))
    catn = pd.read_csv(os.path.join(ROOT, "data", "raw", "labels_negative.csv"))
    conf_by = cat.groupby("kepid")["koi_period"].apply(list).to_dict()
    fp_by = catn.groupby("kepid")["koi_period"].apply(list).to_dict()

    pending = [k for k in todo if not os.path.exists(os.path.join(RESULTS, f"KIC_{k}.json"))]
    print(f"pendientes: {len(pending)} / {len(todo)}  |  procesando hasta {limit}", flush=True)

    done = 0
    for kepid in pending[:limit]:
        try:
            res = process_star(kepid, conf_by.get(kepid, []), fp_by.get(kepid, []), use_threads)
        except Exception as e:
            res = {"kepid": kepid, "error": f"{type(e).__name__}: {e}", "candidates": []}
        tmp = os.path.join(RESULTS, f"KIC_{kepid}.json.tmp")
        json.dump(res, open(tmp, "w"), indent=1, default=str)
        os.replace(tmp, os.path.join(RESULTS, f"KIC_{kepid}.json"))
        done += 1
        nreal = sum(c.get("es_planeta_real") for c in res.get("candidates", []))
        print(f"  KIC {kepid}: {len(res.get('candidates', []))} candidatos TLS, "
              f"{nreal} planeta(s) real(es){' | ' + res['error'] if res.get('error') else ''}", flush=True)
    print(f"lote completo: {done} estrellas", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=3)
    ap.add_argument("--threads", type=int, default=None,
                    help="Threads de TLS. 1 = single-thread robusto (sin multiprocessing). "
                         "Omitir = todos (rápido, frágil en Windows).")
    args = ap.parse_args()
    main(args.limit, args.threads)
