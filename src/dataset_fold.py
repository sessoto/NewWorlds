"""
PyTorch Dataset para curvas de luz plegadas (data/folded/).
Las curvas ya tienen exactamente SEQ_LEN puntos, normalizadas robustamente.
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

FOLDED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "folded")

SEQ_LEN       = 200  # n_bins de la vista global (preprocess_fold.N_BINS)
SEQ_LEN_LOCAL = 61   # n_bins de la vista local (preprocess_fold.N_BINS_LOCAL)


def _transit_width_fraction(flux: np.ndarray) -> float:
    """Fracción de bins por debajo de la mitad de la profundidad del tránsito.
    Bajo (~0.005–0.05) = tránsito angosto (planeta). Alto (~0.07–0.30) = señal ancha (EB o variable)."""
    median = float(np.median(flux))
    depth = median - float(np.min(flux))
    if depth < 0.3:
        return 0.0
    threshold = median - depth / 2.0
    return float(np.mean(flux < threshold))


def _load_and_resample(path: str, target_len: int) -> np.ndarray:
    df = pd.read_csv(path)
    flux = df["flux"].values.astype(np.float32)
    if len(flux) != target_len:
        x = np.linspace(0, len(flux) - 1, target_len)
        flux = np.interp(x, np.arange(len(flux)), flux).astype(np.float32)
    return np.nan_to_num(flux, nan=0.0, posinf=0.0, neginf=0.0)


class FoldedTransitDataset(Dataset):
    """Dataset de curvas plegadas. Opcionalmente carga la vista local si
    los records tienen `path_local` y se pasa `load_local=True`.
    Cuando load_local=True, __getitem__ retorna (x_global, y, shape_feat, x_local)."""

    def __init__(self, records: list[dict], augment: bool = False,
                 load_local: bool = False):
        self.records    = records
        self.augment    = augment
        self.load_local = load_local

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        record = self.records[idx]
        flux   = _load_and_resample(record["path"], SEQ_LEN)

        if self.augment:
            flux = self._augment(flux)

        shape_feat = _transit_width_fraction(flux)

        x  = torch.tensor(flux).unsqueeze(-1)          # (SEQ_LEN, 1)
        y  = torch.tensor(record["label"], dtype=torch.float32)
        sf = torch.tensor(shape_feat, dtype=torch.float32)

        if not self.load_local:
            return x, y, sf

        # Vista local
        local_path = record.get("path_local")
        if local_path and os.path.exists(local_path):
            local = _load_and_resample(local_path, SEQ_LEN_LOCAL)
        else:
            # Fallback: zeros (sin vista local disponible). El collate_fn permite
            # batches mixtos, pero idealmente todos los records tienen path_local.
            local = np.zeros(SEQ_LEN_LOCAL, dtype=np.float32)

        if self.augment:
            # shift pequeño ±10% del largo (los tránsitos pueden no estar perfectamente centrados
            # cuando t0 proviene de BLS).
            max_shift = int(0.10 * SEQ_LEN_LOCAL)
            shift = np.random.randint(-max_shift, max_shift + 1)
            local = np.roll(local, shift).astype(np.float32)
            local = local + np.random.normal(0, 0.001, size=local.shape).astype(np.float32)

        x_local = torch.tensor(local).unsqueeze(-1)    # (SEQ_LEN_LOCAL, 1)
        return x, y, sf, x_local

    def _augment(self, flux: np.ndarray) -> np.ndarray:
        # Ruido pequeño (las curvas plegadas ya tienen señal limpia)
        flux = flux + np.random.normal(0, 0.001, size=flux.shape).astype(np.float32)
        # Rotación de fase ±10% (los tránsitos pueden no estar perfectamente centrados)
        max_shift = int(0.10 * len(flux))
        shift = np.random.randint(-max_shift, max_shift + 1)
        return np.roll(flux, shift).astype(np.float32)


def _group_stratified_split(records: list[dict], test_size: float, random_state: int):
    """
    Split por kepid (group) preservando estratificación por label.
    Garantiza que el mismo kepid nunca aparezca en train Y test (evita leakage
    cuando una estrella tiene múltiples planetas y los registros se duplican).

    Con multi-planeta, un mismo kepid puede tener muestras label=1 (CONFIRMED) y
    label=0 (FALSE POSITIVE). Para estratificar a nivel de kepid usamos max(label):
    cualquier kepid con al menos un CONFIRMED se trata como "kepid positivo" para
    el balanceo train/test. Los samples individuales conservan su label original
    durante el training.
    """
    df = pd.DataFrame(records)
    by_kepid = df.groupby("kic_id", as_index=False)["label"].max()
    train_kepids, test_kepids = train_test_split(
        by_kepid["kic_id"].tolist(),
        test_size=test_size,
        stratify=by_kepid["label"].tolist(),
        random_state=random_state,
    )
    test_set = set(test_kepids)
    train = [r for r in records if r["kic_id"] not in test_set]
    test  = [r for r in records if r["kic_id"] in test_set]
    return train, test


def build_datasets(index_df: pd.DataFrame, val_size: float = 0.15, test_size: float = 0.15,
                   load_local: bool = False):
    records = index_df.to_dict("records")

    train_val, test = _group_stratified_split(records, test_size=test_size, random_state=42)
    val_ratio = val_size / (1 - test_size)
    train, val      = _group_stratified_split(train_val, test_size=val_ratio, random_state=42)

    return (
        FoldedTransitDataset(train, augment=True,  load_local=load_local),
        FoldedTransitDataset(val,   augment=False, load_local=load_local),
        FoldedTransitDataset(test,  augment=False, load_local=load_local),
    )


def collate_fn(batch):
    """Collate compatible con o sin vista local — detecta longitud de tupla."""
    if len(batch[0]) == 4:
        xs, ys, sfs, locals_ = zip(*batch)
        return torch.stack(xs), torch.stack(ys), torch.stack(sfs), torch.stack(locals_)
    xs, ys, sfs = zip(*batch)
    return torch.stack(xs), torch.stack(ys), torch.stack(sfs)


def make_loaders(train_ds, val_ds, test_ds, batch_size: int = 16):
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              collate_fn=collate_fn, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            collate_fn=collate_fn, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             collate_fn=collate_fn, num_workers=0)
    return train_loader, val_loader, test_loader
