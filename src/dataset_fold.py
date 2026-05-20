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

SEQ_LEN = 200  # n_bins en preprocess_fold.py


def _transit_width_fraction(flux: np.ndarray) -> float:
    """Fracción de bins por debajo de la mitad de la profundidad del tránsito.
    Bajo (~0.005–0.05) = tránsito angosto (planeta). Alto (~0.07–0.30) = señal ancha (EB o variable)."""
    median = float(np.median(flux))
    depth = median - float(np.min(flux))
    if depth < 0.3:
        return 0.0
    threshold = median - depth / 2.0
    return float(np.mean(flux < threshold))


class FoldedTransitDataset(Dataset):
    def __init__(self, records: list[dict], augment: bool = False):
        self.records = records
        self.augment = augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        record = self.records[idx]
        df = pd.read_csv(record["path"])
        flux = df["flux"].values.astype(np.float32)

        # Asegurar longitud fija
        if len(flux) != SEQ_LEN:
            x = np.linspace(0, len(flux) - 1, SEQ_LEN)
            flux = np.interp(x, np.arange(len(flux)), flux).astype(np.float32)

        # Reemplazar NaN/inf si quedan
        flux = np.nan_to_num(flux, nan=0.0, posinf=0.0, neginf=0.0)

        if self.augment:
            flux = self._augment(flux)

        shape_feat = _transit_width_fraction(flux)

        x = torch.tensor(flux).unsqueeze(-1)          # (SEQ_LEN, 1)
        y = torch.tensor(record["label"], dtype=torch.float32)
        sf = torch.tensor(shape_feat, dtype=torch.float32)
        return x, y, sf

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
    """
    df = pd.DataFrame(records)
    # Asumimos label consistente por kepid (cada estrella es 0 o 1, no ambas).
    by_kepid = df.groupby("kic_id", as_index=False)["label"].first()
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


def build_datasets(index_df: pd.DataFrame, val_size: float = 0.15, test_size: float = 0.15):
    records = index_df.to_dict("records")

    train_val, test = _group_stratified_split(records, test_size=test_size, random_state=42)
    val_ratio = val_size / (1 - test_size)
    train, val      = _group_stratified_split(train_val, test_size=val_ratio, random_state=42)

    return (
        FoldedTransitDataset(train, augment=True),
        FoldedTransitDataset(val, augment=False),
        FoldedTransitDataset(test, augment=False),
    )


def collate_fn(batch):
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
