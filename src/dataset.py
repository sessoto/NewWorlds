"""
PyTorch Dataset para curvas de luz procesadas.
Todas las curvas se remuestrean a SEQ_LEN puntos mediante interpolación
lineal, preservando la forma completa de la serie temporal sin truncar.
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")

# Longitud fija para todas las secuencias después del remuestreo.
# Kepler long-cadence tiene ~65k puntos en 4 años; con SEQ_LEN=4000 cada
# punto representa ~8 horas, suficiente para resolver tránsitos de 2-12 h.
SEQ_LEN = 4000


def resample(flux: np.ndarray, target: int = SEQ_LEN) -> np.ndarray:
    """Remuestrea flux a exactamente `target` puntos por interpolación lineal."""
    if len(flux) == target:
        return flux.astype(np.float32)
    idx_orig = np.linspace(0, len(flux) - 1, len(flux))
    idx_new = np.linspace(0, len(flux) - 1, target)
    return np.interp(idx_new, idx_orig, flux).astype(np.float32)


class TransitDataset(Dataset):
    def __init__(self, records: list[dict], augment: bool = False):
        self.records = records
        self.augment = augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        record = self.records[idx]
        df = pd.read_csv(record["path"])
        flux = df["flux"].values.astype(np.float32)

        # Remuestrear al tamaño fijo (preserva la curva completa)
        flux = resample(flux, SEQ_LEN)

        if self.augment:
            flux = self._augment(flux)

        x = torch.tensor(flux).unsqueeze(-1)          # (SEQ_LEN, 1)
        y = torch.tensor(record["label"], dtype=torch.float32)
        return x, y

    def _augment(self, flux: np.ndarray) -> np.ndarray:
        # 1. Ruido gaussiano (σ proporcional al rango)
        std = max(flux.std(), 1e-6)
        flux = flux + np.random.normal(0, 0.003 * std, size=flux.shape).astype(np.float32)
        # 2. Escala de flujo global (±3%)
        flux = flux * np.float32(np.random.uniform(0.97, 1.03))
        # 3. Dropout de segmento: 5% de puntos → media local
        mask = np.random.rand(len(flux)) < 0.05
        if mask.any():
            flux = flux.copy()
            flux[mask] = flux.mean()
        # 4. Inversión temporal (los tránsitos son aproximadamente simétricos)
        if np.random.rand() < 0.5:
            flux = flux[::-1].copy()
        # 5. Shift circular (el tránsito puede aparecer en cualquier fase)
        shift = np.random.randint(-400, 400)
        return np.roll(flux, shift).astype(np.float32)


def build_datasets(index_df: pd.DataFrame, val_size: float = 0.15, test_size: float = 0.15):
    records = index_df.to_dict("records")
    labels = index_df["label"].tolist()

    train_val, test = train_test_split(records, test_size=test_size, stratify=labels, random_state=42)
    labels_tv = [r["label"] for r in train_val]
    val_ratio = val_size / (1 - test_size)
    train, val = train_test_split(train_val, test_size=val_ratio, stratify=labels_tv, random_state=42)

    return (
        TransitDataset(train, augment=True),
        TransitDataset(val, augment=False),
        TransitDataset(test, augment=False),
    )


def collate_fn(batch):
    xs, ys = zip(*batch)
    return torch.stack(xs), torch.stack(ys)


def make_loaders(train_ds, val_ds, test_ds, batch_size: int = 16):
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              collate_fn=collate_fn, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            collate_fn=collate_fn, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             collate_fn=collate_fn, num_workers=0)
    return train_loader, val_loader, test_loader
