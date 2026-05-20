"""
Seeding global para reproducibilidad.

Llamar set_seed(n) al inicio de cualquier script que use aleatoriedad
(splits, augmentation, init de pesos, optimización estocástica).
"""

import os
import random
import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = False) -> None:
    """
    Fija semillas en: Python random, NumPy, PyTorch (CPU+CUDA), hash seed.

    Args:
        seed: valor entero para todas las fuentes de aleatoriedad.
        deterministic: si True, fuerza algoritmos deterministas en CUDA
                       (más lento pero 100% reproducible). Por defecto False
                       porque algunas operaciones LSTM no tienen variante
                       determinista y lanzarían error.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # use_deterministic_algorithms exige todos los ops; en LSTM puede fallar.
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass


if __name__ == "__main__":
    set_seed(42)
    print("seed=42 fijada. Test:")
    print(f"  random.random()   = {random.random():.6f}")
    print(f"  np.random.rand()  = {np.random.rand():.6f}")
    print(f"  torch.randn(1)    = {torch.randn(1).item():.6f}")
