"""
Wrapper de tqdm robusto en Windows + Python 3.14.

Al importarse, tqdm (en tqdm/utils.py) ejecuta `colorama.init()` para envolver
stdout/stderr y traducir códigos ANSI a llamadas Win32. Bajo Python 3.14, el
StreamWrapper de colorama 0.4.6 falla al renderizar el progress bar con
`TypeError: __init__() should return None`, crasheando cualquier script con
tqdm (preprocess_fold.py, train_fold.py, etc.). El crash es en el display del
bar, no en el import — por eso `TQDM_DISABLE=1` lo evitaba.

`lightkurve` ya importa tqdm+colorama al cargarse, así que el stream puede
quedar envuelto antes de llegar a este módulo. Por eso aquí (1) deshacemos
cualquier wrapping previo con `deinit()` y (2) neutralizamos `init`/`reinit`
para que nadie lo vuelva a envolver. Windows 10/11 con terminal moderna maneja
ANSI nativamente, así que el bar sigue funcionando sin colorama.

Uso: `from progress import tqdm` en lugar de `from tqdm import tqdm`.
"""

import os

try:
    import colorama
    try:
        colorama.deinit()  # restaura stdout/stderr si tqdm ya los envolvió
    except Exception:
        pass
    _noop = lambda *args, **kwargs: None
    colorama.init = _noop
    if hasattr(colorama, "reinit"):
        colorama.reinit = _noop
except Exception:
    pass

from tqdm import tqdm as _tqdm

# Bajo Python 3.14, el thread monitor de tqdm (TMonitor) crashea periódicamente
# en `_weakrefset.copy()` con el mismo `TypeError: __init__() should return None`.
# En corridas largas ese crash repetido corrompe el estado del proceso y provoca
# fallos spurios aguas abajo (p.ej. pandas ArrowDtype al copiar un DataFrame).
# monitor_interval = 0 evita que ese thread llegue a arrancar. El bar sigue
# funcionando; solo se pierde el ajuste dinámico de refresco.
_tqdm.monitor_interval = 0

# Override manual: TQDM_DISABLE=1 sigue silenciando todas las barras.
_DISABLE = bool(os.environ.get("TQDM_DISABLE"))


def tqdm(*args, **kwargs):
    """tqdm con `disable` por defecto según TQDM_DISABLE."""
    kwargs.setdefault("disable", _DISABLE)
    return _tqdm(*args, **kwargs)


__all__ = ["tqdm"]
