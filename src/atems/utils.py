"""Small helpers shared across subpackages (no plotting or heavy imports)."""

import numpy as np


def as_list(x):
    """
    Image collection -> list. A 2D array or HxWx3/4 array is one image.
    A SegResult gives its binary masks.
    """
    if x is None:
        return None
    if type(x).__name__ == 'SegResult':
        return list(x.binary)
    if isinstance(x, np.ndarray):
        if x.ndim == 2 or (x.ndim == 3 and x.shape[-1] in (3, 4)):
            return [x]
        return list(x)
    if isinstance(x, (list, tuple)):
        return list(x)
    return [x]


def per_image(x, n, name):
    """Broadcast a scalar (or None) to n items, or check a per-image list."""
    if x is None or np.isscalar(x):
        return [x] * n
    x = list(x)
    if len(x) != n:
        raise ValueError(f'{name} has {len(x)} entries but there are {n} images.')
    return x
