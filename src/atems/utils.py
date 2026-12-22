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


def crop_mask(mask):
    """Full-size bool mask -> (tight crop, crop_box [x1, y1, x2, y2]); (None, None) if empty."""
    rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    if not len(rows):
        return None, None
    y1, y2, x1, x2 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    return mask[y1:y2, x1:x2].copy(), [int(x1), int(y1), int(x2), int(y2)]


def paste_mask(mask, crop_box, shape):
    """Inverse of crop_mask: the crop placed in an all-False image of `shape`."""
    full = np.zeros(shape, bool)
    if mask is not None:
        x1, y1, x2, y2 = crop_box
        full[y1:y2, x1:x2] = mask
    return full


def by_img_id(x, n, name='particles'):
    """
    Per-image results -> {img_id: entry}, dropping None entries. x is a
    SegResult with particle records (pp.seg_usamy), a list with one entry per
    image (n images) or a dict {img_id: entry}.
    """
    if type(x).__name__ == 'SegResult':
        x = (x.extra or {}).get('particles')
        if x is None:
            raise ValueError(f"{name}: the SegResult has no particle records "
                             "(extra['particles']); use one from pp.seg_usamy.")
    if isinstance(x, dict):
        return {int(k): v for k, v in x.items() if v is not None}
    x = list(x)
    if len(x) != n:
        raise ValueError(f'{name}: {len(x)} entries for {n} images (give one per img_id).')
    return {i: v for i, v in enumerate(x) if v is not None}


def per_image(x, n, name):
    """Broadcast a scalar (or None) to n items, or check a per-image list."""
    if x is None or np.isscalar(x):
        return [x] * n
    x = list(x)
    if len(x) != n:
        raise ValueError(f'{name} has {len(x)} entries but there are {n} images.')
    return x
