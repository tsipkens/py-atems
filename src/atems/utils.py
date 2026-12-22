"""Small helpers shared across subpackages (no plotting or heavy imports)."""

import threading
from collections import OrderedDict
from collections.abc import Sequence
from functools import partial

import numpy as np


class LazyList(Sequence):
    """
    Read-only list whose item i is made by loader(i) on first access (e.g. read
    from disk or computed from another list); the last `cache` items are kept.
    Works wherever a list of images is expected (len, indexing, iteration).
    The loader must be picklable (a module-level function or functools.partial)
    for the list to be saved with pickle.
    """

    def __init__(self, loader, n, cache=4):
        self.loader, self.n, self.cache = loader, int(n), int(cache)
        self._items, self._lock = OrderedDict(), threading.Lock()

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(self.n)[i]]
        i = range(self.n)[i]  # bounds check, negative indices
        with self._lock:
            if i in self._items:
                self._items.move_to_end(i)
                return self._items[i]
        x = self.loader(i)
        if self.cache:
            with self._lock:
                self._items[i] = x
                while len(self._items) > self.cache:
                    self._items.popitem(last=False)
        return x

    def __getstate__(self):  # drop the cache and lock when pickling
        return {'loader': self.loader, 'n': self.n, 'cache': self.cache}

    def __setstate__(self, state):
        self.__init__(**state)

    def __repr__(self):
        return f'LazyList({self.n} items, loaded on access)'


def _apply(func, items, i):
    return func(items[i])


def lazy_map(func, items, cache=4):
    """LazyList of func(item) for each item (e.g. a reader over file paths)."""
    return LazyList(partial(_apply, func, list(items)), len(items), cache=cache)


def _chained(lists, offsets, i):
    k = int(np.searchsorted(offsets, i, side='right')) - 1
    return lists[k][i - offsets[k]]


def concat_lists(lists):
    """Join lists end to end; a LazyList if any of them is lazy (nothing is loaded)."""
    if not any(isinstance(x, LazyList) for x in lists):
        return [v for x in lists for v in x]
    offsets = np.cumsum([0] + [len(x) for x in lists[:-1]])
    return LazyList(partial(_chained, list(lists), offsets), sum(len(x) for x in lists), cache=0)


def as_list(x):
    """
    Image collection -> list. A 2D array or HxWx3/4 array is one image.
    A SegResult gives its binary masks; a LazyList is returned as is.
    """
    if x is None:
        return None
    if isinstance(x, LazyList):
        return x
    if type(x).__name__ == 'SegResult':
        return x.binary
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
