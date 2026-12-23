"""Small helpers shared across subpackages (no plotting or heavy imports)."""

import os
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
    for the list to be saved with pickle. fnames: source file of each item
    (optional; see ImageList).
    """

    def __init__(self, loader, n, cache=4, fnames=None):
        self.loader, self.n, self.cache = loader, int(n), int(cache)
        self.fnames = None if fnames is None else list(fnames)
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
        return {'loader': self.loader, 'n': self.n, 'cache': self.cache, 'fnames': self.fnames}

    def __setstate__(self, state):
        self.__init__(**state)  # pickles from before fnames: fnames=None

    def __repr__(self):
        return f'LazyList({self.n} items, loaded on access)'


def _apply(func, items, i):
    return func(items[i])


def lazy_map(func, items, cache=4, fnames=None):
    """LazyList of func(item) for each item (e.g. a reader over file paths)."""
    return LazyList(partial(_apply, func, list(items)), len(items), cache=cache, fnames=fnames)


class ImageList(list):
    """
    A list of images that also holds the file each one came from (.fnames), as
    the loaders return it. The seg_* methods copy the names to their SegResult,
    and agg.Aggs uses them to match masks to images by name. Slicing or building
    a new list gives a plain list without names, which is matched by position.
    """

    def __init__(self, items=(), fnames=None):
        super().__init__(items)
        self.fnames = None if fnames is None else list(fnames)


def with_names(imgs, fnames):
    """imgs with their file names attached (an ImageList, or the LazyList itself)."""
    if fnames is None:
        return imgs
    if isinstance(imgs, LazyList):
        imgs.fnames = list(fnames)
        return imgs
    return ImageList(imgs, fnames)


def names_of(x):
    """File names carried by an image list or SegResult (.fnames), or None if absent or incomplete."""
    f = getattr(x, 'fnames', None)
    if f is None or isinstance(x, tuple):  # (an ImageSet's fnames are not names of its fields)
        return None
    f = list(f)
    return f if len(f) == len(x) and all(f) else None


def _name_keys(fnames, how):
    if how == 'path':
        return [os.path.normcase(os.path.abspath(str(f))) for f in fnames]
    return [os.path.normcase(os.path.splitext(os.path.basename(str(f)))[0]) for f in fnames]


class NameMismatchWarning(UserWarning):
    """File names could not be matched; entries were paired by position instead."""


_PKG_DIR = os.path.dirname(os.path.abspath(__file__))


def warn_user(msg, category=UserWarning):
    """Warn at the first caller outside atems (Python 3.12+), else one level up."""
    import sys
    import warnings
    if sys.version_info >= (3, 12):
        warnings.warn(msg, category, skip_file_prefixes=(_PKG_DIR,))
    else:
        warnings.warn(msg, category, stacklevel=3)


def _examples(names, k=5):
    out = [os.path.basename(f) for f in names[:k]]
    return ', '.join(out) + (f', ... ({len(names)} in all)' if len(names) > k else '')


def _repeats(keys, names):
    seen, rep = {}, []
    for k, f in zip(keys, names):
        if k in seen:
            rep += [seen[k], f] if seen[k] not in rep else [f]
        seen.setdefault(k, f)
    return rep


def match_names(want, have, what='images'):
    """
    Position in `have` of each file name in `want`, matched by full path, else
    by file stem (name without folder or extension; case-insensitive on
    Windows). None if `have` already lists `want` in order.

    If the names cannot be matched (a name in `want` is missing from `have`,
    or a stem repeats and the full paths differ), a NameMismatchWarning says
    which names and None is returned, so the caller pairs by position (the
    behaviour without names).
    """
    want, have = [str(f) for f in want], [str(f) for f in have]
    if want == have:
        return None
    for how in ('path', 'stem'):
        w, h = _name_keys(want, how), _name_keys(have, how)
        pos = {k: i for i, k in enumerate(h)}
        if len(pos) == len(h) and len(set(w)) == len(w) and all(k in pos for k in w):
            idx = [pos[k] for k in w]
            return None if idx == list(range(len(have))) else idx
    w, h = _name_keys(want, 'stem'), _name_keys(have, 'stem')
    hs, ws = set(h), set(w)
    missing = [f for f, k in zip(want, w) if k not in hs]
    unused = [f for f, k in zip(have, h) if k not in ws]
    lines = [f'{what}: could not match {len(want)} image name(s) to {len(have)} entries '
             'by file name (full path, else file stem).']
    if missing:
        lines.append(f'  No entry for {len(missing)}: {_examples(missing)}.')
    if unused and missing:
        lines.append(f'  Entries with names not among the images ({len(unused)}): {_examples(unused)}.')
    rep_w, rep_h = _repeats(w, want), _repeats(h, have)
    if rep_w or rep_h:
        lines.append(f'  File names repeat in different folders: {_examples(rep_w or rep_h)}.')
    if len(want) == len(have):
        lines.append('  Pairing them by position instead (as without names); check that both '
                     'lists are in the same order.')
    else:
        lines.append(f'  Pairing by position instead, but the counts differ ({len(want)} vs '
                     f'{len(have)}), so that may fail.')
    warn_user('\n'.join(lines), NameMismatchWarning)
    return None


def _taken(items, idx, i):
    return items[idx[i]]


def take(items, idx):
    """items[idx[0]], items[idx[1]], ...; lazy for a LazyList; items itself if idx is None."""
    if idx is None:
        return items
    if isinstance(items, LazyList):
        return LazyList(partial(_taken, items, list(idx)), len(idx), cache=0)
    return [items[i] for i in idx]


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


def by_img_id(x, n, name='particles', *, image_ids=None, fnames=None, field='particles'):
    """
    Per-image results -> {img_id: entry}, dropping None entries. x is one of:

      SegResult  its particle records (pp.seg_usamy; field='detections': its
                 .detections). Matched to fnames by file name if both have
                 names (it may then cover only some of the images), else by
                 position.
      dict       {img_id: entry} (int keys) or {image_id: entry} (str keys,
                 image_ids or file stems; unknown ones are skipped with a
                 NameMismatchWarning).
      list       one entry per image (n images), by position.
    """
    if type(x).__name__ == 'SegResult':
        src = names_of(x)
        x = x.detections if field == 'detections' else (x.extra or {}).get('particles')
        if x is None:
            raise ValueError(f"{name}: the SegResult has no particle records "
                             "(extra['particles']); use one from pp.seg_usamy."
                             if field != 'detections' else f'{name}: the SegResult has no detections.')
        if src is not None and fnames is not None and all(fnames):
            pos = match_names(src, fnames, name)  # SegResult entry -> img_id
            if pos is not None:
                return {p: v for p, v in zip(pos, x) if v is not None}
    if isinstance(x, dict):
        out, unknown = {}, []
        for k, v in x.items():
            p = _key_pos(k, image_ids, fnames)
            if p is None:
                unknown.append(str(k))
            elif v is not None:
                out[p] = v
        if unknown:
            ids = list(image_ids or [])
            warn_user(f'{name}: {len(unknown)} key(s) match no image_id or file name and were '
                      f'skipped: {_examples(unknown)}.'
                      + (f'\n  Known image_ids: {_examples(ids)}.' if ids else ''),
                      NameMismatchWarning)
        return out
    x = list(x)
    if len(x) != n:
        raise ValueError(f'{name}: {len(x)} entries for {n} images (give one per img_id).')
    return {i: v for i, v in enumerate(x) if v is not None}


def _key_pos(k, image_ids, fnames):
    """A dict key -> img_id: ints are positions, strings are image_ids or file stems (None if unknown)."""
    if not isinstance(k, str):
        return int(k)
    ids = list(image_ids or [])
    if k in ids:
        return ids.index(k)
    stems = _name_keys([f or '' for f in fnames or []], 'stem')
    key = _name_keys([k], 'stem')[0]
    return stems.index(key) if stems.count(key) == 1 else None


def per_image(x, n, name):
    """Broadcast a scalar (or None) to n items, or check a per-image list."""
    if x is None or np.isscalar(x):
        return [x] * n
    x = list(x)
    if len(x) != n:
        raise ValueError(f'{name} has {len(x)} entries but there are {n} images.')
    return x
