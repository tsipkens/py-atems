"""
Image/mask loading, normalization to 8-bit, encoding, and a disk cache.

Sources can be file paths (TIFF/PNG/JPG/NPY) or numpy arrays. Cache keys are
derived from (path, mtime, size) for files and from a content hash for arrays,
so stale entries are never served after a file or array changes.
"""
import hashlib
import io
import os
import threading

import numpy as np
from PIL import Image

from ..tools.colors import PALETTE as LABEL_COLORS, PALETTE_RGB

PREVIEW_WIDTH = 1000
THUMB_WIDTH = 160
JPEG_QUALITY = 85
JPEG_QUALITY_FULL = 92


# -- reading ----------------------------------------------------------------
def read_array(src):
    """Return a numpy array for a path or array-like (first page of multi-page TIFFs)."""
    if isinstance(src, (str, os.PathLike)):
        fn = os.fspath(src)
        ext = os.path.splitext(fn)[1].lower()
        if ext in ('.tif', '.tiff'):
            try:
                import tifffile
            except ImportError:  # OpenCV is an atems dependency; tifffile is optional
                import cv2
                a = cv2.imread(fn, cv2.IMREAD_UNCHANGED)
                if a is None:
                    raise OSError(f'Could not read {fn}')
                return a[..., ::-1] if a.ndim == 3 else a
            with tifffile.TiffFile(fn) as t:
                return t.pages[0].asarray()
        if ext == '.npy':
            return np.load(fn)
        with Image.open(fn) as im:
            return np.asarray(im)
    return np.asarray(src)


def source_key(src, kind):
    """Stable cache key for a source (path+mtime+size, or content hash)."""
    h = hashlib.blake2b(digest_size=10)
    h.update(kind.encode())
    if src is None:
        h.update(b'none')
    elif isinstance(src, (str, os.PathLike)):
        fn = os.path.abspath(os.fspath(src))
        st = os.stat(fn)
        h.update(f'{fn}|{st.st_mtime_ns}|{st.st_size}'.encode())
    else:
        a = np.ascontiguousarray(src)
        h.update(f'{a.shape}|{a.dtype}'.encode())
        h.update(memoryview(a).cast('B'))
    return h.hexdigest()


# -- images ------------------------------------------------------------------
def to_uint8(a):
    """Normalize any image array to uint8 (gray HxW or RGB HxWx3)."""
    a = np.asarray(a)
    if a.ndim == 3 and a.shape[-1] not in (3, 4):  # e.g. pages/channels first
        a = a[0]
    if a.ndim == 3 and a.shape[-1] == 4:
        a = a[..., :3]
    if a.dtype == np.uint8:
        return np.ascontiguousarray(a)
    if a.dtype == bool:
        return a.astype(np.uint8) * 255
    f = a.astype(np.float32)
    finite = np.isfinite(f)
    if not finite.all():
        f = np.where(finite, f, 0)
    lo, hi = np.percentile(f[finite] if not finite.all() else f, (0.5, 99.5))
    if hi <= lo:
        hi = lo + 1
    return np.clip((f - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)


def resize_to_width(im, width, resample):
    if width is None or im.width <= width:
        return im
    h = max(1, round(im.height * width / im.width))
    return im.resize((width, h), resample)


def encode_image(a8, width):
    im = Image.fromarray(a8)
    im = resize_to_width(im, width, Image.Resampling.LANCZOS if width and width < 400
                         else Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, 'JPEG', quality=JPEG_QUALITY_FULL if width is None else JPEG_QUALITY)
    return buf.getvalue()


# -- masks -------------------------------------------------------------------
N_INDEX = 250  # label indices 1..250; a multiple of len(LABEL_COLORS), so colours cycle evenly


def _palette():
    """Index 0 transparent black; index i >= 1 = LABEL_COLORS[(i - 1) % 10], so binary
    masks (index 1) and label k get the same colours as in the static figures.
    CHANGED: previously red for binary masks and 255 golden-ratio HSV hues."""
    pal = np.zeros((256, 3), np.uint8)
    for i in range(1, N_INDEX + 1):
        pal[i] = PALETTE_RGB[(i - 1) % len(PALETTE_RGB)]
    return pal


PALETTE = _palette()
# Part of the mask cache keys (disk and browser), so a new palette is not served from old PNGs.
PALETTE_TAG = hashlib.blake2b(PALETTE.tobytes(), digest_size=4).hexdigest()


def mask_to_index(m):
    """Mask (bool, binary, or integer labels) -> uint8 index image, 0 = background.

    Binary masks map to 1 (single colour). Label images map label k to
    1 + (k-1) % N_INDEX, so more than N_INDEX labels cycle colours.
    """
    m = np.asarray(m)
    if m.ndim == 3:  # RGB(A) mask file: any non-zero channel is foreground
        m = m[..., :3].any(axis=-1) if m.shape[-1] in (3, 4) else m[0]
    if m.dtype == bool:
        return m.astype(np.uint8)
    if np.issubdtype(m.dtype, np.floating):
        m = np.rint(np.nan_to_num(m)).astype(np.int64)
    vals = np.unique(m)
    if len(vals) <= 2:  # binary (0/1, 0/255, ...)
        return (m > vals.min()).astype(np.uint8) if len(vals) == 2 else \
            (m != 0).astype(np.uint8)
    m = m.astype(np.int64)
    out = np.zeros(m.shape, np.uint8)
    fg = m > 0
    out[fg] = (1 + (m[fg] - 1) % N_INDEX).astype(np.uint8)
    return out


def _palette_png(idx):
    idx = np.ascontiguousarray(idx, dtype=np.uint8)
    im = Image.frombytes('P', (idx.shape[1], idx.shape[0]), idx.tobytes())
    im.putpalette(PALETTE.ravel().tolist())
    buf = io.BytesIO()
    im.save(buf, 'PNG', transparency=0, optimize=False, compress_level=6)
    return buf.getvalue()


def _index_at_width(m, width):
    idx = mask_to_index(m)
    if width is None or idx.shape[1] <= width:
        return idx
    h = max(1, round(idx.shape[0] * width / idx.shape[1]))
    return np.asarray(Image.fromarray(idx).resize((width, h), Image.Resampling.NEAREST))


def encode_mask(m, width):
    return _palette_png(_index_at_width(m, width))


def encode_outline(m, width, thickness=2):
    """Palette PNG of the inner boundary (thickness px) of each mask region, in its
    fill colour. Touching regions each get their own outline."""
    import cv2
    idx = _index_at_width(m, width)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * thickness + 1, 2 * thickness + 1))
    edge = (cv2.erode(idx, k, borderType=cv2.BORDER_REPLICATE) != idx) | \
           (cv2.dilate(idx, k, borderType=cv2.BORDER_REPLICATE) != idx)
    return _palette_png(np.where(edge & (idx > 0), idx, 0))


# -- disk cache --------------------------------------------------------------
class DiskCache:
    """Bytes cache on disk with per-key locks (avoids duplicate work)."""

    def __init__(self, root):
        self.root = root
        os.makedirs(root, exist_ok=True)
        self._locks = {}
        self._guard = threading.Lock()

    def _lock(self, key):
        with self._guard:
            return self._locks.setdefault(key, threading.Lock())

    def path(self, key, ext):
        return os.path.join(self.root, key[:2], f'{key}.{ext}')

    def get_or_make(self, key, ext, make):
        fn = self.path(key, ext)
        if os.path.exists(fn):
            return fn
        with self._lock(key + ext):
            if os.path.exists(fn):
                return fn
            data = make()
            os.makedirs(os.path.dirname(fn), exist_ok=True)
            tmp = f'{fn}.{threading.get_ident()}.tmp'
            with open(tmp, 'wb') as f:
                f.write(data)
            os.replace(tmp, fn)
            return fn
