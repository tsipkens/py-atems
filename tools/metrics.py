"""Comparisons between binary masks and other small numeric utilities."""

import numpy as np
import cv2


class Indexer:
    """Callable that picks fixed indices from a list: Indexer([1, 3])(arr)."""

    def __init__(self, idx):
        self.idx = idx

    def __call__(self, arr):
        return [arr[ii] for ii in self.idx]


def pcf(img_binary, v=None, ns=1e5, rng=None):
    """
    Monte Carlo pair correlation function of a binary image.
    Returns (g, v) with v the distances in pixels.

    CHANGED: uses numpy's Generator (`rng` = seed for reproducible results)
    instead of the legacy global np.random state; results are statistically
    equivalent but not identical draw-for-draw.
    """
    rng = np.random.default_rng(rng)
    ns = int(ns)
    if v is None or np.isscalar(v) or len(v) == 0:
        maxd = 4 * v if (v is not None and np.isscalar(v)) else min(img_binary.shape) / 4
        v = np.logspace(0, np.log10(maxd), 50)

    row, col = np.nonzero(img_binary)
    g = np.zeros(len(v))
    for ii, d in enumerate(v):
        ri = rng.integers(0, len(row), size=ns)
        theta = 2 * np.pi * rng.random(ns)
        r2 = row[ri] + np.round(d * np.cos(theta)).astype(int)
        c2 = col[ri] + np.round(d * np.sin(theta)).astype(int)
        out = (r2 < 1) | (r2 >= img_binary.shape[0]) | (c2 < 1) | (c2 >= img_binary.shape[1])
        g[ii] = np.sum(img_binary[r2[~out], c2[~out]]) / ns
    return g, v


def iou(imgs_binary1, imgs_binary2):
    """Pooled intersection over union and per-image IoUs."""
    inter = np.array([np.logical_and(a, b).sum() for a, b in zip(imgs_binary1, imgs_binary2)])
    union = np.array([np.logical_or(a, b).sum() for a, b in zip(imgs_binary1, imgs_binary2)])
    ious = np.divide(inter, union, out=np.zeros(len(inter)), where=union > 0)
    return (inter.sum() / union.sum() if union.sum() > 0 else 0), ious


def compare_count(imgs_binary1, imgs_binary2):
    """Difference in the number of connected components (incl. background)."""
    count = lambda b: cv2.connectedComponents(np.ascontiguousarray(b, dtype=np.uint8))[0]
    n1 = sum(count(b) for b in imgs_binary1)
    n2 = sum(count(b) for b in imgs_binary2)
    return n1 - n2, n1, n2
