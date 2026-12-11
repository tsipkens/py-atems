"""
Shape metrics for aggregate masks.

`measure_labels` computes every per-aggregate quantity used by agg.Aggs from
an integer label image. Moments are vectorised over all labels at once; the
remaining contour-based quantities use OpenCV on each aggregate's bounding
box only.
"""

import math

import numpy as np
import cv2
from scipy import ndimage

BOX_SIZES = (2, 4, 6, 8)


def box_counting(img_binary, box_sizes=BOX_SIZES):
    """
    Fractal dimension (Df) of a binary mask by box counting.

    Uses the mask exactly as given (typically cropped to its bounding box);
    returns NaN for masks smaller than 10 px in either direction.
    """
    img_binary = np.asarray(img_binary, dtype=bool)
    h, w = img_binary.shape
    if min(h, w) < 10:
        return np.nan
    counts = []
    for b in box_sizes:
        sub = img_binary[:h // b * b, :w // b * b]
        counts.append(sub.reshape(h // b, b, w // b, b).any(axis=(1, 3)).sum())
    counts = np.asarray(counts)
    if np.any(counts == 0):
        return np.nan
    return float(-np.polyfit(np.log(box_sizes), np.log(counts), 1)[0])


def gyration(img_binary, pixsize=1.0):
    """Radius of gyration [pixsize units] (also returns pixel coordinates)."""
    xpos, ypos = np.nonzero(img_binary)
    r2 = (xpos - xpos.mean()) ** 2 + (ypos - ypos.mean()) ** 2
    return np.sqrt(r2.mean()) * pixsize, xpos, ypos


def get_perimeter2(img_binary):
    """Legacy perimeter: connect midpoints of the first skimage contour."""
    from skimage import measure
    contours = measure.find_contours(img_binary, 0.5)
    if not contours:
        return 0.0
    x, y = contours[0][:, 1], contours[0][:, 0]
    edges = np.cumsum(np.concatenate(([1], (x[1:] != x[:-1]) & (y[1:] != y[:-1])))) - 1
    if (x[0] == x[-1]) or (y[0] == y[-1]):
        edges[edges == edges[-1]] = 1
    xx = np.bincount(edges, weights=x) / np.bincount(edges)
    yy = np.bincount(edges, weights=y) / np.bincount(edges)
    return float(np.sum(np.hypot(xx - np.roll(xx, -1), yy - np.roll(yy, -1))))


def _lattice_points_in_hull(hull):
    """Number of pixel centres inside or on a convex hull with integer vertices (Pick)."""
    h = hull.reshape(-1, 2).astype(np.int64)
    if len(h) == 1:
        return 1.0
    d = np.abs(np.diff(np.vstack([h, h[:1]]), axis=0))
    boundary = np.gcd(d[:, 0], d[:, 1]).sum()
    if len(h) == 2:
        return boundary / 2 + 1.0  # segment: there and back
    area = abs(cv2.contourArea(h.reshape(-1, 1, 2).astype(np.int32)))
    return area + boundary / 2 + 1.0


def measure_labels(labels, pixsize=1.0):
    """
    Measure every non-zero label in an integer label image.

    Returns a dict of 1D arrays (one entry per label 1..N, in order).
    Lengths are in units of pixsize (nm), areas in pixsize^2, coordinates in px.

    Definitions (CHANGED relative to the previous Aggs/analyze_binary, see
    docs/CHANGES.md):
      perimeter  = length of the outer contour through boundary-pixel centres
                   + pi (Steiner correction for the half-pixel inset); outer
                   boundary only. Previously max(dilation count, skimage
                   midpoint contour).
      solidity   = area / (number of pixel centres inside the convex hull of
                   the pixel centres). Previously skimage's convex image.
      feret_diameter_max = max distance between hull vertices + 1 px.
      encl_r     = minimum enclosing circle of the pixel centres + 0.5 px.
                   Previously measured from the hull's bounding-box centre
                   (overestimated radius, underestimated sphericity).
      Rg, da, major/minor axes, eccentricity: unchanged (exact moments).
    """
    labels = np.asarray(labels)
    n = int(labels.max()) if labels.size else 0
    if n == 0:
        return {}

    # -- Moments for all labels at once (object pixels only) --------------
    flat = np.flatnonzero(labels)
    lab = labels.ravel()[flat].astype(np.int64)
    r, c = np.divmod(flat, labels.shape[1])
    r = r.astype(float)
    c = c.astype(float)
    area = np.bincount(lab, minlength=n + 1)[1:].astype(float)
    with np.errstate(invalid='ignore', divide='ignore'):
        cy = np.bincount(lab, r, n + 1)[1:] / area
        cx = np.bincount(lab, c, n + 1)[1:] / area
        dr, dc = r - cy[lab - 1], c - cx[lab - 1]
        mrr = np.bincount(lab, dr * dr, n + 1)[1:] / area
        mcc = np.bincount(lab, dc * dc, n + 1)[1:] / area
        mrc = np.bincount(lab, dr * dc, n + 1)[1:] / area
        half_tr = (mrr + mcc) / 2
        disc = np.sqrt(((mrr - mcc) / 2) ** 2 + mrc ** 2)
        l1, l2 = half_tr + disc, np.maximum(half_tr - disc, 0)
        major, minor = 4 * np.sqrt(l1), 4 * np.sqrt(l2)
        ecc = np.where(l1 > 0, np.sqrt(1 - l2 / l1), 0.0)
        Rg = np.sqrt(mrr + mcc)

    # -- Contour-based quantities per label (bounding box only) ------------
    slices = ndimage.find_objects(labels.astype(np.int32, copy=False)
                                  if labels.dtype.kind not in 'iu' else labels)
    keys = ('r0', 'c0', 'r1', 'c1', 'perimeter_px', 'convex_px', 'feret_px',
            'encl_cx', 'encl_cy', 'encl_r', 'Df')
    out = {k: np.full(n, np.nan) for k in keys}
    for k, sl in enumerate(slices[:n]):
        if sl is None:
            continue
        m = (labels[sl] == k + 1).astype(np.uint8)
        out['r0'][k], out['r1'][k] = sl[0].start, sl[0].stop
        out['c0'][k], out['c1'][k] = sl[1].start, sl[1].stop

        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        out['perimeter_px'][k] = sum(cv2.arcLength(ct, True) for ct in contours) \
            + math.pi * len(contours)

        hull = cv2.convexHull(np.vstack(contours))
        out['convex_px'][k] = _lattice_points_in_hull(hull)
        hp = hull.reshape(-1, 2).astype(float)
        d = hp[:, None, :] - hp[None, :, :]
        out['feret_px'][k] = np.sqrt((d ** 2).sum(-1).max()) + 1
        (ex, ey), er = cv2.minEnclosingCircle(hull)
        out['encl_cx'][k], out['encl_cy'][k] = ex + sl[1].start, ey + sl[0].start
        out['encl_r'][k] = er + 0.5
        out['Df'][k] = box_counting(m)

    p = pixsize
    res = dict(
        num_pixels=area.astype(int), area=area * p ** 2,
        da=2 * np.sqrt(area / np.pi) * p, Rg=Rg * p,
        cx=cx, cy=cy, r0=out['r0'].astype(int), c0=out['c0'].astype(int),
        r1=out['r1'].astype(int), c1=out['c1'].astype(int),
        height=(out['r1'] - out['r0']) * p, width=(out['c1'] - out['c0']) * p,
        major_axis_length=major * p, minor_axis_length=minor * p,
        eccentricity=ecc, feret_diameter_max=out['feret_px'] * p,
        perimeter=out['perimeter_px'] * p, solidity=area / out['convex_px'],
        encl_cx=out['encl_cx'], encl_cy=out['encl_cy'], encl_r=out['encl_r'],
        encl_d=2 * out['encl_r'] * p, Df=out['Df'],
    )
    with np.errstate(invalid='ignore', divide='ignore'):
        res['aspect_ratio'] = major / minor
        res['circularity'] = 4 * np.pi * res['area'] / res['perimeter'] ** 2
        res['sphericity'] = res['da'] / res['encl_d']
    return res
