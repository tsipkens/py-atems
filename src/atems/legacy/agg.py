"""
Legacy view of atems.agg: everything in atems.agg, but the seg_* methods
return the old tuples/lists, plus old names and helpers for the DataFrame-
based Aggs of earlier versions.
"""

import numpy as np
import cv2

from .. import agg as _agg
from .. import tools as _tools

globals().update({k: v for k, v in vars(_agg).items()
                  if not (k.startswith('__') and k.endswith('__'))})

from ..agg import Aggs  # noqa: E402
from ..agg.aggs import _iou_matrix as compute_iou_matrix  # noqa: E402,F401  (old name)


# -- seg_* with the old return values -------------------------------------------
def seg_kmeans(imgs, pixsizes, v='default', keep_features=False, **kwargs):
    """Old return value: (imgs_binary, imgs_kmeans, feature_set)."""
    r = _agg.seg_kmeans(imgs, pixsizes, v, keep_features=keep_features, **kwargs)
    return r.binary, r.extra['kmeans'], r.extra.get('features', [None] * len(r))


def seg_otsu(imgs, pixsizes=None, *args, **kwargs):
    """Old return value: list of masks, or one mask for a single image."""
    single = isinstance(imgs, np.ndarray) and imgs.ndim == 2
    b = _agg.seg_otsu(imgs, pixsizes, *args, **kwargs).binary
    return b[0] if single or len(b) == 1 else b


def seg_carboseg(imgs, pixsizes=None, opts=None):
    """Old return value: list of masks."""
    return _agg.seg_carboseg(imgs, pixsizes, opts).binary


seg_cnn = seg_carboseg  # old name


def seg_sam2(imgs, pixsizes=None, *args):
    """Old return value: list of masks."""
    return _agg.seg_sam2(imgs, pixsizes, *args).binary


def seg_circles(imgs, pixsizes=None, maxRadius=200):
    """Old return value: list of masks."""
    return _agg.seg_circles(imgs, pixsizes, maxRadius).binary


def _full_records(records, binary):
    """Old records held full-size masks; the current ones hold crops (+ crop_box)."""
    from ..utils import paste_mask
    return [[dict(r, mask=paste_mask(r['mask'], r['crop_box'], np.shape(b))) for r in recs]
            for recs, b in zip(records, binary)]


def seg_microsam(imgs, pixsizes=None, return_instances=False, **kwargs):
    """Old return value: masks, or (masks, records) with return_instances=True."""
    r = _agg.seg_microsam(imgs, pixsizes, return_instances=return_instances, **kwargs)
    return (r.binary, _full_records(r.extra['records'], r.binary)) if return_instances \
        else r.binary


def seg_usamy(imgs, pixsizes=None, imgs_detect=None, *, yolo_opts=None,
              return_detections=False, return_instances=False, **kwargs):
    """
    Old return value: (imgs_binary, [records,] [imgs_detect,] imgs_labeled),
    with records if return_instances and imgs_detect if return_detections.
    """
    r = _agg.seg_usamy(imgs, pixsizes, imgs_detect, yolo_opts=yolo_opts,
                       return_instances=return_instances, **kwargs)
    out = [r.binary]
    if return_instances:
        out.append(_full_records(r.extra['records'], r.binary))
    if return_detections:
        out.append(r.detections)
    out.append(r.labeled)
    return tuple(out)


# -- old functions ---------------------------------------------------------------
def analyze_binary(imgs_binary, pixsize=1.0, imgs=None, fname=None, remove_edge_aggs=False,
                   toplot=False, maxagg=50, **kwargs):
    """
    Analyze binary masks; returns an agg.Aggs object (same as agg.Aggs(...)).

    CHANGED (earlier overhaul): previously returned a DataFrame computed with a
    slower, separate implementation. The Aggs object supports the same column
    access (Aggs['da'], Aggs.loc, filtering), but some definitions differ:
      * aspect_ratio = major/minor axis (previously bbox length/width),
      * length -> height/width (bbox extents), area unchanged,
      * perimeter, circularity, encl_*, sphericity: see agg.metrics,
      * 'rect' and 'first_pixel' columns are replaced by r0, c0, r1, c1 and
        the stored label images (use Aggs.mask(i)).
    """
    aggs = Aggs(imgs_binary, pixsize, imgs, fname, remove_edge_aggs=remove_edge_aggs,
                maxagg=maxagg, **kwargs)
    if toplot:
        aggs.show()
    return aggs


# -- helpers that work with agg.Aggs and with old DataFrames ---------------------------
def autocrop(img_binary, img_orig=None, padding=3):
    """Bounding rect [x, y, w, h] (+ padding) and cropped image(s)."""
    x, y = np.nonzero(img_binary)
    x0, x1 = max(x.min() - padding, 0), min(x.max() + padding, img_binary.shape[0])
    y0, y1 = max(y.min() - padding, 0), min(y.max() + padding, img_binary.shape[1])
    rect = [y0, x0, y1 - y0, x1 - x0]
    if img_orig is not None:
        return rect, crop(img_binary, rect), crop(img_orig, rect)
    return rect, crop(img_binary, rect)


def crop(img, rect, padding=0):
    """Crop with rect = [x, y, w, h] (+ padding)."""
    r0, r1 = max(rect[1] - padding, 0), min(rect[1] + rect[3] + padding, np.shape(img)[0])
    c0, c1 = max(rect[0] - padding, 0), min(rect[0] + rect[2] + padding, np.shape(img)[1])
    return img[r0:r1, c0:c1]


def crop_agg(imgs, Aggs_, idx=0, padding=0, **kwargs):
    """Crop of the image around aggregate idx."""
    if isinstance(Aggs_, Aggs):
        return Aggs_.crop(idx, pad=padding)
    return crop(imgs[Aggs_['img_id'][idx]], Aggs_['rect'][idx], padding=padding)


def get_binary(imgs_binary, Aggs_, idx=0):
    """Full-size mask of aggregate idx (agg.Aggs or legacy DataFrame with first_pixel)."""
    if hasattr(Aggs_, 'mask'):
        return Aggs_.mask(idx)
    mask = np.asarray(imgs_binary[Aggs_['img_id'][idx]])
    r, c = Aggs_['first_pixel'][idx]
    _, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    return lab == lab[r, c] if lab[r, c] else np.zeros(mask.shape, bool)


def imshow(Aggs_, imgs=None, imgs_binary=None, idx=0, padding=50, dp_type='', **kwargs):
    """Cropped view of one aggregate (agg.Aggs or legacy DataFrame)."""
    padding = kwargs.pop('border', padding)
    if hasattr(Aggs_, 'show_agg'):
        return Aggs_.show_agg(idx, pad=padding, dp_type=dp_type)
    # Legacy DataFrame (rect, first_pixel, centroid).
    import matplotlib.pyplot as plt
    row = Aggs_.loc[idx]
    x0, y0, w, h = row['rect']
    window = (y0 - padding, y0 + h + padding, x0 - padding, x0 + w + padding)
    fig, ax = plt.subplots(figsize=(6, 6))
    _tools.draw(ax, imgs[row['img_id']], get_binary(imgs_binary, Aggs_, idx), window=window,
                pixsize=row['pixsize'])
    cy, cx = row['centroid']
    _tools.add_points(ax, cx, cy)
    _tools.add_circles(ax, cx, cy, row['Rg'] / row['pixsize'], color=_tools.ANNOT['Rg'], ls='--')
    _tools.add_circles(ax, cx, cy, row['da'] / 2 / row['pixsize'], color=_tools.ANNOT['da'])
    col = f'dp_{dp_type}' if dp_type else 'dp'
    if col in row:
        _tools.add_circles(ax, cx, cy, row[col] / 2 / row['pixsize'], color=_tools.ANNOT['dp'])
    return fig, ax


def match(Aggs1, Aggs2, tol=20):
    """Pairs (i1, i2) of aggregates in the same image with centroids < tol px apart."""
    c1, c2 = Aggs1['centroid'], Aggs2['centroid']
    img1, img2 = Aggs1['img_id'], Aggs2['img_id']
    pairs = []
    for i in c1.index:
        cand = c2[img2 == img1[i]]
        if len(cand) == 0:
            continue
        d = np.linalg.norm(np.stack(cand.to_numpy()) - np.asarray(c1[i]), axis=1)
        j = np.argmin(d)
        if d[j] < tol:
            pairs.append((i, cand.index[j]))
    return pairs


def overlap(idx, Aggs1, Aggs2, binary1=None, binary2=None):
    """IoU of matched aggregate pairs (from match)."""
    out = np.zeros(len(idx))
    for k, (i1, i2) in enumerate(idx):
        m1, m2 = get_binary(binary1, Aggs1, i1), get_binary(binary2, Aggs2, i2)
        out[k] = np.logical_and(m1, m2).sum() / np.logical_or(m1, m2).sum()
    return out
