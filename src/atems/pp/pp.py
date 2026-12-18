"""
Primary particle sizing: PCM, EDM-SBS, Hough (Kook) and uSAMY-pp.

The sizing methods take an agg.Aggs and return a *new* Aggs with the added
columns; the input is not modified (CHANGED: previously the input was
modified and returned). Legacy Aggs DataFrames (with imgs_binary) are
still accepted.
"""

import os

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import distance_transform_edt, convolve
from scipy.interpolate import interp1d
from scipy.optimize import least_squares
from scipy.signal import fftconvolve
from skimage.morphology import skeletonize, disk, remove_small_holes
from skimage.filters import median
from skimage.feature import canny
from skimage.transform import hough_circle, hough_circle_peaks

from .. import tools
from ..tools.progress import tqdm2 as tqdm
from ..paths import CONFIG_DIR
from ..utils import as_list
from ..agg.result import SegResult


def _filter_pp_to_aggregates(detections, aggregate_masks):
    """Keep PP detections centered inside aggregate segmentations."""
    if len(detections) != len(aggregate_masks):
        raise ValueError("PP detections and aggregate masks must align by image.")
    filtered = []
    for detection, aggregate_mask in zip(detections, aggregate_masks):
        mask = np.asarray(aggregate_mask, dtype=bool)
        if mask.ndim != 2 or not all(mask.shape):
            raise ValueError("Each aggregate mask must be a nonempty 2D image.")
        boxes = np.asarray(detection["boxes"])
        if boxes.size == 0:
            boxes = boxes.reshape(0, 4)
        if boxes.ndim != 2 or boxes.shape[1] != 4 or not np.isfinite(boxes).all():
            raise ValueError("PP boxes must be finite (N, 4) XYXY coordinates.")
        centers = np.floor((boxes[:, :2] + boxes[:, 2:]) / 2).astype(int)
        x = np.clip(centers[:, 0], 0, mask.shape[1] - 1)
        y = np.clip(centers[:, 1], 0, mask.shape[0] - 1)
        keep = mask[y, x]
        selected = {}
        for key in ("boxes", "classes", "confidences", "class_names"):
            values = detection[key]
            if len(values) != len(boxes):
                raise ValueError(f"PP detection field {key!r} does not align with boxes.")
            selected[key] = ([value for value, wanted in zip(values, keep) if wanted]
                             if key == "class_names" else np.asarray(values)[keep].copy())
        selected["source_indices"] = np.flatnonzero(keep)
        if "image_shape" in detection:
            selected["image_shape"] = detection["image_shape"]
        filtered.append(selected)
    return filtered


def seg_usamy(imgs, pixsizes=None, imgs_detect_pp=None, *,
                 yolo_opts=None, checkpoint=None, device=None, opts=None,
                 segmenter=None, aggregate_masks=None,
                 return_particles=False, return_detections=None):
    """YOLO-guided microSAM primary-particle segmentation.

    By default, detects PP with ``det.detect_usamy_pp``. Supply
    ``imgs_detect_pp`` to reuse PP detections. Supply ``aggregate_masks``
    (masks, a SegResult or an Aggs) to segment only PP detections centered
    inside the aggregates.

    Returns a SegResult: .binary (union of particle masks per image),
    .detections (the detections actually segmented) and, with
    return_particles=True, .extra['particles'] (per-particle records with
    diameters).

    CHANGED: previously returned a tuple whose length depended on
    return_particles/return_detections (return_detections is now ignored).
    """
    if imgs_detect_pp is None:
        print(f"uSAMY-pp: loaded {len(imgs)} images. Detecting primary particles...", flush=True)
        from .. import det
        imgs_detect_pp = det.detect_usamy_pp(imgs, **(yolo_opts or {}))
    if aggregate_masks is not None:
        if hasattr(aggregate_masks, 'imgs_binary'):  # agg.Aggs
            aggregate_masks = aggregate_masks.imgs_binary
        imgs_detect_pp = _filter_pp_to_aggregates(imgs_detect_pp, as_list(aggregate_masks))
    from . import usamy_pp
    result = usamy_pp.segment(
        imgs, imgs_detect_pp, pixsizes, opts=opts, checkpoint=checkpoint,
        device=device, segmenter=segmenter, return_particles=return_particles,
    )
    print("uSAMY-pp: segmentation complete.", flush=True)
    if return_particles:
        binary, records = result
        return SegResult(binary, detections=imgs_detect_pp, extra={'particles': records},
                         method='usamy_pp')
    return SegResult(result, detections=imgs_detect_pp, method='usamy_pp')


def smooth(d, width):
    """
    Replicate MATLAB smooth function. 
    """
    ds = np.convolve(d, np.ones(width, dtype=int), 'valid') / width    
    r = np.arange(1, width - 1,2)

    # Replicate MATLAB at edges.
    initial = np.cumsum(d[:width-1])[::2]/r
    end = (np.cumsum(d[:-width:-1])[::2]/r)[::-1]

    return np.concatenate((initial, ds, end))




# =============================================================================
# HELPERS
# =============================================================================
def _crop_mask(Aggs, imgs_binary, i, pad):
    """
    Mask of aggregate i cropped to its bounding box + pad (clipped to the
    image), for agg.Aggs or legacy DataFrames. Operations on this crop match
    those on the full-size mask.
    """
    if hasattr(Aggs, 'mask'):
        return Aggs.mask(i, crop=True, pad=pad)
    from ..legacy.agg import get_binary  # legacy DataFrame (first_pixel column)
    m = get_binary(imgs_binary, Aggs, i)
    r, c = np.nonzero(m)
    return m[max(r.min() - pad, 0):r.max() + 1 + pad, max(c.min() - pad, 0):c.max() + 1 + pad]


def _pair_distances(A, B):
    """
    All non-zero distances (px) between pixels of A and pixels of B, returned
    as unique distances with pair counts. Uses an FFT cross-correlation, which
    gives exactly the same histogram as the explicit pairwise distance matrix.
    """
    C = np.rint(fftconvolve(B.astype(float), A[::-1, ::-1].astype(float)))
    rr, cc = np.nonzero(C > 0.5)
    d = np.hypot(rr - (A.shape[0] - 1), cc - (A.shape[1] - 1))
    keep = d > 0
    return d[keep], C[rr[keep], cc[keep]]


def _load_pcm_opts(opts):
    if opts is None:
        opts = 'v1.s'
    if isinstance(opts, str):
        if not os.path.isfile(opts):
            opts = os.path.join(CONFIG_DIR, f'pcm.{opts}.json')
        opts = tools.load_config(opts)
    return opts


# =============================================================================
# PCM
# =============================================================================
def pcm(Aggs, imgs_binary=None, f_plot=False, f_backup=False, opts=None):
    """
    Pair correlation method (PCM) for primary particle size (Dastanpour et
    al., 2016; modified by T. Sipkens). Returns a new Aggs with 'dp_pcm'
    and 'dp' columns.

    Parameters
    ----------
    Aggs        : agg.Aggs (or legacy DataFrame + imgs_binary).
    f_plot      : plot the smoothed PCFs.
    opts        : dict, path to a JSON file, or version string ('v1.s' ->
                  config/pcm.v1.s.json, located relative to the repo).

    CHANGED:
      * speed: the PCF histogram is computed with an FFT cross-correlation
        of the (thinned) aggregate pixels and its skeleton on the cropped
        mask, instead of a full pairwise distance matrix on the full image.
        Results are identical (to floating-point rounding).
      * aggregates with NaN pixel size now get dp_pcm = NaN, and
        aggregates whose PCF has a single point get dp_pcm = da (both
        previously left the value unset).
      * iterates over Aggs.index, so filtered tables work.
      * no longer creates a 'data' folder; f_backup is ignored.
      * returns a new Aggs; the input is not modified.
    """
    Aggs = Aggs.copy()
    opts = _load_pcm_opts(opts)
    dp_pcm = np.full(len(Aggs), np.nan)
    if f_plot:
        plt.figure()

    print('Performing PCM loop:')
    for k, aa in enumerate(tqdm(list(Aggs.index))):
        row = Aggs.loc[aa]
        pixsize = row['pixsize']
        if not np.isfinite(pixsize):
            continue

        img_binary = remove_small_holes(_crop_mask(Aggs, imgs_binary, aa, pad=8),
                                        area_threshold=100)

        # Pair correlation between (thinned) aggregate pixels and its skeleton.
        skel = skeletonize(img_binary)
        n_skel = np.count_nonzero(skel)
        row_i, col_i = np.nonzero(img_binary)
        thin = max(round(row['num_pixels'] / 6e3), 1)
        A = np.zeros(img_binary.shape, bool)
        A[row_i[::thin], col_i[::thin]] = True
        d_px, counts = _pair_distances(A, skel)

        d_max = int(d_px.max())
        r = np.arange(1, (d_max * pixsize) + 1)  # radius vector [nm]
        bins = np.append(r - 0.5, r[-1] + 0.5)
        pcf = np.histogram(d_px * pixsize, bins=bins, weights=counts)[0]
        idx_p = np.nonzero(pcf)[0]
        pcf, r1 = pcf[idx_p], r[idx_p]

        # Normalisation by the number of pairs available at each distance
        # (unchanged from the original implementation).
        d = 5 + 2 * d_max
        bw = np.zeros((d, d))
        bw[d_max + 3, d_max + 3] = 1
        bw = distance_transform_edt(bw == 0) / d_max < 1
        rr, cc = np.nonzero(bw)
        d_den = np.sqrt((rr - d_max + 3) ** 2 + (cc - d_max + 3) ** 2)
        d_den = d_den[d_den > 0] * pixsize
        den = np.histogram(d_den, bins=bins)[0][idx_p] * n_skel / thin
        den[den == 0] = 1
        pcf = pcf / den
        pcf_smooth = smooth(pcf, 5)
        pcf_smooth[0] = pcf_smooth[1]  # first point is often erroneous

        if opts['smooth'] == 1:  # force monotonic decrease
            for kk in range(len(pcf_smooth) - 1):
                if pcf_smooth[kk] <= pcf_smooth[kk + 1]:
                    pcf_smooth[kk + 1] = pcf_smooth[kk] - 1e-12
        else:
            pcf_smooth, r1 = tools.pcf(img_binary)
            r1 = r1 * pixsize
            nz = pcf_smooth > 0
            pcf_smooth, r1 = pcf_smooth[nz], r1[nz]
            imax = np.argmax(pcf_smooth)
            pcf_smooth[:imax + 1] = pcf_smooth.max() + np.arange(imax + 1, 0, -1) * 1e-12
            for kk in range(len(pcf_smooth) - 1):
                if pcf_smooth[kk] <= pcf_smooth[kk + 1]:
                    pcf_smooth[kk + 1] = pcf_smooth[kk] - 1e-12

        if opts['norm'] == 'max':
            pcf_smooth = pcf_smooth / np.max(pcf_smooth)

        if len(pcf_smooth) == 1:
            dp_pcm[k] = row['da']
            continue

        if f_plot:
            plt.semilogx(r1, pcf_smooth, lw=0.5)

        # Primary particle size from the PCF threshold.
        if opts['type'] == 'simple':
            pcf_0 = 0.913
        else:
            Rg = row['Rg']
            Rg_u, Rg_l = 1.1 * Rg, 0.9 * Rg
            pcf_Rg = np.interp(Rg, r1, pcf_smooth)
            Rg_slope = (np.interp(Rg_u, r1, pcf_smooth) + np.interp(Rg_l, r1, pcf_smooth)
                        - pcf_Rg) / (Rg_u - Rg_l)
            pcf_0 = (0.913 / 0.84) * (0.7 + 0.003 * Rg_slope ** -0.24
                                      + 0.2 * row['aspect_ratio'] ** -1.13)
        try:
            dp_pcm[k] = 2 * np.interp(pcf_0, pcf_smooth[::-1], r1[::-1])
        except Exception:
            dp_pcm[k] = np.nan

        # Small, nearly spherical particles.
        if np.isnan(dp_pcm[k]) and row['num_pixels'] < 500 and row['aspect_ratio'] < 1.4:
            dp_pcm[k] = row['da']

    Aggs['dp_pcm'] = dp_pcm
    Aggs['dp'] = dp_pcm
    print('\n')
    return Aggs


# =============================================================================
# EDM-SBS
# =============================================================================
def edm_sbs(Aggs, imgs_binary=None, pixsizes=None):
    """
    Euclidean distance mapping - scale based analysis (Bescond et al., 2014).

    Returns a new Aggs with dp_edm, sg_edm and dp columns. The accumulated
    S curve and its fit are in aggs.meta['edm_sbs'] (keys dp_bin, S, S_fit,
    dp, sg).

    CHANGED:
      * returns only the Aggs (previously (Aggs, dp_bin, S, S_fit)); the fit
        to the accumulated curve is in meta instead of the dp_edm_tot/
        sg_edm_tot columns of the first row. Input is not modified.
      * speed: distance maps are computed on each aggregate's cropped mask
        (identical values) and the opening curve is vectorised.
      * bug fix: dp_edm/sg_edm were stored as 1-tuples (trailing comma).
      * bug fix: the accumulated S curve is now averaged over aggregates
        (previously divided by the number of images), which changes
        dp_edm_tot/sg_edm_tot when there are more aggregates than images.
    """
    d_max, nb_classes = 100, 250
    dp_bin = np.logspace(0, np.log10(d_max), nb_classes)
    S = np.zeros_like(dp_bin)
    bet, ome, a = 1.9658, -0.8515, 0.9966  # sigmoid parameters
    sigmoid = lambda x: a / (1 + np.exp(((np.log(x[0]) - np.log(dp_bin)) / x[1] - bet) / ome))
    se_vec = np.arange(151)

    n = len(Aggs)
    dp, sg = np.full(n, np.nan), np.full(n, np.nan)

    print('Performing EDM-SBS loop:')
    for k, aa in enumerate(tqdm(list(Aggs.index))):
        pixsize = Aggs.loc[aa, 'pixsize']
        img_dist = distance_transform_edt(_crop_mask(Aggs, imgs_binary, aa, pad=1))
        dvals = np.sort(img_dist[img_dist > 0])
        counts = len(dvals) - np.searchsorted(dvals, se_vec, side='right')  # #(dist > ii)
        counts = counts / counts[0]

        Sa = interp1d(se_vec * pixsize, counts, bounds_error=False, fill_value=0)(dp_bin)
        x0 = [dp_bin[np.argmax(Sa < 0.5)], np.log(1.5)]
        x1 = np.real(least_squares(lambda x: (sigmoid(x) - Sa) / 100, x0,
                                   bounds=(0, [100, 1.1])).x)
        x1[x1 < 0] = np.nan
        dp[k], sg[k] = x1
        S += Sa

    S = S / max(n, 1)
    x1 = least_squares(lambda x: (sigmoid(x) - S) / 100, [25, 1.5]).x
    S_fit = sigmoid(x1)

    Aggs = Aggs.copy()
    Aggs['dp_edm'], Aggs['sg_edm'], Aggs['dp'] = dp, sg, dp
    curve = dict(dp_bin=dp_bin, S=S, S_fit=S_fit, dp=x1[0], sg=x1[1])
    if hasattr(Aggs, 'meta'):
        Aggs.meta['edm_sbs'] = curve
    else:  # legacy DataFrame
        Aggs.attrs['edm_sbs'] = curve
    print('\n')
    return Aggs


# =============================================================================
# HOUGH
# =============================================================================
def hough_simple(Aggs, f_plot=False, opts=None, imgs_binary=None):
    """
    Circular Hough transform on each aggregate's mask outline; returns a new
    Aggs with dp_hough_simple (mean circle diameter inside the aggregate).
    The circles kept for each image (inside their aggregate, image pixel
    coordinates) are in aggs.meta['hough_simple'][img_id] = (centers, radii),
    centers as (row, col), as for hough_kook2. aggs.view(primaries='hough_simple')
    draws them.
    CHANGED: ported from the old list-of-dicts Aggs to agg.Aggs; returns a
    new Aggs (input not modified).
    """
    Aggs = Aggs.copy()
    opts = opts or {'rmax': 50, 'rmin': 8, 'sens_val': 0.75}
    radii_range = np.arange(opts['rmin'] * 2, opts['rmax'])
    out = np.full(len(Aggs), np.nan)
    circles = {}  # img_id -> lists of (row, col) centres and radii

    for k, aa in enumerate(tqdm(list(Aggs.index))):
        pad = 50  # skimage's peak finder fails on very small images
        m = _crop_mask(Aggs, imgs_binary, aa, pad=pad)
        res = hough_circle(canny(m.astype(float)), radii_range)
        _, cx, cy, radii = hough_circle_peaks(res, radii_range, min_xdistance=40,
                                              min_ydistance=40, normalize=True)
        inside = m[cy, cx]
        cx, cy, radii = cx[inside], cy[inside], radii[inside]
        out[k] = Aggs.loc[aa, 'pixsize'] * np.mean(2 * radii) if len(radii) else np.nan

        row = Aggs.loc[aa]
        if not {'c0', 'r0', 'img_id'} <= set(row.index):  # legacy DataFrame
            continue
        ox, oy = max(int(row['c0']) - pad, 0), max(int(row['r0']) - pad, 0)  # crop offset
        c = circles.setdefault(int(row['img_id']), ([], []))
        c[0].extend(zip(cy + oy, cx + ox))
        c[1].extend(radii)

        if f_plot and len(radii) and hasattr(Aggs, 'show_agg'):
            b = Aggs.show_agg(aa, pad=pad)
            tools.add_circles(b.axes[0], cx + ox, cy + oy, radii, color='r', lw=0.8)

    Aggs['dp_hough_simple'] = out
    if hasattr(Aggs, 'meta'):
        Aggs.meta['hough_simple'] = {
            i: (np.asarray(c, dtype=int).reshape(-1, 2), np.asarray(r))
            for i, (c, r) in circles.items()}
    print('\n')
    return Aggs


def hough_kook2(Aggs, f_plot=False, opts=None, imgs_binary=None):
    """
    Modified Kook et al. (2016) algorithm: Hough circles on the pre-processed
    image, assigned to aggregates through their masks. Returns a new Aggs
    with dp_kook, dp and Pp_kook (dict of circle centres/radii/statistics per
    aggregate). All circles found in each image are in
    aggs.meta['kook'][img_id] = (centers, radii).

    Original code by Ben Gigone and Emre Karatas, adapted by Yiling Kang and
    Timothy Sipkens. Pre-processing: background subtraction, median filter,
    Laplacian sharpening, Canny edges, circular Hough transform.

    CHANGED: ported from the old list-of-dicts Aggs to agg.Aggs. Returns only
    the new Aggs (previously (Aggs, centers, radii) of the last image).
    """
    opts = opts or {'max_img_count': 255, 'self_subt': 0.8, 'mf': 1, 'alpha': 0.1,
                    'rmax': 50, 'rmin': 8, 'sens_val': 0.75}
    Aggs = Aggs.copy()
    Aggs['dp_kook'] = np.nan
    Aggs['Pp_kook'] = None
    circles = {}

    for img_id in tqdm(list(Aggs.img_ids)):
        idx_agg = Aggs.index[Aggs['img_id'] == img_id]
        pixsize = Aggs.loc[idx_agg[0], 'pixsize']
        img = Aggs.image(img_id).astype(float)

        img_bgs = np.maximum(opts['max_img_count'] - img - opts['self_subt'] * img, 0).astype(np.uint8)
        img_med = median(img_bgs, disk(opts['mf']))
        alp = opts['alpha']
        lap = np.array([[-alp, alp - 1, -alp], [alp - 1, alp + 5, alp - 1],
                        [-alp, alp - 1, -alp]]) / (1 + alp)
        img_unsharp = (convolve(img_med, lap, mode='nearest') > 0).astype(np.uint8) * 255
        img_canny = canny(img_unsharp).astype(np.uint8)

        radii_range = np.arange(opts['rmin'] * 2, opts['rmax'])
        res = hough_circle(img_canny, radii_range)
        _, cx, cy, radii = hough_circle_peaks(res, radii_range, total_num_peaks=60,
                                              min_xdistance=25, min_ydistance=25, normalize=True)
        centers = np.column_stack((cy, cx))
        circles[img_id] = (centers, radii)

        if f_plot and len(radii):
            fig, ax = plt.subplots(figsize=(7, 7))
            tools.draw(ax, Aggs.image(img_id), pixsize=pixsize)
            tools.add_circles(ax, cx, cy, radii, color='r', lw=0.8)

        for aa in idx_agg:
            inside = Aggs.mask(aa)[cy, cx]
            dp = radii[inside] * pixsize * 2
            with np.errstate(divide='ignore'):
                Pp = {'centers': centers[inside], 'radii': radii[inside], 'dp': dp,
                      'dpm': np.mean(dp) if len(dp) else np.nan,
                      'dpg': np.exp(np.mean(np.log(dp))) if len(dp) else np.nan,
                      'sg': np.log(np.std(dp)) if len(dp) else np.nan, 'Np': len(dp)}
            Aggs.df.at[aa, 'Pp_kook'] = Pp
            Aggs.loc[aa, 'dp_kook'] = Pp['dpg']

    Aggs['dp'] = Aggs['dp_kook']
    Aggs.meta['kook'] = circles
    print('\n')
    return Aggs
