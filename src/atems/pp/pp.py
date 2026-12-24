"""
Primary particle sizing: PCM, EDM-SBS, Hough (Kook) and uSAMY-pp.

The sizing methods take an agg.Aggs and return a *new* Aggs with the added
columns; the input is not modified (CHANGED: previously the input was
modified and returned). Legacy Aggs DataFrames (with imgs_binary) are
still accepted.
"""

import os

import numpy as np
import pandas as pd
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
from ..tools.progress import tqdm2 as tqdm, header, describe_input, describe_threads
from ..paths import CONFIG_DIR
from ..utils import as_list, by_img_id
from ..agg.result import SegResult, named
from ..agg import tables as tb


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
        # Indices into the original YOLO list (kept when detections are reused).
        source = np.asarray(detection.get("source_indices", np.arange(len(boxes))))
        selected["source_indices"] = source[keep]
        if "image_shape" in detection:
            selected["image_shape"] = detection["image_shape"]
        filtered.append(selected)
    return filtered


@named
def seg_usamy(imgs, pixsizes=None, imgs_detect_pp=None, *,
                 yolo_opts=None, checkpoint=None, device=None, opts=None,
                 segmenter=None, aggregate_masks=None):
    """YOLO-guided microSAM primary-particle segmentation (low-level; with an
    agg.Aggs, use pp.usamy, which also assigns particles to aggregates).

    By default, detects PP with ``detect.detect_usamy_pp``. Supply
    ``imgs_detect_pp`` to reuse PP detections. Supply ``aggregate_masks``
    (masks, a SegResult or an Aggs) to segment only PP detections centered
    inside the aggregates.

    opts : dict of usamy_pp.PPOptions (window size, padding, filters). By
    default each particle is segmented in its own 128 px window, centred on
    it (one SAM encoder pass per particle, ~0.9 s on a 4 GB GPU). With
    opts={'shared_windows': True}, nearby particles share one window (~5x
    faster; particle dp ~1 % larger on average, CHANGES section 20); use it for
    exploratory runs and don't mix results with and without it.

    Returns a SegResult: .binary (union of particle masks per image),
    .detections (the detections actually segmented), .extra['particles']
    (per-image lists of particle records with diameters) and .fnames (the
    images' file names, or fnames=; pp.usamy(aggs, particles=seg) matches
    them to the images of aggs by name).

    CHANGED: previously returned a tuple whose length depended on
    return_particles/return_detections. Particle records and detections are
    now always returned, and both flags were removed.
    """
    if imgs_detect_pp is None:
        from .. import detect
        imgs_detect_pp = detect.detect_usamy_pp(imgs, **(yolo_opts or {}))
    if aggregate_masks is not None:
        if hasattr(aggregate_masks, 'imgs_binary'):  # agg.Aggs
            aggregate_masks = aggregate_masks.imgs_binary
        imgs_detect_pp = _filter_pp_to_aggregates(imgs_detect_pp, as_list(aggregate_masks))
    from . import usamy_pp
    binary, records = usamy_pp.segment(
        imgs, imgs_detect_pp, pixsizes, opts=opts, checkpoint=checkpoint,
        device=device, segmenter=segmenter,
    )
    return SegResult(binary, detections=imgs_detect_pp, extra={'particles': records},
                     method='usamy_pp')


def summarize_primaries(aggs, method, stat='mean', min_n=1):
    """
    New Aggs with per-aggregate statistics of the `method` rows of
    aggs.primaries (a particle belongs to the aggregate under its centre):
        dp_<method>      mean diameter (nm); geometric mean if stat='gmean'
        dp_std_<method>  standard deviation of the diameters (nm)
        n_pp_<method>    number of particles
    Aggregates with fewer than min_n particles get NaN for dp_ and dp_std_.
    Existing columns of these names are replaced, so re-running is safe.
    """
    t = aggs.particles(method)
    dp = t['dp'].astype(float)
    g = (np.log(dp) if stat == 'gmean' else dp).groupby(t['id'])
    s = pd.DataFrame({'m': g.mean(), 'n': g.size()}).reindex(aggs.df['id'])
    s['m'] = np.exp(s['m']) if stat == 'gmean' else s['m']
    s['s'] = dp.groupby(t['id']).std().reindex(aggs.df['id'])
    n_pp = s['n'].fillna(0).astype(int).to_numpy()
    ok = n_pp >= max(min_n, 1)
    return aggs.assign(**{f'dp_{method}': np.where(ok, s['m'], np.nan),
                          f'dp_std_{method}': np.where(ok, s['s'], np.nan),
                          f'n_pp_{method}': n_pp})


def _pp_detections(aggs, detections):
    """
    PP detections (aggs.detections-style table, SegResult, list, {img_id: dict}
    or {image_id: dict}) -> {img_id: dict}.
    """
    if isinstance(detections, pd.DataFrame):
        return dict(enumerate(tb.detection_dicts(detections, aggs.image_ids, 'primary')))
    return aggs._by_img_id(detections, 'detections', field='detections')


def usamy(aggs, particles=None, *, detections=None, min_n=1, **seg_opts):
    """
    Primary particles by uSAMY (YOLO + microSAM), assigned to the aggregates
    of aggs. Returns a new Aggs, like the other pp methods.

    particles  : existing uSAMY results to use instead of segmenting (a
                 SegResult from pp.seg_usamy, matched by file name if it has
                 .fnames, else by position; a list of records per img_id;
                 {img_id: records} or {image_id: records}).
    detections : PP detections to reuse, skipping YOLO: aggs.detections (rows of
                 kind 'primary'), a list per img_id, {img_id: det} or
                 {image_id: det}.
    min_n      : minimum particles per aggregate for dp_usamy.
    **seg_opts : passed to pp.seg_usamy (yolo_opts, device, checkpoint, opts,
                 segmenter), e.g. **config.USAMY_PP. opts={'shared_windows':
                 True} is ~5x faster but changes the masks slightly (see
                 pp.seg_usamy).

    Without particles, only detections centred inside aggregates of this
    table are segmented, so filtering aggs first (aggs[aggs.da > 50]) saves
    time but skips particles in the dropped aggregates. Images come from
    aggs.imgs.

    The particles replace the 'usamy' rows of aggs.primaries (masks in
    aggs.pp_masks; aggs.particles('usamy') joins them to the aggregates), and
    the PP detections replace the 'primary' rows of aggs.detections. Adds
    columns dp_usamy, dp_std_usamy, n_pp_usamy (see summarize_primaries) and
    dp (= dp_usamy).
    """
    if particles is None:
        if aggs.imgs is None:
            raise ValueError('aggs has no images (saved with images=False?); '
                             'pass particles= or rebuild aggs with imgs.')
        ids = sorted(int(i) for i in aggs.img_ids)
        kept = {i: g['label'].values for i, g in aggs.df.groupby('img_id')}
        masks = [np.isin(aggs.labels[i], kept[i]) for i in ids]
        dets = None
        if detections is not None:
            detections = _pp_detections(aggs, detections)
            missing = [i for i in ids if i not in detections]
            if missing:
                raise ValueError(f'detections: none for img_ids {missing}.')
            dets = [detections[i] for i in ids]
        records, detections = {}, None
        if ids:
            seg = seg_usamy([aggs.image(i) for i in ids], aggs.pixsizes[ids], dets,
                            aggregate_masks=masks, **seg_opts)
            records = dict(zip(ids, seg.extra['particles']))
            detections = dict(zip(ids, seg.detections))
    else:
        if seg_opts:
            raise TypeError(f'pp.usamy: {sorted(seg_opts)} are only used without particles=.')
        if isinstance(particles, SegResult) and detections is None and particles.detections:
            detections = particles  # its .detections, matched like its particles
        records = aggs._by_img_id(particles, 'particles')
        if detections is not None:
            detections = _pp_detections(aggs, detections)

    new = aggs.copy()
    new._set_primaries('usamy', records=records)
    if detections is not None:
        rows = tb.detections_table([detections.get(i) for i in range(len(aggs.labels))],
                                   aggs.image_ids, 'primary')
        other = new.detections[new.detections['kind'] != 'primary']
        new.detections = tb.concat([other, rows], tb.DET_COLUMNS)
    new = summarize_primaries(new, 'usamy', min_n=min_n)
    new['dp'] = new['dp_usamy']
    return new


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


def _describe_aggs(Aggs):
    """Input row of the console header, for methods that loop over aggregates."""
    return describe_input(len(Aggs), Aggs['pixsize'], 'aggregate')


def _describe_radii(opts):
    """Options row of the console header: the radii searched by the Hough methods."""
    return f"radius {opts['rmin'] * 2}–{opts['rmax'] - 1} px"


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
    config = ('custom' if isinstance(opts, dict) else os.path.basename(opts) if opts else 'v1.s')
    opts = _load_pcm_opts(opts)
    dp_pcm = np.full(len(Aggs), np.nan)
    if f_plot:
        plt.figure()

    header('PCM', {
        'Config': config, 'Device': describe_threads(1), 'Input': _describe_aggs(Aggs)}, kind='pp')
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

    header('EDM-SBS', {
        'Device': describe_threads(1), 'Input': _describe_aggs(Aggs)}, kind='pp')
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
    return Aggs


# =============================================================================
# HOUGH
# =============================================================================
def hough_simple(Aggs, f_plot=False, opts=None):
    """
    Circular Hough transform on each aggregate's mask outline; returns a new
    Aggs with dp_hough_simple (mean circle diameter inside the aggregate),
    dp_std_hough_simple and n_pp_hough_simple. The circles kept (centred inside
    their aggregate) are the 'hough_simple' rows of aggs.primaries;
    aggs.view(primaries='hough_simple') draws them.
    CHANGED: ported from the old list-of-dicts Aggs to agg.Aggs (legacy
    DataFrame tables and imgs_binary are no longer accepted); returns a new
    Aggs (input not modified).
    """
    Aggs = Aggs.copy()
    opts = opts or {'rmax': 50, 'rmin': 8, 'sens_val': 0.75}
    radii_range = np.arange(opts['rmin'] * 2, opts['rmax'])
    circles = {}  # img_id -> lists of (row, col) centres and radii

    header('Hough', {
        'Device': describe_threads(1), 'Options': _describe_radii(opts),
        'Input': _describe_aggs(Aggs)}, kind='pp')
    for aa in tqdm(list(Aggs.index)):
        pad = 50  # skimage's peak finder fails on very small images
        m = Aggs.mask(aa, crop=True, pad=pad)
        res = hough_circle(canny(m.astype(float)), radii_range)
        _, cx, cy, radii = hough_circle_peaks(res, radii_range, min_xdistance=40,
                                              min_ydistance=40, normalize=True)
        inside = m[cy, cx]
        cx, cy, radii = cx[inside], cy[inside], radii[inside]
        row = Aggs.loc[aa]
        ox, oy = max(int(row['c0']) - pad, 0), max(int(row['r0']) - pad, 0)  # crop offset
        c = circles.setdefault(int(row['img_id']), ([], []))
        c[0].extend(zip(cy + oy, cx + ox))
        c[1].extend(radii)

        if f_plot and len(radii):
            b = Aggs.show_agg(aa, pad=pad)
            tools.add_circles(b.axes[0], cx + ox, cy + oy, radii, color='r', lw=0.8)

    Aggs._set_primaries('hough_simple', circles={
        i: (np.asarray(c, dtype=int).reshape(-1, 2), np.asarray(r)) for i, (c, r) in circles.items()})
    return summarize_primaries(Aggs, 'hough_simple')


def hough_kook2(Aggs, f_plot=False, opts=None, imgs_binary=None):
    """
    Modified Kook et al. (2016) algorithm: Hough circles on the pre-processed
    image, assigned to aggregates through their masks. Returns a new Aggs
    with dp_kook (geometric mean diameter of the circles centred inside the
    aggregate, nm), dp_std_kook, n_pp_kook (their number) and dp. All circles
    found in each image are the 'kook' rows of aggs.primaries (label 0 = centre
    on background).

    Original code by Ben Gigone and Emre Karatas, adapted by Yiling Kang and
    Timothy Sipkens. Pre-processing: background subtraction, median filter,
    Laplacian sharpening, Canny edges, circular Hough transform.

    CHANGED: ported from the old list-of-dicts Aggs to agg.Aggs. Returns only
    the new Aggs (previously (Aggs, centers, radii) of the last image). The
    per-aggregate Pp_kook dicts were replaced by n_pp_kook and aggs.primaries
    (atems.legacy.pp.hough_kook2 still adds Pp_kook).
    """
    opts = opts or {'max_img_count': 255, 'self_subt': 0.8, 'mf': 1, 'alpha': 0.1,
                    'rmax': 50, 'rmin': 8, 'sens_val': 0.75}
    Aggs = Aggs.copy()
    circles = {}

    img_ids = list(Aggs.img_ids)
    header('Hough-Kook', {
        'Device': describe_threads(1), 'Options': _describe_radii(opts),
        'Input': describe_input(len(img_ids), Aggs.pixsizes[img_ids])}, kind='pp')
    for img_id in tqdm(img_ids):
        pixsize = Aggs.pixsizes[img_id]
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

    Aggs._set_primaries('kook', circles=circles)
    Aggs = summarize_primaries(Aggs, 'kook', stat='gmean')
    Aggs['dp'] = Aggs['dp_kook']
    return Aggs
