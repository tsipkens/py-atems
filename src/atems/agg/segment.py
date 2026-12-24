"""
Aggregate segmentation methods. Each seg_* function takes a list of images
(and pixel sizes) and returns a SegResult (see agg.result) with the same
interface: .labeled (instance labels), .binary, .instances (one row per
instance); .info, .detections and .extra hold method-specific outputs.

Each seg_* also takes fnames= (one per image; default: the names the images
carry from tools.load_imgs/load_dm) and stores them in .fnames, so agg.Aggs
can match the masks to images by file name.

CHANGED: previously each method returned a different tuple/list (old
signatures: atems.legacy).
"""

import os
import warnings

import numpy as np
import pandas as pd
import cv2
from PIL import Image
from skimage import filters, measure, morphology
from skimage.util import img_as_ubyte, invert

try:
    from skimage.morphology import footprint_rectangle  # skimage 0.25+
    def rectangle(w, h): return footprint_rectangle((w, h))
except ImportError:
    from skimage.morphology import rectangle  # older versions

from .. import tools
from ..utils import as_list, per_image, LazyList
from ..tools.progress import (tqdm2 as tqdm, header, textdone, describe_input,
                              describe_threads)
from .result import SegResult, named

# sklearn's KMeans warns (via threadpoolctl) when Intel and LLVM OpenMP are both
# loaded, e.g. MKL numpy/torch + sklearn. The conflict it describes is a Linux
# issue; on this setup it only interrupts the progress bars.
warnings.filterwarnings('ignore', message=r'(?s).*Intel OpenMP.*LLVM OpenMP',
                        category=RuntimeWarning)

__all__ = ['rolling_ball', 'rolling_ball_double', 'bg_subtract', 'seg_kmeans', 'seg_otsu',
           'seg_sam2', 'seg_microsam', 'seg_usamy', 'seg_carboseg', 'seg_circles']

CONFIG_DIR = os.path.join(os.path.dirname(__file__), 'config')


def _morph(img_binary, op, radius):
    """Binary closing/opening with a disk via OpenCV (identical to skimage, ~100x faster)."""
    se = morphology.disk(max(int(radius), 0)).astype(np.uint8)
    out = cv2.morphologyEx(np.ascontiguousarray(img_binary, dtype=np.uint8), op, se)
    return out.astype(bool)


def _n_threads(n_jobs, n_items):
    """Threads _map uses: n_jobs=None gives min(4, cpu count); a single item runs serially."""
    n_jobs = min(4, os.cpu_count() or 1) if n_jobs is None else max(1, int(n_jobs))
    return 1 if n_items < 2 else n_jobs


def _map(fn, items, n_jobs=None):
    """
    Apply fn to items with a progress bar, in parallel threads when n_jobs > 1.
    OpenCV and skimage's filters release the GIL, so threads give real speedups.
    n_jobs=None uses min(4, cpu count); n_jobs=1 runs serially.
    """
    from concurrent.futures import ThreadPoolExecutor
    items = list(items)
    n_jobs = _n_threads(n_jobs, len(items))
    if n_jobs == 1:
        return [fn(x) for x in tqdm(items)]
    with ThreadPoolExecutor(n_jobs) as ex:
        return list(tqdm(ex.map(fn, items), total=len(items)))


def _listify(imgs, pixsizes):
    """Image(s) and pixel size(s) -> two equal-length lists."""
    imgs = as_list(imgs)
    pixsizes = per_image(pixsizes, len(imgs), 'pixsizes')
    return imgs, pixsizes


# SEGMENTATION HELPERS ======================================================#
def rolling_ball(img_binary, pixsize, morphsc=0.8, minsize=1000):
    """
    Simple rolling-ball transform (closing then opening with disks scaled by
    the pixel size) followed by removal of objects smaller than minsize px.
    """
    ds = round(morphsc * 0.8 / pixsize)
    i7 = cv2.morphologyEx(img_binary.astype(np.uint8), cv2.MORPH_CLOSE, morphology.disk(max(ds, 1)))
    img_rb = cv2.morphologyEx(i7, cv2.MORPH_OPEN, morphology.disk(max(ds - 1, 0)))
    return morphology.remove_small_objects(img_rb.astype(bool), minsize)


def rolling_ball_double(img_binary, pixsize, minparticlesize=4.9, coeffs=None):
    """
    Rolling-ball transform used by seg_otsu (alternating closing/opening),
    then filling of small background holes.

    CHANGED (speed only): closing/opening use OpenCV and hole filling is
    vectorised; results are identical (~100x faster for large disks).
    """
    coeff_matrix = np.array([[0.2, 0.8, 0.4, 1.1, 0.4],
                             [0.2, 0.3, 0.7, 1.1, 1.8],
                             [0.3, 0.8, 0.5, 2.2, 3.5],
                             [0.1, 0.8, 0.4, 1.1, 0.5]])
    if coeffs is None:
        coeffs = coeff_matrix[0 if pixsize <= 0.181 else 1 if pixsize <= 0.361 else 2]
    a, b, c, d, e = coeffs

    img_binary = _morph(img_binary, cv2.MORPH_CLOSE, round(a * minparticlesize / pixsize))
    img_binary = _morph(img_binary, cv2.MORPH_OPEN, round(b * minparticlesize / pixsize))
    img_binary = _morph(img_binary, cv2.MORPH_CLOSE, round(c * minparticlesize / pixsize))
    img_binary = _morph(img_binary, cv2.MORPH_OPEN, round(d * minparticlesize / pixsize))

    # Fill background regions below a threshold area.
    labeled = measure.label(np.abs(img_binary.astype(int) - 1))
    nparts = labeled.max()
    mod = 10 if nparts > 50 else 1
    area = np.bincount(labeled.ravel()) * pixsize ** 2
    fill = area <= (mod * e * minparticlesize / pixsize) ** 2
    fill[0] = False
    img_binary = img_binary.copy()
    img_binary[fill[labeled]] = 1
    return img_binary


def bg_subtract(img):
    """
    Flatten the background: closing with a large disk, fit a 2nd-order
    polynomial surface, subtract it and rescale to uint8.

    CHANGED (speed): the surface is now fitted by exact linear least squares
    (separable normal equations) instead of an iterative curve_fit, which
    converged to the same surface but took ~4 s per image. The uint8 output
    is identical to the previous version on the sample images.
    """
    pre_bg = cv2.morphologyEx(img, cv2.MORPH_CLOSE, morphology.disk(80)).astype(float)
    h, w = img.shape
    # Scaled coordinates for conditioning; same function space as a*x^2 + ... + f.
    x = (np.arange(w) - (w - 1) / 2) / w
    y = (np.arange(h) - (h - 1) / 2) / h
    # Monomials x^i y^j for (x^2, y^2, xy, x, y, 1).
    powers = [(2, 0), (0, 2), (1, 1), (1, 0), (0, 1), (0, 0)]
    sx = [np.sum(x ** k) for k in range(5)]
    sy = [np.sum(y ** k) for k in range(5)]
    AtA = np.array([[sx[i1 + i2] * sy[j1 + j2] for (i2, j2) in powers] for (i1, j1) in powers])
    Atz = np.array([(y ** j) @ pre_bg @ (x ** i) for (i, j) in powers])
    coef = np.linalg.solve(AtA, Atz)
    X, Y = x[None, :], y[:, None]
    bg = sum(c * X ** i * Y ** j for c, (i, j) in zip(coef, powers))

    t1 = img + (np.max(bg) - bg)
    t2 = t1 - np.min(t1)
    return np.round(255 * t2 / np.max(t2)).astype(np.uint8)


# SEGMENTATION METHODS ======================================================#
def _kmeans_one(img, pixsize, opts, seed=42, keep_features=False, n_sample=200_000):
    """k-means segmentation of one image -> (binary, kmeans, features or None)."""
    from sklearn.cluster import KMeans

    morph_param = 0.8 / pixsize
    img = bg_subtract(img)

    # FEATURE 3: Denoised image.
    img_denoise = cv2.bilateralFilter(img, d=15, sigmaColor=650, sigmaSpace=1)

    # FEATURE 1: Texture (entropy of the black-hat image).
    se = morphology.disk(max(round(5 * opts['morphsc']), 1))
    i10 = cv2.morphologyEx(img_denoise, cv2.MORPH_BLACKHAT, se)
    i11 = filters.rank.entropy(i10, rectangle(15, 15))
    i11 = (i11 / np.max(i11) * 255).astype(np.uint8)
    i12 = cv2.morphologyEx(i11, cv2.MORPH_CLOSE, morphology.disk(max(round(5 * morph_param), 1)))

    # FEATURE 2: Adjusted Otsu threshold.
    s = max(round(5 * morph_param), 1)
    i1 = cv2.GaussianBlur(img_as_ubyte(img_denoise), (0, 0), s, s)
    lvl2 = filters.threshold_otsu(i1)
    i2a = i1 < lvl2

    lvl3 = eval(opts['lvl3'])
    cum = np.concatenate([[0], np.cumsum(np.bincount(i1.ravel(), minlength=256))])
    n_in = cum[np.clip(np.ceil(lvl2 * lvl3).astype(int), 0, 256)].astype(float)  # #(i1 < t)
    for ll in range(len(lvl3) - 10):
        n_in[ll] = np.sum(n_in[ll:ll + 10]) / 10
    n_in[-10:] = max(n_in)

    if opts['lvlfun'] == 'lin':
        p = np.polyfit(lvl3[:10], n_in[:10], 1)
        n_in_pred = np.polyval(p, lvl3)
        lvlfun = (n_in - n_in_pred) / (n_in_pred + np.finfo(float).eps)
    else:
        from scipy.optimize import least_squares
        fun = lambda x: max(n_in) / (1 + np.exp(-x[0] * (lvl3 - x[1])))
        lvlfun = fun(least_squares(lambda x: n_in - fun(x), [60, 1.2]).x) / max(n_in)

    lvl4 = np.flatnonzero(lvlfun > opts['lvl5'])
    lvl4 = lvl3[lvl4[0] if lvl4.size else 1]
    i2b = i1 < (lvl2 * lvl4)

    i3 = cv2.morphologyEx(i2b.astype(np.uint8), cv2.MORPH_CLOSE,
                          morphology.disk(max(round(5 * morph_param), 1)))
    bw1 = measure.label(i3)
    seeds = np.unique(bw1[i2a])
    i5 = np.isin(bw1, seeds[seeds > 0])  # regions containing an Otsu pixel
    s5 = int(3.75 * opts['morphsc'])
    i5 = cv2.GaussianBlur(img_as_ubyte(i5), (0, 0), s5, s5)

    # COMPILE FEATURES AND CLUSTER.
    fs = np.stack([i12, i5, img_denoise], axis=2).astype(np.float32)
    features = fs if keep_features else None
    h, w, c = fs.shape
    fs = fs.reshape(-1, c)
    fs = (fs - fs.mean(0)) / fs.std(0)

    rng = np.random.default_rng(seed)
    sample = fs[rng.choice(len(fs), size=min(len(fs), n_sample), replace=False)]
    centres = KMeans(n_clusters=2, random_state=42, n_init=10).fit(sample).cluster_centers_
    labels = KMeans(n_clusters=2, init=centres, n_init=1).fit_predict(fs)
    bw = labels.reshape(h, w) == 1

    # Aggregates are the darker class.
    ind_max = np.argmax([img_denoise[bw].mean(), img_denoise[~bw].mean()])
    img_kmeans = bw == (ind_max == 0)
    if np.mean(img[img_kmeans == 1]) > np.mean(img[img_kmeans == 0]):
        img_kmeans = 1 - img_kmeans

    img_binary = rolling_ball(img_kmeans, pixsize, opts['morphsc'], opts['minsize'])
    return img_binary, img_kmeans, features


@named
def seg_kmeans(imgs: list, pixsizes: list, v: str = 'default', keep_features=False,
               n_sample=200_000, n_jobs=None):
    """
    k-means segmentation (Sipkens and Rogak, J. Aerosol Sci., 2021).

    Three feature layers (denoised image, adjusted Otsu threshold, texture/
    entropy) are clustered into two classes with k-means, followed by a
    rolling-ball transform. Options are loaded from agg/config/km.<v>.yaml.

    VERSIONS: 6+: three equally-weighted feature layers; 6.1: improved
    adjusted-threshold layer for clumpy aggregates; 6.2: s-curve fit for the
    adjusted threshold (not preferred).

    Returns a SegResult: .binary (final masks), .extra['kmeans'] (raw
    k-means masks before the rolling-ball transform) and, if keep_features,
    .extra['features'] (float32 H x W x 3 feature layers per image).
    n_jobs: images processed in parallel threads (None = up to 4, 1 = serial).

    CHANGED:
      * speed: k-means is first fitted on `n_sample` random pixels (n_init=10)
        and then refined on all pixels from those centres (n_init=1). This
        reaches the same optimum as fitting all pixels with n_init=10, up to
        sklearn's convergence tolerance: masks differ from the previous
        version in ~0.002-0.06 % of pixels on the sample images (IoU 0.997),
        all along aggregate boundaries.
      * speed: threshold counting and the seeded-region loop are vectorised
        (identical results); background fit is linear (see bg_subtract);
        images are processed in parallel threads.
      * memory: features are only kept if keep_features=True.
      * returns a SegResult instead of (imgs_binary, imgs_kmeans, feature_set).
    """
    opts = tools.load_config(os.path.join(CONFIG_DIR, f'km.{v}.yaml'))
    imgs, pixsizes = _listify(imgs, pixsizes)
    header('k-means', {
        'Config': f'km.{v}',
        'Device': describe_threads(_n_threads(n_jobs, len(imgs))),
        'Input': describe_input(len(imgs), pixsizes)}, kind='seg')
    out = _map(lambda k: _kmeans_one(imgs[k], pixsizes[k], opts, 42 + k, keep_features,
                                     n_sample),
               range(len(imgs)), n_jobs)
    extra = {'kmeans': [o[1] for o in out]}
    if keep_features:
        extra['features'] = [o[2] for o in out]
    return SegResult([o[0] for o in out], extra=extra, method=f'kmeans.{v}')


@named
def seg_otsu(imgs, pixsizes=None, *args, n_jobs=None):
    """
    Otsu thresholding + rolling_ball_double. Returns a SegResult.
    CHANGED: pixsizes may now be a numpy array (previously only list/scalar);
    images are processed in parallel threads (n_jobs); much faster
    morphology (identical results). Always returns a SegResult, also for a
    single image (previously a bare mask).
    """
    if pixsizes is None:
        raise ValueError('pixsizes is required.')
    imgs, pixsizes = _listify(imgs, pixsizes)

    def one(k):
        img = cv2.bilateralFilter(bg_subtract(imgs[k]), d=15, sigmaColor=650, sigmaSpace=1)
        bw = img > filters.threshold_otsu(img)
        return invert(rolling_ball_double(bw, pixsizes[k], *args))

    header('Otsu', {
        'Device': describe_threads(_n_threads(n_jobs, len(imgs))),
        'Input': describe_input(len(imgs), pixsizes)}, kind='seg')
    img_binary = _map(one, range(len(imgs)), n_jobs)
    return SegResult(img_binary, method='otsu')


@named
def seg_sam2(imgs, pixsizes=None, *args):
    """
    SAM2 via a subprocess (keeps matplotlib/Jupyter stable); see
    agg/sam2_segmenter.py.
    """
    import io, pickle, subprocess, sys
    imgs = as_list(imgs)
    buffer = io.BytesIO()
    pickle.dump([np.asarray(im) for im in imgs], buffer)  # plain arrays for the subprocess

    header('SAM2', {
        'Model': 'sam2.1_hiera_large.pt',  # model and device are set in sam2_segmenter.py
        'Device': 'CUDA, subprocess (no progress shown)',
        'Input': describe_input(len(imgs), pixsizes)}, kind='seg')
    process = subprocess.Popen([sys.executable, os.path.join(os.path.dirname(__file__),
                                                             'sam2_segmenter.py')],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE)
    stdout, _ = process.communicate(input=buffer.getvalue())
    imgs_binary = pickle.loads(stdout)
    textdone()
    return SegResult(list(imgs_binary), method='sam2')


@named
def seg_microsam(imgs, pixsizes=None, *, return_instances=False, **kwargs):
    """
    Standalone aggregate MicroSAM segmentation (see agg.microsam).
    Returns a SegResult with .labeled (MicroSAM instance labels), .info
    (instance_id of each label) and, with return_instances=True,
    .extra['records'].
    """
    from . import microsam
    imgs = as_list(imgs)
    binary, records = microsam.segment_standalone(imgs, pixsizes, return_instances=True, **kwargs)
    labeled, info = [], []
    for i, (b, recs) in enumerate(zip(binary, records)):
        lab = np.zeros(np.shape(b), np.int32)
        for k, r in enumerate(recs, start=1):
            x1, y1, x2, y2 = r['crop_box']
            lab[y1:y2, x1:x2][r['mask']] = k
            info.append({'img_id': i, 'label': k, 'instance_id': r['instance_id']})
        labeled.append(lab)
    extra = {'records': records} if return_instances else {}
    return SegResult(labeled=labeled, extra=extra, method='microsam',
                     info=pd.DataFrame(info, columns=['img_id', 'label', 'instance_id']))


@named
def seg_usamy(imgs, pixsizes=None, imgs_detect=None, *,
              yolo_opts=None, return_instances=False, **kwargs):
    """
    Detect aggregates with YOLO (atems.detect) and segment them with guided MicroSAM.

    imgs_detect : YOLO detections to reuse (default: run detect.detect_usamy_seg
                  with yolo_opts).
    Returns a SegResult with .labeled (one label per accepted instance;
    agg.Aggs uses it to keep touching instances separate), .detections, .info
    (per label: class_id, class_name, yolo_confidence, sam_predicted_iou,
    nmm_group_size, n_merged; agg.Aggs adds these as columns) and, with
    return_instances=True, .extra['records']. Overlapping SAM masks are merged
    into one aggregate (opts merge_mask_overlap, default 0.5; see
    microsam.segment_usamy).

    CHANGED: previously returned a tuple whose length and order depended on
    return_instances/return_detections. Detections are always returned, and
    return_detections was removed.
    """
    from .. import detect
    if not isinstance(imgs, (list, tuple, LazyList)):
        raise TypeError('imgs must be a list of images, e.g. [image].')
    if imgs_detect is None:
        imgs_detect = detect.detect_usamy_seg(imgs, **(yolo_opts or {}))

    from . import microsam
    labeled, rows, records = microsam.segment_usamy(imgs, imgs_detect, pixsizes,
                                                    return_instances=return_instances, **kwargs)
    info = pd.DataFrame([dict(img_id=i, **r) for i, rs in enumerate(rows) for r in rs],
                        columns=['img_id', 'label', 'class_id', 'class_name', 'yolo_confidence',
                                 'sam_predicted_iou', 'nmm_group_size', 'n_merged'])
    extra = {'records': records} if return_instances else {}
    return SegResult(labeled=labeled, detections=imgs_detect, extra=extra, method='usamy',
                     info=info)


@named
def seg_carboseg(imgs, pixsizes=None, opts=None):
    """
    CNN segmentation (carboseg ONNX classifier) + rolling-ball transform.
    Images are resized to the classifier's input size and back.
    CHANGED: the carboseg module is no longer reloaded on every call.
    """
    from . import carboseg
    imgs = list(imgs)
    sz = np.shape(imgs[0])
    pixsizes = per_image(pixsizes, len(imgs), 'pixsizes')
    imgs = [np.array(Image.fromarray(im.T).resize((2240, 1952))) for im in imgs]

    imgs_binary = carboseg.Classifier().run(imgs, pixsizes)
    for ii in range(len(imgs_binary)):
        imgs_binary[ii] = np.array(Image.fromarray(imgs_binary[ii]).resize(sz))
        if pixsizes[ii] is not None:
            imgs_binary[ii] = rolling_ball(imgs_binary[ii], pixsizes[ii], 0.8, 20).T
    return SegResult(list(imgs_binary), method='carboseg')



@named
def seg_circles(imgs, pixsizes=None, maxRadius=200):
    """Dark circular particles via the Hough transform (one mask per image)."""
    imgs_binary = []
    header('Hough circles', {
        'Device': describe_threads(1),
        'Options': f'radius 20–{maxRadius} px',
        'Input': describe_input(len(imgs), pixsizes)}, kind='seg')
    for img in tqdm(imgs):
        mask_all = np.zeros(img.shape, dtype=bool)
        img = cv2.bitwise_not(cv2.medianBlur(img, 7))
        circles = cv2.HoughCircles(img, cv2.HOUGH_GRADIENT, dp=1.9, minDist=60, param1=70,
                                   param2=55, minRadius=20, maxRadius=maxRadius)
        if circles is not None:
            for x, y, r in np.uint16(np.around(circles))[0]:
                mask = np.zeros(img.shape, np.uint8)
                cv2.circle(mask, (int(x), int(y)), int(r), 1, thickness=-1)
                mask = mask.astype(bool)
                ring = np.zeros(img.shape, np.uint8)
                cv2.circle(ring, (int(x), int(y)), int(r) + 10, 1, thickness=-1)
                ring = ring.astype(bool) & ~mask
                # Keep circles darker than their immediate surroundings.
                if np.percentile(img[mask], 30) > 1.05 * np.mean(img[ring]):
                    mask_all |= mask
        imgs_binary.append(mask_all)
    return SegResult(imgs_binary, method='circles')

