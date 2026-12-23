"""SegResult: the common return type of the agg.seg_* and pp.seg_* methods."""

from functools import partial, wraps

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage

from ..utils import LazyList, names_of
from .tables import make_image_ids

GEOMETRY = ['img_id', 'label', 'area_px', 'x1', 'y1', 'x2', 'y2']


def components(binary):
    """8-connected components of a mask -> int32 label image (0 = background)."""
    b = np.ascontiguousarray(np.asarray(binary) > 0, dtype=np.uint8)
    return cv2.connectedComponents(b, connectivity=8, ltype=cv2.CV_32S)[1]


def _components(binaries, i):
    return components(binaries[i])


def _positive(labels, i):
    return np.asarray(labels[i]) > 0


def label_table(lab, img_id=0):
    """One row per label in a label image: img_id, label, area_px, bounding box (x2, y2 exclusive)."""
    lab = np.asarray(lab)
    area = np.bincount(lab.ravel())
    rows = [(img_id, k + 1, int(area[k + 1]), s[1].start, s[0].start, s[1].stop, s[0].stop)
            for k, s in enumerate(ndimage.find_objects(lab)) if s is not None]
    return pd.DataFrame(rows, columns=GEOMETRY)


class SegResult:
    """
    Output of a segmentation method; every list has one entry per image.

    labeled    : integer label images, one label per instance (0 = background).
                 Methods that separate touching instances (usamy, microsam)
                 give them; for the others they are the 8-connected components
                 of `binary`, computed per image on access.
    binary     : bool masks (labeled > 0 when the method gave labels).
    instances  : DataFrame, one row per instance: img_id, label, area_px, x1,
                 y1, x2, y2 (pixels) plus the method's columns (`info`), e.g.
                 class_id, class_name, yolo_confidence for usamy. Computed on
                 first access.
    info       : the method's per-instance columns (img_id, label, ...), or None.
                 Only seg_usamy (YOLO class, confidences) and seg_microsam
                 (instance_id) give them; the other methods leave it None, so
                 use `instances` for a table that always exists.
                 agg.Aggs adds them to the aggregate table.
    is_instance: True if the method gave instance labels.
    detections : YOLO detection dicts used as prompts (usamy), else None.
    extra      : other outputs, e.g. seg_kmeans 'kmeans' (raw masks), 'features';
                 usamy/microsam 'records' (return_instances=True); pp.seg_usamy
                 'particles'.
    method     : name of the method.
    fnames     : source file of each image (from the images of tools.load_imgs /
                 load_dm, or seg_*(..., fnames=)), or None. agg.Aggs and
                 pp.usamy use it to match entries to images by file name
                 (position if None). image_ids gives the matching Aggs keys.

    agg.Aggs(seg, pixsizes, imgs, fnames) accepts a SegResult directly.
    """
    fnames = None  # (also for pickles from before fnames)

    def __init__(self, binary=None, labeled=None, detections=None, extra=None, method='',
                 info=None, fnames=None):
        if binary is None and labeled is None:
            raise ValueError('Give binary masks or label images.')
        self.is_instance = labeled is not None
        self._labeled = labeled if labeled is None or isinstance(labeled, LazyList) \
            else list(labeled)
        self._binary = None if self.is_instance else \
            (binary if isinstance(binary, LazyList) else list(binary))
        self.detections, self.extra, self.method = detections, extra or {}, method
        self.info, self._instances = info, None
        self.fnames = None if fnames is None else list(fnames)

    @property
    def image_ids(self):
        """Image keys from fnames (as in agg.Aggs.images), or None without names."""
        return None if self.fnames is None else make_image_ids(self.fnames, len(self))

    @property
    def labeled(self):
        if self._labeled is None:
            return LazyList(partial(_components, self._binary), len(self._binary))
        return self._labeled

    @property
    def binary(self):
        if self._binary is None:
            return LazyList(partial(_positive, self._labeled), len(self._labeled))
        return self._binary

    @property
    def instances(self):
        if self._instances is None:
            geo = [label_table(lab, i) for i, lab in enumerate(self.labeled)]
            geo = pd.concat(geo, ignore_index=True) if geo else pd.DataFrame(columns=GEOMETRY)
            if self.info is not None:
                geo = geo.merge(self.info, on=['img_id', 'label'], how='left')
            self._instances = geo
        return self._instances

    def __len__(self):
        return len(self._binary if self._binary is not None else self._labeled)

    def __getitem__(self, i):
        """Binary mask of image i (seg[i] is shorthand for seg.binary[i])."""
        return self.binary[i]

    def __iter__(self):
        # Guard against accidental tuple unpacking of the old return values
        # (e.g. `imgs_binary, _, _ = agg.seg_kmeans(...)`), which would
        # otherwise silently unpack the list of masks.
        raise TypeError('SegResult is not iterable; use .binary (and .labeled, '
                        '.instances, .detections, .extra). Old tuple returns: atems.legacy.')

    def __setstate__(self, state):
        if 'binary' in state:  # pickled before 0.4 (a dataclass with binary/labeled fields)
            extra = state.get('extra') or {}
            classes = extra.pop('classes', None)
            info = None if classes is None else pd.DataFrame(
                [dict(img_id=i, label=k, **c) for i, d in enumerate(classes) for k, c in d.items()])
            self.__init__(state['binary'], state.get('labeled'), state.get('detections'),
                          extra, state.get('method', ''), info)
        else:
            self.__dict__.update(state)

    def __repr__(self):
        parts = [f'{len(self)} images', 'labeled' if self.is_instance else 'binary']
        if self.fnames is not None:
            parts.append('named')
        if self.info is not None:
            parts.append('info=' + ','.join(c for c in self.info.columns
                                            if c not in ('img_id', 'label')))
        if self.detections is not None:
            parts.append('detections')
        if self.extra:
            parts.append('extra=' + ','.join(self.extra))
        return f"SegResult({self.method or '?'}: {', '.join(parts)})"


def named(seg_fn):
    """
    Decorator for the seg_* methods: the SegResult gets the file names of the
    images (imgs.fnames, as tools.load_imgs/load_dm give them, or an explicit
    fnames= keyword), so it can be matched to images by name.
    """
    @wraps(seg_fn)
    def wrapper(imgs, *args, fnames=None, **kwargs):
        res = seg_fn(imgs, *args, **kwargs)
        names = list(fnames) if fnames is not None else names_of(imgs)
        if names is not None:
            if len(names) != len(res):
                raise ValueError(f'fnames: {len(names)} names for {len(res)} images.')
            res.fnames = names
        return res
    return wrapper
