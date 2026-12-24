"""
Aggs: linked tables of aggregates, images and primary particles, plus the
label images (see agg.tables and the README section 'Data structures').

Data model
----------
    aggs.images      one row per image (img_id = position): image_id (stable
                     key), fname, pixsize, height, width, status ('ok' or why
                     the image was rejected).
    aggs.df          one row per aggregate, scalar columns only. Index =
                     aggregate id; key (image_id, label); img_id = position.
    aggs.primaries   one row per primary particle, all methods (pp.*); key
                     (image_id, pp_id); label = aggregate under its centre.
    aggs.detections  one row per YOLO box; key (image_id, det_id).
    aggs.labels      integer label images (0 = background), one per image.
    aggs.imgs        source images (or None); a list or a LazyList.
    aggs.pp_masks    {image_id: {pp_id: mask}} for mask-shaped primaries.
    aggs.meta        results that are not tables (e.g. the pp.edm_sbs curve).

A mask is recovered exactly as labels[img_id] == label (within the bounding
box), so no per-aggregate masks are stored and touching instances stay
separate. Filtering (aggs[aggs.da > 50], aggs.query(...), aggs.sort(...))
returns a new Aggs with the same images, primaries and detections; joins
(aggs.particles(), aggs.view(primaries=...)) use only the aggregates kept.
pp methods (pp.pcm, ...) return a new Aggs with added columns.

Browsing and plotting
---------------------
    aggs                 summary + table (pretty in Jupyter)
    aggs.da, aggs['Rg']  columns; any DataFrame attribute is forwarded
    aggs.view()          scroll through all images + masks in the browser viewer
                         (fast; keyboard navigation, zoom, flagging)
    aggs.show(img_ids=)  static figure (<= 20 images) with masks, Rg/da/dp circles,
                         ids; .save('fig.pdf') for publication
    aggs.gallery()       static figure of cropped aggregates (sort_by='da', ...)
    aggs.show_agg(i)     one aggregate at full resolution
    aggs.to_napari()     everything in napari (large datasets)
"""

import copy
import gzip
import os
import pickle

import numpy as np
import pandas as pd
import cv2

from .. import tools
from ..utils import as_list, per_image, by_img_id, concat_lists, names_of, match_names, take
from ..tools.progress import tqdm2 as tqdm, header, describe_input
from .metrics import measure_labels, box_counting, gyration, get_perimeter2  # noqa: F401
from .result import SegResult
from . import tables as tb
from ..legacy._aggs_methods import LegacyAggsMixin

# Columns in display order (others, e.g. dp_pcm, are appended).
COLUMNS = ['id', 'img_id', 'image_id', 'label', 'fname', 'pixsize', 'num_pixels', 'area', 'da', 'Rg',
           'cx', 'cy', 'r0', 'c0', 'r1', 'c1', 'height', 'width', 'major_axis_length',
           'minor_axis_length', 'aspect_ratio', 'eccentricity', 'solidity',
           'feret_diameter_max', 'perimeter', 'circularity', 'encl_cx', 'encl_cy',
           'encl_r', 'encl_d', 'sphericity', 'Df']

DEFAULT_ANNOTATE = ('centroid', 'id', 'Rg', 'da', 'dp')


def _circle_legend(ax, annotate, has_dp):
    from matplotlib.lines import Line2D
    spec = [('Rg', dict(ls='--'), 'Rg'), ('da', {}, 'da / 2'), ('dp', {}, 'dp / 2'),
            ('encl', dict(ls=':'), 'encl. circle')]
    handles = [Line2D([], [], color=tools.ANNOT[k], label=lab, **kw) for k, kw, lab in spec
               if k in annotate and (k != 'dp' or has_dp)]
    if handles:
        leg = ax.legend(handles=handles, loc='upper left', fontsize=7, framealpha=0.7,
                        edgecolor='none', facecolor='0.85')


def _small_dtype(n):
    return np.uint8 if n < 256 else (np.uint16 if n < 65536 else np.int32)


def _dense(raw):
    """Instance labels -> (labels 1..n with 0 = background, input value of each)."""
    raw = np.asarray(raw)
    if raw.dtype.kind in 'iub' and raw.size and raw.min() >= 0:  # fast path
        uniq = np.flatnonzero(np.bincount(raw.ravel()))
        lut = np.zeros(int(uniq[-1]) + 1, np.int32)
        lut[uniq] = np.arange(len(uniq))
        lab = lut[raw]
    else:
        uniq, inv = np.unique(raw, return_inverse=True)
        lab = inv.reshape(raw.shape).astype(np.int32)
    if uniq[0] != 0:  # no background value present: every value is an instance
        lab += 1
        uniq = np.concatenate([[0], uniq])
    return lab, uniq


def _label_image(labeled, *, min_size=10, max_aggs=50, remove_edge_aggs=False,
                 max_coverage=0.25, max_edge_frac=0.2):
    """
    Sequential label image of the kept aggregates -> (label image, source,
    status). source[k - 1] is the input label of new label k. status is 'ok',
    or why the image was rejected (label image and source are then None).

    Image-level checks (unchanged in spirit from analyze_binary):
      * skip if aggregates not touching the border cover > max_coverage
        of the frame,
      * skip if any image edge is > max_edge_frac aggregate,
      * skip if no aggregates or more than max_aggs remain.
    Aggregates smaller than min_size px are removed; edge aggregates are
    removed if remove_edge_aggs. (Binary masks become 8-connected components;
    previously the size filter used 4-connectivity.)
    """
    lab, uniq = _dense(labeled)
    n = len(uniq) - 1
    if n <= 0:
        return None, None, 'no aggregates'

    fg = lab > 0
    area = np.bincount(lab.ravel(), minlength=n + 1)
    on_edge = np.zeros(n + 1, bool)
    on_edge[np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))] = True
    on_edge[0] = False

    if area[1:][~on_edge[1:]].sum() / lab.size > max_coverage:
        return None, None, f'aggregates cover > {max_coverage:g} of the image'
    edges = [fg[:, 0].mean(), fg[:, -1].mean(), fg[0].mean(), fg[-1].mean()]
    if max(edges) > max_edge_frac:
        return None, None, f'an image edge is > {max_edge_frac:g} aggregate'

    keep = area >= min_size
    keep[0] = False
    if remove_edge_aggs:
        keep &= ~on_edge
    n_keep = int(keep.sum())
    if n_keep == 0 or n_keep > max_aggs:
        return None, None, ('no aggregates after filtering' if n_keep == 0
                            else f'more than {max_aggs} aggregates')

    lut = np.zeros(n + 1, dtype=_small_dtype(n_keep))
    lut[keep] = np.arange(1, n_keep + 1)
    return lut[lab], uniq[keep], 'ok'


class Aggs(LegacyAggsMixin):
    """
    Table of aggregates with access to their images and masks (see module doc).
    Old method names (get_binary, get_crop, imshow, imshow1, ...) come from
    atems.legacy._aggs_methods.
    """

    def __init__(self, imgs_binary=None, pixsizes=1.0, imgs=None, fnames=None, *,
                 imgs_labeled=None, image_ids=None, remove_edge_aggs=False, maxagg=50,
                 min_size=10, max_coverage=0.25, max_edge_frac=0.2, verbose=True):
        """
        Parameters
        ----------
        imgs_binary  : binary mask or list of masks (one per image), or a
                       SegResult (its .labeled images are used).
        pixsizes     : nm/pixel, scalar or one per image.
        imgs         : source images (optional, used for display and pp methods
                       that need pixels); a list or a LazyList.
        fnames       : file names per image (optional; default: the names the
                       images or SegResult carry, see below).
        imgs_labeled : integer instance label images (e.g. from seg_usamy);
                       used instead of connected components of imgs_binary.
        image_ids    : stable image keys (default: from fnames, see
                       tables.make_image_ids).
        remove_edge_aggs, maxagg, min_size, max_coverage, max_edge_frac :
                       aggregate/image filters, see _label_image.

        A SegResult's per-instance columns (.info, e.g. class_id, class_name and
        yolo_confidence from seg_usamy) are added to the table, and its YOLO
        detections to aggs.detections (kind 'aggregate').

        Matching by file name: images from tools.load_imgs/load_dm carry their
        file names, and the seg_* methods copy them to the SegResult
        (.fnames). When the masks or imgs carry names, they are matched to
        fnames by name (full path, else file stem): they may be in another
        order or cover more images. If names cannot be matched, a
        NameMismatchWarning lists them and they are paired by position.
        Without names (plain lists, older SegResults) they are matched by
        position, as before.
        """
        info, dets, seg_names = None, None, None
        if isinstance(imgs_binary, SegResult):
            dets = imgs_binary.detections
            if imgs_labeled is None:
                imgs_labeled, info = imgs_binary.labeled, imgs_binary.info
                seg_names = names_of(imgs_binary)
        elif imgs_labeled is None and imgs_binary is not None:
            seg_names = names_of(imgs_binary)
            imgs_labeled = SegResult(as_list(imgs_binary)).labeled  # connected components
        if imgs_labeled is None:
            raise ValueError('Give imgs_binary or imgs_labeled.')
        seg_names = seg_names or names_of(imgs_labeled)
        img_names = names_of(imgs)
        src, imgs = as_list(imgs_labeled), as_list(imgs)
        if fnames is None:
            fnames = img_names or seg_names
        if fnames is not None and all(f is not None for f in fnames):
            fnames = list(fnames)
            idx = match_names(fnames, seg_names, 'masks') if seg_names else None
            if idx is not None:  # masks (and their info, detections) in the order of fnames
                src = take(src, idx)
                new = {old: k for k, old in enumerate(idx)}
                if info is not None:
                    info = info[info['img_id'].isin(new)].assign(img_id=lambda d: d['img_id'].map(new))
                if dets is not None:
                    dets = [dets[old] for old in idx]
            if img_names:
                imgs = take(imgs, match_names(fnames, img_names, 'imgs'))
        n = len(src)
        for what, x in (('fnames', fnames), ('imgs', imgs)):
            if x is not None and len(x) != n:
                raise ValueError(f'{len(x)} {what} for {n} masks; give one per image '
                                 '(or images and masks that carry their file names).')
        info_cols = [] if info is None else [c for c in info.columns if c not in ('img_id', 'label')]
        info = {} if info is None else {i: g.set_index('label')[info_cols]
                                        for i, g in info.groupby('img_id')}
        pixsizes = np.asarray(per_image(pixsizes, n, 'pixsizes'), dtype=float)
        fnames = list(fnames) if fnames is not None else [None] * n
        ids = tb.make_image_ids(fnames, n) if image_ids is None else list(image_ids)
        if len(set(ids)) != n:
            raise ValueError('image_ids must be unique, one per image.')

        self.imgs, self.labels, self.meta = imgs, [], {}
        rows, status = [], []
        if verbose:
            header('Analyzing aggregates', {'Input': describe_input(n, pixsizes)},
                   kind='seg', subtitle='Measuring size and shape')
        it = tqdm(range(n)) if verbose else range(n)
        for ii in it:
            lab, source, s = _label_image(src[ii], min_size=min_size, max_aggs=maxagg,
                                          remove_edge_aggs=remove_edge_aggs,
                                          max_coverage=max_coverage, max_edge_frac=max_edge_frac)
            status.append(s)
            if lab is None:  # rejected image: keep an empty label image (small dtype)
                self.labels.append(np.zeros(np.shape(src[ii]), np.uint8))
                continue
            self.labels.append(lab)
            res = measure_labels(lab, pixsizes[ii])
            m = len(res['num_pixels'])
            res.update(img_id=np.full(m, ii), image_id=ids[ii], label=np.arange(1, m + 1),
                       fname=[fnames[ii]] * m, pixsize=np.full(m, pixsizes[ii]))
            if info_cols:  # the method's columns of each kept instance
                vals = info.get(ii, pd.DataFrame(columns=info_cols)).reindex(source)
                res.update({c: vals[c].to_numpy() for c in info_cols})
            rows.append(pd.DataFrame(res))

        columns = COLUMNS + info_cols
        df = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=columns[1:])
        df.insert(0, 'id', np.arange(len(df)))
        self.df = df[columns]
        shapes = np.array([np.shape(lab)[:2] for lab in self.labels]).reshape(-1, 2)
        self.images = pd.DataFrame({'image_id': ids, 'fname': fnames, 'pixsize': pixsizes,
                                    'height': shapes[:, 0], 'width': shapes[:, 1],
                                    'status': status}).rename_axis('img_id')
        self.primaries = tb.empty(tb.PP_COLUMNS)
        self.detections = tb.detections_table(dets, ids, 'aggregate')
        self.pp_masks = {}

    # -- construction helpers ----------------------------------------------
    @classmethod
    def from_labels(cls, imgs_labeled, pixsizes=1.0, imgs=None, fnames=None, **kwargs):
        """Aggs from integer instance label images."""
        return cls(None, pixsizes, imgs, fnames, imgs_labeled=imgs_labeled, **kwargs)

    def _subset(self, df):
        new = copy.copy(self)  # shares images, labels and the other tables
        # Own copy of the (small, scalar) table: adding columns to a filtered
        # Aggs never touches the parent (and no SettingWithCopyWarning).
        new.df = df.copy()
        new.meta = dict(self.meta)
        return new

    def copy(self):
        """New Aggs with a copy of the table (image and label data are shared)."""
        return self._subset(self.df)

    def __setstate__(self, state):
        self.__dict__.update(state)
        if 'images' not in state:  # pickled before 0.4: build the linked tables
            self._upgrade(state)

    def _upgrade(self, state):
        meta = state.get('meta', {})
        n = len(self.labels)
        ids = tb.make_image_ids(state.get('fnames'), n)
        shapes = np.array([np.shape(lab)[:2] for lab in self.labels]).reshape(-1, 2)
        kept = set(self.df['img_id'])
        self.images = pd.DataFrame({
            'image_id': ids, 'fname': state.get('fnames') or [None] * n,
            'pixsize': np.asarray(state.get('pixsizes', np.nan), float) * np.ones(n),
            'height': shapes[:, 0], 'width': shapes[:, 1],
            'status': ['ok' if i in kept else 'rejected' for i in range(n)]}).rename_axis('img_id')
        self.df.insert(2, 'image_id', [ids[i] for i in self.df['img_id']])
        for k in ('pixsizes', 'fnames'):
            self.__dict__.pop(k, None)
        self.primaries, self.detections, self.pp_masks = tb.empty(tb.PP_COLUMNS), \
            tb.empty(tb.DET_COLUMNS), {}
        for method in ('kook', 'hough_simple'):
            if method in meta:
                self._set_primaries(method, circles=meta.pop(method))
        if 'usamy' in meta:
            self._set_primaries('usamy', records=meta.pop('usamy'))
            meta.pop('usamy_particles', None)
        if 'usamy_detections' in meta:
            d = by_img_id(meta.pop('usamy_detections'), n, 'detections')
            self.detections = tb.detections_table([d.get(i) for i in range(n)], ids, 'primary')
        self.meta = meta

    def assign(self, **columns):
        """New Aggs with columns added or replaced (like DataFrame.assign)."""
        return self._subset(self.df.assign(**columns))

    @classmethod
    def concat(cls, aggs_list, keys=None):
        """
        Combine several Aggs (images appended, img_id and aggregate ids
        renumbered). image_ids must be unique across the inputs; keys (one per
        Aggs, e.g. case names) prefix them as '<key>/<image_id>'.
        """
        parts = []
        for k, a in enumerate(aggs_list):
            a = a.copy()
            if keys is not None:
                a._rename_images({i: f'{keys[k]}/{i}' for i in a.images['image_id']})
            parts.append(a)
        ids = pd.concat([a.images['image_id'] for a in parts])
        if ids.duplicated().any():
            raise ValueError(f'Repeated image_ids {sorted(set(ids[ids.duplicated()]))[:5]}; '
                             'pass keys=[...] to tell the inputs apart.')
        new = copy.copy(parts[0])
        offsets = np.cumsum([0] + [len(a.labels) for a in parts[:-1]])
        new.df = pd.concat([a.df.assign(img_id=a.df['img_id'] + o) for a, o in zip(parts, offsets)],
                           ignore_index=True)
        new.df['id'] = new.df.index
        new.images = pd.concat([a.images for a in parts], ignore_index=True).rename_axis('img_id')
        new.primaries = tb.concat([a.primaries for a in parts], tb.PP_COLUMNS)
        new.detections = tb.concat([a.detections for a in parts], tb.DET_COLUMNS)
        new.pp_masks = {k: v for a in parts for k, v in a.pp_masks.items()}
        new.labels = concat_lists([a.labels for a in parts])
        new.imgs = None if any(a.imgs is None for a in parts) else \
            concat_lists([a.imgs for a in parts])
        new.meta = {}
        return new

    def _rename_images(self, mapping):
        """Rename image_ids in every table (in place; used on copies only)."""
        self.df['image_id'] = self.df['image_id'].map(mapping)
        self.images = self.images.assign(image_id=self.images['image_id'].map(mapping))
        self.primaries = self.primaries.assign(image_id=self.primaries['image_id'].map(mapping))
        self.detections = self.detections.assign(image_id=self.detections['image_id'].map(mapping))
        self.pp_masks = {mapping[k]: v for k, v in self.pp_masks.items()}

    # -- linked tables ----------------------------------------------------------
    @property
    def pixsizes(self):
        """nm/pixel per image (aggs.images.pixsize)."""
        return self.images['pixsize'].to_numpy(float)

    @property
    def fnames(self):
        """File name per image (aggs.images.fname; None if unknown)."""
        return [None if pd.isna(f) else f for f in self.images['fname']]

    @property
    def image_ids(self):
        return self.images['image_id'].tolist()

    def img_id_of(self, image_ids):
        """Position(s) (img_id) of the given image_id(s)."""
        pos = pd.Series(self.images.index, index=self.images['image_id'])
        return pos[image_ids] if np.ndim(image_ids) else int(pos[image_ids])

    def _by_img_id(self, x, name, field='particles'):
        """Per-image results -> {img_id: entry}, by file name or image_id where known (utils.by_img_id)."""
        return by_img_id(x, len(self.labels), name, image_ids=self.image_ids,
                         fnames=self.fnames, field=field)

    def _set_primaries(self, method, circles=None, records=None):
        """
        Replace the primaries of `method` (in place; used on new Aggs only).
        circles: {img_id: (centers (row, col), radii)}; records: {img_id: uSAMY records}.
        """
        parts, masks = [], {}
        for i, spec in sorted((circles or records or {}).items()):
            image_id, lab, pix = self.images['image_id'][i], self.labels[i], self.pixsizes[i]
            if circles is not None:
                parts.append(tb.circle_rows(image_id, *spec, lab, pix, method))
            else:
                rows, m = tb.mask_rows(image_id, spec, lab, pix, method)
                parts.append(rows)
                masks[image_id] = m
        old = self.primaries[self.primaries['method'] != method]
        self.primaries = tb.concat([old] + parts, tb.PP_COLUMNS)
        self.pp_masks = {k: {p: m for p, m in v.items() if not p.startswith(method + ':')}
                         for k, v in self.pp_masks.items()}
        for k, m in masks.items():
            self.pp_masks[k] = {**self.pp_masks.get(k, {}), **m}

    def particles(self, method=None, cols=()):
        """
        Primary particles of the aggregates in this table (one row each), with
        the aggregate id and the aggregate columns `cols`, e.g.
        aggs[aggs.da > 50].particles('usamy', cols=['da']).
        """
        pp = self.primaries if method is None else \
            self.primaries[self.primaries['method'] == method]
        cols = [c for c in cols if c not in ('id', 'image_id', 'label')]
        return pp.merge(self.df[['id', 'image_id', 'label', *cols]], on=['image_id', 'label'])

    def primary_shapes(self, method):
        """
        {img_id: circles (centers, radii) or uSAMY-style records} of one method,
        for aggs.view and tools.show(..., instances=...). All particles of the
        images, also those outside the aggregates of this table.
        """
        rows = self.primaries[self.primaries['method'] == method]
        pos = dict(zip(self.images['image_id'], self.images.index))
        return {pos[k]: tb.shapes(g, self.pp_masks.get(k, {}))
                for k, g in rows.groupby('image_id', sort=False)}

    def add_image_columns(self, info, on='fname'):
        """
        New Aggs with columns added to aggs.images, matched on `on` (e.g.
        tools.load_dm_meta(fd), on='fname'). Existing columns are kept.
        """
        key = (lambda s: s.map(lambda f: os.path.basename(str(f)))) if on == 'fname' else \
            (lambda s: s)  # file names are matched without their folder
        cols = [c for c in info.columns if c not in self.images.columns]
        lookup = info.set_axis(key(info[on])).loc[lambda d: ~d.index.duplicated(), cols]
        new = self.copy()
        new.images = pd.concat([self.images, lookup.reindex(key(self.images[on]))
                                .set_axis(self.images.index)], axis=1)
        return new

    # -- DataFrame-like access ---------------------------------------------
    def __len__(self):
        return len(self.df)

    def __getattr__(self, name):
        # Forward unknown attributes to the DataFrame (aggs.da, aggs.describe()).
        if name.startswith('_'):
            raise AttributeError(name)
        df = self.__dict__.get('df')
        if df is None:
            raise AttributeError(name)
        return getattr(df, name)

    def __getitem__(self, key):
        """
        aggs['da'] -> column; aggs[['da', 'Rg']] -> DataFrame;
        aggs[bool mask] / aggs[2:10] / aggs[[0, 4]] -> filtered Aggs.
        'centroid' (row, col) and 'bbox' (r0, c0, r1, c1) are available as
        derived tuple columns for backward compatibility.
        """
        df = self.df
        if isinstance(key, str):
            if key in df.columns:
                return df[key]
            if key == 'centroid':
                return pd.Series(list(zip(df.cy, df.cx)), index=df.index, name=key)
            if key == 'bbox':
                return pd.Series(list(zip(df.r0, df.c0, df.r1, df.c1)), index=df.index, name=key)
            raise KeyError(key)
        if isinstance(key, list) and key and all(isinstance(k, str) for k in key):
            return df[key]
        if isinstance(key, slice):
            return self._subset(df.iloc[key])
        key = key.values if isinstance(key, pd.Series) else np.asarray(key)
        if key.dtype == bool:
            return self._subset(df[key])
        return self._subset(df.loc[np.atleast_1d(key)])

    def __setitem__(self, key, value):
        self.df[key] = value

    @property
    def index(self):
        return self.df.index

    @property
    def loc(self):
        return self.df.loc

    @property
    def iloc(self):
        return self.df.iloc

    @property
    def imgs_binary(self):
        """Binary masks of the kept aggregates, one per image."""
        return [lab > 0 for lab in self.labels]

    @property
    def img_ids(self):
        """Images that contain at least one aggregate in this (filtered) table."""
        return list(pd.unique(self.df['img_id']))

    def query(self, expr, **kwargs):
        """Filter with a pandas query string, e.g. aggs.query('da > 50 and Df < 2')."""
        return self._subset(self.df.query(expr, **kwargs))

    def sort(self, by, ascending=True):
        return self._subset(self.df.sort_values(by, ascending=ascending))

    def by_image(self, img_id):
        return self._subset(self.df[self.df['img_id'] == img_id])

    def to_df(self, sig_figs=None):
        """The table (optionally a Styler rounded to sig_figs for display)."""
        if sig_figs is None or self.df.empty:
            return self.df
        return self.df.style.format(lambda v: f'{v:.{sig_figs}g}'
                                    if isinstance(v, (float, np.floating)) else v)

    # -- masks and crops -----------------------------------------------------
    def _row(self, i):
        return self.df.loc[i]

    def mask(self, i, crop=False, pad=0):
        """
        Exact boolean mask of aggregate i (index label).
        crop=True returns only the bounding box expanded by `pad` pixels and
        clipped to the image, so image-based operations on the crop (holes,
        distance maps, skeletons) give the same result as on the full mask.
        """
        row = self._row(i)
        lab = self.labels[int(row.img_id)]
        r0, c0, r1, c1 = int(row.r0), int(row.c0), int(row.r1), int(row.c1)
        if crop:
            return lab[max(r0 - pad, 0):r1 + pad, max(c0 - pad, 0):c1 + pad] == row.label
        full = np.zeros(lab.shape, bool)
        full[r0:r1, c0:c1] = lab[r0:r1, c0:c1] == row.label
        return full

    def masks(self, idx=None, **kwargs):
        idx = self.df.index if idx is None else np.atleast_1d(idx)
        return [self.mask(i, **kwargs) for i in idx]

    def image(self, img_id):
        """Source image (or a synthetic image from the mask if none was given)."""
        if self.imgs is not None:
            return self.imgs[img_id]
        return np.uint8(155 * (self.labels[img_id] == 0) + 100)

    def crop(self, i, pad=10):
        """Crop of the source image around aggregate i."""
        row = self._row(i)
        img = self.image(int(row.img_id))
        return img[max(int(row.r0) - pad, 0):int(row.r1) + pad,
                   max(int(row.c0) - pad, 0):int(row.c1) + pad]

    # -- display ------------------------------------------------------------
    def summary(self):
        n_img = len(self.labels)
        cols = [c for c in ('da', 'Rg', 'dp', 'Df', 'circularity') if c in self.df.columns]
        head = (f'Aggs: {len(self)} aggregates in {self.df.img_id.nunique()} of {n_img} '
                f'images  ({len(self.df.columns)} columns)')
        return head, self.df[cols].describe().T[['mean', 'std', 'min', '50%', 'max']]

    def __repr__(self):
        head, stats = self.summary()
        return f'{head}\n{stats.to_string(float_format=lambda v: f"{v:.4g}")}'

    def _repr_html_(self):
        head, stats = self.summary()
        return (f'<b>{head}</b>{stats.to_html(float_format=lambda v: f"{v:.4g}")}'
                f'{self.df._repr_html_()}')

    def _annotate(self, ax, rows, annotate, dp_col='dp', size=7):
        x, y, pix = rows.cx.values, rows.cy.values, rows.pixsize.values
        if 'encl' in annotate:
            tools.add_circles(ax, rows.encl_cx, rows.encl_cy, rows.encl_r,
                              color=tools.ANNOT['encl'], ls=':', lw=0.8)
        if 'Rg' in annotate:
            tools.add_circles(ax, x, y, rows.Rg / pix, color=tools.ANNOT['Rg'], ls='--', lw=0.8)
        if 'da' in annotate:
            tools.add_circles(ax, x, y, rows.da / 2 / pix, color=tools.ANNOT['da'], lw=1.2)
        if 'dp' in annotate and dp_col in rows.columns:
            tools.add_circles(ax, x, y, rows[dp_col].astype(float) / 2 / pix,
                              color=tools.ANNOT['dp'], lw=1.2)
        if 'centroid' in annotate:
            tools.add_points(ax, x, y)
        if 'id' in annotate:
            txt = rows.id.astype(str)
            if 'class_name' in rows.columns:
                txt = txt + '.' + rows.class_name.astype(str).str[:3]
            # Just past the corner of the centroid marker (s=18 -> ~2 pt half-width).
            tools.add_text(ax, x, y, txt, size=size, offset=(2.5, 1.5))

    @staticmethod
    def _color_by(sub, color_by, value_cmap, norm, colorbar, kwargs):
        """
        Shared colour scale for color_by (over every aggregate in `sub`, so
        colours compare across pages). Updates draw kwargs; returns the
        Grid decorators and a rows -> {label: value} function.
        """
        if color_by is None:
            return [], lambda rows: None
        if color_by not in sub.df.columns:
            raise KeyError(f'color_by: no column {color_by!r}.')
        norm = tools.value_norm(sub.df[color_by].astype(float).values, norm)
        kwargs.update(value_cmap=value_cmap, norm=norm)
        kwargs.setdefault('fill', 0.4)
        decorate = [tools.colorbar_decorator(norm, value_cmap, color_by)] if colorbar else []
        return decorate, lambda rows: dict(zip(rows.label.values,
                                               rows[color_by].astype(float).values))

    def show(self, idx=None, *, img_ids=None, annotate=DEFAULT_ANNOTATE, dp_type='',
             scalebar=True, color_by=None, value_cmap='viridis', norm=None,
             colorbar=True, **kwargs):
        """
        Static figure of the images containing these aggregates, with masks
        (one colour per aggregate) and annotations. At most 20 images
        (tools.DEFAULTS['max_panels']); scroll through all with aggs.view().

        idx      : aggregate ids to include (default: all in this table).
        img_ids  : alternatively, image ids to show.
        annotate : any of 'centroid', 'id', 'Rg', 'da', 'dp', 'encl'.
        dp_type  : use column 'dp_<type>' for the dp circle (e.g. 'pcm').
        color_by : column to colour aggregates by (e.g. 'da', 'Df', 'dp_pcm'),
                   with value_cmap ('viridis', 'cividis', 'plasma'; diverging
                   'berlin'/'vanimo'/'managua' with norm='centered'), norm
                   (None, 'log', 'centered') and a shared colorbar.
        **kwargs : passed to tools.Grid/tools.draw (fill, lw, panel_size, ncols,
                   max_panels, colors='okabe_ito'/'tol_bright'/'glasbey'/..., ...).
        """
        sub = self if idx is None else self[np.atleast_1d(idx)]
        items = list(img_ids) if img_ids is not None else sub.img_ids
        if not items:
            print('No aggregates to show.')
            return None
        dp_col = f'dp_{dp_type}' if dp_type else 'dp'
        groups = {k: g for k, g in sub.df.groupby('img_id')}
        grid_kw = {k: kwargs.pop(k) for k in ('ncols', 'panel_size', 'max_panels')
                   if k in kwargs}
        max_px = kwargs.pop('max_px', 1600 if len(items) > 1 else None)
        decorate, values = self._color_by(sub, color_by, value_cmap, norm, colorbar, kwargs)

        def draw_item(ax, img_id, full_res=False):
            rows = groups.get(img_id, sub.df.iloc[:0])
            tools.draw(ax, self.image(img_id), labels=self.labels[img_id],
                       keep=rows.label.values, pixsize=self.pixsizes[img_id] if scalebar else None,
                       max_px=None if full_res else max_px, values=values(rows), **kwargs)
            self._annotate(ax, rows, annotate, dp_col)

        def title(img_id):
            name = self.fnames[img_id]
            name = f' · {os.path.basename(str(name))}' if name else ''
            return f'{img_id}{name} ({len(groups.get(img_id, []))})'

        return tools.Grid(items, draw_item, title_fn=title, decorate=decorate, **grid_kw)

    def gallery(self, idx=None, *, sort_by=None, ascending=False, pad=20,
                annotate=DEFAULT_ANNOTATE, dp_type='', title_cols=('da',),
                scalebar=True, legend=False, color_by=None, value_cmap='viridis', norm=None,
                colorbar=True, **kwargs):
        """
        Static figure of cropped aggregates (at most 20; choose with idx or sort_by).

        idx      : aggregate ids (default: all, in table order or sort_by).
        sort_by  : column to sort by, e.g. 'da' (descending by default).
        pad      : padding around the bounding box [px].
        title_cols: columns shown in each panel title.
        legend   : add a legend for the circles to each panel.
        color_by : colour each aggregate by a column (see Aggs.show).
        """
        sub = self if idx is None else self[np.atleast_1d(idx)]
        if sort_by is not None:
            sub = sub.sort(sort_by, ascending=ascending)
        if not len(sub):
            print('No aggregates to show.')
            return None
        dp_col = f'dp_{dp_type}' if dp_type else 'dp'
        grid_kw = {k: kwargs.pop(k) for k in ('ncols', 'panel_size', 'max_panels')
                   if k in kwargs}
        decorate, values = self._color_by(sub, color_by, value_cmap, norm, colorbar, kwargs)
        kwargs.setdefault('fill', 0.1)

        def draw_item(ax, i, full_res=False):
            row = sub.df.loc[[i]]
            r = row.iloc[0]
            img_id = int(r.img_id)
            # Square window around the bounding box.
            half = max(r.r1 - r.r0, r.c1 - r.c0) / 2 + pad
            cr, cc = (r.r0 + r.r1) / 2, (r.c0 + r.c1) / 2
            window = (cr - half, cr + half, cc - half, cc + half)
            tools.draw(ax, self.image(img_id), labels=self.labels[img_id], keep=[r.label],
                       window=window, pixsize=r.pixsize if scalebar else None,
                       values=values(row), **kwargs)
            self._annotate(ax, row, [a for a in annotate if a != 'id'], dp_col)
            if legend:
                _circle_legend(ax, annotate, dp_col in row.columns)

        def title(i):
            r = sub.df.loc[i]
            vals = '  '.join(f'{c}={r[c]:.4g}' for c in title_cols if c in r)
            return f'{i}  {vals}'

        return tools.Grid(list(sub.df.index), draw_item, title_fn=title, decorate=decorate,
                          **grid_kw)

    def show_agg(self, idx=0, pad=50, dp_type='', legend=True, **kwargs):
        """One aggregate (or a few) cropped, with Rg/da/dp circles and a legend."""
        idx = np.atleast_1d(idx)
        return self.gallery(idx, pad=pad, dp_type=dp_type, max_panels=len(idx), legend=legend,
                            panel_size=kwargs.pop('panel_size', 6 if len(idx) == 1 else 3.5),
                            title_cols=('da', 'Rg', f'dp_{dp_type}' if dp_type else 'dp'),
                            **kwargs)

    def view(self, img_ids=None, primaries=None, circles=('da', 'dp'), dp_type='', **kwargs):
        """
        Scroll through the images in the browser viewer (atems.viewer), with
        each image's aggregates as a colour-per-aggregate mask and a scale bar.
        Fast for hundreds of images; flag images with 'f'.

        img_ids  : images to include (default: all images, including ones
                   without aggregates). Masks show only aggregates in this table,
                   so aggs[aggs.da > 50].view() shows just the large ones.
        primaries : primary particles to shade instead of the aggregates (Shade
                   toggle, key p; the aggregate outline turns black). One source
                   or a dict {name: source} to switch between methods:
                     'kook' / 'hough_simple' / 'usamy'  a method in aggs.primaries
                                              (pp.hough_kook2, pp.hough_simple, pp.usamy)
                     SegResult                pp.seg_usamy (matched by file name
                                              if it has .fnames)
                     list per img_id          (centers, radii), uSAMY records or labels
                     (or {img_id: ...} / {image_id: ...})
                   Only particles centred inside an aggregate of this table are shown.
        circles  : circles drawn on each aggregate (Circles toggle, key c), any of
                   'da' (amber), 'dp' (black), 'Rg' (black, dashed), as in
                   aggs.show(); None or () for none. dp is skipped if the column
                   is missing (run a pp method first).
        dp_type  : use column 'dp_<type>' for the dp circle (e.g. 'pcm').
        Images are named by aggs.images.image_id (also in flags.json).
        **kwargs : passed to atems.viewer.view (flags_path, port, open_browser, ...).

        Returns a Viewer: .show() embeds it in a notebook, .flagged_indices gives
        flagged img_ids (e.g. aggs.query('img_id not in @bad')), .stop().
        """
        from ..viewer.server import view, _common_dir
        from ..viewer.primaries import default_name
        ids = list(range(len(self.labels))) if img_ids is None else \
            [int(i) for i in np.atleast_1d(img_ids)]

        def pp_source(src):  # -> one entry per viewed image
            if isinstance(src, str):
                key = {'hough': 'kook', 'hough_kook2': 'kook', 'simple': 'hough_simple',
                       'usamy_pp': 'usamy'}.get(src.lower(), src.lower())
                if key not in set(self.primaries['method']):
                    func = {'kook': 'hough_kook2'}.get(key, key)
                    raise ValueError(f"No '{key}' primaries in aggs.primaries; run "
                                     f"aggs = pp.{func}(aggs) first.")
                src = self.primary_shapes(key)
            else:
                src = self._by_img_id(src, 'primaries')
            return [src.get(i) for i in ids]

        if primaries is not None:
            if not isinstance(primaries, dict):
                primaries = {default_name(primaries): primaries}
            primaries = {k: pp_source(v) for k, v in primaries.items()}
        keep = {k: g.label.values for k, g in self.df.groupby('img_id')}

        def mask(i):
            lab = self.labels[i]
            kept = keep.get(i, ())
            if len(kept) == int(lab.max()):  # every aggregate is in this table
                return lab
            return np.where(np.isin(lab, kept), lab, 0).astype(lab.dtype)

        circ = None
        if circles:
            circles = [circles] if isinstance(circles, str) else list(circles)
            bad = set(circles) - {'da', 'dp', 'Rg'}
            if bad:
                raise ValueError(f"circles: unknown {sorted(bad)}; use 'da', 'dp', 'Rg'.")
            dp_col = f'dp_{dp_type}' if dp_type else 'dp'
            pix = self.df.pixsize.astype(float)
            radius = {'da': self.df.da.astype(float) / 2 / pix,
                      'Rg': self.df.Rg.astype(float) / pix}  # same radii as _annotate
            if dp_col in self.df.columns:
                radius['dp'] = self.df[dp_col].astype(float) / 2 / pix
            cols = {k: radius[k].values for k in circles if k in radius}
            by_img = {}
            for j, (k, x, y) in enumerate(zip(self.df.img_id.values, self.df.cx.values,
                                              self.df.cy.values)):
                by_img.setdefault(int(k), []).append(
                    {'x': x, 'y': y, **{c: v[j] for c, v in cols.items()}})
            circ = [by_img.get(i, []) for i in ids]

        names = [self.images['image_id'][i] for i in ids]
        return view([self.image(i) for i in ids], [mask(i) for i in ids],
                    pixsizes=[self.pixsizes[i] for i in ids], names=names, ids=ids,
                    flags_dir=_common_dir([self.fnames[i] for i in ids]),
                    primaries=primaries, circles=circ, **kwargs)

    def to_napari(self, viewer=None):
        """
        Open images, aggregate labels and per-aggregate points (with all table
        columns as features, shown on hover) in napari.
        """
        import napari
        shape = np.max([lab.shape for lab in self.labels], axis=0)

        def stack(arrs, dtype):
            out = np.zeros((len(arrs), *shape), dtype)
            for k, a in enumerate(arrs):
                out[k, :a.shape[0], :a.shape[1]] = a
            return out

        viewer = viewer or napari.Viewer()
        viewer.add_image(stack([tools.to_uint8(self.image(k)) for k in range(len(self.labels))],
                               np.uint8), name='images')
        keep = [np.isin(lab, self.df.label[self.df.img_id == k]) * lab
                for k, lab in enumerate(self.labels)]
        viewer.add_labels(stack(keep, np.int32), name='aggregates', opacity=0.35)
        pts = self.df[['img_id', 'cy', 'cx']].to_numpy(float)
        features = self.df.select_dtypes('number').reset_index(drop=True)
        viewer.add_points(pts, name='centroids', features=features, size=12,
                          symbol='cross', face_color='yellow', text='id')
        return viewer

    # -- matching / IO --------------------------------------------------------
    def match_detections(self, detections=None, iou_threshold=0.5, overwrite=False):
        """
        New Aggs with YOLO classes assigned to aggregates by box matching (see
        match_detects_to_aggs). Not needed after seg_usamy, whose classes are
        exact: that raises a ValueError unless overwrite=True.
        """
        return match_detects_to_aggs(self, detections, iou_threshold, overwrite)

    def save(self, fname, images=True):
        """
        Save to a single compressed file (gzip pickle), e.g. 'data/aggs.pkl.gz'.
        Label images compress to almost nothing; the source images dominate
        the size, so use images=False to store only the table and masks.
        """
        folder = os.path.dirname(fname)
        if folder:
            os.makedirs(folder, exist_ok=True)
        obj = self if images else self._subset(self.df)
        if not images:
            obj.imgs = None
        with gzip.open(fname, 'wb', compresslevel=3) as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load(fname):
        with gzip.open(fname, 'rb') as f:
            return pickle.load(f)

    def save_dir(self, path, images=False, image_dir=None):
        """
        Save as a folder of portable files: CSV tables, PNG label images and
        npz particle masks (see agg.store). Source images are referenced by
        their path relative to a common image root; images=True copies them
        into the folder too. image_dir: folder the fnames are relative to
        (needed for load_dm results, whose fnames are names only).
        """
        from .store import save_dir
        save_dir(self, path, images, image_dir)

    @classmethod
    def load_dir(cls, path, lazy=True, image_dir=None):
        """
        Load a folder written by save_dir. lazy=True reads label and source
        images on first use (a few are cached). Source images come from the
        folder, else from the saved image root (found relative to this folder,
        then by absolute path); image_dir replaces that root, e.g. for images
        moved to another folder.
        """
        from .store import load_dir
        return load_dir(cls, path, lazy, image_dir)

    def to_excel(self, fname, **kwargs):
        self.df.to_excel(fname, index=False, **kwargs)


# =============================================================================
# FUNCTIONS
# (analyze_binary and the DataFrame helpers get_binary, crop, autocrop,
#  crop_agg, imshow, match, overlap are in atems.legacy.agg.)
# =============================================================================
def _iou_matrix(boxes_a, boxes_b):
    """Pairwise IoU of XYXY boxes, shape (N, M)."""
    a = np.asarray(boxes_a, dtype=float).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=float).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    iw = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / np.maximum(area(a)[:, None] + area(b)[None, :] - inter, 1e-6)


MATCH_COLUMNS = ['det_id', 'class_id', 'class_name', 'yolo_confidence', 'match_iou']


def match_detects_to_aggs(aggs, detections=None, iou_threshold=0.5, overwrite=False):
    """
    New Aggs with YOLO aggregate boxes matched to aggregate bounding boxes
    (Hungarian, 1-to-1 within each image, IoU >= iou_threshold). Adds det_id,
    class_id, class_name, yolo_confidence and match_iou (NaN if unmatched).

    detections : YOLO dicts (a list per img_id, {img_id: det} or
                 {image_id: det}), a SegResult (its .detections, matched by file
                 name if it has .fnames) or a detections table; stored in
                 aggs.detections (kind 'aggregate').
                 Default: the 'aggregate' rows already in aggs.detections.

    For an Aggs built without classes (binary masks, label images, other
    seg_*). An Aggs built from a seg_usamy SegResult already has the exact
    class of each aggregate, and this approximate match would replace it, so
    that raises a ValueError unless overwrite=True. Re-matching is allowed.
    """
    from scipy.optimize import linear_sum_assignment
    if 'class_id' in aggs.df and 'match_iou' not in aggs.df and not overwrite:
        raise ValueError(
            'This Aggs already has exact YOLO classes from seg_usamy (class_id, '
            'class_name, yolo_confidence); box matching would replace them with '
            'approximate ones. Pass overwrite=True to do it anyway.')
    new = aggs.copy()
    if detections is None:
        det = aggs.detections[aggs.detections['kind'] == 'aggregate']
    else:
        if not isinstance(detections, pd.DataFrame):
            d = aggs._by_img_id(detections, 'detections', field='detections')
            detections = tb.detections_table([d.get(i) for i in range(len(aggs.labels))],
                                             aggs.image_ids, 'aggregate')
        det = detections[detections['kind'] == 'aggregate']
        other = aggs.detections[aggs.detections['kind'] != 'aggregate']
        new.detections = tb.concat([other, det], tb.DET_COLUMNS)

    out = pd.DataFrame(np.nan, index=aggs.df.index, columns=MATCH_COLUMNS, dtype=object)
    boxes = {k: g for k, g in det.groupby('image_id')}
    for image_id, sub in aggs.df.groupby('image_id'):
        d = boxes.get(image_id)
        if d is None:
            continue
        iou = _iou_matrix(d[['x1', 'y1', 'x2', 'y2']], sub[['c0', 'r0', 'c1', 'r1']])
        p, t = linear_sum_assignment(1 - iou)
        keep = iou[p, t] >= iou_threshold
        p, t = p[keep], t[keep]
        vals = d[['det_id', 'class_id', 'class_name', 'confidence']].to_numpy(object)[p]
        out.loc[sub.index[t], MATCH_COLUMNS] = np.column_stack([vals, iou[p, t]])
    new.df = new.df.drop(columns=MATCH_COLUMNS, errors='ignore').join(out.infer_objects())
    return new
