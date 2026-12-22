"""
Aggs: a lightweight table of aggregates plus the images they came from.

Data model
----------
    aggs.df        pandas DataFrame, one row per aggregate, scalar columns only.
                   Index = aggregate id. Every row knows its image (img_id)
                   and its integer label in that image's label image (label).
    aggs.labels    list of integer label images (0 = background), one per image.
    aggs.imgs      list of the source images (or None).
    aggs.pixsizes  nm/pixel per image; aggs.fnames: file names per image.

A mask is recovered exactly as labels[img_id] == label (within the bounding
box), so no per-aggregate masks are stored and touching instances stay
separate. Filtering (aggs[aggs.da > 50], aggs.query(...), aggs.sort(...))
returns a new Aggs that shares the image data. pp methods (pp.pcm, ...)
return a new Aggs with added columns; aggs.meta holds non-tabular results.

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
from ..utils import as_list, per_image, by_img_id
from ..tools.progress import tqdm2 as tqdm
from .metrics import measure_labels, box_counting, gyration, get_perimeter2  # noqa: F401
from .result import SegResult
from ..legacy._aggs_methods import LegacyAggsMixin

# Columns in display order (others, e.g. dp_pcm, are appended).
COLUMNS = ['id', 'img_id', 'label', 'fname', 'pixsize', 'num_pixels', 'area', 'da', 'Rg',
           'cx', 'cy', 'r0', 'c0', 'r1', 'c1', 'height', 'width', 'major_axis_length',
           'minor_axis_length', 'aspect_ratio', 'eccentricity', 'solidity',
           'feret_diameter_max', 'perimeter', 'circularity', 'encl_cx', 'encl_cy',
           'encl_r', 'encl_d', 'sphericity', 'Df']
# Added when built from a SegResult that carries YOLO classes (seg_usamy).
CLASS_COLUMNS = ['class_id', 'class_name', 'yolo_confidence']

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


def _label_image(binary=None, labeled=None, *, min_size=10, max_aggs=50,
                 remove_edge_aggs=False, max_coverage=0.25, max_edge_frac=0.2,
                 return_source=False):
    """
    Build a sequential label image (or None if the image is rejected).
    With return_source=True, returns (label_image, source) where source[k - 1]
    is the input label value (labeled) of new label k; (None, None) if rejected.

    Image-level checks (unchanged in spirit from analyze_binary):
      * skip if aggregates not touching the border cover > max_coverage
        of the frame,
      * skip if any image edge is > max_edge_frac aggregate,
      * skip if no aggregates or more than max_aggs remain.
    Aggregates smaller than min_size px (8-connected; previously the size
    filter used 4-connectivity) are removed; edge aggregates are removed if
    remove_edge_aggs.
    """
    rejected = (None, None) if return_source else None
    if labeled is not None:
        raw = np.asarray(labeled)
        uniq, inv = np.unique(raw, return_inverse=True)
        lab = inv.reshape(raw.shape).astype(np.int32)
        if uniq[0] != 0:  # no background value present
            lab += 1
            uniq = np.concatenate([[0], uniq])
        n = int(lab.max())
    else:
        b = np.ascontiguousarray(np.asarray(binary) > 0, dtype=np.uint8)
        n, lab = cv2.connectedComponents(b, connectivity=8, ltype=cv2.CV_32S)
        n -= 1
        uniq = np.arange(n + 1)  # source = connected-component number
    if n <= 0:
        return rejected

    fg = lab > 0
    area = np.bincount(lab.ravel(), minlength=n + 1)
    on_edge = np.zeros(n + 1, bool)
    on_edge[np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))] = True
    on_edge[0] = False

    if area[1:][~on_edge[1:]].sum() / lab.size > max_coverage:
        return rejected
    edges = [fg[:, 0].mean(), fg[:, -1].mean(), fg[0].mean(), fg[-1].mean()]
    if max(edges) > max_edge_frac:
        return rejected

    keep = area >= min_size
    keep[0] = False
    if remove_edge_aggs:
        keep &= ~on_edge
    n_keep = int(keep.sum())
    if n_keep == 0 or n_keep > max_aggs:
        return rejected

    lut = np.zeros(n + 1, dtype=_small_dtype(n_keep))
    lut[keep] = np.arange(1, n_keep + 1)
    return (lut[lab], uniq[keep]) if return_source else lut[lab]


class Aggs(LegacyAggsMixin):
    """
    Table of aggregates with access to their images and masks (see module doc).
    Old method names (get_binary, get_crop, imshow, imshow1, ...) come from
    atems.legacy._aggs_methods.
    """

    def __init__(self, imgs_binary=None, pixsizes=1.0, imgs=None, fnames=None, *,
                 imgs_labeled=None, remove_edge_aggs=False, maxagg=50, min_size=10,
                 max_coverage=0.25, max_edge_frac=0.2, verbose=True):
        """
        Parameters
        ----------
        imgs_binary  : binary mask or list of masks (one per image), or a
                       SegResult (its .labeled images are used if present).
        pixsizes     : nm/pixel, scalar or one per image.
        imgs         : source images (optional, used for display only).
        fnames       : file names per image (optional).
        imgs_labeled : integer instance label images (e.g. from seg_usamy);
                       used instead of connected components of imgs_binary.
        remove_edge_aggs, maxagg, min_size, max_coverage, max_edge_frac :
                       aggregate/image filters, see _label_image.

        A SegResult from seg_usamy also carries the YOLO class of each instance
        (.extra['classes']); these become the columns class_id, class_name and
        yolo_confidence.
        """
        classes = None  # per image: {input label: {'class_id', 'class_name', ...}}
        if isinstance(imgs_binary, SegResult):
            if imgs_labeled is None and imgs_binary.labeled is not None:
                imgs_labeled = imgs_binary.labeled
                classes = (imgs_binary.extra or {}).get('classes')
            imgs_binary = imgs_binary.binary
        self.meta = {}  # results that are not per-aggregate (e.g. pp.edm_sbs curve)
        src = imgs_labeled if imgs_labeled is not None else imgs_binary
        if src is None:
            raise ValueError('Give imgs_binary or imgs_labeled.')
        src = as_list(src)
        n = len(src)

        self.imgs = as_list(imgs)
        self.pixsizes = np.asarray(per_image(pixsizes, n, 'pixsizes'), dtype=float)
        self.fnames = list(fnames) if fnames is not None else [None] * n
        self.labels = []

        rows = []
        if verbose:
            print('Analyzing aggregates:')  # before the bar, so it isn't split
        it = tqdm(range(n)) if verbose else range(n)
        for ii in it:
            lab, source = _label_image(None if imgs_labeled is not None else src[ii],
                                       src[ii] if imgs_labeled is not None else None,
                                       min_size=min_size, max_aggs=maxagg,
                                       remove_edge_aggs=remove_edge_aggs,
                                       max_coverage=max_coverage, max_edge_frac=max_edge_frac,
                                       return_source=True)
            if lab is None:  # rejected image: keep an empty label image (small dtype)
                self.labels.append(np.zeros(np.shape(src[ii]), np.uint8))
                continue
            self.labels.append(lab)
            res = measure_labels(lab, self.pixsizes[ii])
            m = len(res['num_pixels'])
            res.update(img_id=np.full(m, ii), label=np.arange(1, m + 1),
                       fname=[self.fnames[ii]] * m, pixsize=np.full(m, self.pixsizes[ii]))
            if classes is not None:
                info = [classes[ii].get(int(s), {}) for s in source]
                res.update(class_id=[c.get('class_id', -1) for c in info],
                           class_name=[c.get('class_name') for c in info],
                           yolo_confidence=[c.get('yolo_confidence', np.nan) for c in info])
            rows.append(pd.DataFrame(res))
        if verbose:
            print('DONE.\n')  # as the other stages (YOLO, uSAM, ...)

        columns = COLUMNS + (CLASS_COLUMNS if classes is not None else [])
        df = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=columns[1:])
        df.insert(0, 'id', np.arange(len(df)))
        self.df = df[columns]

    # -- construction helpers ----------------------------------------------
    @classmethod
    def from_labels(cls, imgs_labeled, pixsizes=1.0, imgs=None, fnames=None, **kwargs):
        """Aggs from integer instance label images."""
        return cls(None, pixsizes, imgs, fnames, imgs_labeled=imgs_labeled, **kwargs)

    def _subset(self, df):
        new = copy.copy(self)  # shares imgs/labels lists
        # Own copy of the (small, scalar) table: adding columns to a filtered
        # Aggs never touches the parent (and no SettingWithCopyWarning).
        new.df = df.copy()
        new.meta = dict(self.meta)
        return new

    def copy(self):
        """New Aggs with a copy of the table (image and label data are shared)."""
        return self._subset(self.df)

    def __setstate__(self, state):
        state.setdefault('meta', {})  # Aggs pickled before meta existed
        self.__dict__.update(state)

    def assign(self, **columns):
        """New Aggs with columns added or replaced (like DataFrame.assign)."""
        return self._subset(self.df.assign(**columns))

    @classmethod
    def concat(cls, aggs_list):
        """Combine several Aggs (images are appended; ids are renumbered)."""
        new = copy.copy(aggs_list[0])
        new.meta = {}
        new.imgs, new.labels, new.fnames, dfs = [], [], [], []
        pix = []
        for a in aggs_list:
            df = a.df.copy()
            df['img_id'] += len(new.labels)
            dfs.append(df)
            new.labels += a.labels
            new.imgs = None if (new.imgs is None or a.imgs is None) else new.imgs + a.imgs
            new.fnames += a.fnames
            pix.append(a.pixsizes)
        new.pixsizes = np.concatenate(pix)
        new.df = pd.concat(dfs, ignore_index=True)
        new.df['id'] = new.df.index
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
            tools.add_text(ax, x, y, txt, size=size)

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

    def view(self, img_ids=None, primaries=None, **kwargs):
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
                     'kook' / 'hough_simple'  circles from pp.hough_kook2 /
                                              pp.hough_simple (aggs.meta)
                     'usamy'                  particles from pp.usamy (aggs.meta)
                     SegResult                pp.seg_usamy
                     list per img_id          (centers, radii), uSAMY records or labels
                     (or {img_id: ...})
                   Only particles centred inside an aggregate of this table are shown.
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
                if key not in self.meta:
                    func = {'kook': 'hough_kook2'}.get(key, key)
                    raise ValueError(f"No '{key}' primaries in aggs.meta; run "
                                     f"aggs = pp.{func}(aggs) first.")
                src = self.meta[key]
            else:
                src = by_img_id(src, len(self.labels), 'primaries')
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

        names = [os.path.splitext(os.path.basename(str(self.fnames[i])))[0]
                 if self.fnames[i] else f'img_{i:04d}' for i in ids]
        return view([self.image(i) for i in ids], [mask(i) for i in ids],
                    pixsizes=[self.pixsizes[i] for i in ids], names=names, ids=ids,
                    flags_dir=_common_dir([self.fnames[i] for i in ids]),
                    primaries=primaries, **kwargs)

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
    def match_detections(self, imgs_detect, iou_threshold=0.5, overwrite=False):
        """
        Assign YOLO classes to aggregates by box matching (see
        match_detects_to_aggs). Not needed after seg_usamy, whose classes are
        exact: that raises a ValueError unless overwrite=True.
        """
        return match_detects_to_aggs(imgs_detect, self, iou_threshold, overwrite)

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


def match_detects_to_aggs(imgs_detect, aggs, iou_threshold=0.5, overwrite=False):
    """
    Match YOLO boxes to aggregate bounding boxes (Hungarian, 1-to-1) and store
    the matched class name in aggs['class_name']. Returns per-image details.

    For an Aggs built without classes (binary masks, label images, other
    seg_*). An Aggs built from a seg_usamy SegResult already has the exact
    class of each aggregate (class_id, class_name, yolo_confidence), and this
    approximate match would replace it, so that raises a ValueError unless
    overwrite=True (which also drops class_id and yolo_confidence).
    """
    from scipy.optimize import linear_sum_assignment
    df = aggs.df
    if 'class_id' in df.columns:
        if not overwrite:
            raise ValueError(
                'This Aggs already has exact YOLO classes from seg_usamy (class_id, '
                'class_name, yolo_confidence); box matching would replace them with '
                'approximate ones. Pass overwrite=True to do it anyway.')
        df.drop(columns=['class_id', 'yolo_confidence'], errors='ignore', inplace=True)
    df['class_name'] = None
    results = []
    for img_id, det in enumerate(imgs_detect):
        sub = df[df['img_id'] == img_id]
        target = sub[['c0', 'r0', 'c1', 'r1']].to_numpy(float)
        pred = np.asarray(det.get('boxes', []), dtype=float).reshape(-1, 4)
        conf = det.get('confidences', [])
        iou = _iou_matrix(pred, target)

        def rec(p, t):
            return {'pred_index': int(p), 'agg_df_index': int(sub.index[t]),
                    'iou': float(iou[p, t]),
                    'confidence': float(conf[p]) if len(conf) > p else None}

        one, overlap = [], []
        if iou.size:
            for p, t in zip(*linear_sum_assignment(1 - iou)):
                if iou[p, t] >= iou_threshold:
                    one.append(rec(p, t))
            overlap = [rec(p, t) for p, t in zip(*np.nonzero(iou >= iou_threshold))]
        for m in one:
            df.loc[m['agg_df_index'], 'class_name'] = det['class_names'][m['pred_index']]
        results.append({'img_id': img_id, 'image_shape': det.get('image_shape'),
                        'iou_matrix': iou, 'one_to_one_matches': one,
                        'overlapping_matches': overlap})
    return results
