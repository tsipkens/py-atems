"""
Plotting for TEM images: raster images with *vector* annotations.

Layout
------
* Layer functions (``add_image``, ``add_masks``, ``add_circles``, ...) draw one
  thing onto one matplotlib Axes. Coordinates are image pixels (x = column,
  y = row), so annotations line up regardless of cropping or downsampling.
* ``draw`` composes the layers for one panel.
* ``show`` draws many images as a paged ``Browser``: arrow keys/slider in a
  GUI window (Qt/Tk/ipympl) or an ipywidgets slider in Jupyter (inline).
* ``save_fig`` writes PDF/SVG with the image embedded as a raster (at native
  resolution) and all annotations/text as editable vectors.

The image is the only raster element. Mask outlines/fills, circles, boxes,
text and the scale bar are all vector artists.
"""

import math
import os
import warnings

import numpy as np
import cv2
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.collections import PathCollection, PatchCollection, PolyCollection
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from matplotlib.patches import Circle
from matplotlib.path import Path
from scipy import ndimage

from .image import nice_length, scale_label

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
MASK_COLOR = (1.0, 0.0, 0.5)  # default binary-mask colour (pink, as before)

# Named categorical palettes (all colourblind-safe except 'legacy').
OKABE_ITO = ['#E69F00', '#56B4E9', '#009E73', '#F0E442', '#0072B2', '#D55E00', '#CC79A7',
             '#000000']
PALETTES = {
    'okabe_ito': OKABE_ITO,
    'tol_bright': ['#4477AA', '#EE6677', '#228833', '#CCBB44', '#66CCEE', '#AA3377', '#BBBBBB'],
    'tol_muted': ['#CC6677', '#332288', '#DDCC77', '#117733', '#88CCEE', '#882255', '#44AA99',
                  '#999933', '#AA4499'],
    'legacy': ['#ff0080', '#1e90ff', '#2ecc40', '#a259ff', '#00c9a7', '#ff5e3a'],
}
# Default per-instance colours: Okabe-Ito without black, yellow and orange,
# which would clash with the black Rg and amber da annotations.
# CHANGED: previously the 'legacy' palette.
PALETTE = ['#CC79A7', '#0072B2', '#009E73', '#D55E00', '#56B4E9']
ANNOT = dict(Rg='k', da='#ffc400', dp='w', encl='0.55', centroid='k')

# Settings shared by every browser; change with set_plot_defaults(...).
#   per_page         : images per page (tools.show, Aggs.show, legacy imshow*).
#                      CHANGED: was 9 (show) and 24 (legacy imshow*).
#   gallery_per_page : cropped aggregates per page in Aggs.gallery.
DEFAULTS = dict(per_page=4, gallery_per_page=24)


def set_plot_defaults(**kwargs):
    """Change browser defaults for this session, e.g. set_plot_defaults(per_page=9)."""
    unknown = set(kwargs) - set(DEFAULTS)
    if unknown:
        raise KeyError(f'Unknown plot setting(s) {sorted(unknown)}; options: {sorted(DEFAULTS)}.')
    DEFAULTS.update(kwargs)
    return dict(DEFAULTS)

_HALO = [patheffects.withStroke(linewidth=2, foreground='w')]  # NOTE: outlines text in PDF/SVG
_TEXT_BOX = dict(facecolor='w', alpha=0.7, edgecolor='none', pad=0.4, boxstyle='round,pad=0.15')  # keeps text editable


def _rgba(color, alpha=1.0):
    return mpl.colors.to_rgba(color, alpha)


def palette(colors=None, n=8):
    """
    Resolve a categorical palette to a list of colours.

    None                -> PALETTE
    'okabe_ito', 'tol_bright', 'tol_muted', 'legacy'
    'glasbey'           -> many distinct colours (needs the optional colorcet
                           package; falls back to 'tab20')
    a matplotlib colormap name ('tab10', 'Set2', 'viridis', ...) -> its colours
                           (n samples for continuous colormaps)
    a single colour or a list of colours
    """
    if colors is None:
        return PALETTE
    if isinstance(colors, str):
        key = colors.lower()
        if key in PALETTES:
            return PALETTES[key]
        if key.startswith('glasbey'):
            try:
                import colorcet
                return list(getattr(colorcet, key, colorcet.glasbey_dark))
            except ImportError:
                warnings.warn('colorcet is not installed; using tab20 instead of glasbey.')
                return list(mpl.colormaps['tab20'].colors)
        if colors in mpl.colormaps:
            cm = mpl.colormaps[colors]
            if isinstance(cm, mpl.colors.ListedColormap) and cm.N <= 32:
                return [tuple(c) for c in cm.colors]
            return [cm(v) for v in np.linspace(0.1, 0.9, n)]
        return [colors]
    if mpl.colors.is_color_like(colors) and not isinstance(colors, list):
        return [colors]
    return list(colors)


def value_norm(values, norm=None, vmin=None, vmax=None):
    """
    A matplotlib Normalize for colouring by a value (e.g. aggregate da).

    norm : None/'linear', 'log' (positive values only), 'centered' (symmetric
           about 0, for differences with a diverging colormap), or a Normalize.
    values may be an array or a {label: value} dict; vmin/vmax override.
    """
    if isinstance(norm, mpl.colors.Normalize):
        return norm
    v = np.asarray(list(values.values()) if isinstance(values, dict) else values,
                   dtype=float).ravel()
    v = v[np.isfinite(v)]
    if norm == 'log':
        v = v[v > 0]
        lo = vmin if vmin is not None else (v.min() if v.size else 1.0)
        hi = vmax if vmax is not None else (v.max() if v.size else 10.0)
        return mpl.colors.LogNorm(lo, max(hi, lo * (1 + 1e-9)))
    if norm == 'centered':
        half = max(abs(vmin or 0), abs(vmax or 0)) or (np.abs(v).max() if v.size else 1.0)
        return mpl.colors.CenteredNorm(0, half)
    if norm in (None, 'linear'):
        return mpl.colors.Normalize(vmin if vmin is not None else (v.min() if v.size else 0),
                                    vmax if vmax is not None else (v.max() if v.size else 1))
    raise ValueError(f"norm must be None, 'linear', 'log', 'centered' or a Normalize: {norm!r}")


def value_colors(values, cmap='viridis', norm=None, missing='0.6'):
    """{label: value} -> {label: RGBA}; non-finite / out-of-domain -> `missing`."""
    norm = value_norm(values, norm)
    cm = mpl.colormaps[cmap] if isinstance(cmap, str) else cmap
    out = {}
    for k, v in values.items():
        x = norm(float(v)) if np.isfinite(v) else np.ma.masked
        out[k] = _rgba(missing) if np.ma.is_masked(x) else cm(float(x))
    return out


def colorbar_decorator(norm, cmap='viridis', label=''):
    """Figure hook for Browser(decorate=...): one shared colorbar on the right."""
    def decorate(fig):
        w = fig.get_figwidth()
        fig.subplots_adjust(right=1 - 0.95 / w)
        cax = fig.add_axes([1 - 0.85 / w, 0.2, 0.1 / w, 0.6])
        cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
        cb.set_label(label, fontsize=8)
        cb.ax.tick_params(labelsize=7)
    return decorate


# ---------------------------------------------------------------------------
# Layers (one Axes, pixel coordinates)
# ---------------------------------------------------------------------------
def _window(shape, window):
    """Normalise window=(r0, r1, c0, c1) (None = full image), clipped to shape."""
    if window is None:
        return 0, shape[0], 0, shape[1]
    r0, r1, c0, c1 = (int(round(v)) for v in window)
    return max(r0, 0), min(r1, shape[0]), max(c0, 0), min(c1, shape[1])


def add_image(ax, img, *, cmap='gray', window=None, max_px=None, vmin=None, vmax=None):
    """
    Draw an image (raster) in pixel coordinates, optionally cropped to
    window=(r0, r1, c0, c1) and downsampled so its longest side <= max_px.
    Downsampling only affects the display; overlay coordinates are unchanged.
    """
    img = np.asarray(img)
    r0, r1, c0, c1 = _window(img.shape, window)
    sub = img[r0:r1, c0:c1]

    if max_px and max(sub.shape[:2]) > max_px:
        scale = max_px / max(sub.shape[:2])
        size = (max(1, round(sub.shape[1] * scale)), max(1, round(sub.shape[0] * scale)))
        if sub.dtype == bool:
            sub = sub.astype(np.uint8) * 255
        elif sub.dtype not in (np.uint8, np.uint16, np.int16, np.float32, np.float64):
            sub = sub.astype(np.float32)
        sub = cv2.resize(sub, size, interpolation=cv2.INTER_AREA)

    extent = (c0 - 0.5, c1 - 0.5, r1 - 0.5, r0 - 0.5)
    h = ax.imshow(sub, cmap=cmap if sub.ndim == 2 else None, extent=extent,
                  interpolation='antialiased', vmin=vmin, vmax=vmax, zorder=0)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_axis_off()
    return h


def _signed_area(c):
    x, y = c[:, 0], c[:, 1]
    return 0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _mask_path(mask, offset=(0, 0), simplify=0.0):
    """
    Vector outline of a binary mask as one compound Path (holes included).
    Vertices are at pixel centres; offset=(x0, y0) shifts to image coordinates.
    """
    contours, hier = cv2.findContours(np.ascontiguousarray(mask, dtype=np.uint8),
                                      cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE,
                                      offset=(int(offset[0]), int(offset[1])))
    if not contours:
        return None
    verts, codes = [], []
    for c, h in zip(contours, hier[0]):
        if simplify > 0 and len(c) > 8:
            c = cv2.approxPolyDP(c, simplify, True)
        c = c[:, 0, :].astype(float)
        if len(c) == 1:  # single pixel -> small square so it stays visible
            c = c + np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])
        # Outer contours and holes need opposite winding for correct fills.
        is_hole = h[3] >= 0
        if (_signed_area(c) < 0) != is_hole:
            c = c[::-1]
        verts += [c, c[:1]]
        codes += [Path.MOVETO] + [Path.LINETO] * (len(c) - 1) + [Path.CLOSEPOLY]
    return Path(np.concatenate(verts), codes)


def label_paths(labels, keep=None, window=None, simplify=0.0):
    """
    {label: Path} outlines for each non-zero label in an integer label image.
    `keep` restricts to a subset of labels; `window` restricts to a region.
    """
    labels = np.asarray(labels)
    r0, r1, c0, c1 = _window(labels.shape, window)
    lab = labels[r0:r1, c0:c1]
    if lab.dtype == bool:
        lab = lab.astype(np.uint8)
    keep = None if keep is None else set(int(k) for k in keep)
    paths = {}
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None or (keep is not None and k not in keep):
            continue
        p = _mask_path(lab[sl] == k, (sl[1].start + c0, sl[0].start + r0), simplify)
        if p is not None:
            paths[k] = p
    return paths


def add_paths(ax, paths, colors, *, fill=0.15, lw=1.0, ls='-', zorder=2):
    """Add Paths as one PathCollection (vector), with per-path colours."""
    if not paths:
        return None
    colors = [colors] * len(paths) if isinstance(colors, (str, tuple)) else list(colors)
    coll = PathCollection(
        paths,
        facecolors=[_rgba(c, fill) for c in colors] if fill else 'none',
        edgecolors=[_rgba(c) for c in colors] if lw else 'none',
        linewidths=lw, linestyles=ls, zorder=zorder)
    ax.add_collection(coll, autolim=False)
    return coll


def add_masks(ax, masks=None, labels=None, *, keep=None, window=None, color=MASK_COLOR,
              colors=None, fill=0.15, lw=1.0, simplify=0.0, values=None,
              value_cmap='viridis', norm=None):
    """
    Vector mask overlays.

    masks  : binary mask, drawn in a single `color`.
    labels : integer label image, one colour per instance (cycles `colors`,
             any palette name accepted by `palette`).
    values : {label: value} colours each labelled instance by value through
             `value_cmap` and `norm` (see value_norm); labels without a value
             are gray. Use a shared norm to compare colours across images.
    """
    out = []
    if masks is not None:
        masks = np.asarray(masks)
        r0, r1, c0, c1 = _window(masks.shape, window)
        p = _mask_path(masks[r0:r1, c0:c1] > 0, (c0, r0), simplify)
        out.append(add_paths(ax, [p] if p else [], color, fill=fill, lw=lw))
    if labels is not None:
        paths = label_paths(labels, keep=keep, window=window, simplify=simplify)
        if values is not None:
            vc = value_colors(values, value_cmap, norm)
            cols = [vc.get(k, _rgba('0.6')) for k in paths]
        else:
            colors = palette(colors)
            cols = [colors[(k - 1) % len(colors)] for k in paths]
        out.append(add_paths(ax, list(paths.values()), cols, fill=fill, lw=lw))
    return out


def add_instances(ax, records, *, colors=None, fill=0.2, lw=1.0, accepted_only=True):
    """
    Overlapping instance masks, e.g. microSAM particle/aggregate records.
    Each record has 'mask' (local or full-size) and optionally 'crop_box'
    (x1, y1, x2, y2) giving the offset of a local mask.
    """
    colors = palette(colors) if colors is not None else PALETTE[1:]
    paths, cols = [], []
    for ii, rec in enumerate(records or []):
        if accepted_only and rec.get('status', 'accepted') != 'accepted':
            continue
        if rec.get('mask') is None:
            continue
        offset = rec['crop_box'][:2] if rec.get('crop_box') is not None else (0, 0)
        p = _mask_path(rec['mask'], offset)
        if p is not None:
            paths.append(p)
            cols.append(colors[rec.get('detection_index', ii) % len(colors)])
    return add_paths(ax, paths, cols, fill=fill, lw=lw)


def add_circles(ax, x, y, r, *, color='k', lw=0.8, ls='-', zorder=3, label=None):
    """Unfilled circles (vector). x, y, r in pixels; non-finite radii are skipped."""
    x, y, r = (np.atleast_1d(np.asarray(v, dtype=float)) for v in (x, y, r))
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(r) & (r > 0)
    if not ok.any():
        return None
    coll = PatchCollection([Circle((a, b), c) for a, b, c in zip(x[ok], y[ok], r[ok])],
                           facecolor='none', edgecolor=color, linewidths=lw,
                           linestyles=ls, zorder=zorder, label=label)
    ax.add_collection(coll, autolim=False)
    return coll


def add_points(ax, x, y, *, marker='x', color='k', size=18, lw=0.8, zorder=4):
    return ax.scatter(x, y, marker=marker, c=color, s=size, linewidths=lw, zorder=zorder)


def add_boxes(ax, boxes, *, colors='#ffb000', lw=1.0, zorder=3):
    """XYXY boxes as vector rectangles."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    if not len(boxes):
        return None
    polys = [[(x1, y1), (x2, y1), (x2, y2), (x1, y2)] for x1, y1, x2, y2 in boxes]
    coll = PolyCollection(polys, facecolors='none', edgecolors=colors,
                          linewidths=lw, zorder=zorder)
    ax.add_collection(coll, autolim=False)
    return coll


def add_text(ax, x, y, texts, *, color='k', size=7, offset=(5, 4), box=False, halo=False,
             **kwargs):
    """
    Text labels (vector, editable), offset from (x, y) by `offset` points.
    box=True puts a light translucent box behind the text (off by default).
    halo=True uses a stroke instead, but path effects turn text into outlines
    in PDF/SVG.
    """
    out = []
    for xi, yi, t in zip(np.atleast_1d(x), np.atleast_1d(y), texts):
        a = ax.annotate(str(t), (xi, yi), xytext=offset, textcoords='offset points',
                        color=color, fontsize=size, va='bottom', zorder=5,
                        annotation_clip=True,
                        bbox=_TEXT_BOX if box else None,
                        path_effects=_HALO if halo else None, **kwargs)
        a.set_clip_on(True)
        out.append(a)
    return out


def add_scalebar(ax, pixsize, *, frac=0.25, loc='lower right', color='k', size=8):
    """Vector scale bar sized to ~frac of the visible width (1/2/5 x 10^n nm)."""
    if pixsize is None or not np.isfinite(pixsize) or pixsize <= 0:
        return None
    from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
    x0, x1 = sorted(ax.get_xlim())
    y0, y1 = sorted(ax.get_ylim())
    length = nice_length(frac * (x1 - x0) * pixsize)
    if not np.isfinite(length):
        return None
    sb = AnchoredSizeBar(ax.transData, length / pixsize, scale_label(length), loc,
                         pad=0.3, borderpad=0.5, sep=2, frameon=False, color=color,
                         size_vertical=0.008 * (y1 - y0),
                         fontproperties=mpl.font_manager.FontProperties(size=size))
    ax.add_artist(sb)
    return sb


def add_detections(ax, detection, *, lw=1.0, size=6, show_text=True):
    """YOLO detection dict ('boxes', 'classes', 'class_names', 'confidences')."""
    boxes = np.asarray(detection.get('boxes', []), dtype=float).reshape(-1, 4)
    classes = np.asarray(detection.get('classes', np.zeros(len(boxes))), dtype=int)
    colors = [PALETTE[(c + 1) % len(PALETTE)] for c in classes]
    add_boxes(ax, boxes, colors=colors, lw=lw)
    if show_text and len(boxes):
        names = detection.get('class_names', [''] * len(boxes))
        conf = detection.get('confidences', [np.nan] * len(boxes))
        for jj, (b, c) in enumerate(zip(boxes, colors)):
            ax.text(b[0], b[1] - 4, f'{jj} {names[jj]} {float(conf[jj]):.2f}', color=c,
                    fontsize=size, va='bottom', clip_on=True, zorder=5,
                    bbox=dict(facecolor='k', alpha=0.55, edgecolor='none', pad=0.6))


def draw(ax, img, masks=None, labels=None, *, pixsize=None, window=None, keep=None,
         instances=None, detections=None, boxes=None, title=None, cmap='gray',
         color=MASK_COLOR, colors=None, fill=0.15, lw=1.0, scalebar=True, max_px=None,
         vmin=None, vmax=None, values=None, value_cmap='viridis', norm=None):
    """
    Draw one panel: raster image + vector overlays.

    masks      : binary mask (single colour); labels: integer label image
                 (one colour per instance, optionally only labels in `keep`).
    colors     : instance palette (list or name, see `palette`).
    values     : {label: value} to colour instances by value (value_cmap, norm).
    instances  : list of overlapping instance records (see add_instances).
    detections : YOLO detection dict; boxes: (N, 4) XYXY boxes.
    window     : (r0, r1, c0, c1) crop; max_px: display downsampling.
    """
    if img is None:  # no image -> draw the mask itself
        img = np.uint8(155 * ~(np.asarray(masks if masks is not None else labels) > 0) + 100)
    add_image(ax, img, cmap=cmap, window=window, max_px=max_px, vmin=vmin, vmax=vmax)
    add_masks(ax, masks, labels, keep=keep, window=window, color=color, colors=colors,
              fill=fill, lw=lw, values=values, value_cmap=value_cmap, norm=norm)
    if instances is not None:
        add_instances(ax, instances, colors=colors)
    if detections is not None:
        add_detections(ax, detections)
    if boxes is not None:
        add_boxes(ax, boxes)
    if scalebar:
        add_scalebar(ax, pixsize)
    if title is not None:
        ax.set_title(title, fontsize=8, pad=2)
    return ax


# ---------------------------------------------------------------------------
# Browser: paged grid of panels
# ---------------------------------------------------------------------------
_STATIC_BACKENDS = ('agg', 'pdf', 'svg', 'ps', 'cairo', 'pgf', 'template')


def _mode(interactive=None):
    """'gui' (event-driven window), 'widget' (Jupyter inline + ipywidgets) or 'static'."""
    if interactive is False:
        return 'static'
    backend = mpl.get_backend().lower()
    if 'inline' in backend:
        try:
            import ipywidgets  # noqa: F401
            return 'widget'
        except ImportError:
            return 'static'
    if backend in _STATIC_BACKENDS:
        return 'static'
    return 'gui'


def _grid(n, ncols=None):
    if ncols:
        return math.ceil(n / ncols), ncols
    nrows = max(1, int(math.floor(math.sqrt(n))))
    return nrows, math.ceil(n / nrows)


def _new_figure(n, ncols, panel_size, pyplot=True, nav=False):
    nrows, ncols = _grid(n, ncols)
    figsize = (ncols * panel_size, nrows * panel_size * 0.95 + (0.35 if nav else 0))
    fig = plt.figure(figsize=figsize) if pyplot else Figure(figsize=figsize)
    axes = fig.subplots(nrows, ncols, squeeze=False).ravel()
    fig.subplots_adjust(left=0.005, right=0.995, top=0.96 if n > 1 else 0.95,
                        bottom=(0.35 / figsize[1] + 0.01) if nav else 0.005,
                        wspace=0.02, hspace=0.1)
    return fig, axes


class Browser:
    """
    Page through many items (images, aggregates, ...) in a grid of panels.

    draw_item(ax, item, full_res) draws one item. Navigation:
      GUI window : <- / -> (or PgUp/PgDn), Home/End, slider; double-click a
                   panel to open it alone at full resolution.
      Jupyter    : ipywidgets slider + buttons (inline backend), or the GUI
                   behaviour with `%matplotlib widget`.
      Scripts    : b.next(), b.prev(), b.goto(page), b.save(...).

    decorate : callable fig -> None (or a list of them) applied to every
               figure, e.g. colorbar_decorator.
    """

    def __init__(self, items, draw_item, *, per_page=None, ncols=None, panel_size=3.2,
                 title_fn=None, page=0, interactive=None, full_res=False, decorate=None):
        self.items = list(items)
        if not self.items:
            raise ValueError('Nothing to show.')
        self.draw_item = draw_item
        self.title_fn = title_fn or str
        per_page = DEFAULTS['per_page'] if per_page is None else per_page
        self.per_page = max(1, min(int(per_page), len(self.items)))
        self.n_pages = math.ceil(len(self.items) / self.per_page)
        self.ncols, self.panel_size, self.full_res = ncols, panel_size, full_res
        self.decorate = [decorate] if callable(decorate) else list(decorate or [])
        self.mode = _mode(interactive)
        self.page = None

        nav = self.mode == 'gui' and self.n_pages > 1
        self.fig, self.axes = _new_figure(self.per_page, ncols, panel_size,
                                          pyplot=self.mode != 'widget', nav=nav)
        self._decorate(self.fig)
        self.fig._atems_browser = self  # keep callbacks alive with the figure

        if self.mode == 'gui':
            self._setup_gui(nav)
        elif self.mode == 'widget':
            self._setup_widgets()
        self.goto(page)
        if self.mode == 'static' and self.n_pages > 1 and interactive is None:
            print(f'Showing page 1/{self.n_pages} ({len(self.items)} items). '
                  'Use .next(), .goto(k) or .save_pages(...) for the rest.')

    # -- navigation ---------------------------------------------------------
    def page_items(self, page=None):
        page = self.page if page is None else page
        return self.items[page * self.per_page:(page + 1) * self.per_page]

    def goto(self, page):
        page = int(np.clip(page, 0, self.n_pages - 1))
        if page == self.page:
            return self
        self.page = page
        items = self.page_items()
        for k, ax in enumerate(self.axes):
            ax.clear()
            ax.set_axis_off()
            if k < len(items):
                self.draw_item(ax, items[k], self.full_res)
                ax.set_title(self.title_fn(items[k]), fontsize=8, pad=2)
                ax._atems_item = items[k]
            else:
                ax._atems_item = None
        if self.n_pages > 1:
            start = page * self.per_page
            self.fig.suptitle(f'page {page + 1}/{self.n_pages}  ·  items {start + 1}–'
                              f'{start + len(items)} of {len(self.items)}', fontsize=9)
        self._refresh()
        return self

    def next(self):
        return self.goto(self.page + 1)

    def prev(self):
        return self.goto(self.page - 1)

    def _decorate(self, fig):
        for fn in self.decorate:
            fn(fig)

    def _refresh(self):
        if self.mode == 'gui':
            if getattr(self, '_slider', None) is not None and self._slider.val != self.page + 1:
                self._slider.eventson = False
                self._slider.set_val(self.page + 1)
                self._slider.eventson = True
            self.fig.canvas.draw_idle()
        elif self.mode == 'widget':
            import io
            from IPython.display import Image, display
            self._slider_w.value = self.page + 1
            # Render to PNG ourselves: display(fig) relies on IPython's figure
            # formatter, which may not be registered yet in the first cell
            # (the figure then shows only as '<Figure size ... with N Axes>').
            buf = io.BytesIO()
            self.fig.savefig(buf, format='png', dpi=self.fig.dpi)
            self._out.clear_output(wait=True)
            with self._out:
                display(Image(data=buf.getvalue(), format='png'))

    # -- GUI (Qt/Tk/ipympl) -------------------------------------------------
    def _setup_gui(self, nav):
        for key in ('keymap.back', 'keymap.forward'):  # free the arrow keys
            mpl.rcParams[key] = [k for k in mpl.rcParams[key] if k not in ('left', 'right')]
        canvas = self.fig.canvas
        canvas.mpl_connect('key_press_event', self._on_key)
        canvas.mpl_connect('button_press_event', self._on_click)
        self._slider = None
        if nav:
            from matplotlib.widgets import Slider
            sax = self.fig.add_axes([0.3, 0.012, 0.4, 0.2 / self.fig.get_figheight()])
            self._slider = Slider(sax, 'page', 1, self.n_pages, valinit=1, valstep=1)
            self._slider.on_changed(lambda v: self.goto(int(v) - 1))
            self.fig.text(0.005, 0.012, '←/→ page · double-click: enlarge',
                          fontsize=7, color='0.4')
        try:
            canvas.manager.set_window_title(f'atems browser ({len(self.items)} items)')
        except AttributeError:
            pass

    def _on_key(self, event):
        step = {'right': 1, 'pagedown': 1, 'down': 1, 'left': -1, 'pageup': -1, 'up': -1}
        if event.key in step:
            self.goto(self.page + step[event.key])
        elif event.key == 'home':
            self.goto(0)
        elif event.key == 'end':
            self.goto(self.n_pages - 1)

    def _on_click(self, event):
        if event.dblclick and getattr(event.inaxes, '_atems_item', None) is not None:
            self.open(event.inaxes._atems_item)

    def open(self, item, panel_size=7.5):
        """Open a single item at full resolution in its own figure."""
        b = Browser([item], self.draw_item, per_page=1, panel_size=panel_size,
                    title_fn=self.title_fn, interactive=self.mode != 'static',
                    full_res=True, decorate=self.decorate)
        try:
            b.fig.show()
        except Exception:
            pass
        return b

    # -- Jupyter inline + ipywidgets ---------------------------------------
    def _setup_widgets(self):
        import ipywidgets as W
        from IPython.display import display
        self._out = W.Output()
        self._slider_w = W.IntSlider(value=1, min=1, max=self.n_pages, description='page',
                                     continuous_update=False)
        self._slider_w.observe(lambda ch: self.goto(ch['new'] - 1), names='value')
        prev, nxt = W.Button(description='◀', layout=W.Layout(width='40px')), \
            W.Button(description='▶', layout=W.Layout(width='40px'))
        prev.on_click(lambda _: self.prev())
        nxt.on_click(lambda _: self.next())
        controls = [prev, self._slider_w, nxt] if self.n_pages > 1 else []
        display(W.VBox([W.HBox(controls), self._out]))

    # -- saving --------------------------------------------------------------
    def render(self, page=None, items=None, ncols=None, panel_size=None, full_res=True):
        """Render a page (or explicit items) into a new, non-interactive Figure."""
        items = list(items) if items is not None else self.page_items(page)
        fig, axes = _new_figure(len(items), ncols or self.ncols,
                                panel_size or self.panel_size, pyplot=False)
        self._decorate(fig)
        for ax, item in zip(axes, items):
            self.draw_item(ax, item, full_res)
            ax.set_title(self.title_fn(item), fontsize=8, pad=2)
        for ax in axes[len(items):]:
            ax.set_axis_off()
        return fig

    def save(self, path, page=None, items=None, **kwargs):
        """Save the current page (or `page`/`items`) at full resolution."""
        render_kw = {k: kwargs.pop(k) for k in ('ncols', 'panel_size') if k in kwargs}
        fig = self.render(page, items, **render_kw)
        save_fig(fig, path, **kwargs)
        return path

    def save_pages(self, folder, fmt='pdf', prefix='page', **kwargs):
        """Save every page to folder/prefix_###.fmt."""
        os.makedirs(folder, exist_ok=True)
        return [self.save(os.path.join(folder, f'{prefix}_{p:03d}.{fmt}'), page=p, **kwargs)
                for p in range(self.n_pages)]

    def __repr__(self):
        return (f'<Browser: {len(self.items)} items, {self.per_page}/page, '
                f'page {self.page + 1}/{self.n_pages}, mode={self.mode}>')


# ---------------------------------------------------------------------------
# High-level entry point
# ---------------------------------------------------------------------------
def _as_list(x):
    """Image collection -> list. A 2D array or HxWx3/4 array is one image."""
    if x is None:
        return None
    if isinstance(x, np.ndarray):
        if x.ndim == 2 or (x.ndim == 3 and x.shape[-1] in (3, 4)):
            return [x]
        return list(x)
    if isinstance(x, (list, tuple)):
        return list(x)
    return [x]


def _per_image(x, n, name):
    """Broadcast a scalar or check a per-image list."""
    if x is None or np.isscalar(x):
        return [x] * n
    x = list(x)
    if len(x) != n:
        raise ValueError(f'{name} has {len(x)} entries but there are {n} images.')
    return x


def resolve_idx(idx, n):
    """None / int / slice / list / bool-array -> list of indices into range(n)."""
    if idx is None:
        return list(range(n))
    if isinstance(idx, slice):
        return list(range(n)[idx])
    idx = np.atleast_1d(np.asarray(idx))
    if idx.dtype == bool:
        return list(np.flatnonzero(idx))
    return [int(i) for i in idx]


def show(imgs, masks=None, *, labels=None, idx=None, pixsizes=None, instances=None,
         detections=None, titles=None, per_page=None, ncols=None, panel_size=3.2, page=0,
         interactive=None, max_px='auto', annotate=None, values=None, value_cmap='viridis',
         norm=None, colorbar=True, **style):
    """
    Browse images with vector overlays (one call for any number of images).

    Parameters
    ----------
    imgs       : image or list of images.
    masks      : binary mask(s), single colour.
    labels     : integer label image(s), one colour per instance
                 (colors='okabe_ito', 'tol_bright', 'glasbey', 'tab10', ...).
    values     : per-image {label: value} dicts; colours instances by value
                 with one shared `norm` ('log', 'centered', ...) and a
                 colorbar (colorbar=str sets its label; False hides it).
    idx        : which images (int, list, slice, bool array); order is kept.
    pixsizes   : nm/pixel (scalar or per image) -> vector scale bar.
    instances  : per-image lists of (overlapping) instance records.
    detections : per-image YOLO detection dicts.
    titles     : per-image titles (default: the index).
    per_page   : panels per page (default DEFAULTS['per_page'] = 4; change it for
                 all plots with tools.set_plot_defaults(per_page=9)).
                 Pages are browsed with arrow keys/slider.
    max_px     : display downsampling ('auto' = 1600 px when >1 panel per page).
                 Saving with Browser.save re-renders at full resolution.
    annotate   : optional callback annotate(ax, i) for extra layers.
    **style    : passed to `draw` (color, colors, fill, lw, scalebar, ...).

    Returns a Browser (.fig, .axes, .next(), .goto(), .save(), .save_pages()).
    """
    imgs = _as_list(imgs)
    n = len(imgs)
    masks = _per_image(_as_list(masks), n, 'masks')
    labels = _per_image(_as_list(labels), n, 'labels')
    pixsizes = _per_image(pixsizes, n, 'pixsizes')
    instances = _per_image(instances, n, 'instances')
    detections = _per_image(detections, n, 'detections')
    titles = _per_image(titles, n, 'titles') if titles is not None else None
    items = resolve_idx(idx, n)
    per_page = DEFAULTS['per_page'] if per_page is None else per_page
    if max_px == 'auto':
        max_px = 1600 if min(per_page, len(items)) > 1 else None

    decorate = []
    if values is not None:
        values = _per_image([values] if isinstance(values, dict) else values, n, 'values')
        norm = value_norm([v for i in items for v in (values[i] or {}).values()], norm)
        style.update(value_cmap=value_cmap, norm=norm)
        style.setdefault('fill', 0.4)
        if colorbar is not False:
            decorate.append(colorbar_decorator(norm, value_cmap,
                                               colorbar if isinstance(colorbar, str) else ''))

    def draw_item(ax, i, full_res=False):
        draw(ax, imgs[i], masks[i], labels[i], pixsize=pixsizes[i], instances=instances[i],
             detections=detections[i], max_px=None if full_res else max_px,
             values=values[i] if values is not None else None, **style)
        if annotate is not None:
            annotate(ax, i)

    return Browser(items, draw_item, per_page=per_page, ncols=ncols, panel_size=panel_size,
                   page=page, interactive=interactive, decorate=decorate,
                   title_fn=(lambda i: str(titles[i])) if titles else str)


def save_fig(fig, path, dpi=300, editable=True, native=True, **kwargs):
    """
    Save a figure for publication.

    PDF/SVG/EPS: images are embedded as rasters (at their native resolution
    when native=True); masks, circles, text and scale bars stay vectors, and
    text stays editable (Illustrator/Inkscape) when editable=True.
    PNG/TIF/JPG: everything is rasterised at `dpi`.
    """
    ext = os.path.splitext(path)[1].lower()
    vector = ext in ('.pdf', '.svg', '.eps', '.ps')
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)

    rc = {'svg.fonttype': 'none', 'pdf.fonttype': 42, 'ps.fonttype': 42} if editable else {}
    images = [im for im in fig.findobj(AxesImage)] if (vector and native) else []
    old = [im.get_interpolation() for im in images]
    try:
        for im in images:
            im.set_interpolation('none')  # embed the pixel data unresampled
        with mpl.rc_context(rc):
            fig.savefig(path, dpi=dpi, bbox_inches=kwargs.pop('bbox_inches', 'tight'),
                        **kwargs)
    finally:
        for im, o in zip(images, old):
            im.set_interpolation(o)
    return path


# ---------------------------------------------------------------------------
# Legacy API (thin wrappers around show/draw)
# ---------------------------------------------------------------------------
def _legacy_style(kwargs):
    style = {}
    if 'alpha' in kwargs:
        style['fill'] = kwargs.pop('alpha')
    if 'colors' in kwargs:
        style['color'] = tuple(np.atleast_2d(kwargs.pop('colors'))[0])
    if 'cmap' in kwargs:
        style['cmap'] = kwargs.pop('cmap')
    kwargs.pop('fast', None)
    style.update(kwargs)
    return style


def imshow0(img, pixsize=None, cmap='gray', ax=None):
    """Legacy: single image in `ax` (default current axes)."""
    ax = ax or plt.gca()
    draw(ax, img, pixsize=pixsize, cmap=cmap)
    return ax.images[-1]


def imshow_binary0(img, img_binary, pixsize=None, alpha=0.15, colors=[MASK_COLOR], ax=None,
                   fast=True):
    """Legacy: single image + binary mask in `ax` (default current axes)."""
    ax = ax or plt.gca()
    if isinstance(img, list):
        img = img[0]
    if isinstance(img_binary, list):
        img_binary = img_binary[0]
    draw(ax, img, img_binary, pixsize=pixsize, fill=alpha, color=tuple(colors[0]))
    return ax


def imshow(imgs, imgs_binary=None, idx=None, pixsizes=None, panel_size=3.5, show=True,
           **kwargs):
    """Legacy: tools.show (per_page from DEFAULTS unless given). Returns (fig, axes)."""
    if imgs_binary is not None and np.ndim(imgs_binary) < 2:  # legacy imshow(imgs, idx)
        idx, imgs_binary = imgs_binary, None
    pixsizes = kwargs.pop('pixsize', pixsizes)
    ax = kwargs.pop('ax', None)
    per_page = kwargs.pop('per_page', None)
    style = _legacy_style(kwargs)
    if ax is not None:  # draw a single image into the given axes
        draw(ax, _as_list(imgs)[0], None if imgs_binary is None else _as_list(imgs_binary)[0],
             pixsize=pixsizes if np.isscalar(pixsizes) else None, **style)
        return ax.figure, ax
    b = globals()['show'](imgs, imgs_binary, idx=idx, pixsizes=pixsizes, per_page=per_page,
                          panel_size=panel_size, **style)
    if show:
        plt.show()
    return b.fig, b.axes


def imshow_binary(imgs, imgs_binary, pixsizes=None, idx=None, panel_size=3.5, show=True,
                  **kwargs):
    """Legacy: images with binary mask overlays."""
    return imshow(imgs, imgs_binary, idx=idx, pixsizes=pixsizes, panel_size=panel_size,
                  show=show, **kwargs)


imshow2 = imshow
imshow_binary2 = imshow_binary


def imshow_beside(img, img_binary, pixsize=None, **kwargs):
    """Legacy: raw image beside the same image with its mask."""
    style = _legacy_style(kwargs)

    def draw_item(ax, k, full_res=False):
        draw(ax, img, img_binary if k else None, pixsize=pixsize, **style)

    return Browser([0, 1], draw_item, per_page=2, title_fn=lambda k: ('image', 'mask')[k])


def imshow_yolo(imgs, imgs_binary, detections, pixsizes=None, idx=None, show=True, **kwargs):
    """Legacy: binary masks plus YOLO detections."""
    b = globals()['show'](imgs, imgs_binary, idx=idx, pixsizes=pixsizes,
                          detections=detections, **_legacy_style(kwargs))
    if show:
        plt.show()
    return b


def imshow_usamy_pp(imgs, particles=None, pixsizes=None, show=True):
    """Legacy: individual usamy-pp particle masks on their source images."""
    b = globals()['show'](imgs, pixsizes=pixsizes, instances=particles)
    if show:
        plt.show()
    return b


def imshow_usamy_combined(imgs, aggregate_masks=None, particles=None, pixsizes=None, show=True):
    """Legacy: aggregate outlines and individual PP masks on source images."""
    b = globals()['show'](imgs, aggregate_masks, pixsizes=pixsizes, instances=particles,
                          fill=0)
    if show:
        plt.show()
    return b


def imshow_agg(Aggs, imgs=None, imgs_binary=None, idx=None, **kwargs):
    """Legacy: forwards to Aggs.imshow (requires an agg.Aggs object)."""
    if not hasattr(Aggs, 'imshow'):
        raise TypeError('imshow_agg now requires an agg.Aggs object '
                        '(see agg.Aggs / agg.analyze_binary).')
    return Aggs.imshow(idx, **kwargs)


# ---------------------------------------------------------------------------
# Other plots
# ---------------------------------------------------------------------------
def loghist(y, n=20):
    """
    Log-scale histogram of y with a lognormal fit. Returns (GMD, GSD).

    CHANGED: the least-squares fit now compares the lognormal pdf at the
    (geometric) bin centres with all bins. Previously, bin edges were used
    and the first bin was dropped, so fitted GMD/GSD may differ slightly.
    Non-positive and non-finite values are now ignored.
    """
    import scipy.stats as stats
    import scipy.optimize as op

    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y) & (y > 0)]
    x = np.logspace(np.log10(np.min(y)), np.log10(np.max(y)), n)
    dens, _ = np.histogram(y, bins=x)
    dens = dens / (np.log(x[1]) - np.log(x[0])) / len(y)

    plt.stairs(dens, x)
    plt.xscale('log')

    mu, sg = stats.norm.fit(np.log(y))
    print(f'y(stats) ~ logn(mu={np.exp(mu)}, sg={np.exp(sg)})')
    xm = np.sqrt(x[1:] * x[:-1])  # bin centres (log)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        t = op.fmin(lambda t: np.linalg.norm(stats.norm.pdf(np.log(xm), t[0], t[1]) - dens) ** 2,
                    x0=[mu, sg], disp=False)
    mu, sg = np.exp(t[0]), np.exp(t[1])
    print(f'y(fit) ~ logn(mu={mu}, sg={sg})\n')

    xmin, xmax = plt.xlim()
    xx = np.logspace(np.log10(xmin), np.log10(xmax), 100)
    plt.plot(xx, stats.norm.pdf(np.log(xx), np.log(mu), np.log(sg)), 'k', linewidth=2)
    return mu, sg
