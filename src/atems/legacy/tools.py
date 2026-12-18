"""
Legacy view of atems.tools: everything in atems.tools, plus the old plotting
wrappers (imshow*, thin wrappers around tools.show/draw), old aliases and the
old load_imgs return value.
"""

import numpy as np
import matplotlib.pyplot as plt

from .. import tools as _tools
from ..utils import as_list as _as_list

# Everything from atems.tools (including its submodules tools.plot, ...).
globals().update({k: v for k, v in vars(_tools).items()
                  if not (k.startswith('__') and k.endswith('__'))})
__path__ = []  # lets `import tools.progress` resolve through the root shim

from ..tools import draw, show as _show, Browser, MASK_COLOR  # noqa: E402
from ..tools.image import to_rgb as _rgb  # noqa: E402,F401  (old name)
from ..tools.files import load_dm as load_dm3  # noqa: E402,F401  (old name)


def load_imgs(fd=None, n=None, detect=False):
    """Old return value: a bare list of images when detect=False."""
    out = _tools.load_imgs(fd, n, detect)
    return out if detect else out.imgs


# ---------------------------------------------------------------------------
# Old plotting API (moved from atems.tools.plot)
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
    b = _show(imgs, imgs_binary, idx=idx, pixsizes=pixsizes, per_page=per_page,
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
    b = _show(imgs, imgs_binary, idx=idx, pixsizes=pixsizes, detections=detections,
              **_legacy_style(kwargs))
    if show:
        plt.show()
    return b


def imshow_usamy_pp(imgs, particles=None, pixsizes=None, show=True):
    """Legacy: individual usamy-pp particle masks on their source images."""
    b = _show(imgs, pixsizes=pixsizes, instances=particles)
    if show:
        plt.show()
    return b


def imshow_usamy_combined(imgs, aggregate_masks=None, particles=None, pixsizes=None, show=True):
    """Legacy: aggregate outlines and individual PP masks on source images."""
    b = _show(imgs, aggregate_masks, pixsizes=pixsizes, instances=particles, fill=0)
    if show:
        plt.show()
    return b


def imshow_agg(Aggs, imgs=None, imgs_binary=None, idx=None, **kwargs):
    """Legacy: forwards to Aggs.imshow (requires an agg.Aggs object)."""
    if not hasattr(Aggs, 'imshow'):
        raise TypeError('imshow_agg now requires an agg.Aggs object (see agg.Aggs).')
    return Aggs.imshow(idx, **kwargs)
