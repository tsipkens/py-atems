"""
atems: analysis tools for TEM images of soot.

    from atems import tools, agg, pp

    imgs, pixsizes, fns = tools.load_imgs('images', detect=True)
    seg = agg.seg_kmeans(imgs, pixsizes, v='v6.1')
    aggs = agg.Aggs(seg.binary, pixsizes, imgs, fns)
    aggs = pp.pcm(aggs)

Subpackages
-----------
    atems.tools   loading/saving, plotting and browsing, small utilities
    atems.agg     aggregate segmentation (seg_*) and the Aggs table
    atems.pp      primary particle sizing (pcm, edm_sbs, ...)
    atems.det     YOLO detection (ONNX)
    atems.dm_lib  DM3/DM4 reader
    atems.legacy  old call signatures (kept for existing scripts)
"""

__version__ = '0.3.0'

from . import tools, agg, pp  # noqa: E402,F401
from .paths import MODEL_DIR  # noqa: E402,F401
