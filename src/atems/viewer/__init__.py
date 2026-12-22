"""
viewer: scroll through many images with mask overlays in a local web page.

    from atems import view
    viewer = view(imgs, seg, pixsizes=pixsizes, names=fns)   # or aggs.view()
    viewer.show()            # embed in a notebook (or open viewer.url in a browser)
    viewer.flagged_indices   # images flagged with 'f'
    bad = viewer.wait()      # optional: block until the page is closed, then stop
    viewer.stop()

The page is keyboard driven: arrows to move, f to flag, m to toggle the mask,
[ ] for fill opacity, o for outlines (opacity slider in the header), s for the scale bar, g to jump, wheel/drag to zoom/pan
(full resolution loads when zoomed in), ? for help. Flags are saved to
flags.json at once.

Primary particles: aggs.view(primaries='kook') (or 'hough_simple', a uSAMY
SegResult, or {'Hough': 'kook', 'uSAMY': seg_pp}) adds a Shade toggle (p):
primaries are shaded instead of the aggregates, whose outline turns black.
See primaries.py for the accepted inputs.

Circles: aggs.view() draws the da (amber) and dp (black) circles on each
aggregate, as aggs.show() does; c toggles them. aggs.view(circles=('da', 'dp',
'Rg'), dp_type='pcm') picks the circles and the dp column; circles=None for none.

It is for fast inspection. For detailed, saveable figures with vector
annotations use tools.show / aggs.show / aggs.gallery.

Images and masks are converted on demand (any dtype -> 8-bit JPEG previews,
palette PNG masks) and cached on disk (keyed by file path + mtime, or array
content), so revisiting is instant. Runs on the standard library only.
"""

from .server import view, Viewer, Dataset, DEFAULT_CACHE

__all__ = ['view', 'Viewer', 'Dataset', 'DEFAULT_CACHE', 'clear_cache']


def clear_cache(cache_dir=None):
    """Delete the viewer's disk cache (default: %TEMP%/atems_viewer_cache)."""
    import shutil
    shutil.rmtree(cache_dir or DEFAULT_CACHE, ignore_errors=True)
