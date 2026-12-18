"""
Primary particles as vector shapes for the viewer (drawn as SVG in the page).

Accepted per-image inputs (all in full-resolution image pixels):
    (centers, radii)        Hough circles, centers as (row, col)
                            (pp.hough_kook2 / pp.hough_simple -> aggs.meta[...])
    {'centers', 'radii'}    the same as a dict (e.g. a Pp_kook entry)
    [record, ...]           uSAMY particle records (pp.seg_usamy(...,
                            return_particles=True).extra['particles'][i]):
                            local 'mask' + 'crop_box' [x1, y1, x2, y2]; only
                            status 'accepted' records are drawn. They may overlap.
    label image (2D int)    one particle per non-zero label
    None                    nothing for this image

Each shape becomes {'x', 'y', 'r'} (circle) or {'d'} (SVG path, outer contours),
plus 'a' = the aggregate label under its centre. With an aggregate mask, only
particles centred inside an aggregate are kept.
"""
import numpy as np


def _ring(contour, x0=0, y0=0):
    """cv2 contour -> SVG subpath (pixel centres at +0.5)."""
    p = contour.reshape(-1, 2).astype(float) + (x0 + 0.5, y0 + 0.5)
    return 'M' + 'L'.join(f'{x:.1f} {y:.1f}' for x, y in p) + 'Z'


def _mask_shape(m, x0=0, y0=0):
    """Boolean mask (at offset x0, y0) -> (svg path, centre x, centre y) or None."""
    import cv2
    m = np.ascontiguousarray(m, dtype=np.uint8)
    ys, xs = np.nonzero(m)
    if not len(xs):
        return None
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cs = [cv2.approxPolyDP(c, 0.5, True) for c in cs]
    d = ''.join(_ring(c, x0, y0) for c in cs if len(c) >= 2)
    return {'d': d, 'cx': x0 + xs.mean() + 0.5, 'cy': y0 + ys.mean() + 0.5, 'area': len(xs)}


def _is_circles(x):
    if isinstance(x, dict):
        return 'centers' in x and 'radii' in x
    return (isinstance(x, tuple) and len(x) == 2 and not isinstance(x[0], dict)
            and np.ndim(x[1]) == 1)


def shapes(spec):
    """Per-image input (see module docstring) -> list of shape dicts with centre cx, cy."""
    if spec is None:
        return []
    out = []
    if _is_circles(spec):
        centers, radii = (spec['centers'], spec['radii']) if isinstance(spec, dict) else spec
        centers = np.asarray(centers, dtype=float).reshape(-1, 2)
        for (r, c), rad in zip(centers, np.ravel(radii)):
            out.append({'x': round(c + 0.5, 1), 'y': round(r + 0.5, 1), 'r': round(float(rad), 1),
                        'cx': c + 0.5, 'cy': r + 0.5, 'area': np.pi * float(rad) ** 2})
    elif isinstance(spec, np.ndarray) and spec.ndim == 2:  # label image
        from scipy import ndimage
        lab = spec.astype(np.int32) if spec.dtype == bool else spec
        for k, sl in enumerate(ndimage.find_objects(lab), start=1):
            s = sl and _mask_shape(lab[sl] == k, sl[1].start, sl[0].start)
            if s:
                out.append(s)
    else:  # uSAMY records
        for rec in spec:
            if not isinstance(rec, dict) or rec.get('mask') is None:
                continue
            if rec.get('status', 'accepted') != 'accepted' or rec.get('crop_box') is None:
                continue
            x1, y1 = int(rec['crop_box'][0]), int(rec['crop_box'][1])
            s = _mask_shape(rec['mask'], x1, y1)
            if s:
                out.append(s)
    return out


def for_image(spec, agg_mask=None):
    """
    JSON-ready shapes for one image. With agg_mask (2D, 0 = background), keep
    only particles whose centre is inside an aggregate and record its label.
    Larger shapes first, so small particles are drawn on top.
    """
    out = []
    for s in sorted(shapes(spec), key=lambda s: -s['area']):
        cx, cy = s.pop('cx'), s.pop('cy')
        s.pop('area')
        if agg_mask is not None:
            r, c = int(cy), int(cx)  # pixel containing the centre
            if not (0 <= r < agg_mask.shape[0] and 0 <= c < agg_mask.shape[1]):
                continue
            a = int(agg_mask[r, c])
            if a == 0:
                continue
            s['a'] = a
        out.append(s)
    return out


def normalize(primaries, n):
    """
    primaries -> {name: list of n per-image inputs}. Accepts a dict {name: source}
    or a single source; a source is a SegResult with extra['particles'] (uSAMY)
    or a list with one entry per image.
    """
    if primaries is None:
        return {}
    if not isinstance(primaries, dict):
        primaries = {default_name(primaries): primaries}
    out = {}
    for name, src in primaries.items():
        if type(src).__name__ == 'SegResult':
            src = (src.extra or {}).get('particles')
            if src is None:
                raise ValueError(f'primaries[{name!r}]: the SegResult has no particle records; '
                                 'run pp.seg_usamy(..., return_particles=True).')
        src = list(src)
        if len(src) != n:
            raise ValueError(f'primaries[{name!r}]: {n} images but {len(src)} entries.')
        out[str(name)] = src
    return out


NAMES = {'kook': 'Hough (Kook)', 'hough': 'Hough (Kook)', 'hough_kook2': 'Hough (Kook)',
         'simple': 'Hough (simple)','hough_simple': 'Hough (simple)', 'usamy_pp': 'uSAMY'}


def default_name(src):
    if isinstance(src, str):
        return NAMES.get(src.lower(), src)
    if type(src).__name__ == 'SegResult':
        return NAMES.get(src.method, src.method or 'primaries')
    return 'primaries'
