"""
Legacy view of atems.pp: the sizing methods modify the Aggs in place and
return the old values; seg_usamy returns the old tuples.
"""

import numpy as np

from .. import pp as _pp

globals().update({k: v for k, v in vars(_pp).items()
                  if not (k.startswith('__') and k.endswith('__'))})


def _write_back(target, new, cols):
    """Copy columns of the new table into the caller's object (old in-place behaviour)."""
    for c in cols:
        target[c] = new[c].to_numpy()


def pcm(Aggs, imgs_binary=None, f_plot=False, f_backup=False, opts=None):
    """Old behaviour: adds dp_pcm and dp to Aggs in place and returns it."""
    new = _pp.pcm(Aggs, imgs_binary, f_plot, f_backup, opts)
    _write_back(Aggs, new, ['dp_pcm', 'dp'])
    return Aggs


def edm_sbs(Aggs, imgs_binary=None, pixsizes=None):
    """Old behaviour: modifies Aggs in place; returns (Aggs, dp_bin, S, S_fit)."""
    new = _pp.edm_sbs(Aggs, imgs_binary, pixsizes)
    _write_back(Aggs, new, ['dp_edm', 'sg_edm', 'dp'])
    curve = new.meta['edm_sbs'] if hasattr(new, 'meta') else new.attrs['edm_sbs']
    Aggs['dp_edm_tot'], Aggs['sg_edm_tot'] = np.nan, np.nan
    if len(Aggs):
        first = Aggs.index[0]
        Aggs.loc[first, 'dp_edm_tot'] = curve['dp']
        Aggs.loc[first, 'sg_edm_tot'] = curve['sg']
    return Aggs, curve['dp_bin'], curve['S'], curve['S_fit']


def hough_simple(Aggs, f_plot=False, opts=None, imgs_binary=None):
    """Old behaviour: adds dp_hough_simple to Aggs in place and returns it."""
    new = _pp.hough_simple(Aggs, f_plot, opts, imgs_binary)
    _write_back(Aggs, new, ['dp_hough_simple'])
    return Aggs


def hough_kook2(Aggs, f_plot=False, opts=None, imgs_binary=None):
    """Old behaviour: modifies Aggs in place; returns (Aggs, centers, radii) of the last image."""
    new = _pp.hough_kook2(Aggs, f_plot, opts, imgs_binary)
    circles = new.meta['kook']
    new['Pp_kook'] = [_pp.kook_stats(new, aa, *circles[int(new.loc[aa, 'img_id'])])
                      for aa in new.index]  # old per-aggregate dicts, rebuilt from meta
    _write_back(Aggs, new, ['dp_kook', 'Pp_kook', 'dp'])
    centers, radii = circles[list(circles)[-1]] if circles else (None, None)
    return Aggs, centers, radii


def seg_usamy(imgs, pixsizes=None, imgs_detect_pp=None, *, return_particles=False,
              return_detections=False, **kwargs):
    """
    Old return value: imgs_binary; (imgs_binary, particles) with
    return_particles; detections appended with return_detections.
    """
    r = _pp.seg_usamy(imgs, pixsizes, imgs_detect_pp, **kwargs)
    out = [r.binary]
    if return_particles:
        out.append(r.extra['particles'])
    if return_detections:
        out.append(r.detections)
    return out[0] if len(out) == 1 else tuple(out)
