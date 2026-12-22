"""
Aggs as a folder of portable files (Aggs.save_dir / Aggs.load_dir):

    manifest.json     format version, atems version, time, aggs.meta (JSON) and
                      image_root (common folder of the source images: absolute
                      and relative to this folder)
    images.csv        aggs.images, plus 'path' (source path relative to image_root)
    aggregates.csv    aggs.df
    primaries.csv     aggs.primaries
    detections.csv    aggs.detections
    labels/00000.png  label image of img_id 0 (uint8/uint16 PNG; .npy if larger)
    pp_masks/00000.npz  mask-shaped primaries of img_id 0 (ids + m0, m1, ...)
    images/00000.png  source image (only with images=True; .npy if not uint8)

Files are numbered by img_id (= row of images.csv); rows link by image_id.
Loading is lazy by default: label and source images are read on access.

Source images are found under the first root that has all of them: image_dir
(if given), image_root relative to the project folder (still valid when both
move together, or on another computer with the same layout, e.g. a shared
Dropbox), then the absolute image_root. Under a root, a file is looked up by
its relative path, then by its name alone (a flat folder of the images).
"""

import json
import os
from datetime import datetime

import cv2
import numpy as np
import pandas as pd

from ..utils import lazy_map

FORMAT = 1
TABLES = {'images': 'images.csv', 'df': 'aggregates.csv', 'primaries': 'primaries.csv',
          'detections': 'detections.csv'}
TEXT = {c: str for c in ('image_id', 'fname', 'path', 'pp_id', 'det_id', 'method', 'shape',
                         'kind', 'class_name', 'status')}


def _write_array(base, a):
    """uint8/uint16 2D -> PNG (lossless, small); anything else -> .npy."""
    if a.ndim == 2 and a.dtype in (np.uint8, np.uint16):
        cv2.imwrite(base + '.png', a)
    else:
        np.save(base + '.npy', a)


def _read_array(base, shape=None):
    """Inverse of _write_array (shape: crop a source image to its label size)."""
    a = cv2.imread(base + '.png', cv2.IMREAD_UNCHANGED) if os.path.exists(base + '.png') \
        else np.load(base + '.npy')
    return a if shape is None else a[:shape[0], :shape[1]]


def _json(x):
    """meta -> JSON (arrays as {'__array__': list, 'dtype'}); unsupported values dropped."""
    if isinstance(x, dict):
        return {str(k): v for k, v in ((k, _json(v)) for k, v in x.items()) if v is not None}
    if isinstance(x, (list, tuple)):
        return [_json(v) for v in x]
    if isinstance(x, np.ndarray):
        return {'__array__': x.tolist(), 'dtype': str(x.dtype)}
    if isinstance(x, np.generic):
        return x.item()
    return x if isinstance(x, (str, int, float, bool)) else None


def _unjson(x):
    if isinstance(x, dict):
        if '__array__' in x:
            return np.asarray(x['__array__'], dtype=x['dtype'])
        return {k: _unjson(v) for k, v in x.items()}
    return [_unjson(v) for v in x] if isinstance(x, list) else x


def _relpath(p, start):
    """Relative path with '/' separators, or None (e.g. on another drive)."""
    try:
        return os.path.relpath(p, start).replace(os.sep, '/')
    except ValueError:
        return None


def _image_root(fnames, image_dir, path):
    """Source files -> (paths relative to their common folder, root manifest entry)."""
    def locate(f):  # image_dir/fname, fname as given, image_dir/<name>
        tries = [_find(image_dir, str(f))] if image_dir else []
        tries.append(str(f) if os.path.exists(str(f)) else None)
        return next((os.path.abspath(p) for p in tries if p), None)
    src = [locate(f) if f else None for f in fnames]
    found = [os.path.dirname(p) for p in src if p]
    try:
        root = os.path.commonpath(found) if found else None
    except ValueError:  # different drives: keep absolute paths
        root = None
    rel = [p if root is None or p is None else _relpath(p, root) for p in src]
    entry = {'abs': root, 'rel': root and _relpath(root, os.path.abspath(path))}
    return rel, entry


def _find(root, rel):
    """File under root by relative path, else by name alone; None if absent."""
    for p in (os.path.join(root, rel), os.path.join(root, os.path.basename(rel))):
        if os.path.exists(p):
            return p
    return None


def _source_paths(path, rels, root, image_dir):
    """Absolute source paths under the first root that has all files, else None."""
    roots = [image_dir, root.get('rel') and os.path.join(path, root['rel']), root.get('abs'), '']
    for r in (r for r in roots if r is not None):
        found = [_find(r, p) for p in rels]
        if all(found):
            return found
    return None


def save_dir(aggs, path, images=False, image_dir=None):
    """
    Write aggs to folder `path` (see module doc). images=True also copies the
    source images. image_dir: folder the fnames are relative to (e.g. the
    folder given to load_dm, whose fnames are names only).
    """
    from .. import __version__
    for sub in ('labels', 'pp_masks') + (('images',) if images else ()):
        os.makedirs(os.path.join(path, sub), exist_ok=True)
    n = len(aggs.labels)
    rel, root = _image_root(aggs.fnames, image_dir, path)
    if n and not images and None in rel:
        print(f'{sum(r is None for r in rel)} source images not found; pass image_dir= '
              'or images=True to keep them.')
    for name, fn in TABLES.items():
        t = getattr(aggs, name)
        t = t.assign(path=rel) if name == 'images' else t
        t.to_csv(os.path.join(path, fn), index=False)
    for i in range(n):
        _write_array(os.path.join(path, 'labels', f'{i:05d}'), np.asarray(aggs.labels[i]))
        if images and aggs.imgs is not None:
            _write_array(os.path.join(path, 'images', f'{i:05d}'), np.asarray(aggs.imgs[i]))
    for image_id, masks in aggs.pp_masks.items():
        if masks:
            arrays = {f'm{k}': m for k, m in enumerate(masks.values())}
            np.savez_compressed(os.path.join(path, 'pp_masks', f'{aggs.img_id_of(image_id):05d}'),
                                ids=np.array(list(masks)), **arrays)
    manifest = {'format': FORMAT, 'atems': __version__, 'n_images': n,
                'images_saved': bool(images and aggs.imgs is not None), 'image_root': root,
                'saved': datetime.now().isoformat(timespec='seconds'), 'meta': _json(aggs.meta)}
    with open(os.path.join(path, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=1)


def _read_table(path, fn):
    """CSV -> table; key and text columns stay strings (e.g. image_id '001')."""
    return pd.read_csv(os.path.join(path, fn), dtype=TEXT)


def _read_pair(base_shape):
    return _read_array(*base_shape)


def _read_source(path_shape):
    from ..tools.files import read_image
    return read_image(*path_shape)


def load_dir(cls, path, lazy=True, image_dir=None):
    """
    Read a folder written by save_dir. Label and source images are read on
    access if lazy (cached LRU), else now. Source images come from the folder
    (images=True), else from the source files (see module doc; image_dir
    overrides the saved root); aggs.imgs is None if they are not found.
    """
    with open(os.path.join(path, 'manifest.json')) as f:
        man = json.load(f)
    if man.get('format', 0) > FORMAT:
        raise ValueError(f'{path}: format {man["format"]} is newer than this atems ({FORMAT}).')
    n = man['n_images']
    images = _read_table(path, TABLES['images']).rename_axis('img_id')
    shapes = list(zip(images['height'], images['width']))
    rels = list(images.pop('path')) if 'path' in images else [np.nan] * n
    rels = [os.path.basename(str(f)) if pd.isna(r) else r for r, f in zip(rels, images['fname'])]

    def lst(func, items, cache):
        return lazy_map(func, items, cache) if lazy else [func(x) for x in items]

    new = cls.__new__(cls)
    new.images = images
    new.df = _read_table(path, TABLES['df'])
    new.df.index = new.df['id'].to_numpy()
    new.primaries = _read_table(path, TABLES['primaries'])
    new.detections = _read_table(path, TABLES['detections'])
    new.labels = lst(_read_array, [os.path.join(path, 'labels', f'{i:05d}') for i in range(n)], 16)
    new.imgs = None
    if man.get('images_saved'):
        new.imgs = lst(_read_pair, [(os.path.join(path, 'images', f'{i:05d}'), s)
                                    for i, s in enumerate(shapes)], 4)
    elif n:
        paths = _source_paths(path, rels, man.get('image_root') or {}, image_dir)
        if paths:
            new.imgs = lst(_read_source, list(zip(paths, shapes)), 4)
        else:
            print(f'{path}: source images not found; aggs.imgs is None (pass image_dir=).')
    new.pp_masks = {}
    for i in range(n):
        fn = os.path.join(path, 'pp_masks', f'{i:05d}.npz')
        if os.path.exists(fn):
            with np.load(fn) as z:
                new.pp_masks[images['image_id'][i]] = {
                    str(p): z[f'm{k}'] for k, p in enumerate(z['ids'])}
    new.meta = _unjson(man.get('meta', {}))
    return new
