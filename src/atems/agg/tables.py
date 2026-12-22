"""
The linked tables of an Aggs: schemas, stable ids and conversions.

    images      one row per image       key image_id
    df          one row per aggregate   key (image_id, label)
    primaries   one row per particle    key (image_id, pp_id), e.g. 'usamy:12'
    detections  one row per YOLO box    key (image_id, det_id), e.g. 'primary:3'

Rows link through these keys only, never through list positions, so they stay
valid when tables are filtered, concatenated, saved and loaded. Coordinates are
image pixels: x = column, y = row; boxes are x1, y1, x2, y2 (x2, y2 exclusive).
"""

import os

import numpy as np
import pandas as pd

IMAGE_COLUMNS = ['image_id', 'fname', 'pixsize', 'height', 'width', 'status']
PP_COLUMNS = ['image_id', 'pp_id', 'method', 'label', 'shape', 'cx', 'cy', 'dp_px', 'dp',
              'area_px', 'mask_x0', 'mask_y0', 'det_id']
DET_COLUMNS = ['image_id', 'det_id', 'kind', 'class_id', 'class_name', 'confidence',
               'x1', 'y1', 'x2', 'y2']


def make_image_ids(fnames, n):
    """
    Stable image ids: file stems if unique, else paths relative to the common
    folder (without extension), else with a running suffix; img_0000 if unnamed.
    """
    fnames = list(fnames) if fnames is not None else [None] * n
    ids = [os.path.splitext(os.path.basename(str(f)))[0] if f else f'img_{i:04d}'
           for i, f in enumerate(fnames)]
    if len(set(ids)) < n and all(fnames):
        paths = [os.path.abspath(str(f)) for f in fnames]
        root = os.path.commonpath(paths) if n > 1 else os.path.dirname(paths[0])
        ids = [os.path.splitext(os.path.relpath(p, root))[0].replace(os.sep, '/') for p in paths]
    seen = {}
    for i, x in enumerate(ids):  # last resort: number repeats
        seen[x] = seen.get(x, -1) + 1
        ids[i] = x if not seen[x] else f'{x}__{seen[x]}'
    return ids


def empty(columns):
    return pd.DataFrame(columns=columns)


def concat(frames, columns):
    """Row-concatenate tables, skipping empty ones (an empty table if all are)."""
    frames = [f for f in frames if len(f)]
    return pd.concat(frames, ignore_index=True) if frames else empty(columns)


def detections_table(dets, image_ids, kind):
    """YOLO detection dicts (one per image) -> detections table rows of `kind`."""
    rows = []
    for image_id, d in zip(image_ids, dets or []):
        if not d:
            continue
        boxes = np.asarray(d.get('boxes', []), float).reshape(-1, 4)
        src = d.get('source_indices', range(len(boxes)))
        nan = [np.nan] * len(boxes)
        for k, box, c, conf, name in zip(src, boxes, d.get('classes', nan),
                                         d.get('confidences', nan), d.get('class_names', nan)):
            c = int(c) if np.isfinite(c) else np.nan  # class ids are ints when known
            rows.append((image_id, f'{kind}:{int(k)}', kind, c, name, float(conf), *box))
    return pd.DataFrame(rows, columns=DET_COLUMNS)


def detection_dicts(table, image_ids, kind):
    """Inverse of detections_table: one YOLO-style dict per image id (empty if none)."""
    t = table[table['kind'] == kind]
    groups = {k: g for k, g in t.groupby('image_id')}
    out = []
    for image_id in image_ids:
        g = groups.get(image_id, t.iloc[:0])
        out.append({'boxes': g[['x1', 'y1', 'x2', 'y2']].to_numpy(float).reshape(-1, 4),
                    'classes': g['class_id'].to_numpy(),
                    'confidences': g['confidence'].to_numpy(float),
                    'class_names': g['class_name'].tolist(),
                    'source_indices': np.array([int(s.split(':')[1]) for s in g['det_id']], int)})
    return out


def _label_at(lab, cx, cy):
    """Aggregate label at the pixel containing each centre (0 outside the image)."""
    r = np.floor(np.asarray(cy, float) + 0.5).astype(int)
    c = np.floor(np.asarray(cx, float) + 0.5).astype(int)
    ok = (r >= 0) & (r < lab.shape[0]) & (c >= 0) & (c < lab.shape[1])
    out = np.zeros(len(r), int)
    out[ok] = lab[r[ok], c[ok]]
    return out


def circle_rows(image_id, centers, radii, lab, pixsize, method):
    """Circles (centers (row, col), radii in px) -> primaries rows."""
    centers = np.asarray(centers, float).reshape(-1, 2)
    d = 2 * np.asarray(radii, float).ravel()
    cy, cx = centers[:, 0], centers[:, 1]
    return pd.DataFrame({'image_id': image_id,
                         'pp_id': [f'{method}:{k}' for k in range(len(d))],
                         'method': method, 'label': _label_at(lab, cx, cy), 'shape': 'circle',
                         'cx': cx, 'cy': cy, 'dp_px': d, 'dp': d * pixsize}, columns=PP_COLUMNS)


def mask_rows(image_id, records, lab, pixsize, method):
    """
    uSAMY particle records (local 'mask' + 'crop_box') -> (primaries rows,
    {pp_id: mask}). Only accepted records; pp_id numbers follow the records.
    """
    rows, masks = [], {}
    for k, rec in enumerate(records or []):
        m = rec.get('mask')
        if rec.get('status', 'accepted') != 'accepted' or m is None or not m.any():
            continue
        x0, y0 = (int(v) for v in rec['crop_box'][:2])
        rr, cc = np.nonzero(m)
        pp_id = f'{method}:{k}'
        masks[pp_id] = m
        src = rec.get('source_detection_index')
        rows.append({'pp_id': pp_id, 'cx': x0 + cc.mean(), 'cy': y0 + rr.mean(),
                     'area_px': len(rr), 'mask_x0': x0, 'mask_y0': y0,
                     'det_id': np.nan if src is None else f'primary:{int(src)}',
                     'yolo_confidence': rec.get('yolo_confidence', np.nan),
                     'sam_predicted_iou': rec.get('sam_predicted_iou', np.nan)})
    t = pd.DataFrame(rows, columns=['pp_id', 'cx', 'cy', 'area_px', 'mask_x0', 'mask_y0',
                                    'det_id', 'yolo_confidence', 'sam_predicted_iou'])
    t['dp_px'] = 2 * np.sqrt(t['area_px'].astype(float) / np.pi)
    t = t.assign(image_id=image_id, method=method, shape='mask', dp=t['dp_px'] * pixsize,
                 label=_label_at(lab, t['cx'], t['cy']))
    return t[PP_COLUMNS + ['yolo_confidence', 'sam_predicted_iou']], masks


def shapes(rows, masks):
    """Primaries rows of one method and image -> viewer/plot input: circles or records."""
    if (rows['shape'] == 'circle').all():
        return rows[['cy', 'cx']].to_numpy(), rows['dp_px'].to_numpy() / 2
    out = []
    for r in rows.itertuples():
        m = masks[r.pp_id]
        x0, y0 = int(r.mask_x0), int(r.mask_y0)
        out.append({'mask': m, 'crop_box': [x0, y0, x0 + m.shape[1], y0 + m.shape[0]],
                    'status': 'accepted'})
    return out
