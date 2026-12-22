"""pp.usamy / pp.assign_particles / pp.summarize_particles on synthetic data (no models)."""

import json

import numpy as np
import pandas as pd
import pytest

from atems import agg, pp
from atems.agg import SegResult

PIX = 2.0  # nm/pixel


@pytest.fixture
def aggs():
    lab = np.zeros((100, 100), np.uint8)
    lab[10:41, 10:41] = 1
    lab[60:91, 60:91] = 2
    imgs = [np.full((100, 100), 200, np.uint8), np.full((100, 100), 200, np.uint8)]
    return agg.Aggs.from_labels([lab, lab.copy()], PIX, imgs, ['a.tif', 'b.tif'],
                                verbose=False)


def rec(r, c, rad=4, status='accepted'):
    """uSAMY-style record: a local disk mask centred at (r, c)."""
    disk = np.hypot(*np.mgrid[-rad:rad + 1, -rad:rad + 1]) <= rad
    return {'mask': disk, 'crop_box': [c - rad, r - rad, c + rad + 1, r + rad + 1],
            'status': status, 'yolo_confidence': 0.9, 'sam_predicted_iou': 0.8}


def records():
    r0 = [rec(20, 20), rec(30, 30, rad=6), rec(75, 75),     # agg 1 (x2), agg 2
          rec(50, 50),                                      # background
          rec(20, 20, status='small_mask'),                 # rejected
          {'mask': None, 'crop_box': None, 'status': 'neighbor_filter'}]
    return [r0, [rec(70, 70)]]


def area(rad):
    return int((np.hypot(*np.mgrid[-rad:rad + 1, -rad:rad + 1]) <= rad).sum())


def test_assign_particles(aggs):
    t = pp.assign_particles(aggs, records())
    assert list(t.columns) == pp.pp.PARTICLE_COLUMNS
    assert t[['img_id', 'record', 'label']].values.tolist() == \
        [[0, 0, 1], [0, 1, 1], [0, 2, 2], [0, 3, 0], [1, 0, 2]]
    ids = {(i, l): a for a, i, l in zip(aggs.df.index, aggs.df.img_id, aggs.df.label)}
    assert t.agg_id.tolist() == [ids[0, 1], ids[0, 1], ids[0, 2], -1, ids[1, 2]]
    assert (t.cx[0], t.cy[0]) == (20, 20)
    assert t.area_px[1] == area(6)
    assert np.isclose(t.dp[1], 2 * np.sqrt(area(6) / np.pi) * PIX)
    assert np.isclose(t.area[1], area(6) * PIX ** 2)
    # the same from a SegResult or {img_id: records}
    seg = SegResult([None, None], extra={'particles': records()})
    assert pp.assign_particles(aggs, seg).equals(t)
    assert pp.assign_particles(aggs, dict(enumerate(records()))).equals(t)
    # an aggregate missing from a filtered table -> agg_id -1, label kept
    sub = aggs[aggs.df.label != 1]
    ts = pp.assign_particles(sub, records())
    assert ts.label.tolist() == t.label.tolist()
    assert ts.agg_id.tolist()[:2] == [-1, -1]
    with pytest.raises(ValueError, match='2 images'):
        pp.assign_particles(aggs, records()[:1])
    assert pp.assign_particles(aggs, [[], []]).empty


def test_summarize_particles(aggs):
    t = pp.assign_particles(aggs, records())
    s = pp.summarize_particles(aggs, t)
    d4, d6 = (2 * np.sqrt(area(r) / np.pi) * PIX for r in (4, 6))
    a1 = s.df[(s.df.img_id == 0) & (s.df.label == 1)].iloc[0]
    assert a1.n_pp_usamy == 2 and np.isclose(a1.dp_usamy, (d4 + d6) / 2)
    assert np.isclose(a1.dp_std_usamy, np.std([d4, d6], ddof=1))
    assert s.n_pp_usamy.tolist() == [2, 1, 0, 1]
    assert np.isnan(s.dp_usamy.iloc[2]) and 'dp_usamy' not in aggs.df
    s2 = pp.summarize_particles(s, t, min_n=2)  # re-running replaces the columns
    assert s2.dp_usamy.notna().tolist() == [True, False, False, False]
    assert list(s2.df.columns).count('n_pp_usamy') == 1


def test_usamy_from_particles(aggs):
    seg = SegResult([None, None], detections=[{'boxes': []}, {'boxes': []}],
                    extra={'particles': records()}, method='usamy_pp')
    out = pp.usamy(aggs, seg)
    assert {'usamy', 'usamy_particles', 'usamy_detections'} <= set(out.meta)
    assert 'usamy' not in aggs.meta
    assert out.meta['usamy'][0] is seg.extra['particles'][0]
    assert out.dp.equals(out.dp_usamy) and out.n_pp_usamy.tolist() == [2, 1, 0, 1]
    with pytest.raises(TypeError, match='device'):
        pp.usamy(aggs, seg, device='cpu')
    with pytest.raises(ValueError, match='no particle records'):
        pp.usamy(aggs, SegResult([None, None]))
    # removed flags
    for flag in ('return_particles', 'return_detections'):
        with pytest.raises(TypeError, match=flag):
            pp.seg_usamy([], **{flag: True})


def test_by_img_id():
    from atems.utils import by_img_id
    seg = SegResult([None, None], extra={'particles': [['a'], None]})
    assert by_img_id(seg, 2) == {0: ['a']}
    assert by_img_id([None, 'b'], 2) == {1: 'b'}
    assert by_img_id({np.int64(3): 'c', 4: None}, 2) == {3: 'c'}
    with pytest.raises(ValueError, match="primaries\\['x'\\]: 1 entries for 2"):
        by_img_id(['a'], 2, "primaries['x']")


class FakeSegmenter:
    """Returns the prompt box, filled, as the only candidate mask."""
    def begin_image(self):
        pass

    def candidates(self, crop, prompt, key):
        m = np.zeros(crop.shape[:2], bool)
        x1, y1, x2, y2 = np.rint(prompt).astype(int)
        m[y1:y2, x1:x2] = True
        return m[None], np.array([0.9])


def det(boxes):
    n = len(boxes)
    return {'boxes': np.array(boxes, float).reshape(-1, 4), 'classes': np.zeros(n),
            'confidences': np.full(n, 0.8), 'class_names': ['pp'] * n}


def test_usamy_segments_inside_table(aggs):
    # img 0: one box in agg 1, one in agg 2, one on background; img 1: one in agg 2
    dets = [det([[16, 16, 24, 24], [71, 71, 79, 79], [46, 46, 54, 54]]),
            det([[66, 66, 74, 74]])]
    kw = dict(detections=dets, segmenter=FakeSegmenter(), opts={'min_neighbors': 0})
    out = pp.usamy(aggs, **kw)
    t = out.meta['usamy_particles']
    assert t[['img_id', 'label']].values.tolist() == [[0, 1], [0, 2], [1, 2]]
    assert (t.area_px == 64).all() and out.n_pp_usamy.tolist() == [1, 1, 0, 1]
    assert set(out.meta['usamy_detections']) == {0, 1}

    # filtered table: only agg 2 of image 0 is segmented, image 1 is skipped
    sub = aggs[(aggs.df.img_id == 0) & (aggs.df.label == 2)]
    out = pp.usamy(sub, **kw)
    assert set(out.meta['usamy']) == {0}
    t = out.meta['usamy_particles']
    assert t[['img_id', 'label']].values.tolist() == [[0, 2]]

    # reusing the stored detections skips YOLO
    out2 = pp.usamy(sub, detections=out.meta['usamy_detections'],
                    segmenter=FakeSegmenter(), opts={'min_neighbors': 0})
    assert out2.meta['usamy_particles'].equals(t)

    no_imgs = aggs.copy()
    no_imgs.imgs = None
    with pytest.raises(ValueError, match='no images'):
        pp.usamy(no_imgs, **kw)


def test_view_primaries_usamy(aggs, tmp_path):
    from test_viewer import _get
    out = pp.usamy(aggs, records())
    v = out.view(primaries='usamy', flags_path=str(tmp_path / 'f.json'),
                 cache_dir=str(tmp_path / 'c'), prewarm=False)
    try:
        idx = json.loads(_get(v.url + 'index')[1])
        assert idx[0]['pp'] == ['uSAMY']
        shapes = json.loads(_get(v.url + 'pp/0?m=uSAMY')[1])
        assert sorted(s['a'] for s in shapes) == [1, 1, 2]  # background particle dropped
    finally:
        v.stop()
    with pytest.raises(ValueError, match=r'pp\.usamy'):
        aggs.view(primaries='usamy')


def test_aggs_yolo_classes():
    """Aggs built from a seg_usamy SegResult carries each instance's YOLO class."""
    lab = np.zeros((200, 200), np.int32)
    lab[20:60, 20:60] = 3
    lab[100:150, 100:160] = 7
    lab[5:7, 150:152] = 9       # 4 px: dropped by min_size
    lab[30:50, 40:80] = 5       # overlaps label 3
    info = pd.DataFrame({'img_id': 0, 'label': [3, 7, 9, 5], 'class_id': [0, 1, 1, 2],
                         'class_name': ['aggregate', 'soot', 'soot', 'other'],
                         'yolo_confidence': [0.9, 0.8, 0.5, 0.7]})
    seg = SegResult(labeled=[lab], info=info, method='usamy')
    a = agg.Aggs(seg, PIX, verbose=False)
    assert a['class_name'].tolist() == ['aggregate', 'other', 'soot']
    assert a['class_id'].tolist() == [0, 2, 1]
    assert a['yolo_confidence'].tolist() == [0.9, 0.7, 0.8]
    src = {3: 'aggregate', 5: 'other', 7: 'soot'}
    for _, r in a.df.iterrows():  # each new label still covers its source instance
        assert src[int(np.unique(lab[a.labels[r.img_id] == r.label])[0])] == r.class_name
    assert a[a.class_name == 'soot']['label'].tolist() == [3]  # survives filtering
    assert 'class_name' not in agg.Aggs([lab > 0], PIX, verbose=False).df

    # box matching would replace the exact classes: refused unless overwrite=True
    dets = [{'boxes': np.array([[100., 100., 160., 150.]]), 'class_names': ['box'],
             'confidences': [0.6]}]
    with pytest.raises(ValueError, match='overwrite=True'):
        a.match_detections(dets)
    assert a['class_name'].tolist() == ['aggregate', 'other', 'soot']  # unchanged
    b = a.copy()
    b.match_detections(dets, overwrite=True)
    assert b['class_name'].tolist() == [None, None, 'box']
    assert 'class_id' not in b.df and 'yolo_confidence' not in b.df
    plain = agg.Aggs([lab > 0], PIX, verbose=False)  # no classes: matching still works
    plain.match_detections(dets)
    assert 'box' in plain['class_name'].tolist()
