"""pp.usamy / aggs.primaries / pp.summarize_primaries on synthetic data (no models)."""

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


def test_usamy_primaries_table(aggs):
    out = pp.usamy(aggs, records())
    t = out.primaries
    assert aggs.primaries.empty and not out.pp_masks.keys() - {'a', 'b'}
    assert t[['image_id', 'pp_id', 'label']].values.tolist() == [
        ['a', 'usamy:0', 1], ['a', 'usamy:1', 1], ['a', 'usamy:2', 2], ['a', 'usamy:3', 0],
        ['b', 'usamy:0', 2]]                       # rejected records skipped, ids kept
    assert (t.cx[0], t.cy[0]) == (20, 20) and t.area_px[1] == area(6)
    assert np.isclose(t.dp[1], 2 * np.sqrt(area(6) / np.pi) * PIX)
    assert np.array_equal(out.pp_masks['a']['usamy:1'], records()[0][1]['mask'])
    # the same from a SegResult or {img_id: records}
    seg = SegResult([None, None], extra={'particles': records()})
    assert pp.usamy(aggs, seg).primaries.equals(t)
    assert pp.usamy(aggs, dict(enumerate(records()))).primaries.equals(t)
    # particles(): joined to the aggregates of this table only
    p = out.particles('usamy', cols=['da'])
    ids = {(i, l): a for a, i, l in zip(aggs.df.index, aggs.df.image_id, aggs.df.label)}
    assert p.id.tolist() == [ids['a', 1], ids['a', 1], ids['a', 2], ids['b', 2]]
    assert 'da' in p and out[out.df.label != 1].particles().pp_id.tolist() == \
        ['usamy:2', 'usamy:0']
    with pytest.raises(ValueError, match='2 images'):
        pp.usamy(aggs, records()[:1])
    assert pp.usamy(aggs, [[], []]).primaries.empty


def test_summarize_primaries(aggs):
    s = pp.usamy(aggs, records())
    d4, d6 = (2 * np.sqrt(area(r) / np.pi) * PIX for r in (4, 6))
    a1 = s.df[(s.df.img_id == 0) & (s.df.label == 1)].iloc[0]
    assert a1.n_pp_usamy == 2 and np.isclose(a1.dp_usamy, (d4 + d6) / 2)
    assert np.isclose(a1.dp_std_usamy, np.std([d4, d6], ddof=1))
    assert s.n_pp_usamy.tolist() == [2, 1, 0, 1]
    assert np.isnan(s.dp_usamy.iloc[2]) and 'dp_usamy' not in aggs.df
    s2 = pp.summarize_primaries(s, 'usamy', min_n=2)  # re-running replaces the columns
    assert s2.dp_usamy.notna().tolist() == [True, False, False, False]
    assert list(s2.df.columns).count('n_pp_usamy') == 1
    g = pp.summarize_primaries(s, 'usamy', stat='gmean')
    assert np.isclose(g.df.dp_usamy.iloc[0], np.sqrt(d4 * d6))


def test_usamy_from_particles(aggs):
    seg = SegResult([None, None], detections=[{'boxes': []}, {'boxes': []}],
                    extra={'particles': records()}, method='usamy_pp')
    out = pp.usamy(aggs, seg)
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
    t = out.primaries
    assert t[['image_id', 'label']].values.tolist() == [['a', 1], ['a', 2], ['b', 2]]
    assert (t.area_px == 64).all() and out.n_pp_usamy.tolist() == [1, 1, 0, 1]
    d = out.detections
    assert d[['image_id', 'det_id']].values.tolist() == [  # background box 2 dropped
        ['a', 'primary:0'], ['a', 'primary:1'], ['b', 'primary:0']]
    assert t.det_id.tolist() == d.det_id.tolist()          # particle -> its YOLO box

    # filtered table: only agg 2 of image 0 is segmented, image 1 is skipped
    sub = aggs[(aggs.df.img_id == 0) & (aggs.df.label == 2)]
    out = pp.usamy(sub, **kw)
    t = out.primaries
    assert t[['image_id', 'label', 'det_id']].values.tolist() == [['a', 2, 'primary:1']]

    # reusing the stored detections (table) skips YOLO; ids stay the same
    out2 = pp.usamy(sub, detections=out.detections,
                    segmenter=FakeSegmenter(), opts={'min_neighbors': 0})
    assert out2.primaries.equals(t) and out2.detections.equals(out.detections)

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
    b = a.match_detections(dets, overwrite=True)
    assert a['class_name'].tolist() == ['aggregate', 'other', 'soot']  # input untouched
    assert b['class_name'].fillna('-').tolist() == ['-', '-', 'box']
    assert b.df.det_id.iloc[2] == 'aggregate:0' and b.df.yolo_confidence.iloc[2] == 0.6
    assert np.isnan(b.df.class_id.iloc[2])                  # no class ids given
    assert b.detections.det_id.tolist() == ['aggregate:0']
    assert b.match_detections()['class_name'].equals(b['class_name'])  # re-match: stored boxes
    plain = agg.Aggs([lab > 0], PIX, verbose=False)  # no classes: matching still works
    m = plain.match_detections(dets)
    assert 'box' in m['class_name'].tolist() and 'class_name' not in plain.df
    assert (m.df.match_iou.dropna() >= 0.5).all()


def test_shared_windows():
    from atems.pp import usamy_pp
    from atems.agg.microsam import pad_box
    boxes = np.array([[100, 100, 116, 116], [120, 105, 136, 121], [140, 100, 156, 116],
                      [400, 400, 416, 416]], float)    # three close together, one far away
    shape, todo = (600, 600), [0, 1, 2, 3]
    own = usamy_pp._windows(boxes, todo, shape, usamy_pp._options(None))
    shared = usamy_pp._windows(boxes, todo, shape, usamy_pp._options({'shared_windows': True}))
    assert len({tuple(w) for w in own.values()}) == 4
    assert len({tuple(shared[i]) for i in (0, 1, 2)}) == 1          # one window, one encoder call
    np.testing.assert_array_equal(shared[3], own[3])                # lone particle: usual window
    w = shared[0]
    assert w[2] - w[0] == w[3] - w[1] == 128                        # trained window size
    for i in (0, 1, 2):                                             # each padded box inside
        x1, y1, x2, y2 = pad_box(boxes[i], shape, 0.25, 4)
        assert w[0] <= x1 and w[1] <= y1 and x2 <= w[2] and y2 <= w[3]
    with pytest.raises(ValueError, match='shared_windows'):
        usamy_pp._options({'shared_windows': 'yes'})
    # segment() gives one record per box either way (FakeSegmenter: mask = prompt box)
    img = np.full(shape, 200, np.uint8)
    det = {'boxes': boxes, 'classes': np.zeros(4), 'confidences': np.full(4, 0.8),
           'class_names': ['pp'] * 4}
    for opts in ({'min_neighbors': 0}, {'min_neighbors': 0, 'shared_windows': True}):
        _, recs = usamy_pp.segment([img], [det], 1.0, opts=opts, segmenter=FakeSegmenter())
        assert [r['status'] for r in recs[0]] == ['accepted'] * 4
        assert [r['area_px'] for r in recs[0]] == [256] * 4
