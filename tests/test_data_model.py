"""Data model: crop-mask records, SegResult instances, linked tables, project folders."""

import numpy as np
import pandas as pd
import pytest

from atems import agg
from atems.utils import crop_mask, paste_mask


class FakeStandalone:
    """Stands in for StandaloneMicroSAM: returns a fixed instance label image."""
    def __init__(self, prediction):
        self.prediction = prediction

    def automatic(self, image, opts):
        return self.prediction


def prediction():
    p = np.zeros((40, 50), np.int32)
    p[5:15, 5:20] = 7
    p[20:35, 30:45] = 3
    return p


def test_crop_paste_roundtrip():
    m = np.zeros((10, 12), bool)
    m[2:5, 3:9] = True
    m[4, 10] = True
    crop, box = crop_mask(m)
    assert box == [3, 2, 11, 5] and crop.shape == (3, 8)
    np.testing.assert_array_equal(paste_mask(crop, box, m.shape), m)
    assert crop_mask(np.zeros((3, 3), bool)) == (None, None)
    assert not paste_mask(None, None, (3, 3)).any()


def test_seg_microsam_crop_records():
    from atems.legacy import agg as legacy_agg
    p, img = prediction(), np.zeros((40, 50), np.uint8)
    seg = agg.seg_microsam([img], return_instances=True, segmenter=FakeStandalone(p))
    recs = seg.extra['records'][0]
    assert [r['crop_box'] for r in recs] == [[30, 20, 45, 35], [5, 5, 20, 15]]
    assert all(r['mask'].all() for r in recs)  # tight crops of rectangles
    assert (seg.labeled[0] > 0).sum() == (p > 0).sum()
    _, old = legacy_agg.seg_microsam([img], return_instances=True, segmenter=FakeStandalone(p))
    assert old[0][0]['mask'].shape == p.shape  # legacy: full-size masks as before
    np.testing.assert_array_equal(old[0][0]['mask'], p == 3)
    assert seg.is_instance and seg.info.instance_id.tolist() == [3, 7]


# -- SegResult: one format for every segmenter -------------------------------------------------
def test_segresult_binary_and_labels():
    import pickle
    p = prediction()
    b = agg.SegResult([p > 0], method='otsu')             # binary-only method
    assert not b.is_instance and b.binary[0] is not None
    assert b.labeled[0].max() == 2                         # connected components, on access
    t = b.instances
    assert t[['label', 'area_px', 'x1', 'y1', 'x2', 'y2']].values.tolist() == \
        [[1, 150, 5, 5, 20, 15], [2, 225, 30, 20, 45, 35]]

    info = pd.DataFrame({'img_id': [0, 0], 'label': [3, 7], 'class_name': ['a', 'b']})
    s = agg.SegResult(labeled=[p], info=info, method='usamy')
    np.testing.assert_array_equal(s.binary[0], p > 0)      # derived from the labels
    assert s.instances.set_index('label').class_name.to_dict() == {3: 'a', 7: 'b'}
    s2 = pickle.loads(pickle.dumps(s))
    assert s2.is_instance and s2.info.equals(info)

    # a SegResult pickled before 0.4 (dataclass fields, classes in extra)
    old = agg.SegResult.__new__(agg.SegResult)
    old.__setstate__({'binary': [p > 0], 'labeled': [p], 'detections': None, 'method': 'usamy',
                      'extra': {'classes': [{3: {'class_id': 0, 'class_name': 'a'}}]}})
    assert old.is_instance and old.info.to_dict('records') == \
        [{'img_id': 0, 'label': 3, 'class_id': 0, 'class_name': 'a'}]
    names = agg.Aggs(old, 1.0, verbose=False)['class_name']
    assert names[0] == 'a' and pd.isna(names[1])  # label 7 had no class


def test_aggs_same_from_binary_or_components(sample, ref_kmeans):
    imgs, pixsizes, fns = sample
    a = agg.Aggs(ref_kmeans, pixsizes, verbose=False)
    b = agg.Aggs(agg.SegResult(ref_kmeans), pixsizes, verbose=False)
    c = agg.Aggs.from_labels([agg.result.components(m) * 3 for m in ref_kmeans], pixsizes,
                             verbose=False)  # gaps in the label values
    pd.testing.assert_frame_equal(a.df, b.df)
    pd.testing.assert_frame_equal(a.df, c.df)


# -- linked tables ---------------------------------------------------------------------------
def two_images(fnames=('x/a.tif', 'x/b.tif')):
    lab = np.zeros((60, 60), np.uint8)
    lab[5:20, 5:20] = 1
    lab[30:50, 30:50] = 2
    return agg.Aggs.from_labels([lab, lab.copy()], 2.0, [lab * 50, lab * 60], list(fnames),
                                verbose=False)


def test_image_ids():
    from atems.agg.tables import make_image_ids
    assert make_image_ids(['d/a.tif', 'd/b.tif'], 2) == ['a', 'b']
    assert make_image_ids(['d1/a.tif', 'd2/a.tif'], 2) == ['d1/a', 'd2/a']
    assert make_image_ids(None, 2) == ['img_0000', 'img_0001']
    a = two_images()
    assert a.image_ids == ['a', 'b'] and a.df.image_id.tolist() == ['a', 'a', 'b', 'b']
    assert a.img_id_of('b') == 1 and list(a.pixsizes) == [2.0, 2.0]
    assert a.images.status.tolist() == ['ok', 'ok']


def test_concat_keys_and_primaries():
    a, b = two_images(), two_images()
    a._set_primaries('kook', circles={1: (np.array([[10, 10], [40, 40], [55, 2]]),
                                          np.array([3, 4, 5]))})
    with pytest.raises(ValueError, match='keys='):
        agg.Aggs.concat([a, b])
    c = agg.Aggs.concat([a, b], keys=['r1', 'r2'])
    assert c.image_ids == ['r1/a', 'r1/b', 'r2/a', 'r2/b'] and len(c) == 8
    assert c.df.img_id.tolist() == [0, 0, 1, 1, 2, 2, 3, 3] and c.df.id.tolist() == list(range(8))
    assert a.image_ids == ['a', 'b']                        # inputs untouched
    np.testing.assert_array_equal(c.labels[3], b.labels[1])
    p = c.particles('kook')                                  # background circle not joined
    assert p[['image_id', 'label', 'id']].values.tolist() == [['r1/b', 1, 2], ['r1/b', 2, 3]]
    s = c.primary_shapes('kook')
    assert list(s) == [1] and s[1][1].tolist() == [3, 4, 5]


def test_add_image_columns():
    a = two_images()
    info = pd.DataFrame({'fname': ['b.tif', 'a.tif'], 'voltage_kV': [80, 100],
                         'pixsize': [9, 9]})
    b = a.add_image_columns(info)
    assert b.images.voltage_kV.tolist() == [100, 80] and list(b.pixsizes) == [2.0, 2.0]
    assert 'voltage_kV' not in a.images


def test_old_aggs_pickle_upgrade():
    """An Aggs pickled before 0.4 (pixsizes/fnames attributes, primaries in meta)."""
    a = two_images()
    state = dict(a.__dict__, pixsizes=a.pixsizes, fnames=a.fnames,
                 df=a.df.drop(columns='image_id'),
                 meta={'kook': {0: (np.array([[10, 10]]), np.array([3]))}, 'x': 1})
    for k in ('images', 'primaries', 'detections', 'pp_masks'):
        state.pop(k)
    old = agg.Aggs.__new__(agg.Aggs)
    old.__setstate__(state)
    assert old.image_ids == ['a', 'b'] and old.df.image_id.tolist() == ['a', 'a', 'b', 'b']
    assert old.meta == {'x': 1} and old.particles('kook').label.tolist() == [1]
    pd.testing.assert_frame_equal(old.images, a.images)
