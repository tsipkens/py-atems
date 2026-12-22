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
