"""Data model: crop-mask records, SegResult instances, linked tables, project folders."""

import numpy as np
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
