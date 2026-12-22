"""microsam.segment_usamy merging of overlapping SAM masks, with a fake segmenter (no models)."""
import numpy as np
import pytest

from atems.agg import microsam
from atems.utils import paste_mask

SHAPE = (100, 120)


def rect(y1, y2, x1, x2):
    m = np.zeros(SHAPE, bool)
    m[y1:y2, x1:x2] = True
    return m


class FakeSAM:
    """Returns the given full-size masks in call order, cropped to the SAM window."""
    def __init__(self, masks):
        self.masks = list(masks)

    def begin_image(self):
        pass

    def candidates(self, crop_rgb, prompt, crop_box):
        x1, y1, x2, y2 = crop_box
        return [self.masks.pop(0)[y1:y2, x1:x2]], [0.9]


# Big aggregate, a lobe box mostly inside it, and a separate aggregate.
BIG, LOBE, OTHER = rect(10, 60, 10, 60), rect(10, 30, 45, 70), rect(70, 90, 80, 110)
BOXES = [[10, 10, 60, 60], [45, 10, 70, 30], [80, 70, 110, 90]]
OPTS = dict(large_box_fraction=0.01, large_roi_padding=10.0, prompt_padding=0.0,
            min_mask_area=0, min_component_area=0, min_component_fraction=0.0,
            max_mask_fraction=1.0, max_mask_to_prompt_ratio=100.0, min_prompt_overlap=0.0,
            apply_nmm=False)


def run(merge, masks=(BIG, LOBE, OTHER)):
    det = {'boxes': np.array(BOXES, np.float32), 'confidences': np.array([0.6, 0.9, 0.8]),
           'classes': np.zeros(3, int), 'class_names': ['Aggregate'] * 3, 'image_shape': SHAPE}
    labels, rows, records = microsam.segment_usamy(
        [np.zeros(SHAPE, np.uint8)], [det], segmenter=FakeSAM(masks),
        opts=dict(OPTS, merge_mask_overlap=merge), return_instances=True)
    return labels[0], rows[0], records[0]


def test_merge_groups():
    assert microsam.merge_groups([BIG, LOBE, OTHER], 0.5) == [[0, 1], [2]]
    assert microsam.merge_groups([BIG, LOBE, OTHER], None) == [[0], [1], [2]]
    # LOBE shares 20*15 = 300 of its 500 px with BIG: merged at 0.6, not above.
    assert microsam.merge_groups([BIG, LOBE], 0.6) == [[0, 1]]
    assert microsam.merge_groups([BIG, LOBE], 0.61) == [[0], [1]]
    # Transitive: a-b and b-c overlap, a-c do not.
    a, b, c = rect(0, 10, 0, 10), rect(0, 10, 5, 15), rect(0, 10, 10, 20)
    assert microsam.merge_groups([c, a, b], 0.5) == [[0, 1, 2]]
    assert microsam.merge_groups([], 0.5) == []


def test_overlapping_masks_merged():
    lab, rows, recs = run(0.5)
    assert np.array_equal(lab == 1, BIG | LOBE)
    assert np.array_equal(lab == 2, OTHER)
    assert [r['label'] for r in rows] == [1, 2]
    assert [r['n_merged'] for r in rows] == [2, 1]
    assert rows[0]['yolo_confidence'] == pytest.approx(0.6)  # the member with the largest mask
    assert [r['status'] for r in recs] == ['accepted', 'merged', 'accepted']
    assert [r['label'] for r in recs] == [1, 1, 2]
    full = [paste_mask(r['mask'], r['crop_box'], SHAPE) for r in recs]
    assert np.array_equal(full[0], BIG | LOBE)  # union in the lead record
    assert np.array_equal(full[1], LOBE)         # others keep their own mask


def test_merge_disabled_keeps_old_overwrite():
    lab, rows, recs = run(None)
    assert [r['label'] for r in rows] == [1, 2, 3]
    assert [r['n_merged'] for r in rows] == [1, 1, 1]
    assert np.array_equal(lab == 2, LOBE)        # later mask overwrites the overlap
    assert np.array_equal(lab == 1, BIG & ~LOBE)
    assert all(r['status'] == 'accepted' for r in recs)


def test_rejected_prompt_not_merged():
    lab, rows, recs = run(0.5, masks=(BIG, np.zeros(SHAPE, bool), OTHER))
    assert [r['label'] for r in rows] == [1, 2]
    assert recs[1]['label'] == 0 and recs[1]['n_merged'] == 0
    assert recs[1]['status'] != 'accepted'


def test_invalid_threshold():
    with pytest.raises(ValueError, match='merge_mask_overlap'):
        microsam._options(microsam.GuidedOptions, {'merge_mask_overlap': 0})
