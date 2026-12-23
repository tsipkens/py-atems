"""Data model: crop-mask records, SegResult instances, linked tables, project folders."""

import os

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


# -- matching by file name -------------------------------------------------------------------------
def test_match_names():
    from atems.utils import match_names
    assert match_names(['d/a.tif', 'd/b.tif'], ['d/a.tif', 'd/b.tif']) is None
    assert match_names(['d/b.tif', 'd/a.tif'], ['d/a.tif', 'd/b.tif']) == [1, 0]
    assert match_names(['a.dm3', 'c'], ['x/c.png', 'y/b.png', 'x/a.png']) == [2, 0]  # stems
    assert match_names(['d/a.tif'], ['d/a.tif', 'd/b.tif']) == [0]       # subset
    from atems.utils import NameMismatchWarning
    with pytest.warns(NameMismatchWarning, match=r'(?s)No entry for 1: z\.tif.*names not among '
                                                 r'the images \(1\): b\.tif.*by position'):
        assert match_names(['d/a.tif', 'd/z.tif'], ['d/a.tif', 'd/b.tif']) is None
    with pytest.warns(NameMismatchWarning, match=r'(?s)repeat.*a\.tif.*counts differ \(1 vs 2\)'):
        assert match_names(['p/a.tif'], ['d1/a.tif', 'd2/a.tif']) is None
    assert match_names(['d2/a.tif'], ['d1/a.tif', 'd2/a.tif']) == [1]    # full path still works


def three_labels():
    """Three label images told apart by the size of their one aggregate."""
    labs = []
    for k in range(3):
        lab = np.zeros((60, 60), np.uint8)
        lab[5:15 + 10 * k, 5:15] = 1
        labs.append(lab)
    return labs


def test_aggs_matches_masks_and_images_by_name():
    from atems.utils import ImageList, LazyList, lazy_map
    labs, fns = three_labels(), ['d/a.tif', 'd/b.tif', 'd/c.tif']
    imgs = ImageList([lab * 10 + k for k, lab in enumerate(labs)], fns)
    info = pd.DataFrame({'img_id': [0, 1, 2], 'label': [1, 1, 1], 'class_name': ['c', 'b', 'a']})
    seg = agg.SegResult(labeled=labs[::-1], info=info, fnames=fns[::-1])  # reversed order
    a = agg.Aggs(seg, [1.0, 2.0, 3.0], imgs, fns, verbose=False)
    for k in range(3):
        np.testing.assert_array_equal(a.labels[k], labs[k])
        assert a.imgs[k][0, 0] == k
    assert a.image_ids == ['a', 'b', 'c'] and a['class_name'].tolist() == ['a', 'b', 'c']
    assert a.num_pixels.tolist() == [100, 200, 300] and list(a.pixsizes) == [1, 2, 3]

    b = agg.Aggs(seg, 1.0, imgs, ['d/c.tif', 'd/a.tif'], verbose=False)  # a subset, by name
    assert b.image_ids == ['c', 'a'] and b.num_pixels.tolist() == [300, 100]
    assert [im[0, 0] for im in b.imgs] == [2, 0] and b['class_name'].tolist() == ['c', 'a']
    c = agg.Aggs(seg, 1.0, imgs, verbose=False)  # fnames from the images
    assert c.fnames == fns and c.num_pixels.tolist() == [100, 200, 300]
    from atems.utils import NameMismatchWarning
    with pytest.warns(NameMismatchWarning, match=r'(?s)masks: .*No entry for 1: z\.tif'), \
            pytest.warns(NameMismatchWarning, match=r'(?s)imgs: .*No entry for 1: z\.tif'):
        w = agg.Aggs(seg, 1.0, imgs, ['d/a.tif', 'd/b.tif', 'd/z.tif'], verbose=False)
    assert w.num_pixels.tolist() == [300, 200, 100]  # paired by position
    with pytest.warns(NameMismatchWarning, match='counts differ'), \
            pytest.raises(ValueError, match='2 fnames for 3 masks'):
        agg.Aggs(seg, 1.0, None, ['d/a.tif', 'd/z.tif'], verbose=False)

    # without names: by position, as before (and lengths are checked)
    d = agg.Aggs(agg.SegResult(labeled=labs[::-1]), 1.0, list(imgs), fns, verbose=False)
    assert d.num_pixels.tolist() == [300, 200, 100]
    with pytest.raises(ValueError, match='2 imgs for 3 masks'):
        agg.Aggs(agg.SegResult(labeled=labs), 1.0, list(imgs)[:2], fns, verbose=False)

    calls = []
    lazy = lazy_map(lambda i: calls.append(i) or labs[i] * 10 + i, range(3), fnames=fns)
    e = agg.Aggs(seg, 1.0, lazy, fns[::-1], verbose=False)  # lazy images stay lazy
    assert isinstance(e.imgs, LazyList) and calls == [] and e.imgs[0][0, 0] == 2


def test_seg_methods_record_names():
    import pickle
    from atems.utils import ImageList, LazyList
    p, img = prediction(), np.zeros((40, 50), np.uint8)
    named = ImageList([img, img], ['d/a.tif', 'd/b.tif'])
    seg = agg.seg_microsam(named, segmenter=FakeStandalone(p))
    assert seg.fnames == ['d/a.tif', 'd/b.tif'] and seg.image_ids == ['a', 'b']
    assert 'named' in repr(seg) and pickle.loads(pickle.dumps(seg)).fnames == seg.fnames
    assert agg.seg_microsam([img], segmenter=FakeStandalone(p)).fnames is None
    assert agg.seg_microsam([img], segmenter=FakeStandalone(p), fnames=['q.png']).fnames == ['q.png']
    with pytest.raises(ValueError, match='1 names for 2 images'):
        agg.seg_microsam([img, img], segmenter=FakeStandalone(p), fnames=['q.png'])
    assert pickle.loads(pickle.dumps(named)).fnames == named.fnames
    assert type(named[:1]) is list  # slices drop the names

    old = agg.SegResult.__new__(agg.SegResult)  # pickled before fnames
    old.__setstate__({k: v for k, v in seg.__dict__.items() if k != 'fnames'})
    assert old.fnames is None and old.image_ids is None
    lazy = LazyList.__new__(LazyList)
    lazy.__setstate__({'loader': str, 'n': 2, 'cache': 1})
    assert lazy.fnames is None and lazy[1] == '1'


def test_particles_matched_by_name():
    from atems import pp
    from atems.utils import by_img_id
    a = two_images(('x/a.tif', 'x/b.tif'))
    m = np.ones((4, 4), bool)
    rec = lambda x, y: [{'mask': m, 'crop_box': [x, y, x + 4, y + 4]}]
    seg = agg.SegResult([np.zeros((60, 60), bool)], extra={'particles': [rec(10, 10)]},
                        fnames=['y/b.png'])  # one image only, named by stem
    new = pp.usamy(a, particles=seg)
    assert new.primaries[['image_id', 'label']].values.tolist() == [['b', 1]]
    assert by_img_id({'b': 1, 0: 2}, 2, image_ids=a.image_ids) == {1: 1, 0: 2}
    assert by_img_id({'b.tif': 1}, 2, fnames=a.fnames) == {1: 1}
    from atems.utils import NameMismatchWarning
    with pytest.warns(NameMismatchWarning, match=r'(?s)1 key\(s\).*skipped: z.*image_ids: a, b'):
        assert a._by_img_id({'z': 1, 'a': 2}, 'particles') == {0: 2}
    seg.fnames = None  # without names: by position, so the length must match
    with pytest.raises(ValueError, match='1 entries for 2 images'):
        pp.usamy(a, particles=seg)


# -- lazy loading and project folders ----------------------------------------------------------
def test_lazy_list_and_loaders(tmp_path):
    import pickle
    from atems import tools
    from atems.utils import LazyList, lazy_map, concat_lists
    calls = []
    x = LazyList(lambda i: calls.append(i) or i * 10, 5, cache=2)
    assert x[1] == 10 and x[1] == 10 and calls == [1] and x[-1] == 40 and x[1:3] == [10, 20]
    y = concat_lists([[1, 2], lazy_map(str, [3, 4])])
    assert list(y) == [1, 2, '3', '4'] and isinstance(y, LazyList)
    assert pickle.loads(pickle.dumps(lazy_map(str, [7])))[0] == '7'

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    eager = tools.load_imgs(os.path.join(root, 'images'), n=[0, 1])
    lazy = tools.load_imgs(os.path.join(root, 'images'), n=[0, 1], lazy=True)
    assert isinstance(lazy.imgs, LazyList) and lazy.fnames == eager.fnames
    np.testing.assert_array_equal(lazy.imgs[1], eager.imgs[1])
    assert eager.imgs.fnames == eager.fnames and lazy.imgs.fnames == eager.fnames  # names travel


def test_save_load_dir(tmp_path):
    from atems import pp
    from atems.utils import LazyList
    import cv2
    a = two_images([str(tmp_path / 'a.png'), str(tmp_path / 'b.png')])
    for f, img in zip(a.fnames, a.imgs):  # source images with a footer (cropped on load)
        cv2.imwrite(f, np.vstack([img, np.full((7, 60), 255, np.uint8)]).astype(np.uint8))
    disk = np.hypot(*np.mgrid[-3:4, -3:4]) <= 3
    recs = [[{'mask': disk, 'crop_box': [9, 9, 16, 16], 'status': 'accepted',
              'source_detection_index': 4}], []]
    a = pp.usamy(a, recs, detections=[{'boxes': [[9, 9, 16, 16]], 'source_indices': [4]}, None])
    a._set_primaries('kook', circles={1: (np.array([[40, 40]]), np.array([5]))})
    a.meta['curve'] = {'S': np.arange(3.0), 'dp': 1.5}
    sub = a[a.df.label == 2]                        # a filtered table saves as filtered

    sub.save_dir(str(tmp_path / 'proj'))
    b = agg.Aggs.load_dir(str(tmp_path / 'proj'))
    assert isinstance(b.labels, LazyList) and isinstance(b.imgs, LazyList)
    pd.testing.assert_frame_equal(b.df, sub.df, check_dtype=False)
    pd.testing.assert_frame_equal(b.images, sub.images, check_dtype=False)
    pd.testing.assert_frame_equal(b.primaries, sub.primaries, check_dtype=False)
    pd.testing.assert_frame_equal(b.detections, sub.detections, check_dtype=False)
    for i in range(2):
        np.testing.assert_array_equal(b.labels[i], sub.labels[i])
        np.testing.assert_array_equal(b.imgs[i], sub.imgs[i])  # footer cropped off
    np.testing.assert_array_equal(b.pp_masks['a']['usamy:0'], disk)
    assert b.meta['curve']['dp'] == 1.5 and b.meta['curve']['S'].tolist() == [0, 1, 2]
    assert b.particles('usamy').id.tolist() == [] and len(b.particles('kook')) == 1
    assert b.primary_shapes('usamy')[0][0]['crop_box'] == [9, 9, 16, 16]

    a.save_dir(str(tmp_path / 'full'), images=True)
    os.remove(a.fnames[0])                          # originals no longer needed
    c = agg.Aggs.load_dir(str(tmp_path / 'full'), lazy=False)
    assert isinstance(c.labels, list) and c.particles('usamy').label.tolist() == [1]
    np.testing.assert_array_equal(c.imgs[0], a.imgs[0])
    d = agg.Aggs.load_dir(str(tmp_path / 'proj'))   # source gone, not copied
    assert d.imgs is None and len(d) == 2


def test_load_dir_finds_moved_images(tmp_path):
    import shutil
    import cv2
    share = tmp_path / 'share'                       # e.g. a shared Dropbox folder
    for k, sub in enumerate(['run1', 'run2']):       # images in two subfolders
        (share / 'data' / sub).mkdir(parents=True)
        cv2.imwrite(str(share / 'data' / sub / 'S01.png'), np.full((60, 60), 10 * k + 1, np.uint8))
    a = two_images([str(share / 'data' / s / 'S01.png') for s in ('run1', 'run2')])
    a.save_dir(str(share / 'out' / 'proj'))
    first = lambda b: [int(b.imgs[i][0, 0]) for i in range(2)]

    shutil.move(str(share), str(tmp_path / 'moved'))  # whole tree moves (or another user)
    assert first(agg.Aggs.load_dir(str(tmp_path / 'moved' / 'out' / 'proj'))) == [1, 11]

    shutil.copytree(tmp_path / 'moved' / 'out' / 'proj', tmp_path / 'alone')  # project only
    assert agg.Aggs.load_dir(str(tmp_path / 'alone')).imgs is None
    b = agg.Aggs.load_dir(str(tmp_path / 'alone'), image_dir=str(tmp_path / 'moved' / 'data'))
    assert first(b) == [1, 11]                        # image_dir replaces the root

    flat = tmp_path / 'flat'                          # load_dm-style: names only + image_dir
    flat.mkdir()
    cv2.imwrite(str(flat / 'x.png'), np.full((60, 60), 7, np.uint8))
    cv2.imwrite(str(flat / 'y.png'), np.full((60, 60), 8, np.uint8))
    c = two_images(['x.png', 'y.png'])
    c.save_dir(str(tmp_path / 'p2'), image_dir=str(flat))
    assert first(agg.Aggs.load_dir(str(tmp_path / 'p2'))) == [7, 8]
