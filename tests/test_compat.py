"""
Old usage keeps working through atems.legacy (`from atems.legacy import
tools, agg, pp`), which restores the old signatures and return values.
"""

import os

import numpy as np
import pytest

import atems
from atems.legacy import tools as ltools, agg as lagg, pp as lpp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_legacy_views():
    # classes and submodules are the real ones (a single copy)
    assert lagg.Aggs is atems.agg.Aggs
    assert ltools.progress is atems.tools.progress
    assert ltools.tqdm2 is atems.tools.tqdm2
    # old names exist only in the legacy views
    for name in ('imshow', 'imshow_binary2', 'imshow_agg', 'load_dm3', '_rgb'):
        assert hasattr(ltools, name) and not hasattr(atems.tools, name)
    for name in ('analyze_binary', 'seg_cnn', 'get_binary', 'compute_iou_matrix', 'match'):
        assert hasattr(lagg, name) and not hasattr(atems.agg, name)


def test_old_top_level_names_gone():
    """The root shims were removed: `import tools` no longer resolves to atems."""
    import importlib.util
    for name in ('tools', 'agg', 'pp', 'config_usamy'):
        spec = importlib.util.find_spec(name)
        assert spec is None or 'atems' not in str(spec.origin)


def test_legacy_returns(sample, ref_otsu, ref_kmeans, ref_aggs):
    imgs, pixsizes, fns = sample
    masks = lagg.seg_otsu(imgs, pixsizes)
    assert isinstance(masks, list) and len(masks) == len(ref_otsu)
    one = lagg.seg_otsu(imgs[0], pixsizes[0])
    np.testing.assert_array_equal(np.asarray(one, bool), ref_otsu[0])

    lst = ltools.load_imgs(os.path.join(ROOT, 'images'), n=[0])
    assert isinstance(lst, list)

    a = lagg.analyze_binary(ref_kmeans, pixsizes, imgs, fns, verbose=False)
    sub = a[a.da > 100]
    out = lpp.pcm(sub)  # in place, returns the same object
    assert out is sub and 'dp_pcm' in sub.df.columns
    ref = ref_aggs.set_index('id').loc[sub.index, 'dp_pcm_v1s'].to_numpy()
    np.testing.assert_allclose(sub['dp_pcm'].to_numpy(float), ref, rtol=1e-7, equal_nan=True)

    # legacy Aggs methods and DataFrame helpers
    i = a.index[0]
    np.testing.assert_array_equal(a.get_binary(i), a.mask(i))
    np.testing.assert_array_equal(lagg.get_binary(None, a, i), a.mask(i))
    assert a.get_crop(i).shape == a.crop(i).shape
    pairs = lagg.match(a, a)
    assert len(pairs) == len(a)
    np.testing.assert_allclose(lagg.overlap(pairs[:3], a, a), 1.0)


@pytest.mark.slow
def test_legacy_edm_tuple(sample, ref_kmeans):
    imgs, pixsizes, fns = sample
    a = atems.agg.Aggs(ref_kmeans, pixsizes, imgs, fns, verbose=False)
    a = a[a.img_id == 1]
    out = lpp.edm_sbs(a)
    assert isinstance(out, tuple) and len(out) == 4 and out[0] is a
    assert np.isfinite(a.df.dp_edm_tot.iloc[0]) and np.isnan(a.df.dp_edm_tot.iloc[1:]).all()
