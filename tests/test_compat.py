"""
Old usage keeps working: the root shims (import tools / agg / pp ...) resolve
to atems.legacy, which restores the old signatures and return values.
"""

import os
import subprocess
import sys

import numpy as np
import pytest

import atems
from atems import legacy  # noqa: F401
from atems.legacy import tools as ltools, agg as lagg, pp as lpp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_old_imports_resolve_to_legacy():
    with pytest.warns(FutureWarning):
        import tools  # noqa: F401  (root shim)
    import agg
    import pp
    import pp.pp as pp_mod
    import tools.progress
    from tools.progress import tqdm2
    import agg.aggs

    assert tools is ltools and agg is lagg and pp is lpp
    assert pp_mod is lpp
    # submodules and classes are the real ones (a single copy)
    assert tools.progress is atems.tools.progress
    assert tqdm2 is atems.tools.progress.tqdm2
    assert agg.aggs is atems.agg.aggs
    assert agg.Aggs is atems.agg.Aggs
    # old names exist only in the legacy views
    for name in ('imshow', 'imshow_binary2', 'imshow_agg', 'load_dm3', '_rgb'):
        assert hasattr(tools, name) and not hasattr(atems.tools, name)
    for name in ('analyze_binary', 'seg_cnn', 'get_binary', 'compute_iou_matrix', 'match'):
        assert hasattr(agg, name) and not hasattr(atems.agg, name)


def test_old_script_style_runs():
    """A legacy-style script from the repo root, as in the main_x_* scripts."""
    code = ('import warnings; warnings.simplefilter("ignore")\n'
            'import tools, agg, pp, config_usamy\n'
            'import atems\n'
            'assert agg.Aggs is atems.agg.Aggs\n'
            'assert isinstance(config_usamy.YOLO, dict)\n')
    subprocess.run([sys.executable, '-c', code], cwd=ROOT, check=True)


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
